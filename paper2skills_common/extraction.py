"""Extraction bundle manifests for paper-to-Skill conversion."""

from __future__ import annotations

import re
from datetime import datetime
from pathlib import Path
from typing import Any

from paper2skills_common.assets import module_name_for_skill
from paper2skills_common.domains import load_domain_registry, project_root_from
from paper2skills_common.evidence import CLAIM_LEDGER_SCHEMA_VERSION, validate_ledger


WORKFLOW_STATES = ("candidate", "selected", "extracted", "code_created", "verified", "reviewed", "synced")
ALLOWED_STATUS_TRANSITIONS: dict[str, tuple[str, ...]] = {
    "candidate": ("selected",),
    "selected": ("extracted",),
    "extracted": ("code_created",),
    "code_created": ("verified",),
    "verified": ("reviewed",),
    "reviewed": ("synced",),
    "synced": (),
}


def validate_status_transition(
    current: str,
    next_status: str,
    *,
    ledger: dict[str, Any] | None = None,
    project_root: str | Path | None = None,
    expected_candidate_id: str | None = None,
) -> bool:
    if next_status not in ALLOWED_STATUS_TRANSITIONS.get(current, ()):
        return False
    if next_status == "selected" and ledger is None:
        return True
    if (
        ledger is None
        or not isinstance(expected_candidate_id, str)
        or not expected_candidate_id.strip()
    ):
        return False
    return validate_ledger(
        ledger,
        project_root=project_root,
        target_state=next_status,
        expected_candidate_id=expected_candidate_id,
    ).valid


def _safe_paper_id(candidate: dict[str, Any]) -> str:
    raw = candidate.get("arxiv_id") or candidate.get("paper_id") or candidate.get("topic_id") or "manual-paper"
    return re.sub(r"[^A-Za-z0-9._-]+", "-", str(raw)).strip("-") or "manual-paper"


def _skill_id(candidate: dict[str, Any]) -> str:
    raw = candidate.get("skill_id") or candidate.get("topic") or candidate.get("topic_id") or "Skill-New-Paper"
    raw = str(raw).strip()
    if raw.startswith("Skill-"):
        return raw
    slug = re.sub(r"[^A-Za-z0-9]+", "-", raw).strip("-")
    return f"Skill-{slug or 'New-Paper'}"


def verification_status_for_state(status: str) -> str:
    if status in {"verified", "reviewed", "synced"}:
        return "verified"
    if status in {"selected", "extracted", "code_created"}:
        return "pending_verification"
    return "not_started"


def build_skill_bundle_manifest(
    root: str | Path | None,
    candidate: dict[str, Any],
    *,
    status: str = "candidate",
    claim_ledger: dict[str, Any] | None = None,
) -> dict[str, Any]:
    if status not in WORKFLOW_STATES:
        raise ValueError(f"Unknown extraction status: {status}")

    candidate_id = candidate.get("topic_id")
    if not isinstance(candidate_id, str) or not candidate_id.strip():
        raise ValueError("Extraction candidate requires a stable non-empty topic_id")
    candidate_id = candidate_id.strip()

    project_root = project_root_from(Path(root) if root is not None else None)
    registry = load_domain_registry(project_root)
    domain = str(candidate.get("domain") or "unknown")
    if domain not in registry.by_key:
        raise ValueError(f"Unknown domain for extraction bundle: {domain}")

    vault_dir = registry.vault_dir_for(domain)
    skill_id = _skill_id(candidate)
    module_name = module_name_for_skill(skill_id)
    paper_id = _safe_paper_id(candidate)
    paper_dir = project_root / "paper2skills-vault" / "papers" / vault_dir / paper_id
    claim_ledger_path = paper_dir / "claim-ledger.json"

    if claim_ledger is None:
        if status not in {"candidate", "selected"}:
            raise ValueError(f"A valid claim ledger is required for extraction status: {status}")
        evidence_gate_status = "not_evaluated"
        evidence_validation_errors = ["claim_ledger_not_validated"]
    else:
        if claim_ledger.get("candidate_id") != candidate_id:
            raise ValueError("Claim ledger candidate_id does not match extraction candidate topic_id")
        evidence_report = validate_ledger(
            claim_ledger,
            project_root=project_root,
            target_state=status,
            expected_candidate_id=candidate_id,
        )
        evidence_gate_status = evidence_report.gate_status
        evidence_validation_errors = list(evidence_report.errors)
        if not evidence_report.valid and status not in {"candidate", "selected"}:
            raise ValueError(
                "Claim ledger does not satisfy extraction gate: "
                + "; ".join(evidence_validation_errors)
            )

    return {
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "generator": "paper2skills_common.extraction",
        "topic_id": candidate_id,
        "candidate_id": candidate_id,
        "status": status,
        "allowed_next_statuses": list(ALLOWED_STATUS_TRANSITIONS[status]),
        "verification_status": verification_status_for_state(status),
        "claim_ledger_path": str(claim_ledger_path.relative_to(project_root)),
        "claim_ledger_schema_version": CLAIM_LEDGER_SCHEMA_VERSION,
        "evidence_gate_status": evidence_gate_status,
        "evidence_validation_errors": evidence_validation_errors,
        "domain": domain,
        "vault_dir": vault_dir,
        "skill_id": skill_id,
        "paper_id": paper_id,
        "paper_url": candidate.get("paper_url"),
        "arxiv_id": candidate.get("arxiv_id"),
        "paper_pdf_path": str((paper_dir / "paper.pdf").relative_to(project_root)),
        "notes_path": str((paper_dir / "notes.md").relative_to(project_root)),
        "extract_path": str((paper_dir / "extract.md").relative_to(project_root)),
        "verification_report_path": str((paper_dir / "verification_report.md").relative_to(project_root)),
        "skill_path": str((project_root / "paper2skills-vault" / vault_dir / f"{skill_id}.md").relative_to(project_root)),
        "code_path": str((project_root / "paper2skills-code" / domain / module_name).relative_to(project_root)),
        # Card section ③ is the canonical code; the module directory is an optional export.
        "canonical_code": "skill_card_section_3",
        "code_layer": "optional",
        "required_code_files": [],
        "optional_code_files": ["__init__.py", "model.py", "example.py", "test_model.py"],
        "relations_status": "pending_review",
        "candidate": candidate,
    }
