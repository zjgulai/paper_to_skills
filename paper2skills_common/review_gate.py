"""Pre-sync review gate: fail closed unless a card was reviewed and evidenced.

The pipeline is 选题 → 萃取 → 审核 → 同步. This module is the contract that keeps
that order enforceable at the only step that writes to the published corpus:
``paper-同步/scripts/sync.py``. It answers one question — may this card enter the
vault right now — from three independent checks:

1. the bundle reached a state from which ``synced`` is reachable;
2. a review record exists, uses the current five-dimension standard, and passes it;
3. the bytes that would be copied are the bytes that were reviewed, and the claim
   ledger still substantiates the card under ``paper2skills_common.evidence``.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable

from paper2skills_common.evidence import validate_ledger
from paper2skills_common.extraction import ALLOWED_STATUS_TRANSITIONS

STANDARD_DIMENSIONS: tuple[str, ...] = (
    "algorithm",
    "application",
    "code",
    "relations",
    "business_value",
)
STANDARD_WEIGHTS: dict[str, float] = {
    "algorithm": 0.25,
    "application": 0.25,
    "code": 0.25,
    "relations": 0.10,
    "business_value": 0.15,
}
STANDARD_THRESHOLDS: dict[str, float] = {"total": 7.0, "code": 7.0, "other_dimensions": 6.0}
REVIEW_PASS_STATUS = "passed"

# ``synced`` is included so an already-published card can be re-synced after a
# content fix that the reviewer signed off on; it is never a way past the checks.
PASSED_STATES: tuple[str, ...] = tuple(
    state for state, nxt in ALLOWED_STATUS_TRANSITIONS.items() if "synced" in nxt
) + ("synced",)

_TOTAL_TOLERANCE = 5e-3


@dataclass(frozen=True)
class GateFinding:
    code: str
    message: str
    detail: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {"code": self.code, "message": self.message, **({"detail": self.detail} if self.detail else {})}


@dataclass(frozen=True)
class GateReport:
    skill_name: str
    allowed: bool
    findings: tuple[GateFinding, ...]
    bundle: Path | None = None
    card: Path | None = None
    ledger: Path | None = None

    @property
    def codes(self) -> list[str]:
        return [finding.code for finding in self.findings]

    def to_dict(self) -> dict[str, Any]:
        return {
            "skill_name": self.skill_name,
            "allowed": self.allowed,
            "bundle": _rel(self.bundle),
            "card": _rel(self.card),
            "ledger": _rel(self.ledger),
            "findings": [finding.to_dict() for finding in self.findings],
        }


def _rel(path: Path | None) -> str | None:
    return None if path is None else str(path)


def _finding(code: str, message: str, **detail: Any) -> GateFinding:
    return GateFinding(code=code, message=message, detail=detail)


def skill_stem(skill_name: str) -> str:
    name = skill_name.strip()
    return name[:-3] if name.endswith(".md") else Path(name).stem


def _load_json(path: Path) -> tuple[Any | None, str | None]:
    try:
        return json.loads(path.read_text(encoding="utf-8")), None
    except FileNotFoundError:
        return None, "file not found"
    except OSError as exc:
        return None, f"unreadable: {exc}"
    except json.JSONDecodeError as exc:
        return None, f"invalid JSON: {exc}"
    except UnicodeDecodeError as exc:
        return None, f"not valid UTF-8: {exc}"


def _is_dict(value: Any) -> bool:
    return isinstance(value, dict)


def sha256_file(path: Path) -> str | None:
    try:
        digest = hashlib.sha256()
        with path.open("rb") as handle:
            for chunk in iter(lambda: handle.read(1 << 20), b""):
                digest.update(chunk)
        return digest.hexdigest()
    except OSError:
        return None


# --------------------------------------------------------------------- locating


def bundle_root(root: Path) -> Path:
    return Path(root) / "drafts" / "skill-candidates"


def find_bundles(root: Path, skill_name: str) -> list[Path]:
    """Every candidate bundle whose manifest claims this skill.

    A manifest that no longer parses cannot answer the question "which skill is
    this?", but silently skipping it would turn a corrupted review record into
    "no review record was ever made". Grepping the raw text keeps the two apart.
    """
    stem = skill_stem(skill_name)
    matches: list[Path] = []
    for manifest in sorted(bundle_root(root).glob("*/bundle-manifest.json")):
        payload, error = _load_json(manifest)
        if error or not _is_dict(payload):
            try:
                if stem in manifest.read_text(encoding="utf-8", errors="ignore"):
                    matches.append(manifest)
            except OSError:
                continue
            continue
        if _matches_skill(payload, stem):
            matches.append(manifest)
    return matches


def _matches_skill(manifest: dict[str, Any], stem: str) -> bool:
    names: Iterable[str | None] = (
        manifest.get("skill_id"),
        manifest.get("skill_path"),
        (_as_dict(manifest.get("artifacts")).get("card") or {}).get("path") if _is_dict(manifest.get("artifacts")) else None,
    )
    return any(name and skill_stem(str(name)) == stem for name in names)


def _as_dict(value: Any) -> dict[str, Any]:
    return value if _is_dict(value) else {}


def resolve_card_source(root: Path, skill_name: str, manifest: dict[str, Any] | None = None) -> Path | None:
    """The file sync.py would copy, in sync.py's own search order."""
    root = Path(root)
    stem = skill_stem(skill_name)
    candidates = [
        root / "paper2skills-skills" / "output" / f"{stem}.md",
        root / "paper2skills-vault" / "output" / f"{stem}.md",
    ]
    if manifest:
        for ref in (_as_dict(manifest.get("artifacts")).get("card"), manifest.get("skill_path")):
            rel = ref.get("path") if _is_dict(ref) else ref
            if isinstance(rel, str) and rel:
                candidates.append(root / rel)
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    for domain_dir in sorted((root / "paper2skills-vault").glob("*")):
        if domain_dir.is_dir():
            vault_card = domain_dir / f"{stem}.md"
            if vault_card.is_file():
                return vault_card
    return None


def _safe_relative(rel: Any) -> Path | None:
    path = _declared_relative(rel)
    if path is None or path.is_absolute() or ".." in path.parts:
        return None
    return path


def _declared_relative(rel: Any) -> Path | None:
    """The declared path as a Path, whether or not it is allowed to be used."""
    if not isinstance(rel, str) or not rel.strip():
        return None
    return Path(rel)


def _declared_path_escapes(rel: Path) -> bool:
    return rel.is_absolute() or ".." in rel.parts


# ----------------------------------------------------------------- ledger check


def _ledger_copies(root: Path, bundle: Path | None, rel: Path) -> list[tuple[Path, Path]]:
    """(ledger file, project root to validate it under) in preference order."""
    options: list[tuple[Path, Path]] = [(root / rel, root)]
    if bundle is not None:
        mirror = bundle / "project-root" / rel
        options.append((mirror, bundle / "project-root"))
        options.append((bundle / rel, bundle))
    seen: set[Path] = set()
    ordered = []
    for path, project_root in options:
        if path not in seen and path.is_file():
            seen.add(path)
            ordered.append((path, project_root))
    return ordered


def _receipt_path_only_diff(left: Any, right: Any) -> bool:
    if not _is_dict(left) or not _is_dict(right):
        return False
    other = (set(left) | set(right)) - {"claims"}
    if any(left.get(key) != right.get(key) for key in other):
        return False
    left_claims, right_claims = left.get("claims"), right.get("claims")
    if not isinstance(left_claims, list) or not isinstance(right_claims, list):
        return left_claims == right_claims
    if len(left_claims) != len(right_claims):
        return False
    for a, b in zip(left_claims, right_claims):
        if not _is_dict(a) or not _is_dict(b):
            if a != b:
                return False
            continue
        for key in set(a) | set(b):
            if key == "receipt":
                receipt_a = dict(_as_dict(a.get("receipt")))
                receipt_b = dict(_as_dict(b.get("receipt")))
                receipt_a.pop("path", None)
                receipt_b.pop("path", None)
                if receipt_a != receipt_b:
                    return False
            elif a.get(key) != b.get(key):
                return False
    return True


def _rewrite_declared(manifest: dict[str, Any]) -> bool:
    sync_block = _as_dict(manifest.get("sync"))
    return bool(manifest.get("ledger_path_rewrite") or sync_block.get("ledger_path_rewrite"))


# ------------------------------------------------------------------ review check


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(float(value))


def _check_review(manifest: dict[str, Any]) -> tuple[list[GateFinding], float | None]:
    review = manifest.get("review")
    if review is None:
        return [_finding("REVIEW_MISSING", "bundle manifest carries no review record")], None
    if not _is_dict(review):
        return [_finding("REVIEW_MISSING", "review record is not an object", type=type(review).__name__)], None

    findings: list[GateFinding] = []
    status = review.get("status")
    if status is None and "verdict" in review:
        findings.append(
            _finding(
                "REVIEW_NOT_PASSED",
                "review uses a legacy 'verdict' shape from before the five-dimension standard; re-review required",
                verdict=str(review.get("verdict"))[:120],
            )
        )
    elif str(status or "").strip().lower() != REVIEW_PASS_STATUS:
        findings.append(
            _finding("REVIEW_NOT_PASSED", f"review status is {status!r}, not {REVIEW_PASS_STATUS!r}", status=str(status))
        )

    scores = _as_dict(review.get("scores"))
    missing = [dimension for dimension in STANDARD_DIMENSIONS if dimension not in scores]
    if missing:
        findings.append(
            _finding("REVIEW_DIMENSIONS_MISSING", "review scores omit standard dimensions", missing=missing)
        )
    invalid = [
        dimension
        for dimension in STANDARD_DIMENSIONS
        if dimension in scores and not _is_number(scores[dimension])
    ]
    if invalid:
        findings.append(
            _finding(
                "REVIEW_SCORE_INVALID",
                "review scores must be finite numbers (strings and booleans do not count)",
                non_numeric=invalid,
                values={dimension: scores[dimension] for dimension in invalid},
            )
        )
    if missing or invalid:
        return findings, None

    weights = review.get("weights")
    if weights is not None:
        declared = _as_dict(weights)
        if set(declared) != set(STANDARD_WEIGHTS) or any(
            not _is_number(declared[key]) or not math.isclose(float(declared[key]), STANDARD_WEIGHTS[key], abs_tol=1e-9)
            for key in STANDARD_WEIGHTS
        ):
            findings.append(
                _finding(
                    "REVIEW_WEIGHTS_MISMATCH",
                    "declared weights differ from the standard 0.25/0.25/0.25/0.10/0.15 rubric",
                    declared={key: declared.get(key) for key in STANDARD_DIMENSIONS},
                )
            )
            return findings, None
    total = sum(float(scores[dimension]) * STANDARD_WEIGHTS[dimension] for dimension in STANDARD_DIMENSIONS)

    thresholds = _as_dict(review.get("thresholds"))
    declared_total_min = thresholds.get("total_min")
    declared_code_min = thresholds.get("code_min")
    declared_dim_min = thresholds.get("dimension_min")
    weaker: dict[str, Any] = {}
    for label, declared, standard in (
        ("total_min", declared_total_min, STANDARD_THRESHOLDS["total"]),
        ("code_min", declared_code_min, STANDARD_THRESHOLDS["code"]),
        ("dimension_min", declared_dim_min, STANDARD_THRESHOLDS["other_dimensions"]),
    ):
        if declared is None:
            continue
        if not _is_number(declared):
            findings.append(_finding("REVIEW_THRESHOLD_WEAKER", f"{label} is not a number", declared=declared))
            continue
        if float(declared) < standard:
            weaker[label] = {"declared": float(declared), "standard": standard}
    if weaker:
        findings.append(
            _finding(
                "REVIEW_THRESHOLD_WEAKER",
                "review declares thresholds below the standing pass bar",
                thresholds=weaker,
            )
        )
    total_min = max(STANDARD_THRESHOLDS["total"], float(declared_total_min) if _is_number(declared_total_min) else 0.0)
    code_min = max(STANDARD_THRESHOLDS["code"], float(declared_code_min) if _is_number(declared_code_min) else 0.0)
    dim_min = max(
        STANDARD_THRESHOLDS["other_dimensions"], float(declared_dim_min) if _is_number(declared_dim_min) else 0.0
    )

    below = {dimension: float(scores[dimension]) for dimension in STANDARD_DIMENSIONS if float(scores[dimension]) < (code_min if dimension == "code" else dim_min)}
    if total < total_min:
        below["total"] = round(total, 4)
    if below:
        findings.append(
            _finding(
                "REVIEW_BELOW_STANDARD",
                "review scores do not meet the standing pass bar",
                below=below,
                required={"total": total_min, "code": code_min, "other_dimensions": dim_min},
            )
        )

    declared_total = review.get("total")
    if declared_total is not None:
        if not _is_number(declared_total):
            findings.append(_finding("REVIEW_TOTAL_MISMATCH", "declared total is not a number", declared=declared_total))
        elif not math.isclose(float(declared_total), total, abs_tol=_TOTAL_TOLERANCE):
            findings.append(
                _finding(
                    "REVIEW_TOTAL_MISMATCH",
                    "declared total is not the arithmetic of the declared scores",
                    declared=float(declared_total),
                    computed=round(total, 4),
                )
            )
    return findings, round(total, 4)


# ---------------------------------------------------------------------- the gate


def evaluate_review_gate(
    root: Path | str,
    skill_name: str,
    *,
    bundle_path: Path | str | None = None,
) -> GateReport:
    root = Path(root)
    stem = skill_stem(skill_name)
    findings: list[GateFinding] = []
    card: Path | None = None
    ledger_file: Path | None = None

    manifest: dict[str, Any] | None = None
    bundle_dir: Path | None = None
    if bundle_path is not None:
        manifest_path = Path(bundle_path)
        if manifest_path.is_dir():
            manifest_path = manifest_path / "bundle-manifest.json"
        bundle_dir = manifest_path.parent
        payload, error = _load_json(manifest_path)
        if error or not _is_dict(payload):
            findings.append(
                _finding("BUNDLE_UNREADABLE", f"bundle manifest at {manifest_path} cannot be used: {error}")
            )
            return GateReport(stem, False, tuple(findings), manifest_path, card, ledger_file)
        manifest = payload
        if not _matches_skill(manifest, stem):
            findings.append(
                _finding(
                    "IDENTITY_MISMATCH",
                    "the named bundle does not belong to this skill",
                    requested=stem,
                    bundle=_as_list_of_names(manifest),
                )
            )
    else:
        matches = find_bundles(root, stem)
        if not matches:
            findings.append(
                _finding(
                    "BUNDLE_NOT_FOUND",
                    f"no candidate bundle under drafts/skill-candidates declares skill {stem}",
                )
            )
        elif len(matches) > 1:
            findings.append(
                _finding(
                    "BUNDLE_AMBIGUOUS",
                    "several candidate bundles claim this skill; pass --bundle to disambiguate",
                    bundles=[str(path.parent.name) for path in matches],
                )
            )
        else:
            bundle_dir = matches[0].parent
            payload, error = _load_json(matches[0])
            if error or not _is_dict(payload):
                findings.append(_finding("BUNDLE_UNREADABLE", f"bundle manifest is unusable: {error}"))
            else:
                manifest = payload

    if manifest is None:
        return GateReport(stem, False, tuple(findings), bundle_dir, card, ledger_file)

    candidate_id = manifest.get("candidate_id")
    status = manifest.get("status")
    if status not in PASSED_STATES:
        findings.append(
            _finding(
                "STATE_NOT_REVIEWED",
                f"candidate state is {status!r}; only {list(PASSED_STATES)} may be synced",
                state=str(status),
            )
        )

    # evidence ledger
    declared_ledger = manifest.get("claim_ledger_path")
    rel_ledger = _safe_relative(declared_ledger)
    declared_path = _declared_relative(declared_ledger)
    if rel_ledger is None:
        unsafe = declared_path is not None and _declared_path_escapes(declared_path)
        findings.append(
            _finding(
                "LEDGER_PATH_UNSAFE",
                "claim_ledger_path must stay inside the project; absolute paths and '..' are refused",
                declared=str(declared_ledger),
            )
            if unsafe
            else _finding(
                "LEDGER_MISSING", "bundle manifest declares no usable claim_ledger_path", declared=declared_ledger
            )
        )
    else:
        copies = _ledger_copies(root, bundle_dir, rel_ledger)
        if not copies:
            findings.append(
                _finding("LEDGER_MISSING", "claim ledger declared by the bundle does not exist", path=str(rel_ledger))
            )
        else:
            ledger_file, ledger_root = copies[0]
            ledger, error = _load_json(ledger_file)
            if error:
                findings.append(_finding("LEDGER_UNREADABLE", f"claim ledger cannot be parsed: {error}", path=_rel(ledger_file)))
            elif not _is_dict(ledger):
                findings.append(_finding("LEDGER_UNREADABLE", "claim ledger is not an object", path=_rel(ledger_file)))
            else:
                ledger_candidate = ledger.get("candidate_id")
                if candidate_id and ledger_candidate != candidate_id:
                    findings.append(
                        _finding(
                            "LEDGER_IDENTITY_MISMATCH",
                            "claim ledger belongs to a different candidate run",
                            ledger=ledger_candidate,
                            bundle=candidate_id,
                        )
                    )
                report = validate_ledger(
                    ledger,
                    project_root=ledger_root,
                    target_state="synced",
                    expected_candidate_id=str(candidate_id) if candidate_id else None,
                )
                if not report.valid:
                    findings.append(
                        _finding(
                            "LEDGER_INVALID",
                            "claim ledger does not satisfy the synced-state evidence contract",
                            errors=list(report.errors)[:12],
                        )
                    )
                pinned = (
                    _as_dict(_as_dict(manifest.get("review")).get("reviewed_snapshot_sha256")).get("claim_ledger")
                    or _as_dict(_as_dict(manifest.get("artifacts")).get("paper")).get("claim_ledger", {})
                )
                if _is_dict(pinned):
                    pinned = pinned.get("sha256")
                reviewed = next(
                    ((path, sha) for path, sha in ((copy[0], sha256_file(copy[0])) for copy in copies) if pinned and sha == pinned),
                    None,
                )
                if isinstance(pinned, str) and pinned:
                    if reviewed is None:
                        findings.append(
                            _finding(
                                "LEDGER_CHANGED",
                                "no copy of the claim ledger matches the reviewed snapshot hash",
                                pinned=pinned[:12],
                                present=[sha for _, sha in ((copy[0], sha256_file(copy[0])) for copy in copies)],
                            )
                        )
                    elif reviewed[0] != ledger_file:
                        reviewed_payload, _ = _load_json(reviewed[0])
                        if not _rewrite_declared(manifest) or not _receipt_path_only_diff(reviewed_payload, ledger):
                            findings.append(
                                _finding(
                                    "LEDGER_CHANGED",
                                    "the synced claim ledger is not the reviewed one; only a receipt-path rewrite is tolerated",
                                    reviewed=_rel(reviewed[0]),
                                    synced=_rel(ledger_file),
                                )
                            )

    review_findings, computed_total = _check_review(manifest)
    findings.extend(review_findings)

    # version pin
    card = resolve_card_source(root, stem, manifest)
    if card is None:
        findings.append(_finding("CARD_MISSING", "no card file exists for this skill to sync"))
    else:
        snapshot = _as_dict(_as_dict(manifest.get("review")).get("reviewed_snapshot_sha256"))
        artifact = _as_dict(_as_dict(manifest.get("artifacts")).get("card"))
        pinned = snapshot.get("card") or artifact.get("sha256")
        if not isinstance(pinned, str) or not pinned:
            findings.append(
                _finding(
                    "CARD_HASH_MISSING",
                    "bundle records no reviewed hash for the card, so a content match cannot be proven",
                )
            )
        else:
            actual = sha256_file(card)
            if actual != pinned:
                findings.append(
                    _finding(
                        "CARD_CHANGED",
                        "the card to be synced is not the card that was reviewed",
                        reviewed_sha256=pinned[:12],
                        actual_sha256=(actual or "")[:12],
                        path=_rel(card),
                    )
                )
        artifacts = _as_dict(manifest.get("artifacts"))
        for name, ref in _as_dict(artifacts.get("code")).items():
            if not _is_dict(ref):
                continue
            rel_code = _safe_relative(ref.get("path"))
            declared = ref.get("sha256")
            if rel_code is None or not isinstance(declared, str):
                continue
            code_path = root / rel_code
            if code_path.is_file() and sha256_file(code_path) != declared:
                findings.append(
                    _finding(
                        "CODE_CHANGED",
                        "an optional code module exported alongside the card changed after review",
                        file=str(name),
                        path=_rel(code_path),
                    )
                )

    return GateReport(stem, not findings, tuple(findings), bundle_dir, card, ledger_file)


def _as_list_of_names(manifest: dict[str, Any]) -> list[str]:
    names = [manifest.get("skill_id")]
    names.append(manifest.get("skill_path"))
    names.append(_as_dict(_as_dict(manifest.get("artifacts")).get("card")).get("path"))
    return sorted({skill_stem(str(name)) for name in names if isinstance(name, str) and name})


def render_report(report: GateReport) -> str:
    lines = [f"审核门禁 · {report.skill_name}: {'通过' if report.allowed else '阻断'}"]
    if report.bundle:
        lines.append(f"  bundle: {report.bundle.parent.name if report.bundle.name.endswith('.json') else report.bundle.name}")
    if report.card:
        lines.append(f"  card:   {report.card}")
    if report.ledger:
        lines.append(f"  ledger: {report.ledger}")
    for finding in report.findings:
        lines.append(f"  [{finding.code}] {finding.message}")
        for key, value in finding.detail.items():
            lines.append(f"      {key}: {json.dumps(value, ensure_ascii=False, default=str)}")
    if report.allowed:
        lines.append("  结论：审核结论、证据台账与版本指纹一致，允许同步。")
    else:
        lines.append("  结论：先补审核与证据，或显式使用 --force-gates <理由> 留痕。")
    return "\n".join(lines)
