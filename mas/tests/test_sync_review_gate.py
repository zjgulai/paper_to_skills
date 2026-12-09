"""The 选题 → 萃取 → 审核 → 同步 order must be enforced by sync.py itself.

Regression covered here: sync used to copy a card into the vault with no review
record and no ledger check, so an un-reviewed extraction could reach the
published site (AGENTS.md, P4 实验②). Every rejection path below asserts that
zero side effects happened.
"""

from __future__ import annotations

import copy
import hashlib
import importlib
import importlib.util
import io
import json
import math
import os
import shutil
import sys
import tempfile
import types
import unittest
from pathlib import Path
from typing import Any

if str(Path(__file__).resolve().parents[2]) not in sys.path:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))


REPO_ROOT = Path(__file__).resolve().parents[2]
SYNC_SCRIPT = REPO_ROOT / "paper2skills-skills" / "paper-同步" / "scripts" / "sync.py"

DOMAIN_KEY = "finance_ops"
DOMAIN_DIR = "23-运营财务"
SKILL_ID = "Skill-Gate-Contract-Case"
CANDIDATE_ID = "gate-contract-20261208-r1"
PAPER_ID = "10.0000-gate.2026"

CLAUDE_FIXTURE = """# Fixture

## Domain Mapping

| English Directory | Chinese Directory | Domain | Skill 数 | Code Dir Status |
|-------------------|-------------------|--------|---------|-----------------|
| finance_ops | 23-运营财务 | FBA finance, P&L, tariff | 1 | ✅ 已落地 |
"""


class _Delete:
    pass


_DELETE = _Delete()


def sha256_of(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


class SyncReviewGateTests(unittest.TestCase):
    maxDiff = None

    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        try:
            self.gate = importlib.import_module("paper2skills_common.review_gate")
        except ModuleNotFoundError as exc:
            self.fail(f"paper2skills_common.review_gate is required: {exc}")
        self.evidence = importlib.import_module("paper2skills_common.evidence")
        self.addCleanup(self._tmp.cleanup)
        self._build_repo()
        self._build_bundle()

    # ------------------------------------------------------------------ fixture

    def _build_repo(self) -> None:
        (self.root / "CLAUDE.md").write_text(CLAUDE_FIXTURE, encoding="utf-8")
        (self.root / "paper2skills-vault" / DOMAIN_DIR).mkdir(parents=True)
        (self.root / "paper2skills-skills" / "output").mkdir(parents=True)
        (self.root / "paper2skills-code" / DOMAIN_KEY).mkdir(parents=True)

    def _card_text(self, marker: str = "reviewed body") -> str:
        return (
            "---\n"
            f"title: {SKILL_ID}\n"
            "source: unverified-citation\n"
            "---\n\n"
            f"# {SKILL_ID}: Skill Card\n\n"
            f"## ① 算法原理\n{marker}\n\n"
            "## ② 母婴出海应用案例\n场景\n\n"
            "## ③ 代码模板\n```python\nprint('[✓] gate 测试通过')\n```\n\n"
            "## ④ 技能关联\n[[Skill-Alpha]] · [[Skill-Beta]]\n\n"
            "## ⑤ 商业价值评估\nROI\n"
        )

    @property
    def staged_card(self) -> Path:
        return self.root / "paper2skills-skills" / "output" / f"{SKILL_ID}.md"

    @property
    def ledger_path(self) -> Path:
        return self.root / "paper2skills-vault" / "papers" / DOMAIN_DIR / PAPER_ID / "claim-ledger.json"

    @property
    def manifest_path(self) -> Path:
        return self.root / "drafts" / "skill-candidates" / CANDIDATE_ID / "bundle-manifest.json"

    def _receipt(self, rel: str) -> str:
        path = self.root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text('{"status": "observed"}\n', encoding="utf-8")
        return rel

    def _ledger(self, *evidence_types: str) -> dict[str, Any]:
        chosen = evidence_types or ("SIMULATION",)
        claims = []
        for index, evidence_type in enumerate(chosen):
            rel = self._receipt(f"paper2skills-vault/papers/{DOMAIN_DIR}/{PAPER_ID}/receipts/{index}.json")
            claim: dict[str, Any] = {
                "claim_id": f"claim-{index}",
                "statement": "A material claim backed by the declared fixture run.",
                "evidence_type": evidence_type,
                "evidence_grade": self.evidence.EVIDENCE_GRADE_BY_TYPE[evidence_type],
                "scope": {"environment": "synthetic", "subject": "fixture scenario"},
                "assumptions": ["Demand is sampled from the declared fixture distribution."],
                "receipt": {"path": rel, "observed_at": "2026-12-08T10:00:00+08:00", "mode": "synthetic"},
                "supports_candidate_verification": True,
            }
            if evidence_type == "BUSINESS_ASSUMPTION":
                claim.pop("receipt")
                claim["supports_candidate_verification"] = False
            claims.append(claim)
        return {
            "schema_version": self.evidence.CLAIM_LEDGER_SCHEMA_VERSION,
            "candidate_id": CANDIDATE_ID,
            "material_claims_complete": True,
            "claims": claims,
        }

    def _write_ledger(self, ledger: dict[str, Any] | None = None, *, text: str | None = None) -> Path:
        self.ledger_path.parent.mkdir(parents=True, exist_ok=True)
        payload = text if text is not None else json.dumps(ledger or self._ledger(), ensure_ascii=False, indent=2)
        self.ledger_path.write_text(payload, encoding="utf-8")
        return self.ledger_path

    def _manifest(self) -> dict[str, Any]:
        scores = {"algorithm": 7.5, "application": 7.5, "code": 8.0, "relations": 7.5, "business_value": 7.0}
        weights = dict(self.gate.STANDARD_WEIGHTS)
        total = round(sum(scores[d] * weights[d] for d in scores), 4)
        return {
            "candidate_id": CANDIDATE_ID,
            "status": "reviewed",
            "domain": DOMAIN_KEY,
            "vault_dir": DOMAIN_DIR,
            "skill_id": SKILL_ID,
            "claim_ledger_path": str(self.ledger_path.relative_to(self.root)),
            "skill_path": str(self.staged_card.relative_to(self.root)),
            "paths_are_relative_to": "project_root",
            "artifacts": {
                "card": {"path": str(self.staged_card.relative_to(self.root)), "sha256": sha256_of(self.staged_card)}
            },
            "review": {
                "status": "passed",
                "round": 1,
                "report_path": "review-report.md",
                "scores": scores,
                "weights": weights,
                "total": total,
                "thresholds": {"total_min": 7.0, "code_min": 7.0, "dimension_min": 6.0},
                "reviewed_snapshot_sha256": {
                    "card": sha256_of(self.staged_card),
                    "claim_ledger": sha256_of(self.ledger_path),
                },
            },
        }

    def _build_bundle(self, manifest: dict[str, Any] | None = None) -> Path:
        self.staged_card.write_text(self._card_text(), encoding="utf-8")
        self._write_ledger()
        bundle = self.manifest_path.parent
        bundle.mkdir(parents=True, exist_ok=True)
        payload = self._manifest() if manifest is None else manifest
        self.manifest_path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        return bundle

    def _mutated(self, **overrides: Any) -> dict[str, Any]:
        manifest = copy.deepcopy(self._manifest())
        for dotted, value in overrides.items():
            keys = dotted.split(".")
            node = manifest
            for key in keys[:-1]:
                node = node.setdefault(key, {})
            if value is _DELETE:
                node.pop(keys[-1], None)
            else:
                node[keys[-1]] = value
        return manifest

    def _retarget(self, codes: str = "review") -> None:
        """Re-pin the manifest ledger hash after a test rewrote the ledger file."""
        manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        manifest.setdefault(codes, {}).setdefault("reviewed_snapshot_sha256", {})["claim_ledger"] = sha256_of(
            self.ledger_path
        )
        self.manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    def _retarget_ledger_hash(self, digest: str) -> None:
        """Pin the manifest to a reviewed ledger that lives somewhere other than the repo copy."""
        manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        manifest["review"].setdefault("reviewed_snapshot_sha256", {})["claim_ledger"] = digest
        self.manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")

    # ------------------------------------------------------------------- helpers

    def _evaluate(self, skill: str = SKILL_ID, bundle: Path | None = None):
        return self.gate.evaluate_review_gate(self.root, skill, bundle_path=bundle)

    def _codes(self, report) -> list[str]:
        return [finding.code for finding in report.findings]

    def _assert_blocked(self, report, code: str) -> None:
        self.assertFalse(report.allowed, f"expected block on {code}: {report.to_dict()['findings']}")
        self.assertIn(code, self._codes(report), self._codes(report))

    def _sync_status_path(self) -> Path:
        return self.root / "paper2skills-vault" / "07-资源库" / "sync_status.json"

    def _vault_target(self) -> Path:
        return self.root / "paper2skills-vault" / DOMAIN_DIR / f"{SKILL_ID}.md"

    def _load_sync(self):
        os.environ["PAPER2SKILLS_ROOT"] = str(self.root)
        self.addCleanup(os.environ.pop, "PAPER2SKILLS_ROOT", None)
        name = f"sync_under_test_{abs(hash(str(self.root)))}"
        spec = importlib.util.spec_from_file_location(name, SYNC_SCRIPT)
        assert spec and spec.loader
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        self.addCleanup(sys.modules.pop, name, None)
        spec.loader.exec_module(module)
        module.sent = []
        module.requests = types.SimpleNamespace(
            post=lambda *a, **k: (module.sent.append((a, k)), types.SimpleNamespace(status_code=200))[1]
        )
        return module

    def _run_sync(self, module, *argv: str, capture: bool = False):
        original = sys.argv
        original_stdout = sys.stdout
        buffer = io.StringIO()
        sys.argv = ["sync.py", *argv]
        if capture:
            sys.stdout = buffer
        try:
            code = module.main()
        finally:
            sys.stdout = original_stdout
        return code, (buffer.getvalue() if capture else ""), module.sent

    # ------------------------------------------------------- gate: bundle location

    def test_gate_passes_for_a_reviewed_bundle(self) -> None:
        report = self._evaluate()
        self.assertTrue(report.allowed, report.to_dict()["findings"])
        self.assertEqual(report.skill_name, SKILL_ID)
        self.assertEqual(Path(report.card), self.staged_card)
        self.assertEqual(Path(report.ledger), self.ledger_path)

    def test_gate_blocks_when_no_bundle_exists_for_the_skill(self) -> None:
        self._assert_blocked(self._evaluate("Skill-Never-Reviewed"), "BUNDLE_NOT_FOUND")

    def test_gate_blocks_when_several_bundles_claim_the_same_skill(self) -> None:
        twin = self.root / "drafts" / "skill-candidates" / f"{CANDIDATE_ID}-twin"
        twin.mkdir(parents=True)
        shutil.copy2(self.manifest_path, twin / "bundle-manifest.json")
        self._assert_blocked(self._evaluate(), "BUNDLE_AMBIGUOUS")

    def test_gate_blocks_when_the_named_bundle_is_for_another_skill(self) -> None:
        other = self.root / "drafts" / "skill-candidates" / "other-card-20261208-r1"
        other.mkdir(parents=True)
        foreign = copy.deepcopy(self._manifest())
        foreign["candidate_id"] = "other-card-20261208-r1"
        foreign["skill_id"] = "Skill-Different-Card"
        foreign["skill_path"] = f"paper2skills-skills/output/Skill-Different-Card.md"
        foreign["artifacts"]["card"]["path"] = "paper2skills-skills/output/Skill-Different-Card.md"
        (other / "bundle-manifest.json").write_text(json.dumps(foreign, ensure_ascii=False), encoding="utf-8")
        # The right bundle is still found by search, so the normal call stays green.
        self.assertTrue(self._evaluate().allowed, self._evaluate().to_dict()["findings"])
        # Pointing explicitly at the other bundle must not be treated as a review of this card.
        self._assert_blocked(self._evaluate("Skill-Different-Card", bundle=self.manifest_path), "IDENTITY_MISMATCH")

    def test_gate_blocks_when_the_bundle_manifest_is_unreadable(self) -> None:
        # Truncated mid-write: invalid JSON, but the identity survives, so the gate
        # must say "review record unreadable" rather than "never reviewed".
        self.manifest_path.write_text('{"skill_id": "%s"' % SKILL_ID, encoding="utf-8")
        self._assert_blocked(self._evaluate(), "BUNDLE_UNREADABLE")

    # ------------------------------------------------------------- gate: workflow

    def test_gate_blocks_when_the_candidate_never_reached_review(self) -> None:
        for status in ("candidate", "selected", "extracted", "code_created", "verified"):
            with self.subTest(status=status):
                self._build_bundle(self._mutated(status=status))
                self._assert_blocked(self._evaluate(), "STATE_NOT_REVIEWED")

    def test_gate_accepts_the_synced_state_for_a_re_run(self) -> None:
        self._build_bundle(self._mutated(status="synced"))
        self.assertTrue(self._evaluate().allowed, self._evaluate().to_dict()["findings"])

    # ----------------------------------------------------------- gate: review record

    def test_gate_blocks_when_the_review_record_is_absent(self) -> None:
        self._build_bundle(self._mutated(**{"review": _DELETE}))
        self._assert_blocked(self._evaluate(), "REVIEW_MISSING")

    def test_gate_blocks_when_the_review_did_not_pass(self) -> None:
        for status in ("rejected", "blocked", "conditional_pass", "needs_revision"):
            with self.subTest(status=status):
                self._build_bundle(self._mutated(**{"review.status": status}))
                self._assert_blocked(self._evaluate(), "REVIEW_NOT_PASSED")

    def test_gate_blocks_legacy_verdict_shapes_that_predate_the_standard(self) -> None:
        manifest = self._manifest()
        manifest["review"] = {"verdict": "pass（五维无阻断）", "round": 4}
        self._build_bundle(manifest)
        report = self._evaluate()
        self._assert_blocked(report, "REVIEW_NOT_PASSED")
        self.assertIn("REVIEW_DIMENSIONS_MISSING", self._codes(report))

    def test_gate_blocks_when_a_standard_dimension_is_missing(self) -> None:
        self._build_bundle(self._mutated(**{"review.scores.relations": _DELETE}))
        self._assert_blocked(self._evaluate(), "REVIEW_DIMENSIONS_MISSING")

    def test_gate_blocks_when_a_score_is_not_a_finite_number(self) -> None:
        for bad in ("7.5", None, True, math.inf, "blocked"):
            with self.subTest(score=bad):
                self._build_bundle(self._mutated(**{"review.scores.code": bad}))
                self._assert_blocked(self._evaluate(), "REVIEW_SCORE_INVALID")

    def test_gate_blocks_when_a_dimension_score_is_below_the_standard(self) -> None:
        for dimension, value in (("code", 6.9), ("algorithm", 5.5), ("business_value", 5.9)):
            with self.subTest(dimension=dimension):
                scores = {"algorithm": 9.0, "application": 9.0, "code": 9.0, "relations": 9.0, "business_value": 9.0}
                scores[dimension] = value
                total = round(sum(scores[d] * self.gate.STANDARD_WEIGHTS[d] for d in scores), 4)
                self._build_bundle(self._mutated(**{"review.scores": scores, "review.total": total}))
                self._assert_blocked(self._evaluate(), "REVIEW_BELOW_STANDARD")

    def test_gate_blocks_when_the_weighted_total_is_below_the_standard(self) -> None:
        scores = {"algorithm": 6.2, "application": 6.2, "code": 7.2, "relations": 6.0, "business_value": 6.0}
        total = round(sum(scores[d] * self.gate.STANDARD_WEIGHTS[d] for d in scores), 4)
        self.assertLess(total, 7.0)
        self._build_bundle(self._mutated(**{"review.scores": scores, "review.total": total}))
        self._assert_blocked(self._evaluate(), "REVIEW_BELOW_STANDARD")

    def test_gate_blocks_when_declared_thresholds_are_weaker_than_the_standard(self) -> None:
        for dotted in ("review.thresholds.total_min", "review.thresholds.code_min", "review.thresholds.dimension_min"):
            with self.subTest(threshold=dotted):
                self._build_bundle(self._mutated(**{dotted: 0.0}))
                self._assert_blocked(self._evaluate(), "REVIEW_THRESHOLD_WEAKER")

    def test_gate_blocks_when_the_declared_total_is_not_the_arithmetic_of_the_scores(self) -> None:
        self._build_bundle(self._mutated(**{"review.total": 9.9}))
        self._assert_blocked(self._evaluate(), "REVIEW_TOTAL_MISMATCH")

    def test_gate_blocks_when_declared_weights_differ_from_the_standard(self) -> None:
        skewed = dict(self.gate.STANDARD_WEIGHTS)
        skewed["code"] = 0.55
        skewed["relations"] = 0.0
        self._build_bundle(self._mutated(**{"review.weights": skewed}))
        self._assert_blocked(self._evaluate(), "REVIEW_WEIGHTS_MISMATCH")

    # ------------------------------------------------------------- gate: evidence

    def test_gate_blocks_when_the_ledger_file_is_absent(self) -> None:
        self.ledger_path.unlink()
        self._assert_blocked(self._evaluate(), "LEDGER_MISSING")

    def test_gate_blocks_when_the_manifest_declares_no_ledger(self) -> None:
        self._build_bundle(self._mutated(**{"claim_ledger_path": _DELETE}))
        self._assert_blocked(self._evaluate(), "LEDGER_MISSING")

    def test_gate_blocks_when_the_ledger_is_unparseable(self) -> None:
        self._write_ledger(text="not json at all")
        self._assert_blocked(self._evaluate(), "LEDGER_UNREADABLE")

    def test_gate_blocks_when_the_ledger_belongs_to_another_candidate(self) -> None:
        ledger = self._ledger()
        ledger["candidate_id"] = "a-different-run"
        self._write_ledger(ledger)
        self._retarget()
        self._assert_blocked(self._evaluate(), "LEDGER_IDENTITY_MISMATCH")

    def test_gate_blocks_when_no_claim_substantiates_the_card(self) -> None:
        self._write_ledger(self._ledger("BUSINESS_ASSUMPTION", "UNKNOWN"))
        self._retarget()
        report = self._evaluate()
        self._assert_blocked(report, "LEDGER_INVALID")

    def test_gate_blocks_when_a_receipt_is_missing(self) -> None:
        ledger = self._ledger()
        ledger["claims"][0]["receipt"]["path"] = "paper2skills-vault/papers/missing/receipt.json"
        self._write_ledger(ledger)
        self._retarget()
        self._assert_blocked(self._evaluate(), "LEDGER_INVALID")

    def test_gate_blocks_when_the_ledger_schema_version_is_wrong(self) -> None:
        ledger = self._ledger()
        ledger["schema_version"] = "paper2skills.claim-ledger.v0"
        self._write_ledger(ledger)
        self._retarget()
        self._assert_blocked(self._evaluate(), "LEDGER_INVALID")

    def test_gate_blocks_when_the_ledger_path_escapes_the_repo(self) -> None:
        self._build_bundle(self._mutated(**{"claim_ledger_path": "../../etc/passwd"}))
        self._assert_blocked(self._evaluate(), "LEDGER_PATH_UNSAFE")

    def test_gate_blocks_when_the_ledger_content_changed_after_review(self) -> None:
        ledger = self._ledger()
        ledger["claims"][0]["statement"] = "Rewritten after the reviewer signed off."
        self._write_ledger(ledger)
        self._assert_blocked(self._evaluate(), "LEDGER_CHANGED")

    def test_gate_allows_the_documented_receipt_path_rewrite_only(self) -> None:
        # Mirrors drafts/skill-candidates/recent-journal-20261104-r1: the reviewer
        # signed the candidate-side ledger (receipts relative to the bundle's
        # project-root); the published ledger only got those paths rewritten.
        bundle = self.root / "drafts" / "skill-candidates" / CANDIDATE_ID
        manifest = self._manifest()
        manifest["sync"] = {"ledger_path_rewrite": {"file": "ledger-path-rewrite.json", "claims_rewritten": 1}}
        self._build_bundle(manifest)

        reviewed = self._ledger()
        mirror_rel = self.ledger_path.relative_to(self.root)
        mirror = bundle / "project-root" / mirror_rel
        mirror.parent.mkdir(parents=True, exist_ok=True)
        for claim in reviewed["claims"]:
            receipt = claim["receipt"]["path"]
            target = bundle / "project-root" / receipt
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text('{"status": "observed"}\n', encoding="utf-8")
            claim["receipt"]["path"] = str(Path(receipt).relative_to(f"paper2skills-vault/papers/{DOMAIN_DIR}/{PAPER_ID}"))
        mirror.write_text(json.dumps(reviewed, ensure_ascii=False, indent=2), encoding="utf-8")

        (bundle / "ledger-path-rewrite.json").write_text(
            json.dumps({"candidate_ledger_sha256": sha256_of(mirror), "reason": "回执改为仓库根相对。"}, ensure_ascii=False),
            encoding="utf-8",
        )
        self._retarget_ledger_hash(sha256_of(mirror))
        self.assertTrue(self._evaluate().allowed, self._evaluate().to_dict()["findings"])

    def test_gate_blocks_a_substantive_edit_even_when_a_rewrite_is_declared(self) -> None:
        reviewed = self._ledger()
        reviewed_sha = sha256_text(json.dumps(reviewed, ensure_ascii=False, indent=2))
        bundle = self._build_bundle()
        manifest = json.loads(self.manifest_path.read_text(encoding="utf-8"))
        manifest["review"]["reviewed_snapshot_sha256"]["claim_ledger"] = reviewed_sha
        manifest["sync"] = {"ledger_path_rewrite": {"file": "ledger-path-rewrite.json", "claims_rewritten": 1}}
        self.manifest_path.write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
        (bundle / "ledger-path-rewrite.json").write_text(
            json.dumps({"candidate_ledger_sha256": reviewed_sha}, ensure_ascii=False), encoding="utf-8"
        )
        edited = copy.deepcopy(reviewed)
        edited["claims"][0]["statement"] = "Substantive edit smuggled in as a path rewrite."
        self._write_ledger(edited)
        self._assert_blocked(self._evaluate(), "LEDGER_CHANGED")

    # --------------------------------------------------------------- gate: version

    def test_gate_blocks_when_the_card_changed_after_review(self) -> None:
        self.staged_card.write_text(self._card_text("edited after the review report"), encoding="utf-8")
        self._assert_blocked(self._evaluate(), "CARD_CHANGED")

    def test_gate_falls_back_to_the_artifact_hash_when_no_snapshot_is_recorded(self) -> None:
        self._build_bundle(self._mutated(**{"review.reviewed_snapshot_sha256": _DELETE}))
        self.assertTrue(self._evaluate().allowed, self._evaluate().to_dict()["findings"])
        self.staged_card.write_text(self._card_text("drift"), encoding="utf-8")
        self._assert_blocked(self._evaluate(), "CARD_CHANGED")

    def test_gate_blocks_when_no_card_hash_is_recorded_anywhere(self) -> None:
        self._build_bundle(
            self._mutated(**{"review.reviewed_snapshot_sha256": _DELETE, "artifacts.card.sha256": _DELETE})
        )
        self._assert_blocked(self._evaluate(), "CARD_HASH_MISSING")

    def test_gate_blocks_when_the_card_to_sync_does_not_exist(self) -> None:
        self.staged_card.unlink()
        self._assert_blocked(self._evaluate(), "CARD_MISSING")

    def test_gate_hashes_the_file_sync_will_copy_not_the_published_one(self) -> None:
        self._vault_target().write_text(self._card_text("old published body"), encoding="utf-8")
        self.staged_card.write_text(self._card_text("new unreviewed body"), encoding="utf-8")
        report = self._evaluate()
        self._assert_blocked(report, "CARD_CHANGED")
        self.assertEqual(Path(report.card), self.staged_card)

    def test_gate_blocks_when_a_reviewed_module_changed(self) -> None:
        module_dir = self.root / "paper2skills-code" / DOMAIN_KEY / "gate_contract_case"
        module_dir.mkdir(parents=True)
        model = module_dir / "model.py"
        model.write_text("VALUE = 1\n", encoding="utf-8")
        manifest = self._manifest()
        manifest["artifacts"]["code"] = {
            "model.py": {"path": str(model.relative_to(self.root)), "sha256": sha256_of(model)}
        }
        self._build_bundle(manifest)
        self.assertTrue(self._evaluate().allowed, self._evaluate().to_dict()["findings"])
        model.write_text("VALUE = 2  # edited after review\n", encoding="utf-8")
        self._assert_blocked(self._evaluate(), "CODE_CHANGED")

    # ------------------------------------------------------------------- sync CLI

    def test_sync_refuses_to_copy_a_card_with_no_review_record(self) -> None:
        module = self._load_sync()
        code, _, sent = self._run_sync(module, "--skill", "Skill-Never-Reviewed", "--target", "vault")
        self.assertEqual(code, 2)
        self.assertFalse(self._vault_target().exists())
        self.assertFalse(self._sync_status_path().exists())
        self.assertEqual(sent, [])

    def test_sync_refuses_every_target_including_feishu(self) -> None:
        for target in ("vault", "github", "feishu", "vault,github", "all"):
            with self.subTest(target=target):
                self.staged_card.write_text(self._card_text("changed after the report"), encoding="utf-8")
                module = self._load_sync()
                code, _, sent = self._run_sync(module, "--skill", SKILL_ID, "--domain", DOMAIN_KEY, "--target", target)
                self.assertEqual(code, 2)
                self.assertFalse(self._vault_target().exists())
                self.assertFalse(self._sync_status_path().exists())
                self.assertEqual(sent, [], "feishu webhook must not fire before the gate passes")

    def test_sync_accepts_a_cleanly_reviewed_card(self) -> None:
        module = self._load_sync()
        code, _, sent = self._run_sync(module, "--skill", SKILL_ID, "--domain", DOMAIN_KEY, "--target", "vault")
        self.assertEqual(code, 0, sent)
        self.assertTrue(self._vault_target().exists())
        status = json.loads(self._sync_status_path().read_text(encoding="utf-8"))
        self.assertTrue(status[f"{SKILL_ID}.md"]["vault"]["synced"])

    def test_force_gates_records_the_override_and_proceeds(self) -> None:
        self.staged_card.write_text(self._card_text("changed after the report"), encoding="utf-8")
        module = self._load_sync()
        code, _, _ = self._run_sync(
            module, "--skill", SKILL_ID, "--domain", DOMAIN_KEY, "--target", "vault",
            "--force-gates", "紧急修复：owner 已另行确认",
        )
        self.assertEqual(code, 0)
        status = json.loads(self._sync_status_path().read_text(encoding="utf-8"))
        override = status.get("_gate_override", {}).get(f"{SKILL_ID}.md")
        self.assertIsNotNone(override, "an override must be attributable and durable")
        self.assertEqual(override["reason"], "紧急修复：owner 已另行确认")
        self.assertIn("CARD_CHANGED", override["codes"])

    def test_force_gates_without_a_reason_is_refused(self) -> None:
        module = self._load_sync()
        code, output, _ = self._run_sync(
            module, "--skill", SKILL_ID, "--domain", DOMAIN_KEY, "--target", "vault", "--force-gates", "   ",
            capture=True,
        )
        self.assertEqual(code, 2)
        self.assertFalse(self._vault_target().exists())
        self.assertFalse(self._sync_status_path().exists())

    def test_warn_mode_syncs_but_reports_the_findings(self) -> None:
        self.staged_card.write_text(self._card_text("changed after the report"), encoding="utf-8")
        module = self._load_sync()
        code, output, _ = self._run_sync(
            module, "--skill", SKILL_ID, "--domain", DOMAIN_KEY, "--target", "vault", "--gate", "warn", capture=True
        )
        self.assertEqual(code, 0)
        self.assertIn("CARD_CHANGED", output)
        self.assertTrue(self._vault_target().exists())

    def test_off_mode_skips_the_gate(self) -> None:
        self.staged_card.write_text(self._card_text("changed after the report"), encoding="utf-8")
        module = self._load_sync()
        code, _, _ = self._run_sync(
            module, "--skill", SKILL_ID, "--domain", DOMAIN_KEY, "--target", "vault", "--gate", "off"
        )
        self.assertEqual(code, 0)
        self.assertTrue(self._vault_target().exists())

    def test_check_gate_reports_without_touching_anything(self) -> None:
        self.staged_card.write_text(self._card_text("changed after the report"), encoding="utf-8")
        module = self._load_sync()
        code, output, sent = self._run_sync(module, "--skill", SKILL_ID, "--check-gate", capture=True)
        self.assertEqual(code, 2)
        self.assertIn("CARD_CHANGED", output)
        self.assertFalse(self._vault_target().exists())
        self.assertFalse(self._sync_status_path().exists())
        self.assertEqual(sent, [])

    # ------------------------------------------------- real repo integration reads

    def test_gate_reads_the_canonical_bundle_shape_from_the_repository(self) -> None:
        manifest = REPO_ROOT / "drafts" / "skill-candidates" / "recent-journal-20261104-r1" / "bundle-manifest.json"
        if not manifest.exists():
            self.skipTest("candidate bundle not present in this checkout")
        payload = json.loads(manifest.read_text(encoding="utf-8"))
        report = self.gate.evaluate_review_gate(REPO_ROOT, payload["skill_id"], bundle_path=manifest)
        codes = self._codes(report)
        for structural in (
            "BUNDLE_NOT_FOUND",
            "BUNDLE_UNREADABLE",
            "IDENTITY_MISMATCH",
            "STATE_NOT_REVIEWED",
            "REVIEW_MISSING",
            "REVIEW_NOT_PASSED",
            "REVIEW_DIMENSIONS_MISSING",
            "REVIEW_SCORE_INVALID",
            "REVIEW_TOTAL_MISMATCH",
            "REVIEW_WEIGHTS_MISMATCH",
            "REVIEW_THRESHOLD_WEAKER",
            "LEDGER_MISSING",
            "LEDGER_UNREADABLE",
            "LEDGER_IDENTITY_MISMATCH",
            "LEDGER_PATH_UNSAFE",
            "CARD_MISSING",
            "CARD_HASH_MISSING",
        ):
            self.assertNotIn(structural, codes, f"canonical r1 bundle must satisfy {structural}: {codes}")

    def test_gate_rejects_the_legacy_candidate_bundle_without_a_standard_review(self) -> None:
        bundle = REPO_ROOT / "drafts" / "skill-candidates" / "recent-journal-20261104-r2" / "bundle-manifest.json"
        if not bundle.exists():
            self.skipTest("legacy candidate bundle not present in this checkout")
        payload = json.loads(bundle.read_text(encoding="utf-8"))
        report = self.gate.evaluate_review_gate(REPO_ROOT, payload["skill_id"], bundle_path=bundle)
        self.assertFalse(report.allowed, "legacy verdict shapes must not sync under the restored gate")


if __name__ == "__main__":
    unittest.main()
