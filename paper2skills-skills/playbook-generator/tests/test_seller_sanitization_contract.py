"""Public supply exports must not corrupt internal identity or code."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[3]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from paper2skills_common.outbound import (  # noqa: E402
    CONTRACT_RELATIVE_PATH,
    PUBLIC_FIELDS,
    REPLACEMENTS,
    check_outbound,
    clean_text,
    export_catalog,
    load_rules,
    violations,
)


def make_contract(tmp_path: Path) -> Path:
    patterns = {
        "RULE-SPECIALIST-SEAT-ID": r"\bAGT-\d+\b",
        "RULE-MANAGEMENT-SEAT-ID": r"\bMGT-\d+\b",
        "RULE-DUTY-SLOT-ID": r"\bDUTY-[A-Z0-9-]+\b",
        "RULE-BVS-CODE": r"\bBVS-\d+\b",
        "RULE-CVS-CODE": r"\bCVS-\d+\b",
        "RULE-KNOWLEDGE-TIER": r"\bK[0-8](?:[–-]K[0-8])?\b",
        "RULE-INTERNAL-SOURCE-REPO": r"\bpaper2skills\b",
        "RULE-REAL-ASIN-LITERAL": r"\bB0[A-Z0-9]{8}\b",
    }
    spec = {
        "contract": "fixture-seller-rules", "contract_version": "1.0",
        "rules": [{"rule_id": rule_id, "pattern": patterns.get(rule_id, r"NEVER-MATCH"),
                   "flags": ""} for rule_id in REPLACEMENTS],
        "clean_samples": [{"id": "clean", "sample_text": "方法参考"}],
        "blocked_samples": [{"id": "seat", "sample_text": "AGT-001",
                             "expected_rule_ids": ["RULE-SPECIALIST-SEAT-ID"]}],
    }
    path = tmp_path / "contract.json"
    path.write_text(json.dumps(spec), encoding="utf-8")
    return path


def make_build(tmp_path: Path) -> Path:
    build = tmp_path / "playbook"
    (build / "assets").mkdir(parents=True)
    source = {"skill_id": "Skill-K0-K8-Example", "title": "K0–K8 准入",
              "algorithm_summary": "AGT-001 与 MGT-002 用 DUTY-AGT-005-01/BVS-01/CVS-03，"
                                   "Momcozy B0ABC12345 /Users/example/private.md",
              "domain_key": "knowledge_graph", "problem_solved": "paper2skills 方法",
              "business_scenarios": ["独立复核"], "inputs": ["市场"], "outputs": ["报告"],
              "papers": ["arXiv:2301.00001"],
              "path": "paper2skills-vault/x/Skill-K0-K8-Example.md",
              "code_preview": 'print("AGT-001")',
              "relations": {"prerequisites": ["Skill-Base"]}}
    (build / "assets/playbook-data.json").write_text(
        json.dumps({"skills": [source]}), encoding="utf-8")
    (build / "build-report.json").write_text(json.dumps({"skill_pages": 1}), encoding="utf-8")
    (build / "index.html").write_text('<a href="Skill-K0-K8-Example.html">内部页面</a>', encoding="utf-8")
    return build


def test_sage_contract_positive_and_negative_fixtures() -> None:
    path = ROOT / CONTRACT_RELATIVE_PATH
    if not path.is_file():
        # 真源缺失默认 fail-fast：CI 里跑不到这条就等于没有跨仓漂移门禁，
        # 只有显式声明且非 CI 才允许降级为 skip（本地无 Sage checkout 调试用）。
        if os.environ.get("CI") or os.environ.get("P2S_ALLOW_MISSING_SAGE_CONTRACT") != "1":
            pytest.fail(f"Sage sanitization contract unavailable: {path}")
        pytest.skip("P2S_ALLOW_MISSING_SAGE_CONTRACT=1 outside CI")
    rules, metadata = load_rules(path)
    assert metadata["sage_rule_count"] == 24
    assert metadata["fixture_count"] == 39
    sample = ("DUTY-AGT-005-01 K0–K8 Momcozy ORV-20261224-A1 FLOW-SELLER-REPLENISH "
              "SKILL-MGT-01-X SRC-042 cost_micros MCP")
    assert not violations(clean_text(sample, rules), rules)


def test_export_preserves_sources_and_emits_clean_reference_only_catalog(tmp_path: Path) -> None:
    contract, build = make_contract(tmp_path), make_build(tmp_path)
    before = {path: path.read_bytes() for path in build.rglob("*") if path.is_file()}
    out = tmp_path / "outbound"
    result = export_catalog(tmp_path, build, out, contract)
    assert result["violations"] == 0
    assert check_outbound(tmp_path, contract)["result"] == "pass"
    release = out / "releases" / result["release_id"]
    catalog = json.loads((release / "public/catalog.json").read_text())
    record = catalog["records"][0]
    assert set(record) == {"id", *PUBLIC_FIELDS}
    assert record["id"].startswith("skill-")
    assert "code_preview" not in record and "relations" not in record and "path" not in record
    assert catalog["state"] == "preparing" and catalog["usage"] == "reference_only"
    assert all(path.read_bytes() == raw for path, raw in before.items())
    assert "Skill-K0-K8-Example" in (release / "internal/source-map.json").read_text()
    assert "/Users/" not in (release / "public/catalog.json").read_text()
    assert not any(violations(path.read_text(), load_rules(contract)[0])
                   for path in (release / "public").iterdir())
    assert export_catalog(tmp_path, build, out, contract)["release_id"] == result["release_id"]


def test_export_rejects_source_overlap_and_output_symlink(tmp_path: Path) -> None:
    contract, build = make_contract(tmp_path), make_build(tmp_path)
    with pytest.raises(ValueError, match="isolated outbound"):
        export_catalog(tmp_path, build, build, contract)
    (tmp_path / "elsewhere").mkdir()
    (tmp_path / "outbound").symlink_to(tmp_path / "elsewhere", target_is_directory=True)
    with pytest.raises(ValueError, match="symlinks"):
        export_catalog(tmp_path, build, tmp_path / "outbound", contract)


def test_missing_or_drifted_contract_fails_closed(tmp_path: Path) -> None:
    contract, build = make_contract(tmp_path), make_build(tmp_path)
    assert check_outbound(tmp_path, tmp_path / "missing.json")["result"] == "blocked"
    export_catalog(tmp_path, build, tmp_path / "outbound", contract)
    spec = json.loads(contract.read_text())
    spec["contract_version"] = "2.0"
    contract.write_text(json.dumps(spec), encoding="utf-8")
    assert check_outbound(tmp_path, contract)["result"] == "blocked"


def test_tampered_public_release_is_rejected(tmp_path: Path) -> None:
    contract, build = make_contract(tmp_path), make_build(tmp_path)
    result = export_catalog(tmp_path, build, tmp_path / "outbound", contract)
    page = tmp_path / "outbound/releases" / result["release_id"] / "public/index.html"
    page.write_text("AGT-999", encoding="utf-8")
    assert check_outbound(tmp_path, contract)["result"] == "blocked"
    with pytest.raises(ValueError, match="immutable"):
        export_catalog(tmp_path, build, tmp_path / "outbound", contract)


def test_count_mismatch_cannot_issue_manifest(tmp_path: Path) -> None:
    contract, build = make_contract(tmp_path), make_build(tmp_path)
    (build / "build-report.json").write_text('{"skill_pages":2}', encoding="utf-8")
    with pytest.raises(ValueError, match="count"):
        export_catalog(tmp_path, build, tmp_path / "outbound", contract)
    assert not (tmp_path / "outbound/manifest.json").exists()
