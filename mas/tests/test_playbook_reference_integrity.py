"""Regression coverage for unconditional links emitted by the Playbook builder."""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest
import yaml


ROOT = Path(__file__).resolve().parents[2]
SCRIPTS = ROOT / "paper2skills-skills" / "playbook-generator" / "scripts"
if str(SCRIPTS) not in sys.path:
    sys.path.insert(0, str(SCRIPTS))

from builders.reference_integrity import (  # noqa: E402
    StaticReferenceIntegrityError,
    validate_static_references,
)
from builders.solutions_data import SOLUTIONS_CATALOG  # noqa: E402
from config.playbooks_data import TOB_PLAYBOOKS  # noqa: E402


def _load_link_checker():
    script = SCRIPTS / "check_internal_links.py"
    spec = importlib.util.spec_from_file_location("check_internal_links_test", script)
    assert spec and spec.loader
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _handbook_map() -> dict[str, list[tuple[str, str]]]:
    path = SCRIPTS / "config" / "skill_handbook_map.yaml"
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    return {
        skill_id: [(item["id"], item["name"]) for item in references]
        for skill_id, references in raw.items()
    }


def test_current_unconditional_static_references_resolve_to_source_targets():
    known_skill_ids = {
        path.stem for path in (ROOT / "paper2skills-vault").rglob("Skill-*.md")
    }

    summary = validate_static_references(
        known_skill_ids=known_skill_ids,
        playbooks=TOB_PLAYBOOKS,
        handbook_map=_handbook_map(),
        solutions=SOLUTIONS_CATALOG,
    )

    assert summary["playbook_targets"] == len(TOB_PLAYBOOKS)
    assert summary["handbook_references"] > 0
    assert summary["solution_skill_references"] > 0


def test_static_reference_contract_reports_each_unknown_target():
    with pytest.raises(StaticReferenceIntegrityError) as captured:
        validate_static_references(
            known_skill_ids={"Skill-Existing"},
            playbooks=[{"id": "pb-existing"}],
            handbook_map={"Skill-Existing": [("pb-missing", "Missing")]},
            solutions=[{"id": "sol-test", "core_skills": ["Skill-Missing"]}],
        )

    message = str(captured.value)
    assert "unknown playbook pb-missing" in message
    assert "unknown core Skill Skill-Missing" in message


def test_generated_html_crawler_distinguishes_runtime_route_from_missing_file(tmp_path):
    checker = _load_link_checker()
    assert checker.DEFAULT_RUNTIME_ROUTES == ()
    (tmp_path / "ok.html").write_text("<p>ok</p>", encoding="utf-8")
    (tmp_path / "index.html").write_text(
        '<a href="ok.html">ok</a>'
        '<a href="missing.html">missing</a>'
        '<a href="/server/session">session</a>',
        encoding="utf-8",
    )

    report = checker.check_internal_links(tmp_path, runtime_routes=("/server/session",))

    assert report["missing_count"] == 1
    assert report["missing"][0]["resolved"] == "missing.html"
    assert report["skipped"]["runtime_route"] == 1

    unexcused = checker.check_internal_links(tmp_path)
    assert unexcused["missing_count"] == 2
    assert unexcused["skipped"].get("runtime_route", 0) == 0
