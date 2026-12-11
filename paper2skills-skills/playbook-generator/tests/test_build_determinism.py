"""Focused behavioral tests for deterministic build metadata."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import sys
import tempfile
import unittest
from datetime import datetime
from pathlib import Path
from subprocess import CompletedProcess
from types import SimpleNamespace
from unittest.mock import call, patch


SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "build_playbook.py"
SPEC = importlib.util.spec_from_file_location("build_playbook_under_test", SCRIPT_PATH)
assert SPEC and SPEC.loader
build_playbook = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = build_playbook
SPEC.loader.exec_module(build_playbook)


class BuildDeterminismTests(unittest.TestCase):
    def test_source_date_epoch_resolves_to_one_utc_build_time(self) -> None:
        with patch.dict(os.environ, {"SOURCE_DATE_EPOCH": "1"}):
            explicit = build_playbook.resolve_build_time("946684800")
            from_environment = build_playbook.resolve_build_time()

        self.assertEqual(explicit, datetime(2000, 1, 1, 0, 0, 0))
        self.assertEqual(from_environment, datetime(1970, 1, 1, 0, 0, 1))

    def test_invalid_source_date_epoch_fails_closed(self) -> None:
        for invalid in ("", "-1", "not-a-timestamp", "1.5"):
            with self.subTest(invalid=invalid):
                with self.assertRaisesRegex(ValueError, "SOURCE_DATE_EPOCH"):
                    build_playbook.resolve_build_time(invalid)

    def test_homepage_freshness_uses_the_controlled_build_date(self) -> None:
        page = build_playbook.render_workbench_home(
            skill_count=0,
            domain_count=0,
            edge_count=0,
            node_count=0,
            playbook_count=0,
            workflow_count=0,
            domain_rows=[],
            build_date="2000-01-01",
        )

        self.assertIn("构建于 <code>2000-01-01</code>", page)

    def test_monthly_digest_uses_the_controlled_build_month(self) -> None:
        skill = SimpleNamespace(
            created="2000-02-10",
            domain_dir="01-因果推断",
            skill_id="Skill-Controlled-Time",
            problem_solved="Controlled build timestamp",
            algorithm_summary="",
            title="Controlled Time",
        )
        with tempfile.TemporaryDirectory() as temp_dir:
            output = Path(temp_dir)
            build_playbook._generate_monthly_skill_digest(
                [skill],
                output,
                "20000215120000",
            )
            digest = json.loads(
                (output / "assets" / "monthly-digest.json").read_text(
                    encoding="utf-8"
                )
            )

        self.assertEqual(digest["month"], "2000-02")
        self.assertEqual(digest["new_skill_count"], 1)

    def test_search_keywords_are_sorted_deduplicated_before_limit(self) -> None:
        tags = ["Zulu alpha", "BRAVO alpha"]
        problem_solved = "charlie bravo delta echo foxtrot golf hotel india juliet kilo lima mike november oscar papa quebec romeo sierra tango uniform victor whiskey xray yankee zulu alpha beta gamma"

        keywords = build_playbook.build_search_keywords(tags, problem_solved)

        expected = sorted({
            "zulu", "alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf",
            "hotel", "india", "juliet", "kilo", "lima", "mike", "november", "oscar",
            "papa", "quebec", "romeo", "sierra", "tango", "uniform", "victor", "whiskey",
            "xray", "yankee", "beta", "gamma",
        })[:30]
        self.assertEqual(keywords, expected)
        self.assertEqual(keywords, sorted(keywords))
        self.assertLessEqual(len(keywords), 30)

    def test_provenance_uses_null_git_fields_and_source_hash_without_absolute_paths(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            source = Path(temp_dir) / "generator.py"
            source.write_text("print('generator')\n", encoding="utf-8")

            provenance = build_playbook.build_provenance(source, Path(temp_dir))

        self.assertEqual(provenance["vcs_state"], "unavailable")
        self.assertIsNone(provenance["commit"])
        self.assertIsNone(provenance["branch"])
        self.assertIsNone(provenance["dirty"])
        self.assertEqual(provenance["generator_sha256"], hashlib.sha256(b"print('generator')\n").hexdigest())
        self.assertNotIn(temp_dir, repr(provenance))

    def test_provenance_maps_git_evidence_without_local_paths(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            root = Path(temp_dir)
            source = root / "generator.py"
            source.write_text("print('generator')\n", encoding="utf-8")
            with patch.object(
                build_playbook.subprocess,
                "run",
                side_effect=[
                    CompletedProcess(["git", "rev-parse", "HEAD"], 0, "abc123\n"),
                    CompletedProcess(["git", "rev-parse", "--abbrev-ref", "HEAD"], 0, "main\n"),
                    CompletedProcess(["git", "status", "--porcelain"], 0, " M changed.py\n"),
                ],
            ) as run:
                provenance = build_playbook.build_provenance(source, root)

        self.assertEqual(provenance["vcs_state"], "git")
        self.assertEqual(provenance["commit"], "abc123")
        self.assertEqual(provenance["branch"], "main")
        self.assertIs(provenance["dirty"], True)
        self.assertEqual(provenance["generator_sha256"], hashlib.sha256(b"print('generator')\n").hexdigest())
        self.assertNotIn(temp_dir, repr(provenance))
        self.assertEqual(
            run.call_args_list,
            [
                call(["git", "rev-parse", "HEAD"], cwd=root, text=True, stdout=build_playbook.subprocess.PIPE, stderr=build_playbook.subprocess.DEVNULL, check=True),
                call(["git", "rev-parse", "--abbrev-ref", "HEAD"], cwd=root, text=True, stdout=build_playbook.subprocess.PIPE, stderr=build_playbook.subprocess.DEVNULL, check=True),
                call(["git", "status", "--porcelain"], cwd=root, text=True, stdout=build_playbook.subprocess.PIPE, stderr=build_playbook.subprocess.DEVNULL, check=True),
            ],
        )


if __name__ == "__main__":
    unittest.main()
