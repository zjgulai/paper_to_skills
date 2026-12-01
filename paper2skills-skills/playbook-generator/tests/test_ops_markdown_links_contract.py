"""Local-link integrity contract for the commercial execution TODO."""

from __future__ import annotations

import re
import unittest
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
TODO_PATH = ROOT / "docs" / "ops" / "COMMERCIAL_SITE_EXECUTION_TODO.md"


class OpsMarkdownLinksContractTests(unittest.TestCase):
    def test_every_local_todo_link_resolves_to_an_existing_target(self) -> None:
        document = TODO_PATH.read_text(encoding="utf-8")
        missing: list[str] = []
        for raw_target in re.findall(r"\[[^\]]+\]\(([^)]+)\)", document):
            target = raw_target.split("#", 1)[0]
            if not target or "://" in target or target.startswith(("#", "mailto:")):
                continue
            if not (TODO_PATH.parent / target).resolve().exists():
                missing.append(raw_target)

        self.assertEqual(missing, [])


if __name__ == "__main__":
    unittest.main()
