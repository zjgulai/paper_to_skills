"""Focused tests for expert seat extraction in /experts/ projection."""

from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
from pathlib import Path


SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "builders" / "experts_view.py"
SPEC = importlib.util.spec_from_file_location("experts_view_under_test", SCRIPT_PATH)
assert SPEC and SPEC.loader
experts_view = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = experts_view
SPEC.loader.exec_module(experts_view)


class ExtractExpertSeatsTests(unittest.TestCase):
    def test_inline_and_block_yaml_forms_are_both_read(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            vault = Path(temp_dir)
            domain = vault / "08-知识图谱"
            domain.mkdir(parents=True)
            (domain / "Skill-Inline.md").write_text(
                "---\nexpert_seats: [AGT-045, AGT-048]\n---\n# Inline\n",
                encoding="utf-8",
            )
            (domain / "Skill-Block.md").write_text(
                "---\nexpert_seats:\n  - AGT-048\n  - AGT-049\n---\n# Block\n",
                encoding="utf-8",
            )

            extracted = experts_view._extract_expert_seats_from_md(vault)

        self.assertEqual(extracted["AGT-045"], ["Skill-Inline"])
        # 顺序按卡片路径排序固定：rglob 原始顺序随文件系统变化，Linux runner 与 macOS 相反
        self.assertEqual(extracted["AGT-048"], ["Skill-Block", "Skill-Inline"])
        self.assertEqual(extracted["AGT-049"], ["Skill-Block"])


if __name__ == "__main__":
    unittest.main()
