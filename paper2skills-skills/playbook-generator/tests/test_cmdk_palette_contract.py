"""⌘K 面板的存活契约：markup 里的每个 id 都必须被控制器绑定。

历史缺陷：面板 markup 长期由 page_shell 渲染，但没有任何脚本绑定它——
触发器与 ⌘K 全是死键，页面看起来有搜索、实际没有。这里锁住这一类回归。
"""

from __future__ import annotations

import importlib.util
import re
import sys
import unittest
from pathlib import Path


SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "build_playbook.py"
SPEC = importlib.util.spec_from_file_location("cmdk_palette_build_playbook", SCRIPT_PATH)
assert SPEC and SPEC.loader
build_playbook = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = build_playbook
SPEC.loader.exec_module(build_playbook)


class CmdkPaletteContractTests(unittest.TestCase):
    def setUp(self) -> None:
        self.js = build_playbook.build_cmdk_js()
        self.shell = (
            build_playbook.command_palette_markup()
            + build_playbook.search_trigger()
            + build_playbook.theme_toggle_button()
        )

    def test_every_controller_id_exists_in_the_rendered_markup(self) -> None:
        looked_up = {
            m for m in re.findall(r"getElementById\('([^']+)'\)", self.js)
            if not m.startswith("cmdk-opt-")
        }
        rendered = set(re.findall(r'id="([^"]+)"', self.shell))
        self.assertTrue(looked_up, "the palette controller must look up element ids")
        self.assertEqual(
            sorted(looked_up - rendered), [],
            "控制器查找的元素 id 不在 shell markup 里（死键回归）",
        )

    def test_controller_is_shipped_in_the_same_asset_as_the_legacy_search(self) -> None:
        asset = build_playbook.build_search_asset()
        self.assertIn(build_playbook.build_search_js().strip(), asset)
        self.assertIn("cmdk-input", asset)
        for hook in ("metaKey", "ctrlKey", "data-open-cmdk", "aria-activedescendant"):
            with self.subTest(hook=hook):
                self.assertIn(hook, self.js)

    def test_palette_shell_marks_the_combobox_relationship(self) -> None:
        for attr in ('role="combobox"', 'aria-controls="cmdk-list"', 'aria-expanded="false"'):
            with self.subTest(attr=attr):
                self.assertIn(attr, build_playbook.command_palette_markup())
        self.assertIn('role="listbox"', build_playbook.command_palette_markup())

    def test_legacy_overlay_fails_closed_where_the_palette_takes_over(self) -> None:
        # shell 页面不再渲染 #global-search / #search-results；旧脚本必须自行退出，
        # 而图谱页那份模板仍然带着这两个元素。
        self.assertIn(
            "if (!input || !box || !window.PLAYBOOK_DATA) return;",
            build_playbook.build_search_js(),
        )
        shell = build_playbook.html_page("t", "<p>x</p>")
        self.assertNotIn('id="global-search"', shell)
        self.assertNotIn('id="search-results"', shell)
        self.assertIn('id="cmdk-list"', shell)

    def test_workbench_home_opens_the_palette_instead_of_a_dead_input(self) -> None:
        page = build_playbook.render_workbench_home(
            skill_count=1660, domain_count=25, edge_count=11879, node_count=59,
            playbook_count=37, workflow_count=32, domain_rows=[], build_date="2026-12-11",
        )
        self.assertIn("data-open-cmdk", page)
        self.assertNotIn('id="global-search"', page)


if __name__ == "__main__":
    unittest.main()
