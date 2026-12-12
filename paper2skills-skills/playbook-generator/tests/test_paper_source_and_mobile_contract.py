"""Contract tests for the 2026-12-13 detail-page defect batch (D-1 layout, D-6 papers).

Three conditions that were measured broken on 2026-12-13 and must stay fixed:

1. A fabricated arXiv id reached the page as a live link. `Skill-Sequential-AB-Testing`
   carries `source: arxiv:1969.0001` for work that predates arXiv (Wald 1945,
   O'Brien & Fleming 1979); it is the only impossible-shape id among the 1,366
   extracted corpus-wide, and an arxiv.org link for it points at nothing.
2. The empty paper-source state promised links and then sent the reader to an
   unpublished vault path ("请查看原始 Skill 卡片"), which is a dead end on the site.
3. The 390px topbar overflowed by 12px: hamburger 42 + brand 155 + topbar-right 206
   = 403, the trigger alone holding a 17-character label inside `min(260px, 24vw)`.

Tap-target sizing is split across two mechanisms and the tests say which is which.
The search trigger carries `min-height: 44px` in the `(max-width: 680px)` block, so
its height is assertable from the stylesheet and was re-measured in a real viewport.
The rest of the coarse-pointer guard (`.breadcrumbs a`, `.skill-toc a`, `.copy-btn`)
is asserted from the stylesheet only — headless desktop Chromium reports
`(pointer: coarse) == false`, so those selectors' runtime heights cannot be exercised
here. That limitation is recorded in the receipt rather than papered over with a
fake green.
"""

from __future__ import annotations

import html
import re
import sys
import unittest
from pathlib import Path
from unittest import mock

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
REPO_ROOT = SCRIPTS_DIR.parents[2]
GRAPH_SCRIPTS_DIR = REPO_ROOT / "paper2skills-skills" / "paper-skills-graph" / "scripts"
for _p in (str(REPO_ROOT), str(SCRIPTS_DIR), str(GRAPH_SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from builders import page_shell  # noqa: E402
from builders.css_builder import build_css  # noqa: E402
from builders.skill_parser import extract_papers, is_arxiv_id  # noqa: E402

DISCLAIMER = "论文链接用于核验方法来源"
EMPTY_STATE = "本卡未登记论文来源"
_COMMENT_RE = re.compile(r"/\*.*?\*/", re.DOTALL)


def _media_block(css: str, query: str) -> str:
    """Body of the first `@media <query> { ... }` block, braces matched, comments stripped."""
    start = css.find(f"@media {query}")
    assert start >= 0, f"@media {query} not found"
    open_brace = css.index("{", start)
    depth = 0
    for i in range(open_brace, len(css)):
        if css[i] == "{":
            depth += 1
        elif css[i] == "}":
            depth -= 1
            if depth == 0:
                return _COMMENT_RE.sub("", css[open_brace + 1 : i])
    raise AssertionError(f"unbalanced braces in @media {query}")


class ArxivIdGateTests(unittest.TestCase):
    def test_fabricated_placeholder_is_rejected(self) -> None:
        self.assertFalse(is_arxiv_id("1969.0001"), "month 69 cannot be an arXiv YYMM")

    def test_real_ids_are_accepted(self) -> None:
        for value in ("2501.08974", "1502.01592", "2007.0401", "1211.4764"):
            self.assertTrue(is_arxiv_id(value), value)

    def test_impossible_months_and_bad_lengths_are_rejected(self) -> None:
        for value in ("2013.1234", "2007.040", "2007.040123", "abcd.1234", "20071.0401"):
            self.assertFalse(is_arxiv_id(value), value)

    def test_extract_papers_drops_the_fake_id_but_keeps_real_ones(self) -> None:
        text = "arXiv：1969.0001 与 2501.08974 以及 1502.01592"
        self.assertEqual(extract_papers(text), ["1502.01592", "2501.08974"])

    def test_extract_papers_still_caps_at_twelve(self) -> None:
        ids = " ".join(f"20{10 + i // 12}.{2000 + i:05d}" for i in range(20))
        self.assertEqual(len(extract_papers(ids)), 12)


class PaperSourceRenderingTests(unittest.TestCase):
    def setUp(self) -> None:
        page_shell._paper_titles.cache_clear()

    def tearDown(self) -> None:
        page_shell._paper_titles.cache_clear()

    def test_empty_state_does_not_promise_links_or_point_at_the_vault(self) -> None:
        rendered = page_shell.render_paper_sources([])
        self.assertIn(EMPTY_STATE, rendered)
        self.assertNotIn("arxiv.org", rendered)
        self.assertNotIn(DISCLAIMER, rendered)
        self.assertNotIn("原始 Skill 卡片", rendered)

    def test_disclaimer_appears_only_when_there_are_links(self) -> None:
        self.assertIn(DISCLAIMER, page_shell.render_paper_sources(["2501.08974"]))

    def test_local_title_is_used_as_link_text_with_the_id_as_secondary(self) -> None:
        titles = page_shell._paper_titles()
        self.assertTrue(titles, "local-paper-titles.json must be readable at build time")
        paper_id = next(iter(titles))
        rendered = page_shell.render_paper_sources([paper_id])
        self.assertIn(f"https://arxiv.org/abs/{paper_id}", rendered)
        self.assertIn(html.escape(titles[paper_id]), rendered)
        self.assertIn(f"<span class='muted'>{paper_id}</span>", rendered)

    def test_bare_id_is_the_fallback_when_no_local_title_exists(self) -> None:
        with mock.patch.object(page_shell, "_paper_titles", lambda: {}):
            rendered = page_shell.render_paper_sources(["2501.08974"])
        self.assertIn("https://arxiv.org/abs/2501.08974", rendered)
        self.assertNotIn("<span class='muted'>", rendered)

    def test_a_non_id_item_is_rendered_as_text_without_a_link(self) -> None:
        rendered = page_shell.render_paper_sources(["Wald, A. 1945"])
        self.assertNotIn("arxiv.org", rendered)
        self.assertIn("Wald, A. 1945", rendered)

    def test_missing_title_file_degrades_instead_of_raising(self) -> None:
        page_shell._paper_titles.cache_clear()
        with mock.patch.object(page_shell, "BASE_DIR", Path("/nonexistent-p2s-root")):
            self.assertEqual(page_shell._paper_titles(), {})
            self.assertIn("arxiv.org/abs/2501.08974", page_shell.render_paper_sources(["2501.08974"]))


class MobileTopbarCssTests(unittest.TestCase):
    def setUp(self) -> None:
        self.css = build_css()
        self.narrow = _media_block(self.css, "(max-width: 680px)")
        self.coarse = _media_block(self.css, "(pointer: coarse)")

    def test_narrow_viewport_trigger_is_icon_only(self) -> None:
        rule = re.search(r"\.search-trigger \{([^}]*)\}", self.narrow)
        self.assertIsNotNone(rule, "no .search-trigger rule inside the 680px block")
        body = rule.group(1)
        self.assertIn("width: 44px", body)
        self.assertIn("background-position: center", body)
        self.assertRegex(self.narrow, r"\.search-trigger span[^}]*display: none")
        self.assertRegex(self.narrow, r"\.search-trigger \.kbd[^}]*display: none")

    def test_narrow_viewport_trigger_height_is_guarded_without_coarse_pointer(self) -> None:
        """Headless desktop reports (pointer: coarse) == false, so a coarse-only
        min-height cannot be measured here. The narrow-viewport block must carry it
        too, otherwise the ticket's `clientHeight >= 44` acceptance is unverifiable."""
        rule = re.search(r"\.search-trigger \{([^}]*)\}", self.narrow)
        self.assertIn("min-height: 44px", rule.group(1))

    def test_wide_viewport_keeps_the_labelled_trigger(self) -> None:
        wide = re.search(r"\.search-trigger, #global-search \{([^}]*)\}", self.css)
        self.assertIsNotNone(wide)
        self.assertIn("width: min(260px, 24vw)", wide.group(1))

    def test_coarse_block_covers_breadcrumb_and_toc_links(self) -> None:
        selector_list = re.search(r"([^{]*)\{\s*min-height: 44px", self.coarse)
        self.assertIsNotNone(selector_list)
        selectors = selector_list.group(1)
        for needed in (".breadcrumbs a", ".skill-toc a", ".search-trigger", ".copy-btn"):
            self.assertIn(needed, selectors, f"{needed} missing from the 44px guard")

    def test_breadcrumb_links_are_blockified_so_min_height_actually_applies(self) -> None:
        """min-height is a no-op on a pure inline element; without this the guard is fake."""
        self.assertRegex(self.coarse, r"\.breadcrumbs a \{[^}]*display: inline-flex")

    def test_the_only_sub_44_override_is_the_documented_tag_exception(self) -> None:
        overrides = re.findall(r"([^{}]+)\{[^}]*min-height: (\d+)px", self.coarse)
        small = [(sel.strip(), int(px)) for sel, px in overrides if int(px) < 44]
        self.assertEqual(
            small,
            [(".tag", 32)],
            "only .tag (a label, not a control) may sit below 44px on coarse pointers",
        )


class ChipContrastAndCodeSurfaceTests(unittest.TestCase):
    """2026-12-13 D-3/D-4/D-5/D-9 batch. Measured facts these lock in:

    - D9: no pre-existing border token reached WCAG 3:1 against its theme background
      (--line 1.11/1.19, --line-strong 1.38/1.69, --line-accent 1.80/3.13 light/dark),
      so a dedicated token was added and the chip family must use it.
    - D3: the detail column's 620px is the 74ch prose measure, not wasted space
      (main 622 + aside 340 + 162 gap = 1124 measured at 1440); the real defect was
      an unannounced horizontal scroll (scrollWidth 992 > clientWidth 620), hence a
      visible scrollbar rather than a width change.
    - D4: "完整显示" contradicted a 440px window; wording must stay truthful.
    - D5: the slug under H1 duplicated the breadcrumb's last level.
    """

    def setUp(self) -> None:
        self.css = build_css()
        self.shell_src = (SCRIPTS_DIR / "builders" / "page_shell.py").read_text()

    def test_chip_family_uses_the_dedicated_border_token(self) -> None:
        for selector in (r"\.skill-toc a \{", r"\.tag \{", r"\.tag\.topic \{",
                         r"\.skill-domain-chip \{", r"\.wf-skill-chip \{", r"\.agent-skill-chip \{"):
            rule = re.search(selector + r"([^}]*)\}", self.css)
            self.assertIsNotNone(rule, selector)
            self.assertIn("var(--chip-line)", rule.group(1), f"{selector} not on --chip-line")

    def test_chip_line_token_exists_in_both_themes(self) -> None:
        light = self.css.index(":root")
        dark = self.css.index('[data-theme="dark"]')
        self.assertIn("--chip-line:", self.css[light:dark])
        self.assertIn("--chip-line:", self.css[dark:])

    def test_tag_hover_does_not_retreat_below_its_resting_border(self) -> None:
        """D9 follow-up. Once `.tag` sat on --chip-line (3.05:1 light / 3.93:1 dark against
        its own theme background), the pre-existing hover of --line-strong became the
        *weaker* state: 1.23:1 on --panel-3 in light, 1.41:1 in dark. Hovering therefore
        erased the border it was supposed to emphasise. The sibling chips
        (.wf-skill-chip, .agent-skill-chip, .bz-chip) already hover to --accent
        (4.27:1 / 3.69:1), so .tag follows that convention rather than adding a token.
        """
        rule = re.search(r"\.tag:hover \{([^}]*)\}", self.css)
        self.assertIsNotNone(rule, "no .tag:hover rule")
        self.assertIn("border-color: var(--accent)", rule.group(1))
        self.assertNotIn("border-color: var(--line-strong)", rule.group(1))

    def test_code_preview_announces_itself_with_a_visible_scrollbar(self) -> None:
        self.assertIn(".code-preview::-webkit-scrollbar-thumb", self.css)
        self.assertRegex(self.css, r"\.code-preview \{[^}]*scrollbar-color:")

    def test_code_meta_wording_is_truthful_about_the_window(self) -> None:
        self.assertNotIn("完整显示", self.shell_src)
        self.assertIn("窗口内滚动查看", self.shell_src)

    def test_detail_header_does_not_repeat_the_breadcrumb_slug(self) -> None:
        self.assertNotIn("skill-skill-id", self.shell_src)
        self.assertNotIn(".skill-skill-id", self.css)


if __name__ == "__main__":
    unittest.main()