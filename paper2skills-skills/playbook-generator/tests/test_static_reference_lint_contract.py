"""Contract tests for the head asset declaration and the static-reference lint.

Both halves are needed: the site used to ship no icon reference at all, so every
browser probed /favicon.ico and got a 404, and the link gate could not see it
because it only checked a/form/link/script. The same gate also skipped every
absolute URL, which hid the builder's own og:image and twitter:image refs.
"""

from __future__ import annotations

import importlib.util
import sys
import tempfile
import unittest
import xml.etree.ElementTree as ET
from pathlib import Path


SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
CHECKER_PATH = SCRIPTS_DIR / "check_internal_links.py"
REPO_ROOT = SCRIPTS_DIR.parents[2]
GRAPH_SCRIPTS_DIR = REPO_ROOT / "paper2skills-skills" / "paper-skills-graph" / "scripts"
for _p in (str(REPO_ROOT), str(SCRIPTS_DIR), str(GRAPH_SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

SPEC = importlib.util.spec_from_file_location("check_internal_links_under_test", CHECKER_PATH)
assert SPEC and SPEC.loader
checker = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = checker
SPEC.loader.exec_module(checker)

from builders.page_shell import FAVICON_SVG, favicon_tags, html_page  # noqa: E402

SITE_HOST = "skill.sagegogo.com"


def _write(root: Path, rel: str, text: str) -> Path:
    target = root / rel
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text(text, encoding="utf-8")
    return target


class FaviconDeclarationTests(unittest.TestCase):
    def test_svg_is_wellformed_and_carries_both_theme_token_colors(self) -> None:
        ET.fromstring(FAVICON_SVG)
        # Light --accent / --panel and dark --accent / --panel from css_builder.
        for token in ("#586B9F", "#FFFFFF", "#8A9FD3", "#242F4D"):
            self.assertIn(token, FAVICON_SVG)

    def test_html_page_head_declares_one_icon(self) -> None:
        page = html_page("标题", "<main></main>", nav="../")
        self.assertEqual(page.count('rel="icon"'), 1)
        self.assertIn('<link rel="icon" type="image/svg+xml" href="../assets/favicon.svg">', page)

    def test_tags_resolve_relative_to_page_depth(self) -> None:
        self.assertTrue(favicon_tags("").endswith('href="assets/favicon.svg">'))
        self.assertIn('href="../../assets/favicon.svg"', favicon_tags("../../"))


class SameOriginReferenceTests(unittest.TestCase):
    def setUp(self) -> None:
        self._tmp = tempfile.TemporaryDirectory()
        self.root = Path(self._tmp.name)
        self.addCleanup(self._tmp.cleanup)

    def _page(self, body: str) -> Path:
        return _write(
            self.root,
            "index.html",
            "<!doctype html><html lang=\"zh-CN\"><head>"
            f'<meta property="og:url" content="https://{SITE_HOST}/">'
            f"{body}</head><body></body></html>",
        )

    def test_dead_same_origin_absolute_asset_is_reported(self) -> None:
        self._page(
            f'<meta property="og:image" content="https://{SITE_HOST}/assets/missing.svg">'
        )
        report = checker.check_internal_links(self.root)
        self.assertEqual(report["missing_count"], 1)
        self.assertEqual(report["missing"][0]["kind"], "meta.og:image")
        self.assertEqual(report["missing"][0]["resolved"], "assets/missing.svg")
        self.assertEqual(report["same_origin_absolute_checked"], 1)

    def test_existing_same_origin_absolute_asset_passes(self) -> None:
        _write(self.root, "assets/present.svg", "<svg/>")
        self._page(
            f'<meta property="og:image" content="https://{SITE_HOST}/assets/present.svg">'
        )
        report = checker.check_internal_links(self.root)
        self.assertEqual(report["missing_count"], 0)
        self.assertEqual(report["same_origin_absolute_checked"], 1)

    def test_foreign_host_reference_stays_out_of_scope(self) -> None:
        self._page('<meta property="og:image" content="https://elsewhere.example/a.svg">')
        report = checker.check_internal_links(self.root)
        self.assertEqual(report["missing_count"], 0)
        self.assertEqual(report["same_origin_absolute_checked"], 0)
        self.assertEqual(report["skipped"].get("external"), 1)

    def test_dead_relative_link_reference_still_reported(self) -> None:
        self._page('<link rel="icon" type="image/svg+xml" href="assets/absent.svg">')
        report = checker.check_internal_links(self.root)
        self.assertEqual(report["missing_count"], 1)
        self.assertEqual(report["missing"][0]["kind"], "link.href")

    def test_page_without_declared_origin_keeps_absolute_urls_external(self) -> None:
        _write(
            self.root,
            "index.html",
            "<!doctype html><html><head>"
            f'<meta property="og:image" content="https://{SITE_HOST}/assets/any.svg">'
            "</head><body></body></html>",
        )
        report = checker.check_internal_links(self.root)
        self.assertEqual(report["same_origin_absolute_checked"], 0)
        self.assertEqual(report["missing_count"], 0)


class BuiltHeadReferenceTests(unittest.TestCase):
    """The gate must reject the exact reference shape the builder emits."""

    def test_generated_icon_reference_is_gated_like_any_other_asset(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            _write(root, "index.html", html_page("Skill 标题", "<main></main>", nav=""))
            missing_before = {
                item["resolved"] for item in checker.check_internal_links(root)["missing"]
            }
            self.assertIn("assets/favicon.svg", missing_before)

            _write(root, "assets/favicon.svg", FAVICON_SVG)
            missing_after = {
                item["resolved"] for item in checker.check_internal_links(root)["missing"]
            }
            self.assertNotIn("assets/favicon.svg", missing_after)


if __name__ == "__main__":
    unittest.main()
