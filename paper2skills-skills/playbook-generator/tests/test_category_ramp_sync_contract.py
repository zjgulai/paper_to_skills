"""Contract tests guarding DESIGN.md §1.7's colour-distance guarantee.

Two ways that guarantee dies silently, both measured on 2026-12-13:

1. The ramp existed in three hand-maintained copies (`site_config.CATEGORY_RAMP`,
   a light block and a dark block inside `css_builder`'s CSS literal). Editing or
   reordering one side left the others behind, and no gate compared them — build,
   token lint, link gate and the contract suite all stayed green (ADR-2026-12-13 §2.1/§2.2).
2. `.grid` reaches a 5th column four pixels earlier than anyone would notice, and at
   5 columns the joint hue floor across reachable tiers drops to 28.56° < 30° for
   *every* permutation of the 12-colour ramp (DESIGN.md §1.7.4).

These tests make both conditions loud instead of silent.
"""

from __future__ import annotations

import re
import sys
import unittest
from collections import defaultdict
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parents[1] / "scripts"
REPO_ROOT = SCRIPTS_DIR.parents[2]
GRAPH_SCRIPTS_DIR = REPO_ROOT / "paper2skills-skills" / "paper-skills-graph" / "scripts"
for _p in (str(REPO_ROOT), str(SCRIPTS_DIR), str(GRAPH_SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from builders import css_builder  # noqa: E402
from builders.css_builder import build_css  # noqa: E402
from builders.site_config import (  # noqa: E402
    CATEGORY_RAMP,
    CATEGORY_RAMP_DARK,
    CATEGORY_TINTS,
    ramp_var,
)

CSS_BUILDER_SOURCE = (SCRIPTS_DIR / "builders" / "css_builder.py").read_text(encoding="utf-8")

# `--domain-N` declarations the stylesheet carries, read back out of the built CSS.
_DOMAIN_DECL_RE = re.compile(r"^  --domain-(\d+): (#[0-9A-Fa-f]{6});$", re.MULTILINE)
# A hand-copied ramp value inside the builder source is the second truth we refuse to keep.
# Deliberately not anchored to a quote: the shape that regressed was a line inside a
# triple-quoted CSS literal, i.e. reachable only across a newline from the opening """.
_HAND_COPIED_DECL_RE = re.compile(r"--domain-\d+:[ \t]*#[0-9A-Fa-f]{6}")


def _declarations(css: str) -> dict[int, list[str]]:
    by_slot: dict[int, list[str]] = defaultdict(list)
    for slot, value in _DOMAIN_DECL_RE.findall(css):
        by_slot[int(slot)].append(value.upper())
    return dict(by_slot)


def _blocks(css: str) -> list[list[str]]:
    """Every contiguous `--domain-1 … --domain-12` run, in document order."""
    blocks: list[list[str]] = []
    current: list[str] = []
    for slot, value in _DOMAIN_DECL_RE.findall(css):
        if int(slot) == 1 and current:
            blocks.append(current)
            current = []
        current.append(value.upper())
    if current:
        blocks.append(current)
    return blocks


class RampSingleSourceTests(unittest.TestCase):
    def test_css_carries_exactly_two_full_ramp_blocks(self) -> None:
        blocks = _blocks(build_css())
        self.assertEqual(len(blocks), 2, "expected one light and one dark --domain-N block")
        for block in blocks:
            self.assertEqual(len(block), len(CATEGORY_RAMP))

    def test_light_block_equals_category_ramp(self) -> None:
        light, _dark = _blocks(build_css())
        self.assertEqual(light, [h.upper() for h in CATEGORY_RAMP])

    def test_dark_block_equals_category_ramp_dark(self) -> None:
        _light, dark = _blocks(build_css())
        self.assertEqual(dark, [h.upper() for h in CATEGORY_RAMP_DARK])

    def test_light_and_dark_are_slot_aligned(self) -> None:
        """A value swapped into the wrong slot still passes the two equality checks above."""
        light, dark = _blocks(build_css())
        by_slot = _declarations(build_css())
        for i in range(1, len(CATEGORY_RAMP) + 1):
            self.assertEqual(by_slot.get(i), [light[i - 1], dark[i - 1]])

    def test_every_ramp_entry_round_trips_through_ramp_var(self) -> None:
        for i, hexes in enumerate(CATEGORY_RAMP, start=1):
            self.assertEqual(ramp_var(hexes), f"var(--domain-{i})")
            self.assertEqual(ramp_var(hexes.lower()), f"var(--domain-{i})")

    def test_ramp_tables_are_twelve_distinct_and_disjoint(self) -> None:
        light, dark = set(CATEGORY_RAMP), set(CATEGORY_RAMP_DARK)
        self.assertEqual(len(light), 12)
        self.assertEqual(len(dark), 12)
        self.assertEqual(len(CATEGORY_TINTS), 12)
        self.assertFalse(light & dark, "a value appears in both the light and dark ramp")

    def test_builder_source_holds_no_hand_copied_ramp_literals(self) -> None:
        """The regression this whole ticket exists to prevent: a second literal truth."""
        self.assertIsNone(_HAND_COPIED_DECL_RE.search(CSS_BUILDER_SOURCE))
        self.assertNotIn("__P2S_DOMAIN", build_css())


class RampMutationSelfTests(unittest.TestCase):
    """The sync guard is worthless unless an injected desync actually turns red."""

    def test_editing_the_ramp_moves_the_css_with_it(self) -> None:
        original = css_builder.CATEGORY_RAMP
        mutated = list(original)
        mutated[6] = "#123456"
        try:
            css_builder.CATEGORY_RAMP = mutated
            light, dark = _blocks(build_css())
            self.assertEqual(light[6], "#123456", "CSS did not follow the Python truth")
            self.assertEqual(dark, [h.upper() for h in CATEGORY_RAMP_DARK], "dark block absorbed the light edit")
        finally:
            css_builder.CATEGORY_RAMP = original
        self.assertNotIn("#123456", build_css())

    def test_source_scan_rejects_a_reintroduced_literal_block(self) -> None:
        injected = CSS_BUILDER_SOURCE + '\nEXTRA = """\n  --domain-7: #2D7D67;\n"""\n'
        self.assertIsNotNone(_HAND_COPIED_DECL_RE.search(injected))
        self.assertIsNone(_HAND_COPIED_DECL_RE.search(CSS_BUILDER_SOURCE))


class GridColumnCeilingTests(unittest.TestCase):
    """§1.7.4: the ≥30° tier guarantee only holds while `.grid` tops out at 4 columns."""

    MAX_COLUMNS = 4

    def _rule(self, css: str, selector: str) -> str:
        match = re.search(rf"^{re.escape(selector)} \{{(.*?)^\}}", css, re.MULTILINE | re.DOTALL)
        self.assertIsNotNone(match, f"{selector} not found in generated CSS")
        return match.group(1)

    def _geometry(self) -> tuple[int, int, int]:
        css = build_css()
        content = self._rule(css, ".content")
        max_width = int(re.search(r"max-width:\s*(\d+)px", content).group(1))
        shorthand = re.search(r"padding:\s*([^;]+);", content).group(1).split()
        numbers = [int(re.match(r"(\d+)px", part).group(1)) for part in shorthand]
        self.assertIn(len(numbers), (1, 2, 3, 4), f"unparseable .content padding: {shorthand}")
        horizontal = numbers[1] if len(numbers) >= 2 else numbers[0]
        grid = self._rule(css, ".grid")
        min_track = int(re.search(r"minmax\((\d+)px", grid).group(1))
        gap = int(re.search(r"gap:\s*(\d+)px", grid).group(1))
        return max_width - 2 * horizontal, min_track, gap

    def test_grid_fits_within_the_four_column_ceiling(self) -> None:
        available, min_track, gap = self._geometry()
        columns = (available + gap) // (min_track + gap)
        reached = columns + 1
        self.assertLessEqual(
            columns,
            self.MAX_COLUMNS,
            (
                f".grid now fits {columns} columns at {available}px available width, so distance "
                f"tier {reached} enters the reachable set. §1.7's ≥30° separation guarantee was "
                f"derived only for tiers 1-4 at ≤4 columns (DESIGN.md §1.7.3/§1.7.4), and no joint "
                f"hue floor has been computed for tiers 1-{reached} — widening voids the "
                f"guarantee rather than degrading it by a measured margin. Keep the grid at "
                f"{self.MAX_COLUMNS} columns, or re-derive §1.7.3 before widening anything."
            ),
        )

    def test_geometry_matches_the_measured_1144px_baseline(self) -> None:
        available, min_track, gap = self._geometry()
        self.assertEqual((available, min_track, gap), (1144, 220, 12))


if __name__ == "__main__":
    unittest.main()
