#!/usr/bin/env python3
"""Full-vault code3 runnability sweep.

Runs every skill card's section ③ exactly the way the site extracts it, so the
number this reports is comparable with what a reader actually sees on a page.

The ruler is imported from build_playbook, not reimplemented: a second copy of
the extraction logic would drift and the two readings would stop meaning the
same thing.

Output: one JSON with per-card results (not just a summary) so a later reader can
tell WHICH cards failed and why, instead of trusting an aggregate.

shortcut: runs each card with a fixed 20s timeout in the repo root with
PYTHONPATH set; upgrade to per-card budgets if a legitimately slow card appears.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
GENERATOR = ROOT / "paper2skills-skills" / "playbook-generator" / "scripts" / "build_playbook.py"
VAULT = ROOT / "paper2skills-vault"
# 20s under 16-way parallelism produced false timeouts on cards that take 30s alone.
TIMEOUT_S = 90


def load_ruler():
    """Import the site's own section/extraction functions."""
    spec = importlib.util.spec_from_file_location("build_playbook", GENERATOR)
    if spec is None or spec.loader is None:
        raise SystemExit(f"cannot load {GENERATOR}")
    mod = importlib.util.module_from_spec(spec)
    # dataclasses resolve their own module through sys.modules at decoration time
    sys.modules["build_playbook"] = mod
    spec.loader.exec_module(mod)
    return mod.section_map, mod._extract_first_code_block


def iter_cards(vault: Path):
    for p in sorted(vault.rglob("Skill-*.md")):
        if "papers" in p.parts:
            continue
        yield p


def split_frontmatter(text: str) -> str:
    """Return the body after the closing '---' of the frontmatter."""
    if not text.startswith("---"):
        return text
    end = text.find("\n---", 3)
    return text[end + 4:] if end != -1 else text


def _rel(path: Path) -> str:
    import os
    return os.path.relpath(path.resolve(), VAULT.resolve())


def run_card(path: Path, section_map, extract) -> dict:
    text = path.read_text(encoding="utf-8", errors="ignore")
    sections = section_map(split_frontmatter(text))
    code_section = sections.get("code")
    if code_section is None:
        return {"card": path.stem, "kind": "no_section3", "rel": _rel(path)}

    code = extract(code_section)
    if not code.strip():
        return {"card": path.stem, "kind": "no_code_block", "rel": _rel(path)}

    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as fh:
        fh.write(code)
        tmp = fh.name
    try:
        res = subprocess.run(
            [sys.executable, "-B", "-I", tmp],
            capture_output=True, text=True, timeout=TIMEOUT_S, cwd=str(ROOT),
            env={"PATH": "/usr/bin:/bin:/usr/local/bin:/opt/homebrew/bin", "PYTHONPATH": str(ROOT)},
        )
    except subprocess.TimeoutExpired:
        Path(tmp).unlink(missing_ok=True)
        return {"card": path.stem, "kind": "timeout", "rel": _rel(path)}
    finally:
        Path(tmp).unlink(missing_ok=True)

    base = {"card": path.stem, "rel": _rel(path), "code_chars": len(code)}
    if res.returncode != 0:
        tail = (res.stderr or "").strip().splitlines()
        return {**base, "kind": "fail", "detail": tail[-1][:200] if tail else ""}
    if "[✓]" not in (res.stdout or ""):
        return {**base, "kind": "ok_no_marker", "detail": "stdout lacks [✓]"}
    return {**base, "kind": "ok"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--vault", type=Path, default=VAULT)
    ap.add_argument("--jobs", type=int, default=4, help="concurrent cards; high values starve CPU-bound cards")
    args = ap.parse_args()

    section_map, extract = load_ruler()
    cards = list(iter_cards(args.vault))
    # Cards are independent subprocesses; running them serially would take ~40min.
    with ThreadPoolExecutor(max_workers=args.jobs) as pool:
        results = list(pool.map(lambda c: run_card(c, section_map, extract), cards))

    kinds: dict[str, int] = {}
    for r in results:
        kinds[r["kind"]] = kinds.get(r["kind"], 0) + 1

    total = len(results)
    ok = kinds.get("ok", 0)
    report = {
        "total_cards": total,
        "kinds": kinds,
        "ok_rate_pct": round(100 * ok / total, 1) if total else 0.0,
        "ruler": "build_playbook.section_map + _extract_first_code_block (site-identical)",
        "failures": [r for r in results if r["kind"] != "ok"],
        "results": results,
    }

    out = args.out or ROOT / "artifacts" / "p26-code3-sweep-2026-10-30.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")

    for r in report["failures"]:
        print(f"[{r['kind']:14}] {r['card']}  {r.get('detail', '')}")
    print(f"\nok {ok}/{total} = {report['ok_rate_pct']}%   kinds={kinds}")
    print(f"written: {out}")
    return 0 if ok == total else 1


if __name__ == "__main__":
    raise SystemExit(main())
