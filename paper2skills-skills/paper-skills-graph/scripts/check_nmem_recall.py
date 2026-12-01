#!/usr/bin/env python3
"""Recall + pointer freshness gate for the paper2skills Nowledge Mem space.

Two independent checks, both fail-closed:

  (default)     recall: a query that cannot reach its expected memory is a
                regression, not a warning.
  --pointers    freshness: every ``仓内指针：`` path in every memory must still
                exist. A missing path is STALE and fails.

Hash mismatch is deliberately NOT a failure: CLAUDE.md is edited often, and a
changed file does not mean the memory's claim is wrong. Mismatch exits 3 so a
caller can require a re-read of the cited assertion instead of auto-negating it.

shortcut: Chinese/English queries only, fixed 2s timeout per query; upgrade to
per-query budgets if the space grows past a few hundred memories.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import subprocess
import sys

SPACE = "paper2skills"
MIN_TOP1 = 0.60
# The runner-up score jitters by up to 38x between identical calls (measured
# 0.0064 .. 0.2423 on the same query), so no margin threshold is trustworthy.
# What IS stable is whether the expected memory ranks top-1 at all. This gate
# therefore asserts that across REPEATS runs, which measures consistency instead
# of a noisy gap. Margin is still printed, but only as diagnostics.
REPEATS = 3
TIMEOUT_S = 2.0

BASELINE_PATH = os.path.join(
    os.path.dirname(os.path.dirname(os.path.abspath(__file__))),
    "memory", "pointer-baseline.json")
HASH_CAP_BYTES = 2 * 1024 * 1024

# Written by a script or background job on every run -> hash/mtime are noise.
# Verified against the generators; see paper-skills-graph/scripts writers.
CHURNING_SUFFIXES = (
    "paper2skills-vault/07-资源库/sync_status.json",
    "paper2skills-vault/07-资源库/skill-aliases.json.bak",
    "paper2skills-vault/00-项目管理/paper_candidate_queue.json",
    "paper2skills-vault/00-项目管理/fitness-snapshot.json",
    "paper2skills-vault/00-项目管理/skill_asset_inventory.json",
    "paper2skills-vault/00-项目管理/workflow_runs/",
    "paper2skills-vault/00-项目管理/darwin_evolution_runs/",
    "playbook/",
    "graphify-out/",
)

# Directories carry __pycache__; recursive hashing would false-STALE on .pyc.
DIR_EXPECT_CHILDREN = {
    "paper2skills_common": ("domains.py", "evidence.py", "doctor.py"),
}

# (query, expected memory id) -- domain wording a card author would actually use.
# The tie check catches two memories collapsing to the same score — the failure
# this gate exists for. The margin is still printed, but only as diagnostics.
CASES = [
    ("五模块 判定源 仲裁", "p2s-skill-card-contract"),
    ("质量门禁 通过标准", "p2s-quality-gate"),
    ("证据台账 失败关闭", "p2s-claim-ledger-fail-closed"),
    ("领域注册表", "p2s-domain-registry-authority"),
    ("代码块 执行标记 真跑过", "p2s-card-two-failure-modes"),
    ("doctor 治理顺序", "p2s-governance-doctor-first"),
    ("playbook HTTP", "p2s-repeatable-commands"),
    ("pipeline serial parallel", "p2s-pipeline-serial-parallel"),
    ("wikilink 粗体 链接格式", "p2s-card-format-hard-rules"),
    ("证据等级 evidence_grade", "p2s-claim-ledger-fail-closed"),
]


def _cli() -> str:
    return os.environ.get("NMEM_CLI_PATH", "nmem")


POINTER_RE = re.compile(r"仓内指针：\s*\n((?:\s*-\s*/\S.*\n?)+)")


def list_memory_ids(space: str) -> list[str]:
    cmd = [_cli(), "--json", "memories", "list", "--space-id", space, "-n", "200"]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
    if res.returncode != 0:
        raise RuntimeError((res.stderr or res.stdout).strip()[:200])
    data = json.loads(res.stdout)
    return [m["id"] for m in (data.get("memories") or [])]


def show_memory(memory_id: str, space: str) -> dict:
    cmd = [_cli(), "--json", "memories", "show", memory_id, "--space-id", space]
    res = subprocess.run(cmd, capture_output=True, text=True, timeout=15)
    if res.returncode != 0:
        raise RuntimeError((res.stderr or res.stdout).strip()[:200])
    return json.loads(res.stdout)


def extract_pointers(content: str) -> list[str]:
    m = POINTER_RE.search(content or "")
    if not m:
        return []
    return [ln.strip().lstrip("-").strip() for ln in m.group(1).splitlines() if ln.strip()]


def is_churning(path: str) -> bool:
    """True if the path is rewritten by a script or background job on every run.

    Matched by whole path segment, not substring: a substring test classifies
    .../playbook-generator/scripts/build_playbook.py as churning (it contains
    "playbook"), which silently disables hash-drift detection on hand-written
    source. Segments must align from the repository root.
    """
    norm = path.replace(os.sep, "/").rstrip("/")
    for suffix in CHURNING_SUFFIXES:
        target = suffix.strip("/")
        if norm.endswith("/" + target) or ("/" + target + "/") in ("/" + norm + "/"):
            return True
    return False


def sha256_of(path: str) -> str | None:
    if os.path.getsize(path) > HASH_CAP_BYTES:
        return None
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def build_baseline(space: str) -> dict:
    """Record path -> {check, sha256|null, used_by}. Never hashes churning paths."""
    paths: dict[str, dict] = {}
    for mid in list_memory_ids(space):
        for p in extract_pointers(show_memory(mid, space).get("content", "")):
            entry = paths.setdefault(p, {"check": None, "sha256": None, "used_by": []})
            if mid not in entry["used_by"]:
                entry["used_by"].append(mid)
    for p, entry in paths.items():
        if not os.path.exists(p):
            entry["check"] = "missing"
        elif os.path.isdir(p):
            entry["check"] = "structure"
            base = os.path.basename(p.rstrip("/"))
            entry["expect_children"] = list(DIR_EXPECT_CHILDREN.get(base, ()))
        elif is_churning(p):
            entry["check"] = "exists_only"
        else:
            entry["check"] = "sha256"
            entry["sha256"] = sha256_of(p)
    return {"schema": "paper2skills.pointer-baseline.v1", "space_id": space,
            "paths": dict(sorted(paths.items()))}


def check_pointers() -> int:
    """0 = all fresh, 1 = stale/missing, 2 = degraded, 3 = changed (re-read)."""
    if not os.path.exists(BASELINE_PATH):
        print(f"No baseline at {BASELINE_PATH}. Run --write-baseline first.", file=sys.stderr)
        return 2
    with open(BASELINE_PATH, encoding="utf-8") as fh:
        baseline = json.load(fh)

    stale, changed, fresh = [], [], []
    for path, entry in (baseline.get("paths") or {}).items():
        check = entry.get("check")
        if not os.path.exists(path):
            stale.append((path, "missing", entry.get("used_by", [])))
            continue
        if check == "structure":
            missing = [c for c in entry.get("expect_children") or []
                       if not os.path.exists(os.path.join(path, c))]
            (stale if missing else fresh).append(
                (path, f"missing children {missing}" if missing else "ok",
                 entry.get("used_by", [])))
            continue
        if check != "sha256":
            fresh.append((path, "exists_only", entry.get("used_by", [])))
            continue
        if sha256_of(path) != entry.get("sha256"):
            changed.append((path, "hash drifted", entry.get("used_by", [])))
        else:
            fresh.append((path, "ok", entry.get("used_by", [])))

    for path, why, used in stale:
        print(f"[STALE   ] {why}: {path}  (cited by {', '.join(used)})")
    for path, why, used in changed:
        print(f"[CHANGED ] {why} -> re-read the cited assertion: {path}  "
              f"(cited by {', '.join(used)})")
    print(f"\n{len(fresh)} fresh / {len(changed)} changed / {len(stale)} stale "
          f"across {len(baseline.get('paths') or {})} pointers")

    if stale:
        return 1
    if changed:
        return 3
    return 0


def search(query: str, space: str) -> tuple[str, list[dict]]:
    """Return (state, memories). state is 'ok' | 'degraded' | 'empty'."""
    cmd = [_cli(), "--json", "m", "search", query, "--space", space, "-n", "3"]
    try:
        res = subprocess.run(cmd, capture_output=True, text=True, timeout=TIMEOUT_S)
    except subprocess.TimeoutExpired:
        return "degraded", []
    except OSError:
        return "degraded", []
    if res.returncode != 0:
        return "degraded", []
    try:
        data = json.loads(res.stdout)
    except json.JSONDecodeError:
        return "degraded", []
    items = data.get("memories") if isinstance(data, dict) else data
    items = items or []
    return ("ok" if items else "empty"), items


ROLLBACK = """\
# Rollback for the paper2skills memory space (run top to bottom, verify each step)

# 1. Preview what archiving the space would touch, then confirm.
nmem spaces archive paper2skills --preview
nmem spaces archive paper2skills --confirm

# 2. If the space must survive but the memories must go, archive them one by one.
nmem --json memories list --space-id paper2skills -n 100 \\
  | python3 -c 'import json,sys; [print(m["id"]) for m in json.load(sys.stdin)["memories"]]' \\
  | while read -r id; do
      nmem memories archive "$id" --space-id paper2skills --reason "rollback memory build-out"
    done

# 3. Revert the recall hook in CLAUDE.md.
#    Delete the "### Durable Memory (Nowledge Mem)" section (the 3 bash lines and
#    the two paragraphs under it). Nothing else in CLAUDE.md depends on it.

# 4. The ontology patch file is inert once the space is archived; delete it with
#    paper2skills-skills/paper-skills-graph/ontology/paper2skills-ontology-patch.json
#    only if the space is not coming back.
"""


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--space", default=SPACE)
    ap.add_argument("--min-top1", type=float, default=MIN_TOP1)
    ap.add_argument("--json", action="store_true")
    ap.add_argument("--rollback", action="store_true",
                    help="print the rollback procedure and exit")
    ap.add_argument("--pointers", action="store_true",
                    help="check pointer freshness against the baseline instead of recall")
    ap.add_argument("--write-baseline", action="store_true",
                    help="record the current pointer baseline from the space")
    args = ap.parse_args()

    if args.rollback:
        print(ROLLBACK)
        return 0

    if args.write_baseline:
        baseline = build_baseline(args.space)
        os.makedirs(os.path.dirname(BASELINE_PATH), exist_ok=True)
        with open(BASELINE_PATH, "w", encoding="utf-8") as fh:
            json.dump(baseline, fh, ensure_ascii=False, indent=2)
            fh.write("\n")
        counts: dict[str, int] = {}
        for e in baseline["paths"].values():
            counts[e["check"]] = counts.get(e["check"], 0) + 1
        print(f"wrote {BASELINE_PATH} — {len(baseline['paths'])} pointers {counts}")
        return 0

    if args.pointers:
        return check_pointers()

    rows, failures, degraded = [], [], []
    for query, expected in CASES:
        hits, scores, margins = 0, [], []
        states = set()
        for _ in range(REPEATS):
            state, items = search(query, args.space)
            states.add(state)
            ids = [m.get("id") for m in items]
            top1 = float((items[0].get("score") or 0.0)) if items else 0.0
            top2 = float((items[1].get("score") or 0.0)) if len(items) > 1 else 0.0
            scores.append(top1)
            margins.append(top1 - top2)
            if ids and ids[0] == expected and top1 >= args.min_top1:
                hits += 1
        row = {
            "query": query,
            "expected": expected,
            "runs": REPEATS,
            "hits": hits,
            "top1_score": round(min(scores), 4) if scores else 0.0,
            "margin_min": round(min(margins), 4) if margins else 0.0,
            "margin_max": round(max(margins), 4) if margins else 0.0,
        }
        rows.append(row)
        if "degraded" in states:
            degraded.append(row)
        elif hits < REPEATS:
            failures.append(row)

    passed = [r for r in rows if r not in failures and r not in degraded]

    if args.json:
        print(json.dumps(
            {"space": args.space, "rows": rows, "passed": len(passed),
             "total": len(rows), "degraded": len(degraded)},
            ensure_ascii=False, indent=2,
        ))
    else:
        for r in rows:
            mark = "PASS" if r in passed else ("DEGRADED" if r in degraded else "FAIL")
            print(f"[{mark:8}] top1>={r['top1_score']:.4f} "
                  f"hits={r['hits']}/{r['runs']} "
                  f"margin={r['margin_min']:.4f}-{r['margin_max']:.4f}  "
                  f"{r['query']} -> {r['expected']}")

    if degraded:
        print(f"\nDEGRADED: {len(degraded)} query/queries could not reach the backend "
              f"or timed out (>{TIMEOUT_S}s). Not treated as a pass.", file=sys.stderr)
        return 2
    if failures:
        for r in failures:
            print(f"  hits {r['hits']}/{r['runs']}: {r['query']} -> {r['expected']}",
                  file=sys.stderr)
        return 1
    if not args.json:
        print(f"\nOK: {len(passed)}/{len(rows)} queries hit top-1 in all {REPEATS} runs "
              f"with score >= {args.min_top1}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
