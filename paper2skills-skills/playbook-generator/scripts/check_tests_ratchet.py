#!/usr/bin/env python3
"""代码模板测试棘轮（R46）：paper2skills-code 下无 test_*.py 的 model.py 模块集合冻结进基线。

尺子：模块目录含 model.py 即为受测单元；同目录存在任一 test_*.py 视为已测。
方向与其余棘轮一致——只拦新增无测模块，允许存量收紧（补测后 --write-baseline 重冻更低值）。
用法：check_tests_ratchet.py --write-baseline | --ratchet | --report
"""
import json
import pathlib
import sys

ROOT = pathlib.Path(__file__).resolve().parents[3]
CODE = ROOT / "paper2skills-code"
BASELINE = ROOT / "artifacts" / "tests-ratchet-2026-12-19.json"


def untested():
    out = set()
    for d in sorted(CODE.iterdir()):
        if not d.is_dir() or d.name.startswith((".", "_")):
            continue
        for mod in sorted(d.iterdir()):
            if not (mod / "model.py").exists():
                continue
            if not any(f.name.startswith("test") and f.suffix == ".py" for f in mod.glob("*.py")):
                out.add(f"{d.name}/{mod.name}")
    return out


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--write-baseline", action="store_true")
    ap.add_argument("--ratchet", action="store_true")
    ap.add_argument("--report", action="store_true")
    a = ap.parse_args()
    cur = untested()
    if a.report:
        for m in sorted(cur):
            print("  ", m)
        print(f"untested modules: {len(cur)}")
        return 0
    if a.write_baseline:
        BASELINE.write_text(json.dumps({"known_untested": sorted(cur), "count": len(cur)},
                                       ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
        print(f"baseline frozen: {len(cur)} untested modules")
        return 0
    if not BASELINE.exists():
        print("baseline missing; run --write-baseline", file=sys.stderr)
        return 1
    known = set(json.loads(BASELINE.read_text(encoding="utf-8"))["known_untested"])
    fresh = sorted(cur - known)
    closed = sorted(known - cur)
    print(f"untested modules: {len(cur)} (baseline {len(known)}); new {len(fresh)}, closed {len(closed)}")
    print(json.dumps({"new": len(fresh), "closed": len(closed), "examples": fresh[:10]}, ensure_ascii=False))
    if fresh:
        print("NEW UNTESTED MODULES (tests ratchet):", file=sys.stderr)
        for e in fresh[:30]:
            print("  ", e, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
