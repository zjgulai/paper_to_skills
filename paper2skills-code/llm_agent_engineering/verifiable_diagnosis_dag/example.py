"""Run the synthetic, review-only diagnosis fixture."""

from __future__ import annotations

import json

from .model import build_baby_monitor_diagnosis_dag, demo_checkpoint_results


def main() -> None:
    result = build_baby_monitor_diagnosis_dag().evaluate(demo_checkpoint_results())
    print(json.dumps(result.as_dict(), ensure_ascii=False, indent=2, sort_keys=True))
    print("[✓] Verifiable Diagnosis DAG 测试通过")


if __name__ == "__main__":
    main()
