"""合成面板演示：每天看一次，用置信序列决定停不停。

三个场景共用同一套代码路径：

* 有害：CVR 8% → 6%，应在两周内判「停并回滚」；
* 无效：真实无差异，应判「停」，且理由是无差异带内、不是「没有损失」；
* 有效：CVR 8% → 9.5%，应判「停并放量」。

停时会随种子波动（10 seed 实测见 ⑤ 表），本脚本只跑一个种子做冒烟验证。

数据是合成的：每个单元当期进入、当期以 0.5 的概率分到处理组。真实业务里若为当期固定比例分流，`p` 由设计给出；分层/不等概率的 p 也能由设计给出；只有自适应/bandit 才需要逐次记录条件概率。
"""

from __future__ import annotations

import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

from model import (  # noqa: E402
    ConfidenceSequence,
    decide,
    ipw_estimate,
    variance_bound,
)

ALPHA = 0.05
DELTA_HARM = 0.010   # 可接受的最大损失：CVR −1.0pp
DELTA_GAIN = 0.008   # 最小可感知增益：CVR +0.8pp
T_MIN = 5            # 前 5 期不下结论：业务闸门（论文 §6.1 只在累积错误率图里以 t=5 为示例起点，不是硬性要求）


def run_panel(
    *,
    control_rate: float,
    treatment_rate: float,
    units_per_period: int = 5000,
    periods: int = 60,
    seed: int = 20261105,
) -> tuple[int | None, str, float, float]:
    """跑一个面板实验，返回（停在第几期, 决策, 最终估计, 最终半宽）。"""
    if periods < 1:
        raise ValueError("periods must be at least 1")
    rng = random.Random(seed)
    sequence = ConfidenceSequence(alpha=ALPHA)
    for period in range(1, periods + 1):
        estimates, variances = [], []
        for _ in range(units_per_period):
            treated = rng.random() < 0.5
            rate = treatment_rate if treated else control_rate
            outcome = 1.0 if rng.random() < rate else 0.0
            estimates.append(ipw_estimate(1 if treated else 0, outcome, 0.5))
            variances.append(variance_bound(1 if treated else 0, outcome, 0.5))
        interval = sequence.update(estimates, variances)
        action = decide(
            interval, delta_harm=DELTA_HARM, delta_gain=DELTA_GAIN, t_min=T_MIN
        )
        if action != "continue":
            return period, action, interval.estimate, interval.half_width
    return None, "continue", interval.estimate, interval.half_width


def main() -> int:
    scenarios = [
        ("有害 8% → 6.0%", 0.08, 0.06),
        ("无效 8% → 8.0%", 0.08, 0.08),
        ("有效 8% → 9.5%", 0.08, 0.095),
    ]
    print(f"α={ALPHA}  δ_harm={DELTA_HARM}  δ_gain={DELTA_GAIN}  t_min={T_MIN}")
    print(f"{'场景':<16}{'停在第几期':<10}{'决策':<16}{'估计':>9}{'半宽':>9}")
    for label, control, treatment in scenarios:
        period, action, estimate, half = run_panel(
            control_rate=control, treatment_rate=treatment
        )
        shown = period if period is not None else "跑满"
        print(f"{label:<16}{str(shown):<10}{action:<16}{estimate:>+9.4f}{half:>9.4f}")

    # 断言期望行为，避免「打印了 ok 但其实不符合预期」。
    outcomes = {}
    for label, control, treatment in scenarios:
        period, action, _, _ = run_panel(control_rate=control, treatment_rate=treatment)
        outcomes[label] = (period, action)
    harmful = outcomes["有害 8% → 6.0%"]
    null = outcomes["无效 8% → 8.0%"]
    effective = outcomes["有效 8% → 9.5%"]
    assert harmful[1] == "stop_rollback", harmful
    assert harmful[0] <= 14, harmful
    assert null[1] == "stop_futile", null
    assert effective[1] == "stop_scale", effective

    print("\n口径：CTE 是同期短期效应，不是累计效应；不能拿它做年度 ROI。")
    print("门槛：p 必须是分配时点已知的；指标应为二值或有界。")
    print("[✓] demo ok（三个场景的停时与动作均符合断言）")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
