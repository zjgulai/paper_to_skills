---
doc_type: skill-card
module: 16-智能体工程
topic: EVT_DVT_PVT阶段验证门禁
title: Skill-EVT-DVT-PVT-Stage-Gate-Verification
domain: 16-智能体工程
expert_seats: ["AGT-013"]
tags: [evt, dvt, pvt, stage-gate, verification, c-054, agt-013]
source: literature-review
created: 2026-12-02
roadmap_phase: phase4
---

# 研发阶段验证门禁评估（EVT / DVT / PVT Stage-Gate Verification）

> **归属数字专家**：`AGT-013`（求证 · 产品验证与研发项目） | **画布定位**：`C-054` 验证原则 · 研发计划、测试方案与阶段放行门禁

## ① 算法原理

三宝画布 `C-054` 指出：“写清楚 ≠ 方法已经有效”，每个研发里程碑（EVT 工程验证 / DVT 设计验证 / PVT 试产验证）必须有独立的测试证据门禁，严禁带着未关闭的严重缺陷（P0/Critical）进入下一阶段。

本 Skill 建立阶段化测试放行矩阵（Phase-Gate Verification Matrix）：
1. **阶段准出指标分离**：
   - `EVT`：核心功能实现率、基础安全与温升合规；
   - `DVT`：全套环境可靠性/跌落/寿命测试通过率、安规预扫完成；
   - `PVT`：量产线直通率（FPY $\ge 96\%$）、标准工时达标率、连续无故障批次数。
2. **缺陷清零与豁免约束**：任一 `P0` 阻塞缺陷未关闭（`open_p0 > 0`），直接禁止放行；`P1` 缺陷须同时满足数量上限与关闭计划期限。

## ② 母婴出海应用场景

1. **温奶器 EVT→DVT 放行评审**：校验干烧保护、NTC 测温精度与基础塑料件装配完成后，才允许进入高低温寿命与 CE/FCC 摸底测试。
2. **婴儿看护器 DVT→PVT 安规与可靠性卡点**：确保 72 小时老化、跌落与电池过充保护 100% 通过后才锁定正式量产模具与包材。
3. **PVT 小批量试产转量产（MP）门禁**：核验产线首次直通率（FPY）与抽检 AQL 达标，避免把产线爬坡不良带到海外仓。

## ③ 代码模板

```python
from typing import Dict, List


def evaluate_npi_stage_gate(
    stage: str,
    test_pass_rate: float,
    fpy: float,
    open_p0: int,
    open_p1: int,
    compliance_prescan_done: bool,
) -> Dict[str, object]:
    """校验 EVT / DVT / PVT 阶段测试通过率、直通率与缺陷清零门禁."""
    stage_rules = {
        "EVT": {"min_pass": 0.90, "min_fpy": 0.0, "max_p1": 5, "need_compliance": False},
        "DVT": {"min_pass": 0.98, "min_fpy": 0.85, "max_p1": 2, "need_compliance": True},
        "PVT": {"min_pass": 0.99, "min_fpy": 0.96, "max_p1": 0, "need_compliance": True},
    }
    rule = stage_rules.get(stage.upper())
    if not rule:
        return {"stage": stage, "decision": "INVALID_STAGE", "blockers": ["UNKNOWN_STAGE"]}

    blockers: List[str] = []
    if open_p0 > 0:
        blockers.append("OPEN_P0_DEFECTS")
    if open_p1 > int(rule["max_p1"]):
        blockers.append("OPEN_P1_EXCEEDED")
    if test_pass_rate < float(rule["min_pass"]):
        blockers.append("TEST_PASS_RATE_LOW")
    if fpy < float(rule["min_fpy"]):
        blockers.append("FPY_BELOW_TARGET")
    if bool(rule["need_compliance"]) and not compliance_prescan_done:
        blockers.append("COMPLIANCE_PRESCAN_INCOMPLETE")

    return {
        "stage": stage.upper(),
        "blockers": sorted(blockers),
        "decision": "GATE_PASS" if not blockers else "GATE_HOLD",
    }


if __name__ == "__main__":
    dvt_ok = evaluate_npi_stage_gate("DVT", test_pass_rate=0.99, fpy=0.90, open_p0=0, open_p1=1, compliance_prescan_done=True)
    assert dvt_ok["decision"] == "GATE_PASS"

    pvt_hold = evaluate_npi_stage_gate("PVT", test_pass_rate=0.995, fpy=0.92, open_p0=0, open_p1=1, compliance_prescan_done=True)
    assert pvt_hold["decision"] == "GATE_HOLD"
    assert "FPY_BELOW_TARGET" in pvt_hold["blockers"]
    assert "OPEN_P1_EXCEEDED" in pvt_hold["blockers"]
    print(f"[✓] EVT/DVT/PVT 阶段验证门禁测试通过: dvt={dvt_ok['decision']} pvt_blockers={pvt_hold['blockers']}")
```

## ④ 技能关联

- **工程边界**：[Skill-Hardware-Engineering-Requirement-Tolerance-Review](Skill-Hardware-Engineering-Requirement-Tolerance-Review.md)
- **端侧算法**：[Skill-Embedded-Firmware-Algorithm-Benchmarking](Skill-Embedded-Firmware-Algorithm-Benchmarking.md)

## ⑤ 商业价值评估

- **杜绝“带病转量产”造成的海外召回与批量退货**：把每阶段准出标准量化为刚性门禁。
- **缩短研发项目扯皮周期**：用统一通过率与缺陷阈值对齐研发、质量与供应链结论。
