---
title: Growth Portfolio Counterfactual Rule Sink — 首席增长官反事实归因与规则下沉
doc_type: knowledge
module: 01-因果推断
topic: growth-portfolio-counterfactual-rule-sink
status: stable
created: 2026-12-01
updated: 2026-12-01
owner: self
expert_seats: ["MGT-002"]
source: arxiv-search:counterfactual-attribution-policy-distillation
roadmap_phase: phase4
---

# Skill Card: Growth Portfolio Counterfactual Rule Sink — 增量反事实与规则下沉

> **论文**：Counterfactual Learning to Rank & Policy Rule Distillation for E-Commerce Growth (arXiv)
> **来源**：`arxiv-search:counterfactual-attribution-policy-distillation` | **桥梁**: 01-因果推断 ↔ 06-增长模型 ↔ 13-广告分析 | **类型**: 增长治理与规则蒸馏
> **核心价值**：对应 `sanbao-identity-boundaries.html` 画布与 **`MGT-002`（地利 · 首席增长官）** 核心技能（`SKILL-MGT-002-01` 增长组合设计、`02` 增量归因与反事实构造、`04` 异常队列分派、`05` 规则下沉判定），将经过反事实实验验证的高确定性增长策略“蒸馏下沉”为可自动化执行的确定性规则，把未过验证的模糊异常分派给对应专家队列。

---

## ① 算法原理

### 核心思想

增长团队不能永远靠大模型或人工拍脑袋做重复决策：

```
1. 反事实增量检验: 对比实验组 vs 匹配反事实基线，计算增量提升 ΔGMV 与置信下界 LCB
2. 规则下沉判定 (Rule-Sink Gate):
   若 策略满足 (样本数 >= N_min 且 LCB > 0 且 跨 2 个周期稳定) → DISTILL_TO_DETERMINISTIC_RULE
   否则 → KEEP_IN_EXPERIMENT_OR_DISPATCH_ANOMALY_QUEUE
```

---

## ② 母婴出海应用场景

### 场景：`MGT-002`（地利）把已验证的促销/流量打法沉淀为自动规则（`C-010` / `CVS-03`）

**业务痛点**：每逢大促都有几十条临时调价和加词策略，哪些已经足够稳定可以下沉成自动化规则交给平台日常执行，哪些出现异常波动需要分派给专家排查，缺少统一量化标准。

### 3+50 岗位职责边界与不越权红线

- **主责数字专家**：`MGT-002`（地利 · 首席增长官），落地 `SKILL-MGT-002-01/02/04/05`。
- **不越权红线（证据下沉门控）**：**严禁把单次偶然波动或未经反事实去混淆的策略直接下沉为全自动生产规则**；未达稳定门禁的异常统一分派专家队列人工诊断。

---

## ③ 代码模板

```python
"""
Growth Portfolio Counterfactual Rule Sink
MGT-002 反事实增量置信下界校验与规则下沉/异常分派判定
"""
from dataclasses import dataclass
from typing import Dict


@dataclass(frozen=True)
class GrowthPlaybookCandidate:
    play_id: str
    sample_size: int
    lcb_incremental_lift: float
    stable_cycles: int
    is_anomalous_drift: bool


def evaluate_rule_sink(c: GrowthPlaybookCandidate) -> Dict[str, object]:
    if c.is_anomalous_drift:
        return {"play_id": c.play_id, "decision": "DISPATCH_TO_ANOMALY_QUEUE"}
    if c.sample_size >= 500 and c.lcb_incremental_lift > 0.02 and c.stable_cycles >= 2:
        return {"play_id": c.play_id, "decision": "DISTILL_SINK_TO_AUTO_RULE"}
    return {"play_id": c.play_id, "decision": "RETAIN_IN_CONTROLLED_EXPERIMENT"}


def run_demo():
    c1 = GrowthPlaybookCandidate("PLAY-BUNDLE-GIFT", sample_size=1200, lcb_incremental_lift=0.055, stable_cycles=3, is_anomalous_drift=False)
    c2 = GrowthPlaybookCandidate("PLAY-FLASH-COUPON", sample_size=300, lcb_incremental_lift=0.01, stable_cycles=1, is_anomalous_drift=False)
    c3 = GrowthPlaybookCandidate("PLAY-AD-SPIKE", sample_size=800, lcb_incremental_lift=-0.03, stable_cycles=1, is_anomalous_drift=True)

    print("Growth Portfolio Counterfactual Rule Sink — MGT-002 规则下沉判定")
    for c in (c1, c2, c3):
        print(f"  -> {evaluate_rule_sink(c)}")
    assert evaluate_rule_sink(c1)["decision"] == "DISTILL_SINK_TO_AUTO_RULE"
    assert evaluate_rule_sink(c2)["decision"] == "RETAIN_IN_CONTROLLED_EXPERIMENT"
    assert evaluate_rule_sink(c3)["decision"] == "DISPATCH_TO_ANOMALY_QUEUE"
    print("[✓] Growth Portfolio Counterfactual Rule Sink 测试通过")


if __name__ == "__main__":
    run_demo()
```

---

## ④ 技能关联

- **上游验证**：[[Skill-Geo-Incrementality-DML]]（提供去混淆后的反事实增量下界）
- **协同专家**：`MGT-002`（地利）↔ `MGT-001`（天時，预算组合）↔ `AGT-002`（枢衡，异常队列编排）
- **延伸参考**：[[Skill-Post-Fix-Experience-Retest-Verifier]]（规则下沉后持续复测）

---

## ⑤ 商业价值评估

- **适用优先级**：直接落地 `MGT-002` 核心增长治理与规则蒸馏能力。
- **预期价值**：减少重复人工盯盘，同时杜绝把伪因果噪音固化成自动规则。
- **实施难度**：⭐⭐☆☆☆（对接实验统计下界与周期计数即可运行）。
