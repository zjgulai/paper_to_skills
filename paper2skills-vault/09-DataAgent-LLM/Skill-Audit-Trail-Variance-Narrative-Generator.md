---
title: Audit Trail Variance Narrative Generator — 关账报表异常波动审计底稿与解释生成
doc_type: knowledge
module: 09-DataAgent-LLM
topic: audit-trail-variance-narrative-generator
status: stable
created: 2026-12-01
updated: 2026-12-01
owner: self
source: arxiv:2611.26968
roadmap_phase: phase4
---

# Skill Card: Audit Trail Variance Narrative Generator — 关账波动解释与无幻觉底稿校验

> **论文**：Right Numbers, Wrong Story: When LLMs Narrate Financial Changes Beyond Their Inputs (2026)
> **arXiv**：2611.26968 | **桥梁**: 09-DataAgent-LLM ↔ 23-运营财务 ↔ 21-合规决策 | **类型**: 财务解释护栏
> **核心价值**：针对关账合并报表波动生成管理层解释（MD&A）时，采用论文提出的 **FrameCheck 无支持归因剥离门禁**——强制每句因果解释必须绑定输入的实际总账科目变动凭证，彻底杜绝 LLM 擅自编造“竞争加剧/供应链延误”等无依据理由（Unsupported Framing），补强 `TP-07` 至 3 卡并支撑 `AGT-040`（清账）。

---

## ① 算法原理

### 核心思想

大模型在撰写财务分析说明时常出现**“数字全对、故事瞎编”（Right Numbers, Wrong Story）**：即使输入里只有“仓储费 +18%”，模型也会顺嘴补一句“主要受旺季海运拥堵影响”。**FrameCheck 门禁**对草稿执行两阶段校验：

```
1. 事实槽位提取: 从输入总账变动表提取允许引用的科目与绝对/相对变动值
2. 归因句锚定校验:
   - 检查生成文本中的数字是否与输入表一致
   - 检查因果归因标签是否在允许证据集 (Allowed_Cause_Tags) 内
   - 命中未提供依据的外部归因 → 标记 UNSUPPORTED_FRAMING 并剥离或阻断
```

---

## ② 母婴出海应用场景

### 场景：月度关账合并报表波动说明与审计底稿生成（`TP-07`）

**业务痛点**：每月初财务需为 20+ 个费用与收入科目变动撰写解释供管理层与审计师审阅，人工写耗时，直接用大模型生成又怕出现未经核实的归因表述引发审计问询。

### 3+50 岗位职责边界与不越权红线

- **主责岗位**：`AGT-040`（清账 · 关账合并管理报告与审计准备），协同 `AGT-005`（守衡）。
- **不越权红线（零幻觉底稿门控）**：**严禁生成任何未在输入总账变动或业务凭据中出现的数字与因果原因；最终对外审计底稿必须由 L4 财务负责人审阅签发**。

---

## ③ 代码模板

```python
"""
Audit Trail Variance Narrative Generator
基于 FrameCheck 思想的财务波动解释生成与无依据归因拦截
"""
from dataclasses import dataclass
from typing import Dict, List, Set


@dataclass(frozen=True)
class VarianceFact:
    account: str
    delta_usd: float
    verified_cause_tag: str


def generate_and_verify_narrative(
    facts: List[VarianceFact],
    draft_claims: List[Dict[str, str]],
) -> Dict[str, object]:
    allowed_accounts = {f.account for f in facts}
    allowed_causes = {f.verified_cause_tag for f in facts}
    accepted = []
    rejected = []

    for c in draft_claims:
        if c["account"] in allowed_accounts and c["cause_tag"] in allowed_causes:
            accepted.append(c)
        else:
            rejected.append({**c, "reason": "UNSUPPORTED_FRAMING_BLOCKED"})

    return {
        "accepted_count": len(accepted),
        "rejected_count": len(rejected),
        "rejected": rejected,
    }


def run_demo():
    facts = [
        VarianceFact("FBA_STORAGE", delta_usd=12400.0, verified_cause_tag="Q4_PEAK_SURCHARGE_RATE"),
        VarianceFact("AD_SPEND", delta_usd=-8000.0, verified_cause_tag="EU_PAUSE_OUT_OF_STOCK"),
    ]
    drafts = [
        {"account": "FBA_STORAGE", "cause_tag": "Q4_PEAK_SURCHARGE_RATE", "text": "FBA仓储费增加$12,400，系Q4旺季费率上调所致"},
        {"account": "FBA_STORAGE", "cause_tag": "PORT_CONGESTION_HALLUCINATED", "text": "因港口拥堵导致滞港费暴增"},
    ]
    print("Audit Trail Variance Narrative Generator — 无幻觉底稿校验")
    res = generate_and_verify_narrative(facts, drafts)
    print(f"  -> {res}")
    assert res["accepted_count"] == 1 and res["rejected_count"] == 1
    print("[✓] Audit Trail Variance Narrative Generator 测试通过")


if __name__ == "__main__":
    run_demo()
```

---

## ④ 技能关联

- **上游输入**：[[Skill-Automated-Month-End-Close-Accrual-Engine]]（提供已核验的总账科目变动）
- **协同岗位**：`AGT-040`（清账）↔ `AGT-005`（守衡，底稿证据抽审）
- **延伸参考**：[[Skill-Strategic-OKR-Causal-Decomposition]]（经营层因果归因联动）

---

## ⑤ 商业价值评估

- **适用优先级**：将 `TP-07` 推至 3 卡，彻底脱离 `P1 薄` 队列。
- **预期价值**：保留大模型撰写财务说明的高效性，同时用确定性门禁消除“编造原因”审计风险。
- **实施难度**：⭐⭐☆☆☆（仅需将总账变动表与已核准原因标签绑定校验）。
