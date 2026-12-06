---
title: STOCKTAKE Knowing-Doing Inventory Audit — 库存补货知行差距审计
doc_type: knowledge
module: 04-供应链
topic: stocktake-knowing-doing-audit
status: stable
created: 2026-12-07
updated: 2026-12-07
owner: self
source: arxiv:2607.13618
roadmap_phase: phase4
expert_seats:
  - AGT-017
---

# Skill Card: STOCKTAKE Audit — 库存 knowing-doing gap 测量

> **论文**：STOCKTAKE: Measuring the Gap Between Perception and Action in LLM Agents with a Fair Oracle (2026)
> **arXiv**：2607.13618 | **画布机制**: `C-026 产品验证` | **席位**: `AGT-017`
> **反直觉来源**：最终成本说不清失败原因——四个前沿模型都能正确诊断 84-88% 的隐藏故障，但两个技能分跌破症状盲基准：34-43% 正确诊断的周仍以缺货告终，而过度反应的失败与反应不足长着相反的脸。
> **业务桥**：母婴库存「正确预测但没补上货」「确诊滞销却再等等」是月度损失主因；诊断-行动分账审计是改进前提。

---

## ① 算法原理

### 核心思想

多周决策任务的评估有个根本缺陷：最终成本无法解释 agent 为什么失败——是**误读了世界**（感知失败），还是**读对了却行动失败**（knowing-doing gap）。STOCKTAKE 构建 26 周供应链补货 benchmark：六个隐藏因子过程的因子化 POMDP，设计使**公平参照策略可计算**——精确贝叶斯滤波器在与 agent 完全相同的观测流上驱动 rollout 策略。评分在症状盲基准（0 分）与该 oracle（1 分）之间归一化；同时给每周书面推理评分，得到「陈述信念检测滞后」与「knowing-doing 率」，状态估计与控制被**分开测量**。

### 关键机制

- **两副面孔的失败**：50 种子压力测试下，Claude Sonnet 5/GPT-5.4/DeepSeek-V4-Pro/Grok 4.5 能检出 84-88% 的隐藏故障（通常一周内），但技能分从 0.62 到 -0.23 不等——两个模型甚至低于症状盲基准线。压力持续时，**34-43% 正确诊断的周仍以缺货告终**。
- **过度反应也是失败**：低于基准线的两个模型在确诊周缺货反而最少——它们的失败是「反应成本超过保护价值」的过度反应，不只是反应不足。

### 关键数字

瓶颈定位：正确陈述信念与它要求的昂贵行动之间——knowing-doing gap 是当前 agent 的核心瓶颈，四个模型两个跌破盲基准（技能分负值）。

---

## ② 母婴出海应用案例

**库存与商品生命周期席（AGT-017 衡仓）的诊断式评估**：母婴库存的 knowing-doing 陷阱无处不在——系统正确预测了流感季耳温枪需求激增，但补货行动因 MOQ/账期/库容约束没跟上；或者正确诊断了某 SKU 滞销，却「再多等一周看看」直到过季。STOCKTAKE 范式落地：库存 agent 的周报必须强制输出「本周信念陈述」（哪些 SKU 在恶化/改善+置信度），月底对照实际行动做 knowing-doing 审计——诊断正确但未行动的周占比、行动但反应过度的周占比。席位红线：**不得用最终库存成本单一指标评判补货 agent**——成本高可能是感知错也可能是行动错，混淆两者会把改进努力引向错误方向；过度反应与反应不足分别计数，滞销品「等等看」心理必须量化为 knowing-doing 损失写进月度经营复盘。

---

## ③ 代码模板

```python
"""STOCKTAKE knowing-doing 审计：信念陈述强制化、诊断-行动分离计数、反应不足/过度分账"""

def weekly_belief(sku_signals: dict) -> dict:
    """强制每周信念陈述：恶化/改善+置信度"""
    beliefs = {}
    for sku, sig in sku_signals.items():
        if sig["sellthrough_drop"] > 0.3:
            beliefs[sku] = {"state": "declining", "confidence": 0.8}
        elif sig["demand_surge"]:
            beliefs[sku] = {"state": "surging", "confidence": 0.75}
        else:
            beliefs[sku] = {"state": "stable", "confidence": 0.6}
    return beliefs

def knowing_doing_audit(beliefs: dict, actions: dict) -> dict:
    """诊断-行动分离：确诊未行动/行动过度分别计数"""
    under, over, aligned = [], [], []
    for sku, b in beliefs.items():
        acted = actions.get(sku, {}).get("qty_change", 0)
        if b["state"] == "declining" and acted >= 0:
            under.append(sku)  # 确诊滞销却未减单/清货
        elif b["state"] == "surging" and acted <= 0:
            under.append(sku)  # 确诊激增却未补货
        elif b["state"] == "stable" and abs(acted) > 50:
            over.append(sku)   # 稳定却大动作=过度反应
        else:
            aligned.append(sku)
    return {"under_reaction": under, "over_reaction": over, "aligned": aligned,
            "knowing_doing_rate": round(len(under) / max(len(beliefs), 1), 2)}

def single_metric_guard() -> dict:
    return {"rejected": "最终成本单指标无法区分感知失败与行动失败，禁止单独使用"}

signals = {
    "SKU-thermo": {"sellthrough_drop": 0.0, "demand_surge": True},
    "SKU-bottle": {"sellthrough_drop": 0.45, "demand_surge": False},
    "SKU-toy": {"sellthrough_drop": 0.05, "demand_surge": False},
}
b = weekly_belief(signals)
assert b["SKU-thermo"]["state"] == "surging" and b["SKU-bottle"]["state"] == "declining"

# 耳温枪激增未补货、奶瓶滞销未减单、玩具稳定却大砍单
actions = {"SKU-thermo": {"qty_change": 0}, "SKU-bottle": {"qty_change": 0}, "SKU-toy": {"qty_change": -200}}
a = knowing_doing_audit(b, actions)
assert set(a["under_reaction"]) == {"SKU-thermo", "SKU-bottle"}, "两例 knowing-doing 必须检出"
assert a["over_reaction"] == ["SKU-toy"], "过度反应单独计账"
print(f"[✓] STOCKTAKE 审计：knowing-doing 率 {a['knowing_doing_rate']}，"
      f"反应不足 {len(a['under_reaction'])} 例 vs 过度反应 {len(a['over_reaction'])} 例分账——单指标评判已禁用")
```

---

## ④ 技能关联

- 架构配对：[Skill-SabreAgent-DesignTime-Inventory-Control](Skill-SabreAgent-DesignTime-Inventory-Control.md)——SabreAgent 的 design-time 冻结架构从结构上压缩 knowing-doing 空间
- 诊断互补：[Skill-Manufacturing-Causal-Diagnostic-Copilot](Skill-Manufacturing-Causal-Diagnostic-Copilot.md)——因果诊断定位行动失效的根因层
- 经营闭环：[Skill-Enterprise-Analytics-Asset-Flywheel](../09-DataAgent-LLM/Skill-Enterprise-Analytics-Asset-Flywheel.md)——knowing-doing 损失入经营分析资产

---

## ⑤ 商业价值评估

| 维度 | 评估 |
|---|---|
| 落地难度 | 低——信念陈述模板+审计逻辑是纯流程工程 |
| 效果杠杆 | 高——滞销与缺货损失的根因分账直接指导改进资源分配 |
| 风险点 | 信念陈述的事后粉饰（需与行动时间戳对账）；oracle 参照在真实世界的不可完全计算性 |
| 母婴适配 | 季节品+安全刚需品并存，knowing-doing 双向损失都巨大 |

