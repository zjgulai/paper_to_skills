---
title: MarketingSynth Synthetic Audience Calibration — 合成受众三级保真与校准样本预算
doc_type: knowledge
module: 14-用户分析
topic: marketingsynth-synthetic-audience-calibration
status: stable
created: 2026-12-08
updated: 2026-12-08
owner: self
source: arxiv:2612.05544
roadmap_phase: phase4
expert_seats:
  - AGT-007
---

# Skill Card: MarketingSynth — 合成受众的接地、校准与样本预算分配

> **论文**：MarketingSynth: Grounding and Calibrating Synthetic Audiences for Marketing Research (2026)
> **arXiv**：2612.05544 | **画布机制**: `C-018 消费者需求洞察` | **席位**: `AGT-007`
> **反直觉来源**：合成受众的失败不是一种失败而是三种——个体保真、过程保真、总体保真各有独立病因；行为接地信息换成「错人/打乱/无关」信息保真度分别掉 .435/.427/.361，证明接地质量比接地数量关键；而总体分布失真只需 200 个真实校准样本即可修复，盲目加大样本到 800 边际收益骤减。
> **业务桥**：市场竞争与机会研究席（AGT-007 望野）用合成受众做新品概念测试、广告文案预选时的保真度门禁与校准预算指南；小样本校准替代全量调研直接降低机会研究成本。

---

## ① 算法原理

### 核心思想

LLM 合成受众可以补充真人调研，但「什么人类数据、多少人类数据才能保真」一直是开问题。MarketingSynth 用 1,051 条真实调研记录（39 个已投放 campaign）构建 matched human–synthetic 框架，把保真度拆成三级分账：**个体保真**（合成受访者能否复现真人回答与个体差异）、**过程保真**（能否复现回答背后的中间推理状态）、**总体保真**（边际分布与构念-结果关系是否与真人总体一致）。核心发现：三级保真各有独立病因——个体保真靠行为接地（behavioral grounding），过程保真靠启发式引导（elicitation），总体保真靠小样本校准（calibration），没有单一手段能同时修复三级。

### 关键机制

- **行为接地是最大杠杆**：把真人的行为属性注入 persona 后，换成错人、打乱、无关信息保真度分别下降 .435、.427、.361——接地内容的真实性比有无接地更重要。
- **启发式引导修复过程保真**：[LEARN_MORE] 式 elicitation 提升结果保真与构念-结果关系对应。
- **校准样本的边际收益曲线**：校准样本从 nH=25 加到 800，系数 MAE 从约 0.24 降到 0.14（nH=800 时 0.11），但 nH=200 时相关与系数误差已双双收敛——200 是性价比拐点。

### 关键数字

1,051 条人类调研记录 × 39 个已投放 campaign；接地消融保真度降幅 .435/.427/.361；系数 MAE 随校准样本 0.24→0.14。

---

## ② 母婴出海应用案例

**市场竞争与机会研究席（AGT-007 望野）的合成受众使用门禁**：母婴新品概念测试（「可折叠餐椅 vs 便携餐椅哪个概念更有市场」）用合成受众可以把调研成本从数万美元压到数百，但 MarketingSynth 证明未校准的合成受众会系统性压缩分布、扭曲构念关系——直接读数会误判机会。席位操作规约：第一，合成受众上岗前必须按三级保真分账验收——个体级用 50 个真人对照样本测回答分布重合度，过程级抽查推理链合理性，总体级用 nH≥200 校准样本修复边际分布；第二，行为接地信息必须来自目标细分真实画像（孕妈月龄、喂养方式、居住城市层级），**禁用「差不多」的通用 persona**——论文证明错配接地比不接地更糟；第三，校准预算按边际曲线分配：200 真实样本是拐点，超过 400 的调研预算审批时要求额外收益论证。红线：合成受众结论进入选品决策时必须附校准状态声明，未校准结论只能用于假设生成、不能用于机会否定。

---

## ③ 代码模板

```python
"""MarketingSynth 合成受众三级保真验收门：接地质量校验、校准样本拐点、未校准结论限用"""

FIDELITY_TIERS = ["individual", "process", "population"]
CALIBRATION_KNEE = 200  # nH=200 后 MAE 收益骤减
MIN_CALIBRATION_FOR_DECISION = 200

def grounding_quality_check(grounding_type: str) -> dict:
    """行为接地质量分级：真实接地 > 无接地 > 错配接地（错配比没有更糟）"""
    fidelity_drop = {"wrong_person": 0.435, "shuffled": 0.427, "irrelevant": 0.361, "none": 0.0}
    drop = fidelity_drop.get(grounding_type, 0.0)
    return {"type": grounding_type, "fidelity_drop": drop,
            "worse_than_nothing": grounding_type in ("wrong_person", "shuffled", "irrelevant")}

def calibration_budget_advise(nh: int) -> dict:
    """校准样本预算建议：200 拐点前优先补齐，超 400 需额外论证"""
    if nh < CALIBRATION_KNEE:
        return {"verdict": "不足", "action": f"补到 {CALIBRATION_KNEE}", "decision_use": False}
    if nh <= 400:
        return {"verdict": "达标", "action": "可用于决策", "decision_use": True}
    return {"verdict": "超拐点", "action": "边际收益递减，需论证追加理由", "decision_use": True}

def audience_gate(fidelity: dict, nh: int, purpose: str) -> dict:
    missing = [t for t in FIDELITY_TIERS if t not in fidelity]
    if missing:
        return {"pass": False, "reason": f"缺保真分账: {missing}"}
    weak = [t for t in FIDELITY_TIERS if fidelity[t] < 0.6]
    cal = calibration_budget_advise(nh)
    if purpose == "机会否定" and (weak or not cal["decision_use"]):
        return {"pass": False, "reason": f"否定决策需全级达标+足量校准, weak={weak}", "限制": "仅可用于假设生成"}
    return {"pass": not weak, "weak_tiers": weak, "calibration": cal["verdict"]}

# 场景 1：错配接地比无接地更糟
g = grounding_quality_check("wrong_person")
assert g["worse_than_nothing"] and g["fidelity_drop"] == 0.435
assert grounding_quality_check("none")["fidelity_drop"] == 0.0

# 场景 2：校准预算拐点
assert calibration_budget_advise(150)["verdict"] == "不足"
assert calibration_budget_advise(200)["decision_use"] is True
assert calibration_budget_advise(600)["verdict"] == "超拐点"

# 场景 3：未校准受众做机会否定被拒
r = audience_gate({"individual": 0.72, "process": 0.55, "population": 0.68}, 150, "机会否定")
assert not r["pass"] and "仅可用于假设生成" in r["限制"]

# 场景 4：达标受众放行
r2 = audience_gate({"individual": 0.72, "process": 0.66, "population": 0.71}, 220, "机会肯定")
assert r2["pass"] and r2["calibration"] == "达标"
print(f"[✓] MarketingSynth 验收门：错配接地检出、拐点 {CALIBRATION_KNEE} 生效、未校准否定决策拦截")
```


---

## ④ 技能关联

- 同席执行配对：[Skill-OranSim-Prelaunch-Campaign-Simulation](Skill-OranSim-Prelaunch-Campaign-Simulation.md)——本卡管合成受众「能不能信」、OranSim 管「怎么用」，AGT-007 双卡闭环
- 社区心智仿真参照：[Skill-UGC-Community-Resonance-Social-CoT](Skill-UGC-Community-Resonance-Social-CoT.md)——persona 阵列模拟社区心智的同族方法
- 商业深研同席卡：[Skill-Commercial-Deep-Research-Cognitive-Synthesis](../09-DataAgent-LLM/Skill-Commercial-Deep-Research-Cognitive-Synthesis.md)——机会研究的另一半（桌面研究侧）

---

## ⑤ 商业价值评估

| 维度 | 评估 |
|---|---|
| 落地难度 | 中——框架清晰但需 200 真人校准样本打底，冷启动有成本 |
| 效果杠杆 | 高——概念测试/文案预选成本数量级下降；错配接地警示避免假精确决策 |
| 风险点 | 未校准结论外溢到否定决策（已编码拦截）；三级保真混为一谈 |
| 母婴适配 | 细分画像维度明确（月龄/喂养/城市层级），接地信息可得性好 |
