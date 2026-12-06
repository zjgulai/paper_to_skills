---
title: Synthetic Users Fail — 合成用户何时失效：跨域基准揭示 LLM 模拟问卷的结构性错误继承
doc_type: knowledge
module: 04-供应链
topic: syntheticusersfail-crossdomain-benchmark
status: stable
created: 2026-12-08
updated: 2026-12-08
owner: self
source: arXiv:2607.26348
roadmap_phase: phase4
expert_seats:
  - AGT-013
---

# Skill Card: 合成用户失效——结构化错误的规模化继承：产品验证用合成用户的边界在哪里

> **论文**：When Synthetic Users Fail: A Cross-Domain Benchmark of LLM-Simulated Human Survey Responses (2026)
> **arXiv**：2607.26348 | **画布机制**: `C-046 产品验证` | **席位**: `AGT-013`
> **反直觉来源**：统一协议在**四个模型、两个模型家族、8B 到前沿能力范围**上，应用于**两个独立真实人类应答数据域**测试合成用户。论文点出要害：**这正是未被察觉的失败代价高昂的场景——如果合成用户以结构化方式出错，由此产生的决策会在规模上继承该错误**。合成用户不是「便宜一点的真人」，它是一种证据生产组件——**与任何此类组件一样，在信任之前应针对预期用途验证确认**。核心纪律：合成用户在验证流程中的角色是「证据放大器」而非「证据替代品」——用它做假设筛选与样本量预实验，关键决策必须保留真人验证锚点。
> **业务桥**：求证席（AGT-013）证据治理层——母婴产品验证（概念测试/包装测试/说明书理解测试）中合成用户的使用边界。

---

## ① 算法原理

### 核心思想

合成用户的失败模式不是随机噪声而是**结构化偏差**——系统性偏向某类应答分布。随机噪声可以被样本量稀释，结构化偏差随样本量放大——越大规模的合成测试越自信地错。

### 关键机制

- **结构化错误继承**：合成用户的偏差以结构化方式传入决策——错误不是稀释而是放大。
- **域依赖失效**：跨两个独立域表现不一——在一个域验证过不代表另一域可用。
- **用途适配验证**：合成用户组件必须针对「预期用途」验证——通用准确性声明无意义。

### 关键数字

4 个模型×2 个模型家族×8B-前沿能力范围×2 个独立真实应答数据域的统一协议基准。

---

## ② 母婴出海应用案例

**AGT-013 的合成用户三闸**：母婴产品验证成本高昂（妈妈用户招募难/测试周期长），合成用户诱惑极大。第一闸，**用途分级准入**——合成用户按验证用途分级准入：L1 假设生成（头脑风暴/方向筛选）自由使用、L2 预实验（问卷试答/流程压力测试）允许、L3 决策证据（概念定生死/包装定稿）禁用——分级依据是错误继承的代价不对称：筛选错了真人验证兜住，定稿错了直接上市；第二闸，**品类域校准档案**——母婴应答有强领域特性（安全敏感度/情感权重/专家知识），合成用户在母婴域的偏差方向必须实测建档：用历史真人测试数据做回放对比，偏差方向与幅度成文——「在别的品类准」不构成母婴品类的使用资格；第三闸，**混合证据强制配比**——任何含合成证据的验证报告必须标注合成/真人样本比，且关键结论必须有真人锚点子集复核：合成证据权重不得超过结论支撑的一半——证据报告不标注合成比例的团队，等于在决策链里投放未申报的偏差。

---

## ③ 代码模板

```python
"""合成用户：用途分级、域校准、证据配比"""

USAGE_TIERS = {"L1_假设生成": "自由", "L2_预实验": "允许", "L3_决策证据": "禁用"}

def usage_gate(tier: str, method: str) -> dict:
    """合成用户按用途分级"""
    if method == "synthetic" and tier == "L3_决策证据":
        return {"permitted": False,
                "rule": "筛选错了真人验证兜住，定稿错了直接上市——错误继承代价不对称"}
    return {"permitted": True}

def domain_calibration(domain: str, calibrated_domains: list) -> dict:
    """域校准档案强制"""
    if domain not in calibrated_domains:
        return {"qualified": False,
                "rule": "「在别的品类准」不构成母婴品类的使用资格——偏差方向必须实测建档"}
    return {"qualified": True}

def evidence_ratio_gate(report: dict) -> dict:
    """合成/真人配比披露与上限"""
    syn = report.get("synthetic_n", 0)
    real = report.get("real_n", 0)
    if not report.get("ratio_disclosed"):
        return {"admissible": False,
                "rule": "不标注合成比例=在决策链里投放未申报的偏差"}
    if syn > real:
        return {"admissible": False,
                "rule": "合成证据权重不得超过结论支撑的一半"}
    return {"admissible": True, "ratio": round(syn / max(real, 1), 2)}

# 场景 1：用途分级
assert not usage_gate("L3_决策证据", "synthetic")["permitted"]
assert usage_gate("L1_假设生成", "synthetic")["permitted"]
assert usage_gate("L3_决策证据", "real")["permitted"]

# 场景 2：域校准
assert not domain_calibration("母婴", ["3C", "服装"])["qualified"]
assert domain_calibration("母婴", ["母婴", "3C"])["qualified"]

# 场景 3：证据配比
e = evidence_ratio_gate({"synthetic_n": 100, "real_n": 150, "ratio_disclosed": True})
assert e["admissible"]
assert not evidence_ratio_gate({"synthetic_n": 200, "real_n": 50, "ratio_disclosed": True})["admissible"]
assert not evidence_ratio_gate({"synthetic_n": 100, "real_n": 150, "ratio_disclosed": False})["admissible"]
print(f"[✓] 合成用户三闸：L3 禁入、域校准、配比披露")
```


---

## ④ 技能关联

- 用户仿真联动：[Skill-VISTA-Interactive-User-Simulation-Toolkit](../16-智能体工程/Skill-VISTA-Interactive-User-Simulation-Toolkit.md)——保真度≠行为覆盖度的工具层实证
- 阶段验收联动：[Skill-Stage-Gate-Requirement-Traceability-Contract](Skill-Stage-Gate-Requirement-Traceability-Completeness.md)——阶段门禁的证据资格口径
- OPE 同族：[Skill-PFN-OffPolicy-Evaluation-InContext](../02-A_B实验/Skill-PFN-OffPolicy-Evaluation-InContext.md)——分布外必须诚实标注的方法论同族

---

## ⑤ 商业价值评估

| 维度 | 评估 |
|---|---|
| 落地难度 | 低——分级与配比是流程纪律 |
| 效果杠杆 | 高——防止大规模结构化错误进入产品决策 |
| 风险点 | 域校准建档需要历史真人数据积累 |
| 母婴适配 | 安全敏感+情感权重品类，合成偏差方向尤其不可测 |
