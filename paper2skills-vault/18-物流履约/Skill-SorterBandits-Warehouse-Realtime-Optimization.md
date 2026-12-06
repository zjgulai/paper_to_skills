---
title: Warehouse Sorter Bayesian Contextual Bandits — 分拣机实时优化的样本效率突围
doc_type: knowledge
module: 18-物流履约
topic: sorterbandits-warehouse-realtime-optimization
status: stable
created: 2026-12-08
updated: 2026-12-08
owner: self
source: arXiv:2606.23977
roadmap_phase: phase4
expert_seats:
  - AGT-020
---

# Skill Card: Sorter Bandits — 分拣实时优化为什么不能用深度 RL：样本效率是生死线

> **论文**：A Comparative Study of Bayesian Contextual Bandits for Real-Time Warehouse Sorter Optimization (2026)
> **arXiv**：2606.23977 | **画布机制**: `C-029 供给与交付准备` | **席位**: `AGT-020`
> **反直觉来源**：深度 RL 在仿真里很强，但分拣机实时优化的真实约束是**样本饥饿**——RL 需要成千上万样本训练，而分拣线每分钟都在烧钱，试错成本实时计价。Bayesian contextual bandits 用后验不确定性指导探索，5000 样本量级即可上线运行（context 维度 14、action 维度 6 的真实系统快照）。实时运营优化的算法选型标准不是上限性能而是**到达可用性能的样本成本**。
> **业务桥**：仓储履约与退货处置席（AGT-020 行舟）的自动化选型原则——设备层实时优化问题优先考虑 bandit 类样本高效方法，深度 RL 留给可离线仿真的场景。

---

## ① 算法原理

### 核心思想

仓库分拣机（sorter）把包裹分配到不同滑槽/线路，实时决策影响吞吐与错分。研究系统对比 Bayesian contextual bandits 各变体：context 14 维系统状态、action 6 维控制向量，奖励为系统性能函数。后验均值+不确定性的探索策略在有限样本下收敛远快于朴素 RL。

### 关键机制

- **样本效率优先**：5000 个 [context, action, reward] 元组即构成可用训练集——在线试错成本可控。
- **后验探索**：不确定性高的动作获得探索 bonus，避免无信息随机试错。
- **实时性**：分拣决策毫秒-秒级，模型推理与更新必须轻量。

### 关键数字

5000 样本训练集；context 14 维、action 6 维；对比研究确认样本效率优势。

---

## ② 母婴出海应用案例

**AGT-020 行舟的自动化选型决策树**：母婴仓自动化升级时，设备商推荐的「AI 优化」方案必须过三问。第一问，**试错成本谁付**——深度 RL 类方案上线初期的大量探索错误（错分/拥堵）折算成履约成本是多少，供应商是否敢签探索期损耗上限；第二问，**样本效率证据**——要求供应商给出「到达标称性能所需样本量/时间」数据，千级样本内可达标的 bandit 类方案优先于十万级样本的 RL 方案；第三问，**仿真-现实鸿沟**——只在仿真里验证的方案要求先做 2-4 周影子模式（只建议不执行），影子期命中率达标才放行执行权。分拣/包装/贴标等设备层决策皆适用此决策树。

---

## ③ 代码模板

```python
"""分拣自动化选型：样本效率三问、探索损耗上限、影子模式准出"""

def vendor_three_questions(answers: dict) -> dict:
    """设备 AI 方案三问"""
    cost_capped = answers.get("exploration_cost_capped", False)
    sample_evidence = answers.get("sample_efficiency_samples", 10**9)
    shadow_done = answers.get("shadow_mode_weeks", 0) >= 2
    score = sum([cost_capped, sample_evidence <= 10000, shadow_done])
    return {"score": score, "approved": score == 3,
            "verdict": "三问过签" if score == 3 else f"缺口 {3-score} 项——不得签执行权"}

def sample_efficiency_class(method: str) -> dict:
    """算法选型：实时设备层 bandit 优先"""
    table = {"bayesian_bandit": (1000, 10000), "deep_rl": (100000, 10**7)}
    lo, hi = table.get(method, (10**6, 10**8))
    return {"method": method, "samples_needed": (lo, hi),
            "verdict": "设备层实时优化适用" if hi <= 10000 else "仅限可离线仿真场景"}

def shadow_mode_gate(hit_rate: float, threshold: float = 0.9) -> dict:
    """影子模式准出：命中率达标才放行执行权"""
    return {"hit_rate": hit_rate, "approved": hit_rate >= threshold,
            "rule": "影子期只建议不执行，达标再放权"}

# 场景 1：三问不全拒签
v = vendor_three_questions({"exploration_cost_capped": True, "sample_efficiency_samples": 5000, "shadow_mode_weeks": 0})
assert not v["approved"]
v2 = vendor_three_questions({"exploration_cost_capped": True, "sample_efficiency_samples": 5000, "shadow_mode_weeks": 3})
assert v2["approved"]

# 场景 2：选型分类
s = sample_efficiency_class("bayesian_bandit")
assert "适用" in s["verdict"]
assert "仅限" in sample_efficiency_class("deep_rl")["verdict"]

# 场景 3：影子准出
sh = shadow_mode_gate(0.93)
assert sh["approved"]
assert not shadow_mode_gate(0.85)["approved"]
print(f"[✓] 分拣选型：三问门禁、bandit 样本效率优先、影子模式准出")
```


---

## ④ 技能关联

- 同席拣选配配：[Skill-JointPicking-OrderBatching-Picking-Heuristics](Skill-JointPicking-OrderBatching-Picking-Heuristics.md)——拣选与分拣的仓内动作双卡
- 投资审计同族：[Skill-OfflineRL-Feasibility-Audit-SupplyOps](../04-供应链/Skill-OfflineRL-Feasibility-Audit-SupplyOps.md)——日志可行性审计与样本效率三问同为自动化投资前置闸
- 设计期蒸馏互补：[Skill-SabreAgent-DesignTime-Inventory-Control](../04-供应链/Skill-SabreAgent-DesignTime-Inventory-Control.md)——运行时零 LLM 的设计哲学呼应样本效率优先

---

## ⑤ 商业价值评估

| 维度 | 评估 |
|---|---|
| 落地难度 | 低——三问决策树与影子模式是采购流程变更 |
| 效果杠杆 | 中高——避免自动化项目的探索期灾难性损耗 |
| 风险点 | 供应商样本效率数据真实性（影子模式兜底） |
| 母婴适配 | 大促峰值波动大，实时优化价值高但探索成本同样高 |
