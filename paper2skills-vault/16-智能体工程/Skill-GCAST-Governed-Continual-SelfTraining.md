---
title: G-CAST Governed Continual Self-Training — 契约演化时 reward 漂移是静默失配
doc_type: knowledge
module: 16-智能体工程
topic: gcast-governed-continual-selftraining
status: stable
created: 2026-12-08
updated: 2026-12-08
owner: self
source: arXiv:2611.17814
roadmap_phase: phase4
expert_seats:
  - AGT-022
---

# Skill Card: G-CAST — 运营 agent 持续自训练的最大风险：能力涨了、对齐漂移了

> **论文**：G-CAST: Governed Continual Self-Training for E-Commerce Agents under Evolving Demands (2026)
> **arXiv**：2611.17814 | **画布机制**: `C-031 商品资料管理` | **席位**: `AGT-022`
> **反直觉来源**：电商运营 agent 上线后需求持续演化（新工具/新技能/新 SOP），持续自训练看似必然——但论文揭示核心风险不是「学不会新能力」而是**模型、训练证据、reward 三者随 harness 演化而失配**：新能力超出旧契约时，固定 reward 把正确的新行为当错误惩罚。G-CAST 已部署于 Yuancai（cai.1688.com，B2B 场景）——治理持续训练的不是技术而是**契约演化的同步机制**。
> **业务桥**：Amazon 商品与搜索运营席（AGT-022 觅位）的运营 agent 生命周期治理——agent 不是一次交付品而是契约演化中的持续对齐工程。

---

## ① 算法原理

### 核心思想

agent harness（工具集/技能/SOP）演化时，行为契约随之扩大，但训练证据与 reward 模型往往停留在旧契约——新正确行为被旧 reward 扣分，自训练把 agent 往旧世界拉回。G-CAST 的治理核心：契约变更时同步更新训练证据分布与 reward，不确定性-正确性解耦的权重适配。

### 关键机制

- **三角失配**：model / training evidence / reward 随 harness 演化漂移。
- **契约同步**：新能力引入时必须同步更新 reward 与证据分布。
- **已部署验证**：Yuancai B2B 真实生产环境运行。

### 关键数字

部署于 cai.1688.com（B2B）；失配机制跨场景验证。

---

## ② 母婴出海应用案例

**AGT-022 觅位的运营 agent 契约治理**：listing 优化/广告调整/竞品监测等运营 agent 上线后，SOP 与工具每月都在变（新广告类型/新后台字段/新政策红线）。操作规约：第一，**契约变更登记**——每次给 agent 加工具/改 SOP 必须登记「契约变更单」，同步回答三个问题：训练/评测案例是否要更新、验收标准（reward）是否变化、旧行为哪些从此作废——**只加能力不更新验收等于埋漂移地雷**；第二，**新旧行为对照期**——契约变更后 2 周对照期：新行为与旧验收标准并列评分，凡是「新标准说对、旧标准说错」的冲突案例必须人工裁决，冲突清单即 reward 更新清单；第三，**漂移季度审计**——抽 50 个 agent 近期决策，按当前 SOP 复审：合规率下降趋势即漂移信号，漂移超阈值触发再训练或回滚；第四，**回滚预案常备**——每次契约更新保留旧版本快照，漂移不可修复时回滚优先于硬撑。

---

## ③ 代码模板

```python
"""契约治理：变更三问、对照期冲突清单、漂移审计、回滚预案"""

def contract_change_gate(change: dict) -> dict:
    """契约变更三问不全则拒批"""
    required = {"eval_cases_update", "reward_change", "deprecated_behaviors"}
    missing = required - set(change)
    return {"approved": not missing, "missing": sorted(missing),
            "rule": "只加能力不更新验收=埋漂移地雷"}

def shadow_conflict_mine(scored_cases: list) -> dict:
    """对照期：新标准对/旧标准错的冲突即 reward 更新清单"""
    conflicts = [c for c in scored_cases if c["new_standard_pass"] and not c["old_standard_pass"]]
    return {"conflict_count": len(conflicts),
            "rule": "冲突案例人工裁决，冲突清单=reward 更新清单"}

def drift_audit(decisions: list, compliant: list) -> dict:
    """漂移审计：合规率下降=漂移信号"""
    rate = len(compliant) / len(decisions)
    return {"compliance_rate": round(rate, 3),
            "verdict": "触发再训练或回滚" if rate < 0.85 else "健康",
            "rule": "回滚优先于硬撑"}

# 场景 1：三问不全拒批
g = contract_change_gate({"eval_cases_update": 1})
assert not g["approved"] and len(g["missing"]) == 2

# 场景 2：冲突挖掘
m = shadow_conflict_mine([{"new_standard_pass": True, "old_standard_pass": False}, {"new_standard_pass": True, "old_standard_pass": True}])
assert m["conflict_count"] == 1

# 场景 3：漂移审计
d = drift_audit([1]*50, [1]*40)
assert d["compliance_rate"] == 0.8 and "回滚" in d["verdict"]
print(f"[✓] G-CAST 治理：契约三问、对照冲突 {m['conflict_count']} 例、漂移审计 {d['compliance_rate']:.0%}")
```


---

## ④ 技能关联

- 同席演化配对：[Skill-Toolflation-GEO-Spontaneous-Distortion-Risk](../25-搜索流量工程/Skill-Toolflation-GEO-Spontaneous-Distortion-Risk.md)——漂移与操纵同为 agent 演化的暗面
- 静默错误家族：[Skill-RITE-Silent-ToolError-Resilience-Eval](Skill-RITE-Silent-ToolError-Resilience-Eval.md)——静默失配与静默错误的家族呼应
- 工具管理：[Skill-ATAT-Trace-Driven-Toolset-Optimization](Skill-ATAT-Trace-Driven-Toolset-Optimization.md)——工具集优化是契约变更的高发源头

---

## ⑤ 商业价值评估

| 维度 | 评估 |
|---|---|
| 落地难度 | 低——变更单与审计是运营机制 |
| 效果杠杆 | 中高——防漂移即防 agent 资产贬值 |
| 风险点 | 审计抽样成本（季度 50 例可控） |
| 母婴适配 | 平台规则高频变动类目，契约演化最快 |
