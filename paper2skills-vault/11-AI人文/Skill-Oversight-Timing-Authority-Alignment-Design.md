---
title: Oversight Timing Authority Alignment Design — 监督时机-权限-注意力对齐设计
doc_type: knowledge
module: 11-AI人文
topic: oversight-timing-authority-alignment-design
status: stable
created: 2026-12-05
updated: 2026-12-05
owner: self
source: arxiv:2604.04918
roadmap_phase: phase4
expert_seats:
  - AGT-048
  - AGT-004
---

# Skill Card: Oversight Timing Authority Alignment Design — 监督时机-权限-注意力对齐设计

> **论文**：Comparing Human Oversight Strategies for Computer-Use Agents (2026)
> **arXiv**：2604.04918 | **桥梁**: 11-AI人文 ↔ 10-MAS | **画布机制**: `C-017 承接资格 / C-016 权限边界` | **席位**: `AGT-048`, `AGT-004`
> **反直觉来源**：论文用真人实验推翻直觉：给用户更多控制权并不能改善监督——问题动作一旦发生，用户只拦截了 21%，且各种策略间无显著差异。真正决定成败的是问题动作是否发生：计划式监督把发生率降低 76%。而控制权常常来得太早或太晚，用户在关键时刻判断的是「做得对不对」而非「安不安全」。
> **业务桥**：母婴组织的 Agent 监督设计不能停留在「每步都加确认按钮」或「高风险才确认」。客服、履约、改价动作的破坏发生在毫秒间，人看到时已无法撤回。监督的价值在前置约束，不在事后拦截。

---

## ① 算法原理

### 核心思想

监督有效性取决于权限、时机、注意力三者在决策关键点的对齐：前置计划（把监督写进执行计划）能预防问题动作发生，但会抑制运行时审视；运行时确认给足控制权却困于时机错配。设计含义是分层：不可逆动作前置约束，可逆动作事后审计，关键决策点显式对齐人的注意力。论文真人实验显示：计划式策略把问题动作发生率降低 76%，但一旦到达执行，用户仅拦截 21%，主杠杆只能是预防发生。

### 数学直觉

把监督效果分解为 `P(uncorrected) = P(occur) × P(miss|occur)`。实验证据显示策略显著影响 `P(occur)`（计划式优势）但对 `P(miss|occur)` 无显著影响（各策略拦截率均低）。因此降低总体风险的主杠杆是压低 `P(occur)`，而非提高运行时拦截率。

### 关键假设与迁移

- 实验基于 computer-use agent 的 Web 会话，迁移到后台批处理 Agent 时需重新验证。
- 前置计划约束不了计划外的 safeguard，仍需运行时兜底。
- 拦截率低是注意力与时机问题，不是用户能力问题，培训无法替代设计。

## ② 母婴出海应用案例

### 场景1：批量改价监督设计

- **业务问题**：现行设计是「高风险改价逐一确认」，运营在几十个确认弹窗后进入麻木状态，错价照样放行。
- **预期产出**：重设计为分层：类目最低价等不可逆约束前置写死，可逆改价事后审计抽检，关键决策点用显式中断对齐注意力。
- **三轨验证**：成本是审批系统改造；合规上降低错价事故率；风险是前置约束覆盖不全时运行时拦截依然不可靠。
### 场景2：客服自动回复放行

- **业务问题**：客服 Agent 的回复逐条确认会让客服专员失去审视意愿，全部放行又风险过高。
- **预期产出**：输出分层策略：退款承诺类前置规则约束，普通回复事后抽检，争议场景强制人工接管。
- **三轨验证**：成本是规则梳理；合规上避免错误承诺；风险是抽检比例过低漏掉系统性偏差。

## ③ 代码模板

```python
def risk_outcome(p_occur: float, p_miss_given_occur: float) -> float:
    return round(p_occur * p_miss_given_occur, 4)

strategies = {
    "action-confirmation": (0.833, 0.79),
    "risk-gated": (0.875, 0.79),
    "plan-based": (0.60, 0.79),
}
for name, (po, pm) in sorted(strategies.items()):
    print(f"{name}: P(uncorrected)={risk_outcome(po, pm)}")

base = risk_outcome(*strategies["action-confirmation"][:1], strategies["action-confirmation"][1])
plan = risk_outcome(*strategies["plan-based"][:1], strategies["plan-based"][1])
reduction = round((base - plan) / base * 100, 1)
print(f"plan-based vs confirmation: uncorrected risk -{reduction}%")
assert plan < base

p_miss = strategies["plan-based"][1]
print(f"note: P(miss|occur)={p_miss} 各策略近似，主杠杆是压低发生率")
assert abs(strategies["action-confirmation"][1] - strategies["plan-based"][1]) < 0.05

def design_layer(action_reversible: bool, consequence: str) -> str:
    if not action_reversible or consequence == "severe":
        return "FRONTLOAD_CONSTRAINT"
    return "POST_AUDIT"

assert design_layer(False, "severe") == "FRONTLOAD_CONSTRAINT"
assert design_layer(True, "minor") == "POST_AUDIT"
print("design: irreversible/severe -> frontload; reversible/minor -> post-audit")
print("[✓] 监督时机-权限-注意力对齐设计测试通过")
```

## ④ 技能关联

- **前置/可组合**：[Skill-Human-AI-Calibrated-Trust](Skill-Human-AI-Calibrated-Trust.md)：提供人机信任校准基线。
- **前置/可组合**：[Skill-Human-AI-Trust-Calibration-Maternal](Skill-Human-AI-Trust-Calibration-Maternal.md)：提供母婴场景的信任校准先例。
- **前置/可组合**：[Skill-Agent-Tool-Scope-Policy-Decision-Gate](../16-智能体工程/Skill-Agent-Tool-Scope-Policy-Decision-Gate.md)：提供前置权限约束的工程实现。
- **延伸技能**：可作为 Round 13 评估验收与人机监督闭环的一环，与本轮其他评估、验证、监督卡组合使用。

## ⑤ 商业价值评估

- **ROI 预估（业务假设，非生产事实）**：错价/错承诺事故的单次损失远超审批系统改造；同时减少低价值确认弹窗可释放运营注意力，收益以事故率下降与审批吞吐提升共同衡量。
- **实施难度**：⭐⭐⭐☆☆；主要成本在仿真环境、标注、审计接口或流程接入，不在算法本身。
- **优先级**：⭐⭐⭐⭐☆；涉及资损、权限、合规或不可逆动作的场景优先。
