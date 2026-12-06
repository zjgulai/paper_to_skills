---
title: Ad-Analytics Trajectory-Aware Eval — 轨迹感知的真实平台广告分析评估
doc_type: knowledge
module: 13-广告分析
topic: ad-analytics-trajectory-aware-eval
status: stable
created: 2026-12-05
updated: 2026-12-05
owner: self
source: arxiv:2602.14257
roadmap_phase: phase4
expert_seats:
  - AGT-032
---

# Skill Card: Ad-Analytics Trajectory-Aware Eval — 轨迹感知广告分析评估

> **论文**：AD-Bench: A Real-World, Trajectory-Aware Advertising Analytics Benchmark for LLM Agents (2026)
> **arXiv**：2602.14257 | **画布机制**: `C-026 产品验证` | **席位**: `AGT-032`
> **反直觉来源**：评估集的最大成本不是标注而是折旧——业务规则一变静态答案就报废。AD-Bench 用「重放专家轨迹动态重算答案」让评估资产永不过时；且答对但路径错的蒙对型 agent 必须被轨迹覆盖率识别出来。
> **业务桥**：母婴出海雇佣广告分析 agent 前的资格考试：L3 复杂诊断未达双键门槛的 agent 禁止自主执行预算再分配。

---

## ① 算法原理

### 核心思想

广告营销分析场景的 agent 评估有两个既有 benchmark 无法覆盖的痛点：(1) 任务需要多轮调用专业工具（报表查询/漏斗分析/人群洞察），不是单轮问答；(2) **ground-truth 答案会随数据与平台规则演进而过时**——静态标注的答案三个月后就是错的。AD-Bench 从生产广告平台采集 2,000 条真实用户营销分析请求，专家用标准营销工具解题并记录 tool-call 轨迹，形成 (问题, 执行轨迹) 对；清洗后 823 条实例、最终精选 225 条评估集，按 L1-L3 三难度分层。

### 关键机制

- **动态 ground-truth pipeline**：不冻结静态答案，而是按需**重放专家轨迹**对当前环境重新生成参考答案——业务规则演进下答案永不过时。这是「评估资产抗折旧」的范式。
- **轨迹感知评估**：联合测量端到端答案正确性（Pass@k）与**轨迹覆盖率**——答对但路径错（蒙对/绕弯）不算真会。

### 关键数字

最强模型 Claude Opus 4.7 总体 **Pass@1 76.9%、Pass@3 80.4%、轨迹覆盖 82.7%**，但在 L3（多轮多工具协作）掉到 **Pass@1 61.4%、Pass@3 65.1%**——即便 SOTA agent 在复杂广告分析上仍有实质缺口，简单查询的分数不代表投放诊断能力。

---

## ② 母婴出海应用案例

**效果广告投放席（AGT-032）雇佣分析 agent 前的资格考试**：母婴出海的广告分析请求真实分布是——L1「昨天美国站 ROAS 多少」、L2「为什么上周 CPA 涨了，拆渠道看」、L3「黑五期间 TikTok 和 Meta 预算再平衡，考虑库存约束和素材疲劳，给方案」。AD-Bench 的两个设计直接可移植：(1) 把内部金牌优化师的 tool-call 轨迹录下来当动态答案键，平台规则变了就重放重算，评估集永不报废；(2) 录用 agent 时不仅看答案对错，还看轨迹覆盖——一个靠猜对答案但跳过库存校验的 agent 在真实投放中会烧钱。席位红线：**L3 成绩低于阈值的 agent 禁止自主执行预算再分配，只能出建议稿**。

---

## ③ 代码模板

```python
"""AD-Bench 双键评估：动态答案重放 + 轨迹覆盖率联合判定"""
import json, hashlib

def replay_trajectory(trajectory: list, current_env: dict) -> dict:
    """重放专家 tool-call 轨迹，对当前环境重新生成参考答案"""
    ctx = {}
    for step in trajectory:
        tool, args = step["tool"], step["args"]
        key = f"{tool}:{json.dumps(args, sort_keys=True)}"
        ctx[key] = current_env["tools"][tool](args)  # 用当前数据重算
    merged = {}
    for step_out in ctx.values():
        if isinstance(step_out, dict):
            merged.update(step_out)
    return {"answer": merged, "n_steps": len(trajectory)}

def trajectory_coverage(agent_steps: list, expert_steps: list) -> float:
    """轨迹覆盖率：agent 命中的关键工具调用比例"""
    expert_keys = {f"{s['tool']}|{json.dumps(s['args'], sort_keys=True)[:40]}" for s in expert_steps}
    agent_keys = {f"{s['tool']}|{json.dumps(s['args'], sort_keys=True)[:40]}" for s in agent_steps}
    return len(expert_keys & agent_keys) / max(len(expert_keys), 1)

# --- 模拟环境：平台规则演进后 ROAS 口径变化 ---
env_v2 = {"tools": {
    "query_roas": lambda a: {"roas": 2.31, "window": a["days"], "attribution": "7dc-v2"},
    "breakdown_channel": lambda a: {"meta": 1.9, "tiktok": 2.8},
}}
expert_traj = [
    {"tool": "query_roas", "args": {"days": 7, "market": "us"}},
    {"tool": "breakdown_channel", "args": {"level": "channel"}},
]
ref = replay_trajectory(expert_traj, env_v2)
assert ref["answer"]["attribution"] == "7dc-v2", "动态答案必须反映当前口径而非过期标注"

# agent A：答案对但抄近路（跳过 channel 拆解）；agent B：完整轨迹
agent_a = [{"tool": "query_roas", "args": {"days": 7, "market": "us"}}]
agent_b = expert_traj
cov_a, cov_b = (trajectory_coverage(x, expert_traj) for x in (agent_a, agent_b))
assert abs(cov_b - 1.0) < 1e-9 and cov_a < 0.6, "轨迹覆盖必须区分蒙对与真会"

# L3 门禁：复杂任务双键联合判定
def l3_certified(pass_at_1: float, coverage: float, floor=0.7) -> bool:
    return pass_at_1 >= floor and coverage >= floor
assert not l3_certified(0.614, cov_a), "L3 低分+低覆盖必须拒绝自主预算权限"
assert l3_certified(0.78, cov_b), "双键达标才授予执行权"
print(f"[✓] 动态答案键重放通过（{ref['n_steps']} 步）；轨迹覆盖 A={cov_a:.2f}/B={cov_b:.2f}，"
      f"L3 双键门禁生效")
```

---

## ④ 技能关联

- 互补：[Skill-RL-Autobidding-Agent-Multi-Platform](Skill-RL-Autobidding-Agent-Multi-Platform.md)——执行型 agent 的能力评测可复用轨迹覆盖口径
- 上游方法：[Skill-Agent-Error-Recovery-Checkpoint-Harness](../16-智能体工程/Skill-Agent-Error-Recovery-Checkpoint-Harness.md)——多轮工具链的错误恢复评估
- 下游治理：[Skill-Coevolutionary-Multiagent-Ad-Delivery](Skill-Coevolutionary-Multiagent-Ad-Delivery.md)——共进化 agent 上线前应过本卡双键门禁

---

## ⑤ 商业价值评估

| 维度 | 评估 |
|---|---|
| 落地难度 | 低-中——核心是轨迹录制与重放管线，无模型训练 |
| 效果杠杆 | 高——防止「蒙对型」agent 进入烧钱岗位；评估集抗折旧省去反复重标成本 |
| 风险点 | 轨迹录制依赖专家投入；工具接口变更需同步维护 |
| 母婴适配 | 广告分析请求高频且重复性强，agent 替代空间大，但必须先过双键资格门 |

