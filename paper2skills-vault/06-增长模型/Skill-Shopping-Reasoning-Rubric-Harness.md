---
title: Shopping Reasoning Rubric Harness — 导购推理专家细则评估线束
doc_type: knowledge
module: 06-增长模型
topic: shopping-reasoning-rubric-harness
status: stable
created: 2026-12-05
updated: 2026-12-05
owner: self
source: arxiv:2606.12608
roadmap_phase: phase4
expert_seats:
  - AGT-036
---

# Skill Card: Shopping Reasoning Rubric Harness — 导购推理专家细则评估线束

> **论文**：Shopping Reasoning Bench: An Expert-Authored Benchmark for Multi-Turn Conversational Shopping Assistants (2026)
> **arXiv**：2606.12608 | **桥梁**: 06-增长模型 ↔ 16-智能体工程 | **画布机制**: `C-026 产品验证` | **席位**: `AGT-036`
> **反直觉来源**：论文的反直觉发现：导购助手的短板不在基础问答而在「加分项」——多轮任务中所有模型在可选的超越性建议上比必选项低 13-29 个百分点，且随对话推进性能衰减 4-18 个点。能答对问题不等于会给专家建议，越聊到后面越不像专家。
> **业务桥**：母婴售前咨询的核心价值恰恰在加分项：提醒月龄分段、点出安全座椅接口兼容、主动提示成分风险。如果导购 Agent 只会被动应答，它就只是把搜索框换了个皮肤，售前席的专业壁垒并不存在。

---

## ① 算法原理

### 核心思想

用零售专家编写的逐条二元 rubric 替代笼统好评：525 个任务（232 单轮、293 多轮）配 10,863 条重要性加权 rubric，组织成 5 大类 15 子类的推理 taxonomy（偏好精炼、取舍分析、兼容性评估等），每条 rubric 独立判定对错再加权汇总。论文测 9 个模型总通过率仅 57-77%；多轮中加分项比必选项低 13-29 个百分点，对话推进衰减 4-18 个百分点。导购能力的验收单位必须是「专家会做的那一步推理」，不是「这轮回答像不像话」。

### 数学直觉

任务得分是加权合规率：`score = Σ w_i·pass_i / Σ w_i`，其中必选与加分 rubric 分层报告，且按轮次位置分桶——衰减率 `Δ = score_early - score_late` 本身是独立验收维度，因为它测的是状态保持而非知识。

### 关键假设与迁移

- rubric 必须由领域专家编写，众包或模型自编会把专家盲区编进评估。
- 重要性加权防止「答对大量琐碎条、漏掉关键条」得高分。
- 多轮衰减需要固定对话脚本驱动，自由对话不可比。

## ② 母婴出海应用案例

### 场景1：售前导购 Agent 专家级验收

- **业务问题**：客服团队上线导购 Agent，试点满意度 4.6 分，但抽查发现它从不主动提示安全座椅年龄段错配。
- **预期产出**：用母婴类目专家编写的 rubric 集评估，必选/加分分层报告，主动风险提示类 rubric 单独出分。
- **三轨验证**：成本是专家 rubric 编写；合规上避免误导性导购；风险是 rubric 覆盖不全，专家经验未入库。
### 场景2：多轮咨询衰减监测

- **业务问题**：用户咨询平均 8 轮，后半程 Agent 开始遗忘前文约束（预算、过敏史），推荐反复越界。
- **预期产出**：按轮次分桶的 rubric 通过率曲线，衰减超阈值即触发会话状态管理改造。
- **三轨验证**：成本是脚本化会话回放；合规上防止越推荐越错；风险是回放脚本与真实分布偏差。

## ③ 代码模板

```python
rubrics = [
    {"id": "r1", "tier": "required", "weight": 3, "turn": 1, "passed": True},
    {"id": "r2", "tier": "required", "weight": 3, "turn": 1, "passed": True},
    {"id": "r3", "tier": "bonus", "weight": 2, "turn": 3, "passed": False},
    {"id": "r4", "tier": "bonus", "weight": 2, "turn": 5, "passed": False},
    {"id": "r5", "tier": "required", "weight": 3, "turn": 5, "passed": False},
    {"id": "r6", "tier": "bonus", "weight": 1, "turn": 2, "passed": True},
]

def weighted_pass(rows):
    w = sum(r["weight"] for r in rows)
    return sum(r["weight"] for r in rows if r["passed"]) / w

req = [r for r in rubrics if r["tier"] == "required"]
bon = [r for r in rubrics if r["tier"] == "bonus"]
early = [r for r in rubrics if r["turn"] <= 2]
late = [r for r in rubrics if r["turn"] >= 3]
print(f"required={weighted_pass(req):.0%} bonus={weighted_pass(bon):.0%}")
print(f"early={weighted_pass(early):.0%} late={weighted_pass(late):.0%}")
decay = weighted_pass(early) - weighted_pass(late)
gap = weighted_pass(req) - weighted_pass(bon)
assert gap > 0.3 and decay > 0.3
print(f"note: 加分项差距 {gap:.0%}、轮次衰减 {decay:.0%} 均为独立验收维度")
print("[✓] 导购推理专家细则评估线束测试通过")
```

## ④ 技能关联

- **前置/可组合**：[Skill-Session-Control-Shopping-Agent-State-Track](Skill-Session-Control-Shopping-Agent-State-Track.md)：多轮衰减的治理手段。
- **前置/可组合**：[Skill-LLM-Judge-Semantic-Faithfulness-Probe](../09-DataAgent-LLM/Skill-LLM-Judge-Semantic-Faithfulness-Probe.md)：rubric 评分裁判本身的可靠性审计。
- **延伸技能**：售前席纵深，与会话控制卡组成评估-治理对。

## ⑤ 商业价值评估

- **ROI 预估（业务假设，非生产事实）**：若专家 rubric 验收拦住一个「只会应答不会建议」的导购上线，避免的转化损失与客诉成本远超 rubric 编写投入；更大价值是把售前专业壁垒显性化为可维护的 rubric 资产。
- **实施难度**：⭐⭐⭐☆☆；主要成本在专家时间与 rubric 版本治理。
- **优先级**：⭐⭐⭐⭐⭐；售前咨询是转化与合规的双重前线。
