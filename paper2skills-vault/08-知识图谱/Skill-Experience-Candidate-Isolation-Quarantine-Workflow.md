---
title: Experience Candidate Isolation Quarantine Workflow — 经验候选隔离审查工作流
doc_type: knowledge
module: 08-知识图谱
topic: experience-candidate-isolation-quarantine-workflow
status: stable
created: 2026-12-05
updated: 2026-12-05
owner: self
source: arxiv:2308.10144
roadmap_phase: phase4
expert_seats:
  - AGT-048
  - MGT-002
---

# Skill Card: Experience Candidate Isolation Quarantine Workflow — 经验候选隔离审查工作流

> **论文**：ExpeL: LLM Agents Are Experiential Learners (2023)
> **arXiv**：2308.10144 | **桥梁**: 08-知识图谱 ↔ 16-智能体工程 | **画布机制**: `C-050 经验候选` | **席位**: `AGT-048`, `MGT-002`
> **反直觉来源**：ExpeL 证明无参数更新的自然语言经验可提升 Agent 表现，但这不等于经验可以直接进生产；经验越易复用，越需要隔离验证。
> **业务桥**：把母婴跨境运营复盘、客服话术、投放经验先放入 quarantine，完成来源、反例、适用边界审查后才允许晋升。

---

## ① 算法原理

### 核心思想

经验学习的第一阶段不是“沉淀”，而是**候选隔离**。Agent 从任务轨迹中抽取经验后，只获得候选身份；它必须携带来源任务、成功/失败证据、适用条件、反例和过期条件，在隔离区通过最小回放与人工抽检，才进入可检索经验库。

### 数学直觉

候选经验 `e` 不直接按收益排序，而按风险调整后的晋升分数排序：

`S(e) = w1·support(e) - w2·contradiction(e) - w3·scope_uncertainty(e)`

其中 support 是支持证据数，contradiction 是反例数，scope_uncertainty 是适用边界不完整度。任一硬性条件失败（无来源、无边界、无回放）时 `S=-∞`，状态保持 `QUARANTINE`。

### 关键假设与迁移

- 经验必须可追溯到原始任务或复盘材料，不能只有一句“最佳实践”。
- 隔离区不是垃圾桶；它是可查询、可回放、可拒绝的正式状态。
- ExpeL 来自经验式 Agent 学习，迁移到母婴跨境可防止一次偶然爆单经验被当成全店通用规律。

## ② 母婴出海应用案例

### 场景1：婴儿睡袋黑五爆单经验沉淀

- **业务问题**：某次黑五前提前 10 天提高婴儿睡袋广告预算后爆单，运营想把它固化为“所有母婴品类都提前加预算”。
- **数据要求**：原始投放报表、库存余量、竞品动作、类目季节性、利润与退货数据。
- **预期产出**：候选经验被限制为“低库存风险且季节性上升的婴儿睡袋类目”，并标记反例。
- **三轨验证**：成本是补充回放数据；合规上避免夸大广告效果归因；风险是错过复用窗口，隔离 SLA 应限制在 48 小时内。

### 场景2：新生儿客服话术经验复用

- **业务问题**：一次“先安抚再给喂养建议”的客服话术降低差评，但若直接复用到食品过敏场景，可能构成医疗建议风险。
- **数据要求**：客服会话、买家问题类型、敏感词、差评变化、人工审核结论。
- **预期产出**：话术经验只在非医疗咨询类目中可检索，过敏/疾病类强制人工复核。
- **三轨验证**：成本是抽检会话；合规上避免健康建议越界；风险是过度限制导致客服效率下降，需按问题类型分层。

## ③ 代码模板

```python
REQUIRED_FIELDS = {"source", "support", "scope", "counterexample", "replay"}

def evaluate_candidate(exp):
    missing = REQUIRED_FIELDS - set(exp)
    if missing:
        return "QUARANTINE", -999, "缺字段:" + ",".join(sorted(missing))
    support = len(exp["support"])
    contradiction = len(exp["counterexample"])
    uncertainty = 1 if "unknown" in exp["scope"] else 0
    score = 2 * support - 3 * contradiction - uncertainty
    if support >= 2 and contradiction <= 1 and exp["replay"] == "pass" and uncertainty == 0:
        return "PROMOTE", score, "证据足够且回放通过"
    return "QUARANTINE", score, "继续隔离观察"

experiences = [
    {
        "source": "bfcm-sleepbag-2026", "support": ["ad", "inventory"],
        "scope": "seasonal_sleepbag_low_stock_risk", "counterexample": [],
        "replay": "pass",
    },
    {
        "source": "one-off-chat", "support": ["single_session"],
        "scope": "unknown", "counterexample": ["allergy_case"],
        "replay": "pass",
    },
]
expected = ["PROMOTE", "QUARANTINE"]
for exp, want in zip(experiences, expected):
    state, score, reason = evaluate_candidate(exp)
    assert state == want, (state, want)
    print(f"{exp['source']}: {state} score={score} — {reason}")
print("[✓] 经验候选隔离审查工作流测试通过")
```

## ④ 技能关联

- **前置技能**：[Skill-Experience-Candidate-Evidence-Promotion](Skill-Experience-Candidate-Evidence-Promotion.md)：本卡细化晋升前的隔离与回放门禁。
- **可组合**：[Skill-Experience-Memory-Reuse-Transfer-Risk-Calibration](Skill-Experience-Memory-Reuse-Transfer-Risk-Calibration.md)：晋升后仍需评估跨任务复用风险。
- **延伸技能**：可接入组织知识库状态字段，形成 `candidate -> quarantine -> promoted/retired` 闭环。

## ⑤ 商业价值评估

- **ROI 预估（业务假设，非生产事实）**：若每周避免 1 条错误经验进入投放或客服自动化，可减少一次 2–6 小时的回滚和复盘；隔离流程本身增加约 0.5 人时/条。
- **实施难度**：⭐⭐☆☆☆；主要是状态字段与审查纪律，不是模型复杂度。
- **优先级**：⭐⭐⭐⭐⭐；`C-050` 是知识闭环的入口，入口失守会污染后续所有复用。
