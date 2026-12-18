---
title: Agent 自动生成 AB 实验分析报告 — 含统计检验解读
doc_type: knowledge
module: 09-DataAgent-LLM
topic: autonomous-ab-report-agent
status: stable
created: 2026-07-17
updated: 2026-10-04
owner: self
source: human+ai
expert_seats:
  - AGT-035
expert_seats_source: "biz_map.role_fallback_agt（Round 39 派生：role_basis=confirmed 且 role_node 非 UNMAPPED；显式 expert_seats 优先，本批不覆盖）"
roadmap_phase: phase4
---

# Skill Card: Agent 自动生成 AB 实验分析报告 — "显著"不等于"能放行"

> **桥梁**: 09-DataAgent-LLM ↔ 02-A_B实验 ↔ AD-07 效果测量 | **类型**: 业务规则型（非论文萃取）
> **反直觉来源**：自动写报告最容易"帮倒忙"的地方，是**把一个不该下结论的实验写成"赢家已出"**。
> 样本比例失衡（SRM）、样本量不足、护栏指标回退——这三件事只要有一件成立，
> 任何"主指标更好"都是不可放行的。所以规则的顺序是：**先做体检，再谈效应。**

---

## ① 算法原理

### 报告生成的检查顺序（顺序不能换）

```
1) SRM 体检：分流比例是否偏离预期（偏离超过容差 → SRM_FAILED，效应一律不看）
2) 功效体检：样本量是否够检出目标效应（不够 → UNDERPOWERED，不得给结论）
3) 护栏体检：护栏指标是否回退（回退 → BLOCKED_GUARDRAIL，主指标再好也不放行）
4) 才轮到主指标：算绝对/相对效应，与最小可关注效应（MDE）比较
```

### 四条规则

1. **SRM 先于效应**。样本比例失衡意味着分流本身可能有问题，此时效应估计不可信，
   先报 `SRM_FAILED` 而不是硬算一个数字。
2. **功效不足不许说"赢"**。样本量不够时，任何差异都可能是噪声；判 `UNDERPOWERED`，
   明确写"证据不足以判定"，而不是"赢/输"。
3. **护栏回退优先于主指标**。主指标涨了但护栏（如退款率、差评率）变差 → `BLOCKED_GUARDRAIL`。
4. **次指标不能救主指标**。次指标漂亮但主指标失败 → 结论仍是主指标的结论；
   次指标只作参考，不参与放行判断。

### 报告里必须同时给出效应量与不确定性

只报 p 值不足以做经营决策；报告应给绝对差、相对差与置信区间（本卡以绝对/相对差为最小实现），
让"赢了 0.2%"和"赢了 20%"不会长得一样。

---

## ② 母婴出海应用案例

### 场景 A：把"未达标"的实验误报成赢家

**痛点**：某 listing 主图 A/B 测试样本只有 800/组，转化率 B 略高于 A。
一个"看到 B 高就报赢"的实现让团队据此换图，换后发现长期看并无差异——
那次"提升"是噪声。

**做法**：报告先跑功效体检，样本不足直接判 `UNDERPOWERED`，输出"证据不足，建议延长或放弃该结论"；
只有样本达标、护栏不退化、效应超过 MDE 才判 `WIN`。

**量化产出**：把"看起来赢了就改"换成"达标才改"；避免基于噪声做的主图/价格改动及其回滚成本。

### 场景 B：护栏指标拖后腿的"胜利"

**痛点**：某促销文案实验主指标下单率提升明显，但退款率同步上升。
只看主指标的 Agent 判"赢"，运营放量后净收入反而下降。

**做法**：报告把护栏体检放在主指标之前；护栏回退一律 `BLOCKED_GUARDRAIL`，
并要求报告附"主指标 +20% 但退款率回退"的对照，交人工权衡。

**量化产出**：把"主指标赢"与"整体可放行"分开；避免"赢了点击、输了利润"的放量。

---

## ③ 代码模板

```python
"""AB 报告自动生成：先查样本比例失衡（SRM），再看功效；功效不足判 UNDERPOWERED，不许说"赢"；
主指标与护栏分开；次指标不能把主指标的失败救回来。"""


def srm_check(n_a, n_b, expected_ratio=0.5, tol=0.02):
    total = n_a + n_b
    if total == 0:
        return False
    return abs(n_a / total - expected_ratio) <= tol


def effect(n_a, conv_a, n_b, conv_b):
    p_a, p_b = conv_a / n_a, conv_b / n_b
    return p_b - p_a, ((p_b - p_a) / p_a if p_a else None)


def ab_report(n_a, conv_a, n_b, conv_b, mde_rel=0.02, guardrail_ok=True,
              min_power_n=1000, secondary_win=False):
    if not srm_check(n_a, n_b):
        return {"verdict": "SRM_FAILED", "note": "样本比例失衡，效应不可信"}
    if n_a < min_power_n or n_b < min_power_n:
        return {"verdict": "UNDERPOWERED", "note": "样本量不足以检出目标效应"}
    diff, rel = effect(n_a, conv_a, n_b, conv_b)
    if not guardrail_ok:
        return {"verdict": "BLOCKED_GUARDRAIL", "effect_abs": diff, "effect_rel": rel,
                "note": "护栏指标回退，主指标再好也不放行"}
    if abs(rel or 0) < mde_rel:
        return {"verdict": "NO_SIGNIFICANT_EFFECT", "effect_abs": diff, "effect_rel": rel,
                "note": "效应小于最小可关注效应"}
    # 结论只由主指标与护栏决定；secondary_win 只作参考，不改变 verdict
    return {"verdict": "WIN" if rel > 0 else "LOSS",
            "effect_abs": diff, "effect_rel": rel, "secondary_win": secondary_win}


def run_demo():
    assert ab_report(700, 42, 300, 18)["verdict"] == "SRM_FAILED", "样本比例失衡应先于效应判定"
    assert ab_report(800, 40, 800, 56)["verdict"] == "UNDERPOWERED", "样本不足不得给结论"

    win = ab_report(5000, 250, 5000, 300)
    assert win["verdict"] == "WIN" and abs(win["effect_rel"] - 0.2) < 1e-9

    blocked = ab_report(5000, 250, 5000, 300, guardrail_ok=False)
    assert blocked["verdict"] == "BLOCKED_GUARDRAIL", "护栏回退必须阻断，即使主指标更高"

    flat = ab_report(5000, 250, 5000, 252)
    assert flat["verdict"] == "NO_SIGNIFICANT_EFFECT", "0.8% 效应小于 MDE 2%"

    # 次指标不能救回主指标的失败
    loss = ab_report(5000, 300, 5000, 250, secondary_win=True)
    assert loss["verdict"] == "LOSS" and loss["secondary_win"] is True, "次指标不得覆盖主指标结论"

    print("[✓] AB 报告自动生成测试通过（SRM 先于效应；样本不足判 UNDERPOWERED；护栏回退阻断放行；"
          "效应小于 MDE 判无显著；次指标不能把主指标 LOSS 救成 WIN）")


if __name__ == "__main__":
    run_demo()
```

**接真实实验平台时**：`n_a/n_b/conv` 从实验分流与事件表取；护栏指标跑独立回退检测后传入
`guardrail_ok`；`min_power_n` 由目标 MDE 与基线转化率反推；报告输出绝对/相对效应与
置信区间，并附 SRM/功效/护栏三项体检结论。

---

## ④ 技能关联

- **前置**：[[Skill-Agentic-AB-Testing]]（实验设计提供分流与指标定义，本卡负责报告与判定）
- **可组合**：[[Skill-Experiment-Data-Quality-Guard]]（SRM 与数据质量同源，两卡共用分流体检）
- **可组合**：[[Skill-LLM-as-Judge-Evaluator]]（报告文本的解读质量可由评审器复核）
- **延伸**：[[Skill-Agent-Stage-Evaluation]]（把单实验结论纳入阶段评估，避免单点结论越权放行）

---

## ⑤ 商业价值评估

- **ROI 预估**（假设性测算）：
  - 报告撰写人力：按每实验 4~8 小时、每月 20 个实验计，**年省约 ¥3~6 万人力**；
  - 基于噪声的改动与回滚：一次误判更换主图/价格常需整轮回滚，含机会成本四位数起；
  - "赢点击输利润"的放量：护栏前置把它挡在放量之前；
  - **年化综合 ROI：¥4~9 万**（主要是把"看起来赢了"换成"体检达标才敢放行"）。
- **实施难度**：⭐⭐☆☆☆（四条规则 + 一个判定函数；难在坚持"不达标就不下结论"）
- **优先级**：⭐⭐⭐☆☆（高频跑实验的增长团队收益最大）
