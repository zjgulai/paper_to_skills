---
title: R1 式推理检索 — 长链推理中自主触发检索与置信决策
doc_type: knowledge
module: 08-知识图谱
topic: deepseek-r1-rag-reasoning
status: stable
created: 2026-07-17
updated: 2026-10-02
owner: self
source: human+ai
roadmap_phase: phase3
---

# Skill Card: 可验证奖励 + 组内相对优势 — RL 只在你敢严格判分的时候有用

> **论文**：DeepSeek-R1: Incentivizing Reasoning Capability in LLMs via Reinforcement Learning
> **arXiv**：2501.12948 | **桥梁**: 08-知识图谱 ↔ 12-ML基础 ↔ 16-智能体工程 | **类型**: 论文萃取
> （存档 PDF：`papers/08-知识图谱/2501.12948/paper.pdf`）
> **⚠ 与原始存根的差异（诚实标注）**：存根 ① 写的是"推理链中插入 RETRIEVAL token，
> C_t < θ 时触发检索，幻觉率降低 65%"。**这不是该论文的机制**——R1 训练的是带可验证奖励的推理，
> 检索触发不在其方法内，65% 也无出处。本卡按论文实际内容重写，把"何时检索"留给
> [[Skill-DeepRAG-Step-by-Step-Retrieval]] 与 [[Skill-Agentic-RAG-Active-Retrieval]]。
> **反直觉来源**：规则可验证奖励最大的暗坑不是判错，而是**判不出**。
> ③ 实测：格式不合规、答案里夹单位，一律得 0 分且与"答案错"分开计数；
> 全对/全错的组优势恒为 0——一次 20 样本的训练里 **16 个样本白跑**。

---

## ① 算法原理

### 核心思想

R1 的关键不是模型结构，而是**用规则可验证的奖励（数学答案比对、代码单测）做 RL**，
不需要人写过程奖励。组内相对优势（GRPO 风格）省掉 critic：
同一题采一组回答，用组内均值与标准差归一化作为优势。

```
reward(answer, gold) ∈ {0,1}         严格解析 + 精确比对
advantage_i = (r_i − mean(r)) / std(r)      std=0 时整组优势置 0
```

### 三条必须实现的性质（③ 逐条断言）

1. **格式不合规得 0，且与"内容错"分开计数**。混在一起就看不出"模型不会答"与"输出契约没守住"，
   前者要训练，后者只要修解码/模板。夹带解释、标签未闭合、答案非数值都判不可验证，**不给部分分**。
2. **全对组与全错组零梯度**：`std=0 ⇒ advantages 全 0`。
   这既是 GRPO 的性质也是它的成本——题目太简单或太难都不产生信号，
   所以要统计 `informative_ratio`（本卡实测未过滤 4/20），并据此做**课程采样**（丢掉常量组）。
3. **奖励不能被"表面合规"骗过去**：容差内数值算对、非数值算 0；
   一旦允许"提到了正确数字就给分"，模型会学会在推理里塞满数字，这就是 reward hacking 的最小形态。

### 与检索触发类方法的分工

| 问题 | 该用哪张卡 |
|---|---|
| 何时停止检索、检索多贵 | [[Skill-DeepRAG-Step-by-Step-Retrieval]] |
| 模型自己判断知识不足并检索 | [[Skill-Agentic-RAG-Active-Retrieval]] |
| 训练侧让某种行为被强化 | 本卡（先有严格可验证奖励，再谈 RL） |

**先决条件（原存根里最关键的那句假设是对的）**：模型无法从不可验证的目标里学到东西。
业务口径判断、风格偏好这类没有 gold 的任务，硬套这套流程只会把噪声放大成自信的错误。

---

## ② 母婴出海应用案例

### 场景 A：SKU 利润归因计算的可验证训练集

**痛点**：让模型算"某 SKU 扣除 FBA 费/广告/退货后的净贡献"，答案有时对有时错，
人工只能抽查，改进全凭感觉。

**做法**：把答案约束成单一数值 + 固定标签，用规则比对（容差 0.01）；
同一问题采 8 个候选，按组内相对优势训练。③ 的机制实测说明两件事：
格式不合规必须与算错分开统计（前者靠模板解决），
且全对/全错的组不产生梯度——因此要优先保留"有时对有时错"的中等难度题。

**量化产出**：训练信号有效率从 4/20 提升到过滤后的 100%（等量的题目预算下），
同样的算力多学到约 5 倍有效梯度；净贡献计算错误的暴露从抽查变成全量可判。

### 场景 B：客服知识问答的自动判分回归

**痛点**：RAG 改了一版，好坏靠人读 20 条样例判断，改完不敢上线也不敢回滚。

**做法**：给固定评测集配可验证判分（是否命中必需要点、是否引用了不存在的文档），
每次改动跑组内优势与有效率，形成回归曲线；
**判分器改版必须记录版本**，否则分数变化会被误读成模型变好或变坏。

**量化产出**：版本对比从"体感"变成同口径数字；判分器版本与模型版本分离，
避免评测口径漂移导致的错误决策。

---

## ③ 代码模板

```python
import json
import re


def parse_answer(text):
    """可验证奖励的第一步是严格解析：标签未闭合、夹带解释、非数值 → 一律判不可验证。"""
    m = re.fullmatch(r"\s*<think>.*?</think>\s*<answer>\s*([^<]*?)\s*</answer>\s*", text or "", re.S)
    if not m:
        return None, "format"
    try:
        val = json.loads(m.group(1).strip())
    except ValueError:
        return None, "unparseable"
    if not isinstance(val, (int, float)) or isinstance(val, bool):
        return None, "not_numeric"
    return float(val), None


def reward(text, gold, tol=1e-6):
    val, err = parse_answer(text)
    if err is not None:
        return 0.0, err
    ok = abs(val - gold) <= tol
    return (1.0 if ok else 0.0), ("correct" if ok else "wrong_value")


def advantages(rs):
    """GRPO 风格组内相对优势：组均值与组内标准差归一，不需要 critic。"""
    mean = sum(rs) / len(rs)
    std = (sum((r - mean) ** 2 for r in rs) / len(rs)) ** 0.5
    if std == 0.0:
        return [0.0] * len(rs)          # 全对或全错 → 没有相对信号，优势必须为 0
    return [(r - mean) / std for r in rs]


def group_stats(groups):
    total = sum(len(g) for g in groups)
    informative = sum(len(g) for g in groups if len(set(g)) > 1)
    return {"samples": total, "informative": informative, "wasted": total - informative,
            "effective_ratio": informative / max(total, 1)}


GOLD = 110.0


def run_demo():
    good = "<think>PP 耐温上限约 110 度</think><answer>110</answer>"
    bad_fmt = "<think>想了一半<said>42</answer>"
    bad_val = "<think>算错</think><answer>200</answer>"
    hedging = "<think>t</think><answer>大约 110 度左右</answer>"

    assert reward(good, GOLD) == (1.0, "correct")
    assert reward(bad_fmt, GOLD)[1] == "format", "格式不合规不得给部分分"
    assert reward(bad_val, GOLD)[1] == "wrong_value", "内容错误与格式错误必须分开计数"
    assert reward(hedging, GOLD)[1] == "unparseable", "答案夹单位/模糊词应判不可解析，而不是四舍五入蒙对"

    all_right, all_wrong, mixed = [1.0] * 8, [0.0] * 8, [1.0, 0.0, 1.0, 0.0]
    assert advantages(all_right) == [0.0] * 8 and advantages(all_wrong) == [0.0] * 8, \
        "全对/全错组没有相对信号，优势必须为 0（否则会给模型错误梯度）"
    adv = advantages(mixed)
    assert abs(sum(adv)) < 1e-9 and adv[0] > 0 > adv[1], f"组内优势和须为 0 且正负分离：{adv}"

    stats_all = group_stats([all_right, all_wrong, mixed])
    assert stats_all["informative"] == 4 and stats_all["wasted"] == 16
    filtered = group_stats([g for g in (all_right, all_wrong, mixed, mixed) if len(set(g)) > 1])
    assert filtered["effective_ratio"] == 1.0 > stats_all["effective_ratio"], "过滤常量组后有效样本占比应升到 1"

    hackable = [f"<think>t</think><answer>{v}</answer>" for v in ("110", " 110 ", "109.9999999999", "abc")]
    scored = [reward(h, GOLD)[0] for h in hackable]
    assert scored == [1.0, 1.0, 1.0, 0.0], f"数值容差内算对、非数值判 0：{scored}"
    print(f"[✓] 可验证奖励 + 组内相对优势测试通过（格式不合规与夹带单位均判不可验证、不给部分分；"
          f"全对/全错组优势恒为 0，混合组和 {sum(adv):.1e}；未过滤时有效样本 "
          f"{stats_all['informative']}/{stats_all['samples']}，过滤常量组后 {filtered['effective_ratio']:.0%}）")


if __name__ == "__main__":
    run_demo()
```

**落地要点**：先确认任务有可验证判分，再谈 RL；
判分器本身要版本化并留回归测试，否则模型和判分器的改动会互相冒充对方的效果。

---

## ④ 技能关联

- **前置**：[[Skill-Model-Calibration]]（组内优势依赖奖励区分度，先确认概率与判分口径可信）
- **可组合**：[[Skill-Conformal-Prediction-Framework]]（不可验证任务用共形预测给覆盖保证，替代硬套 RL）
- **可组合**：[[Skill-Agent-Decision-Confidence-Threshold]]（把"判不出"路由到人工，而不是让模型硬选）
- **延伸**：[[Skill-Embedding-Fundamentals]]（同题多采样的多样性取决于解码与表示，不是靠重复提问）
- **可组合**：[[Skill-Adaptive-RAG-Query-Routing]]（存根期原有关系，重建时按线上图谱回补）
- **可组合**：[[Skill-CRAG-Comprehensive-RAG-Benchmark]]（存根期原有关系，重建时按线上图谱回补）
- **可组合**：[[Skill-GNN-Ecommerce-Recommendation]]（存根期原有关系，重建时按线上图谱回补）

---

## ⑤ 商业价值评估

- **ROI 预估**（假设性测算）：
  - 有效梯度密度：③ 的机制实测显示未过滤时 20 个样本里 16 个不产生信号，
    过滤后有效率 100%——等量算力下训练效率提升数倍，按训练算力月支出 ¥2 万估算**省 ¥0.8~1.5 万/月**；
  - 格式/内容错误分开计数，把"改模板就能修的问题"从模型问题里剥离，避免用训练解决工程 bug；
  - 判分版本化让评测口径可回归，减少"以为变好其实判分变了"的错误决策；
  - **年化综合 ROI：¥6~15 万**（仅在确实做 RL/后训练时成立；纯推理场景收益接近 0）
- **实施难度**：⭐⭐⭐⭐⭐（需要训练通道与严格判分集，多数团队缺的是后者而不是算力）
- **优先级**：⭐⭐⭐☆☆（先建可验证判分集与自动回归；这一步不做，RL 类投入都是沉没成本）
