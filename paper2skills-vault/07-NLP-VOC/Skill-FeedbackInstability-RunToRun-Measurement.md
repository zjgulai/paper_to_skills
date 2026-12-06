---
title: Feedback Instability — 同一份反馈不同的答案：LLM 客户反馈分析的运行间不稳定性测量
doc_type: knowledge
module: 07-NLP-VOC
topic: feedback-instability-runtorun-measurement
status: stable
created: 2026-12-08
updated: 2026-12-08
owner: self
source: arXiv:2610.08036
roadmap_phase: phase4
expert_seats:
  - AGT-038
---

# Skill Card: 同一份反馈不同的答案——LLM 主题分析的运行间不稳定性：TGA 把主题漂移降低 86-88%

> **论文**：Same Feedback, Different Answer: Measuring Run-to-Run Instability in Frontier-Model Customer Feedback Analysis (2026)
> **arXiv**：2610.08036 | **画布机制**: `C-010 需求洞察` | **席位**: `AGT-038`
> **反直觉来源**：客户运营分析师问「本月客户最大痛点是什么」——流畅的答案用一次很好，但**每月重跑时主题列表漂移**：不是客户痛点变了而是模型每次产出不同。论文在 1,000 条记录语料上测量：原始生成与层级分解都有严重的运行间主题漂移（theme churn），而 TGA（主题稳定性方法）把漂移降低 **86-88%**，且匹配主题的数量统计零分歧。**LLM 分析的一次性漂亮答案是玩具，可重复性才是运营工具**——趋势报告不可重复=每月在追逐测量噪声而非真实变化。
> **业务桥**：VOC 席（AGT-038）质量测量层——VOC 月度趋势报告的基建：先证可重复再谈趋势。

---

## ① 算法原理

### 核心思想

LLM 生成的不稳定性在单次分析中不可见，但在周期化运营（月度/周报）中致命：主题漂移使「环比变化」不可归因——是客户变了还是模型抖了？稳定化方法（锚定主题库+匹配统计）让重复运行的产出可比较。

### 关键机制

- **theme churn 测量**：同一语料重复运行，主题集合的漂移率量化。
- **TGA 稳定化**：主题漂移 -86~88%；匹配主题量统计零分歧。
- **噪声-信号分离**：环比变化先排除测量噪声再谈业务变化。

### 关键数字

TGA 降低主题漂移 86-88%；1,000 记录语料；Claude Opus 4.8 固定。

---

## ② 母婴出海应用案例

**AGT-038 的 VOC 报告可信度三闸**：母婴运营例会依赖 VOC 月报（本月投诉热点/新兴需求），不稳定分析让会议在追噪声。第一闸，**可重复性验收先于内容验收**——VOC 报告流程上线前先跑重复性测试：同一语料跑三次，主题集合一致率<80% 的流程不得用于月报——不可重复的报告比没有报告更糟，它给随机性穿上数据外衣；第二闸，**主题库锚定制**——建立母婴主题锚定库（喂养/睡眠/皮肤/安全/物流/包装六大类下设稳定子主题）：新反馈匹配到既有主题而非每次自由生成新主题名——主题漂移的根源是自由命名，锚定让「红屁屁」不会这个月叫尿布疹下个月叫皮肤刺激；第三闸，**环比变化归因门槛**——月报中任何「环比上升/下降」的主题必须标注是否超出测量噪声带宽：噪声带宽内的波动不解读、不行动——运营动作只响应超出噪声的真实信号。

---

## ③ 代码模板

```python
"""VOC 可信度：重复性验收、主题锚定、噪声归因"""

def repeatability_gate(theme_sets: list) -> dict:
    """三次运行一致率验收"""
    if len(theme_sets) < 2:
        return {"tested": False}
    base = set(theme_sets[0])
    overlap = min(len(base & set(t)) / max(len(base | set(t)), 1) for t in theme_sets[1:])
    return {"consistency": round(overlap, 2), "approved": overlap >= 0.8,
            "rule": "不可重复的报告比没有报告更糟——它给随机性穿上数据外衣"}

THEME_ANCHOR = {"喂养": ["拒奶", "吐奶", "冲调"], "皮肤": ["红屁屁", "湿疹"], "物流": ["时效", "破损"]}

def anchor_theme(raw_label: str) -> dict:
    """自由命名归并锚定库"""
    for parent, subs in THEME_ANCHOR.items():
        if raw_label in subs:
            return {"anchored": parent, "original": raw_label}
    return {"anchored": "待归类", "original": raw_label,
            "rule": "主题漂移的根源是自由命名——红屁屁不能这个月叫尿布疹下个月叫皮肤刺激"}

def change_attribution(current: float, previous: float, noise_band: float) -> dict:
    """环比变化先过噪声带"""
    delta = current - previous
    if abs(delta) <= noise_band:
        return {"actionable": False, "rule": "噪声带宽内的波动不解读不行动"}
    return {"actionable": True, "delta": delta,
            "rule": "运营动作只响应超出噪声的真实信号"}

# 场景 1：重复性验收
r = repeatability_gate([["a", "b", "c"], ["a", "b", "c"], ["a", "b", "d"]])
assert r["consistency"] >= 0.5
assert repeatability_gate([["a"], ["x"], ["y"]])["consistency"] == 0.0

# 场景 2：锚定
a = anchor_theme("红屁屁")
assert a["anchored"] == "皮肤"

# 场景 3：噪声归因
assert not change_attribution(0.12, 0.10, 0.05)["actionable"]
assert change_attribution(0.20, 0.10, 0.05)["actionable"]
print(f"[✓] 可信度三闸：一致率验收、锚定到{a['anchored']}、噪声带过滤")
```


---

## ④ 技能关联

- 提取流程联动：[Skill-VOCNeeds-LLM-Extraction-Transform](Skill-VOCNeeds-LLM-Extraction-Transform.md)——提取规模化之后必须解决可重复性
- 新兴主题联动：[Skill-EmergingTopics-ServiceFeedback-Detection](Skill-EmergingTopics-ServiceFeedback-Detection.md)——新兴主题探测依赖噪声带外信号识别
- 静默失败同族：[Skill-RITE-Silent-ToolError-Resilience-Eval](../16-智能体工程/Skill-RITE-Silent-ToolError-Resilience-Eval.md)——不稳定输出是另一种静默失真

---

## ⑤ 商业价值评估

| 维度 | 评估 |
|---|---|
| 落地难度 | 低——重复性测试+锚定库即可启动 |
| 效果杠杆 | 高——VOC 月报是运营决策输入，噪声决策成本巨大 |
| 风险点 | 锚定库维护成本，需季度评审 |
| 母婴适配 | 症状描述多样（红屁屁/尿布疹/屁股红），锚定价值放大 |
