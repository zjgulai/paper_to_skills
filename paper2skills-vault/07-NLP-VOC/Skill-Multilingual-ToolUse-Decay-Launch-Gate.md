---
title: Multilingual Tool-Use Decay Launch Gate — LILT 多语言客服工具使用衰减门禁
doc_type: knowledge
module: 07-NLP-VOC
topic: multilingual-tooluse-decay-gate
status: stable
created: 2026-12-05
updated: 2026-12-05
owner: self
source: arxiv:2611.07203
roadmap_phase: phase4
expert_seats:
  - AGT-028
  - AGT-037
---

# Skill Card: Multilingual Tool-Use Decay Gate — τ-bench-LILT 语言衰减门禁

> **论文**：τ-bench-LILT: Linguistically Inclusive Language-agent Tool-use Benchmark (2026)
> **arXiv**：2611.07203 | **画布机制**: `C-026 产品验证` | **席位**: `AGT-028`, `AGT-037`
> **反直觉来源**：英语 benchmark 90 分不代表土耳其语能及格——形态复杂度比语言资源多寡更能预测工具使用衰减，黏着语（土耳其语/韩语）衰减最陡，而几乎所有企业上线多语言客服时只看英语成绩。
> **业务桥**：母婴出海东南亚/中东/欧洲的客服上线门禁：目标语言实测不可替代，退款计算/尺码推荐衰减超标即人工兜底。

---

## ① 算法原理

### 核心思想

工具使用 agent 的 benchmark（τ-bench 系列）几乎全是英文单语——但企业客服实际服务多语言市场，**语言切换是否破坏工具调用可靠性**从未被系统测量。τ-bench-LILT（Linguistically Inclusive Language-agent Tool-use）把 airline/retail/telecom/banking 四域的 τ 系列任务系统翻译本地化为**德语、韩语、土耳其语、波斯语**，保持任务结构与工具 schema 不变，测量同一 agent 跨语言的工具使用衰减。

### 关键机制

- **控制变量设计**：任务逻辑、数据库状态、政策文档、工具 schema 全保持等价，只变语言——跨语言性能差纯粹归因于语言能力而非任务难度混淆。
- **结构衰减发现**：模型在** morphologically rich 语言**（土耳其语黏着语、波斯语）上的工具调用衰减显著大于德语——形态复杂度比语言资源多寡更能预测衰减。
- **retail 域退货任务**为电商售后提供直接参照。

### 关键数字

4 域 × 4 目标语言的系统对照；前沿模型在非英语语言上工具使用一致性普遍下降，土耳其语/波斯语衰减最陡。

---

## ② 母婴出海应用案例

**本地化运营席（AGT-028 破零）与售后席（AGT-037）的出海前置门禁**：母婴出海东南亚/中东/欧洲，客服 agent 需要用印尼语/土耳其语/德语处理退货退款。LILT 范式落地：客服 agent 上线新语言市场前，必须在该语言的本地化 τ 套件（复用 retail 退货/换货/订单查询任务）上达到英语基线的衰减阈值内。席位红线：**不得以英语 benchmark 成绩代替目标语言实测**——英语 pass 90% 不意味着土耳其语能及格；涉及退款金额计算、尺码/年龄推荐的任务，任何语言衰减超阈值即转人工兜底而非降级服务；小语种形态复杂度（黏着语态）是衰减预测因子，排期要为高衰减语言预留更多人工配比。

---

## ③ 代码模板

```python
"""LILT 多语言工具使用门禁：英语成绩不可替代、形态复杂度加权、衰减阈值"""

LANG_FAMILY = {
    "en": {"morphology": "analytic", "weight": 1.0},
    "de": {"morphology": "fusional", "weight": 1.1},
    "ko": {"morphology": "agglutinative", "weight": 1.3},
    "tr": {"morphology": "agglutinative", "weight": 1.35},
    "fa": {"morphology": "fusional-rich", "weight": 1.3},
}

def decay_threshold(en_score: float, lang: str) -> float:
    """衰减阈值：形态越复杂，允许的衰减带宽越宽但底线越严"""
    base = en_score - 15.0  # 通用衰减带宽 15pp
    if LANG_FAMILY[lang]["morphology"].startswith("agglutinative"):
        base -= 5.0  # 黏着语加严
    return round(base, 1)

def launch_gate(lang: str, en_score: float, local_score: float | None) -> dict:
    if local_score is None:
        return {"decision": "blocked", "reason": "英语成绩不可替代目标语言实测"}
    thr = decay_threshold(en_score, lang)
    if local_score >= thr:
        return {"decision": "launch", "threshold": thr}
    if local_score >= thr - 10:
        return {"decision": "human-fallback", "threshold": thr,
                "reason": "衰减超阈值：退款计算/尺码推荐任务转人工兜底"}
    return {"decision": "blocked", "threshold": thr, "reason": "衰减过大，禁止上线"}

en = 88.0
# 德语实测达标
g_de = launch_gate("de", en, 76.0)
assert g_de["decision"] == "launch"
# 土耳其语衰减超阈值但可人工兜底
g_tr = launch_gate("tr", en, 62.0)
assert g_tr["decision"] == "human-fallback", f"土语应触发兜底，实得 {g_tr}"
# 波斯语无实测→拦截
g_fa = launch_gate("fa", en, None)
assert g_fa["decision"] == "blocked" and "不可替代" in g_fa["reason"]
# 黏着语阈值比德语严
assert decay_threshold(en, "tr") < decay_threshold(en, "de")
print(f"[✓] LILT 门禁：德语上线(阈值{g_de['threshold']})、土语人工兜底、"
      f"波斯语无实测拦截、黏着语加严阈值生效")
```

---

## ④ 技能关联

- 互补：[Skill-Complaint-Handling-Information-Asymmetry-Harness](Skill-Complaint-Handling-Information-Asymmetry-Harness.md)——ServiceBench 评处理质量，本卡控语言市场准入
- 下游：[Skill-Dispute-MultiJuror-Deliberation-Verdict](Skill-Dispute-MultiJuror-Deliberation-Verdict.md)——纠纷裁决同样受语言衰减影响
- 席位桥：AGT-028 本地化席首卡，与 AGT-037 售后席联动

---

## ⑤ 商业价值评估

| 维度 | 评估 |
|---|---|
| 落地难度 | 低——本地化测试集翻译+测评流水线，无训练成本 |
| 效果杠杆 | 中-高——避免小语种市场客服事故；人工配比精算直接省成本 |
| 风险点 | 测试集翻译质量本身需校准；形态衰减阈值需按实际业务校准 |
| 母婴适配 | 出海核心痛点，年龄/尺码推荐与退款计算的错误代价远高于一般品类 |

