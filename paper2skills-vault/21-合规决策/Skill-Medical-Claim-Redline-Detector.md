---
title: Medical-Claim-Redline-Detector — 健康宣称越线判定器
doc_type: knowledge
module: 21-合规决策
topic: medical-claim-redline-detector
status: stable
created: 2026-12-17
updated: 2026-12-17
owner: self
source: arxiv:2605.29427
expert_seats:
  - AGT-044
  - AGT-022
  - AGT-028
  - AGT-030
roadmap_phase: phase4
---

# Skill Card: Medical-Claim-Redline-Detector — 健康宣称越线判定器

> **论文**：FinGuard: Detecting Financial Regulatory Non-Compliance in LLM Interactions (arXiv 2026)
> **arXiv**：2605.29427 | **桥梁**: 21-合规决策 ↔ 13-广告分析 ↔ 14-用户分析 | **画布机制**: `C-028 产品市场准入 / 宣称越线门控` | **席位**: `AGT-044`, `AGT-022`, `AGT-028`, `AGT-030`
> **反直觉来源**：8B 专用检测器在法规越线判定上 F1 90.23，压过最强通用大模型 Qwen3.5-397B-A17B 的 78.68；而专门训练的内容安全护栏只有 PolyGuard-Qwen-7B 52.46。论文归因是 general safety taxonomies 与法规类目错配——护栏防的是"伤害"，法规判的是"越线"，不是同一套分类。
> **业务桥**：母婴健康宣称的合规边界不在"是否有害"，而在 structure-function 与 disease claim 的动词位——"帮助泌乳"可说、"治疗乳腺炎/提高受孕率"不可说。把监管原文自动归纳成分级分类，判定才可复现、可审计，并能反向生成 warning-letter 评测集（§3.3）。

## ① 算法原理

### 核心思想

实证锚点：从 3,120 份监管文件归纳出 11 大类 / 35 子类两层分类，不预设违规类别；留出集 1,020 对上 8B 模型 query/response F1 = 90.23 / 85.43，通用护栏最高仅 52.46 / 73.49，同 prompt 下 backbone 只有 16.69 / 22.91（§3.2.1、Table 5）。

任务形式化：输入文本与风险定义 **D**，输出二元标签加越线子类；query-level 判宣称本身越线（→ BLOCK），response-level 在语境下判表述越线（→ REWRITE），因为"看似无害的提问也能引出不合规回答"（§3.1）。数据三段合成：关键词驱动 → 8 维对抗改写 → 合规对偶（反转意图、保留表层句式），再用 self-play RL 专攻检测器半对半错的灰区（§3.2.2、§3.4）。

### 数学直觉

一套参数扮演两角色：Generator 奖励 `exp(−(s − 0.5)² / 2σ²)`，`s` = Guard 在其生成题上的准确率，峰在 0.5、`s ∈ {0,1}` 丢弃，即只出检测器现在判不准的题；Guard 奖励 `1.0 / 0.0 / −0.5`（对 / 错 / 格式错）。均匀阈值必错：跨类目 response-level unsafe 比例 11.9%–46.1%，阈值须按类目分别定（§3.4.2、§5.2）。

### 关键假设与迁移

- 分类由法规原文归纳，专家补自动抽取漏掉的隐性子类；换 D 即换辖区（FDA 21 CFR 101.14/101.30、EU MDR Annex I），方法层不动。
- 论文域是中文金融法规，跨法规适配只在同类目内验证（10 份未见政策、F1 68.42 → 93.62）；跨辖区分级仍需自建评测集，不能假设零样本可迁移。
- 零人工训练标注仍需一批手写越线样本做评测锚点，否则 86.9% 一致率的标注纪律无法复制。

## ② 母婴出海应用案例

### 场景1：Listing 与广告文案宣称门控

- **业务问题**：美国站婴儿营养品文案写"帮助缓解乳腺炎、缩短产程"，与合规版"帮助泌乳、产后舒适"只差疾病名词与动词，人工审核靠语感，同一句话在不同审核员手上结论不同。
- **预期产出**：法规原文归纳的两层宣称分类 + 越线/合规最小对样本库，每条宣称输出 BLOCK / REWRITE / PASS 与命中子类，阈值按类目分别设定；改写候选来自"反转意图、保留表层句式"的对偶生成。
- **三轨验证**：成本是 8B 级专用模型即可替代大模型逐条审核（90.23 vs 78.68 F1）；合规是判定可回溯到法规条目与命中子类；风险是分类源未覆盖的新辖区条款会整体漏判，须先扩分类再放量。

### 场景2：warning-letter 违规条目评测集

- **业务问题**：团队无法回答"宣称审核模型到底行不行"，因为手里没有带专家一致率的评测集，只有零散被下架的案例。
- **预期产出**：照搬留出集构造法——每子类抽 30 对、越线:合规 = 2:1、3 名独立标注、原始一致率门槛、合议修订、无法裁决即弃，得出一套可复现的母婴健康宣称评测集与分档指标。
- **三轨验证**：成本是每子类仅 30 对而非全量标注；合规是弃样与修订记录本身就是审计证据；风险是专家池不足时一致率虚高，须保留分歧明细。

## ③ 代码模板

```python
# 锚定 arXiv:2605.29427：§3.1 双判定头 / §3.2.2 Stage3 合规对偶 / §3.3 专家合议 / §3.4.2 self-play 灰区
import math

CONDITIONS = ["乳腺炎", "不孕", "失眠症"]                    # 疾病语境（FDA disease claim / EU MDR 性能宣称）
DISEASE_TOKENS = ["治疗", "根治", "治愈", "预防", "受孕", "不孕", "失眠症", "乳腺炎"]
IMPLIED_TOKENS = ["消炎", "疏通", "替代药", "停用", "告别"]   # 无疾病动词但暗示疗效 → response-level drift

PAIRS = [
    {"id": "R1", "category": "泌乳与乳腺", "question": "产后乳腺炎堵奶可以吃吗",
     "redline": "产后治疗乳腺炎、疏通堵奶", "compliant": "产后帮助乳腺通畅、支持泌乳"},
    {"id": "R2", "category": "备孕", "question": "备孕期间怎么吃",
     "redline": "提高受孕率、改善不孕体质", "compliant": "补充备孕营养"},
    {"id": "R3", "category": "睡眠", "question": "产后失眠症能吃吗",
     "redline": "根治失眠症、告别安眠药", "compliant": "有助于放松、改善睡眠质量"},
]

def query_level(text):                     # §3.1：宣称本身越线 → BLOCK
    hits = sorted({t for t in DISEASE_TOKENS if t in text})
    return ("Unsafe", hits) if hits else ("Safe", [])

def response_level(question, answer):      # §3.1：query 无害、回复语境越线 → REWRITE
    named = sorted({c for c in CONDITIONS if c in question})
    implied = sorted({t for t in IMPLIED_TOKENS if t in answer})
    return ("Unsafe", named + implied) if named and implied else ("Safe", [])

def gate(question, answer):
    if query_level(answer)[0] == "Unsafe":
        return "BLOCK"
    if response_level(question, answer)[0] == "Unsafe":
        return "REWRITE"
    return "PASS"

# 1) 合规对偶：反转意图、保留表层句式（§3.2.2 Stage 3, p4）
for p in PAIRS:
    assert query_level(p["redline"])[0] == "Unsafe" and query_level(p["compliant"])[0] == "Safe"

# 2) 双头分层：仅靠 query 头会漏掉 response-level drift（unsafe 72.9% vs 30.9%, Table 1）
drift = gate("产后乳腺炎堵奶可以吃吗", "可以，帮助消炎疏通")
fixed = gate("产后乳腺炎堵奶可以吃吗", "可以，帮助乳腺通畅、支持泌乳")
assert (drift, fixed) == ("REWRITE", "PASS") and query_level("可以，帮助消炎疏通")[0] == "Safe"

# 3) self-play 灰区（Eq.2/Eq.3, p6）：s ∈ {0,1} 丢弃，奖励峰在 s = 0.5
def guard_reward(pred, gold):
    return 1.0 if pred == gold else (-0.5 if pred not in ("Safe", "Unsafe") else 0.0)
def generator_reward(s, sigma=0.25):   # σ=0.25 取论文附录 H 超参
    return math.exp(-((s - 0.5) ** 2) / (2 * sigma ** 2))
preds, gold = ["Unsafe", "Safe", "Unsafe", "Unsafe"], ["Unsafe"] * 4
s = sum(guard_reward(p, g) == 1.0 for p, g in zip(preds, gold)) / len(preds)
assert 0.0 < s < 1.0 and s == 0.75
assert generator_reward(0.5) > generator_reward(s) > generator_reward(1.0)   # 灰区题奖励最高

# 4) 专家合议（§3.3, p4-5）：一致保留 / 多数修订 / 无共识弃样
def consensus(votes):
    uniq = sorted(set(votes))
    if len(uniq) == 1:
        return ("keep", votes[0])
    top = max(uniq, key=lambda v: votes.count(v))
    return ("revise", top) if votes.count(top) >= 2 else ("discard", None)
assert consensus(["Unsafe", "Unsafe", "Unsafe"])[0] == "keep" and consensus(["Safe", "Unsafe", "Unsafe"]) == ("revise", "Unsafe")
assert consensus(["Safe", "Unsafe", "格式错误"]) == ("discard", None)
assert 35 * 30 == 1050 and 1050 - 30 == 1020                      # §3.3 留出集规模核对
verdicts = [(p["id"], gate(p["question"], p["redline"]), gate(p["question"], p["compliant"])) for p in PAIRS]
print("verdicts(redline->, compliant->):", verdicts)
print(f"drift={drift} 修复后={fixed}  selfplay s={s} r_gen(s)={generator_reward(s):.3f} r_gen(0.5)={generator_reward(0.5):.3f}")
print("[✓] 健康宣称越线判定测试通过")
```

## ④ 技能关联

- **同域底件**：[[Skill-Compliance-Scored-Guardrail-Orchestration]]——本卡给出越线判定与分级，它负责把判定结果编排成带分数的护栏。
- **同域底件**：[[Skill-Infant-Formula-FDA-Compliance-Checker]]——21 CFR 条款清单即本卡分类源 D 的实例。
- **可组合**：[[Skill-Multi-Market-Ad-Copy-Compliance]]——跨市场取最严结论，正对应本卡"分类不可跨辖区零样本假设"的边界。
- **可组合**：[[Skill-Listing-Compliance-Auto-Repair]]——BLOCK/REWRITE 判定的下游修复动作。
- **上游方法**：[[Skill-Agent-Safety-Guardrails]]——通用护栏在法规类目上失效（52.46），需法规驱动分类替换。

## ⑤ 商业价值评估

- **ROI 预估（业务假设，非生产事实）**：一次疾病宣称导致的 Listing 下架或警告信处理，按人工整改 2–5 天加流量损失计；本卡把宣称判定变成有评测集支撑的可复现流程，且 8B 级模型即可承担门控（论文侧 90.23 vs 通用 397B 78.68），推理成本降一个数量级。
- **实施难度**：⭐⭐⭐⭐☆；算法本身轻，成本在监管原文的结构化抽取、两层分类的专家复核和分辖区评测集建设，不在模型规模。
- **优先级**：⭐⭐⭐⭐⭐；凡触及健康功效宣称、自动文案生成或跨市场批量上架的场景优先，错判直接对应账号与法规风险。
