---
title: Algorithmic Accountability Audit — 算法问责审计（推荐系统可解释性合规报告）
doc_type: knowledge
module: 11-AI人文
topic: algorithmic-accountability-audit
status: stable
created: 2026-07-17
updated: 2026-10-04
owner: self
source: human+ai
roadmap_phase: phase3
---

# Skill Card: 算法问责审计 — 模型没用敏感特征不等于结果公平

> **依据**：EU AI Act 对高风险 AI 系统的透明与问责要求（**EU AI Act 等具体条款与阈值以当年公布为准，本卡不内置罚额**）
> **桥梁**: 11-AI人文 ↔ CVS-02 知识与Skill供应（能力供给件，不落业务节点）| **类型**: 业务规则型（非论文萃取）
> **反直觉来源**：问责报告最常见的自证是「我们的特征表里没有性别和地域，所以结果公平」——
> 这句话在统计上不成立：**代理变量会把敏感分群重新装进模型**。③ 实测里模型只用了
> `price_band` 与 `category_pref` 两列，特征表对敏感词**零命中**，但 DE 组推荐率 **0.5733**、
> PL 组 **0.1122**，组间差 **0.4611**（p≈0）仍被判 `BIASED` —— 因为 price_band 与分群的
> Cramér's V 高达 **0.2940**。第二句错话是「样本少也能看出公不公平」：IT 组 n=**9** 判
> `INSUFFICIENT_N`，不给结论；第三句是「没查出偏差就是无偏见」：缺检验或缺不显著区间的
> 报告一律判 `NOT_IDENTIFIABLE`。

---

## ① 算法原理

算法问责审计（Algorithmic Accountability Audit）把「推荐系统是否对消费者公平」从一句声明
变成一份**可复算、可复核的报告**。母婴跨境电商里这件事有硬性动因：推荐系统直接决定用户看到
哪个价格带、哪类商品，属于影响消费者经济利益的决策，监管（EU AI Act 一类）要求高风险系统
能给出人类可理解的决策解释，而一份合格的问责报告至少要覆盖四块——推荐逻辑摘要（用了哪些
特征）、偏见检测结果（是否对特定群体不公平）、数据来源透明度、人工监督机制。本卡把重心放在
偏见检测这一步，因为它最容易**被自我声明糊弄过去**。

**判据一：敏感特征缺席不等于结果公平。** 特征表里没有 `gender` / `region` 这类字段，只能
证明**直接**使用被排除了，不能排除**间接**使用：任何与敏感分群相关的变量都会把该分群重新
编码进模型。③ 实测先构造一个只吃 `price_band`（价格带）与 `category_pref`（品类偏好）的
推荐器，这两列都通过了「无敏感词」检查（`declared_clean=True`），但用 Cramér's V 检测它们与
审计侧分群 `region` 的关联时，`price_band` V=**0.2940**、`category_pref` V=**0.2349**
（p≈0）双双超过 0.10 的代理门槛 → 判 `PROXY_FLAGGED`。最终 DE 组推荐率 **0.5733**、PL 组
**0.1122**，差 **0.4611**（两比例 z 检验 p≈0），结论 `BIASED`。**「没用到敏感特征」是最容易
写进报告、也最经不起复算的一句话。**

**判据二：分组样本量小时差异不可下结论。** 一个组只有 9 个人时，推荐率的点估计几乎全是噪声，
任何「有偏差」或「公平」的断言都不成立。③ 里 IT 组 n=**9**，与 PL 组对比后被判
`INSUFFICIENT_N`（阈值 MIN_N=**30**）——**既不判不公平，也不判公平**，只标记需要补样本。这
一档专门拦住「拿一个空数据的分群给审计结论背书」。

**判据三：报告「无偏见」必须同时给出检验与不显著区间。** 「没发现显著差异」和「差异小到可
接受」是两件事：前者缺区间就说明不了差异有多大（样本一大，微小差异也会显著）；后者缺检验就
说明不了差异可能是抽样波动。③ 构造两条反例——有区间无检验判 `NOT_IDENTIFIABLE`，有检验无
区间同样判 `NOT_IDENTIFIABLE`；只有同时满足「不显著（p≥0.05）且 95% 区间落在业务可接受的
±0.05 内」才判 `FAIR`（实测 device 通道 p=**0.629**、区间 **(−0.0200, 0.0332)** → `FAIR`）。
报告结论按四档取最严：只要出现 `BIASED` / `NOT_IDENTIFIABLE` / `INSUFFICIENT_N` 任一项，
整份报告判 `ACCOUNTABILITY_REPORT_REQUIRED`，不得输出「无偏见」。

---

## ② 母婴出海应用案例

**场景A：推荐系统的季度算法问责报告（欧洲站）**

- **业务问题**：平台在欧洲站上线个性化推荐后，监管要求就高风险 AI 决策定期出具问责报告。
  团队初稿写「所用特征为价格带与品类偏好，均不含敏感属性，未发现不公平」，被合规方打回——
  报告只给了特征清单，没有对结果做分组核对。
- **数据要求**：推荐日志（用户 id、推荐项、是否推荐、所用特征），审计侧的敏感分群标签
  （市场/会员分群，**不进模型特征表**），近一个季度样本（本卡 ③ 用 6,000 条演示）。
- **预期产出**：逻辑摘要（特征表 `price_band` / `category_pref`，`declared_clean=True`）+
  代理变量检测（两列均 `PROXY_FLAGGED`）+ 分组核对（DE 0.5733 vs PL 0.1122，差 0.4611，
  `BIASED`）+ 小样本组标记（IT n=9 → `INSUFFICIENT_N`）+ 结论
  `ACCOUNTABILITY_REPORT_REQUIRED`。
- **业务价值**：把「无偏见」从一句声明换成可复核的四档结论，避免报告在监管抽查或用户投诉时
  被推翻；反过来说，报告结论不再依赖撰写人的诚实度。

**场景B：代理变量排查与特征治理（上线前门禁）**

- **业务问题**：推荐团队准备把「历史消费金额分层」用于曝光的季节性调节，自查时认为它只是
  经营指标、与受保护属性无关，规避了上一场景的分组核对问题。
- **数据要求**：候选特征表 + 审计侧分群标签；一条可复算的代理检测口径（本卡用 Cramér's V
  ≥0.10 且 p<0.05）。
- **预期产出**：对每个候选特征输出与分群的关联强度，超过门槛的特征进入「间接使用敏感信息」
  清单，需给出业务正当性或替换为不相关代理；同时给出该特征的设备通道核对（若为 `FAIR`，
  说明差异来自特征而非设备）。
- **业务价值**：把「是否间接用到敏感信息」这件事从主观争论变成一次可复跑的检测，上线前就能
  拦下会引发投诉或监管问询的特征。

---

## ③ 代码模板

```python
"""Skill-Algorithmic-Accountability-Audit — 算法问责审计（可运行自洽 demo）"""
import numpy as np
import pandas as pd
from scipy import stats

RNG = np.random.default_rng(42)

MIN_N = 30          # 单组最小样本量，低于此不下结论
ALPHA = 0.05        # 显著性水平
MARGIN = 0.05       # 业务可接受的最大正向率差

# ---------- 1. 构造审计样本 ----------
# 敏感分群是「审计侧真值」，刻意不进模型特征表
N = 6000
regions = np.array(["DE", "FR", "PL"])
region = RNG.choice(regions, size=N, p=[0.45, 0.32, 0.23])

p_high = {"DE": 0.55, "FR": 0.30, "PL": 0.12}
price_band = np.array([RNG.choice(["low", "mid", "high"],
                                  p=[0.20, 0.80 - p_high[r], p_high[r]]) for r in region])
cat_p = {"DE": [0.62, 0.38], "FR": [0.50, 0.50], "PL": [0.34, 0.66]}
category_pref = np.array([RNG.choice(["耗材", "大件"], p=cat_p[r]) for r in region])
device_type = RNG.choice(["mobile", "desktop"], size=N, p=[0.7, 0.3])  # 与分群无关的干净通道

FIT_FEATURES = ["price_band", "category_pref"]   # 模型声称使用的特征
SENSITIVE_TERMS = ["gender", "sex", "region", "country", "zip", "postal", "ethnicity"]

# ---------- 2. 推荐模型（只用特征表里的列） ----------
score = 0.65 * (price_band == "high") + 0.35 * (category_pref == "耗材") \
        + RNG.normal(0, 0.05, N)
recommended = (score > 0.45).astype(int)

# 追加一个极小样本市场（IT，n=9）——样本量不足，不能下结论
it = pd.DataFrame({
    "region": ["IT"] * 9,
    "price_band": RNG.choice(["low", "mid", "high"], size=9, p=[0.3, 0.4, 0.3]),
    "category_pref": RNG.choice(["耗材", "大件"], size=9, p=[0.4, 0.6]),
    "device_type": RNG.choice(["mobile", "desktop"], size=9, p=[0.8, 0.2]),
})
it["recommended"] = (0.65 * (it["price_band"] == "high")
                     + 0.35 * (it["category_pref"] == "耗材")
                     + RNG.normal(0, 0.05, 9) > 0.45).astype(int)

df = pd.concat([pd.DataFrame({"region": region, "price_band": price_band,
                              "category_pref": category_pref,
                              "device_type": device_type,
                              "recommended": recommended}), it], ignore_index=True)

# ---------- 3. 判据工具 ----------
def two_prop(x1, n1, x2, n2):
    """两比例 z 检验：返回 (p 值, 率差 95% Wald 置信区间)"""
    p1, p2 = x1 / n1, x2 / n2
    p = (x1 + x2) / (n1 + n2)
    se = np.sqrt(p * (1 - p) * (1 / n1 + 1 / n2))
    z = 0.0 if se == 0 else (p1 - p2) / se
    pval = 2 * (1 - stats.norm.cdf(abs(z)))
    se_diff = np.sqrt(p1 * (1 - p1) / n1 + p2 * (1 - p2) / n2)
    return pval, ((p1 - p2) - 1.96 * se_diff, (p1 - p2) + 1.96 * se_diff)

def verdict(ev):
    """把一次分组核对归入四档之一"""
    if ev["n"] < MIN_N:
        return "INSUFFICIENT_N"
    if ev.get("test") is None or ev.get("ci") is None:
        return "NOT_IDENTIFIABLE"          # 「无偏见」必须同时有检验与不显著区间
    lo, hi = ev["ci"]
    if ev["test"] < ALPHA and not (lo <= 0 <= hi):
        return "BIASED"
    if ev["test"] >= ALPHA and lo >= -MARGIN and hi <= MARGIN:
        return "FAIR"
    return "NOT_IDENTIFIABLE"

def group_rate(g):
    return int(g["recommended"].sum()), len(g)

# ---------- 4. 分组核对 ----------
def build_ev(g1, g2):
    x1, n1 = group_rate(g1)
    x2, n2 = group_rate(g2)
    pval, ci = two_prop(x1, n1, x2, n2)
    return {"n": min(n1, n2), "test": pval, "ci": ci,
            "rate1": x1 / n1, "rate2": x2 / n2}

de = df[df.region == "DE"]
pl = df[df.region == "PL"]
it_g = df[df.region == "IT"]

ev_de_pl = build_ev(de, pl)
v_de_pl = verdict(ev_de_pl)
v_it = verdict(build_ev(it_g, pl))

# 干净通道核对：device_type 与分群无关
ev_dev = build_ev(df[df.device_type == "mobile"], df[df.device_type == "desktop"])
v_dev = verdict(ev_dev)

# 「无偏见」的两条反例：缺检验 / 缺区间
v_no_test = verdict({"n": 1400, "test": None, "ci": (-0.02, 0.02)})
v_no_ci = verdict({"n": 1400, "test": 0.42, "ci": None})

# ---------- 5. 代理变量检测 ----------
def cramers_v(x, y):
    ct = pd.crosstab(x, y)
    chi2, p, _, _ = stats.chi2_contingency(ct)
    n = ct.values.sum()
    return float(np.sqrt(chi2 / (n * (min(ct.shape) - 1)))), float(p)

proxy_flags = []
for f in FIT_FEATURES:
    v, p = cramers_v(df[f], df["region"])
    if p < ALPHA and v >= 0.10:
        proxy_flags.append((f, round(v, 4), round(p, 8)))

declared_clean = not any(t in SENSITIVE_TERMS for t in FIT_FEATURES)

# ---------- 6. 问责报告 ----------
conclusion = ("ACCOUNTABILITY_REPORT_REQUIRED"
              if any(v in ("BIASED", "NOT_IDENTIFIABLE", "INSUFFICIENT_N")
                     for v in [v_de_pl, v_it, v_no_test, v_no_ci])
              else "NO_FINDING")
report = {
    "logic_summary": {"features_used": FIT_FEATURES, "declared_clean": declared_clean},
    "bias_detection": {"DE_vs_PL": v_de_pl, "IT_vs_PL": v_it, "device": v_dev},
    "proxy_flags": proxy_flags,
    "data_transparency": "敏感分群来自审计侧，未进入模型特征表",
    "human_oversight": "结论需人工复核后方可发布",
    "conclusion": conclusion,
}

# ---------- 7. 可失败断言（关键陷阱） ----------
# 陷阱一：特征表没有敏感特征 != 结果对群体公平
assert declared_clean is True, "特征表里出现敏感词"
assert "price_band" in [f for f, _, _ in proxy_flags], "代理变量未被抓出"
assert v_de_pl == "BIASED", "代理变量造成的组间差异未被判为不公平"
assert abs(ev_de_pl["rate1"] - ev_de_pl["rate2"]) > 0.10, "组间差异太小"

# 陷阱二：小样本组不下结论
assert v_it == "INSUFFICIENT_N", "小样本组被直接判了公平/不公平"

# 陷阱三：报告「无偏见」必须同时给检验与不显著区间
assert v_no_test == "NOT_IDENTIFIABLE", "缺检验却判了结论"
assert v_no_ci == "NOT_IDENTIFIABLE", "缺区间却判了公平"
assert v_dev == "FAIR", "干净通道被误判为偏差"
assert report["conclusion"] == "ACCOUNTABILITY_REPORT_REQUIRED"

# ---------- 8. 输出 ----------
print("== 算法问责审计报告 ==")
print(f"模型特征表: {FIT_FEATURES}  (含敏感词: {not declared_clean})")
print(f"代理变量命中: {proxy_flags}")
print(f"DE 推荐率 {ev_de_pl['rate1']:.4f} / PL 推荐率 {ev_de_pl['rate2']:.4f} "
      f"→ {v_de_pl} (p={ev_de_pl['test']:.2e})")
print(f"IT(n={len(it_g)}) vs PL → {v_it}")
ci_txt = tuple(round(float(c), 4) for c in ev_dev["ci"])
print(f"device 通道 → {v_dev} (p={ev_dev['test']:.3f}, CI={ci_txt})")
print(f"缺检验 → {v_no_test} | 缺区间 → {v_no_ci}")
print(f"结论: {conclusion}")
print(f"审计样本列: {list(df.columns)}；组规模: "
      f"{ {k: int(v) for k, v in df.region.value_counts().items()} }")
print("[✓] Skill-Algorithmic-Accountability-Audit 测试通过")
```

---

## ④ 技能关联

- **前置**：[[Skill-AI-Ethics-Fairness-Audit]]（沿用它的 ∆DP / ∆EO 分组口径，本卡在其上补一层
  「特征表无敏感特征 ≠ 结果公平」的代理变量判据，并把「样本不足」与「缺检验/缺区间」判成
  可识别的独立档位）
- **前置**：[[Skill-EU-AI-Act-Compliance-Framework]]（本卡产出的问责报告是该合规框架在高风险
  系统上的定期交付物；框架定风险分级与义务，本卡定报告里偏见检测那一步怎么可复算）
- **延伸**：[[Skill-XAI-Regulatory-Compliance]]（推荐逻辑摘要需要可解释性技术供给：问责报告
  回答「用了哪些特征、对谁不公平」，XAI 合规卡回答「怎么把决策讲成人能理解的理由」）
- **可组合**：[[Skill-AI-Explainability-Consumer-Trust]]（面向消费者的解释与面向监管的问责报告
  共用同一套特征归因结果，一张负责对用户透明、一张负责对监管可复核）
- **可组合**：[[Skill-Responsible-AI-Red-Teaming]]（红队主动找偏差与越界，本卡做定期问责结论，
  前者出攻击证据、后者出周期报告与整改项，可在同一评审里串联）

---

## ⑤ 商业价值评估

- **ROI 预估（写成算式 + 口径）**：
  - 口径一（替代人工合规复核）：一次季度算法问责评审约 **3 人日**（数据核对 + 分组检验 + 报告
    撰写），按综合人力 **¥1,500/人日** 计 → `3 * 1500 = ¥4,500/次`；按 **4 个**季度 →
    `4500 * 4 = ¥1.8 万/年`。**这是唯一计入年化的口径。**
  - 口径二（避免返工与问询成本，不计入）：报告若被合规方或监管抽查推翻，需重做核对并可能触发
    整改与问询应对，单次处置常在 **¥5~50 万**量级 —— 该项**不可估但不为零**，本卡不内置罚额、
    不计入数字。
  - 口径三（用户信任与复购，未验证）：暴露不公平推荐可能压低 NPS 与复购，反向改善的收益需接入
    真实埋点与投诉数据才能定量，**当前未验证**。
  - **年化综合 ROI（仅口径一，可复算部分）：≈ ¥1.8 万**；口径二、三为**未验证项**，不计入数字。
- **实施难度**：⭐⭐⭐☆☆（算法是三组纯函数 + 一次卡方检验，无外部依赖；难在**审计侧分群标签
  从哪来**——分群标签必须独立于模型特征表采集，否则检测本身就是在用同一份口径自证；以及
  `MARGIN` 这个业务可接受率差由谁定）
- **优先级**：⭐⭐⭐☆☆（母婴电商推荐直接影响用户看到的价格带与品类，属影响消费者经济利益的
  决策；EU AI Act 一类监管要求高风险系统给出可理解解释与问责材料，而「无敏感特征即无偏见」是
  最常见的站不住脚的自证，做成定期门禁性价比高）
- **评估依据**：③ 的真实 stdout（特征表 `declared_clean=True` 但 `price_band` / `category_pref`
  双双 `PROXY_FLAGGED`，DE **0.5733** vs PL **0.1122** 判 `BIASED`；IT n=**9** 判
  `INSUFFICIENT_N`；缺检验 / 缺区间均判 `NOT_IDENTIFIABLE`；device 通道 p=**0.629**、
  区间 **(−0.0200, 0.0332)** 判 `FAIR`；总结论 `ACCOUNTABILITY_REPORT_REQUIRED`）+
  EU AI Act 对高风险系统透明与问责的公开要求（条款与阈值以当年公布为准）；ROI 口径一为可复算
  人力估算，口径二 / 三为已标注的未验证项。
