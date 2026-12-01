---
title: Social Proof Viral Recommendation — 社交证明病毒式推荐
doc_type: knowledge
module: 05-推荐系统
topic: social-proof-viral-rec
status: stable
created: 2026-07-17
updated: 2026-10-04
owner: self
source: human+ai
roadmap_phase: phase3
---

# Skill-Social-Proof-Viral-Rec

> **依据**：以 5 个商品的合成社交信号（KOL 背书强度 / UGC 情感 / 传播速度 / 逐日热度事件）做确定性对照（③ 实跑），本卡全部数字取自 ③ 的真实 stdout。
> **桥梁**：05-推荐系统 ↔ CO-03 站内搜索与推荐 ↔ AD-04 达人联盟（背书来自达人侧，热度与口碑决定站内排序）。
> **类型**：业务规则型（非论文萃取）——由可复现的业务判定规则构成，不引用外部论文。
> **反直觉来源**：传播最快的商品不是最该被推荐的。实测原始热度最高的 P-Spike（277.5，约为次高者的 2.1 倍）因 UGC 情感为 −0.62 被判 `NEGATIVE_BUZZ`、得分压到 0，被排除出推荐榜。
> **③ 实测**：`NEGATIVE_BUZZ` 爆款得分 0.0（原始热度 277.5 全场最高）；双正向 P-Loved 0.4927；冲突商品 P-Conflict 0.0605，远低于稳定正向 P-Steady 的 0.2761；同一热度 35 天后从 134.1 衰减到 4.2。

## ① 算法原理

社交证明（Social Proof）是母婴品类中最强的购买触发因子：妈妈群体天然依赖 KOL 推荐与其他用户真实评价来降低决策不确定性。本方法把 KOL 背书强度、UGC 情感信号、病毒传播速度编码为推荐特征，实现「热度感知 × 口碑可信」的双轨推荐。难点不在把三者加权求和——那是最容易写错的地方——而在三条彼此冲突的判定：传播速度与口碑方向可以背离、背书与评价可以互相矛盾、热度本身会随时间过期。

第一条规则是**传播快不等于口碑好**。传播速度（次/天）与热度事件只度量「有多少人在说」，不度量「说的是好话还是坏话」。实测中原始热度最高的商品 P-Spike 达 277.5（约为次高者 P-Faded 134.1 的 2.1 倍），但它 UGC 情感为 −0.62，低于 −0.5 的阈值，必须判为 `NEGATIVE_BUZZ` 并把推荐得分压到 0.0，不得因为它「火」就进榜。若只看热度，这条负口碑爆款会排第一。

第二条规则是**KOL 背书与 UGC 冲突时不许平均掉**。当 KOL 背书 ≥0.75 而 UGC 情感为负时，两个信号方向相反，简单取平均会把冲突商品的背书虚高：实测 `naive_avg=0.6125`，而按「取短板再打折」的正确规则只有 `rule_val=0.1625`，相差 3.8 倍。因此冲突商品判为 `CONFLICT` 并整体降权（×0.45），最终得分 0.0605，既低于双正向的 P-Loved（0.4927），也低于稳定正向的 P-Steady（0.2761）。把两个反向信号平均，等于让「喊得响」抵消「评价差」。

第三条规则是**热度衰减**。热度按半衰期 7 天指数衰减：同一份 220 的热度事件，观察点在第 5 天时权重为 134.1，到第 40 天只剩 4.2（降幅 96.9%）。实测 P-Faded 的推荐得分从 0.4320 降到 0.2155，并因此从高于 P-Steady（0.2761）翻转到低于它——即同一份热度在时间窗过期后，排序会发生实质翻转，而不是仅仅数字变小。
（注：本卡热度权重与情感阈值均为可配置口径，生产上线前需用企业自己的 UGC 与达人数据重新标定。）

## ② 母婴出海应用案例

**场景 A：达人带货爆量但差评翻车的止损**
- 业务问题：一位中腰部达人拍的婴儿辅食机视频突然爆量，站内该 SKU 热度冲顶，但同期涌现大量「噪音大 / 清洗死角」差评。若首页只按热度排序，会把这个负口碑爆款推给更多妈妈，放大退货与差评扩散。
- 数据要求：逐日社交热度事件（曝光 / 分享 / 收藏）、UGC 情感极性（可用评论文本打分，或平台星级映射）、达人背书强度（粉丝量级 / 历史转化 / 合作标签）。不需要全量画像，能给出「谁在说、说了什么方向」即可。
- 预期产出（量化）：在 ③ 的 5 商品合成环境里，热度最高的商品（原始热度 277.5）被判 `NEGATIVE_BUZZ`、得分 0.0 并移出推荐榜；同时双正向商品（0.4927）正常占据榜首。
- 业务价值：把「爆量即推荐」改为「口碑合格才推荐」，避免负口碑商品借达人流量二次扩散。

**场景 B：KOL 背书与真实评价打架时的降权**
- 业务问题：某头部达人长期背书一款婴儿背带，商务侧希望加大推荐权重；但站内 UGC 情感持续偏负（贴合度 / 闷热）。两个信号方向相反，若取平均会把该商品推到前列。
- 数据要求：达人背书强度、UGC 情感极性、候选池与逐商品热度事件。
- 预期产出（量化）：③ 实测冲突商品被判 `CONFLICT`，得分 0.0605，低于稳定正向商品（0.2761）与双正向商品（0.4927）；若不判冲突而取平均，其背书信号会从 0.1625 被抬到 0.6125。
- 业务价值：让商务投入不能直接买断排序，保护推荐位不被「强背书 + 差评」的商品占用。

## ③ 代码模板

```python
import numpy as np

# 社交证明病毒式推荐（Social Proof Viral Rec）最小可复现实验
# 三个必须真跑出来的陷阱：传播快≠口碑好 / KOL 与 UGC 冲突不许平均 / 热度衰减
HALFLIFE_DAYS = 7.0     # 热度半衰期（天）
VEL_SCALE = 200.0       # 传播速度（次/天）归一化尺度
HEAT_SCALE = 300.0      # 衰减后热度归一化尺度
NEG_THRESHOLD = -0.5    # UGC 情感低于此值判 NEGATIVE_BUZZ
CONFLICT_KOL = 0.75     # KOL 背书达此强度即进入冲突判定
CONFLICT_FACTOR = 0.45  # 冲突降权系数
W_HEAT, W_VEL, W_ENDO = 0.50, 0.20, 0.30

PRODUCTS = [
    {"id": "P-Spike",    "kol": 0.85, "ugc": -0.62, "spread": 185, "events": [(0.0, 180.0), (1.0, 150.0), (2.0, 90.0)]},
    {"id": "P-Loved",    "kol": 0.72, "ugc": 0.81,  "spread": 58,  "events": [(0.0, 60.0), (1.0, 55.0), (3.0, 50.0)]},
    {"id": "P-Conflict", "kol": 0.90, "ugc": -0.35, "spread": 40,  "events": [(0.0, 45.0)]},
    {"id": "P-Steady",   "kol": 0.55, "ugc": 0.60,  "spread": 35,  "events": [(0.0, 38.0)]},
    {"id": "P-Faded",    "kol": 0.60, "ugc": 0.50,  "spread": 6,   "events": [(0.0, 220.0)]},
]


def heat_score(events, now, halflife=HALFLIFE_DAYS):
    s = 0.0
    for t, mag in events:
        age = max(0.0, now - t)     # 事件时间晚于观察点则计 0 岁，不产生负龄
        s += mag * 0.5 ** (age / halflife)
    return s


def classify(p):
    kol, ugc = p["kol"], p["ugc"]
    if ugc <= NEG_THRESHOLD:
        return "NEGATIVE_BUZZ"      # 传播再快，口碑为负也不可推荐
    if kol >= CONFLICT_KOL and ugc < 0.0:
        return "CONFLICT"           # 强背书 + 差评 = 信号冲突
    if ugc >= 0.3:
        return "POSITIVE"
    return "NEUTRAL"


def endorse(p, label):
    kol, ugc = p["kol"], p["ugc"]
    ugc01 = (ugc + 1.0) / 2.0
    if label == "CONFLICT":
        return min(kol, ugc01) * 0.5        # 取短板再打折，绝不做平均
    if label == "NEGATIVE_BUZZ":
        return 0.0
    return 0.5 * kol + 0.5 * ugc01          # 正向才允许双信号相加


def score(p, now):
    label = classify(p)
    h_norm = min(1.0, heat_score(p["events"], now) / HEAT_SCALE)
    v_norm = min(1.0, p["spread"] / VEL_SCALE)
    s = W_HEAT * h_norm + W_VEL * v_norm + W_ENDO * endorse(p, label)
    if label == "CONFLICT":
        s *= CONFLICT_FACTOR
    if label == "NEGATIVE_BUZZ":
        s = 0.0
    return s, label


NOW = 5.0
scores = {p["id"]: score(p, NOW) for p in PRODUCTS}
raw_heat = {p["id"]: heat_score(p["events"], NOW) for p in PRODUCTS}
leaderboard = sorted(
    [(s, pid) for pid, (s, lb) in scores.items() if lb != "NEGATIVE_BUZZ"],
    key=lambda x: (-x[0], x[1]),
)

for pid, (s, lb) in scores.items():
    print(f"{pid:11s} label={lb:14s} score={s:.4f} raw_heat={raw_heat[pid]:.1f}")
print("leaderboard", [pid for _, pid in leaderboard])

# ── 陷阱一：传播最快 ≠ 口碑最好，爆量但情感为负的商品不得进推荐榜 ──
assert raw_heat["P-Spike"] == max(raw_heat.values()), "P-Spike 应是原始热度最高的商品"
assert scores["P-Spike"][1] == "NEGATIVE_BUZZ", "负口碑爆款必须被打上 NEGATIVE_BUZZ"
assert "P-Spike" not in [pid for _, pid in leaderboard], "负口碑爆款不得进推荐榜"
assert scores["P-Spike"][0] == 0.0, "负口碑爆款得分必须压到 0"

# ── 陷阱二：KOL 背书与 UGC 冲突时不许平均掉 ──
kol, ugc = 0.90, -0.35
naive_avg = 0.5 * kol + 0.5 * ((ugc + 1.0) / 2.0)     # 若图省事取平均
rule_val = endorse({"kol": kol, "ugc": ugc}, "CONFLICT")
assert naive_avg > 0.5 > rule_val, "平均会把冲突商品的背书抬高到 0.5 以上，规则必须把它压到 0.5 以下"
assert scores["P-Conflict"][1] == "CONFLICT", "强背书 + 差评必须判 CONFLICT"
assert scores["P-Conflict"][0] < scores["P-Loved"][0], "冲突商品的得分必须低于双正向商品 P-Loved"
assert scores["P-Conflict"][0] < scores["P-Steady"][0], "冲突商品的得分必须低于稳定正向商品 P-Steady"

# ── 陷阱三：热度衰减——同一份热度在时间窗过期后权重必须下降 ──
h5 = heat_score([(0.0, 220.0)], 5.0)
h40 = heat_score([(0.0, 220.0)], 40.0)
assert h40 < h5 * 0.1, "同一热度事件，35 天后权重应降到不足 5 天时的 1/10"
faded5 = score([p for p in PRODUCTS if p["id"] == "P-Faded"][0], 5.0)[0]
faded40 = score([p for p in PRODUCTS if p["id"] == "P-Faded"][0], 40.0)[0]
assert faded40 < faded5, "过期后 P-Faded 的推荐得分必须下降"
rank5 = sorted(["P-Faded", "P-Steady"], key=lambda pid: -scores[pid][0])
rank40 = sorted(["P-Faded", "P-Steady"],
                key=lambda pid: -score([p for p in PRODUCTS if p["id"] == pid][0], 40.0)[0])
assert rank5 != rank40, "热度衰减必须导致 P-Faded 与 P-Steady 的排序发生翻转"

print("naive_avg=%.4f rule_val=%.4f heat5=%.1f heat40=%.1f faded5=%.4f faded40=%.4f"
      % (naive_avg, rule_val, h5, h40, faded5, faded40))
print("[✓] Skill-Social-Proof-Viral-Rec 测试通过")
```

## ④ 技能关联

- 可组合：[[Skill-Contextual-Bandits-Rec]]、[[Skill-Marketing-Driven-Recommendation]]、[[Skill-RFM-Customer-Segmentation]]、[[Skill-RLHF-Recommendation]]
- 前置：[[Skill-Ad-Aware-Recommendation]]（达人背书与自然推荐的协同口径）、[[Skill-Position-Bias-Debiasing-Rec]]（把位置偏置从热度信号里剥离）
- 延伸：[[Skill-Explainable-Recommendation]]（把 `CONFLICT` / `NEGATIVE_BUZZ` 的判定理由显式展示给运营）、[[Skill-Baby-Age-Aware-Recommendation]]（不同月龄段对社交证明的敏感度差异）

## ⑤ 商业价值评估

- **ROI 算式**：止损收益 ≈ 被拦截的负口碑曝光量 × 单次退货/差评处置成本。以本卡 ③ 读数为口径：热度榜第一名（原始热度 277.5）因情感为 −0.62 被判 `NEGATIVE_BUZZ` 并压到 0 分，即每 1 万次原本会推给它的曝光被拦下；若按合计 3% 的点击率与其中 8% 的退货率估算，可少产生约 24 次退货处置（1 万 × 3% × 8%）。
- **口径**：全部按本卡 ③ 的合成实验读数（5 商品 / 观察点第 5 天 / 半衰期 7 天）；点击率、退货率与处置成本需用企业自己的数据代入，本卡不代填。
- **未验证项**：① UGC 情感用单一极性值近似，真实场景含褒贬混合与刷评，未做去噪；② 情感阈值 −0.5 与半衰期 7 天为示例配置，未按品类标定；③ 未纳入达人层级差异（素人 / 中腰部 / 头部的可信度不同）；④ 未计 `CONFLICT` 降权对商务合作关系（达人合同）的影响；⑤ 热度事件为逐日离散点，未处理同日多次脉冲。
- **实施难度**：⭐⭐（需要 UGC 情感打分与逐日热度事件两条数据管线，规则型即可上线，无需模型训练）。
- **优先级**：⭐⭐⭐（负口碑爆款借达人流量二次扩散，是母婴跨境的高频翻车点）。
- **依据**：本卡 ③ 实跑 stdout——P-Spike 原始热度 277.5 / 得分 0.0（`NEGATIVE_BUZZ`）；P-Loved 0.4927；P-Conflict 0.0605（naive_avg 0.6125 vs rule_val 0.1625）；P-Steady 0.2761；P-Faded 热度 134.1→4.2、得分 0.4320→0.2155 且排序翻转。
