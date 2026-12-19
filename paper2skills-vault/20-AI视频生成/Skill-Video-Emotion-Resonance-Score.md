---
title: Video Emotion Resonance Score — 视频情感共鸣评分（母婴内容感动度量化）
doc_type: knowledge
module: 20-AI视频生成
topic: video-emotion-resonance-score
status: stable
created: 2026-07-17
updated: 2026-10-05
owner: self
source: human+ai
roadmap_phase: phase3
expert_seats:
  - AGT-030
expert_seats_source: "biz_map.role_fallback_agt（Round 39 派生：role_basis=confirmed 且 role_node 非 UNMAPPED；显式 expert_seats 优先，本批不覆盖）"
---

# Skill Card: Skill-Video-Emotion-Resonance-Score — 视频情感共鸣评分

> **依据**：把一条视频的情感弧线（情感强度随时间变化）压成「峰值信号 + 整体水平信号」两类信号，合成一个共鸣分与一条判定；峰值权重（0.60）刻意高于均值权重（0.40），并要求正向共鸣（效价高 + 唤醒高）与负向高唤醒（愤怒/恐惧：效价低、唤醒高）分开判，样本段数不足则拒判。
> **桥梁**: 20-AI视频生成 ↔ AD-03 内容表达 | **类型**: 业务规则型（非论文萃取）
> **反直觉来源**：行业话术把「情感峰值高」直接当成「会传播」的信号，但**唤醒高不是共鸣**：母婴内容里最刺激情绪的往往是「宝宝大哭不止 / 事故」这类负向高唤醒片段，唤醒峰值甚至比「宝宝第一次笑」更高。③ 实测：负向高唤醒样本 V3 的唤醒峰值 **0.9242** 高于正向共鸣 V1 的 **0.8996**，但它的峰值共振（效价 × 唤醒）只有 **0.1847**；只看唤醒峰值的朴素口径会把 **V1/V3/V5 三条一起放大**，本规则只放大 **V1** 一条。同时**共享率与情感均值不单调**：V1 平均效价 **0.5560** 却因峰值极强排在平均效价 **0.7195** 的 V2 之前（共鸣分 **0.6125** vs **0.4132**），而按均值口径 V1 的整体共振 **0.3181** 反而小于 V2 的 **0.3955**。
> ③ 实测：V1 峰值共振 0.8088 / V2 仅 0.4250；V3（唤醒峰值 0.9242）判 NEGATIVE_HIGH_AROUSAL、不进放大名单；V5 只有 **6 段**（门槛 12 段）即使峰值唤醒 0.8341 也判 **INSUFFICIENT_N**；推荐放大名单最终只含 V1 一条。

## ① 算法原理

情感共鸣评分把一条视频的**情感弧线**（情感强度随时间的序列，按镜头或按秒分段）压成两类信号——**峰值信号**与**整体水平信号**——再合成一个 0–1 的共鸣分与一条判定。弧线用 VAD 情感模型表示，本模板只用**效价 valence（正负）**与**唤醒 arousal（强弱）**两维：因为驱动分享与转化的不是「情绪有多强」这一件事，而是**强度与方向的组合**。

**第一条纪律：情感峰值高不等于会传播。** 正向共鸣要求效价与唤醒**在同一时刻都高**（宝宝第一次笑、妈妈感动落泪），而愤怒、恐惧是「负向高唤醒」——唤醒甚至更高、效价却低。③ 实测：V3 的唤醒峰值 **0.9242** 高于 V1 正向共鸣的 **0.8996**，但用「效价 × 唤醒」度量的峰值共振只有 **0.1847**，判定为 NEGATIVE_HIGH_AROUSAL，**不进推荐放大名单**。若只看唤醒峰值（≥ 0.70 就放大），朴素口径会把 V1/V3/V5 **三条一起放大**；本规则只放大 V1 **一条**。这正是把「峰值高」与「会传播」分开的地方：峰值的**方向**决定它该被放大还是该被复核。

**第二条纪律：共享率与情感均值不单调。** 排序由**峰值与弧线形状**决定，不由均值决定。③ 实测：V1 平均效价 **0.5560**（中枢偏中性）因为有一个极强峰值，共鸣分 **0.6125**（峰值共振 **0.8088**）；V2 平均效价 **0.7195**（一直温和正面）弧线平，共鸣分只有 **0.4132**（峰值共振 **0.4250**，不到 V1 的一半）——**V1 排在 V2 之前**。按均值口径恰恰相反：V1 的整体共振 **0.3181** 小于 V2 的 **0.3955**。所以「平均情感更好」不等于「更会被分享」；一条平均中性但有一个动人峰值的视频，可以赢过一条始终温和却没有峰值的视频。

**第三条纪律：样本量小一律判 INSUFFICIENT_N。** ③ 实测：V5 只有 **6 段**（门槛 **12** 段），唤醒峰值 **0.8341** 看起来很强，但判定直接是 **INSUFFICIENT_N**，不给可执行的放大结论。共鸣分只作排序线索，放大决定必须同时过**方向门槛**与**样本门槛**；峰值权重（0.60）高于均值权重（0.40）是**业务口径**而非统计结论，换品类或平台需要重新校准。

## ② 母婴出海应用案例

**场景 A：母婴短视频投放前批量筛选（把「感动峰值」与「负面高唤醒」分开）**

- **业务问题**：一条卖点（如「一觉到天亮」）派生 6–10 条剪辑（钩子/结尾不同），运营无法逐条看片。其中一条把「宝宝大哭不止」剪成开头，情绪刺激很强，若按「情绪强就推」的口径会被当成爆款素材放大。
- **数据要求**：每条素材的情感弧线（每段/每秒的效价与唤醒，来自多模态模型或人工标注），且段数不少于门槛。
- **执行方案**：批量算共鸣分与判定；只有 POSITIVE_RESONANCE 进推荐放大名单；NEGATIVE_HIGH_AROUSAL 转人工复核（品牌与舆情风险）；INSUFFICIENT_N 回等待补样本，不放大。
- **量化产出**：③ 实测同一批 5 条里，只看唤醒峰值会放大 **3 条**（含负向那一条），本规则只放大 **1 条**正向共鸣。
- **业务价值**：把「负面争议内容被当成爆款」的风险挡在投放前，避免一次舆情返工（口径见 ⑤）。

**场景 B：剪辑与跨市场复用（均值好但平的内容要补峰值，小样本不放大）**

- **业务问题**：一条已发布素材平均情感很好但弧线平，播放稳定却不高；另一条平均情感中性却有一个强峰值。凭「这条看着更暖」排序会选错。
- **数据要求**：同场景 A，另需峰值所在的**时刻**（落在第几段），用于定位剪辑点。
- **执行方案**：按共鸣分排序而非按均值；对「均值好但弧线平」的素材，定位其峰值段并补/前置峰值（把峰值时刻保留、强化），再重新评分；跨市场复用见 [[Skill-Cross-Platform-Video-Repurposing]]。
- **量化产出**：③ 实测 V1（平均效价 0.5560）排 V2（0.7195）之前，说明均值不决定排序。
- **业务价值**：给剪辑与跨市场复用一个可复算的排序依据，而不是凭印象拍板。

## ③ 代码模板

```python
# -*- coding: utf-8 -*-
"""视频情感共鸣评分：情感峰值不等于传播力；共享率与情感均值不单调；小样本一律拒判。

背景：母婴内容的情感弧线（情感强度随时间变化）里，高唤醒峰值时刻（宝宝第一次笑、
妈妈感动落泪）常被直接当成「会火」的信号。本模板用确定性合成的情感弧线演示三条判定纪律：
  1) 正向共鸣（效价高 + 唤醒高）与负向高唤醒（愤怒/恐惧，效价低但唤醒高）必须分开判，
     后者即便唤醒峰值更高，也不得进「推荐放大」名单；
  2) 排序由峰值 / 弧线形状决定，不由情感均值决定——平均中性但峰值极强者可以排在
     平均情感更好者之前；
  3) 段数不足（样本量小）时一律判 INSUFFICIENT_N，不给可执行的放大结论。
"""
import numpy as np
import pandas as pd

RNG = np.random.default_rng(42)

# ---- 判定参数（业务口径，不是统计结论）----
N_SEG_DEFAULT = 30          # 一条弧线的段数（镜头 / 秒）
MIN_SEGMENTS = 12           # 少于该段数 -> INSUFFICIENT_N
PEAK_VALENCE_MIN = 0.70     # 正向共鸣峰值：效价门槛
PEAK_AROUSAL_MIN = 0.70     # 共鸣峰值：唤醒门槛
NEG_VALENCE_MAX = 0.35      # 负向高唤醒：效价上限
PEAK_WEIGHT, MEAN_WEIGHT = 0.60, 0.40   # 峰值项权重刻意高于均值项
AMP_MIN = 0.60              # 进入「推荐放大」的共鸣分门槛
JITTER = 0.005              # 实测噪声幅度（确定性、可复现）


def _peak(t, center, width):
    """高斯状峰值包络（解析式，无随机）。"""
    return np.exp(-((t - center) ** 2) / (2.0 * width ** 2))


def make_arc(kind, n=N_SEG_DEFAULT, rng=None):
    """合成一条 VAD 情感弧线：返回 (valence[], arousal[])，各 n 段，值域 [0,1]。"""
    rng = RNG if rng is None else rng
    t = np.linspace(0.0, 1.0, n)
    if kind == "positive_peak":          # 平均中性、峰值极强（宝宝第一次笑）
        val = 0.46 + 0.44 * _peak(t, 0.65, 0.09)
        aro = 0.48 + 0.42 * _peak(t, 0.65, 0.09)
    elif kind == "flat_positive":        # 平均更好、但弧线平（一直温和正面）
        val = 0.72 + 0.03 * np.sin(2 * np.pi * t)
        aro = 0.55 + 0.03 * np.cos(2 * np.pi * t)
    elif kind == "negative_aroused":     # 负向高唤醒（愤怒 / 恐惧：效价低、唤醒高）
        val = 0.33 - 0.15 * _peak(t, 0.70, 0.10)
        aro = 0.45 + 0.48 * _peak(t, 0.70, 0.10)
    elif kind == "low_arousal":          # 平缓低唤醒（没什么情绪起伏）
        val = 0.55 + 0.02 * np.sin(2 * np.pi * t)
        aro = 0.30 + 0.02 * np.cos(2 * np.pi * t)
    else:
        raise ValueError("未知弧线类型: %s" % kind)
    val = np.clip(val + rng.normal(0.0, JITTER, n), 0.0, 1.0)
    aro = np.clip(aro + rng.normal(0.0, JITTER, n), 0.0, 1.0)
    return val, aro


def score_arc(val, aro):
    """共鸣分 = 峰值权重 * 峰值共振 + 均值权重 * 整体共振；并给出判定。"""
    n = len(val)
    peak_res = float(np.max(val * aro))             # 峰值的「正向共振」强度
    mean_res = float(np.mean(val) * np.mean(aro))   # 整体共振（均值口径）
    score = PEAK_WEIGHT * peak_res + MEAN_WEIGHT * mean_res
    peak_v, peak_a = float(np.max(val)), float(np.max(aro))
    if n < MIN_SEGMENTS:
        verdict = "INSUFFICIENT_N"
    elif peak_v >= PEAK_VALENCE_MIN and peak_a >= PEAK_AROUSAL_MIN:
        verdict = "POSITIVE_RESONANCE"
    elif peak_a >= PEAK_AROUSAL_MIN and peak_v <= NEG_VALENCE_MAX:
        verdict = "NEGATIVE_HIGH_AROUSAL"
    else:
        verdict = "LOW_ENGAGEMENT"
    amplify = verdict == "POSITIVE_RESONANCE" and score >= AMP_MIN
    return {
        "n_seg": n,
        "mean_valence": round(float(np.mean(val)), 4),
        "mean_arousal": round(float(np.mean(aro)), 4),
        "peak_valence": round(peak_v, 4),
        "peak_arousal": round(peak_a, 4),
        "peak_res": round(peak_res, 4),
        "mean_res": round(mean_res, 4),
        "score": round(score, 4),
        "verdict": verdict,
        "amplify": amplify,
    }


def build_table(specs):
    """specs: [(name, kind, n)] -> 按共鸣分降序的 DataFrame。"""
    rows = []
    for name, kind, n in specs:
        val, aro = make_arc(kind, n=n)
        row = {"video": name}
        row.update(score_arc(val, aro))
        rows.append(row)
    df = pd.DataFrame(rows)
    return df.sort_values("score", ascending=False).reset_index(drop=True)


SPECS = [
    ("V1_positive_peak", "positive_peak", 30),
    ("V2_flat_positive", "flat_positive", 30),
    ("V3_negative_aroused", "negative_aroused", 30),
    ("V4_low_arousal", "low_arousal", 30),
    ("V5_small_sample", "positive_peak", 6),
]

df = build_table(SPECS)
print("=== 情感弧线共鸣评分（按共鸣分降序）===")
print(df.to_string(index=False))

by_name = {r["video"]: r for r in df.to_dict("records")}
pos, neg = by_name["V1_positive_peak"], by_name["V3_negative_aroused"]
flat = by_name["V2_flat_positive"]
small = by_name["V5_small_sample"]

# ---- 断言一：情感峰值高 不等于 会传播（正向共鸣 vs 负向高唤醒）----
naive_peak_only = sorted(r["video"] for r in df.to_dict("records") if r["peak_arousal"] >= PEAK_AROUSAL_MIN)
amplified = sorted(r["video"] for r in df.to_dict("records") if r["amplify"])
print("\n=== 断言一：只看唤醒峰值的朴素口径 vs 区分效价的正向共鸣 ===")
print("朴素（唤醒峰值 >= %.2f 就放大）: %s" % (PEAK_AROUSAL_MIN, naive_peak_only))
print("本规则（正向共鸣才放大）      : %s" % amplified)
assert neg["peak_arousal"] >= pos["peak_arousal"], "负向高唤醒的唤醒峰值应不低于正向共鸣"
assert neg["verdict"] != pos["verdict"], "负向高唤醒与正向共鸣必须被判成不同类别"
assert neg["amplify"] is False, "负向高唤醒不得进推荐放大名单"
assert pos["amplify"] is True, "正向共鸣应进推荐放大名单"
assert neg["video"] not in amplified and neg["video"] in naive_peak_only, \
    "只看唤醒峰值会误放大负向内容，这正是要被区分的差异"

# ---- 断言二：共享率与情感均值不单调（排序由峰值/弧线形状决定）----
print("\n=== 断言二：平均情感中性但峰值强者应排在平均更好者之前 ===")
print("V1 平均效价 = %.4f，V2 平均效价 = %.4f" % (pos["mean_valence"], flat["mean_valence"]))
print("V1 共鸣分 = %.4f，V2 共鸣分 = %.4f" % (pos["score"], flat["score"]))
print("均值口径：V1 mean_res = %.4f < V2 mean_res = %.4f" % (pos["mean_res"], flat["mean_res"]))
assert flat["mean_valence"] > pos["mean_valence"], "V2 平均效价应高于 V1（构造前提）"
assert flat["mean_res"] > pos["mean_res"], "均值口径会认为 V2 更好（这正是要推翻的直觉）"
assert pos["score"] > flat["score"], "峰值加权后 V1 应排在 V2 之前"
assert df["video"].tolist().index("V1_positive_peak") < df["video"].tolist().index("V2_flat_positive"), \
    "表内 V1 必须排在 V2 之前"

# ---- 断言三：样本量小一律判 INSUFFICIENT_N ----
print("\n=== 断言三：段数不足时拒判 ===")
print("V5 段数 = %d（门槛 %d），峰值唤醒 = %.4f，判定 = %s"
      % (small["n_seg"], MIN_SEGMENTS, small["peak_arousal"], small["verdict"]))
assert small["n_seg"] < MIN_SEGMENTS, "样本卡应少于段数门槛"
assert small["peak_arousal"] >= PEAK_AROUSAL_MIN, "该样本的峰值看起来很强（这正是危险之处）"
assert small["verdict"] == "INSUFFICIENT_N", "样本量小必须判 INSUFFICIENT_N"
assert small["amplify"] is False, "拒判样本不得进推荐放大名单"

print("\n推荐放大名单（按共鸣分降序）: %s" % amplified)
print("\n[✓] Skill-Video-Emotion-Resonance-Score 测试通过")
```

## ④ 技能关联

- **前置**：[[Skill-Video-Sentiment-Analysis-VOC]]（评论/弹幕情感分析，提供观感侧的效价信号）、[[Skill-Live-Stream-Highlight-Extraction]]（峰值时刻抽取，与本卡的峰值信号同源）
- **延伸**：[[Skill-AI-Video-AB-Test-Creative]]（用共鸣分作素材早筛候选，再进 A/B 判定器挑最优）
- **可组合**：[[Skill-Social-Proof-Viral-Rec]]（把正向共鸣内容与社交证明叠加分发）+ [[Skill-Cross-Platform-Video-Repurposing]]（跨市场复用前按共鸣分重排）

## ⑤ 商业价值评估

- **ROI 算式**（口径：每批 20 条候选素材，每月 4 批；人工逐条看片 8 分钟/条，人日成本 800 元即 100 元/小时）
  - 人工逐条看片 = 20 条 × 8 分钟 = 160 分钟/批 ≈ **2.67 小时/批**
  - 自动评分后人工只复核 POSITIVE / 需复核条目，复核量按 ③ 口径从 20 条降到约 **3 条** = 0.4 小时/批
  - 批次人力节省 = 2.67 − 0.4 ≈ **2.27 小时/批**
  - 年化节省 = 2.27 小时/批 × 4 批/月 × 12 月 × 100 元/小时 ≈ **1.09 万元**
  - 主要价值在**风险规避**：避免 1 次负向高唤醒内容被误放大导致的舆情返工（不折算成固定金额，只作定性项）
- **未验证项**：① ③ 的情感弧线是**合成数据**，真实多模态模型标注的效价/唤醒噪声与偏差未测；② 共鸣分与真实传播（分享率/完播）的相关性未验证——本卡只给「区分方向」的判据，不给传播预测精度；③ 阈值（0.70 / 0.35 / 0.60）与权重（0.60 / 0.40）是**业务口径参数**，不同平台/品类需重新校准；④ 100 元/小时与 8 分钟/条的时间口径为估算，实际随素材长度与审核深度变化
- **实施难度**：⭐⭐⭐（需要情感弧线标注（多模态模型或人工）+ 分段事件回传；评分逻辑只需标准库 + numpy/pandas）
- **优先级**：⭐⭐⭐⭐（投放前第一道方向性门；与 [[Skill-Live-Stream-Highlight-Extraction]] 的峰值抽取同批落地）
- **依据**：卡内 ③ 实测——负向高唤醒唤醒峰值 **0.9242** 高于正向共鸣 **0.8996** 却拒放大、均值口径与共鸣分排序相反（**0.3181** vs **0.3955**）、**6 段**样本判 INSUFFICIENT_N
