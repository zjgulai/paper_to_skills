---
title: 位置偏差去偏推荐 — 让真实偏好而非展示位次决定排序
doc_type: knowledge
module: 05-推荐系统
topic: position-bias-debiasing-rec
status: stable
created: 2026-07-17
updated: 2026-10-04
owner: self
source: human+ai
roadmap_phase: phase3
---

# Skill Card: 位置偏差去偏推荐 — 让真实偏好而非展示位次决定排序

> **依据**：本卡是位置偏差去偏的方法规则（PBM 位置基于模型 → IPS 逆倾向加权 → 权重截断），不引用具体法规或论文条款。
> **桥梁**: 05-推荐系统 ↔ CO-03 站内搜索与推荐 ↔ AD-07 效果评估 | **类型**: 业务规则型（非论文萃取）
> **反直觉来源**：把日志点击率当成商品质量，会让「被摆在位置 1」的商品稳居榜首——③ 实测朴素 top1 的真实相关性只有 0.25（全场最低），去偏后 top1 才换成真实相关性 0.70 的低曝光商品。
> ③ 实测：朴素 top1 CTR 0.2268 vs IPS top1 估计 0.6889（同一份日志 top1 翻转）；极小倾向单次权重 5000，不截断估计 1666.67 / 截断后 6.6667。

## ① 算法原理

位置偏差（Position Bias）是推荐与搜索系统中最普遍的系统性偏差：用户点击行为受商品展示位置强烈影响，排名靠前的商品获得更多点击，无论其真实质量如何。这使训练数据里的点击信号发生「因果混淆」——我们观测到的是「被曝光后点击」，而非「真实偏好」。本卡用位置基于模型（PBM）把这件事写成可计算的形式：P(点击) = 被查看概率 p_m × 真实相关性 r_i，即一次点击同时由「位次」与「商品质量」驱动，两者在日志里纠缠在一起，无法靠观察点击率本身分开。

去偏的标准做法是逆倾向加权（IPS）：既然位次 m 的查看概率是 p_m，就把该次曝光的点击除以 p_m 再加权平均，得到 r_hat = 点击率 / p_m，从而把「位置」这一混淆变量除掉。③ 用 5 件商品、每件固定展示在一个位次、每件 6000 次曝光做实测：位置 0（查看概率 p=0.90）的 headline_high_exposure 朴素 CTR 0.2268 排第 1，但其真实相关性只有 0.25，是全场最低；位置 5（p=0.24）的 low_exposure_high_quality 真实相关性 0.70（最高），朴素 CTR 仅 0.1653，只排到第 4。IPS 一算，二者立刻换位：low_exposure_high_quality 估计 0.6889 升到第 1，headline_high_exposure 降到 0.2520 垫底——同一份日志，朴素估计与无偏估计给出**相反**的 top1。深位的 tail_hidden（p=0.09）更极端：朴素 0.0503 看似最差，去偏后 0.5593 跃居第 2，相差约 11 倍，说明「看起来没人点」常常只是「没人看得到」。

第三个必做的动作是截断（clipping）：位次很深时 p_m 极小，1/p_m 会爆炸，单次点击就可能污染整个估计。③ 实测一组极小倾向样本（p=0.0002）：单次权重高达 5000，不截断的估计是 1666.67，把权重上限设为 20 后仅 6.6667，两者相差 250 倍。因此 IPS 上线必须同时配权重截断与离线回放校验，不能只加一个裸的 1/p。

关键假设：一、PBM 近似成立，即位置只影响「是否被查看」，不影响「查看后是否点击」；二、p_m 可被合理估计（随机化位次实验，或从已有排序策略推断）；三、截断上限需按业务校准——上限太松等于没截，太紧会把真实的长尾信号也压平。

## ② 母婴出海应用案例

### 场景 A：首页推荐位与长尾辅食（母婴跨境独立站）

**业务问题：** 首页第一屏的位次红利让头部奶粉长期霸榜，日志点击率被「位置」而非「商品力」主导：位置 0 的商品无论是否真好都会被大量点击，模型越训越不敢给长尾曝光，小众辅食与安抚用品起不来。③ 的 headline_high_exposure 正是这个形态——位于位置 0（查看概率 0.90），朴素 CTR 0.2268 排名第 1，但真实相关性只有 0.25（最低）。

**数据要求：** 曝光日志（item、位次 m、查看概率 p_m）、点击事件、商品属性表、历史排序策略版本、用户会话上下文；至少覆盖近 3 个月、单品百次以上曝光。

**预期产出（量化）：** 用 IPS 重排首页召回后，top1 由 headline_high_exposure 变为 low_exposure_high_quality（③ 实测 IPS 估计 0.6889，对照朴素 0.2520）；深位商品 tail_hidden 从朴素第 5（CTR 0.0503）升到 IPS 第 2（0.5593），长尾商品进入第一屏候选。

**业务价值：** 让真实偏好而非位次主导召回，长尾高毛利 SKU 拿到曝光，改善毛利结构与库存周转，降低对头部爆款的流量依赖。

### 场景 B：搜索结果页广告与自然位混排

**业务问题：** 位置 1 的天然高 CTR 掩盖了部分商品的真实质量；若把「位置带来的点击」当作「商品更好」，就会持续放大头部，把深位优质品误判为零点击的失败品。③ 的 tail_hidden（位次 8，查看概率 0.09）朴素 CTR 只有 0.0503，看似最差，去偏后 0.5593 跃居第 2。

**数据要求：** 位次与曝光、点击、query 上下文、商品属性，以及位置倾向 p_m 的估计（随机化位次实验最可靠；无法实验时从排序模型推断并标注不确定性）。

**预期产出（量化）：** 输出深位商品的去偏估计与朴素估计的量级差（③ 中 tail_hidden 两者相差约 11 倍）；对极小倾向样本必须截断——③ 实测不截断单次权重 5000、估计 1666.67，截断到权重 20 后仅 6.6667，相差 250 倍，故凡不截断的估计一律退回人工复核。

**业务价值：** 避免因位置红利误判商品力，减少头部依赖与断货风险，让「深位但高质」的商品获得应有的排序权重。

## ③ 代码模板

```python
"""
位置偏差去偏（Position Bias Debiasing）自洽示例 —— 只用 numpy，不依赖任何项目内模块。

对应卡片 ① 的三个动作（PBM，位置基于模型 Position-Based Model）：
  1) 朴素估计：直接把日志点击率 CTR 当商品质量 —— 它把「被摆在靠前位置」
     误读成「用户真喜欢」，排名被位置红利主导；
  2) IPS（逆倾向加权）：用该次曝光所在位置的查看概率 p_m 反加权，
     r_hat = 点击率 / p_m，去掉位置混淆，还原真实偏好；
  3) 截断（clipping）：位次很深时查看概率极小，1/p 会爆炸，
     必须给权重设上限，否则单次点击就能把估计抬到不可能的量级。
本示例把三步真算一遍：打印朴素排序与 IPS 排序在 top-1 上的翻转，
并用一组极小倾向的样例子证明不截断会得到量级失真的估计。
"""
import numpy as np


def simulate_clicks(rng, r_true, prop, n_imp):
    """PBM 夹具：P(点击) = 被查看概率 p_m x 真实相关性 r_i。"""
    return rng.binomial(n_imp, prop * r_true).astype(float)


def ips_estimate(clicks, prop, n_imp, weight_cap=None):
    """逆倾向加权 CTR = 点击 x (1/p) / 曝光数；weight_cap 给 1/p 设上限（截断）。"""
    w = 1.0 / prop
    if weight_cap is not None:
        w = np.minimum(w, weight_cap)
    return clicks * w / n_imp


def rank_desc(values):
    """按分数降序、并列按下标升序排序（下标输出可复现，无集合顺序依赖）。"""
    return sorted(range(len(values)), key=lambda i: (-float(values[i]), i))


def main():
    rng = np.random.default_rng(42)

    # 位置 0..9 的查看概率（examination propensity）：位次越深越难被看到
    propensities = np.array([0.90, 0.70, 0.55, 0.42, 0.32,
                             0.24, 0.18, 0.13, 0.09, 0.06])

    # (名称, 真实相关性 r_i, 被固定展示的位置)
    items = [
        ('headline_high_exposure', 0.25, 0),
        ('mid_slot', 0.35, 2),
        ('low_exposure_high_quality', 0.70, 5),
        ('steady', 0.45, 3),
        ('tail_hidden', 0.55, 8),
    ]
    names = [it[0] for it in items]
    r_true = np.array([it[1] for it in items], dtype=float)
    pos = np.array([it[2] for it in items])
    prop = propensities[pos]

    n_imp = 6000
    clicks = simulate_clicks(rng, r_true, prop, n_imp)

    naive = clicks / n_imp                    # 朴素：直接拿日志点击率当质量
    ips = ips_estimate(clicks, prop, n_imp)   # IPS：点击率 / 查看概率

    order_naive = rank_desc(naive)
    order_ips = rank_desc(ips)
    top_naive = names[order_naive[0]]
    top_ips = names[order_ips[0]]

    print('每件商品：名 / 位置 / 查看概率 / 点击 / 朴素CTR / IPS估计 / 真实r')
    for i in range(len(names)):
        print('  %-27s pos=%d p=%.2f clicks=%4d naive=%.4f ips=%.4f r=%.2f'
              % (names[i], pos[i], prop[i], int(clicks[i]), naive[i], ips[i], r_true[i]))
    print('朴素排序: %s' % ' > '.join(names[i] for i in order_naive))
    print('IPS 排序: %s' % ' > '.join(names[i] for i in order_ips))
    print('朴素 top1 = %s（CTR %.4f）；IPS top1 = %s（真实 r %.2f）'
          % (top_naive, naive[order_naive[0]], top_ips, r_true[order_ips[0]]))

    # 陷阱 1：位置 1 的天然高 CTR 不等于「商品更好」
    best_true = names[int(np.argmax(r_true))]
    assert r_true[order_naive[0]] < max(r_true), '朴素 top1 不应是真实最好的商品'
    assert top_naive != top_ips, 'IPS 必须翻转朴素排序：位置红利不是质量'
    assert top_ips == best_true, 'IPS top1 应等于真实相关性最高的商品'
    assert order_naive != order_ips, '两个排序整体必须不同'
    assert pos[order_naive[0]] == 0, '朴素 top1 应正是被摆在位置 1 的那件'

    # 陷阱 2：倾向极小时 1/p 爆炸，必须截断
    rare_prop = np.array([0.0002, 0.0005, 0.0010])  # 位次很深的 3 次曝光
    rare_clicks = np.array([1.0, 0.0, 0.0])         # 其中 1 次点击
    raw_est = ips_estimate(rare_clicks, rare_prop, n_imp=3)
    cap = 20.0                                      # 等价于 p 下限 1/20 = 0.05
    clipped_est = ips_estimate(rare_clicks, rare_prop, n_imp=3, weight_cap=cap)
    single_weight = 1.0 / rare_prop[0]
    print('极小倾向样例：不截断估计 %.2f / 截断后 %.4f（单次权重 %.0f）'
          % (raw_est[0], clipped_est[0], single_weight))
    assert single_weight > 1000.0, '极小倾向的单次权重应达数千量级'
    assert raw_est[0] > 100.0 * clipped_est[0], '不截断会量级爆炸'
    assert abs(clipped_est[0] - cap / 3.0) < 1e-9, '截断后单次权重应被压到上限'
    assert np.isfinite(clipped_est).all() and clipped_est[0] < raw_est[0]

    print("[✓] Skill-Position-Bias-Debiasing-Rec 测试通过")


if __name__ == '__main__':
    main()
```

**运行自测：**
```bash
PYTHONPATH=. python3 /tmp/pbdr_demo.py
# 期望末行: [✓] Skill-Position-Bias-Debiasing-Rec 测试通过
```

## ④ 技能关联

**可组合（原有，保留）：**
- [[Skill-CAGED-Debiased-Rec]]
- [[Skill-Causal-Deconfounded-Recommendation]]
- [[Skill-Contextual-Bandits-Rec]]
- [[Skill-NeuralNDCG-Learning-to-Rank]]

**前置 / 延伸（新增）：**
- 前置：[[Skill-Debiased-Recommendation-IPS]]：IPS 去偏的 CTR 反加权基线，本卡的位置查看概率 p_m 正是它的输入
- 延伸：[[Skill-Search-Position-Click-Elasticity]]：估计位次-点击弹性，为 p_m（查看概率）提供业务口径的标定

## ⑤ 商业价值评估

**ROI 算式与口径：**
- 口径前提（示例，需替换为企业真实数据）：某母婴跨境独立站月曝光 300 万次、月 GMV 500 万元，站内转化率 3%、客单价 120 元，头部 5% SKU 占曝光约 65%。
- 算式：年增毛利 ≈ 月曝光 × 去偏后长尾新增曝光份额 Δ × 转化率 × 客单价 × 长尾与头部的毛利率差 × 12。
  取 Δ=8%、毛利率差 15pp：3,000,000 × 8% × 3% × 120 × 0.15 × 12 ≈ **155 万元/年**。
- 敏感口：Δ 是唯一主导项——Δ 取 4% 则约 78 万元/年，取 12% 则约 233 万元/年。

**未验证项：**
- Δ=8% 未在本卡实测：本卡 ③ 只证实了「同一日志下朴素与 IPS 给出相反 top1」与「不截断会量级爆炸」，两者均为合成夹具，**未做线上 A/B**，长尾新增曝光份额属外推。
- 头部曝光占比 65%、转化率 3%、客单价 120 元、长尾毛利率差 15pp 均为示例口径，未核验。
- 位置查看概率 p_m 的真实标定依赖随机化位次实验，本卡未做；无法实验时用排序模型推断会引入额外偏差。
- IPS 上线后的方差（尤其截断上限的选择）对线上指标的影响未评估。

**实施难度：** ⭐⭐⭐☆☆（3/5）—— 需要曝光日志与位置倾向估计，算法本身轻量（纯 numpy 可跑），主要成本在 p_m 标定与离线回放。

**优先级评分：** ⭐⭐⭐⭐☆（4/5）

**评估依据：** 位置偏差是站内推荐与搜索的根本混淆，IPS+截断是该问题的标准基线；本卡 ③ 已实证「位置 1 的天然高 CTR 不等于商品更好」（top1 翻转）与「极小倾向必须截断」（250 倍量级差）两条关键判据，可直接作为去偏上线的必要条件；真实收益待线上 A/B 验证。
