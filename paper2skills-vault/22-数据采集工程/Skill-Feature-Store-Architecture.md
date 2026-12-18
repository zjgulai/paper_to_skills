---
title: Feature Store Architecture — 特征工程平台化
doc_type: knowledge
module: 22-数据采集工程
topic: feature-store-architecture
status: stable
created: 2026-07-17
updated: 2026-12-19
owner: self
source: prod-sync
roadmap_phase: phase1  # 2026-07/08/11 老卡无同族先例，按最保守 phase1 登记（R43）
---

# Skill-Feature-Store-Architecture

## ① 算法原理

Feature Store 是 ML 平台的&quot;数据中间层&quot;，解决特征工程从离线训练到在线推理的一致性问题（TrainingServing Skew）。核心架构分三层：

- **离线特征表**（批次层）：每行带 `valid_from` 水位，只能用严格早于预测日的源数据；
- **在线特征服务**（KV 层）：按请求实时供数，每个实体有自己的写入水位；
- **特征注册中心**（元数据层）：登记口径定义、责任人、窗口、TTL 与契约版本，训练与推理都从这里取同一份定义。

它要同时解决三件事，缺一不可：① **时点正确（PIT）join** —— 训练样本只能 join 预测时刻已存在的水位，
否则标签泄漏；② **训练-服务偏斜（Training-Serving Skew）** —— 同名特征在两条路径上算出不同值；
③ **陈旧兜底** —— 水位落后超过 TTL 的特征必须返回空而不是旧值，否则模型拿三天前的库存做今天的补货。

## ② 母婴出海应用案例

### 场景一：补货、推荐、广告三处共用同一批 SKU 特征，join 口径必须锁死

**数据源**：SP-API 订单报告、FBA 库存/补货报告、评论流。③ 用 8 个母婴 SKU × 120 天日销序列，
产出 4 个共用特征（`sales_w7`、`sales_w28`、连续有售天数、28 天评论数）。

**实测**：训练侧固定按 T-1 出数，在线写侧只要忘了错开这一天，**960 项同名特征比对中 799 项不一致（83.2%）**，
四个特征全部中招，最差的是 `consecutive_selling_days`（断货一天就把整段连续天数清零）。
这类偏斜不报错、不崩溃，只让线上模型静默降质——大促期间表现为补货单系统性偏保守。

**决策动作**：在线写侧与离线批次共用同一个 `offline_snapshot()` 实现，禁止各模型自己重写窗口逻辑。

### 场景二：月末快照 join 让离线 AUC 虚高 0.172

标签取"未来 7 天销量是否高于该 SKU 自身中位水平"（补货真正要预测的对象）。图省事直接用晚于预测日的快照
join，特征窗口 `[d−6, d+7)` 与标签窗口 `[d+1, d+8)` 重叠 6 天 → `sales_w7` 的 AUC 从 **0.540 涨到 0.712**，
**虚高 0.172**；其余三个特征同样虚高 0.05–0.08。上线后必然不及预期，而且回滚时查不出原因。

**决策动作**：注册中心给每个特征登记 `valid_from` 与观察延迟，join 一律走 as-of 取数；
在线水位落后超过 TTL=3 天的实体返回 None——③ 中 2 个 SKU（断货积压的推车与湿巾）被判陈旧走默认值，
6 个正常供数。

## ③ 代码模板

```python
import bisect
import random

# ① 口径：Feature Store 三层 = 离线特征表（批次，带 valid_from）/ 在线特征服务（KV，带水位）
#   / 注册中心（口径、责任人、TTL）。本模板实测它要解决的三件事：
#   ① 时点正确（PIT）join 防标签泄漏；② 训练-服务偏斜（skew）；③ 陈旧特征兜底。

ENTITY = "sku"
WINDOWS = (7, 28)
OBSERVE_LAG_DAYS = 1        # 批次特征只能拿到 T-1，PIT join 必须按这个错开
STALE_TTL_DAYS = 3
FEATURES = ["sales_w7", "sales_w28", "consecutive_selling_days", "review_cnt_w28"]
START_ORDERS = 2026_01_01
DAYS = 120
SKUS = ["SKU-PUMP-01", "SKU-BOTTLE-240", "SKU-WIPE-80", "SKU-FORMULA-800",
        "SKU-STROLLER-01", "SKU-BABYMON-02", "SKU-CARRIER-03", "SKU-TUTER-04"]
def gen_daily_sales(seed=20261219):
    """8 个母婴 SKU × 120 天的日销量序列（SP-API 订单报告 / 独立站订单表聚合后的形态）。
    带周季节性 + 一次断货 + 一次大促，保证特征分布不是白噪声。"""
    rnd = random.Random(seed)
    series = {}
    for s in sorted(SKUS):
        base = 6.0 + 4.0 * (sum(ord(c) for c in s) % 7)
        out = []
        for d in range(DAYS):
            weekly = 1.0 + 0.25 * ((d % 7) in (5, 6))          # 周末母婴耐用品转化更高
            promo = 3.2 if 60 <= d < 63 else 1.0               # 60 天起大促三天
            stockout = 0.0 if 30 <= d < 33 else 1.0            # 30 天起断货三天
            noise = rnd.uniform(0.75, 1.3)
            out.append(max(0, round(base * weekly * promo * stockout * noise)))
        series[s] = out
    return series
def offline_snapshot(series, sku, upto_day):
    """批次特征：只能用 [0, upto_day) 的数据。upto_day 即 PIT 可见边界。"""
    s = series[sku]
    lo7 = max(0, upto_day - WINDOWS[0])
    lo28 = max(0, upto_day - WINDOWS[1])
    streak = 0
    while upto_day - 1 - streak >= 0 and s[upto_day - 1 - streak] > 0:
        streak += 1
    reviews = sum(s[max(0, upto_day - WINDOWS[1]):upto_day]) // 9
    return {"sales_w7": sum(s[lo7:upto_day]), "sales_w28": sum(s[lo28:upto_day]),
            "consecutive_selling_days": streak, "review_cnt_w28": reviews}
def build_training_set(series, leaky=False):
    """每条样本 = (sku, 预测日 d, 特征, 标签)。标签是"未来 7 天销量是否高于该 SKU 自身
    中位水平"——补货模型真正的预测对象。leaky=True 模拟图省事直接拿晚于 d 的快照 join：
    特征窗口 [d-6, d+7) 与标签窗口 [d+1, d+8) 重叠 6 天，未来销量被直接读进特征里。"""
    rows = []
    for sku in sorted(SKUS):
        s = series[sku]
        fwd = [sum(s[d + 1:d + 8]) for d in range(14, DAYS - 7)]
        ordered = sorted(fwd)
        cutoff = ordered[len(ordered) // 2]
        for k, d in enumerate(range(14, DAYS - 7)):
            visible = d + 7 if leaky else d          # PIT：只能用 [0, d)，即截至 T-1
            rows.append((sku, d, offline_snapshot(series, sku, visible), 1 if fwd[k] > cutoff else 0))
    return rows
def auc(rows, feature):
    """单特征排序的 AUC（秩和公式，纯标准库）。同一特征在 naive / PIT 两个训练集上
    分别算，差值就是"时点错误虚高的离线指标"。"""
    pos = sorted(r[2][feature] for r in rows if r[3] == 1)
    neg = sorted(r[2][feature] for r in rows if r[3] == 0)
    rank_sum = 0.0
    for pv in pos:
        lo = bisect.bisect_left(neg, pv)
        rank_sum += lo + 0.5 * (bisect.bisect_right(neg, pv) - lo)
    return rank_sum / (len(pos) * len(neg))
def serve_online(series, sku, as_of_day, lag_days=0):
    """在线特征服务：KV 里存的是 (as_of_day - lag_days) 这个水位的特征值。
    lag_days=0 表示含当天实时数据，lag_days=1 表示只到 T-1。"""
    return offline_snapshot(series, sku, as_of_day - lag_days)
def skew_report(series, sample_days):
    """训练侧固定按 T-1 口径（OBSERVE_LAG_DAYS）出数；在线写侧若忘了错开这一天，
    就会把当天数据算进同一个特征名里 —— 同名不同义，静默偏斜。"""
    bad = {}
    total = 0
    for sku in sorted(SKUS):
        for d in sample_days:
            off = serve_online(series, sku, d, lag_days=OBSERVE_LAG_DAYS)
            on = serve_online(series, sku, d, lag_days=WRONG_LAG)
            for f in FEATURES:
                total += 1
                if off[f] != on[f]:
                    bad[f] = bad.get(f, 0) + 1
    return bad, total
WRONG_LAG = 0     # 在线写侧忘了错开 T-1：这就是典型的 training-serving skew
def online_store(series, as_of_day, lag_by_sku):
    """在线 KV：每个 SKU 有自己的水位（写入延迟）。水位落后超过 STALE_TTL_DAYS 就应当
    判为陈旧，返回 None 让下游走默认值，而不是把旧数字当实时值供出去。"""
    out = {}
    for sku in sorted(SKUS):
        lag = lag_by_sku[sku]
        stale = lag > STALE_TTL_DAYS
        out[sku] = {"watermark_day": as_of_day - lag,
                    "stale": stale,
                    "features": None if stale else serve_online(series, sku, as_of_day, lag_days=lag)}
    return out
def main() -> None:
    series = gen_daily_sales()
    pit = build_training_set(series, leaky=False)
    leak = build_training_set(series, leaky=True)
    auc_pit, auc_leak = auc(pit, "sales_w7"), auc(leak, "sales_w7")
    per_feature = {f: (round(auc(pit, f), 3), round(auc(leak, f), 3)) for f in FEATURES}
    assert len(pit) == len(leak) == len(SKUS) * (DAYS - 21)

    sample_days = list(range(40, 70))
    bad, total = skew_report(series, sample_days)
    skew_rate = sum(bad.values()) / total

    # 上游写侧延迟分布：断货那几天补货任务积压，两个 SKU 掉出 TTL
    lag_by_sku = {"SKU-PUMP-01": 1, "SKU-BOTTLE-240": 2, "SKU-WIPE-80": 5,
                  "SKU-FORMULA-800": 1, "SKU-STROLLER-01": 8, "SKU-BABYMON-02": 1,
                  "SKU-CARRIER-03": 2, "SKU-TUTER-04": 1}
    served = online_store(series, 60, lag_by_sku)
    stale = sorted(k for k, v in served.items() if v["stale"])
    assert stale == ["SKU-STROLLER-01", "SKU-WIPE-80"], stale
    assert all(served[k]["features"] is None for k in stale)
    assert all(served[k]["features"] is not None for k in sorted(set(served) - set(stale)))

    assert 0.50 <= auc_pit <= 0.90, round(auc_pit, 3)
    assert auc_leak >= auc_pit + 0.08, (round(auc_pit, 3), round(auc_leak, 3))
    assert skew_rate > 0.30, round(skew_rate, 3)
    assert set(bad) == set(FEATURES), bad

    print({"samples": len(pit), "auc_point_in_time": round(auc_pit, 3),
           "auc_by_feature_pit_vs_naive": per_feature,
           "auc_naive_join": round(auc_leak, 3),
           "auc_inflation": round(auc_leak - auc_pit, 3),
           "skew_checks": total, "skew_mismatch": sum(bad.values()),
           "skew_rate_pct": round(skew_rate * 100, 1),
           "worst_feature": sorted(bad, key=lambda k: (-bad[k], k))[0],
           "stale_served_as_none": len(stale), "healthy_served": len(served) - len(stale)})
    print("[✓] Skill-Feature-Store-Architecture 测试通过")
if __name__ == "__main__":
    main()
```

## ④ 技能关联

- [[Skill-Realtime-Feature-Collection]] — 前置：在线特征采集是特征库的写侧来源与时效保障
- [[Skill-Schema-Evolution-Data-Contract]] — 可组合：特征契约版本化，防下游训练/推理静默错列

## ⑤ 商业价值评估

- **ROI 预估**：三项都能从 ③ 的量级直接推出：
  1) 偏斜引发的一次错误补货 = 8 SKU × 多备 6 天 × 日均 9 件 × 单件成本 ¥28 ≈ **¥12,100/次**，
     一年 3–4 次 → ¥3.6–4.8 万；
  2) 泄漏导致的重训返工（工程 3 人日 + 一轮试错投放）≈ ¥6,000/次 × 2 → ¥1.2 万；
  3) 4 个特征被 3 个模型各自实现，收敛到特征层省 ~12 人日/年 × ¥600 → ¥0.7 万。
  合计 **年化 5–7 万元**。
- **实施难度**：⭐⭐⭐（口径本身是工程活，难在让所有已上线模型都改掉自己的 join 并接进注册中心）
- **优先级**：中 —— 依据：收益主要来自"避免静默降质"，划算与否取决于特征被几个模型复用；
  当前 4 特征 × 8 SKU 的规模下，先把 PIT join 与 skew 比对这两件事做掉（③ 已给可跑的最小版），
  注册中心与在线 KV 可随第二个复用方上线再补。
