---
title: Live Stream Conversion Predictor — 直播转化率实时预测（GMV预警+切品时机）
doc_type: knowledge
module: 20-AI视频生成
topic: live-stream-conversion-predictor
status: stable
created: 2026-07-17
updated: 2026-12-19
owner: self
source: prod-sync
roadmap_phase: phase1  # 2026-07/08/11 老卡无同族先例，按最保守 phase1 登记（R43）
---

# Skill-Live-Stream-Conversion-Predictor

## ① 算法原理

直播中实时分析弹幕情绪、在线人数趋势、点击加购率，每30秒输出当前时段GMV预测和转化率预警。若预测转化率低于阈值，自动触发建议（切换展示产品/发放优惠券/调整讲解节奏）。

## ② 母婴出海应用案例

**场景：TikTok Shop 美区母婴自播间的转化塌陷预警**

- **业务问题**：婴儿湿巾组合 + 辅食配件专场，2 小时场平均在线 2,635（区间 1,941-3,378）、进场 36,684 人次，主推品时段桶均转化率 2.10%；第 30 分钟助理按排品表切到边缘品（奶嘴）后转化率塌到 1.01%，主播照稿讲完才发现，整段空转 12 分钟。
- **数据要求**：TikTok Shop 直播罗盘（在线人数、商品点击、成交单数，30 秒粒度）+ Shopify Webhook 加购事件 + 弹幕文本情绪分（-1~1）+ 当日排品表（当前讲解 SKU 与切换时刻）。换手率按 5.8%/30 秒折算每桶可成交人数（约 153 人），避免用在线人数直接乘转化率而高估两个数量级。
- **执行方案**：EWMA 转化率连续 3 桶低于 1.8% 即告警；按缺口选动作——加购率相对基线跌破 0.8 → 切回主推品（uplift 0.55），情绪分跌破基线 0.7 → 改讲解节奏（0.12），两者正常 → 发 5 分钟限时券（0.25）。干预作用窗口 10 桶（5 分钟）。
- **量化产出**：③ 的示例场塌陷段首桶（第 61 桶，开播 30.5 分钟）落入告警窗口，EWMA 预测 1.06%，动作选 `switch_product`，单场挽回 $231；自然成交 730 单、整场 GMV $20,671，告警时刻的跑速投影 $18,534（偏差 10.4%，即直播中段可对运营报的落袋预期）。
- **业务价值**：每场 1.5-2.5 次同类塌陷 × 每月 8-12 场自播 → 年化挽回 GMV 24-59 万元，按 22% 毛利率折算净利润贡献 5-13 万元。

**三轨验证**
- **成本验证**：罗盘与 Webhook 均为现成数据源，只需一个 30 秒轮询作业 + 内存滑窗，云函数加表格存储月均 300-800 元，无需自建模型服务。
- **合规验证**：只消费聚合行为指标，不落买家个人识别信息；自动发券需在直播间明示使用门槛与有效期，符合 FTC 广告披露与 TikTok Shop 促销规则，虚拟主播场次另需 AI 标识。
- **风险验证**：阈值不分品类会误报——高客单推车场自然转化率本就低于 1.8%，须按每场自身前 20 桶基线校准；频繁发券会把用户训练成"等券才下单"，需限制单场干预次数并跟踪券后毛利。

## ③ 代码模板

```python
import math
import random

BUCKET_SECONDS = 30                 # ①：每 30 秒滚动一次
HORIZON_BUCKETS = 240               # 2 小时母婴自播场
CHURN_RATE = 0.058                  # 每 30 秒进出场换手率，决定该桶可成交人数
ALERT_CVR = 0.018                   # 转化率预警线（主推品时段基线约 2.1%）
ALERT_BUCKETS = 3                   # 连续 3 桶破线才告警，过滤弹幕噪声
EWMA_ALPHA = 0.35                   # 转化率平滑系数
AOV_USD = 28.0                      # 湿巾组合 / 辅食配件客单
CART_BASE = 0.065                   # 点击加购率基线
SENTIMENT_BASE = 0.45               # 弹幕情绪分基线
ACTION_LAST_BUCKETS = 10            # 一次干预的影响窗口（5 分钟）
UPLIFT = {"coupon": 0.25, "switch_product": 0.55, "adjust_script": 0.12}
SLUMP = (60, 84)                    # 助理切到边缘品（奶嘴）的时段，本卡要抓的塌陷


def gen_stream(seed=20261219):
    """直播罗盘 + 独立站埋点归并：在线人数、进场人数、加购率、弹幕情绪、成交单数。"""
    rnd = random.Random(seed)
    buckets = []
    viewers = 2000.0
    for b in range(HORIZON_BUCKETS):
        shape = 0.85 + 0.30 * math.sin(math.pi * b / HORIZON_BUCKETS)   # 全场人气缓坡
        viewers += rnd.uniform(-160, 160) - 0.12 * (viewers - 2600 * shape)
        viewers = max(600.0, viewers)
        entering = max(1, round(viewers * CHURN_RATE))
        slump = SLUMP[0] <= b < SLUMP[1]
        cart = max(0.002, rnd.gauss(CART_BASE * (0.55 if slump else 1.0), 0.006))
        sentiment = max(-1.0, min(1.0, rnd.gauss(SENTIMENT_BASE - (0.24 if slump else 0.0), 0.07)))
        cvr_true = 0.021 * (cart / CART_BASE) * (0.7 + 0.65 * max(sentiment, 0.0))
        orders = max(0, int(round(entering * cvr_true * rnd.uniform(0.9, 1.1))))
        buckets.append({"bucket": b, "viewers": round(viewers, 1), "entering": entering,
                        "cart_rate": round(cart, 4), "sentiment": round(sentiment, 3),
                        "orders": orders, "cvr": round(orders / entering, 5)})
    return buckets


def choose_action(recent):
    """按最近窗口的特征缺口选动作：加购塌→切回主推品，情绪塌→改讲解节奏，都正常→发券。"""
    cart = sum(r["cart_rate"] for r in recent) / len(recent)
    senti = sum(r["sentiment"] for r in recent) / len(recent)
    if cart / CART_BASE < 0.8:
        return "switch_product"
    if senti / SENTIMENT_BASE < 0.7:
        return "adjust_script"
    return "coupon"


def predict_and_alert(buckets, upto):
    """EWMA 转化率预测；连续 ALERT_BUCKETS 桶低于预警线即触发，返回首个告警桶。"""
    ewma = buckets[0]["cvr"]
    low_run = 0
    for b in range(upto):
        ewma = EWMA_ALPHA * buckets[b]["cvr"] + (1 - EWMA_ALPHA) * ewma
        low_run = low_run + 1 if ewma < ALERT_CVR else 0
        if low_run >= ALERT_BUCKETS:
            return b - ALERT_BUCKETS + 1, ewma, choose_action(buckets[b - ALERT_BUCKETS + 1:b + 1])
    return None, ewma, None


def gmv_usd(buckets):
    return sum(r["orders"] * AOV_USD for r in buckets)


def forecast_session(buckets, at):
    """截至 at 的桶均跑速投影全场 GMV（① 的 GMV 预警输出）。"""
    done = buckets[:at + 1]
    return gmv_usd(done) * HORIZON_BUCKETS / len(done)


def intervene(buckets, at, action):
    """干预只作用在影响窗口内，返回相对不干预挽回的金额。"""
    end = min(HORIZON_BUCKETS, at + ACTION_LAST_BUCKETS)
    recovered = sum(r["orders"] * UPLIFT[action] for r in buckets[at:end]) * AOV_USD
    return recovered, end - at


def main() -> None:
    buckets = gen_stream()
    alert_bucket, cvr_pred, action = predict_and_alert(buckets, 120)
    assert alert_bucket is not None, "预警未触发"
    assert SLUMP[0] - 2 <= alert_bucket <= SLUMP[1], alert_bucket
    assert cvr_pred < ALERT_CVR
    assert action in UPLIFT
    recovered_usd, applied = intervene(buckets, alert_bucket, action)
    assert 150 <= recovered_usd <= 600, recovered_usd
    base_forecast = forecast_session(buckets, alert_bucket)
    actual = gmv_usd(buckets) + recovered_usd
    assert abs(base_forecast / actual - 1) < 0.35, (base_forecast, actual)
    print({"alert_bucket": alert_bucket, "cvr_pred": round(cvr_pred, 4), "action": action,
           "applied_buckets": applied, "recovered_usd": round(recovered_usd, 0),
           "session_gmv_usd": round(actual, 0), "gmv_forecast_usd": round(base_forecast, 0),
           "session_orders": sum(r["orders"] for r in buckets)})
    print("[✓] Skill-Live-Stream-Conversion-Predictor 测试通过")


if __name__ == "__main__":
    main()
```

## ④ 技能关联

- [[Skill-Live-Commerce-Stream-Algorithm]] — 前置：平台实时排名决定在线人数走势，是本卡预测输入
- [[Skill-Video-Sentiment-Analysis-VOC]] — 前置：弹幕/评论情感分是本卡情绪特征的来源

## ⑤ 商业价值评估

- **ROI**：③ 示例场单次塌陷挽回 $231；按每场 1.5-2.5 次塌陷、每月 8-12 场自播外推，年化挽回 GMV 24-59 万元（$33.3k-$83.2k × 7.1），按 22% 毛利率折算净利润贡献 5-13 万元，对应对账口径为场次 GMV 与告警次数的月度回归。
- **实施难度**：⭐⭐⭐☆☆（数据源现成，工作量在 30 秒轮询链路、阈值按品类基线校准，以及和排品/发券流程打通）
- **优先级**：高 —— 依据：大促场次密度直接放大收益，且预警只读现成罗盘指标，2 周内可上线并即时可核对（每场告警数 × 单场挽回额）。
