---
title: 价格爬取防御 — 用「请求节奏」而非 UA 抓住伪装爬虫
doc_type: knowledge
module: 17-价格优化
topic: price-scraping-defense
status: stable
created: 2026-07-17
updated: 2026-10-04
owner: self
source: human+ai
roadmap_phase: phase3
expert_seats:
  - AGT-026
expert_seats_source: "biz_map.role_fallback_agt（Round 39 派生：role_basis=confirmed 且 role_node 非 UNMAPPED；显式 expert_seats 优先，本批不覆盖）"
---

# Skill Card: 价格爬取防御 — 用「请求节奏」而非 UA 抓住伪装爬虫

> **依据**：电商反爬与价格情报对抗的通行工程实践（UA/频率异常检测、蜜罐价、价格抖动），非单篇论文萃取；阈值与权重为本卡工程取值，须按自身流量重新标定。
> **桥梁**: 17-价格优化 ↔ CO-04 定价与促销 ↔ IO-01 市场情报 | **类型**: 业务规则型（非论文萃取）
> **反直觉来源**：一个把 UA 伪造成真浏览器、又把频率压到 5 次/分（比真实用户还慢）的爬虫，靠 UA 或频率都判不出来；真正暴露它的是请求间隔的规律性——间隔变异系数 CV=0.008，综合评分 65 分过线判 BOT。
> ③ 实测：4 类访客判定 = 伪装低频爬虫→BOT、UA裸奔爬虫→BOT、正常浏览用户→HUMAN、大促抢购真人→HUMAN；跟价检测 跟价型相关系数 +1.000 / 独立型 +0.139。

## ① 算法原理

三层防御必须**按顺序**执行：先判访客身份，再决定给他看什么价，最后才是真实价的抖动——顺序颠倒（先抖动再判身份）会让爬虫拿到已经污染过的价格序列，防御失效。

**第一层：爬虫流量检测。** 对每个会话算五个行为特征——UA 是否含自动化特征、请求频率、请求间隔变异系数 CV、有无来源页、会话深度——加权求和，≥60 分判 BOT。权重为 `ua_headless 35 / interval_regular 45 / freq_high 20 / no_referer 10 / shallow_session 10`，**其中 `interval_regular` 最重**：机器爬虫的请求间隔近乎等距（CV<0.05），而真人即便在大促抢购时冲到 85 次/分，其间隔 CV 仍有 0.42（人不会等距刷新）。易错口径有三：① 只按 UA 判 → 「伪装低频爬虫」被漏成 HUMAN（实测 UA 朴素检测器判 HUMAN，完整检测器判 BOT）；② 只按频率判 → 高频真人被误杀；③ 阈值定太低（如 40 分）会把大促抢购真人（20 分）卷进来，定太高又会漏掉贴线的伪装爬虫（65 分）——60 是能把 65 分与 20 分分开的取值。

**第二层：展示价格混淆。** 只对判为 BOT 的会话返回虚高价（×1.08），真人返回真实价。实测真实价 $89.99 时 BOT 看到 $97.19、真人看到 $89.99。硬口径：混淆价只能改「对爬虫可见的展示价」，绝不能进成交与结算链路，否则会真实成交在错价上，属资损级事故。

**第三层：±0.5% 随机微浮动。** 真实价在基准 ±0.5% 内逐日抖动（$89.99 基准，单日落在 $89.58~$90.42，30 天实际极差 0.933%），让跟价算法拿到的是一串噪声而非稳定锚点。两条口径：必须用真随机源（本卡 `default_rng(42)`），且抖动不能退化成常量（断言极差 ≥0.01），否则跟价算法很快学会；抖动幅度还须小于平台价格一致性与多市场合规容忍带。

**竞品跟价检测**（判断「谁在跟谁」）：用我方日涨跌与竞品**次日**涨跌的滞后 1 期相关系数判定。这里有一个已被实测证伪的弱判据——同向跟随比例：跟价型竞品 1.000，但完全独立定价的竞品也有 0.600（高于 0.5 随机基准，因为交替涨跌序列把基准率抬高了），若把阈值定在 0.5 就会误判；相关系数分得干净（跟价型 +1.000 vs 独立型 +0.139），所以**判定要用相关系数，同向比例只作辅助**。

## ② 母婴出海应用案例

### 场景 A：吸奶器竞品爬虫跟价防御

**业务问题**：某吸奶器在 Amazon 挂 $89.99，竞品爬虫每 5 分钟抓一次价，我方一降价它 10 分钟内跟平，旺季前陷入价格战螺旋，明明可以守 $89.99 却被压到 $84 附近。

**数据要求**：Web 访问日志（UA、请求时间戳、来源页、会话页数）、商品价目表（真实价与盈亏平衡价）、竞品日价历史。

**预期产出（量化）**：① 每会话 BOT/HUMAN 判定——实测四类访客为 伪装低频爬虫 BOT（65 分）、UA裸奔爬虫 BOT（120 分）、正常浏览用户 HUMAN（0 分）、大促抢购真人 HUMAN（20 分）；② BOT 侧返回混淆价 $97.19，真人返回真实价 $89.99；③ 真实价按 ±0.5% 逐日抖动，实测区间 $89.58~$90.42、30 天极差 0.933%。

**业务价值**：跟价算法失去稳定锚点，把「秒级跟平」变成「跟不上」；同时不误伤大促抢购的真人流量（本卡夹具里 85 次/分的高频真人未被拦）。

### 场景 B：竞品跟价强度体检

**业务问题**：不确定到底是谁在跟谁——是我方被跟价，还是我方在追竞品？直接上防御可能白花钱。

**数据要求**：我方近 12 天日价差序列 + 每个主要竞品的日价差序列。

**预期产出（量化）**：滞后 1 期相关系数。跟价型竞品实测 +1.000（同向比例 1.000），独立定价竞品仅 +0.139（但同向比例被抬到 0.600）——即用错判据会把独立竞品也标成「在跟价」。若相关系数 ≥0.8 判为被跟价，再决定是否上三层防御。

**业务价值**：把「对手在跟价」从直觉变成可回读的数字；本场景实测说明判据本身也会出错，避免误把独立竞品当敌手而徒增成本。

## ③ 代码模板

```python
"""
Skill-Price-Scraping-Defense — 价格爬取三层防御 + 竞品跟价检测（业务规则型，非论文萃取）

依赖：仅 numpy（确定性：default_rng(42)，无 hash(str)）
三层：① 爬虫流量检测 → ② 展示价格混淆 → ③ ±0.5% 随机微浮动
附带：竞品跟价检测（滞后 1 期相关系数；同向跟随比例作弱判据反例）
"""

import numpy as np

# ---------------- ① 爬虫流量检测 ----------------
# 关键：判据是「请求节奏的规律性」，不是请求频率
BOT_THRESHOLD = 60
WEIGHTS = {
    "ua_headless": 35,        # UA 含 headless / selenium / phantom 等自动化特征
    "interval_regular": 45,   # 请求间隔变异系数 CV < 0.05（机器节奏）
    "freq_high": 20,          # 频率 > 60 次/分
    "no_referer": 10,         # 会话无来源页
    "shallow_session": 10,    # 会话深度 <= 1（只翻商品页）
}


def bot_score(v):
    s = 0
    if not v["ua_looks_human"]:
        s += WEIGHTS["ua_headless"]
    if v["interval_cv"] < 0.05:
        s += WEIGHTS["interval_regular"]
    if v["req_per_min"] > 60:
        s += WEIGHTS["freq_high"]
    if not v["has_referer"]:
        s += WEIGHTS["no_referer"]
    if v["session_depth"] <= 1:
        s += WEIGHTS["shallow_session"]
    return s


def classify(v):
    return "BOT" if bot_score(v) >= BOT_THRESHOLD else "HUMAN"


def ua_only_classify(v):
    """只看 UA 的朴素检测器（对照组）"""
    return "HUMAN" if v["ua_looks_human"] else "BOT"


VISITORS = {
    "伪装低频爬虫": {"ua_looks_human": True,  "req_per_min": 5.0,   "interval_cv": 0.008,
                "has_referer": False, "session_depth": 1},
    "正常浏览用户": {"ua_looks_human": True,  "req_per_min": 6.0,   "interval_cv": 0.65,
                "has_referer": True,  "session_depth": 9},
    "大促抢购真人": {"ua_looks_human": True,  "req_per_min": 85.0,  "interval_cv": 0.42,
                "has_referer": True,  "session_depth": 12},
    "UA裸奔爬虫":  {"ua_looks_human": False, "req_per_min": 120.0, "interval_cv": 0.020,
                "has_referer": False, "session_depth": 1},
}


# ---------------- ② 展示价格混淆 ----------------
def price_for_visitor(v, real_price, decoy_mult=1.08):
    """对 BOT 展示虚高价（decoy），对真人展示真实价"""
    return round(real_price * decoy_mult, 2) if classify(v) == "BOT" else real_price


# ---------------- ③ ±0.5% 随机微浮动 ----------------
def micro_fluctuate(base_price, n=30, seed=42, band=0.005):
    rng = np.random.default_rng(seed)
    offsets = rng.uniform(-band, band, size=n)
    prices = np.round(base_price * (1.0 + offsets), 2)
    return offsets, prices


# ---------------- 竞品跟价检测 ----------------
def follow_ratio(our_delta, comp_delta):
    """滞后 1 期同向跟随比例（弱判据，见下方反例）"""
    a = np.sign(our_delta[:-1])
    b = np.sign(comp_delta[1:])
    moved = a != 0
    return float(np.mean(a[moved] == b[moved]))


def follow_corr(our_delta, comp_delta):
    """滞后 1 期皮尔逊相关系数（强判据）"""
    return float(np.corrcoef(our_delta[:-1], comp_delta[1:])[0, 1])


def main():
    print("=" * 64)
    print("Skill-Price-Scraping-Defense — 三层防御 + 跟价检测演示")
    print("=" * 64)

    # ---- ① 检测 ----
    print("\n[① 爬虫流量检测]  阈值 = %d 分" % BOT_THRESHOLD)
    print("%-12s %6s %8s %8s %8s" % ("访客", "频率", "间隔CV", "UA朴素", "综合判定"))
    results = {}
    for name, v in VISITORS.items():
        verdict = classify(v)
        results[name] = verdict
        print("%-12s %6.1f %8.3f %8s %8s" %
              (name, v["req_per_min"], v["interval_cv"],
               ua_only_classify(v), verdict))

    # ---- ② 混淆 ----
    real = 89.99
    print("\n[② 展示价格混淆]  真实价 $%.2f" % real)
    for name, v in VISITORS.items():
        seen = price_for_visitor(v, real)
        print("  %-12s 看到 $%-8.2f" % (name, seen))

    # ---- ③ 微浮动 ----
    base = 89.99
    offsets, prices = micro_fluctuate(base)
    spread_pct = (prices.max() - prices.min()) / base * 100
    print("\n[③ ±0.5%% 随机微浮动]  基准 $%.2f  样本 %d 天" % (base, len(prices)))
    print("  浮动区间 $%.2f ~ $%.2f  实际极差 %.3f%%" %
          (prices.min(), prices.max(), spread_pct))
    print("  前 8 日价格: %s" % " ".join("%.2f" % p for p in prices[:8]))

    # ---- 跟价检测 ----
    our = np.array([1.2, -0.8, 0.5, 0.0, -1.1, 0.9, 0.4, -0.6, 1.5, -0.3, 0.7, -0.9])
    follower = np.array([0.0] + list(our[:-1]))               # 完美滞后跟价
    independent = np.array([0.4, -1.1, 0.6, -0.3, 1.0, -0.5,
                            -0.2, 0.7, -1.3, 0.4, -0.6, 0.8])  # 独立定价
    fs = follow_ratio(our, follower)
    iscore = follow_ratio(our, independent)
    fc = follow_corr(our, follower)
    ic = follow_corr(our, independent)
    print("\n[跟价检测]  滞后 1 期")
    print("  跟价型竞品: 同向比例 %.3f | 相关系数 %+.3f" % (fs, fc))
    print("  独立型竞品: 同向比例 %.3f | 相关系数 %+.3f" % (iscore, ic))
    print("  结论: %s" % ("检测到被跟价" if fc >= 0.8 else "未检测到跟价"))

    # ================= 断言 =================
    # 1) 行为特征明显异常的访客必须判 BOT（低频但节奏机械 + UA 裸奔）
    assert results["伪装低频爬虫"] == "BOT", "节奏机械的低频爬虫必须判 BOT"
    assert results["UA裸奔爬虫"] == "BOT", "UA 裸奔爬虫必须判 BOT"
    # 2) 正常访客不许被误判（含大促高频真人：频率高但节奏不规律）
    assert results["正常浏览用户"] == "HUMAN", "正常用户不得误判为 BOT"
    assert results["大促抢购真人"] == "HUMAN", "抢购高频真人不得误判为 BOT"
    # 2b) 反直觉：只看 UA 的朴素检测器会漏掉伪装爬虫
    assert ua_only_classify(VISITORS["伪装低频爬虫"]) == "HUMAN", "对照组必须漏判"
    assert classify(VISITORS["伪装低频爬虫"]) == "BOT", "完整检测器必须抓住它"
    # 3) 混淆价：BOT 与真人看到的价必须不同；真人看到的必须等于真实价
    assert price_for_visitor(VISITORS["UA裸奔爬虫"], real) != real, "BOT 必须看到混淆价"
    assert price_for_visitor(VISITORS["正常浏览用户"], real) == real, "真人必须看到真实价"
    # 4) ±0.5% 浮动必须落在区间内，且不能退化成常量（否则等于没浮动）
    assert np.all(np.abs(offsets) <= 0.005), "微浮动必须落在 ±0.5% 内"
    assert prices.min() >= round(base * 0.995, 2) - 0.01, "下界越界"
    assert prices.max() <= round(base * 1.005, 2) + 0.01, "上界越界"
    assert prices.max() - prices.min() >= 0.01, "浮动退化成常量等于没浮动"
    # 5) 跟价检测：同向比例基准率高（独立型 0.600 > 0.5 随机基准），相关系数才分得开
    assert fs >= 0.8, "跟价型竞品必须被判为跟价"
    assert iscore > 0.5, "同向比例在交替涨跌序列上高于 0.5 随机基准（弱判据反例）"
    assert fc >= 0.8, "跟价型竞品的滞后相关系数必须高"
    assert ic <= 0.3, "独立定价竞品不得被相关系数误判为跟价"

    print("\n[✓] Skill-Price-Scraping-Defense 测试通过")


if __name__ == "__main__":
    main()
```

## ④ 技能关联

- **前置（prerequisite）**：[[Skill-Competitive-Price-Monitoring]]（本卡第一层依赖它提供的实时竞品价与抓取节奏基线，检测不到爬虫时防御无从下手）
- **前置（prerequisite）**：[[Skill-Price-Signal-Collection]]（采集侧基础设施：判断哪些流量属于采集器，与本卡的爬虫检测互为攻防两面）
- **延伸（extends）**：[[Skill-Real-Time-Competitive-Repricing]]（下游：先防御住爬虫，自身重定价才拿得到干净的价格锚点，不会被对手秒速镜像）
- **可组合（combinable）**：[[Skill-Mixed-Strategy-Pricing-Unpredictability]]（同一目标——用不可预测性打乱跟价算法；本卡用 ±0.5% 微抖动，它用混合策略，可叠加）

## ⑤ 商业价值评估

- **ROI 预估**：
  - 口径：单 SKU 月销 3,000 件、客单 $89.99、毛利率 30%；价格战螺旋一年平均多让价 3% → 年让利 = 3000 × 12 × 89.99 × 0.03 ≈ $97,200（≈ ¥70 万）；防御落地后按 **假设**回收 30%~50% → 年化 ¥21 万~35 万。
  - 兑现条件：检索/检测准确率在生产流量上够高，且抖动幅度落在平台合规带内。
  - **未验证项**：① 生产流量上的误杀率与漏检率未实测（本卡只跑了 4 个合成夹具，4/4 判对不代表线上精度）；② 「3% 让价」与「30%~50% 回收率」均为假设口径，未用真实 A/B 或历史价格实验验证；③ 混淆价与微抖动对真实转化率、平台规则与多市场合规的影响未测。
- **实施难度**：⭐⭐☆☆☆（纯规则 + 统计，无需训练；主要工程量在访问日志埋点与价格下发通道）
- **优先级**：⭐⭐⭐⭐☆（爬虫跟价是价格战主因，先污染跟价算法的输入比事后打价格战便宜）
- **评估依据**：本卡 ③ 的确定性夹具实测（rc=0，跨 3 个 PYTHONHASHSEED 输出逐字节一致）；阈值与权重为工程取值，须按自身流量重新标定。
