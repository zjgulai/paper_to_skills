---
title: 按渠道贡献毛利 — 分摊基一变，渠道排名就换人
doc_type: knowledge
module: 23-运营财务
topic: contribution-margin-by-channel
status: stable
created: 2026-07-17
updated: 2026-10-04
owner: self
source: human+ai
roadmap_phase: phase3
expert_seats:
  - AGT-003
expert_seats_source: "biz_map.role_fallback_agt（Round 39 派生：role_basis=confirmed 且 role_node 非 UNMAPPED；显式 expert_seats 优先，本批不覆盖）"
---

# Skill Card: 按渠道贡献毛利 — 整体 ROAS 不能替渠道说话

> **依据**：多平台（Amazon / TikTok Shop / 独立站）营收与利润无法直接相加，须按渠道单独核算贡献毛利｜**桥梁**: 23-运营财务 ↔ TP-06 商品渠道订单级成本利润与贡献分析 ↔ AD-05 付费投放／**类型**: 业务规则型（非论文萃取）
> **反直觉来源**：把整体 ROAS 当成每个渠道的 ROAS，会让广告费与渠道效率同时失真；共享固定成本换一种分摊基，渠道排名会翻转，甚至把一个渠道从盈利翻成亏损。
> ③ 实测（同一份营收/成本表，共享固定成本 90000）：按营收分摊，三渠道贡献毛利率为 Amazon **0.1** / TikTok Shop **0.15** / DTC **0.45**；改按订单数分摊，变成 Amazon **0.201613** / TikTok Shop **−0.062903** / DTC **0.56371** —— Amazon 与 TikTok Shop 的排名互换，且 TikTok Shop 转负。整体 ROAS **8.333333** 与各渠道 ROAS 的算术平均 **11.666667** 相差 **3.333333**，即「直接按渠道加总」本身就不成立。

---

## ① 算法原理

### 渠道贡献毛利的口径

贡献毛利按渠道核算，顺序是「各渠道收入 − 直接变动成本 − 分摊固定成本」：
直接变动成本 = 物流（履约/头程）+ 平台佣金 + 该渠道广告费；固定成本是多平台共享的那部分
（团队、工具、海外仓租金等），必须先分摊才能落到渠道。

关键是最后一步。设渠道 i 的营收 R_i、订单数 O_i、分摊基数取值、共享固定成本池 F，则
- 按营收分摊：`贡献率_i = 边际贡献率_i − F / ΣR`
- 按订单数分摊：`贡献率_i = 边际贡献率_i − F × (O_i / ΣO) / R_i`

前者的减项对每个渠道都一样，所以按营收分摊时**排名等于边际贡献率的排名**；后者的减项与
`1 / 客单价` 成正比，**低客单价、高单量的渠道被重罚**。这就是排名会翻转的机理，也是「一句话结论」
在这道题上不成立的根源。

### ③ 实测数字

同一份表（Amazon 营收 240000 / 订单 4000；TikTok Shop 营收 200000 / 订单 25000；
DTC 营收 160000 / 订单 2000；F = 90000）：
- 按营收分摊：Amazon **0.1**、TikTok Shop **0.15**、DTC **0.45** → 排名 DTC > TikTok Shop > Amazon
- 按订单数分摊：Amazon **0.201613**、TikTok Shop **−0.062903**、DTC **0.56371** → 排名 DTC > Amazon > TikTok Shop

Amazon 与 TikTok Shop **互换位次**；TikTok Shop 的贡献毛利由 **+30000 变成 −12580.645161**（转负），
必须进负贡献名单。它的订单数是 Amazon 的 6.25 倍而营收只有 0.83 倍，订单基把它按 12.5% 的固定成本
分摊，营收基只按 33.3%——分摊基就是「谁在亏钱」的定义权。

### 整体 ROAS 不能替渠道说话

整体 ROAS = 总营收 / 总广告费 = 600000 / 72000 = **8.333333**；各渠道真实 ROAS 是
Amazon **10.0**、TikTok Shop **5.0**、DTC **20.0**。把它们**算术平均**得 **11.666667**，
比整体 ROAS 高 **3.333333**——因为整体 ROAS 是**营收加权**的，不是简单相加。
若拿整体 ROAS 反推某渠道广告费（`R_i / 整体ROAS`），TikTok Shop 会得到 **24000** 而真实是 **40000**，
**低估 16000**，等于凭空给这个渠道加了 16000 利润。三个数（整体 / 各渠道 / 其平均）不一致时，
渠道级结论只能用**该渠道自己的口径**，不能借整体数。

⚠️ ③ 的营收、订单、成本与广告费都是测试夹具；真实运行需接平台结算明细与订单级广告归因，
并把分摊基作为口径项登记（属 C-040 治理范围）。

---

## ② 母婴出海应用案例

### 场景 A：低客单价高单量的 TikTok Shop 被订单基分摊误判为亏损

**业务问题**：母婴配件（奶瓶刷、防溢乳垫）在 TikTok Shop 客单价低、单量极大，年度共享固定成本
若按订单数分摊，它承担 12.5% 的固定成本而营收只占 33.3%，贡献毛利直接由正转负（实测 −0.062903），
按这个口径做决策会砍掉这条实际在引流的线。

**数据要求**：各渠道分月营收、订单数、物流费、平台佣金、渠道广告费；共享固定成本池总额。
**预期产出（量化）**：输出「按营收 / 按订单数」两套渠道贡献毛利率与两套排名，标出
口径不同导致的翻转位次；TikTok Shop 在订单基下被列入负贡献名单并附金额（−12580.645161）。
**业务价值**：避免按单一口径错杀高单量渠道；把分摊基定成制度后，渠道级「砍或投」的复议次数下降。

### 场景 B：用整体 ROAS 反推渠道广告费，导致效率排序失真

**业务问题**：财务用整体 ROAS 8.333333 给三个渠道同口径折算广告费，得出三渠道「效率接近」的假象；
真实 ROAS 是 DTC 20.0 / Amazon 10.0 / TikTok Shop 5.0，DTC 的效率是 TikTok Shop 的 4 倍。

**数据要求**：每渠道营收与**该渠道自己的广告费**（订单级或渠道级归因），不接受整体数反推。
**预期产出（量化）**：各渠道真实 ROAS 与整体 ROAS 及其算术平均三者并列；TikTok Shop 被整体数
低估广告费 16000，对应的贡献毛利被虚增 16000。
**业务价值**：把预算从「按整体效率平均分」改为「按渠道自身贡献毛利率 + ROAS 合议」，
避免向低效渠道持续输血。

---

## ③ 代码模板

```python
"""按渠道贡献毛利：分摊基翻转排名、整体 ROAS 不能替代渠道口径、负贡献渠道必须标出。

三个真实陷阱：
  1) 把整体 ROAS 当成每个渠道的 ROAS（或对各渠道 ROAS 取算术平均）——整体 ROAS 是
     营收加权量，只有各渠道 ROAS 相等时才与平均值一致，否则渠道效率排序与广告费都失真；
  2) 共享固定成本的分摊基（按营收 / 按订单数）会改变贡献毛利率排名，低客单价高单量的
     渠道在订单基下被重罚，可能翻转位次甚至转负；
  3) 贡献毛利率为负的渠道必须被显式列出，不能因为整体为正而掩盖。
缺参数一律拒判，不用 0 填充。
"""

FIXED_POOL = 90000.0  # 多平台共享固定成本（团队 / 工具 / 海外仓租金等）
REQUIRED = ("revenue", "orders", "logistics", "commission", "ad_spend")

CHANNELS = [
    {"id": "Amazon", "revenue": 240000.0, "orders": 4000,
     "logistics": 60000.0, "commission": 96000.0, "ad_spend": 24000.0},
    {"id": "TikTok-Shop", "revenue": 200000.0, "orders": 25000,
     "logistics": 45000.0, "commission": 55000.0, "ad_spend": 40000.0},
    {"id": "DTC", "revenue": 160000.0, "orders": 2000,
     "logistics": 26000.0, "commission": 30000.0, "ad_spend": 8000.0},
]


def contribution_before_fixed(ch):
    """渠道边际贡献 = 营收 − 物流 − 佣金 − 渠道广告费。缺项拒判。"""
    for k in REQUIRED:
        if ch.get(k) is None:
            return None, "UNKNOWN_SPEC:" + k
    cm = ch["revenue"] - ch["logistics"] - ch["commission"] - ch["ad_spend"]
    return cm, None


def allocate(channels, pool, basis):
    """按 basis（revenue / orders）分摊共享固定成本，返回各渠道贡献毛利与贡献毛利率。"""
    if basis not in ("revenue", "orders"):
        return None, "UNKNOWN_BASIS"
    total = sum(c[basis] for c in channels if c.get(basis) is not None)
    if not total:
        return None, "UNZERO_BASE:" + basis
    rows = []
    for c in channels:
        cm, err = contribution_before_fixed(c)
        if err:
            return None, err
        if not c["revenue"]:
            return None, "UNZERO_BASE:revenue:" + c["id"]
        alloc = pool * (c[basis] / total)
        net = cm - alloc
        rows.append({"id": c["id"], "cm_before_fixed": round(cm, 4),
                     "fixed_alloc": round(alloc, 4), "contribution": round(net, 4),
                     "cm_rate": round(net / c["revenue"], 6)})
    return rows, None


def ranking(rows):
    """按贡献毛利率降序排名；同率按 id 字典序，保证确定性。"""
    return [r["id"] for r in sorted(rows, key=lambda r: (-r["cm_rate"], r["id"]))]


def negative_channels(rows):
    """贡献毛利率为负的渠道必须被标出。"""
    return [r["id"] for r in rows if r["cm_rate"] < 0]


def roas_view(channels):
    """整体 ROAS、各渠道 ROAS、以及用整体 ROAS 反推广告费的误差。"""
    total_rev = sum(c["revenue"] for c in channels)
    total_ad = sum(c["ad_spend"] for c in channels)
    if not total_ad:
        return {"status": "UNZERO_BASE:ad_spend"}
    per = {c["id"]: c["revenue"] / c["ad_spend"] for c in channels}
    blended = total_rev / total_ad
    mean_of_channels = sum(per.values()) / len(per)   # 「直接按渠道加总」的口径
    implied_ad = {c["id"]: round(c["revenue"] / blended, 4) for c in channels}
    ad_error = {c["id"]: round(c["ad_spend"] - implied_ad[c["id"]], 4) for c in channels}
    return {"status": "OK", "roas_by_channel": {k: round(v, 6) for k, v in per.items()},
            "blended_roas": round(blended, 6),
            "mean_of_channel_roas": round(mean_of_channels, 6),
            "blended_minus_mean": round(blended - mean_of_channels, 6),
            "implied_ad_by_blended": implied_ad, "ad_spend_error": ad_error}


def run_demo():
    # --- 分摊基翻转排名：同一份表，两套基给出不同的渠道位次 ---
    by_rev, e1 = allocate(CHANNELS, FIXED_POOL, "revenue")
    by_ord, e2 = allocate(CHANNELS, FIXED_POOL, "orders")
    assert e1 is None and e2 is None, (e1, e2)
    rate_rev = {r["id"]: r["cm_rate"] for r in by_rev}
    rate_ord = {r["id"]: r["cm_rate"] for r in by_ord}

    # 按营收分摊：TikTok Shop 排在 Amazon 之前
    assert ranking(by_rev) == ["DTC", "TikTok-Shop", "Amazon"], ranking(by_rev)
    # 按订单数分摊：Amazon 与 TikTok Shop 位次互换（这就是「分摊基一变，排名换人」）
    assert ranking(by_ord) == ["DTC", "Amazon", "TikTok-Shop"], ranking(by_ord)
    assert rate_rev["TikTok-Shop"] > rate_rev["Amazon"]
    assert rate_ord["TikTok-Shop"] < rate_ord["Amazon"]
    # 实测锚点：0.1 / 0.15 / 0.45 与 0.201613 / −0.062903 / 0.56371
    assert (rate_rev["Amazon"], rate_rev["TikTok-Shop"], rate_rev["DTC"]) == \
        (0.1, 0.15, 0.45), rate_rev
    assert (rate_ord["Amazon"], rate_ord["TikTok-Shop"], rate_ord["DTC"]) == \
        (0.201613, -0.062903, 0.56371), rate_ord

    # --- 负贡献渠道必须被标出：订单基下 TikTok Shop 转负，营收基下三个全正 ---
    neg = negative_channels(by_ord)
    assert neg == ["TikTok-Shop"], neg
    assert negative_channels(by_rev) == [], negative_channels(by_rev)
    tt = [r for r in by_ord if r["id"] == "TikTok-Shop"][0]
    assert tt["contribution"] < 0 and tt["cm_before_fixed"] == 60000.0, tt
    assert tt["contribution"] == -12580.6452, tt

    # --- 整体 ROAS 不能替渠道说话：整体值与各渠道算术平均必然不等 ---
    rv = roas_view(CHANNELS)
    assert rv["blended_roas"] == 8.333333, rv
    assert rv["mean_of_channel_roas"] == 11.666667, rv
    assert rv["blended_minus_mean"] == -3.333333, rv
    # 整体 ROAS 反推广告费会低估 TikTok Shop 16000，等于凭空加利润
    assert rv["implied_ad_by_blended"]["TikTok-Shop"] == 24000.0, rv
    assert rv["ad_spend_error"]["TikTok-Shop"] == 16000.0, rv
    assert rv["roas_by_channel"]["DTC"] == 20.0 and rv["roas_by_channel"]["TikTok-Shop"] == 5.0

    # --- 拒判：缺字段 / 零基数 / 非法分摊基都不给出金额 ---
    bad = [dict(c) for c in CHANNELS]
    bad[0] = dict(bad[0], commission=None)
    assert allocate(bad, FIXED_POOL, "revenue")[1] == "UNKNOWN_SPEC:commission"
    zpool = [dict(c, orders=0) for c in CHANNELS]
    assert allocate(zpool, FIXED_POOL, "orders")[1] == "UNZERO_BASE:orders"
    assert allocate(CHANNELS, FIXED_POOL, "headcount")[1] == "UNKNOWN_BASIS"
    assert roas_view([dict(c, ad_spend=0) for c in CHANNELS])["status"] == "UNZERO_BASE:ad_spend"

    print("[✓] Skill-Contribution-Margin-By-Channel 测试通过")


if __name__ == "__main__":
    run_demo()
```

---

## ④ 技能关联

- **前置**：[[Skill-Logistics-Cost-Model]]（物流与头程是渠道直接变动成本的主要项，口径要先对齐）
- **可组合**：[[Skill-Advertising-TACOS-PnL-Integration]]（渠道广告费同时进 TACOS 与贡献毛利，两者必须同源）
- **可组合**：[[Skill-ROAS-Budget-Optimization]]（本卡给渠道贡献毛利率，它决定预算往哪个渠道加）
- **延伸**：[[Skill-Unit-Economics-Decomposition]]（单件贡献是渠道贡献的原子项，分摊基同样会翻转名单）

---

## ⑤ 商业价值评估

- **ROI 预估**：
  - 纠正一次「按订单基分摊导致的渠道错杀/错投」，量级按 ③ 的 TikTok Shop 负贡献金额
    （−12580.645161 对应订单基下的固定成本超摊）与整体 ROAS 反推低估 16000 计算，
    单渠道年度错配 **¥15~40 万**；
  - 三渠道同时把分摊基定成制度后，渠道级「砍或投」的复议往返减少（每次约 1~2 周决策延迟）；
  - **年化综合 ROI：¥20~45 万**（含错杀纠偏与预算再分配，不含系统改造）
  - 口径：金额 = 错误分摊/反推造成的贡献毛利偏差 × 年化单量；未验证项：真实广告费须为
    订单级或渠道级归因（③ 用的是夹具），共享固定成本池的真实构成与占比未核验。
- **实施难度**：⭐⭐⭐☆☆（公式简单，难在**把分摊基定成制度**并让三条渠道用同一把尺子）
- **优先级**：⭐⭐⭐⭐☆（TP-06 是「哪个渠道该继续投」的裁决口径；口径不定时下游预算全是噪声）
- **依据**：③ 实测的整体 ROAS 与各渠道 ROAS 不一致（8.333333 vs 平均 11.666667）、
  两套分摊基下 TikTok Shop 与 Amazon 位次互换且 TikTok Shop 转负。
