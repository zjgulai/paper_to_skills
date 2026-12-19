---
title: Agent 驱动的 P&L 归因分析 — SKU 级成本拆解
doc_type: knowledge
module: 09-DataAgent-LLM
topic: agentic-pnl-analyst
status: stable
created: 2026-07-17
updated: 2026-10-04
owner: self
source: human+ai
expert_seats:
  - AGT-003
expert_seats_source: "biz_map.role_fallback_agt（Round 39 派生：role_basis=confirmed 且 role_node 非 UNMAPPED；显式 expert_seats 优先，本批不覆盖）"
roadmap_phase: phase4
---

# Skill Card: Agent 驱动的 P&L 归因分析 — "算不出来"必须显式说出来

> **桥梁**: 09-DataAgent-LLM ↔ 23-运营财务 ↔ TP-06 成本与利润核算 | **类型**: 业务规则型（非论文萃取）
> **反直觉来源**：SKU 级 P&L 最大的错误不是算错一个数字，而是**把"缺数据"算成 0**。
> 平台费率没取到就当 0、汇率没取到就按 1、退款件照样计 COGS——每一处都会让
> 亏损 SKU 看起来盈利，且没有任何标记。所以第一条规则是：**缺输入 → 拒算（Uncomputable），不许默认。**

---

## ① 算法原理

### 分项必须先分开，再求和（不允许"净额一把算"）

```
net_revenue   = price × (units − refund_units)
cogs          = −landed_unit_cost × (units − refund_units)
freight       = −freight_per_unit × (units − refund_units)
platform_fee  = −net_revenue × platform_fee_rate
ad_spend      = −ad_spend
contribution_margin = 上五项之和
```

把收入、COGS、运费、平台费、投放费分开列，才可能定位"哪个 SKU 亏在哪个维度"；
只输出一个净利数字，等于放弃了归因这件事本身。

### 四条规则

1. **缺输入拒算，不默认 0**。`platform_fee_rate is None` 或跨币种缺 `fx_rate` →
   抛 `Uncomputable`。把未知费率当 0 会系统性高估利润，且无法被下游发现。
2. **退款只冲"未退件"**。`refund_units` 从收入、COGS、运费里一起扣掉；
   只有退款单独计费时才另行处理，不允许"收入扣了、COGS 没扣"这种半截冲销。
3. **分项之和必须等于总额**（`parts_tie`）。这是自检，不是装饰——
   任何一个分项算错、口径不一致，都会在这里被抓住。
4. **per_unit × 件数 = 总额**。单件贡献与整单贡献必须能互相回算，
   否则"按单件看是赚的、按单看是亏的"这种矛盾无法解释。

### 与"只算毛利"的区别

毛利只减 COGS；P&L 还要把平台费、履约运费、投放费一起算进去。
母婴跨境品类这些费用占比高，**只看毛利会把大量"毛利为正、贡献为负"的 SKU 误判为健康**。

---

## ② 母婴出海应用案例

### 场景 A：找出"毛利为正、贡献为负"的 SKU

**痛点**：某吸奶器配件毛利 60%，看起来是明星品。但平台佣金 15%、FBA 履约 $3/件、
持续的广告投放把它拖成负贡献——财务用毛利口径看不到，运营继续加投。

**做法**：按本卡把平台费、履约、投放分项列出并求和；`parts_tie` 保证不漏项；
得出的 `contribution_margin` 与 `per_unit` 一起给到运营，直接暴露"卖越多亏越多"的区间。

**量化产出**：把"看毛利"换成"看贡献毛利"；不再给负贡献 SKU 加投，
单这一项的止损通常就覆盖全年的分析成本。

### 场景 B：汇率为空导致的口径漂移

**痛点**：采购成本是人民币、listing 是美元。某次汇率字段缺失，
一个"容错"实现把汇率当 1 处理，于是 8 元成本被当成 8 美元，所有 SKU 的贡献被系统性压低，
结论从"该品可投"翻成"该品亏损"，团队据此停了正确的投放。

**做法**：跨币种缺 `fx_rate` 直接 `Uncomputable`，让报表显示"待补汇率"而不是一个错误数字；
补齐汇率后再算，并保留汇率来源与日期。

**量化产出**：把"静默错误数字"换成"显式的待补数据"；因汇率缺失导致的错误结论归零。

---

## ③ 代码模板

```python
"""SKU 级 P&L 归因：分项不混算；费率/汇率未知必须拒算（不默认 0）；退款只对未退件计 COGS 与运费；
分项之和必须等于贡献毛利。"""


class Uncomputable(Exception):
    """数据不足时不许猜，直接标记「无法计算」。"""


def landed_unit_cost(unit_cost, currency, listing_currency, fx_rate=None):
    if currency == listing_currency:
        return unit_cost
    if fx_rate is None:
        raise Uncomputable(f"跨币种成本缺汇率（{currency}->{listing_currency}），拒算")
    return unit_cost * fx_rate


def sku_pnl(sku, units, price, unit_cost, currency="USD", listing_currency="USD",
            fx_rate=None, platform_fee_rate=None, ad_spend=0.0, freight_per_unit=0.0,
            refund_units=0):
    if platform_fee_rate is None:
        raise Uncomputable(f"{sku}: 平台费率未知，拒算（不得默认 0）")
    cogs_unit = -landed_unit_cost(unit_cost, currency, listing_currency, fx_rate)
    net_units = units - refund_units
    net_revenue = price * net_units
    cogs = cogs_unit * net_units
    freight = -freight_per_unit * net_units
    platform_fee = -net_revenue * platform_fee_rate
    contribution = net_revenue + cogs + freight + platform_fee - ad_spend
    return {"sku": sku, "net_units": net_units, "net_revenue": round(net_revenue, 4),
            "cogs": round(cogs, 4), "freight": round(freight, 4),
            "platform_fee": round(platform_fee, 4), "ad_spend": round(-ad_spend, 4),
            "contribution_margin": round(contribution, 4),
            "per_unit": round(contribution / net_units, 4) if net_units else None}


def parts_tie(p, tol=1e-3):
    parts = [p["net_revenue"], p["cogs"], p["freight"], p["platform_fee"], p["ad_spend"]]
    return abs(sum(parts) - p["contribution_margin"]) < tol


def run_demo():
    # 1) 费率未知 → 拒算，绝不默认 0
    try:
        sku_pnl("B-01", 100, 30.0, 12.0)
        raise AssertionError("费率未知必须拒算")
    except Uncomputable as exc:
        assert "费率未知" in str(exc)

    # 2) 正常计算：分项之和等于贡献毛利，且 per_unit*件数 可回算
    p = sku_pnl("B-01", 100, 30.0, 12.0, platform_fee_rate=0.15, ad_spend=200.0, freight_per_unit=3.0)
    assert parts_tie(p), f"分项之和必须等于贡献毛利：{p}"
    assert abs(p["per_unit"] * p["net_units"] - p["contribution_margin"]) < 1e-2

    # 3) 退款：只对未退件计收入/COGS/运费
    p2 = sku_pnl("B-01", 100, 30.0, 12.0, platform_fee_rate=0.15, freight_per_unit=3.0, refund_units=10)
    assert p2["net_units"] == 90 and p2["net_revenue"] == 30.0 * 90, "退款件不应计入收入"
    assert parts_tie(p2)

    # 4) 跨币种缺汇率 → 拒算；给汇率则换算一致
    try:
        sku_pnl("B-02", 10, 30.0, 8.0, currency="CNY", listing_currency="USD", platform_fee_rate=0.15)
        raise AssertionError("跨币种缺汇率必须拒算")
    except Uncomputable:
        pass
    p3 = sku_pnl("B-02", 10, 30.0, 8.0, currency="CNY", listing_currency="USD",
                 fx_rate=0.14, platform_fee_rate=0.15)
    assert p3["cogs"] == round(-8.0 * 0.14 * 10, 4) and parts_tie(p3)

    print("[✓] SKU 级 P&L 归因测试通过（费率/汇率未知一律拒算不默认 0；退款只对未退件计 COGS 与运费；"
          "分项之和等于贡献毛利；跨币种给汇率后换算一致）")


if __name__ == "__main__":
    run_demo()
```

**接真实数仓时**：费率/汇率/运费从配置与结算表取，缺失即拒绝出数；
`refund_units` 用退货表关联；分项落库后逐 SKU 跑 `parts_tie` 作为每日对账，
不通过的行进入数据质量队列而不是直接进报表。

---

## ④ 技能关联

- **前置**：[[Skill-Unit-Economics-Decomposition]]（单位经济拆解提供分项口径，本卡做 SKU 级落地）
- **可组合**：[[Skill-SKU-Level-Margin-Attribution-Ontology]]（归因本体的口径与对象关系，本卡按其分项计算）
- **可组合**：[[Skill-Multi-Currency-PnL-Reconciliation]]（跨币种对账，与本卡的汇率拒算规则互补）
- **延伸**：[[Skill-Contribution-Margin-By-Channel]]（把 SKU 贡献按渠道拆开，定位"哪个渠道在亏"）

---

## ⑤ 商业价值评估

- **ROI 预估**（假设性测算）：
  - 负贡献 SKU 的持续加投：按每月拦下 2 个此类 SKU、每个省千元级投放计，**年省约 ¥2~6 万**；
  - 汇率/费率缺失导致的错误决策：一次错误结论的返工四位数起，拒算把它挡在出数前；
  - 对账成本：`parts_tie` 把分项不一致在出数时抓出，省去月末逐 SKU 追数；
  - **年化综合 ROI：¥3~8 万**（主要是把"看起来盈利"换成"分项可核对"）。
- **实施难度**：⭐⭐☆☆☆（公式简单；难在坚持"缺输入就拒算"而不是填默认值）
- **优先级**：⭐⭐⭐⭐☆（SKU 级利润决策的地基，任何营采/财务 Agent 都应先过这一关）
