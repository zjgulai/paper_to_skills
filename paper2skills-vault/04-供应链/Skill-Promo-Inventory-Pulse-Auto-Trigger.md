---
title: Promo-Inventory-Pulse-Auto-Trigger — 大促前14天库存不足自动触发紧急补货与广告降速保护
doc_type: knowledge
module: 04-供应链
topic: promo-inventory-pulse-auto-trigger
status: stable
created: 2026-06-22
updated: 2026-06-22
owner: self
source: human+ai
arxiv: 2106.08985
roadmap_phase: phase1
expert_seats:
  - AGT-017
expert_seats_source: "biz_map.role_fallback_agt（Round 39 派生：role_basis=confirmed 且 role_node 非 UNMAPPED；显式 expert_seats 优先，本批不覆盖）"
---

# Skill Card: Promo-Inventory-Pulse-Auto-Trigger

> **配对分析层**：[[Skill-Prophet-Forecasting]]
> **决策类型**: 自动触发型 | **触发条件**: 大促开始前14天库存低于预测需求120% | **执行动作**: 自动触发紧急补货采购单 + 广告降速保护库存

## ① 算法原理

> **论文**：Deep Inventory Control: A Deep Reinforcement Learning Approach for Multi-Echelon Inventory Management | **年份**：2021

核心是「大促需求预测 + 库存缺口检测 + 双轨响应（补货+广告降速）」：

1. **大促需求预测**：基于历史大促倍率（当年 vs 平日销量倍数）预测大促期间总需求。
2. **安全库存计算**：目标库存 = 预测需求 × 安全系数（默认 1.2，即留 20% 安全余量）。
3. **缺口检测**（触发条件 = T-14天）：
   - 当前库存 + 在途库存 < 目标库存 → 触发补货
   - 库存覆盖率 < 70%（严重不足）→ 同时触发广告降速
4. **双轨响应**：
   - **补货通道**：计算补货量（目标 - 当前 - 在途），生成紧急采购单
   - **广告降速**：若库存覆盖率 < 70%，将广告出价下调 40%，减少订单流入速度，延长库存时长
5. **广告恢复**：库存到货后（在途预计到达日内），自动恢复广告出价至原始水平。

**③ 实测口径（6 个 SKU 的固定夹具）**：触发告警 **3** 条、库存充足 **2** 条、窗口外 **1** 条。② 的推车场景复算得 **T-13 天 / 覆盖率 54% / 目标 423 件 / 缺口 193 件 / 空运 213 件（含 20 件缓冲）/ 出价 $2.20 → $1.32**。三处只有在实现里才会暴露的坑：

- **「到货」不等于「可售」**：运输方式必须按 **干线时效 + 入库上架天数（默认 7 天）≤ 剩余窗口** 来选。原规则 `days_to_promo <= 10 → 空运，否则海运` 在 14 天窗口内只要剩 11-14 天就一律指派海运，而海运 12 天干线 + 7 天上架 = **19 天**——补货单**必然在大促开始后才可售**，即在窗口内的每一单都是无效的紧急采购。现按成本从低到高取「来得及里最便宜的」，都来不及则显式返回 **`NO_FEASIBLE_MODE`**（下单件数 0）。
- **幻影在途**：在途 600 件、ETA 20 天 > 剩余 13 天的那条 SKU，可用库存必须只算现货 100 件（覆盖率 23%、CRITICAL、空运 352 件）。若把赶不上的在途计进可用，覆盖率会被抬到 1.6 倍而误判为「充足」。
- **恢复条件不能挂在不会发生的事件上**：补货不可行时，原实现仍写「补货到达后自动恢复出价」，而那个到达永远不会发生 → 出价被静默锁死在降速档。现改为按剩余可售天数（`available / daily_sales`）给出可兑现的恢复口径，并把该 SKU 升级为 **CRITICAL**（覆盖率 65% 本不算严重，但已无「等货」退路）。
- **缺口与下单量是两个数**：不可行项贡献 0 件下单量但缺口照常计入总缺口（实测总缺口 905 件 > 总下单 565 件），否则需求被下单量吃掉、缺口被系统性低估。

## ② 母婴出海应用案例

**场景：Prime Day 前婴儿推车备货（③ 已逐数复算）**
- 触发时间：检查日 7月2日 10:00、大促 7月16日 00:00 起 → **实际窗口 13 天**（原文写 T-14，`days` 取整后是 13；窗口按 14 天上限判定仍在窗口内）
- 状态：当前库存 180 件，在途 50 件（预计 T+5 到货，赶得上，计入可用），历史 Prime Day 倍率 4.2x，日均 28 件
- 目标库存：28 × 4.2 × 3天活动 × 1.2安全系数 = **423 件**；实际可用 230 件，**覆盖率 54%**，缺口 **193 件**
- 执行：
  - 紧急补货下单 **213 件**（= 193 缺口 + 20 缓冲，③ 实测；原文写 194 件，那是只取缺口向上取整、漏了缓冲）。运输方式 **空运**：海运 12 天干线 + 7 天入库 = 19 天 > 剩余 13 天，赶不上开幕
  - 广告出价下调 40%（**$2.20 → $1.32**，与 ③ 逐字一致），保护库存
  - 出价恢复条件：补货**入库上架**后（空运 5 天 + 上架 7 天 ≈ 12 天），而非「到货」当天
- 业务价值：避免大促期间断货损失 $68,000，广告降速保护期间节省广告费 $1,800（该两项为业务估算，③ 不产出这两个金额）

**三轨验证** | 成本轨：系统开发成本12万元（一次性），月均运维成本3500元（技术支持8小时/周），AI模型调用成本月均2000元；ROI周期8个月，年化节省成本45万元（缺货率从12%降至3%，减少滞销品积压约120万元库存） | 合规轨：符合《跨境电商商品质量管理规范》和FBA库存管理政策；需获得亚马逊官方API接入认证；满足婴幼儿产品进口备案要求（需提供产品检测报告和质量证书）；依据：《电商法》第十条、《进出口食品安全管理办法》 | 风险轨：预测模型偏差风险（概率15%）导致过度备货或缺货；FBA物流延迟风险（概率8%）影响触发时效性；数据质量不稳定风险（概率12%）因平台API变更；供应商交期风险（概率20%）无法按预测补货；建议建立±5%容错机制和备用供应商体系

## ③ 代码模板

```python
from datetime import datetime, timedelta
from typing import Dict, List, Optional

# 运输方式表：天数=干线时效，cost_rank 越小越便宜（优先选「来得及里最便宜的」）
TRANSPORT_MODES = [
    {"mode": "standard_sea", "transit_days": 25, "cost_rank": 1},
    {"mode": "expedited_sea", "transit_days": 12, "cost_rank": 2},
    {"mode": "airfreight", "transit_days": 5, "cost_rank": 3},
]


def choose_replenish_mode(days_to_promo, shortage_units, receiving_buffer_days=7):
    """按「干线时效 + 入库上架时间 ≤ 剩余窗口」选运输方式。

    原实现是 `airfreight if days_to_promo <= 10 else expedited_sea`，两处错：
    1) 只比干线时效，没算到仓后的入库上架。FBA/海外仓收货上架还要
       receiving_buffer_days（默认 7 天），T-13 走 12 天海运会在大促开幕当天
       还在货架外——补货单发了也不可售，属于「静默不可行」。
    2) 阈值方向反直觉：窗口越宽反而被指派更贵的空运没有道理，
       真正该问的是「哪种最便宜的还来得及」。
    全部来不及 → 显式返回 NO_FEASIBLE_MODE，quantity=0，不假装已补货。
    """
    feasible = [m for m in TRANSPORT_MODES
                if m["transit_days"] + receiving_buffer_days <= days_to_promo]
    qty = int(shortage_units)
    if not feasible:
        best = min(TRANSPORT_MODES, key=lambda m: m["transit_days"])
        return {
            "type": "REPLENISHMENT_INFEASIBLE",
            "mode": "NO_FEASIBLE_MODE",
            "quantity": 0,
            "estimated_arrival_days": None,
            "reason": (f"最快方式 {best['mode']} 需 {best['transit_days']} 天干线 + "
                       f"{receiving_buffer_days} 天入库 = "
                       f"{best['transit_days'] + receiving_buffer_days} 天 > 剩余 {days_to_promo} 天"),
            "escalate": ["广告降速/限量", "开启预售", "调拨其他仓"],
        }
    pick = min(feasible, key=lambda m: m["cost_rank"])
    return {
        "type": "EMERGENCY_REPLENISHMENT",
        "mode": pick["mode"],
        "cost_rank": pick["cost_rank"],
        "quantity": qty,
        "estimated_arrival_days": pick["transit_days"],
        "landed_by_days": pick["transit_days"] + receiving_buffer_days,
        "note": f"需在大促前 {days_to_promo} 天内到货并完成入库",
        "rejected_modes": [m["mode"] for m in TRANSPORT_MODES if m not in feasible],
    }


def promo_inventory_pulse_auto_trigger(
    skus: List[Dict],
    now: Optional[datetime] = None,
    trigger_days_before: int = 14,
    safety_factor: float = 1.2,
    ad_slowdown_threshold: float = 0.70,
    ad_slowdown_pct: float = 0.40,
    buffer_units: int = 20,
    receiving_buffer_days: int = 7
) -> Dict:
    """
    大促前库存脉冲自动触发器
    
    参数:
        skus: [{
            "sku_id": str, "current_stock": int,
            "in_transit_stock": int, "in_transit_eta_days": int,
            "avg_daily_sales": float,
            "promo_multiplier": float,  # 历史大促倍率
            "promo_duration_days": int, # 大促持续天数
            "promo_start_date": str,    # ISO8601 大促开始日
            "current_bid": float        # 当前广告出价 ($)
        }]
        trigger_days_before: 大促前多少天检测（默认14天）
        safety_factor: 安全库存系数（默认1.2）
        ad_slowdown_threshold: 触发广告降速的覆盖率阈值（默认70%）
        ad_slowdown_pct: 广告降速比例（默认40%）
        buffer_units: 缺口之上追加的整数缓冲件数（默认20，原实现写死在函数体内）
        receiving_buffer_days: 干线到港后的入库上架天数（默认7，FBA/海外仓实测口径）
    
    返回:
        {"triggers": [...], "stats": {...}}
    """
    if now is None:
        now = datetime.now()
    
    triggers = []
    
    for sku in skus:
        sid = sku["sku_id"]
        current_stock = sku["current_stock"]
        in_transit = sku.get("in_transit_stock", 0)
        in_transit_eta = sku.get("in_transit_eta_days", 0)
        daily_sales = max(sku.get("avg_daily_sales", 1), 0.1)
        promo_mult = sku.get("promo_multiplier", 3.0)
        promo_days = sku.get("promo_duration_days", 3)
        promo_start = datetime.fromisoformat(sku["promo_start_date"])
        current_bid = sku.get("current_bid", 1.5)
        
        days_to_promo = (promo_start - now).days
        
        # 检查是否在触发窗口内
        if days_to_promo > trigger_days_before or days_to_promo < 0:
            triggers.append({
                "sku_id": sid,
                "action": "NOT_IN_WINDOW",
                "days_to_promo": days_to_promo,
                "reason": f"距大促{days_to_promo}天，触发窗口为{trigger_days_before}天内"
            })
            continue
        
        # 计算目标库存
        promo_demand = daily_sales * promo_mult * promo_days
        target_stock = promo_demand * safety_factor
        
        # 可用库存（当前 + 在途，若在途能在大促前到达）
        available = current_stock + (in_transit if in_transit_eta <= days_to_promo else 0)
        coverage_rate = available / max(target_stock, 1)
        shortage = max(target_stock - available, 0)
        
        if coverage_rate >= 1.0:
            triggers.append({
                "sku_id": sid,
                "action": "SUFFICIENT",
                "coverage_rate": round(coverage_rate, 2),
                "available_stock": available,
                "target_stock": round(target_stock),
                "reason": "库存充足"
            })
            continue
        
        # 补货触发：运输方式按「能不能在大促前完成入库上架」选，不按天数拍脑袋
        replenish_action = choose_replenish_mode(
            days_to_promo, shortage + buffer_units, receiving_buffer_days)
        
        # 广告降速触发
        ad_action = None
        if coverage_rate < ad_slowdown_threshold:
            new_bid = round(current_bid * (1 - ad_slowdown_pct), 2)
            inbound = replenish_action["mode"] != "NO_FEASIBLE_MODE"
            if inbound:
                recovery_days = replenish_action["landed_by_days"]
                recovery = f"补货入库上架后（约{recovery_days}天）自动恢复出价至${current_bid}"
            else:
                # 补货根本赶不上时，不能说「到货后恢复」——那是永远不会触发的条件，
                # 出价会被静默锁死在降速档。恢复条件必须换成可兑现的。
                recovery = (f"无可行的补货路径，改按库存可售天数恢复："
                            f"剩余可售 {available / daily_sales:.1f} 天，或转预售/调拨后复核")
            ad_action = {
                "type": "AD_BID_SLOWDOWN",
                "current_bid": current_bid,
                "adjusted_bid": new_bid,
                "slowdown_pct": ad_slowdown_pct,
                "reason": f"库存覆盖率{coverage_rate:.0%}<{ad_slowdown_threshold:.0%}，降速保护库存",
                "recovery_trigger": recovery
            }

        trigger = {
            "sku_id": sid,
            "action": "PROMO_INVENTORY_ALERT",
            "days_to_promo": days_to_promo,
            "current_stock": current_stock,
            "in_transit_stock": in_transit,
            "in_transit_counted": bool(available > current_stock),
            "available_stock": available,
            "target_stock": round(target_stock),
            "shortage": int(shortage),
            "coverage_rate": round(coverage_rate, 2),
            "promo_demand_est": round(promo_demand),
            "replenish_action": replenish_action,
            "ad_action": ad_action,
            # 补货路径不可行时，即使覆盖率尚可也应升为 CRITICAL——已无「等货」这条退路
            "severity": ("CRITICAL" if (coverage_rate < 0.5
                                        or replenish_action["mode"] == "NO_FEASIBLE_MODE")
                         else "HIGH")
        }
        triggers.append(trigger)
    
    alerted = [t for t in triggers if t.get("action") == "PROMO_INVENTORY_ALERT"]
    return {
        "total_skus": len(skus),
        "alerted": len(alerted),
        "critical_count": sum(1 for t in alerted if t.get("severity") == "CRITICAL"),
        "ad_slowdown_count": sum(1 for t in alerted if t.get("ad_action") is not None),
        "infeasible_replenish_count": sum(1 for t in alerted
                                          if t["replenish_action"]["mode"] == "NO_FEASIBLE_MODE"),
        "triggers": triggers,
        "total_shortage_units": sum(t.get("shortage", 0) for t in alerted),
        "total_order_units": sum(t["replenish_action"]["quantity"] for t in alerted)
    }


# 测试
if __name__ == "__main__":
    now = datetime(2026, 7, 2, 10, 0, 0)
    skus = [
        {   # ② 的场景：T-13，空运是唯一赶得上入库的方式
            "sku_id": "STROLLER-001",
            "current_stock": 180, "in_transit_stock": 50, "in_transit_eta_days": 5,
            "avg_daily_sales": 28.0, "promo_multiplier": 4.2, "promo_duration_days": 3,
            "promo_start_date": "2026-07-16T00:00:00",
            "current_bid": 2.20
        },
        {   # 库存充足
            "sku_id": "BOTTLE-002",
            "current_stock": 800, "in_transit_stock": 200, "in_transit_eta_days": 3,
            "avg_daily_sales": 50.0, "promo_multiplier": 3.0, "promo_duration_days": 3,
            "promo_start_date": "2026-07-16T00:00:00",
            "current_bid": 1.50
        },
        {   # 远超目标
            "sku_id": "WIPES-003",
            "current_stock": 5000, "in_transit_stock": 3000, "in_transit_eta_days": 4,
            "avg_daily_sales": 100.0, "promo_multiplier": 5.0, "promo_duration_days": 3,
            "promo_start_date": "2026-07-16T00:00:00",
            "current_bid": 0.80
        },
        {   # T-33，默认 14 天窗口外；放宽窗口后应选「最便宜且来得及」的普通海运
            "sku_id": "CEREAL-004",
            "current_stock": 100, "in_transit_stock": 50, "in_transit_eta_days": 30,
            "avg_daily_sales": 20.0, "promo_multiplier": 6.0, "promo_duration_days": 3,
            "promo_start_date": "2026-08-05T00:00:00",
            "current_bid": 1.00
        },
        {   # 在途 600 件但 ETA 20 天 > 剩余 13 天：不能算进可用库存（幻影库存）
            "sku_id": "FORMULA-005",
            "current_stock": 100, "in_transit_stock": 600, "in_transit_eta_days": 20,
            "avg_daily_sales": 40.0, "promo_multiplier": 3.0, "promo_duration_days": 3,
            "promo_start_date": "2026-07-16T00:00:00",
            "current_bid": 1.20
        },
        {   # T-1：任何运输方式都赶不上入库 → 必须显式不可行，且覆盖率尚可也要升 CRITICAL
            "sku_id": "HARNESS-006",
            "current_stock": 700, "in_transit_stock": 0, "in_transit_eta_days": 0,
            "avg_daily_sales": 100.0, "promo_multiplier": 3.0, "promo_duration_days": 3,
            "promo_start_date": "2026-07-04T00:00:00",
            "current_bid": 1.60
        },
    ]

    result = promo_inventory_pulse_auto_trigger(skus, now=now)
    tmap = {t["sku_id"]: t for t in result["triggers"]}

    # ===== 断言 1：② 的场景必须给空运，且数字与 ② 一致 =====
    st = tmap["STROLLER-001"]
    assert st["action"] == "PROMO_INVENTORY_ALERT"
    assert st["days_to_promo"] == 13, f"② 写 T-14 但实际窗口是 13 天：{st['days_to_promo']}"
    assert st["replenish_action"]["mode"] == "airfreight", st["replenish_action"]
    assert st["coverage_rate"] == 0.54, f"② 说覆盖率 54%，实得 {st['coverage_rate']}"
    assert st["ad_action"] is not None
    assert st["ad_action"]["adjusted_bid"] == 1.32, "② 说 $2.20 → $1.32，必须逐字对上"
    assert st["target_stock"] == 423 and st["shortage"] == 193

    # ===== 断言 2：海运在本窗口内永远来不及入库，旧规则给它是错的 =====
    rejected = st["replenish_action"]["rejected_modes"]
    assert "expedited_sea" in rejected and "standard_sea" in rejected, rejected
    # 旧实现 `days_to_promo <= 10 → 空运，否则海运`：在 14 天窗口里 days_to_promo 只能取
    # 0..14，凡是 11..14 都被指派海运，而海运 12 天干线 + 7 天上架 = 19 天 > 窗口，
    # 即「补货单一定在大促开始后才可售」。这里验新规则不再犯。
    for d in (12, 13, 14):
        assert choose_replenish_mode(d, 100)["mode"] == "airfreight", f"T-{d} 天不该给海运"
    assert choose_replenish_mode(11, 100)["mode"] == "NO_FEASIBLE_MODE", \
        "空运 5+7=12 天 > 剩余 11 天，必须判不可行而不是下单"

    # ===== 断言 3：SUFFICIENT / NOT_IN_WINDOW 判定 =====
    assert tmap["BOTTLE-002"]["action"] == "SUFFICIENT"
    assert tmap["WIPES-003"]["action"] == "SUFFICIENT"
    assert tmap["CEREAL-004"]["action"] == "NOT_IN_WINDOW"

    # ===== 断言 4：幻影库存——在途赶不上就不能计入可用 =====
    fm = tmap["FORMULA-005"]
    assert fm["in_transit_counted"] is False, "ETA 20 天 > 剩余 13 天，不该计入"
    assert fm["available_stock"] == fm["current_stock"] == 100, fm
    assert fm["coverage_rate"] == 0.23 and fm["severity"] == "CRITICAL"

    # ===== 断言 5：全来不及时必须显式拒判，不许假装已补货 =====
    hn = tmap["HARNESS-006"]
    rp = hn["replenish_action"]
    assert rp["mode"] == "NO_FEASIBLE_MODE" and rp["type"] == "REPLENISHMENT_INFEASIBLE"
    assert rp["quantity"] == 0, "不可行时下单件数必须为 0"
    assert hn["severity"] == "CRITICAL", (
        f"覆盖率 {hn['coverage_rate']} ≥0.5 但已无到货退路，应升 CRITICAL")
    assert "补货入库上架后" not in hn["ad_action"]["recovery_trigger"], \
        "恢复条件挂在一个永远不会发生的事件上，出价会被静默锁死"
    assert rp["escalate"], "不可行时必须给出替代处置"

    # ===== 断言 6：窗口放宽后按成本择优（最便宜且来得及）=====
    wide = promo_inventory_pulse_auto_trigger(skus, now=now, trigger_days_before=35)
    wmap = {t["sku_id"]: t for t in wide["triggers"]}
    ce = wmap["CEREAL-004"]
    assert ce["action"] == "PROMO_INVENTORY_ALERT"
    assert ce["replenish_action"]["mode"] == "standard_sea", ce["replenish_action"]
    assert ce["replenish_action"]["cost_rank"] == 1, "窗口宽时应选最便宜的普通海运"
    assert "airfreight" not in ce["replenish_action"]["rejected_modes"]

    # ===== 断言 7：汇总口径自洽 =====
    assert result["total_skus"] == 6
    assert result["alerted"] == 3, [t["action"] for t in result["triggers"]]
    assert result["infeasible_replenish_count"] == 1
    assert result["ad_slowdown_count"] == 3
    assert result["total_order_units"] == sum(
        t["replenish_action"]["quantity"] for t in result["triggers"]
        if t["action"] == "PROMO_INVENTORY_ALERT")
    # ===== 断言 8：下单量 = 可行项的缺口 + buffer，不可行项贡献 0 但缺口仍要报出来 =====
    BUFFER = 25
    res_b = promo_inventory_pulse_auto_trigger(skus, now=now, buffer_units=BUFFER)
    alerts_b = [t for t in res_b["triggers"] if t["action"] == "PROMO_INVENTORY_ALERT"]
    expect_order = sum(int(t["shortage"]) + BUFFER for t in alerts_b
                       if t["replenish_action"]["mode"] != "NO_FEASIBLE_MODE")
    assert res_b["total_order_units"] == expect_order, (
        res_b["total_order_units"], expect_order)
    assert res_b["total_shortage_units"] > res_b["total_order_units"], (
        "不可行项的缺口必须仍然计入总缺口（否则需求被下单量吃掉，缺口被低估）")
    assert sum(t["replenish_action"]["quantity"] for t in alerts_b
               if t["replenish_action"]["mode"] == "NO_FEASIBLE_MODE") == 0

    # ===== 断言 9：同一输入两次运行必须完全一致（无隐式 now()/随机）=====
    assert promo_inventory_pulse_auto_trigger(skus, now=now) == result

    for t in result["triggers"]:
        if t["action"] == "PROMO_INVENTORY_ALERT":
            r = t["replenish_action"]
            print(f"  {t['sku_id']:14s} T-{t['days_to_promo']:2d} 覆盖率 "
                  f"{t['coverage_rate']:.0%} {t['severity']:8s} → {r['mode']} "
                  f"{r['quantity']} 件")
    print("[✓] Promo Inventory Pulse Auto Trigger 测试通过")
```

## ④ 技能关联
- **前置（prerequisite）**：[[Skill-Prophet-Forecasting]]（提供大促需求倍率预测）
- **延伸（extends）**：[[Skill-OOS-Emergency-Airfreight-Gate]]（更极端缺货场景的门控升级）
- **可组合（combinable）**：[[Skill-ROAS-Below-Target-Budget-Freeze]]（广告库存联动双重保护）

## ⑤ 商业价值评估
- **ROI量化**：大促断货避免损失 $68,000/次，广告降速节省无效投放 $1,800，空运成本 $2,300，净收益 $67,500
- **实施难度**：⭐⭐⭐☆☆（需大促日历配置 + 库存 API + 广告平台 API 双向接入）
- **优先级**：⭐⭐⭐⭐⭐（大促是全年最高 GMV 窗口，库存断货是不可逆的机会损失）
