---
title: Inventory Positioning Multi-DC — 多仓库存定位优化（FBA+海外仓+自营仓协同）
doc_type: knowledge
module: 18-物流履约
topic: inventory-positioning-multi-dc
status: stable
created: 2026-07-17
updated: 2026-12-19
owner: self
source: prod-sync
expert_seats:
  - AGT-017
expert_seats_source: "biz_map.role_fallback_agt（Round 39 派生：role_basis=confirmed 且 role_node 非 UNMAPPED；显式 expert_seats 优先，本批不覆盖）"
roadmap_phase: phase4
---

# Skill-Inventory-Positioning-Multi-DC

## ① 算法原理

母婴卖家同时运营FBA/海外仓/自营仓，库存定位优化问题：在总预算约束下最小化断货成本+持仓成本。随机库存定位模型（Stochastic Inventory Location），按断货成本/持有成本比率动态分配各仓库存。

## ② 母婴出海应用案例

**场景：主力 SKU 的周度入仓分仓（FBA_US / 自营美东仓 / 美西 3PL）**

- **业务问题**：一笔 $16,000 的周采购预算，运营按各仓上月销量等比例铺货。但三仓的断货代价差 2 倍以上——FBA 断货会掉 Featured Offer、把排名让给竞品（含加急补救约 $14/件），美东自营仓断货可以从 3PL 调拨救（约 $9/件），美西 3PL 断货只是慢一点（约 $6.5/件）。等比例铺货把预算压在低代价仓，高代价仓反而欠配。
- **数据源**：Amazon SP-API `getInventorySummaries` / FBA Inventory 报告（分仓在库与在途）、3PL 周报、独立站 Shopify 订单流水；③ 用 26 周分仓日销模拟出各仓周需求的 mu/sigma。
- **决策动作**：按各仓 `cr = Cu/(Cu+Co)` 定服务水平，预算不足时按边际断货成本 `Cu·(1−F(q))` 从高到低装货，直接输出「每个 SKU × 每个仓的建议入仓件数 + 仓间调拨件数」给补货工单。
- **可核对量级**：③ 实测——等比例铺货周断货成本 $1,331 → 优化定位 $1,238，省 $93/周，年化 **3.4 万元/主力 SKU**；同一逻辑批量到 13 个动销 SKU 约 45 万元/年（③ 内的线性外推项，非实测，需逐 SKU 校准 cu/co 后取数）。

## ③ 代码模板

```python
"""多仓库存定位 — 临界比 + 边际断货成本贪心分仓（FBA/海外仓/自营仓，仅标准库）"""

import random
from statistics import mean, NormalDist, stdev

# 单位经济（USD/件/周）。cu=断货代价（丢单毛利 + 加急补救 + 掉 Featured Offer），
# co=持有代价（仓租 + 资金占用），landed=到仓单位成本，daily=该仓日销基线与日波动系数。
DCS = [
    {"dc": "FBA_US", "cu": 14.0, "co": 2.6, "landed": 9.5, "daily": (128, 0.22)},
    {"dc": "自营仓_美东", "cu": 9.0, "co": 1.1, "landed": 8.4, "daily": (34, 0.30)},
    {"dc": "海外仓_美西3PL", "cu": 6.5, "co": 1.4, "landed": 8.9, "daily": (74, 0.19)},
]


def gen_weekly_demand(weeks=26, seed=20261219):
    """测试数据：按各仓日销模拟 26 周（含周级大促/流量抖动）→ 估出周需求 mu/sigma。

    生产里这一步换成 SP-API getInventorySummaries + 3PL 周报 + 独立站订单流水的历史分仓销量。
    """
    rng = random.Random(seed)
    out = {}
    for d in DCS:
        base, cv = d["daily"]
        obs = []
        for _ in range(weeks):
            scale = rng.gauss(1.0, 0.25)
            obs.append(scale * sum(max(0.0, rng.gauss(base, base * cv)) for _ in range(7)))
        out[d["dc"]] = (round(mean(obs)), max(1.0, round(stdev(obs), 1)))
    return out


BUDGET_USD = 16000.0
BATCH = 25
FX, WEEKS = 7.1, 52
SKUS = 13          # 动销 SKU 数：同一分配逻辑批量跑，属外推项（上线前逐 SKU 校准 cu/co）


def critical_ratio(cu, co):
    """随机库存定位的核心比值 cr = Cu/(Cu+Co)，即该仓的服务水平目标。"""
    return cu / (cu + co)


def order_up_to(d, cr):
    """无预算约束时的最优水位：需求分布的 cr 分位数。"""
    return round(NormalDist(d["mu"], d["sigma"]).inv_cdf(min(max(cr, 1e-9), 1 - 1e-9)))


def expected_short_units(d, q):
    """正态需求的期望缺货件数 E[(D-q)+] = σ·[φ(z) − z·(1−Φ(z))]。"""
    z = (q - d["mu"]) / d["sigma"]
    nd = NormalDist()
    return max(0.0, d["sigma"] * (nd.pdf(z) - z * (1 - nd.cdf(z))))


def weekly_short_cost(units):
    return sum(d["cu"] * expected_short_units(d, units[d["dc"]]) for d in DCS)


def spend(units):
    return sum(d["landed"] * units[d["dc"]] for d in DCS)


def allocate(batch=BATCH):
    """预算约束下的定位：每批货给「再加一件能省下的边际断货成本」最高的仓，花完即止。

    注：预算受限时排序键是边际断货成本 cu·(1−F(q))，不是 cr——cr 只给出无约束水位。
    """
    units = {d["dc"]: 0 for d in DCS}
    while True:
        order = sorted(DCS, key=lambda d: (-d["cu"] * (1 - NormalDist(d["mu"], d["sigma"]).cdf(units[d["dc"]])),
                                           d["dc"]))
        for cand in order:                                       # 取第一个装得下的仓
            gain = cand["cu"] * (1 - NormalDist(cand["mu"], cand["sigma"]).cdf(units[cand["dc"]]))
            if gain <= 0:
                return units
            if spend(units) + cand["landed"] * batch <= BUDGET_USD:
                units[cand["dc"]] += batch
                break
        else:
            return units


def proportional_split():
    """现状基线：按各仓销量等比例铺同一笔预算，不看断货代价差异。"""
    tot = sum(d["mu"] for d in DCS)
    return {d["dc"]: int(BUDGET_USD * d["mu"] / tot / d["landed"]) for d in DCS}


def main() -> None:
    dem = gen_weekly_demand()
    for d in DCS:
        d["mu"], d["sigma"] = dem[d["dc"]]
        cr = critical_ratio(d["cu"], d["co"])
        q = order_up_to(d, cr)
        assert NormalDist(d["mu"], d["sigma"]).cdf(q) - cr < 0.01, d["dc"]   # 水位确实落在 cr 分位点
        assert q > d["mu"], d["dc"]

    opt, naive = allocate(), proportional_split()
    assert spend(opt) <= BUDGET_USD and spend(naive) <= BUDGET_USD, (spend(opt), spend(naive))
    assert opt["FBA_US"] > naive["FBA_US"], (opt, naive)
    saving = weekly_short_cost(naive) - weekly_short_cost(opt)
    assert saving > 0, (weekly_short_cost(naive), weekly_short_cost(opt))

    print("临界比：" + " | ".join(f"{d['dc']} {critical_ratio(d['cu'], d['co']):.2f}" for d in DCS))
    print(f"预算 ${BUDGET_USD:,.0f}：优化定位 {opt}（花 ${spend(opt):,.0f}）")
    print(f"　　　　　　　　　　　　等比例铺货 {naive}（花 ${spend(naive):,.0f}）")
    print(f"周断货成本 ${weekly_short_cost(naive):,.0f} → ${weekly_short_cost(opt):,.0f}，省 ${saving:,.0f}/周")
    per_sku = saving * WEEKS * FX / 10000
    print(f"年化 ≈ ${saving * WEEKS:,.0f} = {per_sku:.1f} 万元/主力 SKU（只算断货侧，持有成本随定位另计）")
    print(f"同一逻辑批量到 {SKUS} 个动销 SKU ≈ {per_sku * SKUS:.0f} 万元/年（线性外推，非实测）")
    print("[✓] Skill-Inventory-Positioning-Multi-DC 测试通过")


if __name__ == "__main__":
    main()
```

## ④ 技能关联

- [[Skill-Warehouse-Location-Optimization]] — 前置：仓网选址决定库存可定位的节点集合
- [[Skill-Inventory-Demand-Sensing]] — 提供各仓需求分布，是定位模型的输入


## ⑤ 商业价值评估

- **ROI 预估**：年化 3-4 万元/主力 SKU（③ 实测 $4,848/年），把同一分配逻辑批量铺到 13 个动销 SKU 是 45 万元/年量级（③ 内的线性外推，上线首期只承诺 SKU 级实测口径）。收益随预算规模与各仓 cu 差异线性变化：三仓断货代价接近时本卡价值趋零。
- **实施难度**：⭐⭐⭐☆☆ — 需求分位数和贪心分配各只有十几行，难的是把 cu 估准（掉 Featured Offer 的排名损失要靠历史断货期回归来标定）以及拿到可信的分仓在途/在库数据。
- **优先级**：中 — 数据现成（SP-API + 3PL 周报）、可直接接进补货工单，但单 SKU 收益不大，属于批量跑的规模化收益；建议先覆盖 TOP 10 SKU 而非全量。
