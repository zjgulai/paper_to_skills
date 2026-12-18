---
title: Cross-Currency Liquidity Sweep Optimizer — 跨境多币种资金池归集与汇率对冲
doc_type: knowledge
module: 23-运营财务
topic: cross-currency-liquidity-sweep-optimizer
status: stable
created: 2026-12-01
updated: 2026-12-18
owner: self
source: arxiv:2511.01135
roadmap_phase: phase4
expert_seats: ["AGT-041"]
---

# Skill Card: Cross-Currency Liquidity Sweep Optimizer — 跨境多币种资金池归集

> **论文**：How Digital Asset Treasury Companies Can Survive Bear Markets: The Case of the Strategy and Bitcoin (2025)
> **arXiv**：2511.01135 | **桥梁**: 23-运营财务 ↔ 21-合规决策 | **类型**: 司库流动性与汇兑优化
> **核心价值**：针对跨境电商同时持有 USD、EUR、GBP、JPY 多币种回款账户的分散沉淀问题，在保留各站安全备付垫的前提下计算最优资金池归集路径（Cash Pooling Sweep）与自然对冲净额，补厚 `TP-04` 并支撑 `AGT-040` / `AGT-042`。

---

## ① 算法原理

### 核心思想

各海外账户各自留存过多闲置余额会造成“高息借人民币付供应商、账上却趴着低息欧元”的错配；而频繁结汇又会产生双边点差损失：

```
多币种净头寸与自然对冲 (Natural Hedging):
  对币种 c: Net_Exposure(c) = Balance(c) + Expected_Inflow_30d(c) - Outflow_30d(c) - Safety_Buffer(c)
  1. 优先用同币种收入直接支付同币种广告/物流/税费（零汇损自然对冲）
  2. 超出 Safety_Buffer 的富余外币，仅当待归集金额 >= Min_Sweep_Lot 时触发集中结汇或资金池归集
```

### R38 补强（U-12）：净敞口补齐备货占用，并把「头寸」与「今天能划走的现金」分成两个量

上面那条 `Net_Exposure` 公式里写了 `Expected_Inflow_30d`，但首轮 ③ 代码只按 `balance - outflow_30d - safety_buffer` 算富余——**公式承诺了、实现没算**，两类偏差同时存在：

```
备货占用记在流出侧，不另立第五项（保持四要素口径）：
  净敞口 Net_Exposure(c) = Balance(c) + Expected_Inflow_30d(c)
                          − [Outflow_30d(c) + Stock_Occupancy(c)] − Safety_Buffer(c)

今天能划走的现金 ≠ 净敞口：
  可扫荡额 Sweepable(c) = min( Net_Exposure(c) , Balance(c) − Stock_Occupancy(c) )
```

两个量必须分开，因为它们各自的错法相反：

1. **只算流出、漏算备货占用（`Stock_Occupancy`）→ 把已承诺给供应商的钱扫走**。备货占用是已下单未付的采购款与在途备货锁定的现金，它不像广告费那样可以延后一期——扫完之后付款日账户凑不出货款，等于用一次汇损换一次违约。扣掉它之后，一个账面上"有富余"的币种完全可能翻成净短头，方向直接相反。
2. **把预期流入当成可用现金 → 扫一笔还没到账的钱**。`Expected_Inflow_30d` 影响的是**头寸判断**（这个账户未来 30 天是多是空，决定要不要往它注资、要不要提前付），不影响**今天能划走的金额**——回款没落账就不能出款。所以流入进 `Net_Exposure`、不进 `Sweepable` 的上界。
3. **净敞口为负的实体是资金缺口，不是零归集**。视图必须显式把负值实体列出来（谁缺、缺多少美元），否则"没有归集动作"和"这里在流血"在看板上长得一样。

> 口径来源：`Stock_Occupancy` 对持有跨境内部存货的实体，应取**买方实体的转让价占用**（该主体账户真实要付出的现金），不是合并抵消后的集团成本口径——差额正是未实现毛利 URP。这一项由 [[Skill-Intercompany-Transfer-Pricing-Elimination]] 的 `stock_cash_occupancy()` 供给，用错口径会少算 markup 那一份现金、把归集额算大。

---

## ② 母婴出海应用场景

### 场景：美欧英日四站回款账户月末资金归集与付汇调拨（`TP-04`）

**业务痛点**：EUR 账户沉淀 €12 万，而国内 USD/CNY 应付货款下周到期；若不先用 EUR 账户直付欧洲本地 VAT 与物流费再归集净超额部分，来回换汇将平白损失 0.6%–1.0% 汇兑成本。

### 场景补强（R38 / U-12）：月末归集把备货款扫走、把未到账回款当现金（`TP-04` / `AGT-041`）

**业务痛点**：美国子公司 12 月归集日，USD 账户余额 \$8.0 万、安全垫 \$0.5 万、当月经营流出 \$0.1 万；Amazon 回款预计 \$4.0 万（次月 3 日才到账），另有一笔已下单的中国工厂备货款 \$2.0 万在 20 日后到期（纸尿裤 + 奶粉 Q1 安全库存）。按旧口径 `余额 − 流出 − 安全垫` 算出富余 \$7.4 万并全额归集回境内，结果备货款到期日账户只剩 \$0.6 万，缺口 \$1.4 万，只能临时用人民币购汇付供应商（吃掉 0.9% 点差 + 一次外管申报），Q1 安全库存下单延后 6 天。

**正确判定**：净敞口 = 8.0 + 4.0 − 0.1 − 2.0 − 0.5 = **\$9.4 万（多头寸，不必往里注资）**，但今天能划走的只有 `余额 − 备货占用` = **\$6.0 万**，归集 \$7.4 万那 \$1.4 万正是被未到账回款虚增出来的额度。未到账的 \$4.0 万回款只用于回答"这个账户 30 天内是多是空"，不构成今天的出款额度。

### 3+50 岗位职责边界与不越权红线

- **主责岗位**：`AGT-040`（清账）协同 `AGT-042`（税务与司库合规）。
- **不越权红线（L4 双人复核门控）**：**跨国资金归集划转、外管申报及远期锁汇指令必须由 L4 资金/司库负责人双人复核执行**，严禁自动触发大额跨境电汇。

---

## ③ 代码模板

```python
"""
Cross-Currency Liquidity Sweep Optimizer
基于自然对冲净额与安全垫的多币种资金池归集计算
"""
from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class CurrencyAccount:
    ccy: str
    balance: float
    outflow_30d: float
    safety_buffer: float
    fx_to_usd: float
    expected_inflow_30d: float = 0.0   # R38 补强：① 的公式里有，首轮 ③ 漏算
    stock_occupancy: float = 0.0       # R38 补强：已下单未付的备货占用，计入流出侧


@dataclass(frozen=True)
class EntityPositionRow:
    """多实体头寸视图的一行，与 CurrencyAccount 同字段口径，净敞口复用同一个函数"""
    entity_id: str
    ccy: str
    balance: float
    outflow_30d: float
    safety_buffer: float
    fx_to_usd: float
    expected_inflow_30d: float = 0.0
    stock_occupancy: float = 0.0


# ── R38 补强 ①：头寸与今日可划走现金是两个量，算成一个就会双向出错 ──────────────

def net_exposure(row) -> float:
    """净敞口（本币）= 余额 + 30d 预期流入 − 30d 流出 − 备货占用 − 安全垫"""
    return (row.balance + row.expected_inflow_30d - row.outflow_30d
            - row.stock_occupancy - row.safety_buffer)


def free_cash_today(row) -> float:
    """今天真正能划走的现金：已到账、且没被备货承诺锁定的部分；未到账回款不给出款额度"""
    return row.balance - row.stock_occupancy


def sweepable_local(row) -> float:
    """可扫荡额 = min(净敞口, 今日可用现金)。上界取小，是因为两个量的错法相反：
    只看净敞口会把未到账回款扫走，只看现金会忽略未来 30 天还要付的经营流出。"""
    return min(net_exposure(row), free_cash_today(row))


def plan_liquidity_sweep(accounts: List[CurrencyAccount], min_sweep_usd: float = 5000.0) -> Dict[str, object]:
    sweeps = []
    shortfalls = []   # R38 补强：净敞口为负是资金缺口，必须显式列出，不能与「不够归集门槛」混成一格
    total_usd_freed = 0.0
    for a in accounts:
        exposure = net_exposure(a)
        free = free_cash_today(a)
        net_surplus = sweepable_local(a)
        surplus_usd = net_surplus * a.fx_to_usd
        if exposure < 0:
            shortfalls.append({"ccy": a.ccy, "net_exposure_local": round(exposure, 2),
                               "gap_usd": round(abs(exposure) * a.fx_to_usd, 2)})
        if surplus_usd >= min_sweep_usd:
            sweeps.append({"ccy": a.ccy, "sweep_local": round(net_surplus, 2), "sweep_usd": round(surplus_usd, 2),
                           "net_exposure_local": round(exposure, 2), "free_cash_local": round(free, 2),
                           "cap": "free_cash" if free < exposure else "net_exposure"})
            total_usd_freed += surplus_usd
    return {"sweeps": sweeps, "total_usd_freed": round(total_usd_freed, 2),
            "shortfall_ccys": shortfalls}


# ── R38 补强 ②：多实体资金头寸视图（与关联交易抵消卡合并，互链见 ④）────────────────

def multi_entity_position_view(rows: List[EntityPositionRow]) -> Dict[str, object]:
    """各实体一行净敞口：备货占用 stock_occupancy 由关联卡的 stock_cash_occupancy() 按买方实体供给"""
    entities = []
    total_usd = 0.0
    for r in sorted(rows, key=lambda x: (x.entity_id, x.ccy)):
        exposure = net_exposure(r)
        exposure_usd = exposure * r.fx_to_usd
        total_usd += exposure_usd
        entities.append({
            "entity_id": r.entity_id, "ccy": r.ccy,
            "net_exposure_local": round(exposure, 2),
            "net_exposure_usd": round(exposure_usd, 2),
            "sweepable_usd": round(sweepable_local(r) * r.fx_to_usd, 2),
            "status": "SHORTFALL" if exposure < 0 else "SURPLUS",
        })
    return {"entities": entities,
            "group_net_usd": round(total_usd, 2),
            "shortfall_entities": [e["entity_id"] for e in entities if e["status"] == "SHORTFALL"]}


def run_demo():
    accts = [
        CurrencyAccount("EUR", balance=120000.0, outflow_30d=35000.0, safety_buffer=20000.0, fx_to_usd=1.08,
                        expected_inflow_30d=48000.0, stock_occupancy=30000.0),
        CurrencyAccount("GBP", balance=18000.0, outflow_30d=12000.0, safety_buffer=5000.0, fx_to_usd=1.27,
                        expected_inflow_30d=2000.0, stock_occupancy=4000.0),  # 计入备货占用后由小额富余翻成净短头
        CurrencyAccount("JPY", balance=8500000.0, outflow_30d=2000000.0, safety_buffer=1500000.0, fx_to_usd=0.0066,
                        expected_inflow_30d=1200000.0, stock_occupancy=2500000.0),
    ]
    print("Cross-Currency Liquidity Sweep Optimizer — 多币种资金池归集")
    res = plan_liquidity_sweep(accts)
    print(f"  -> {res}")
    assert [s["ccy"] for s in res["sweeps"]] == ["EUR", "JPY"]
    assert len(res["sweeps"]) == 2
    assert res["total_usd_freed"] > 100000.0
    assert [s["sweep_local"] for s in res["sweeps"]] == [83000.0, 3700000.0]
    assert [s["cap"] for s in res["sweeps"]] == ["net_exposure", "net_exposure"]
    assert [x["ccy"] for x in res["shortfall_ccys"]] == ["GBP"]
    assert res["shortfall_ccys"][0]["gap_usd"] == 1270.0


def run_entity_view_demo():
    """多实体头寸视图（②场景补强的数字）：US-SUB 的备货占用 16400 取自关联卡
    stock_cash_occupancy() 的 entity_cash_occupied（转让价口径），不是合并后的集团成本口径。"""
    rows = [
        EntityPositionRow("CN-MAIN", "CNY", balance=150000.0, outflow_30d=90000.0, safety_buffer=30000.0,
                          fx_to_usd=0.14, expected_inflow_30d=60000.0, stock_occupancy=45000.0),
        EntityPositionRow("HK-MAIN", "USD", balance=42000.0, outflow_30d=28000.0, safety_buffer=10000.0,
                          fx_to_usd=1.0, expected_inflow_30d=15000.0),
        EntityPositionRow("US-SUB", "USD", balance=80000.0, outflow_30d=1000.0, safety_buffer=5000.0,
                          fx_to_usd=1.0, expected_inflow_30d=40000.0, stock_occupancy=16400.0),
        EntityPositionRow("DE-SUB", "EUR", balance=12000.0, outflow_30d=26000.0, safety_buffer=5000.0,
                          fx_to_usd=1.08, expected_inflow_30d=9000.0, stock_occupancy=8000.0),
    ]
    print("多实体资金头寸视图 — 净敞口 = 余额 + 预期流入 − 流出 − 备货占用 − 安全垫")
    view = multi_entity_position_view(rows)
    for e in view["entities"]:
        print(f"  -> {e['entity_id']:<8} {e['ccy']} 净敞口 {e['net_exposure_usd']:>10} "
              f"可扫荡 {e['sweepable_usd']:>10} {e['status']}")
    print(f"  -> 集团净敞口 {view['group_net_usd']} | 缺口实体 {view['shortfall_entities']}")
    assert [e["entity_id"] for e in view["entities"]] == ["CN-MAIN", "DE-SUB", "HK-MAIN", "US-SUB"]
    assert view["group_net_usd"] == 103460.0
    assert view["shortfall_entities"] == ["DE-SUB"]
    assert view["entities"][3]["sweepable_usd"] == 63600.0   # 被余额−备货占用上界卡住，不是净敞口 97600
    neg = plan_liquidity_sweep([CurrencyAccount("GBP", 18000.0, 12000.0, 5000.0, 1.27, 2000.0, 4000.0)])
    assert neg["sweeps"] == [] and [x["ccy"] for x in neg["shortfall_ccys"]] == ["GBP"]


# ─── R38 fixture：输入 → 期望输出，断言兜底 ───────────────────────────────────

def as_account(row: EntityPositionRow) -> CurrencyAccount:
    """同一行数据在「币种账户」与「实体头寸」两种视图间复用，避免测试里手抄字段"""
    return CurrencyAccount(row.ccy, row.balance, row.outflow_30d, row.safety_buffer, row.fx_to_usd,
                           row.expected_inflow_30d, row.stock_occupancy)


def test_position_and_free_cash():
    """fixture（最小样例，输入 → 期望输出），对应 ③ 下方「R38 fixture 样例」表 F1–F5：

    F1 US-SUB 余额 80000 / 预期流入 40000 / 流出 1000 / 备货占用 20000 / 安全垫 5000
       → 净敞口 94000（多头寸），今日可扫荡 60000（被 余额−备货占用 卡住），旧口径会归集 74000 → 超扫 14000
    F2 预付备货：余额 8000 / 流入 40000 / 流出 1000 / 备货占用 20000 / 安全垫 0
       → 净敞口 +27000（30 天不缺钱）但今日可用 −12000 → 不进 sweeps、也不报缺口
    F3 门槛：F1 可扫荡 60000 → min_sweep_usd=70000 时不进 sweeps 也不报缺口；min_sweep_usd=60000（含等号）恰好入选且 cap=free_cash
    F4 口径对照：同一实体备货占用取 16400（转让价）vs 14000（集团成本）→ 可扫荡差恰为 URP 2400
    F5 视图：四实体 → 集团净敞口 103460.0，缺口实体 ["DE-SUB"]，DE-SUB 净敞口 −19440.0
    """
    f1 = EntityPositionRow("US-SUB", "USD", balance=80000.0, outflow_30d=1000.0, safety_buffer=5000.0,
                           fx_to_usd=1.0, expected_inflow_30d=40000.0, stock_occupancy=20000.0)
    assert net_exposure(f1) == 94000.0
    assert free_cash_today(f1) == 60000.0
    assert sweepable_local(f1) == 60000.0
    legacy = f1.balance - f1.outflow_30d - f1.safety_buffer          # 首轮口径（漏两项）
    assert legacy == 74000.0 and legacy - sweepable_local(f1) == 14000.0

    f2 = EntityPositionRow("US-PREPAID", "USD", balance=8000.0, outflow_30d=1000.0, safety_buffer=0.0,
                           fx_to_usd=1.0, expected_inflow_30d=40000.0, stock_occupancy=20000.0)
    assert net_exposure(f2) == 27000.0 and sweepable_local(f2) == -12000.0
    res2 = plan_liquidity_sweep([as_account(f2)])
    assert res2["sweeps"] == [] and res2["shortfall_ccys"] == []   # 头寸为正、现金为负：既不归集也不算缺口

    res3 = plan_liquidity_sweep([as_account(f1)], min_sweep_usd=70000.0)
    assert res3["sweeps"] == [] and res3["shortfall_ccys"] == []   # 够不上门槛 ≠ 缺口
    res3b = plan_liquidity_sweep([as_account(f1)], min_sweep_usd=60000.0)
    assert len(res3b["sweeps"]) == 1 and res3b["sweeps"][0]["cap"] == "free_cash"   # 门槛含等号；上界由现金决定

    f4_group = EntityPositionRow("US-SUB", "USD", balance=80000.0, outflow_30d=1000.0, safety_buffer=5000.0,
                                 fx_to_usd=1.0, expected_inflow_30d=40000.0, stock_occupancy=14000.0)
    f4_entity = EntityPositionRow("US-SUB", "USD", balance=80000.0, outflow_30d=1000.0, safety_buffer=5000.0,
                                  fx_to_usd=1.0, expected_inflow_30d=40000.0, stock_occupancy=16400.0)
    assert sweepable_local(f4_group) - sweepable_local(f4_entity) == 2400.0   # 用集团口径当备货占用会多扫走 URP
    assert net_exposure(f4_group) - net_exposure(f4_entity) == 2400.0

    view = multi_entity_position_view([f1, f2, f4_entity])
    assert [e["entity_id"] for e in view["entities"]] == ["US-PREPAID", "US-SUB", "US-SUB"]
    assert view["shortfall_entities"] == []                        # 两行净敞口都为正 → 报"今天付不出"而非"缺钱"
    assert view["entities"][0]["sweepable_usd"] == -12000.0        # 负可扫荡 = 今日现金缺口，与 SHORTFALL 是两条警报
    assert view["group_net_usd"] == 218600.0                       # 94000 + 27000 + 97600（fx=1.0）
    print(f"[✓] R38 头寸/可用现金分离: F1 净敞口 {net_exposure(f1)} 可扫荡 {sweepable_local(f1)} "
          f"(旧口径 {legacy}, 超扫 {legacy - sweepable_local(f1)})")
    print(f"[✓] R38 预付备货否掉归集: F2 净敞口 {net_exposure(f2)} 可扫荡 {sweepable_local(f2)}")
    print(f"[✓] R38 口径差=URP: 集团−实体 可扫荡差 {sweepable_local(f4_group) - sweepable_local(f4_entity)}")
    print(f"[✓] R38 三实体视图: 缺口 {view['shortfall_entities']} 集团净敞口 {view['group_net_usd']}")


if __name__ == "__main__":
    run_demo()
    run_entity_view_demo()
    test_position_and_free_cash()
    print("[✓] Cross-Currency Liquidity Sweep Optimizer 测试通过")
```

### R38 fixture 样例（输入 → 期望输出）

实体口径行（②场景补强的 US-SUB 数字，`fx_to_usd=1.0`）；「旧口径」= 首轮 `balance − outflow_30d − safety_buffer`。

| # | 输入（余额 / 预期流入 / 流出 / 备货占用 / 安全垫） | 净敞口 | 今日可扫荡 | 期望判定 |
|---|---|---|---|---|
| F1 | 80000 / 40000 / 1000 / **20000** / 5000 | **94000** | **60000**（被 `余额−备货占用` 卡住） | 旧口径归集 74000 → **超扫 14000**，正是备货款到期缺口 |
| F2 | 8000 / 40000 / 1000 / **20000** / 0 | 27000（正） | **−12000** | **0 归集**且**不算缺口**：现金已被预付备货占走，未到账回款不给出款额度 |
| F3 | 同 F1，门槛分别取 `70000` / `60000` | 94000 | 60000 | 取 70000 → 不进归集也不进缺口（「够不上门槛」≠「在流血」）；取 60000 → **含等号恰好入选**且 `cap=free_cash` |
| F4 | 同 F1 但备货占用取 14000（集团成本口径）vs 16400（转让价口径） | 100000 / 97600 | 66000 / **63600** | 可扫荡差 **恰等于 URP 2400**；取合并口径即多扫走加成那笔现金 |
| F5 | 四实体视图 CN-MAIN / DE-SUB / HK-MAIN / US-SUB | 集团 **103460.0** | — | 按 `entity_id` 升序；`shortfall_entities = ["DE-SUB"]`（净敞口 −19440.0） |

## R38 补强复跑记录（U-12 · 席位 `AGT-041` · 2026-12-18）

- **抽取方式**：③ 代码块原样抽出存 `tmp/scratch/r38-u12/card-code-cross-currency-liquidity-sweep-u12.py`（204 行，文件名带本项 id 后缀防并行覆写；tmp 产物不入库，③ 是代码真值），三跑命令 `python3 -I -W error`（原写的 `-X hashseed=<1|7|42>` 钉不住盐，见下条），Python 3.12.13。
- **哈希口径如实记**：`-I` 已隐含 `-E`（环境变量与脚本目录均不进 `sys.path`）。本机实测 CPython 3.12.13 不识别 `-X hashseed=N`，`-X hash_seed=N` 同样不识别——未知 `-X` 键被**静默接受**、只落进 `sys._xoptions`、退出码 0，字符串哈希仍每进程随机，所以这两种 `-X` 写法都钉不住盐，这三跑实际跑在**随机盐**下而非定盐。真定盐写法是去掉 `-I` 改用 `-S`（跳 site 但保留环境变量）：`PYTHONHASHSEED=1/7/42 python3 -S -W error` 三跑 stdout MD5 均为 `060ec61cc0b93dfcbb57968329acd433`，与随机盐三跑逐字节一致——口径是**输出与哈希盐无关**，不是三颗种子一致。本卡 ③ 全程不用内建 `hash()`、不裸遍历 set（实体视图显式 `sorted(rows, key=…)`、缺口/归集都是 list 插入序），随机盐下也逐字节稳定。
- **三 seed 结果**：退出码 `0 / 0 / 0`，stderr 三段均 0 字节（`-W error` 下无告警），stdout MD5 三跑均为 `060ec61cc0b93dfcbb57968329acd433`（逐字节一致，定盐扫描同值），末行均为 `[✓] Cross-Currency Liquidity Sweep Optimizer 测试通过`。
- **分支咬住**（变异实测 `tmp/scratch/r38-u12/mutants-u12.py`，本卡 12 体全部杀死）：M1「净敞口漏算预期流入（=还原首轮旧口径）」→ 被 F1 断言 `net_exposure == 94000` 杀；M2「漏算备货占用」→ 被 F1/F4 杀；M3/M5「可扫荡不设现金上界 / 取 max」→ 被 F1 `60000` 与 `cap` 标签杀；M4「今日可用现金忽略备货占用」→ 被 F2 `−12000` 杀；M6/M7「缺口判据错用可用现金 / 方向反」→ 被 GBP `gap_usd=1270` 与 F2「既不归集也不算缺口」杀；M8「视图不排序」→ 被实体键序断言杀；M9「cap 标签反」→ 被 F3 边界（门槛取 60000 含等号入选且 `cap=free_cash`）杀；M10「门槛严格大于」→ 同一 F3 边界杀；M11「缺口不取绝对值」→ 被 `1270.0` 正数断言杀；M12「status 用可扫额判」→ 被 DE-SUB `SHORTFALL` 杀。
- **未做/留痕**：备货占用的采购订单未付额与预期流入的回款预测在本卡里仍是入参（对接面记在 ⑤ 实施难度）；真实银行流水与外管申报口径未跑。两卡互链：[[Skill-Intercompany-Transfer-Pricing-Elimination]] 的 `stock_cash_occupancy()` 是本视图 `stock_occupancy` 的供数方（转让价口径），其复跑记录在关联卡内，口径对账恒等式两边各自钉死（本卡 F4 / 关联卡 G5，差 2400.0 双向锁定）。

---

## ④ 技能关联

- **上游协同**：[[Skill-Dynamic-Early-Payment-Discount-AP]]（归集后的美元/人民币用于吃下高回报早付折扣）
- **合并件（R38 / U-12）**：[[Skill-Intercompany-Transfer-Pricing-Elimination]] — 两卡合成一张多实体头寸件：本卡 ③ 的 `EntityPositionRow.stock_occupancy` 取该卡 `stock_cash_occupancy()[entity]["entity_cash_occupied"]`（**转让价口径**），不是 `group_cost_occupied`；取错口径会把该批存货的 URP 当成可归集富余（fixture F4 实测差 \$2,400）。净敞口口径两边同式：`余额 + 预期流入 − 流出 − 备货占用 − 安全垫`
- **口径来源（R38 / U-12）**：[[Skill-Operating-Cash-Flow-Forecast]]（`expected_inflow_30d` 必须由回款/现金流预测给出并按到账日打折，不能拿上月实际回款硬编——预期流入只参与头寸判断、不参与今日出款额度，见 ③ `free_cash_today`）
- **协同岗位**：`AGT-040`（清账）↔ `AGT-042`（司库税务）↔ `AGT-041`（守金 · 经营财务与资金，本卡 R38 补强席位）
- **延伸参考**：[[Skill-Multicurrency-FX-Hedging]]（大额远期外汇风险对冲）

---

## ⑤ 商业价值评估

- **适用优先级**：补厚 `TP-04`（资金池与外汇流动性），减少无谓双边换汇损耗。
- **预期价值**：先同币种自然对冲再按最小归集批归集，兼顾资金效率与汇兑成本控制。
- **补强增量（R38 / U-12）**：把「净敞口」与「今日可扫荡」拆成两个量后，直接后果是**少扫**——② 场景里那笔 \$7.4 万归集被压到 \$6.0 万（少 \$1.4 万在境外待命）。省下来的不是汇损而是**违约与二次购汇**：一次超扫要临时购汇补回，按 0.9% 点差 + 一次外管申报估 **\$150–400/次**（业务假设），真正的损失在备货延后 6 天的断货风险，按单主力 SKU 断货一周日均毛利 380 元 × 20 个 SKU 估 **5–8 万元/次**，保守取 1 次/年。多实体视图本身的收益是把 4 主体 × 3 币种头寸从人工汇总（估 2 人日/月）压到出表（0.2 人日/月）→ 年省约 21.6 人日 ≈ **1.3 万元**。三项口径独立：超扫避免额与首轮「减少双边换汇损耗」不重叠（那是省点差、这是防违约），但断货损失与关联卡的存货类估算可能重叠，落地时须与 `AGT-040` 对齐一次归因口径。
- **实施难度**：⭐⭐☆☆☆（对接各收款平台与银行账户每日余额即可计算）→ 补强后升为 **⭐⭐⭐☆☆**：新增两项输入都不是银行流水能直接给的——`expected_inflow_30d` 要接回款/现金流预测并做到账日口径，`stock_occupancy` 要接采购订单未付额与关联卡 `stock_cash_occupancy()` 的转让价占用；数据源各加一路对接，估 3–4 人日 + 一轮与采购/关务的对账。
