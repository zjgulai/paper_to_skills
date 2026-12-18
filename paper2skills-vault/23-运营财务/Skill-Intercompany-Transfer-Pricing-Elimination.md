---
title: Intercompany Transfer Pricing Elimination — 跨境多主体关联交易抵消与转移定价核对
doc_type: knowledge
module: 23-运营财务
topic: intercompany-transfer-pricing-elimination
status: stable
created: 2026-12-01
updated: 2026-12-18
owner: self
source: arxiv:1901.03843
roadmap_phase: phase4
expert_seats: ["AGT-041"]
---

# Skill Card: Intercompany Transfer Pricing Elimination — 关联交易抵消与转移定价核对

> **论文**：Fuzzy Profit Shifting: A Model for Optimal Tax-induced Transfer Pricing with Fuzzy Arm's Length Parameter (2019)
> **arXiv**：1901.03843 | **桥梁**: 23-运营财务 ↔ 21-合规决策 | **类型**: 合并报表与税务合规
> **核心价值**：自动匹配集团内部“国内主体→香港/美国/欧洲子公司”的内部采购与服务往来，校验是否落在独立交易原则（Arm's Length）合理加成区间内，并生成合并报表内部抵消分录与未实现毛利（URP）调整额，补齐 `TP-07`。

---

## ① 算法原理

### 核心思想

跨境母婴企业通常采用“国内主体采购/研发 → 香港主体结算 → 欧美主体本地销售”架构。合并报表时必须解决两件事：

```
1. 独立交易加成校验 (Arm's Length Range):
   Markup = (IC_Price - Cost) / Cost ∈ [Markup_low, Markup_high]
   若越界 → 触发转移定价合规预警

2. 内部往来对账与未实现毛利抵消 (URP Elimination):
   - 核对卖方内部收入 == 买方内部成本（剔除汇率折算差）
   - 期末尚未对外售出的内部库存对应的内部加成毛利，必须在合并层予以抵消:
     URP_Elimination = Ending_IC_Inventory_Qty * (IC_Price - Group_Cost)
```

### R38 补强（U-12）：抵消口径 ≠ 头寸口径——期末内部存货是买方实体的备货占用

合并抵消算的是**集团报表**上的数，实体账户动的是**转让价**上的钱，两者差一份 markup：

```
买方实体期末内部存货占用的现金（喂给流动性卡的"备货占用"）:
  Entity_Cash_Occupied = Σ Ending_IC_Inventory_Qty * IC_Price        ← 实体真实现金流出
  Group_Cost_Occupied  = Σ Ending_IC_Inventory_Qty * Group_Cost      ← 抵消后的集团成本，只用于报表
  Entity_Cash_Occupied − Group_Cost_Occupied = URP（同一批存货）
```

这条边界是两卡合并的关键，方向不能搞反：

1. **备货占用必须取实体（转让价）口径**。若把合并抵消后的集团成本当成子公司的现金占用去算净敞口，`IC_Price − Group_Cost` 那一份加成就被漏掉了——账面算出子公司还有 \$2,400 富余可以归集回境内，实际那笔钱要在结算日付给香港主体。抵消越"干净"，头寸越"虚胖"。
2. **内部往来应收不是可自由动用的现金**。子公司的净敞口里加上"香港主体欠我的 \$X"，钱并不在账户上；跨境资金池在多数辖区还受独立交易条款与本地资本管制约束，内部往来轧差净额不能直接当扫荡额度。所以本卡只向头寸视图输出**占用（负项）**，不输出内部应收（正项）——后者要走 ④ 的资金池协议口径。
3. **加成越界（Arm's Length 预警）会连带放大现金占用**。同一批期末存货，加成从 12% 提到 30%，实体被占用的现金按转让价同步上涨——本卡的合规判定和头寸判定共享同一个输入，这是两者必须放在一起看的原因。

---

## ② 母婴出海应用场景

### 场景：集团多主体合并报表内部交易抵消与期末存货未实现毛利调整（`TP-07`）

**业务痛点**：年底或季度合并报表时，若美国子公司仓库里还有 \$20 万从香港主体购入的未售出安全座椅，直接加总两家报表会虚增集团收入与利润，且转移定价加成偏离合规区间易引发海关/税务稽查。

### 场景补强（R38 / U-12）：合并抵消做完就归集，把结算日要付给关联方的加成扫走（`TP-07` → `TP-04`）

**业务痛点**：美国子公司期末压在海外仓的内部存货 3 个批次（合计集团成本 \$14,000、转让价 \$16,400）。司库按合并报表口径做头寸，把子公司当成"只占用 \$14,000 备货资金"，算出 \$2,400 富余并归集回境内；结算日子公司要向香港主体付内部货款，账户差 \$2,400，只能让境内主体再购汇打回去——**为一次内部结算产生了一次跨境购汇点差和一次外管申报**，而这笔内部货款本来可以通过延后归集直接对冲掉。

**正确判定**：向头寸视图供给的备货占用取**转让价口径 \$16,400**（`stock_cash_occupancy()["US-SUB"]["entity_cash_occupied"]`），集团成本 \$14,000 只进抵消分录，不进现金计划；两者差额 \$2,400 恰为这批存货的 URP 抵消额，可用作两卡对账的恒等式。

### 3+50 岗位职责边界与不越权红线

- **主责岗位**：`AGT-040`（清账 · 结算与合并报表准备），协同 `AGT-045`（税务合规）、`AGT-041`（守金 · 经营财务与资金，接收本卡的期末存货备货占用作为多实体头寸视图输入）。
- **不越权红线（L4 人工门控）**：**关联交易转移定价基准区间设定与跨国税务申报调整必须由 L4 财务/税务负责人审批确认**，禁止自动修改正式发票单价或报关金额。

---

## ③ 代码模板

```python
"""
Intercompany Transfer Pricing Elimination
跨境多主体关联交易 Arm's Length 校验与未实现毛利 (URP) 抵消计算
"""
from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class IntercompanyLot:
    lot_id: str
    qty_shipped: int
    qty_ending_inv: int
    group_unit_cost: float
    ic_transfer_price: float
    buyer_entity: str   # R38 补强：备货占用必须落到买方实体，才能进多实体头寸视图


def evaluate_ic_elimination(
    lot: IntercompanyLot,
    markup_low: float = 0.05,
    markup_high: float = 0.18,
) -> Dict[str, object]:
    markup = (lot.ic_transfer_price - lot.group_unit_cost) / lot.group_unit_cost
    arm_length_ok = markup_low <= markup <= markup_high
    ic_revenue_elim = lot.qty_shipped * lot.ic_transfer_price
    urp_elim = lot.qty_ending_inv * (lot.ic_transfer_price - lot.group_unit_cost)
    return {
        "lot_id": lot.lot_id,
        "markup_pct": round(markup, 4),
        "arm_length_ok": arm_length_ok,
        "ic_revenue_to_eliminate": round(ic_revenue_elim, 2),
        "urp_inventory_to_eliminate": round(urp_elim, 2),
    }


# ── R38 补强 ①：期末内部存货 → 买方实体的备货占用（多实体头寸视图的输入）──────────

def stock_cash_occupancy(lots: List[IntercompanyLot]) -> Dict[str, Dict[str, float]]:
    """按买方实体汇总期末内部存货占用的现金。

    两个口径必须分开，流动性卡只认前者：
      entity_cash_occupied = qty_ending_inv * ic_transfer_price  实体账户结算日真要付的现金
      group_cost_occupied  = qty_ending_inv * group_unit_cost    合并抵消后的集团成本，只进报表
    差额 = 这批存货的 URP，用集团口径当头寸输入就会把加成那份现金当成可归集富余。
    """
    acc: Dict[str, Dict[str, float]] = {}
    for lot in lots:
        if lot.qty_ending_inv <= 0:      # 已对外售完 → 不再占用现金（内部收入抵消是另一件事，见 evaluate_ic_elimination）
            continue
        row = acc.setdefault(lot.buyer_entity, {"entity_cash_occupied": 0.0, "group_cost_occupied": 0.0})
        row["entity_cash_occupied"] += lot.qty_ending_inv * lot.ic_transfer_price
        row["group_cost_occupied"] += lot.qty_ending_inv * lot.group_unit_cost
    return {entity: {"entity_cash_occupied": round(v["entity_cash_occupied"], 2),
                     "group_cost_occupied": round(v["group_cost_occupied"], 2),
                     "urp_gap": round(v["entity_cash_occupied"] - v["group_cost_occupied"], 2)}
            for entity, v in sorted(acc.items())}


def run_demo():
    lots = [
        IntercompanyLot("IC-2026-Q4-A", qty_shipped=1000, qty_ending_inv=250, group_unit_cost=40.0, ic_transfer_price=44.8, buyer_entity="US-SUB"),
        IntercompanyLot("IC-2026-Q4-B", qty_shipped=500, qty_ending_inv=100, group_unit_cost=40.0, ic_transfer_price=52.0, buyer_entity="US-SUB"),
        IntercompanyLot("IC-2026-Q4-C", qty_shipped=300, qty_ending_inv=80, group_unit_cost=25.0, ic_transfer_price=28.0, buyer_entity="DE-SUB"),
    ]
    print("Intercompany Transfer Pricing Elimination — 合并抵消与定价核对")
    r1 = evaluate_ic_elimination(lots[0])
    r2 = evaluate_ic_elimination(lots[1])
    r3 = evaluate_ic_elimination(lots[2])
    print(f"  -> {r1}")
    print(f"  -> {r2}")
    print(f"  -> {r3}")
    assert r1["arm_length_ok"] is True and r1["urp_inventory_to_eliminate"] == 1200.0
    assert r2["arm_length_ok"] is False
    assert r3["arm_length_ok"] is True and r3["urp_inventory_to_eliminate"] == 240.0


# ─── R38 fixture：输入 → 期望输出，断言兜底 ───────────────────────────────────

def test_stock_occupancy_feed():
    """fixture（最小样例，输入 → 期望输出），对应 ③ 下方「R38 fixture 样例」表 G1–G4：

    输入  4 个内部批次：A(US-SUB, 期末 250 件, 成本 40 / 转让价 44.8)、B(US-SUB, 100 件, 40 / 52)、
          C(DE-SUB, 80 件, 25 / 28)、D(HK-SUB, 发货 200 件但期末 0, 30 / 36)；A+B 同主体、C/D 各另一主体。
    期望  键序 ["DE-SUB","US-SUB"]（D 不登记）：DE-SUB {2240.0 / 2000.0 / 240.0}、US-SUB {16400.0 / 14000.0 / 2400.0}；
          每实体 urp_gap == 该主体各批次 evaluate_ic_elimination 的 URP 之和（恒等式，绑住两函数口径）；
          US-SUB 的 entity_cash_occupied == 16400.0，正是关联卡头寸视图里 US-SUB 的备货占用输入；
          D 单独喂入 → {}，但其 ic_revenue_to_eliminate 仍为 7200.0（卖完不占现金 ≠ 不需抵消）；
          转让价从 28 抬到 32.5（加成越界）→ 同批存货现金占用 2240 → 2600；
          加成 2.5% 低于区间下限 → arm_length_ok=False（只判上限的写法会漏），该批 2050 / 2000 / gap 50.0；
          小数单价（成本 19.99 / 转让价 23.45 × 期末 3 件）→ 70.35 / 59.97 / gap 10.38（现算尾差被舍入掉）。
    """
    lots = [
        IntercompanyLot("IC-2026-Q4-A", qty_shipped=1000, qty_ending_inv=250, group_unit_cost=40.0,
                        ic_transfer_price=44.8, buyer_entity="US-SUB"),
        IntercompanyLot("IC-2026-Q4-B", qty_shipped=500, qty_ending_inv=100, group_unit_cost=40.0,
                        ic_transfer_price=52.0, buyer_entity="US-SUB"),
        IntercompanyLot("IC-2026-Q4-C", qty_shipped=300, qty_ending_inv=80, group_unit_cost=25.0,
                        ic_transfer_price=28.0, buyer_entity="DE-SUB"),
        IntercompanyLot("IC-2026-Q4-D", qty_shipped=200, qty_ending_inv=0, group_unit_cost=30.0,
                        ic_transfer_price=36.0, buyer_entity="HK-SUB"),
    ]
    occ = stock_cash_occupancy(lots)
    assert list(occ.keys()) == ["DE-SUB", "US-SUB"]              # 字典序；HK-SUB 期末售完 → 整条不登记
    assert occ["US-SUB"] == {"entity_cash_occupied": 16400.0, "group_cost_occupied": 14000.0, "urp_gap": 2400.0}
    assert occ["DE-SUB"] == {"entity_cash_occupied": 2240.0, "group_cost_occupied": 2000.0, "urp_gap": 240.0}
    assert "HK-SUB" not in occ

    # 恒等式：实体口径 − 集团口径 == 同主体 URP 抵消额之和（两卡对账的唯一绑法）
    for entity in occ:
        urp_sum = round(sum(evaluate_ic_elimination(l)["urp_inventory_to_eliminate"]
                            for l in lots if l.buyer_entity == entity), 2)
        assert occ[entity]["urp_gap"] == urp_sum

    # G4：期末库存 0 → 不占用现金，但内部收入抵消照常
    zero = [l for l in lots if l.buyer_entity == "HK-SUB"]
    assert stock_cash_occupancy(zero) == {}
    assert evaluate_ic_elimination(zero[0])["ic_revenue_to_eliminate"] == 7200.0
    assert evaluate_ic_elimination(zero[0])["urp_inventory_to_eliminate"] == 0.0

    # G3：加成抬到区间外（12% → 30%）时，合规预警与现金占用同向恶化，不是互不相干的两件事
    spiked = IntercompanyLot("IC-2026-Q4-E", qty_shipped=300, qty_ending_inv=80, group_unit_cost=25.0,
                             ic_transfer_price=32.5, buyer_entity="DE-SUB")
    r_spiked = evaluate_ic_elimination(spiked)
    occ_spiked = stock_cash_occupancy([spiked])
    assert r_spiked["arm_length_ok"] is False
    assert occ_spiked["DE-SUB"]["entity_cash_occupied"] == 2600.0            # 同一批存货多锁 360 现金
    assert occ_spiked["DE-SUB"]["entity_cash_occupied"] - occ["DE-SUB"]["entity_cash_occupied"] == 360.0

    # G6：加成低于区间下限（2.5% < 5%）——卖方留利过薄同样越界，只判上限的写法会漏
    thin = IntercompanyLot("IC-2026-Q4-F", qty_shipped=400, qty_ending_inv=50, group_unit_cost=40.0,
                           ic_transfer_price=41.0, buyer_entity="HK-SUB")
    r_thin = evaluate_ic_elimination(thin)
    assert r_thin["arm_length_ok"] is False and r_thin["markup_pct"] == 0.025
    assert stock_cash_occupancy([thin])["HK-SUB"]["urp_gap"] == 50.0

    # G7：小数单价——舍入是输出契约的一部分，整数单价下减法本来精确，测不出这条
    frac = IntercompanyLot("IC-2026-Q4-G", qty_shipped=12, qty_ending_inv=3, group_unit_cost=19.99,
                           ic_transfer_price=23.45, buyer_entity="HK-SUB")
    occ_frac = stock_cash_occupancy([frac])["HK-SUB"]
    assert occ_frac == {"entity_cash_occupied": 70.35, "group_cost_occupied": 59.97, "urp_gap": 10.38}
    assert (3 * 23.45 - 3 * 19.99) != occ_frac["urp_gap"]   # 现算尾差 10.379999999999995 必须被 round 掉
    print(f"[✓] 小数单价舍入: HK-SUB {occ_frac}")
    print(f"[✓] 备货占用按买方实体分组: {occ}")
    print(f"[✓] 实体−集团口径差 == URP 之和: "
          f"{[(e, occ[e]['urp_gap']) for e in sorted(occ)]}")
    print(f"[✓] 加成抬出区间同步抬升现金占用: DE-SUB 2240.0 -> {occ_spiked['DE-SUB']['entity_cash_occupied']}")


if __name__ == "__main__":
    run_demo()
    test_stock_occupancy_feed()
    print("[✓] Intercompany Transfer Pricing Elimination 测试通过")
```

### R38 fixture 样例（输入 → 期望输出）

| # | 输入 | 期望输出 | 钉住的分支 |
|---|---|---|---|
| G1 | A(US-SUB, 期末 250, 成本 40 / 转让价 44.8) + B(US-SUB, 100, 40 / 52) | `US-SUB = {entity 16400.0, group 14000.0, gap 2400.0}` | 同主体跨批次**累加**；gap == 两批 URP(1200+1200) |
| G2 | C(DE-SUB, 期末 80, 成本 25 / 转让价 28) | `DE-SUB = {entity 2240.0, group 2000.0, gap 240.0}`，键序 `["DE-SUB","US-SUB"]` | 按 `buyer_entity` **分组不串号** + 字典序（换排序即红） |
| G3 | E：同 C 但转让价抬到 32.5（加成 30%，越出 5%–18%） | `arm_length_ok=False` 且 `entity_cash_occupied` 2240 → **2600（+360）** | 合规判定与现金占用**共享同一输入**，markup 改一处两边同动 |
| G4 | D(HK-SUB, 发货 200 / 期末 0, 成本 30 / 转让价 36) | `stock_cash_occupancy([D]) == {}`，但 `ic_revenue_to_eliminate == 7200.0`、`urp == 0.0` | 卖完的批次**不占现金**却**仍要抵消收入**——两个抵消项不是一条判据 |
| G5 | 恒等式扫描（US-SUB / DE-SUB 各一行） | 每实体 `urp_gap` == 该主体逐批 `urp_inventory_to_eliminate` 之和 | 绑住新函数与首轮函数，任一边改公式即失败 |
| G6 | F(HK-SUB, 期末 50, 成本 40 / 转让价 41 → 加成 **2.5%**) | `arm_length_ok=False`、`markup_pct=0.025`、占用 `{2050.0, 2000.0, 50.0}` | 区间**下限**也判——越界方向与 G3 相反（利润留太少），只判上限的写法会漏 |
| G7 | G(HK-SUB, 期末 3, 成本 **19.99** / 转让价 **23.45**) | `{entity 70.35, group 59.97, gap 10.38}`，且 `gap != 现算值 10.379999999999995` | 单价带小数时舍入才是可观测契约——整数单价下减法本就精确，这条只能靠小数样例钉住 |

## R38 补强复跑记录（U-12 · 席位 `AGT-041` · 2026-12-18）

- **抽取方式**：③ 代码块原样抽出存 `tmp/scratch/r38-u12/card-code-intercompany-transfer-pricing-elimination-u12.py`（153 行，文件名带本项 id 后缀防并行覆写；tmp 产物不入库，③ 是代码真值），三跑命令 `python3 -I -W error`，Python 3.12.13。
- **哈希口径如实记**：`-I` 已隐含 `-E`。本机实测 CPython 3.12.13 既不识别 `-X hashseed=N` 也不识别 `-X hash_seed=N`，两者都是未知 `-X` 键，被**静默接受**、退出码 0，只落进 `sys._xoptions`，字符串哈希仍每进程随机 —— 两个写法都**钉不住种子**。真正定盐只能走环境变量：`PYTHONHASHSEED=1/7/42 python3 -S -W error`（去掉 `-I` 换 `-S`，否则 `-E` 把 `PYTHONHASHSEED` 屏蔽）。本轮随机盐三跑与该定盐三跑 stdout MD5 均为 `4c3f860aad6e7483e7bdfdab298ec4c1`，结论是**输出与哈希盐无关**，不是「三颗种子一致」。③ 全程不用内建 `hash()`，实体键序走 `sorted(acc.items())`、断言值全为字面量比对，随机盐下也逐字节稳定。
- **三 seed 结果**：退出码 `0 / 0 / 0`，stderr 三段均 0 字节，stdout MD5 三跑均为 `4c3f860aad6e7483e7bdfdab298ec4c1`（逐字节一致，定盐扫描同值），末行均为 `[✓] Intercompany Transfer Pricing Elimination 测试通过`。
- **分支咬住**（变异实测同 `tmp/scratch/r38-u12/mutants-u12.py`，本卡 8 体全部杀死）：M1「实体占用误用集团成本」→ 被 G1 `US-SUB=16400.0` 杀（正是两卡口径合流点）；M2「集团口径误用转让价（gap 归零）」→ 被 `group_cost_occupied=14000.0` 与 G5 恒等式杀；M3「占用按发货量而非期末库存」→ 被 G4/G1 杀；M4「期末售完批次仍登记 0 占用」→ 被 `"HK-SUB" not in occ` 杀；M5「实体键不排序」→ 被键序断言杀；M6「Arm's Length 只判上限不判下限」→ 被 G6（2.5% 低于下限）杀；M7「urp_gap 方向反」→ 被 G5 恒等式与 G1/G2 字面量杀；M8「urp_gap 不做舍入」首跑**存活**——整数单价下 `3*28−3*25` 现算本来就是精确的 int 值 240，等价变异体，无法用断言杀死；补 G7 小数单价样例（成本 19.99 / 转让价 23.45 × 3 件 → gap 10.38 而非现算尾差 10.379999999999995）后**全部杀死、0 存活**。
- **互链与对账**：`stock_cash_occupancy()[entity]["entity_cash_occupied"]`（转让价口径）是 [[Skill-Cross-Currency-Liquidity-Sweep-Optimizer]] ③ 头寸视图 `stock_occupancy` 的唯一供数方；关联卡 F4 断言口径差 2400.0 与本卡 G5 恒等式（gap == 逐批 URP 之和）双向锁定，任一边改公式即红。

---

## ④ 技能关联

- **前置衔接**：[[Skill-Automated-Month-End-Close-Accrual-Engine]]（各单体主体完成关账后进入合并抵消）
- **合并件（R38 / U-12）**：[[Skill-Cross-Currency-Liquidity-Sweep-Optimizer]] — 本卡 `stock_cash_occupancy()[entity]["entity_cash_occupied"]` 是该卡 `EntityPositionRow.stock_occupancy` 的直接输入（期末内部存货 = 买方实体的备货占用）。两卡合成一张多实体头寸件：**报表用集团成本口径、头寸用转让价口径**，混用即把 URP 当成可归集富余（本卡 fixture G1 实测 US-SUB 差 \$2,400）
- **边界提醒**：本卡只向头寸视图输出**占用（负项）**，不输出内部往来应收（正项）——内部应收不是可自由动用的现金，能否轧差入池取决于资金池协议与当地管制；关联卡的 ③ `free_cash_today()` 同样只认已到账现金，未到账回款不参与今日出款额度
- **协同岗位**：`AGT-040`（清账）↔ `AGT-045`（税务与海关合规）↔ `AGT-041`（守金 · 经营财务与资金，本卡 R38 补强席位，接走备货占用）
- **延伸参考**：[[Skill-VAT-GST-Compliance-Automation]]（多国流转税合规联动）

---

## ⑤ 商业价值评估

- **适用优先级**：补齐 `TP-07` 跨主体合并抵消与审计准备能力。
- **预期价值**：自动算出合并抵消分录与期末库存 URP 调整额，同时提前预警偏离独立交易区间的内部定价。
- **补强增量（R38 / U-12）**：把已有的期末内部存货明细多输出一份给司库（**取数成本近乎为零**——买方实体、期末数量、转让价本来就是做抵消分录时必须有的字段），换来两件事：
  - **防误归集**：口径取错时头寸被虚增的金额恰好等于 URP（本卡 fixture G1 为 \$2,400/批，规模放大后按 \$20 万期末内部存货 × 12% 加成估 **约 \$2.4 万** 被当成可扫富余），直接后果是结算日子公司付不出内部货款、境内再购汇打回，单次代价与关联卡 ⑤ 同源，**不重复计入两侧 ROI**。
  - **少一笔未申报的内部拆借**：子公司现金被归集走、结算日又由母公司垫回，实质上形成一笔无协议、无利息的内部资金往来，在多数辖区会被按独立交易原则调整利息——这条风险比点差损失更贵，且审计问询时没有底稿可答。
- **实施难度**：⭐⭐⭐☆☆（需统一集团内部采购批次成本与期末海外仓库存映射）；补强项本身不新增数据源（+0.5 人日输出接口），但**必须与 `AGT-041` 约定谁是口径真值**：本卡算的 URP/占用额以关账批次为准，月中司库跑数用的是未关账的临时值，两边对不上时以关账数回刷，差异要留痕而不是各自改各自的公式。
