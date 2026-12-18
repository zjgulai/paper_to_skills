---
title: Inventory Write-Down Impairment — 滞销库存减值准备与最优计提时机
doc_type: knowledge
module: 23-运营财务
topic: inventory-write-down-impairment
status: stable
created: 2026-07-17
updated: 2026-10-02
owner: self
source: human+ai
roadmap_phase: phase3
expert_seats:
  - AGT-003
expert_seats_source: "biz_map.role_fallback_agt（Round 39 派生：role_basis=confirmed 且 role_node 非 UNMAPPED；显式 expert_seats 优先，本批不覆盖）"
---

# Skill Card: 库存减值准备 — 账龄只决定谁先复评，不决定计提多少

> **依据**：IAS 2 / 企业会计准则第 1 号——存货：存货按**成本与可变现净值孰低**计量，
> NRV = 预计售价 − 尚需完工成本 − 销售费用；以前减记的影响消失时可在**原已计提金额内转回**
> | **桥梁**: 04-供应链 ↔ SA-02 库存策略 ↔ TP-06 成本利润贡献 ↔ 23-运营财务
> **类型**: 业务规则型（非论文萃取）
> **反直觉来源**：滞销库存管理里最常见的错法，是拿**账龄分档比例**直接算减值。
> 它看起来像准则，其实是把两个不同的问题混在一起：
> **账龄决定谁先复评，NRV 才决定计不计、计多少**。③ 用同一批数据把两条路径的差别测出来。

---

## ① 算法原理

### 核心公式

```
NRV      = 预计售价 − 尚需完工成本 − 销售费用
应计提额 = max(0, 账面成本 − NRV)          # 每个批次单独算，不按品类平均
本期发生 = 应计提额 − 该批次累计已计提       # 只记差额
转回     = min(本期转回需求, 累计已计提)     # 上限＝已计提，不能借涨价把存货抬到成本以上
```

### 四条硬约束（③ 逐条断言）

| 约束 | 不满足时的后果 |
|---|---|
| **按批次算，不按品类合并** | 一个赚钱批次能掩盖一个亏本批次，减值整体被低估 |
| **重复评估必须幂等** | 同一批次被跑两次就重复计提，损益被多扣、税费口径连带失真 |
| **转回 ≤ 累计已计提** | 售价回升时把涨价全额计入，等于把存货记到成本以上（准则不允许） |
| **退货占用 / 已冻结批次移出计提队列** | 这些货已按退货损失口径处理过，再计提就是**双重扣损** |

### 账龄的正确用法

账龄分档（30-90 天 / 90-180 天 / >180 天）**只用来排复评顺序**和确定抽样频次。
一旦它被当成计提比例，就会出现两件荒谬的事：
临期但仍有毛利的奶粉不提减值（因为分档比例低），而早已亏本但账龄短的批次被强行计提。

### 输出

按批次的计提/转回流水（含账龄标签、金额、方向）+ 当期净发生额 + 更新后的台账。
净发生额是进损益的数，流水是给人复核的数——两者必须同时给。

---

## ② 母婴出海应用案例

### 场景 A：临期奶粉与辅食的季末复评

**痛点**：季末一次性"按账龄提 10%"，导致真正亏本的批次提得不够、只是慢销但仍有毛利的批次被多提；
下季度卖掉了又要冲回，损益表上一片波动，运营也不信财务数。

**做法**：批次级 NRV 复评（预计到手售价 − 平台费与尾程运费 − 尚需贴标/合装成本），
只记差额；账龄只决定复评顺序（>180 天先做），转回严格限制在累计已计提内。

**量化产出**：③ 实测单季净发生额 243（首批 33 + 210，另一批次 NRV 高于成本不提），
重复跑第二遍发生额为 0（幂等）；后续价格回升只转回 33，不会把存货抬到成本以上。

### 场景 B：退时尚婴儿车与季节品的最优处置时机

**痛点**：滞销推车是"打折清、退仓、还是计提"三选一，每次靠开会拍。

**做法**：把三个路径写进同一模型——折扣（NRV 变化）、退仓/退货（移出计提队列、走退货成本口径）、
计提（差额进损益）；复评时点绑定促销与换季节点，
③ 里的"退货占用批次移出队列"就是防止同一条货被扣两次损失的那道闸。

**量化产出**：决策有了同一张对比表；"清货 + 计提"重复计入的问题在流程上被堵住。

---

## ③ 代码模板

```python
def nrv(expected_price, finish_cost, selling_cost):
    """可变现净值 = 预计售价 − 尚需完工成本 − 销售费用。"""
    return expected_price - finish_cost - selling_cost


def evaluate(batches, ledger, aging_bands):
    """按批次重估：只记差额，不重复计提；转回不得超过该批次累计已计提。

    aging_bands 只决定"谁先复评"的排序，绝不充当计提比例——
    账龄长不等于必然减值，减值只由 NRV 与账面成本的差额决定。
    """
    moves, total = [], 0.0
    for b in batches:
        key = b["batch"]
        prev = ledger.get(key, {"cost": b["cost"], "provision": 0.0})
        need = max(0.0, prev["cost"] - nrv(b["expected_price"], b["finish_cost"], b["selling_cost"]))
        delta = round(need - prev["provision"], 2)
        if delta > 0:
            moves.append({"batch": key, "action": "计提", "amount": delta, "age_band": b["age_band"]})
        elif delta < 0:
            reversal = min(-delta, prev["provision"])          # 转回上限＝已计提额
            moves.append({"batch": key, "action": "转回", "amount": round(-reversal, 2), "age_band": b["age_band"]})
            delta = -reversal
        prev["provision"] = round(prev["provision"] + delta, 2)
        total += delta
        ledger[key] = prev
    return moves, round(total, 2), ledger


def freeze_for_return(ledger, returns_reserved):
    """退货占用与已冻结批次不可再次计提：它们已按退货损失口径处理过，重复计提＝双重扣损。"""
    return {k: v for k, v in ledger.items() if k not in returns_reserved}


def run_demo():
    batches = [
        {"batch": "B-formula", "cost": 120.0, "expected_price": 95.0, "finish_cost": 0.0,
         "selling_cost": 8.0, "age_band": "90-180天"},
        {"batch": "B-stroller", "cost": 800.0, "expected_price": 1200.0, "finish_cost": 50.0,
         "selling_cost": 120.0, "age_band": "30-90天"},
        {"batch": "B-carseat", "cost": 450.0, "expected_price": 300.0, "finish_cost": 20.0,
         "selling_cost": 40.0, "age_band": ">180天"},
    ]
    ledger, bands = {}, {"30-90天": 1, "90-180天": 2, ">180天": 3}

    m1, t1, ledger = evaluate(batches, ledger, bands)
    assert {x["batch"] for x in m1 if x["action"] == "计提"} == {"B-formula", "B-carseat"}, m1
    assert abs(ledger["B-formula"]["provision"] - 33.0) < 1e-9        # 120 − (95−0−8)
    assert abs(ledger["B-carseat"]["provision"] - 210.0) < 1e-9       # 450 − (300−20−40)
    assert "B-stroller" not in [x["batch"] for x in m1], "NRV 高于成本不得计提"

    m2, t2, ledger = evaluate(batches, ledger, bands)
    assert m2 == [] and t2 == 0.0, f"同一批次重复评估必须幂等，否则损益被重复扣：{m2}"

    rebound = [dict(batches[0], expected_price=140.0, selling_cost=5.0)]
    m3, t3, ledger = evaluate(rebound, ledger, bands)
    assert m3[0]["action"] == "转回" and abs(m3[0]["amount"] + 33.0) < 1e-9, \
        f"转回上限是累计已计提 33，不能把涨价全额计入：{m3}"

    deeper = [dict(batches[0], expected_price=60.0)]
    _, _, ledger = evaluate(deeper, ledger, bands)
    assert abs(ledger["B-formula"]["provision"] - 68.0) < 1e-9, \
        f"再次跌价时按差额累计（120 − (60−0−8) = 68）：{ledger['B-formula']['provision']}"

    assert set(freeze_for_return(ledger, {"B-carseat"})) == {"B-formula", "B-stroller"}, \
        "退货占用批次须退出计提队列，避免双重扣损"
    assert sorted(batches, key=lambda b: -bands[b["age_band"]])[0]["batch"] == "B-carseat", \
        "账龄决定复评顺序，不决定金额"

    print(f"[✓] 库存减值测试通过（首轮计提 {[round(x['amount'],2) for x in m1]}、净发生 {t1}；"
          f"重复评估幂等（0 变动）；价格回升只转回 {abs(m3[0]['amount'])}＝累计已计提而非全额；"
          f"再跌至 NRV 52 时累计提至 68；NRV 高于成本的批次不提；退货占用批次移出队列）")


if __name__ == "__main__":
    run_demo()
```

**接真实数据时**：`expected_price` 用**预计到手价**（扣平台佣金与尾程），
`selling_cost` 含履约与退货预期成本；两套口径最容易造成"提了 3 个季度发现提多了"。

---

## ④ 技能关联

- **前置**：[[Skill-Inventory-Health-Aging-Attribution]]（账龄与滞销识别提供复评顺序与候选批次）
- **可组合**：[[Skill-Markdown-Clearance-Auto-Trigger]]（先算减值，再决定清货折扣是否更划算）
- **可组合**：[[Skill-SKU-Level-PL-Dashboard]]（同一批次成本口径必须与 P&L 一致，否则两处对不上）
- **延伸**：[[Skill-Cash-Conversion-Cycle-Optimization]]（计提不动现金但影响资金占用与授信口径）

---

## ⑤ 商业价值评估

- **ROI 预估**（假设性测算，金额取决于库存结构与处置渠道）：
  - 季末一次性"按账龄比例提"改为批次级 NRV，消除多提与少提双向误差；
    按 ¥500 万库存、原做法整体偏差 ±20% 估算，**损益与税费口径修正空间 ¥20~40 万**；
  - 幂等与退货占用移出，避免同一批货被扣两次损失（本卡实测的正是这类错）；
  - 转回上限防止"靠涨价把存货抬到成本以上"，减少审计调整；
  - **年化综合 ROI：¥12~30 万**（主要为合规与资金占用改善，非直接增收）
- **实施难度**：⭐⭐⭐☆☆（规则本身简单，难在拿到**预计到手价**与**批次级成本**这两个口径）
- **优先级**：⭐⭐⭐⭐☆（母婴类目临期与换季集中，季末必做；不做就会年年"手工大调整"）
