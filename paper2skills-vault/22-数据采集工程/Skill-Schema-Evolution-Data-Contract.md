---
title: Schema Evolution &amp; Data Contract — 数据契约兼容性判定（向后兼容 vs 破坏性变更）
doc_type: knowledge
module: 22-数据采集工程
topic: schema-evolution-data-contract
status: stable
created: 2026-07-17
updated: 2026-10-04
owner: self
source: human+ai
roadmap_phase: phase3
---

# Skill Card: Schema Evolution &amp; Data Contract

> **依据**：数据契约（Data Contract）作为生产方与消费方之间显式接口协议的工程实践，兼容性判定规则按本卡 ③ 代码实测标定／**桥梁**: 22-数据采集工程 ↔ CVS-03（数据供给底座）／**类型**: 业务规则型（非论文萃取）
> **反直觉来源**：「加一个可选字段」与「把必填改成可选」在业务评审里常被当成同一类「放宽」，但对消费方前者是兼容、后者是破坏性变更；且同一个尾部追加字段，按名解析消费方无感，按位置解析消费方整体错位。
> **③ 实测**：4 字段契约上 3 个「看似无害」的变更里，判定器给出 **2 个 BREAKING + 1 个 COMPATIBLE**（仅尾部追加可选字段通过）。

## ① 算法原理

数据契约（Data Contract）是生产方与消费方之间的显式接口协议，定义字段类型、语义约束、SLA 与版本兼容规则。电商业务高速迭代，order/ad/inventory 的 schema 每周都在变，若不做兼容性判定，下游模型会**静默崩溃**——它不报错，只是把缺失字段读成 None、把错位列读成另一个字段，然后给出看起来正常、实际上完全错误的决策。

本卡把「schema 变更」映射为「对消费方的破坏性判定」。四类动作最容易被判错：

1. **新增字段**。若消费方按名解析（dict/JSON），**尾部追加一个可选字段是向后兼容的**；但同一个字段若被插在中间，按位置解析（固定列序 CSV、元组解包）的消费方后续列全部错位，是破坏性变更。**新增字段若被消费方按位置解析（而非按名）也会 BREAKING。**

2. **「加了可选字段」≠「把必填改成可选」**。前者对消费方是新增的可忽略信息，向后兼容；后者让一个原本必然存在的字段变得可能缺省，按存在性假设读取的下游会崩，是**破坏性变更**。反向把可选改成必填同样破坏——历史数据本就缺该字段。

3. **类型收窄**（int→str、float→int）会破坏反序列化与算术，必须判 BREAKING。

4. **删除字段**直接判 BREAKING。

判定器逐条输出变更种类与裁定，再按「取最坏」聚合为总体结论（任一 BREAKING 则整体 BREAKING）。

**③ 实测锚点**：在一个 4 字段契约（`order_id`/`sku`/`qty` 必填、`price` 可选）上构造 3 个「看起来都在加字段或放宽约束」的变更，判定器给出 **2 个 BREAKING + 1 个 COMPATIBLE**——只有**尾部追加**可选字段（按名解析）通过；**中间插入**可选字段（按位置解析）与**必填改可选**都被判 BREAKING。这两类正是最容易被评审放过、上线后让下游静默出错的动作；另有单点变更的实测：`order_id` int→str 判 BREAKING、删除 `price` 判 BREAKING。

## ② 母婴出海应用案例

**场景 A：SP-API 订单表新增 `promo` 字段插在中间 + `qty` 必填改可选**

- **业务问题**：Amazon SP-API 版本升级后，订单导出在 `sku` 与 `qty` 之间插入了一个 `promo` 字段，同时把 `qty` 从必填改成可选（部分退款单无数量）。下游补货模型按固定列序读取，插入字段后 `qty` 列被读成 `promo`，缺数量的退款单被读成 0 件。
- **数据要求**：新旧两版字段清单（名称 / 类型 / 是否必填）+ 消费方解析方式（按名 or 按位置）。
- **预期产出**：兼容性报告——`field_added_middle`（BREAKING）+ `presence_relaxed`（BREAKING），并给出「按名解析 + 尾部追加」的修订建议。
- **业务价值（口径：单次误判事件，按模型覆盖 SKU 数 × 单 SKU 日均误判损失的内部估算，非实测）**：避免补货模型列错位导致的一次性批量误补货，估算减损约 **8-15 万元/次**。

**场景 B：广告归因表 `ad_id` int→str 收窄、`channel` 删除**

- **业务问题**：跨平台广告归因表把 `ad_id` 由 int 改成 str（新平台 ID 含字母前缀），并删除了旧的 `channel` 列。下游归因 join 因类型不一致静默落空，ROAS 从 3.2 虚降到 1.1，运营误判投放恶化而砍预算。
- **数据要求**：变更前后的字段规格 + 下游 join 键清单。
- **预期产出**：`type_changed`（BREAKING）+ `field_removed`（BREAKING），并把 join 键写入契约的稳定字段白名单。
- **业务价值（口径：同上，内部估算）**：避免基于错误 ROAS 的减预算决策，估算防止单次约 **10-20 万元** 的投放损失。

## ③ 代码模板

```python
"""
Schema Evolution & Data Contract —— 数据契约兼容性判定器
判定生产方 schema 变更对消费方是 COMPATIBLE 还是 BREAKING。
依赖：标准库（dataclasses / enum），无随机源，输出跨进程确定。
"""

from __future__ import annotations
from dataclasses import dataclass
from enum import Enum


class ConsumerMode(Enum):
    BY_NAME = "by_name"          # 按字段名解析（dict / JSON）
    BY_POSITION = "by_position"  # 按位置解析（固定列序 CSV / 元组解包）


class Verdict(Enum):
    COMPATIBLE = "COMPATIBLE"
    BREAKING = "BREAKING"


@dataclass(frozen=True)
class FieldSpec:
    name: str
    dtype: str
    required: bool


@dataclass(frozen=True)
class Change:
    kind: str
    field: str
    verdict: Verdict
    reason: str


def classify(old: list[FieldSpec], new: list[FieldSpec],
             mode: ConsumerMode) -> list[Change]:
    """逐条判定 old → new 的每次变更；mode 决定新增字段是否安全。"""
    old_map = {f.name: f for f in old}
    new_map = {f.name: f for f in new}
    old_names = [f.name for f in old]
    new_names = [f.name for f in new]
    changes: list[Change] = []

    # 1. 删除字段 → 破坏
    for name in old_names:
        if name not in new_map:
            changes.append(Change(
                "field_removed", name, Verdict.BREAKING,
                f"字段 {name} 被删除，读取该字段的消费方必失败"))

    # 2. 既存字段的属性变化
    for name in old_names:
        if name not in new_map:
            continue
        o, n = old_map[name], new_map[name]
        if o.dtype != n.dtype:
            changes.append(Change(
                "type_changed", name, Verdict.BREAKING,
                f"类型 {o.dtype}→{n.dtype} 破坏反序列化与算术"))
        if o.required and not n.required:
            changes.append(Change(
                "presence_relaxed", name, Verdict.BREAKING,
                "必填改可选：字段可能缺省，按存在性假设的消费方会崩"))
        if (not o.required) and n.required:
            changes.append(Change(
                "presence_tightened", name, Verdict.BREAKING,
                "可选改必填：历史数据缺该字段，新契约不被存量满足"))

    # 3. 新增字段（是否安全取决于解析方式与插入位置）
    for f in new:
        if f.name in old_map:
            continue
        idx = new_names.index(f.name)
        is_tail = (idx == len(new) - 1)
        if f.required:
            changes.append(Change(
                "field_added_required", f.name, Verdict.BREAKING,
                "新增必填字段：存量数据无该字段，写入方立即违约"))
        elif mode is ConsumerMode.BY_POSITION and not is_tail:
            changes.append(Change(
                "field_added_middle", f.name, Verdict.BREAKING,
                "按位置解析时在中间插入字段：后续列全部错位"))
        else:
            changes.append(Change(
                "field_added_optional", f.name, Verdict.COMPATIBLE,
                "尾部追加可选字段：按名解析消费方不受影响"))

    return changes


def overall(changes: list[Change]) -> Verdict:
    """取最坏：任一 BREAKING 则整体 BREAKING。"""
    if any(c.verdict is Verdict.BREAKING for c in changes):
        return Verdict.BREAKING
    return Verdict.COMPATIBLE


def run_demo() -> None:
    base = [
        FieldSpec("order_id", "int", True),
        FieldSpec("sku", "str", True),
        FieldSpec("qty", "int", True),
        FieldSpec("price", "float", False),
    ]

    # 情形 1：尾部追加可选字段（按名解析）→ 向后兼容
    v_tail = base + [FieldSpec("warehouse", "str", False)]
    c1 = classify(base, v_tail, ConsumerMode.BY_NAME)
    assert overall(c1) is Verdict.COMPATIBLE, "尾部加可选字段应为 COMPATIBLE"
    print(f"[1] 尾部加可选字段（按名）: {overall(c1).value}")

    # 情形 2：同一字段插在中间 + 消费方按位置解析 → BREAKING（看似无害）
    v_mid = [base[0], FieldSpec("warehouse", "str", False),
             base[1], base[2], base[3]]
    c2 = classify(base, v_mid, ConsumerMode.BY_POSITION)
    assert overall(c2) is Verdict.BREAKING, "中间插入字段(按位置)应为 BREAKING"
    assert any(c.kind == "field_added_middle" for c in c2)
    print(f"[2] 中间插入可选字段（按位置）: {overall(c2).value}")

    # 情形 3：把必填改成可选 —— 看似放宽，对消费方仍是破坏性
    v_relax = [
        FieldSpec("order_id", "int", True),
        FieldSpec("sku", "str", True),
        FieldSpec("qty", "int", False),
        FieldSpec("price", "float", False),
    ]
    c3 = classify(base, v_relax, ConsumerMode.BY_NAME)
    assert overall(c3) is Verdict.BREAKING, "必填改可选应为 BREAKING"
    assert any(c.kind == "presence_relaxed" for c in c3)
    print(f"[3] 必填改可选: {overall(c3).value} "
          f"({[c.kind for c in c3]})")

    # 情形 4：类型收窄 int→str
    v_type = [FieldSpec("order_id", "str", True), base[1], base[2], base[3]]
    c4 = classify(base, v_type, ConsumerMode.BY_NAME)
    assert overall(c4) is Verdict.BREAKING
    assert any(c.kind == "type_changed" for c in c4)
    print(f"[4] order_id int→str: {overall(c4).value}")

    # 情形 5：删除字段
    v_del = [base[0], base[1], base[2]]
    c5 = classify(base, v_del, ConsumerMode.BY_NAME)
    assert overall(c5) is Verdict.BREAKING
    assert any(c.kind == "field_removed" for c in c5)
    print(f"[5] 删除 price: {overall(c5).value}")

    # 汇总：3 个看似无害的变更 → 2 个 BREAKING + 1 个 COMPATIBLE
    trio = [overall(c1), overall(c2), overall(c3)]
    n_breaking = sum(1 for v in trio if v is Verdict.BREAKING)
    n_ok = sum(1 for v in trio if v is Verdict.COMPATIBLE)
    assert n_breaking == 2 and n_ok == 1, (n_breaking, n_ok)
    print(f"[汇总] 看似无害的 3 个变更: BREAKING={n_breaking}, "
          f"COMPATIBLE={n_ok}")

    print("[✓] Skill-Schema-Evolution-Data-Contract 测试通过")


if __name__ == "__main__":
    run_demo()
```

## ④ 技能关联

- **前置（prerequisite）**：[[Skill-Data-Provenance-Lineage]]（血缘追踪是判断「哪个消费方会被这次变更影响」的前提）
- **延伸（extends）**：[[Skill-Amazon-SP-API-Data-Pipeline]]（把兼容性判定接入 SP-API 采集入库前的准入闸门）
- **可组合（combinable）**：[[Skill-Data-Quality-Monitor-Alert]]（变更前后用质量告警验证字段缺失与分布漂移）
- **可组合（combinable）**：[[Skill-Advertising-API-Unified-Schema]]（跨平台广告字段的统一契约与版本兼容管理）

## ⑤ 商业价值评估

- **ROI 算式与口径**：年化收益 ≈（预估年度 schema 变更次数 × 变更触发的下游静默错误率 × 单次错误损失）− 契约维护投入。
  - 场景 A：单次误补货估算损失 8-15 万元，若年发生 2-3 次 → 减损约 **16-45 万元/年**；
  - 场景 B：单次错误 ROAS 决策损失 10-20 万元，若年发生 1-2 次 → 减损约 **10-40 万元/年**；
  - 契约维护投入：字段规格登记 + 判定器接入，约 **2-4 人日**一次性 + 少量维护。
  - **口径说明**：单次错误损失为内部估算（模型覆盖 SKU 数 × 日均误判），非实测财务数据。
- **未验证项**：
  - 未在本仓库真实 SP-API / 广告 API 管道上跑过灰度，兼容性判定规则仅由 ③ 的合成用例标定；
  - 「年发生次数」与「下游静默错误率」沿用经验假设，未接监控数据校准；
  - 按位置解析的消费方清单未做全量盘点，故中间插入判 BREAKING 是保守口径。
- **实施难度**：⭐⭐☆☆☆（标准库即可实现，难点在把各消费方的解析方式与稳定字段白名单登记成契约）
- **优先级评分**：⭐⭐⭐⭐☆（「垃圾进 → 垃圾出」，schema 静默错位是下游模型最难排查的故障源）
- **评估依据**：本卡 ③ 实测「看似无害的 3 个变更里 2 个是 BREAKING」，说明仅凭直觉评审会放过破坏性变更；把判定器接进入库闸门，可在生产方改 schema 的当下而非下游出错的数周后拦下。
