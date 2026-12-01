---
title: 知识图谱增量更新 — 冲突不覆盖、负事实可删、重复投递不增边
doc_type: knowledge
module: 22-数据采集工程
topic: knowledge-graph-auto-update
status: stable
created: 2026-07-17
updated: 2026-10-04
owner: self
source: human+ai
roadmap_phase: phase3
---

# Skill Card: 知识图谱增量更新 — 冲突不覆盖、负事实可删、重复投递不增边

> **依据**：本卡是工程规则，把「增量三元组合并」映射为槽位级判定（新增／幂等／冲突／删除／撤回未知），判定种类与阈值全部由本卡 ③ 代码实测标定，不声称符合任何外部标准（无 W3C RDF、无 SHACL、无任何厂商规范背书）。
> **桥梁**: 22-数据采集工程 ↔ CVS-02 知识与Skill供应（能力供给件）| **类型**: 业务规则型（非论文萃取）
> **反直觉来源**：增量更新最危险的动作不是「漏更新」，而是「静默覆盖」——同一 SKU 的产地被新批次写成另一个值，若按「后写入胜出」合并，图谱会安静地变成另一个事实，没有任何一处报错；而「显式删除一条事实」与「本批没提到它」在合并结果上完全相反，二者在多数增量实现里被压成同一个分支。
> **③ 实测**：3 条事实的图上投一批 4 条语句的增量，判定为 **1 冲突 + 1 新增 + 1 负事实 + 1 撤回未知**，三元组 3→4（第三批补一条新槽位到 5）；同一批增量重投两次，三元组仍是 **5**（批次级 `DUPLICATE_BATCH_SKIPPED`、内容级 `IDEMPOTENT`）。

## ① 算法原理

知识图谱增量更新（Incremental KG Update）解决的是图谱在持续数据注入下的一致性维护问题。全量重建成本高（母婴出海场景数百万三元组，全量重建需数小时），增量更新可在秒到分钟级内把新实体/关系并入图。难点不在「并进去」，而在并进去之后**结果是否正确且可复现**。

本卡把「一批增量到达」拆成四类判定，逐槽位（subject + predicate）执行：

1. **新增（ASSERTED）**：槽位为空时写入事实，连同来源批次一起记录。
2. **幂等（IDEMPOTENT / DUPLICATE_BATCH_SKIPPED）**：同一批增量被重投（采集任务重跑、消息重复投递、补数回放）时，结果必须与首次完全一致。本卡做**两层幂等**——批次号已在账则整批跳过；即使换了批次号，只要事实逐字相同也判 IDEMPOTENT，不产生新三元组。这一条是增量更新的生命线：没有它，「再跑一遍」就成了脏数据来源。
3. **冲突（CONFLICT）**：最关键的陷阱。新事实与槽位内已有事实的**取值不同**时，**不能静默覆盖**，也不取「最后写入」。本卡把两条事实**都留下**，各自带来源批次，槽位状态置 CONFLICT，交人工或上层规则裁定。③ 实测中「德国（batch-1）」与「越南（batch-2）」并存，`sources_of` 逐条可见两条来源；若采用覆盖写法，`batch-1` 的那条证据会被无声抹掉，事后无法证明图谱曾经认为该 SKU 产自德国。
4. **负事实（RETRACTED）与撤回未知（RETRACT_UNKNOWN）**：删除型更新用 `op=retract` 表达。它只移除**同值**那条事实；移空后槽位置为 RETRACTED（**显式负事实**）。而撤回一条从未断言过的值返回 RETRACT_UNKNOWN，且**不把槽位改成 RETRACTED**——「我要求删掉一个不存在的东西」既不是删除成功，也不是新增。更重的一条是：**本批未提及的槽位保持原判**，③ 中断言了未被提及的槽位仍是 RETRACTED、从未出现的槽位才是 UNKNOWN。把「没收到更新」当成删除，会让一次不完整的增量把整段图谱清空。

**③ 实测锚点**：首批 3 条事实 → 3 三元组；第二批 4 条语句 → `['CONFLICT', 'ASSERTED', 'RETRACTED', 'RETRACT_UNKNOWN']`，三元组 3→4；第三批补一条新槽位 → 5。此后把第二批**整批重投**得 `DUPLICATE_BATCH_SKIPPED`、**换批次号重投同内容**得 `['IDEMPOTENT', 'IDEMPOTENT']`，两次之后三元组都仍是 **5**（逐字节一致，已在 3 个 `PYTHONHASHSEED` 下复验）。

## ② 母婴出海应用案例

**场景 A：同一 SKU 的产地被上下游写成两个值（冲突不覆盖）**

- **业务问题**：母婴用品（如奶瓶）的产地是清关与标签合规的硬字段。采购侧按工厂所在地写「德国」，运营侧按组装地写「越南」，两批数据几乎同时进图。若增量合并按后写入胜出，图谱只会留下其中一个，而**没有任何告警**——直到海关或平台抽查时才发现申报产地与标签不一致。
- **数据要求**：三元组流（subject / predicate / value）+ 每条事实的来源批次号；同槽位允许多条并存。
- **预期产出**：槽位状态 CONFLICT + 两条带来源的事实清单，交合规侧裁定；裁定后按 retract 移除被否的值。
- **业务价值（口径：按单次产地错标事件的整改成本内部估算，非实测）**：避免一批次标签重做与整改，估算减损约 **5-12 万元/次**。

**场景 B：产品认证失效被「删除型更新」表达，而采集任务漏跑一天（负事实 vs 没收到）**

- **业务问题**：某 SKU 的 CE 认证被撤销，上游以 retract 语句下发，图谱应把 `(sku, certification, CE)` 三元组删掉并置 RETRACTED。若采集任务某天漏跑，本批根本没提到该槽位——正确行为是**保持原判**，而不是把它当作「上游已暗示删除」清空；反过来，若把 retract 静默丢掉，图谱会继续向下游推荐一个已失效认证的产品。
- **数据要求**：区分「本批显式 retract」与「本批未提及」；撤回目标值必须与已存事实逐字可比。
- **预期产出**：认证槽位置 RETRACTED 且三元组从图上消失；漏跑批次不改变任何槽位状态；对从未存在的认证下 retract 则落 RETRACT_UNKNOWN 待核。
- **业务价值（口径：按单次合规下架损失内部估算，非实测）**：避免向下游投放失效认证商品，估算防止单次约 **10-30 万元** 的合规与下架损失。

## ③ 代码模板

```python
"""
知识图谱增量更新 —— 冲突不覆盖 / 负事实 / 幂等（工程规则型）
把「新一批三元组到达」映射为槽位级判定：ASSERTED / IDEMPOTENT / CONFLICT /
RETRACTED / RETRACT_UNKNOWN。依赖：仅标准库；无随机源、无 hash(str)、
集合输出一律排序，跨进程结果逐字节一致。
"""

from __future__ import annotations


class Statement:
    """一条增量语句：op=assert 为正事实，op=retract 为负事实（删除型更新）。"""

    __slots__ = ("subject", "predicate", "value", "source", "op")

    def __init__(self, subject, predicate, value, source, op="assert"):
        self.subject = subject
        self.predicate = predicate
        self.value = value
        self.source = source          # 来源批次，冲突时随事实一起保留
        self.op = op


class Slot:
    """一个 (subject, predicate) 槽位：可同时持有带来源的多条事实。"""

    __slots__ = ("claims", "status")

    def __init__(self):
        self.claims = []              # list[Statement]，冲突时 >1 条
        self.status = "UNKNOWN"


class KG:
    """增量知识图谱：只做合并与判定，不做隐式覆盖。"""

    def __init__(self):
        self._slots = {}
        self._applied = set()         # 已应用批次号，用于批次级幂等

    # ---------------- 读取接口 ----------------
    def status_of(self, s, p):
        key = (s, p)
        if key not in self._slots:
            return "UNKNOWN"          # 该槽位从没收到任何更新
        return self._slots[key].status

    def values_of(self, s, p):
        key = (s, p)
        if key not in self._slots:
            return []
        return sorted(c.value for c in self._slots[key].claims)

    def sources_of(self, s, p):
        key = (s, p)
        if key not in self._slots:
            return []
        return sorted((c.value, c.source) for c in self._slots[key].claims)

    def triples(self):
        out = []
        for (s, p), slot in self._slots.items():
            if slot.status == "RETRACTED":
                continue
            for c in slot.claims:
                out.append((s, p, c.value))
        return sorted(out)

    # ---------------- 写入接口 ----------------
    def _slot(self, s, p):
        key = (s, p)
        if key not in self._slots:
            self._slots[key] = Slot()
        return self._slots[key]

    def apply_batch(self, batch_id, stmts):
        """应用一批增量。同一 batch_id 重复投递直接跳过（幂等）。"""
        if batch_id in self._applied:
            return [("DUPLICATE_BATCH_SKIPPED", batch_id)]
        self._applied.add(batch_id)
        return [self._apply(st) for st in stmts]

    def _apply(self, st):
        slot = self._slot(st.subject, st.predicate)

        if st.op == "assert":
            for c in slot.claims:
                if c.value == st.value:
                    return ("IDEMPOTENT", st.subject, st.predicate, st.value)
            if slot.claims:
                # 关键：新事实与已有事实冲突，不静默覆盖，两条并留
                slot.claims.append(st)
                slot.status = "CONFLICT"
                return ("CONFLICT", st.subject, st.predicate, st.value)
            slot.claims.append(st)
            slot.status = "OK"
            return ("ASSERTED", st.subject, st.predicate, st.value)

        # op == "retract"：删除型更新（负事实）
        hit = [c for c in slot.claims if c.value == st.value]
        if not hit:
            # 撤回一个从未断言过的事实：不是删除，也不产生 RETRACTED
            return ("RETRACT_UNKNOWN", st.subject, st.predicate, st.value)
        for c in hit:
            slot.claims.remove(c)
        if not slot.claims:
            slot.status = "RETRACTED"     # 显式负事实，区别于「没收到更新」
        elif len(slot.claims) == 1:
            slot.status = "OK"
        else:
            slot.status = "CONFLICT"
        return ("RETRACTED", st.subject, st.predicate, st.value)


def run_demo():
    kg = KG()

    # 批次 1：首批事实（同一 SKU 的产地与材质）
    b1 = [
        Statement("SKU-BB-001", "origin", "德国", "batch-1"),
        Statement("SKU-BB-001", "material", "PPSU", "batch-1"),
        Statement("SKU-BB-002", "origin", "日本", "batch-1"),
    ]
    ev1 = kg.apply_batch("batch-1", b1)
    assert len(kg.triples()) == 3, kg.triples()
    print(f"[批 1] {[e[0] for e in ev1]} → 三元组 {len(kg.triples())}")

    # 批次 2：冲突 + 新增 + 负事实 + 撤回不存在
    b2 = [
        Statement("SKU-BB-001", "origin", "越南", "batch-2"),        # 与德国冲突
        Statement("SKU-BB-003", "origin", "中国", "batch-2"),        # 新增
        Statement("SKU-BB-002", "origin", "日本", "batch-2",
                  op="retract"),                                    # 负事实
        Statement("SKU-BB-009", "origin", "德国", "batch-2",
                  op="retract"),                                    # 撤回不存在
    ]
    ev2 = kg.apply_batch("batch-2", b2)
    print(f"[批 2] {[e[0] for e in ev2]} → 三元组 {len(kg.triples())}")

    # 断言 1：冲突不覆盖，两条事实并留且都带来源
    assert kg.status_of("SKU-BB-001", "origin") == "CONFLICT"
    assert kg.values_of("SKU-BB-001", "origin") == ["德国", "越南"], \
        kg.values_of("SKU-BB-001", "origin")
    assert kg.sources_of("SKU-BB-001", "origin") == \
        [("德国", "batch-1"), ("越南", "batch-2")]
    print(f"[冲突] 001 产地 {kg.sources_of('SKU-BB-001', 'origin')}")

    # 断言 2：负事实真的把三元组删掉
    assert kg.status_of("SKU-BB-002", "origin") == "RETRACTED"
    assert ("SKU-BB-002", "origin", "日本") not in kg.triples()
    print(f"[负事实] 002 产地状态 {kg.status_of('SKU-BB-002', 'origin')}")

    # 断言 3：撤回一个不存在的断言，不等于删除（不产生 RETRACTED）
    assert kg.status_of("SKU-BB-009", "origin") == "UNKNOWN"
    print(f"[撤回未知] 009 产地状态 {kg.status_of('SKU-BB-009', 'origin')}")

    # 断言 4：没收到更新的槽位保持原判，不因「未提及」被清空
    kg.apply_batch("batch-3", [
        Statement("SKU-BB-005", "origin", "泰国", "batch-3"),
    ])
    assert kg.status_of("SKU-BB-002", "origin") == "RETRACTED", \
        "未被提及不得把 RETRACTED 还原为 UNKNOWN"
    assert kg.status_of("SKU-BB-777", "origin") == "UNKNOWN", \
        "从未出现的槽位才是 UNKNOWN"
    print(f"[区分] 未提及槽位仍 RETRACTED，从无记录才是 UNKNOWN")

    # 断言 5：幂等——同一批增量重投，三元组不多不少
    before = kg.triples()
    n_before = len(before)
    again = kg.apply_batch("batch-2", b2)
    assert again == [("DUPLICATE_BATCH_SKIPPED", "batch-2")], again
    assert kg.triples() == before, "批次级幂等失败"
    print(f"[幂等·批次] 重投批 2 → {again[0][0]}，三元组仍 {n_before}")

    # 断言 6：幂等——同内容换批次号重投，逐条判 IDEMPOTENT 且不产生新三元组
    replay = kg.apply_batch("batch-2-replay", [
        Statement("SKU-BB-001", "origin", "德国", "batch-2-replay"),
        Statement("SKU-BB-003", "origin", "中国", "batch-2-replay"),
    ])
    assert all(e[0] == "IDEMPOTENT" for e in replay), replay
    assert kg.triples() == before, "内容级幂等失败"
    print(f"[幂等·内容] 换号重投同一事实 → {[e[0] for e in replay]}，三元组仍 {len(kg.triples())}")

    print(f"[终态] 冲突 {kg.status_of('SKU-BB-001', 'origin')} / "
          f"删除 {kg.status_of('SKU-BB-002', 'origin')} / 三元组 {len(kg.triples())}")
    print("[✓] Skill-Knowledge-Graph-Auto-Update 测试通过")


if __name__ == "__main__":
    run_demo()
```

## ④ 技能关联

- **前置（prerequisite）**：[[Skill-Data-Provenance-Lineage]]（冲突时保留两条来源、并证明某条事实来自哪一批，依赖血缘追踪）
- **延伸（extends）**：[[Skill-Web-Page-Change-Detection]]（上游变更检测产出增量语句流，本卡是其下游的合并与一致性判定）
- **可组合（combinable）**：[[Skill-Schema-Evolution-Data-Contract]]（谓词或字段规格变更属契约兼容性范畴，先过兼容性判定再进合并）
- **可组合（combinable）**：[[Skill-Data-Quality-Monitor-Alert]]（把 CONFLICT 堆积与 RETRACT_UNKNOWN 计数接入质量告警，冲突率突增即告警）

## ⑤ 商业价值评估

- **ROI 算式与口径**：年化收益 ≈（每年冲突事件数 × 冲突未被发现时的单次决策损失）+（替代全量重建省下的算力与时长成本）− 接入与维护投入。
  - 冲突侧：按场景 A 单次 5-12 万元、年 1-3 次 → 减损约 **5-36 万元/年**；认证失效侧单次 10-30 万元、年 0-2 次 → 减损约 **0-60 万元/年**；
  - 成本侧：母婴跨境 KG 数百万三元组全量重建数小时，改为分钟级增量，按每日增量批次数折算，省下的重建窗口与算力为一次性接入的主要回报；
  - 接入投入：三元组语句化 + 批次号登记 + 冲突队列，约 **3-5 人日**一次性 + 少量维护。
  - **口径说明**：以上金额为内部估算（事件频率 × 单次损失），非实测财务数据；成本侧未做精确机型—单价核算。
- **未验证项**：
  - 未在真实生产 KG 存储（如属性图/三元组数据库）上跑过，本卡的合并语义仅由 ③ 内存实现标定，尚未验证与持久层事务语义一致；
  - CONFLICT 的裁定路径（谁有权限选择哪个值）未设计，本卡只保证冲突不被静默抹掉；
  - 冲突率与年发生次数沿用经验假设，未接质量告警做校准；
  - 「谓词是否单值」未建模——本卡对所有谓词一律按可多值处理（保守），单值谓词上的冲突会多进一次人工队列。
- **实施难度**：⭐⭐☆☆☆（标准库即可实现合并与幂等；难点在给每批数据补稳定批次号、以及裁定谁有权解冲突）
- **优先级评分**：⭐⭐⭐⭐⭐（静默覆盖是图谱最难排查的故障——它不报错，只让图谱安静地变成另一个事实；幂等缺失则让「重跑一次」本身成为脏数据来源）
- **评估依据**：本卡 ③ 实测「3 条事实 + 4 条语句 → 1 冲突 / 1 新增 / 1 负事实 / 1 撤回未知，重投两次三元组不变」，说明没有显式判定的增量合并会在冲突与删除两处出错，而这两处都不会抛异常；把判定器接进入图前闸门，可在数据进图的当下而非下游决策出错之后拦下。
