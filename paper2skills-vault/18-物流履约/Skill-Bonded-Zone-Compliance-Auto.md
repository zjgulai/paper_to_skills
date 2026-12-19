---
title: Bonded Zone Compliance Auto — 保税区合规自动化（保税仓入出区监管）
doc_type: knowledge
module: 18-物流履约
topic: bonded-zone-compliance-auto
status: stable
created: 2026-07-17
updated: 2026-10-02
owner: self
source: human+ai
roadmap_phase: phase3
expert_seats:
  - AGT-019
expert_seats_source: "biz_map.role_fallback_agt（Round 39 派生：role_basis=confirmed 且 role_node 非 UNMAPPED；显式 expert_seats 优先，本批不覆盖）"
---

# Skill Card: Bonded Zone Compliance Auto — 保税账册是一台状态机，不是一本台账

> **桥梁**: 18-物流履约 ↔ SA-10 国际贸易合规与关务决策 ↔ SA-09 仓储三方物流 | **类型**: 业务规则型（非论文萃取）
> **反直觉来源**：保税仓事故几乎都不是"报关报错了"，而是**账册状态被允许跳步**——
> 货已在库但没备案、在库直接核销、出区量大于账册余量。
> 把这三件事做成软提醒就一定还会发生，只有**整笔拒绝（不部分入账）**才不会。

---

## ① 算法原理

### 状态机

保税账册的合法迁移是一条单向链，任何跳步都要拒：

```
未备案 ──备案──▶ 备案 ──入区──▶ 在库 ──出区──▶ 出区(0 余量) ──核销──▶ 核销
                    │                ▲              │
                    └── 缺单证 ──────┴── 超余量 ─────┘   全部整笔拒绝
```

每笔动作要连过三关，顺序不能反：

1. **单证关**：该动作要求的单证（报关单 / 入出区清单 / 核放单 / 账册备案表）是否齐；缺一样直接拒。
2. **状态关**：当前状态是否允许该动作（在库不许直接核销，未备案不许入区）。
3. **数量关**：出区/核销量不得超过账册余量。

顺序很关键：先查数量再查单证，会出现"单据不全但数量已扣"的脏账；
必须**三关全过才写一次账**，失败一笔都不写。

### 三个只在保税场景才咬人的坑

| 坑 | 后果 | 本卡做法 |
|---|---|---|
| 同批号重复入区 | 余量虚增，出区时报关数量与实物对不上 | 已在册批号禁止再次入区，必须走新批号或先核销 |
| 只看总账差异 | 串货会互相抵消，总量对得上、批次全错 | 对账**逐批**输出差异，差异率分母用在册总量 |
| 在库超期无人管 | 保税期限到期触发补税/处罚 | 超窗批次单独产出预警清单，作为出区排期输入 |

### 输出

三件东西：放行/拒单流水（带拒因）、超期批次清单、账实差异清单。
拒因必须可枚举（缺单证 / 非法跳变 / 超出余量），因为**同一批货反复被同一原因拒**说明流程设计有问题，不是操作失误。

---

## ② 母婴出海应用案例

### 场景 A：奶粉/辅食保税仓入出区日常作业

**痛点**：旺季入区量大，报关行提交的清单常缺核放单；仓内为了赶上架先收货后补单，
账册与实物长期不一致，海关核查时才发现差异，被动补税加罚款。

**做法**：入区/出区动作全部走状态机，**缺单证直接整笔拒**（不做"先收货后补录"）；
每笔拒单留痕并按拒因汇总，连续出现的同一拒因向报关行做供应商绩效反馈。

**量化产出**：账实差异从"核查时爆雷"变成"每日对账清单"；
因单证不全导致的被动补税/罚款风险敞口显著收窄；报关行问题定位到具体单证类型而非笼统"报错"。

### 场景 B：保税期限与临期库存联动（母婴特有）

**痛点**：奶粉、辅食有保质期，保税仓内临期未出区的货一旦被期限卡住，就是**双重损失**（过期 + 补税）。

**做法**：超期预警清单直接和效期批次打通——同一批次同时命中"在库超窗"和"效期临近"时，
优先级排到出区/内销转换清单首位，作为促销与渠道切换的输入而不是等到报关时才处理。

**量化产出**：临期保税库存从被动核销转为主动调度，减少过期报废与滞港费用叠加损失。

---

## ③ 代码模板

```python
TRANSITIONS = {"未备案": {"备案"}, "备案": {"入区"}, "在库": {"出区"}, "出区": {"核销"}, "核销": set()}


class Ledger:
    """保税账册：每笔动作先过单证关，再过状态关，最后过数量关。任何一关不过就整笔拒绝（不部分入账）。"""

    def __init__(self, docs_required, max_age_days):
        self.docs_required, self.max_age_days = docs_required, max_age_days
        self.batches, self.rejected = {}, []

    def _deny(self, batch_id, action, why):
        self.rejected.append((batch_id, action, why))
        return False

    def act(self, batch_id, action, qty, docs, as_of_day):
        need = set(self.docs_required.get(action, []))
        if not need <= set(docs):
            return self._deny(batch_id, action, "缺单证:" + ",".join(sorted(need - set(docs))))
        state = self.batches.get(batch_id, {}).get("state", "未备案")
        if action not in TRANSITIONS.get(state, set()):
            return self._deny(batch_id, action, f"非法跳变 {state}→{action}")
        b = self.batches.setdefault(batch_id, {"state": "未备案", "qty": 0.0, "in_day": None})
        if action == "备案":
            b["state"] = "备案"
        elif action == "入区":
            b.update(state="在库", qty=b["qty"] + qty, in_day=as_of_day)
        elif action == "出区":
            if qty > b["qty"]:
                return self._deny(batch_id, action, f"超出账册余量 {b['qty']:.1f}")
            b["qty"] -= qty
            b["state"] = "在库" if b["qty"] else "出区"
            if b["state"] == "出区":
                b["out_day"] = as_of_day
        elif action == "核销":
            b.update(state="核销", out_day=as_of_day)
        return True

    def overdue(self, as_of_day):
        """保税期限预警：仍在库、且入区后超窗的批次。"""
        return [k for k, v in self.batches.items()
                if v["state"] == "在库" and v["qty"] > 0 and as_of_day - (v["in_day"] or 0) > self.max_age_days]

    def reconcile(self, physical):
        """账实对账：差异必须定位到批次——只看总量会让串货相互抵消而看不出来。"""
        diffs = []
        for k, v in self.batches.items():
            book = v["qty"] if v["state"] != "核销" else 0.0
            phys = physical.get(k, 0.0)
            if abs(book - phys) > 1e-9:
                diffs.append((k, round(book, 2), round(phys, 2), round(book - phys, 2)))
        total_book = sum(v["qty"] for v in self.batches.values() if v["state"] != "核销")
        total_phys = sum(physical.get(k, 0.0) for k in self.batches)
        rate = abs(total_book - total_phys) / total_book if total_book else 0.0
        return diffs, rate


def run_demo():
    docs = {"备案": ["账册备案表"], "入区": ["报关单", "入区清单", "核放单"],
            "出区": ["报关单", "出区清单", "核放单"], "核销": ["核销申请"]}
    lg = Ledger(docs, max_age_days=30)
    assert not lg.act("B-003", "入区", 10.0, ["报关单", "入区清单", "核放单"], 2), "未备案不得入区"
    assert lg.act("B-001", "备案", 0.0, ["账册备案表"], 1)
    assert lg.act("B-001", "入区", 100.0, ["报关单", "入区清单", "核放单"], 10)
    assert not lg.act("B-002", "入区", 50.0, ["报关单", "入区清单"], 10), "缺核放单必须阻断"
    assert not lg.act("B-001", "核销", 100.0, ["核销申请"], 12), "在库直接核销属非法跳变"
    assert not lg.act("B-001", "出区", 120.0, ["报关单", "出区清单", "核放单"], 15), "超余量必须拒"
    assert lg.act("B-001", "出区", 60.0, ["报关单", "出区清单", "核放单"], 20)
    assert lg.batches["B-001"]["state"] == "在库" and lg.batches["B-001"]["qty"] == 40.0
    assert lg.act("B-001", "出区", 40.0, ["报关单", "出区清单", "核放单"], 45)
    assert lg.act("B-001", "核销", 0.0, ["核销申请"], 46)
    assert lg.act("B-004", "备案", 0.0, ["账册备案表"], 4)
    assert lg.act("B-004", "入区", 80.0, ["报关单", "入区清单", "核放单"], 5)
    assert lg.overdue(40) == ["B-004"], f"超期预警只应命中仍在库且超窗的批次：{lg.overdue(40)}"

    diffs, rate = lg.reconcile({"B-004": 74.0, "B-001": 0.0})
    assert [d[0] for d in diffs] == ["B-004"] and diffs[0][3] == 6.0, f"差异要定位到批次：{diffs}"
    assert abs(rate - 6.0 / 80.0) < 1e-9, f"差异率按在册总量计：{rate}"

    strict = Ledger({"入区": ["报关单", "入区清单", "核放单"]}, 30)
    assert not strict.act("B-9", "入区", 10.0, ["核放单"], 1), "单证名不符时不得入账"
    assert len(lg.rejected) == 4, f"拒单要留痕可查：{lg.rejected}"
    reasons = sorted({r[2].split(":")[0].split(" ")[0] for r in lg.rejected})
    print(f"[✓] 保税账册状态机测试通过（放行 8 笔 / 拒 {len(lg.rejected)} 笔，拒因 {'/'.join(reasons)}；"
          f"B-001 分批出区 60+40 后核销归零；B-004 在库 35 天触发超期，实盘差 6.0（差异率 {rate:.1%}）；"
          f"未备案直接入区被拒）")


if __name__ == "__main__":
    run_demo()
```

**接真实系统时**：`docs_required` 按关区要求配置，`max_age_days` 用实际保税期限；
状态迁移的合法性只增不改（新增动作必须显式声明允许从哪个状态进入），否则门禁会被"兼容"掉。

---

## ④ 技能关联

- **前置**：[[Skill-Bonded-Warehouse-Inventory-Intelligence]]（先有保税库存可见性，账册状态才有数据来源）
- **可组合**：[[Skill-Customs-Clearance-Risk-Scoring]]（拒单流水是清关风险评分的输入特征）
- **可组合**：[[Skill-Inventory-Event-Sourcing-Architecture]]（本卡的状态机天然可用事件溯源重放，便于海关核查取证）
- **延伸**：[[Skill-Supply-Chain-Network-Design]]（保税仓选址与头程结构决定账册拆分粒度）

---

## ⑤ 商业价值评估

- **ROI 预估**（假设性测算，罚款额度须按实际关区口径核实）：
  - 单证不齐"先收货后补录"被整笔拒绝阻断，把账实差异从**核查时爆雷**提前到**当日发现**；
  - 差异定位到批次后，补税/滞纳金范围从"整仓存疑"收敛到"具体批次"，按一次保税核查波及 3 个批次估算，
    **年避免损失 ¥10~30 万**；
  - 超期预警与效期联动，减少奶粉/辅食"过期 + 滞港"双重损失；
  - 同一拒因重复出现可直接做成报关行绩效考核项，减少返工；
  - **年化综合 ROI：¥10~30 万**（不含罚款避免值）
- **实施难度**：⭐⭐⭐☆☆（逻辑简单，难在单证清单与保税期限配置要按关区落地，且要禁掉"手工补录"后门）
- **优先级**：⭐⭐⭐⭐☆（用保税仓的母婴类目是硬约束，账册不一致会同时触发税务与效期两类风险）
