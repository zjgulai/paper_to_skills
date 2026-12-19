---
title: Idempotent Outbox Connector Receipt Adapter — 幂等 Outbox 连接器回执适配
doc_type: knowledge
module: 16-智能体工程
topic: idempotent-outbox-connector-receipt-adapter
status: stable
created: 2026-12-18
updated: 2026-12-18
owner: self
source: arxiv:2609.31490
roadmap_phase: phase4
expert_seats: [AGT-047, AGT-015, AGT-033]
---

# Skill Card: Idempotent Outbox Connector Receipt Adapter — 幂等Outbox连接器回执适配

> **论文**：Authority at Commit Time: Reject-and-Rerun Semantics for Governed Agentic Systems（arXiv 2609.31490v1，唯一分类 cs.DC，2026-09-25，15 页 6 表，单作者 J. Salas / Independent Researcher；API 无 DOI、无 journal_ref、无公开代码仓库，**不声称录用与可复现**）
> **arXiv**：2609.31490 | **桥梁**：16-智能体工程 ↔ 23-运营财务 ↔ 21-合规决策 | **画布机制**：`CVS-03 Tool、MCP与API连接 / 企业连接器工厂` | **席位**：`AGT-047`, `AGT-015`, `AGT-033`
> **反直觉来源**：丢响应不是模糊态而是回执查询——账本已经记下判定与 outbox 状态（§3.3 p.5）；真正难的地方被论文自己指出来：**硬边界在 outbox 与外部系统之间的那个适配器**，exactly-once 业务语义要靠幂等键、事务性集成或显式对账（§6.6 p.10），协议本身给不了。而"账本内部可重建"是假安全：Table 4 (p.8) 两条旁路臂 18 条 outbox 命令对 26 个外部效果，授权账本自己看不出少了 8 个。
> **业务桥**：母婴出海 Agent 直接调平台与支付 API（改广告预算、退款、下 PO），网关超时后模型的重试就是最常见的双花入口；本卡补的是连接器侧——把派发结果聚合成可比对的回执与未知态清单。

---

## ① 算法原理

### 核心思想

关键实证锚点：Table 4 (p.8) 三臂——全中介+对账 outbox 18/外部效果 18/直连 0/检出 0；直连旁路无对账 18/26/8/0；直连旁路+对账 18/26/8/**8 全检出**，检出延迟 60.607–130.249 ms 对本地 250 ms 门（§4.2 p.6 明示该门是本地 harness 门，非生产 SLO）。每臂 1 次丢响应重试后外部台账无重复条目；六类记录（authority/outbox/completion/external-journal/reconciliation/component-amendment）任一改动或删除即拒绝重建。

三件零件的落地口径：**Outbox 映射**＝§3.2 p.4 步骤 7 原子预留 effect identity 并追加 verdict+outbox command、步骤 8 幂等派发后追加完成回执或记对账义务；**回执解析**＝Table 5 p.14 CompletionReceipt 字段（effect/attempt/task identity、admitted action、current governing heads、verifier result、前后状态哈希、outbox 或外部回执、账序号）；**未知态对账**＝§3.3 p.5 同 identity 重试返回既有 verdict/回执，§3.4 p.5 重连用快照哈希+回执序号换缺失回执。

### 数学直觉

`identity = H(task_id ∥ action)`，不是随机键：at-most-one committed effect per identity。检出集是两个方向的差集——`bypass = journal − outbox`（旁路已落地）、`pending = outbox − journal`（派发未落地）；对账只让证据集合变大，**不减效果集合**，检出后 `len(journal)` 仍是 26。

### 关键假设与迁移

- 完整中介是硬前提；退到委托网关的实测代价：16 scenario-arm 103 回执/60 提交/0 违规，但多数派丢失恢复 545.133 ms **超**预登记 500 ms 时限（保安全破活性）。
- 外部台账对被治理 scope 必须完整，未入账效果永不可检出（§7.1 p.10）。
- 平台天然幂等不可假设：要么由 authority-owned adapter 提供，要么显式对账（§3.3 p.5）。
- 计数口径红线：§4.1 p.5 "mechanism demonstrations, not rate estimates"、Table 3 (p.7) "deterministic assertions"、Table 4 (p.8) "not enterprise rates"；任何 ms 或计数迁到生产前都要重测。

## ② 母婴出海应用案例

### 场景1：投放 Agent 改预算的超时重试

- **业务问题**：Agent 提交 `set_budget` 后网关超时，模型判定失败重发，平台收到两次同额调整，超投部分不可自动收回。
- **预期产出**：同 identity 二次提交返回既有 verdict 且不追加第二条 outbox 命令；丢响应臂外部台账条目数＝1；未知态进 `due` 清单而非 success。
- **三轨验证**：成本是平台回执字段与账序号落库；合规上防预算越权；风险是无幂等键的平台退化为"只检出不预防"。
### 场景2：退款/PO 跨系统未知态对账

- **业务问题**：支付、ERP、平台三方互相矛盾，客服 Agent 报"已退款"但收款未落地，争议期已过。
- **预期产出**：`outbox − journal` 给未落地清单、`journal − outbox` 给旁路清单，两张清单都送人工仲裁，不允许 success 结案。
- **三轨验证**：成本是外部台账拉取接口与窗口；合规上给争议资金留证据链；风险是台账写入延迟造成假旁路报警。

## ③ 代码模板

```python
import hashlib

def effect_id(task_id, action):                       # 稳定业务键，不是随机键
    return "E-" + hashlib.sha256((task_id + "|" + action).encode()).hexdigest()[:12]

def connector(journal, eid):                          # 平台侧按幂等键去重（至少一次投递）
    return journal.setdefault(eid, "H" + eid[2:8])

def reconcile(outbox, journal):
    sent = {c["effect_id"] for c in outbox}
    return sorted(set(journal) - sent), sorted(sent - set(journal))   # 旁路, 未落地

class Authority:
    def __init__(self):
        self.verdicts, self.outbox, self.receipts, self.due, self.seq = {}, [], {}, [], 0

    def _append(self, outcome, eid, cmd=None):
        self.seq += 1
        self.verdicts[eid] = {"outcome": outcome, "effect_id": eid, "ledger_sequence": self.seq}
        if cmd: self.outbox.append({"effect_id": eid, "payload": cmd, "ledger_sequence": self.seq})

    def admit(self, p, cur, verifier_ok):
        eid = effect_id(p["task_id"], p["action"])
        if eid in self.verdicts:                                      # Table 1 Duplicate
            return self.verdicts[eid], self.receipts.get(eid), False
        if any(p["heads"][k] != cur[k] for k in p["heads"]):          # §2.1 治理依赖过期
            self._append("reject-stale", eid); return self.verdicts[eid], None, False
        if not verifier_ok:                                           # §3.2 步骤 6
            self._append("reject-verify", eid); return self.verdicts[eid], None, False
        self._append("accept", eid, p["action"])                      # §3.2 步骤 7
        return self.verdicts[eid], None, True

    def dispatch(self, eid, journal, lost_ack=False):
        if eid in self.receipts: return self.receipts[eid]            # 已回执不再派发
        connector(journal, eid)                                       # §3.2 步骤 8
        if lost_ack: self.due.append(eid); return None                # 未知态 → 对账义务
        self.seq += 1
        self.receipts[eid] = {"effect_id": eid, "ledger_sequence": self.seq,
                              "before_state_hash": "B" + eid[2:6], "after_state_hash": journal[eid]}
        if eid in self.due: self.due.remove(eid)
        return self.receipts[eid]

A, JOURNAL, CUR = Authority(), {}, {"policy": "v3"}
P = {"task_id": "T-ad-budget", "action": "set_budget=1200", "heads": {"policy": "v3"}}
v, _, go = A.admit(P, CUR, True); eid = v["effect_id"]
assert go and v["outcome"] == "accept" and len(A.outbox) == 1
assert A.dispatch(eid, JOURNAL, lost_ack=True) is None                # 提交后响应消失
assert list(JOURNAL) == [eid] and A.due == [eid] and A.receipts == {}
v2, r2, go2 = A.admit(P, CUR, True)                                   # 同 identity 重试
assert v2 is v and go2 is False and r2 is None and len(A.outbox) == 1
rec = A.dispatch(eid, JOURNAL)
assert list(JOURNAL) == [eid] and A.due == [] and rec["after_state_hash"] == JOURNAL[eid]
assert rec["ledger_sequence"] == A.seq and dict(rec, ledger_sequence=1)["ledger_sequence"] != A.seq
vs, _, gos = A.admit({"task_id": "T-refund", "action": "refund=88", "heads": {"policy": "v2"}}, CUR, True)
assert not gos and vs["outcome"] == "reject-stale" and len(A.outbox) == 1
vv, _, gov = A.admit({"task_id": "T-x", "action": "escalate", "heads": {"policy": "v3"}}, CUR, False)
assert not gov and vv["outcome"] == "reject-verify" and len(A.outbox) == 1
JOURNAL["E-directbypass"] = "H-ext"                                   # 直连凭证旁路已落地
byp, pend = reconcile(A.outbox, JOURNAL)
assert byp == ["E-directbypass"] and "E-directbypass" in JOURNAL       # 检出≠撤销
A.outbox.append({"effect_id": "E-neverlanded", "payload": "x", "ledger_sequence": A.seq})
assert reconcile(A.outbox, JOURNAL) == (["E-directbypass"], ["E-neverlanded"])
print(f"outbox={len(A.outbox)} journal={len(JOURNAL)} bypass={byp} pending={pend} due={A.due} detect_only_not_prevent_not_reverse")
print("[✓] 幂等Outbox连接器回执适配自检通过")
```
`shortcut:` 单 scope、单账本、平台一定按 key 去重；真实连接器平台无幂等键时 `pending` 会持续非空，需按 §6.3 加 RTO/RPO 与仲裁队列后再用。

## ④ 技能关联

- **前置**：[[Skill-Atomix-Transactional-Tool-Calls]] — 给工具调用的 epoch 与补偿链，不给跨系统回执聚合，本卡补其后半段。
- **前置**：[[Skill-Agent-Tool-Scope-Policy-Decision-Gate]] — 授权范围判定是 `verifier_ok` 与 identity 的上游。
- **可组合**：[[Skill-Payment-Finality-Effect-Oracle-Gate]] — canonical event log 即"完整外部台账"的一种，本卡是其取数与比对件。
- **可组合**：[[Skill-Return-Refund-Idempotent-Budget-Gate]] — 同业务键返回首次回执的业务侧版本，两侧共用 effect identity 口径。
- **延伸**：[[Skill-Contact-vs-Commitment-Authority-Split]] — 承诺权过授权门之后，落地证据由本卡供给。

## ⑤ 商业价值评估

- **ROI 预估（业务假设，非生产事实）**：一次广告预算双花或重复退款的直接损失量级约 ¥3k–5万/次（投放日预算与退款批量放大），单连接器加回执字段落库＋外部台账拉取约 2–5 人日；把"Agent 说完成了"换成可判定证据，预计减少人工复核工单 10%–30%（业务假设，需按快照重测）。
- **不交付什么**：不预防、不撤销、不补偿旁路效果；外部台账完整性由构造保证，未入账效果不可检出（§4.2/§5.2/§7.1）。
- **实施难度**：⭐⭐⭐⭐☆；主要成本在各平台幂等键支持度与台账拉取窗口，不在算法本身。
- **优先级**：⭐⭐⭐⭐☆；W2-09 由 P0 降级而来——授权门、事务件、终局门三个零件已齐，缺的正是连接器侧回执聚合，凡 Agent 可直连资金或平台账号的连接器先做。
