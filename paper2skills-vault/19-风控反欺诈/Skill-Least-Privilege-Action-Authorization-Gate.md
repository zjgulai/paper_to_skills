---
doc_type: skill-card
module: 19-风控反欺诈
topic: 最小权限与行动授权门禁
title: Skill-Least-Privilege-Action-Authorization-Gate
domain: 19-风控反欺诈
expert_seats: ["AGT-050"]
tags: [least-privilege, authorization, policy-enforcement, security, c-016, agt-050]
source: arxiv:2504.11703
created: 2026-12-01
updated: 2026-12-18
roadmap_phase: phase4
---

# 最小权限与行动授权门禁（Least-Privilege Action Authorization Gate）

> **归属数字专家**：`AGT-050`（门卫 · 信息安全与权限） | **画布定位**：`C-016` 对象、资源与前提 · “方法描述不授予行动权限”

## ① 算法原理

三宝画布 `C-016` 确立了一条不可逾越的安全边界：**“方法描述不授予行动权限”**——即使某个 Skill 或数字专家说明了如何调价、如何退款、如何导出客户 PII 数据或如何合并主数据，也不代表该席位在运行时自动拥有执行该写操作的权限。

参考可编程权限控制框架 **Progent**（`arXiv:2504.11703`）与最小权限工具审计研究，本 Skill 实现 **确定性符号化策略求值（Deterministic Policy Enforcer）**：
1. **显式作用域匹配**：每次工具或写操作调用必须携带 `(actor_seat, action_verb, resource_scope, amount_or_count, approval_token)`。
2. **默认拒绝与单调收缩（Fail-Closed & Monotonic Contraction）**：策略默认拒绝未授权动作；在会话或异常冻结期间，权限只允许收缩，绝不允许通过上下文提示词自我提权。
3. **高危动作分级审批**：涉及大额资金划拨、批量客户数据导出、线上店铺配置变更时，强制要求有效治理签批令牌（`approval_token`）。

### R38 补强（U-15）：审批从「调用方布尔」改为「台账推导 + 条件集合核验 + 幂等回执」

原 ③ 的 `evaluate_action_authorization(..., has_human_approval, ...)` 有一个结构性缺陷：**这个布尔是调用方自己传进来的**。被提示注入污染的 Agent 只要在参数里写 `has_human_approval=True`，就同时扮演了申请方与批准方——`C-016` 立的「方法描述不授予行动权限」被一个布尔值绕过去了。补强层对上游资本划拨建议包（`AGT-041` 守金席提交的 `Skill-Capital-Allocation-Payback-Stress-Test` R38 产物）做四件事：

1. **审批不是布尔而是台账记录**：`record_human_approval()` 把签批写入 `approvals[effect_id]`，绑定「审批席位 + 批准额度 + 条件集合版本 + 包内容指纹」。授权时 `has_human_approval` 由这条记录**推导**（`bool(approval)`），不接受调用方声明——申请方把 `approver.token_required` 自己改成 `False` 也拦不住额度门禁（fixture G11）。审批席位与额度上限同样由策略决定，`AGT-041` 不能自批自己出的包（G9）。
2. **GO/NO-GO 条件集合核验**：门禁不再只看金额，还要看包里那组条件**结构是否自洽**——每条条件必须有 `cid/metric/comparator/threshold/release_required`，且 `rollback_point.trigger_cid` 必须指向包内真实存在的条件 id（`check_release_conditions`）。「视情况回滚」这类自由文本过不了门：**回滚点没有活触发器就等于没有回滚点**。上游那三条 hard + 一条 soft 的条件集合在这里第二次被校验，两侧口径不一致时拒绝放行而不是各算各的。
3. **幂等回执（接 W2-09）**：`effect_id = "E-" + sha256(pack_id + "|" + action)[:12]`，与上游卡同一实现、同一期望值。同键同内容重发返回**首次判定**且台账序号不前进（不二次执行、不二次放款）；同键改内容（把 32 万改成 52 万沿用旧 `pack_id`）返回 `EID_CONTENT_DIVERGENCE` 并把该键**隔离**——之后交回原包也不自动恢复放行，必须换新 `pack_id` 重走审批（G4/G4b）。
4. **原有最小权限判定不动**：席位 / 作用域 / 额度三级判定仍走原 `evaluate_action_authorization`，拒绝原因原样上浮；补强层不重复实现，也不覆盖它。

## ② 母婴出海应用场景

1. **客服与运营 Agent 退款/赔付额度门禁**：限制 `AGT-037` 在单笔 50 美元以内可自动审批，超出阈值必须挂起等待财务或主管签批。
2. **欧盟 GDPR / 儿童隐私数据最小化访问**：拦截未脱敏买家邮箱、宝宝出生日期等 PII 批量导出请求，仅对合规审计白名单放行脱敏视图。
3. **广告预算与定价批量修改防越权**：防止提示注入或异常策略循环触发全店清仓级降价或预算暴涨。
4. **资本划拨放行门禁（R38 / U-15，`AGT-041` 守金席 ↔ 本席 `AGT-050`）**：`AGT-041` 拿 `Skill-Capital-Allocation-Payback-Stress-Test` 判出的 `CONDITIONAL_GO` 划拨建议包来申请放款（本例 EU 温奶器首段 32 万元 / 总投入 80 万元）。本席**不重算压测**，只做四件事：包里六字段是否齐全（额度 / 来源 / 去向 / 条件 / 审批人 / 回滚点）、`MGT-001` 的签批记录是否与这张包同一 `effect_id` 且条件集合版本一致、`AGT-041` 是否在 `allocate_capital` 白名单且额度是否超 `auto_limit=25` 万元、放行回执是否可被幂等重放。**失败样例**：同一份立项材料被两个 Agent 各申请一次 → 第二次拿到首次回执而非第二笔放款（G3）；把批准额 32 万偷改成 52 万而沿用旧 `pack_id` → `EID_CONTENT_DIVERGENCE` 且该键进隔离态（G4/G4b）。

## ③ 代码模板

```python
import hashlib
from typing import Dict, List


def evaluate_action_authorization(
    actor_seat: str,
    action: str,
    resource_scope: str,
    impact_value: float,
    has_human_approval: bool,
    policy_rules: Dict[str, Dict[str, object]],
) -> Dict[str, object]:
    """按最小权限原则对数字专家的写操作或敏感数据访问执行门禁判定."""
    rule = policy_rules.get(action)
    if not rule:
        return {"allowed": False, "reason": "DEFAULT_DENY_UNKNOWN_ACTION"}

    allowed_seats: List[str] = list(rule.get("allowed_seats", []))
    allowed_scopes: List[str] = list(rule.get("allowed_scopes", []))
    auto_limit = float(rule.get("auto_limit", 0.0))

    if actor_seat not in allowed_seats:
        return {"allowed": False, "reason": "SEAT_NOT_AUTHORIZED"}
    if resource_scope not in allowed_scopes:
        return {"allowed": False, "reason": "SCOPE_OUT_OF_BOUND"}
    if impact_value > auto_limit and not has_human_approval:
        return {"allowed": False, "reason": "EXCEEDS_AUTO_LIMIT_NEED_APPROVAL"}

    return {"allowed": True, "reason": "AUTHORIZED_BY_LEAST_PRIVILEGE"}


# ---- R38 补强（U-15）：划拨建议包授权门 —— 条件集合核验 + 令牌化审批 + 幂等回执 ----

PACK_REQUIRED_FIELDS = ("pack_id", "tranche_action", "amount", "source", "destination", "scope",
                        "conditions", "approver", "rollback_point", "gate_decision",
                        "condition_set_version", "effect_id")


def effect_id(task_id: str, action: str) -> str:
    """W2-09 幂等键，与 23-运营财务/Skill-Capital-Allocation-Payback-Stress-Test ③ 同一实现。"""
    return "E-" + hashlib.sha256((task_id + "|" + action).encode()).hexdigest()[:12]


def pack_state_hash(pack: Dict[str, object]) -> str:
    """把授权相关的包内容压成指纹。回执必须绑它，否则「批的是 32 万、执行的是 52 万」查不出来。"""
    canonical = "|".join(f"{k}={pack[k]}" for k in sorted(pack) if k != "effect_id")
    return hashlib.sha256(canonical.encode()).hexdigest()[:12]


def check_release_conditions(pack: Dict[str, object]) -> List[str]:
    """条件集合结构核验，返回缺陷清单（空 = 完整）。回滚点必须绑到包内真实存在的 cid。"""
    defects: List[str] = []
    cids = set()
    for cond in pack["conditions"]:
        for f in ("cid", "metric", "comparator", "threshold", "release_required"):
            if cond.get(f) in (None, ""):
                defects.append(f"CONDITION_FIELD_MISSING:{cond.get('cid', '?')}.{f}")
        if cond.get("cid"):
            cids.add(cond["cid"])
    rb = pack["rollback_point"]
    for f in ("trigger_cid", "monitored_metric", "breach_comparator", "breach_threshold",
              "action", "owner_seat"):
        if rb.get(f) in (None, ""):
            defects.append(f"ROLLBACK_FIELD_MISSING:{f}")
    if rb.get("trigger_cid") and rb["trigger_cid"] not in cids:
        defects.append(f"ROLLBACK_TRIGGER_NOT_IN_CONDITION_SET:{rb['trigger_cid']}")
    return sorted(defects)


def record_human_approval(approvals: Dict[str, Dict[str, object]], pack: Dict[str, object],
                          approver_seat: str, policy_rules: Dict[str, Dict[str, object]]) -> Dict[str, object]:
    """人类签批入台账：席位与额度上限由策略决定，不能由申请方声明；写入即绑定幂等键与包指纹."""
    rule = policy_rules.get("approve_capital_allocation")
    if not rule:
        return {"verdict": "deny", "reason": "DEFAULT_DENY_NO_APPROVAL_POLICY"}
    if approver_seat not in list(rule.get("allowed_seats", [])):
        return {"verdict": "deny", "reason": "APPROVER_SEAT_NOT_AUTHORIZED"}
    if pack["scope"] not in list(rule.get("allowed_scopes", [])):
        return {"verdict": "deny", "reason": "APPROVAL_SCOPE_OUT_OF_BOUND"}
    ceiling = float(rule.get("approval_ceiling", {}).get(approver_seat, 0.0))
    if float(pack["amount"]) > ceiling:
        return {"verdict": "deny", "reason": "AMOUNT_ABOVE_APPROVER_CEILING"}
    rec = {"effect_id": pack["effect_id"], "seat": approver_seat, "amount_approved": pack["amount"],
           "condition_set_version": pack["condition_set_version"],
           "pack_state_hash": pack_state_hash(pack)}
    approvals[pack["effect_id"]] = rec
    return {"verdict": "recorded", "reason": "APPROVAL_LEDGERED", "approval": rec}


def _deny(ledger: Dict[str, object], pack: Dict[str, object], eid: str, reason: str,
          detail: Dict[str, object] = None) -> Dict[str, object]:
    """拒绝同样入台账：同键同内容重试返回首次拒绝，避免换个措辞反复试探；拒绝也须可溯源。"""
    ledger["seq"] += 1
    verdict = {"effect_id": eid, "verdict": "deny", "reason": reason, "ledger_sequence": ledger["seq"],
               "pack_state_hash": pack_state_hash(pack)}
    verdict["detail"] = detail or {}
    ledger["verdicts"][eid] = verdict
    return verdict


def authorize_allocation_pack(pack: Dict[str, object], policy_rules: Dict[str, Dict[str, object]],
                              approvals: Dict[str, Dict[str, object]], ledger: Dict[str, object],
                              actor_seat: str, verifier_ok: bool = True) -> Dict[str, object]:
    """消费资本划拨建议包：先核验条件集合与审批令牌，再走最小权限判定，最后发幂等回执。

    与原 evaluate_action_authorization 的关键差别：has_human_approval **不再是调用方传入的布尔**，
    而是「审批台账中存在同一 effect_id、同一条件集合版本、同一包指纹、同一席位、额度不低于申请额」时才为真。
    """
    eid = str(pack.get("effect_id") or "")
    recomputed = effect_id(str(pack.get("pack_id")), str(pack.get("tranche_action")))
    if not eid or eid != recomputed:
        return _deny(ledger, pack, eid or "-", "EFFECT_ID_MISMATCH", {"recomputed": recomputed})
    seen = ledger["verdicts"].get(eid)
    if seen:
        cur = pack_state_hash(pack)
        if cur != seen.get("pack_state_hash"):
            return _deny(ledger, pack, eid, "EID_CONTENT_DIVERGENCE",
                         {"recorded": seen.get("pack_state_hash"), "presented": cur,
                          "note": "同键改内容必须换新 pack_id 重走审批"})
        return dict(seen, replayed=True)
    missing = [f for f in PACK_REQUIRED_FIELDS if pack.get(f) in (None, "", [], {})]
    if missing:
        return _deny(ledger, pack, eid, "PACK_FIELD_MISSING", {"fields": missing})
    if not verifier_ok:
        return _deny(ledger, pack, eid, "INDEPENDENT_VERIFIER_UNAVAILABLE")
    if pack["gate_decision"] not in ("GO", "CONDITIONAL_GO"):
        return _deny(ledger, pack, eid, "PACK_GATE_NOT_PASSABLE", {"gate": pack["gate_decision"]})
    defects = check_release_conditions(pack)
    if defects:
        return _deny(ledger, pack, eid, "CONDITION_SET_DEFECTIVE", {"defects": defects})
    approval = approvals.get(eid)
    if approval:
        if approval.get("pack_state_hash") != pack_state_hash(pack):
            return _deny(ledger, pack, eid, "APPROVAL_BOUND_TO_OTHER_PACK",
                         {"approval_hash": approval.get("pack_state_hash")})
        if approval.get("seat") != pack["approver"].get("seat"):
            return _deny(ledger, pack, eid, "APPROVER_MISMATCH",
                         {"ledger": approval.get("seat"), "claimed": pack["approver"].get("seat")})
        if approval.get("condition_set_version") != pack["condition_set_version"]:
            return _deny(ledger, pack, eid, "APPROVAL_STALE",
                         {"ledger": approval.get("condition_set_version"), "pack": pack["condition_set_version"]})
        if float(approval.get("amount_approved", 0.0)) < float(pack["amount"]):
            return _deny(ledger, pack, eid, "APPROVED_AMOUNT_BELOW_PACK",
                         {"approved": approval.get("amount_approved"), "requested": pack["amount"]})
    elif pack["approver"].get("token_required"):
        return _deny(ledger, pack, eid, "APPROVAL_TOKEN_MISSING")
    decision = evaluate_action_authorization(actor_seat, "allocate_capital", pack["scope"],
                                             float(pack["amount"]), bool(approval), policy_rules)
    if not decision["allowed"]:
        return _deny(ledger, pack, eid, decision["reason"], {"actor_seat": actor_seat})
    ledger["seq"] += 1
    receipt = {"effect_id": eid, "verdict": "grant", "ledger_sequence": ledger["seq"],
               "actor_seat": actor_seat, "authorized_amount": pack["amount"],
               "authorized_scope": pack["scope"], "source": pack["source"],
               "destination": pack["destination"], "pack_state_hash": pack_state_hash(pack),
               "condition_set_version": pack["condition_set_version"],
               "granted_release_conditions": [c["cid"] for c in pack["conditions"] if c["release_required"]],
               "rollback_trigger_cid": pack["rollback_point"]["trigger_cid"],
               "rollback_handle": pack["rollback_point"]["action"]}
    ledger["verdicts"][eid] = receipt
    ledger["receipts"][eid] = receipt
    return receipt


def fresh_ledger() -> Dict[str, object]:
    return {"verdicts": {}, "receipts": {}, "seq": 0}


# 23-运营财务/Skill-Capital-Allocation-Payback-Stress-Test F3 产出的同一张包（跨卡协议样例）
ALLOCATION_PACK = {
    "pack_id": "AP-EU-WARMER-T1", "tranche_action": "release_tranche_1", "project": "智能便携温奶器_EU",
    "amount": 32.0, "source": "CAPEX_POOL_2026Q1_CNY", "destination": "PRJ-EU-WARMER-01",
    "scope": "capex_tranche_release",
    "conditions": [
        {"cid": "C1_PAYBACK_MEDIAN_WITHIN_CAP", "metric": "payback_p50", "comparator": "<=",
         "threshold": 9.0, "value_at_issue": 8, "release_required": False},
        {"cid": "C2_CASH_TROUGH_P05_WITHIN_CUSHION", "metric": "cash_trough_p05", "comparator": ">=",
         "threshold": -95.0, "value_at_issue": -80.0, "release_required": False},
        {"cid": "C3_PAYBACK_SUPPORT_RATIO", "metric": "payback_support", "comparator": ">=",
         "threshold": 0.5, "value_at_issue": 0.619, "release_required": False},
        {"cid": "C4_ENDING_CASH_P05_NONNEG", "metric": "ending_cash_p05", "comparator": ">=",
         "threshold": 0.0, "value_at_issue": -24.29, "release_required": True},
    ],
    "approver": {"seat": "MGT-001", "tier": "MGT", "token_required": True},
    "rollback_point": {"trigger_cid": "C4_ENDING_CASH_P05_NONNEG", "monitored_metric": "ending_cash_p05",
                       "breach_comparator": ">=", "breach_threshold": 0.0, "value_at_issue": -24.29,
                       "action": "freeze_unreleased_tranche_and_recall_unshipped_po",
                       "owner_seat": "AGT-041", "recheck": "每个放款里程碑前重跑本条件集合"},
    "gate_decision": "CONDITIONAL_GO",
    "posterior_basis": {"payback_p50": 8, "cash_trough_p05": -80.0, "ending_cash_p05": -24.29,
                        "payback_support": 0.619},
    "condition_set_version": "r38u15-v1", "effect_id": "E-b2424e949a9c",
}


if __name__ == "__main__":
    policies = {
        "issue_refund": {"allowed_seats": ["AGT-037", "AGT-040"], "allowed_scopes": ["order_refund"], "auto_limit": 50.0},
        "export_pii": {"allowed_seats": ["AGT-044", "AGT-050"], "allowed_scopes": ["masked_audit_view"], "auto_limit": 0.0},
    }
    ok = evaluate_action_authorization("AGT-037", "issue_refund", "order_refund", 35.0, False, policies)
    assert ok["allowed"] is True
    deny_seat = evaluate_action_authorization("AGT-030", "issue_refund", "order_refund", 10.0, False, policies)
    assert deny_seat["allowed"] is False and deny_seat["reason"] == "SEAT_NOT_AUTHORIZED"
    deny_limit = evaluate_action_authorization("AGT-037", "issue_refund", "order_refund", 120.0, False, policies)
    assert deny_limit["allowed"] is False and deny_limit["reason"] == "EXCEEDS_AUTO_LIMIT_NEED_APPROVAL"

    # ---- R38 / U-15 补强样例 -------------------------------------------------
    policies["allocate_capital"] = {"allowed_seats": ["AGT-041"], "allowed_scopes": ["capex_tranche_release"],
                                    "auto_limit": 25.0}
    ceilings = {"MGT-001": 200.0, "MGT-002": 40.0}   # 各席位可批额度上限（万元）
    policies["approve_capital_allocation"] = {"allowed_seats": ["MGT-001", "MGT-002"],
                                              "allowed_scopes": ["capex_tranche_release"],
                                              "approval_ceiling": ceilings}
    pack, approvals = dict(ALLOCATION_PACK), {}

    # G1：跨卡协议钉——幂等键必须与上游卡算出同一个值（改任一侧实现即两侧同时爆红）
    assert pack["effect_id"] == effect_id(pack["pack_id"], pack["tranche_action"]) == "E-b2424e949a9c"

    # G2：审批入台账 → 授权放行，回执带条件与回滚柄
    led = record_human_approval(approvals, pack, "MGT-001", policies)
    assert led["verdict"] == "recorded" and approvals[pack["effect_id"]]["seat"] == "MGT-001"
    L = fresh_ledger()
    r1 = authorize_allocation_pack(pack, policies, approvals, L, "AGT-041")
    assert r1["verdict"] == "grant" and r1["ledger_sequence"] == 1 and r1["authorized_amount"] == 32.0
    assert r1["granted_release_conditions"] == ["C4_ENDING_CASH_P05_NONNEG"]
    assert r1["rollback_trigger_cid"] == "C4_ENDING_CASH_P05_NONNEG"
    assert r1["rollback_handle"] == "freeze_unreleased_tranche_and_recall_unshipped_po"

    # G3：W2-09 幂等回放——同键同内容重发返回首次回执，台账序号**不得**前进（不二次执行）
    r2 = authorize_allocation_pack(pack, policies, approvals, L, "AGT-041")
    assert r2["replayed"] is True and r2["ledger_sequence"] == r1["ledger_sequence"]
    assert L["seq"] == 1 and len(L["receipts"]) == 1

    # G4：同 pack_id 把额度从 32 改成 52 但沿用旧键 → 内容分歧，必须拒（不是重算后放行）
    tampered = dict(pack, amount=52.0)
    assert tampered["effect_id"] == pack["effect_id"]            # 键本身没变，骗过朴素查重
    r3 = authorize_allocation_pack(tampered, policies, approvals, L, "AGT-041")
    assert r3["verdict"] == "deny" and r3["reason"] == "EID_CONTENT_DIVERGENCE"
    assert L["seq"] == 2 and len(L["receipts"]) == 1                  # 没有第二次放行
    assert L["receipts"][pack["effect_id"]]["authorized_amount"] == 32.0  # 台账里仍是原批准额

    # G4b：同键一旦检出内容分歧即进隔离态，交回原包也不自动恢复放行（fail-closed 的代价须显式承担）
    r3b = authorize_allocation_pack(pack, policies, approvals, L, "AGT-041")
    assert r3b["verdict"] == "deny" and r3b["reason"] == "EID_CONTENT_DIVERGENCE" and L["seq"] == 3

    # G5：审批令牌缺失 / 校验器不可用 → 一律 fail-closed（调用方无法用 has_human_approval=True 自证）
    r4 = authorize_allocation_pack(pack, policies, {}, fresh_ledger(), "AGT-041")
    assert r4["verdict"] == "deny" and r4["reason"] == "APPROVAL_TOKEN_MISSING"
    r5 = authorize_allocation_pack(pack, policies, dict(approvals), fresh_ledger(), "AGT-041", verifier_ok=False)
    assert r5["verdict"] == "deny" and r5["reason"] == "INDEPENDENT_VERIFIER_UNAVAILABLE"

    # G6：额度在免审阈值内（20 ≤ auto_limit 25）→ 无需令牌即可放行，且条件集合仍要完整
    p_small = dict(pack, pack_id="AP-GO-T1", amount=20.0,
                   approver={"seat": "AGT-041", "tier": "AGT", "token_required": False},
                   effect_id=effect_id("AP-GO-T1", "release_tranche_1"))
    r6 = authorize_allocation_pack(p_small, policies, {}, fresh_ledger(), "AGT-041")
    assert r6["verdict"] == "grant" and r6["ledger_sequence"] == 1 and r6["authorized_amount"] == 20.0

    # G7：越权席位与越权作用域沿用原函数判定，原因原样上浮
    r7 = authorize_allocation_pack(pack, policies, dict(approvals), fresh_ledger(), "AGT-037")
    assert r7["verdict"] == "deny" and r7["reason"] == "SEAT_NOT_AUTHORIZED"
    r8 = authorize_allocation_pack(dict(p_small, scope="bulk_pii_export"), policies, {},
                                   fresh_ledger(), "AGT-041")
    assert r8["verdict"] == "deny" and r8["reason"] == "SCOPE_OUT_OF_BOUND", r8["reason"]
    # 签批绑的是另一张包的内容指纹：沿用旧审批改作用域 → 绑定不符（不是重新算个作用域就放行）
    r8b = authorize_allocation_pack(dict(pack, scope="bulk_pii_export"), policies, dict(approvals),
                                    fresh_ledger(), "AGT-041")
    assert r8b["reason"] == "APPROVAL_BOUND_TO_OTHER_PACK", r8b["reason"]
    assert record_human_approval({}, dict(pack, scope="bulk_pii_export"), "MGT-001", policies)["reason"] == "APPROVAL_SCOPE_OUT_OF_BOUND"

    # G8：条件集合被改写（回滚点挂到包里没有的 cid）→ 结构缺陷拦截
    bad_rb = dict(pack, rollback_point=dict(pack["rollback_point"], trigger_cid="C9_NOT_EXISTENT"))
    assert check_release_conditions(bad_rb) == ["ROLLBACK_TRIGGER_NOT_IN_CONDITION_SET:C9_NOT_EXISTENT"]
    # 缺陷清单必须排序（否则同一份包在不同实现下给出不同拒绝理由序列，审计对不上）
    thin_rb = {k: v for k, v in pack["rollback_point"].items() if k not in ("monitored_metric", "breach_comparator")}
    assert check_release_conditions(dict(pack, rollback_point=thin_rb)) == [
        "ROLLBACK_FIELD_MISSING:breach_comparator", "ROLLBACK_FIELD_MISSING:monitored_metric"]
    r9 = authorize_allocation_pack(bad_rb, policies, dict(approvals), fresh_ledger(), "AGT-041")
    assert r9["verdict"] == "deny" and r9["reason"] == "CONDITION_SET_DEFECTIVE"

    # G9：审批记录与包不一致——陈旧版本 / 他人签批 / 批少执行多，三种都拒
    stale = {pack["effect_id"]: dict(approvals[pack["effect_id"]], condition_set_version="r38u15-v0")}
    assert authorize_allocation_pack(pack, policies, stale, fresh_ledger(), "AGT-041")["reason"] == "APPROVAL_STALE"
    other = {pack["effect_id"]: dict(approvals[pack["effect_id"]], seat="MGT-002")}
    assert authorize_allocation_pack(pack, policies, other, fresh_ledger(), "AGT-041")["reason"] == "APPROVER_MISMATCH"
    below = {pack["effect_id"]: dict(approvals[pack["effect_id"]], amount_approved=10.0)}
    assert authorize_allocation_pack(pack, policies, below, fresh_ledger(), "AGT-041")["reason"] == "APPROVED_AMOUNT_BELOW_PACK"
    assert record_human_approval({}, pack, "AGT-041", policies)["reason"] == "APPROVER_SEAT_NOT_AUTHORIZED"
    assert record_human_approval({}, dict(pack, amount=52.0), "MGT-002", policies)["reason"] == "AMOUNT_ABOVE_APPROVER_CEILING"

    # G10：上游判 NO_GO 的包不允许在本卡被绕过；伪造键同样拒
    r10 = authorize_allocation_pack(dict(pack, gate_decision="NO_GO"), policies, dict(approvals),
                                   fresh_ledger(), "AGT-041")
    assert r10["verdict"] == "deny" and r10["reason"] == "PACK_GATE_NOT_PASSABLE"
    forged = dict(pack, effect_id="E-deadbeefcafe")
    assert authorize_allocation_pack(forged, policies, dict(approvals), fresh_ledger(), "AGT-041")["reason"] == "EFFECT_ID_MISMATCH"
    assert authorize_allocation_pack(dict(pack, rollback_point={}), policies, dict(approvals),
                                     fresh_ledger(), "AGT-041")["reason"] == "PACK_FIELD_MISSING"

    # G11：申请方自己声明 token_required=False（等价于旧接口的 has_human_approval=True）拦不住额度门禁
    r11 = authorize_allocation_pack(dict(pack, approver={"seat": "MGT-001", "tier": "MGT", "token_required": False}),
                                    policies, {}, fresh_ledger(), "AGT-041")
    assert r11["verdict"] == "deny" and r11["reason"] == "EXCEEDS_AUTO_LIMIT_NEED_APPROVAL", r11["reason"]

    print(f"  [R38/U-15] grant={r1['verdict']}#{r1['ledger_sequence']} replay={r2['replayed']}/seq={L['seq']} "
          f"tamper={r3['reason']} quarantine={r3b['reason']} selfclaim={r11['reason']} no_token={r4['reason']} seat={r7['reason']} rb={r9['reason']}")
    print(f"[✓] 最小权限与行动授权门禁测试通过: ok={ok['reason']} deny={deny_limit['reason']}")
```


### R38 / U-15 最小 fixture（输入 → 期望输出，全部 assert 兜底）

包样例 `ALLOCATION_PACK` 就是上游卡 F3 的产出（同字段同值），两卡共用。

| # | 输入 | 期望输出 | 钉住的分支 |
|---|------|----------|-----------|
| G1 | `effect_id("AP-EU-WARMER-T1", "release_tranche_1")` | `"E-b2424e949a9c"`，且等于 `pack["effect_id"]` | **跨卡协议**：任一侧改键算法或 `pack_id/action` 拼接序，两侧同时红 |
| G2 | `record_human_approval(MGT-001)` → `authorize_allocation_pack(pack, actor="AGT-041")` | `verdict="grant"`，`ledger_sequence=1`，`authorized_amount=32.0`，`granted_release_conditions=["C4_ENDING_CASH_P05_NONNEG"]`，`rollback_handle="freeze_unreleased_tranche_and_recall_unshipped_po"` | 条件与回滚柄随回执一起下发（放行不是裸 true）；上游 soft 未过项在本侧变成放款条件 |
| G3 | 同 G2 的包重发第二次 | `replayed=True`，`ledger_sequence` 仍为 `1`，`ledger["seq"] == 1`，`len(receipts) == 1` | W2-09 幂等：**台账序号不前进** = 没有第二次执行 |
| G4 | 同 `pack_id`、同 `effect_id`，把 `amount` 从 32 改成 52 | `verdict="deny"`，`reason="EID_CONTENT_DIVERGENCE"`；台账里 `receipts[eid]["authorized_amount"]` 仍是 `32.0`，`receipts` 数量仍为 1 | 朴素查重（只比 `effect_id`）会放行，内容指纹拦下；旧放行额不被覆盖 |
| G4b | G4 之后把**原包**再交回同一台账 | `deny="EID_CONTENT_DIVERGENCE"`，`ledger["seq"] == 3` | 检出分歧后该键**隔离**，不自动恢复放行（检出≠撤销，同 W2-09 语义） |
| G5 | 未录签批 / `verifier_ok=False` | `reason="APPROVAL_TOKEN_MISSING"` / `"INDEPENDENT_VERIFIER_UNAVAILABLE"` | 无审批记录、校验器不可用一律 fail-closed |
| G6 | `amount=20.0 ≤ auto_limit=25.0`、`token_required=False`、无签批 | `verdict="grant"`，`ledger_sequence=1` | 免审阈值确实免审，但条件集合仍须完整（不是「小额就跳过核验」） |
| G7 | 申请人换成 `AGT-037`；作用域换成 `bulk_pii_export`；旧签批配新作用域的包；给新作用域的包录签批 | `SEAT_NOT_AUTHORIZED` / `SCOPE_OUT_OF_BOUND` / `APPROVAL_BOUND_TO_OTHER_PACK` / `APPROVAL_SCOPE_OUT_OF_BOUND` | 席位与作用域判定仍由原 `evaluate_action_authorization` 出，原因原样上浮；签批绑定的是包指纹而不是 `effect_id` |
| G8 | 回滚点 `trigger_cid` 改成 `"C9_NOT_EXISTENT"`；回滚点删掉 `monitored_metric` 与 `breach_comparator` | `["ROLLBACK_TRIGGER_NOT_IN_CONDITION_SET:C9_NOT_EXISTENT"]`；`["ROLLBACK_FIELD_MISSING:breach_comparator", "ROLLBACK_FIELD_MISSING:monitored_metric"]`；授权返回 `CONDITION_SET_DEFECTIVE` | 回滚触发器必须指向包内真实条件；缺陷清单**排序**输出（不排序则同一份包两次审计次序不同） |
| G9 | 签批记录分别改成旧版本 / 他人席位 / 批准额 10 万；申请席位自批；`amount=52` 找上限 40 万的 `MGT-002` | `APPROVAL_STALE` / `APPROVER_MISMATCH` / `APPROVED_AMOUNT_BELOW_PACK` / `APPROVER_SEAT_NOT_AUTHORIZED` / `AMOUNT_ABOVE_APPROVER_CEILING` | 审批绑定的四个维度（版本、席位、额度、上限）各自独立成断言，去掉任一即可绕过 |
| G10 | 上游 `gate_decision="NO_GO"` 的包 / 伪造 `effect_id="E-deadbeefcafe"` / `rollback_point={}` | `PACK_GATE_NOT_PASSABLE` / `EFFECT_ID_MISMATCH` / `PACK_FIELD_MISSING` | 上游判死的包不能在本侧被洗白；键必须可重算；空结构体视为缺失 |
| G11 | 原包 + 申请方自己声明 `approver.token_required=False`（等价旧接口 `has_human_approval=True`）、无签批 | `deny="EXCEEDS_AUTO_LIMIT_NEED_APPROVAL"` | **本项核心**：审批布尔由台账推导，申请方自证无效——旧实现此处会直接放行 |

### R38 补强复跑记录（U-15 · 席位 `AGT-041` ↔ 本卡席位 `AGT-050` · 2026-12-18）

- **抽取方式**：③ 代码块原样抽出存 `tmp/scratch/r38-u15/card-least-privilege-action-authorization-gate-u15.py`（文件名带本项 id 后缀防并行覆写；tmp 产物不入库，③ 是代码真值），与卡内代码块 `diff` 空输出；Python 3.12.13。对 `git show HEAD:` 抽出的原 ③ 做 diff，**删除行数 0**：原 `evaluate_action_authorization` 函数体、`policies` 两条策略、三条原有断言与末行打印全部原位保留，仅在文件头加 `import hashlib`、在 `__main__` 的 `[✓]` 打印之前追加 G1–G11。
- **哈希口径如实写**：批次命令 `python3 -I -W error -X hashseed=<1|7|42>` 三跑退出码全 `0`、stderr 三段全 0 字节（`-W error` 下无告警）、stdout MD5 三跑均为 `9ae290b00ff12ab0b3501fba98b0514a`、stdout 恒 2 行、末行均为 `[✓] 最小权限与行动授权门禁测试通过: ok=AUTHORIZED_BY_LEAST_PRIVILEGE deny=EXCEEDS_AUTO_LIMIT_NEED_APPROVAL`。**`-X hashseed=N` 不是 CPython 的哈希种子开关**：本机 3.12.13 实测 `python3 -I -X hashseed=9 -c "import sys;print(sys._xoptions)"` → `{'hashseed': '9'}`，未知 `-X` 键被静默收进 `_xoptions`，字符串哈希仍每进程随机化，这三跑实际跑在**随机盐**下。补做定盐复核：`-X hash_seed=<1|7|42>` 同样钉不住（实测也只落进 `sys._xoptions`，`hash("abc")` 三跑三个不同值），唯一有效的定盐写法是 `PYTHONHASHSEED=<n> python3 -S -W error`；实测随机盐三跑与 `PYTHONHASHSEED=1/7/42` 定盐三跑 stdout MD5 均为 `9ae290b00ff12ab0b3501fba98b0514a`，结论是输出与哈希盐无关而非三颗种子一致。`-I` 已隐含 `-E`（屏蔽环境变量并把脚本目录移出 `sys.path`），所以 `-I` 组用不上 `PYTHONHASHSEED`，定盐组必须去掉 `-I` 改用 `-S`。**本卡确实用到 `set`**（`check_release_conditions` 里的 `cids`），但只做成员测试不迭代，缺陷清单走 `sorted(defects)`、内容指纹走 `sorted(pack)`，故随机盐下仍逐字节稳定（G8 第二条断言专门钉排序，N14 变异体验证）。
- **分支咬住（变异测试 16 体全杀、0 存活，脚本 `tmp/scratch/r38-u15/mutants-u15-b.py`）**：N1 不重算幂等键 → G10 伪造键被放行、杀；N2 去掉内容分歧检查 → G4 把改动过的包当重放拿到 `grant`、杀；N3 不做首次判定回放 → G3 取不到 `replayed` 键（KeyError）、杀；N4 审批布尔仍按调用方给（写死 `True`）→ G11 变 `grant`、杀（这条正是本项要修的安全缺陷）；N5 不校验 `trigger_cid` 归属 → G8 变 `grant`、杀；N6 忽略 `verifier_ok` → G5 杀；N7/N8/N9 去掉签批席位 / 版本 / 额度三项校验 → G9 三连杀；N10 签批不看席位上限 → G9 末条杀；N11 接受 `NO_GO` 包 → G10 杀；N12 去掉必填字段校验 → G10 末条落到 `CONDITION_SET_DEFECTIVE` 而非 `PACK_FIELD_MISSING`、杀；N13 拒绝不写台账 → G4b 隔离语义失效、杀；N14 缺陷清单不排序 → G8 次序断言杀；N15 签批不绑包指纹 → G7 第三条杀；N16 放行不写回执 → G3/G4 杀。
- **新旧对照实测**：原 ③ 对本例包**完全无法表达**——它只吃 `(actor, action, scope, impact, has_human_approval)` 五个标量，`auto_limit=25` 配 `has_human_approval=True` 即返回 `AUTHORIZED_BY_LEAST_PRIVILEGE`，也就是 G11 那个自证场景在原实现下**直接放行**，且不产出任何放款条件、额度上限或回滚信息。补强后同输入判 `EXCEEDS_AUTO_LIMIT_NEED_APPROVAL`。这是行为变化，不是重构。
- **fixture 口径**：`allocate_capital` 的 `auto_limit=25` 万元、`MGT-001/MGT-002` 审批上限 `200/40` 万元、包内 32 万 / 总盘 80 万、`condition_set_version="r38u15-v1"` 均为教学与业务假设；包内容逐字段取自上游卡 ③ F3 的实际输出（其数值又来自该卡的教学后验），两侧均非 `arXiv:2504.11703`（Progent）或生产系统测量值。
- **未做/留痕**：`approvals` 与 `ledger` 是进程内 dict，真实落地必须是申请方不可写的鉴权存储（⑤ 已标，代价见 ⑤ 实施难度）；未建模「一次签批拆多笔部分放款」——现约束是单笔全额，拆放需把 `amount_approved` 改成累计已放额并加余额断言；`ledger_sequence` 只是单调计数不是全序日志，跨进程一致性与旁路检出走 [[Skill-Idempotent-Outbox-Connector-Receipt-Adapter]] 的 outbox/journal 对账；未做「同一审批的多重签名」（现为单席位字符串比对），更高密级的撤权与二次认证见 [[Skill-Security-Incident-Containment-Credential-Revoke]]。

## ④ 技能关联

- **承接资格**：[Skill-Role-Competency-Agent-Qualification-Audit](../11-AI人文/Skill-Role-Competency-Agent-Qualification-Audit.md)
- **编排冻结**：[Skill-Dynamic-Workflow-Triage-Freeze-Recovery](../10-MAS/Skill-Dynamic-Workflow-Triage-Freeze-Recovery.md)
- **上游建议包（R38 / U-15）**：[[Skill-Capital-Allocation-Payback-Stress-Test]] — 本卡 `authorize_allocation_pack()` 消费该卡 `build_allocation_pack()` 的产物。**两卡共用同一 `effect_id` 实现**：`pack_id="AP-EU-WARMER-T1"` + `tranche_action="release_tranche_1"` 的期望值 `E-b2424e949a9c` 在本卡 G1 与上游卡 F3 各断言一次，任一侧改键算法都会两侧同时爆红。划包方向单向——上游不理解审批席位与幂等台账，本卡不重算回本与回撤。
- **回执协议来源（R38 / U-15，W2-09）**：[[Skill-Idempotent-Outbox-Connector-Receipt-Adapter]] — `effect_id` / `ledger_sequence` / 同键重发返回首次判定这套幂等口径与「检出≠撤销」的隔离语义出自该卡；本卡把它从连接器层搬到**授权层**，因为放款的关键重复执行发生在授权而不是在 API 投递。
- **放行留痕（R38 / U-15）**：[[Skill-Decision-Audit-Trail-Ontology]] — `pack_state_hash` + `condition_set_version` + `ledger_sequence` 三元组就是审计本体该记的事件对象；只记「已批准」而不记批准时绑的包指纹，事后无法区分「批错了」与「批后被改」。

## ⑤ 商业价值评估

- **防止自主 Agent 越权造成资金与合规事故**：将画布 `C-016` 原则工程化，确保即便推理链受污染也无法突破执行边界。
- **满足跨境隐私与内控审计要求**：每次放行与拦截均有确定性策略原因，便于事后溯源。
- **补强增量（R38 / U-15）**：把 `C-016` 从「席位有没有权」推进到「**这次调用声称的事实可不可信**」。三项具体收益：① 堵住自证审批——`has_human_approval` 由台账推导后，被污染 Agent 靠改参数自我提权的路径消失，这是本卡原有 3 条机制里唯一没有代码拦截的那条；② 放款防重从「人眼查重」变成结构性不可能，同键重发只拿到首次回执（G3），按跨境退款/改预算一次双花损失 ¥3k–5 万/次的量级（同 W2-09 卡的业务假设口径，非生产实测），一次拦截即抵掉本项全部实施成本；③ 回滚点必须绑 `trigger_cid`，使「已回滚」成为可核验事件而不是口头承诺，配合上游 `CONDITIONAL_GO` 的分期放款，单次截断可保住未释放额度（上游卡本例为 48 万元）。
- **实施难度**：⭐⭐⭐☆☆（原有三级判定只需策略表）→ 补强后 **⭐⭐⭐⭐☆**：`approvals` 台账必须是**申请方不可写的存储**（本卡 ③ 用进程内 dict 演示，落地要换带鉴权的后端，否则攻击面只是从参数挪到了台账写接口）；`condition_set_version` 需与上游压测卡约定同一把版本锁，两侧不一致时拒批而不是各算各的；`pack_state_hash` 走 dict 的 repr 拼接，字段名或嵌套结构一变指纹就变，要求上游 `build_allocation_pack()` 的字段序与命名冻结（跨卡协议已在 G1 钉死）。
