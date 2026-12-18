---
doc_type: skill-card
module: 16-智能体工程
topic: EVT_DVT_PVT阶段验证门禁
title: Skill-EVT-DVT-PVT-Stage-Gate-Verification
domain: 16-智能体工程
expert_seats: ["AGT-013"]
tags: [evt, dvt, pvt, stage-gate, verification, c-054, agt-013]
source: literature-review
created: 2026-12-02
roadmap_phase: phase4
---

# 研发阶段验证门禁评估（EVT / DVT / PVT Stage-Gate Verification）

> **归属数字专家**：`AGT-013`（求证 · 产品验证与研发项目） | **画布定位**：`C-054` 验证原则 · 研发计划、测试方案与阶段放行门禁

## ① 算法原理

三宝画布 `C-054` 指出：“写清楚 ≠ 方法已经有效”，每个研发里程碑（EVT 工程验证 / DVT 设计验证 / PVT 试产验证）必须有独立的测试证据门禁，严禁带着未关闭的严重缺陷（P0/Critical）进入下一阶段。

本 Skill 建立阶段化测试放行矩阵（Phase-Gate Verification Matrix）：
1. **阶段准出指标分离**：
   - `EVT`：核心功能实现率、基础安全与温升合规；
   - `DVT`：全套环境可靠性/跌落/寿命测试通过率、安规预扫完成；
   - `PVT`：量产线直通率（FPY $\ge 96\%$）、标准工时达标率、连续无故障批次数。
2. **缺陷清零与豁免约束**：任一 `P0` 阻塞缺陷未关闭（`open_p0 > 0`），直接禁止放行；`P1` 缺陷须同时满足数量上限与关闭计划期限。
3. **受控回执六字段（R38 补强）**：计入阶段门的每一份外部测试证据必须是受控回执，带 `型号 / 批号 / 测试项 / 实测值 / 判定 / 回执方签章` 六字段。缺任一字段、实测值写成占位词（`见报告`、`OK`）、判定缺失或填 `N_A`，一律判 `WITHHELD`，该回执不计入 PASS，阶段门也就不得判 PASS；回执正文压成 sha256 指纹写进放行记录，改任一字段即失效。
4. **缺陷跨阶段回流判据（R38 补强）**：PVT 缺陷就地关闭不等于设计被证伪。命中下列任一触发即回退上一阶段（PVT→DVT）重验：成因属设计/物料/模具；安全或安规相关且严重度 `P0/P1`；同因跨 ≥2 个批次；`P0` 一律回退。单批次线边作业因（`workmanship`）的 `P2/P3` 不回退，仅本阶段重跑。回退后重验清单固定四项：重测受影响测试项、重跑目标阶段门、重发目标阶段受控回执、重新冻结模具与 BOM。
5. **对象真态核对接口（R38 补强）**：放行前把回执与实物台账对撞——`型号/批号/测试项` 三项一致、批号在台账登记内、批次状态为 `AVAILABLE`/`SEALED`。样品已隔离（`QUARANTINED`）、报废或退回即真态不成立，该回执作废，阶段门按 `WITHHELD` 处理。
6. **裁决优先级**：`INVALID_STAGE > REFLOW > WITHHELD > HOLD > PASS`。回退动作不被回执瑕疵掩盖；反过来，受控性不足也不被"其余指标达标"掩盖。

## ② 母婴出海应用场景

1. **温奶器 EVT→DVT 放行评审**：校验干烧保护、NTC 测温精度与基础塑料件装配完成后，才允许进入高低温寿命与 CE/FCC 摸底测试。
2. **婴儿看护器 DVT→PVT 安规与可靠性卡点**：确保 72 小时老化、跌落与电池过充保护 100% 通过后才锁定正式量产模具与包材。
3. **PVT 小批量试产转量产（MP）门禁**：核验产线首次直通率（FPY）与抽检 AQL 达标，避免把产线爬坡不良带到海外仓。
4. **试产回执与实物真态双向绑定（R38 补强）**：温奶器 PVT 批次的第三方实验室回执（干烧断电、跌落、电池过充）按六字段归档，转量产评审前逐条核对被检批次是否仍在册可用——防"报告是真的、样品早被拆去改模"这类空放；模具飞边以 P1 跨 2 批复现时退回 DVT 重跑可靠性全套，不在 PVT 就地关闭。

## ③ 代码模板

```python
import hashlib
from typing import Dict, List, Sequence, Tuple


def evaluate_npi_stage_gate(
    stage: str,
    test_pass_rate: float,
    fpy: float,
    open_p0: int,
    open_p1: int,
    compliance_prescan_done: bool,
) -> Dict[str, object]:
    """校验 EVT / DVT / PVT 阶段测试通过率、直通率与缺陷清零门禁."""
    stage_rules = {
        "EVT": {"min_pass": 0.90, "min_fpy": 0.0, "max_p1": 5, "need_compliance": False},
        "DVT": {"min_pass": 0.98, "min_fpy": 0.85, "max_p1": 2, "need_compliance": True},
        "PVT": {"min_pass": 0.99, "min_fpy": 0.96, "max_p1": 0, "need_compliance": True},
    }
    rule = stage_rules.get(stage.upper())
    if not rule:
        return {"stage": stage, "decision": "INVALID_STAGE", "blockers": ["UNKNOWN_STAGE"]}

    blockers: List[str] = []
    if open_p0 > 0:
        blockers.append("OPEN_P0_DEFECTS")
    if open_p1 > int(rule["max_p1"]):
        blockers.append("OPEN_P1_EXCEEDED")
    if test_pass_rate < float(rule["min_pass"]):
        blockers.append("TEST_PASS_RATE_LOW")
    if fpy < float(rule["min_fpy"]):
        blockers.append("FPY_BELOW_TARGET")
    if bool(rule["need_compliance"]) and not compliance_prescan_done:
        blockers.append("COMPLIANCE_PRESCAN_INCOMPLETE")

    return {
        "stage": stage.upper(),
        "blockers": sorted(blockers),
        "decision": "GATE_PASS" if not blockers else "GATE_HOLD",
    }


# ── R38 补强 ①：受控回执六字段（缺任一 → WITHHELD，该回执不得计入 PASS）──────
RECEIPT_FIELDS: Tuple[str, ...] = (
    "model",        # 型号：须与被验证实物型号一致
    "batch_no",     # 批号：锁定到具体试产批次
    "test_item",    # 测试项：阶段测试计划条目号
    "measured",     # 实测值：数值或观测记录，禁占位词
    "verdict",      # 判定：由回执方（非申请方）填写 PASS / FAIL / N_A
    "issuer_seal",  # 回执方签章：外部实验室 / 产线质检签发标识
)
MEASURED_PLACEHOLDERS = frozenset({"", "-", "na", "n/a", "ok", "pass", "see report", "见报告", "略"})
VERDICTS = ("PASS", "FAIL", "N_A")
# 真态核对认可的实物批次状态；其余（隔离/报废/退回）说明回执的载体已不存在
TRUTH_OK_BATCH_STATES = ("AVAILABLE", "SEALED")


def _blank(value: object) -> bool:
    return value is None or (isinstance(value, str) and not value.strip())


def receipt_digest(receipt: Dict[str, object]) -> str:
    """回执正文指纹：放行记录绑到这一份回执正文，改任一字段即失效。

    用 sha256 不用内建 hash() —— 后者按进程加盐（PYTHONHASHSEED），跨进程不可复现。
    """
    canonical = "|".join(f"{f}={receipt.get(f)}" for f in RECEIPT_FIELDS)
    return "sha256:" + hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]


def audit_controlled_receipt(receipt: Dict[str, object]) -> Dict[str, object]:
    """受控回执体检：六字段齐全 + 实测值非占位 + 判定合法，才允许计入 PASS."""
    missing = sorted(f for f in RECEIPT_FIELDS if _blank(receipt.get(f)))
    if missing:
        return {"status": "WITHHELD",
                "reasons": ["RECEIPT_FIELD_MISSING:" + f for f in missing],
                "digest": ""}
    digest = receipt_digest(receipt)
    if str(receipt["measured"]).strip().lower() in MEASURED_PLACEHOLDERS:
        return {"status": "WITHHELD", "reasons": ["MEASURED_VALUE_PLACEHOLDER"], "digest": digest}
    verdict = str(receipt["verdict"]).strip().upper()
    if verdict not in VERDICTS:
        return {"status": "WITHHELD", "reasons": ["RECEIPT_VERDICT_INVALID"], "digest": digest}
    if verdict == "FAIL":
        return {"status": "FAIL", "reasons": ["RECEIPT_VERDICT_FAIL"], "digest": digest}
    if verdict == "N_A":
        return {"status": "WITHHELD", "reasons": ["RECEIPT_VERDICT_NOT_APPLICABLE"], "digest": digest}
    return {"status": "PASS", "reasons": [], "digest": digest}


# ── R38 补强 ②：缺陷跨阶段回流判据（PVT 缺陷回流 DVT 的重验条件）────────────
STAGE_ORDER = ("EVT", "DVT", "PVT")
# 命中即视为"设计侧未证伪"，本阶段重跑不足以覆盖风险
REFLOW_CAUSE_CLASSES = ("design", "material", "tooling", "mould", "mold")
REFLOW_SEVERITIES = ("P0", "P1")


def decide_defect_reflow(
    found_stage: str,
    severity: str,
    cause_class: str,
    affected_batches: int,
    safety_related: bool,
) -> Dict[str, object]:
    """判定某阶段发现的缺陷是否回退上一阶段重验，并给出重验清单."""
    stage = found_stage.upper()
    if stage not in STAGE_ORDER or stage == "EVT":
        return {"found_stage": stage, "reflow_to": None, "decision": "NO_REFLOW",
                "triggers": [], "reverify": ["REFLOW_JUDGEMENT_APPLIES_TO_DVT_OR_LATER"]}
    target = STAGE_ORDER[STAGE_ORDER.index(stage) - 1]
    sev = severity.strip().upper()
    cause = cause_class.strip().lower()
    triggers: List[str] = []
    if cause in REFLOW_CAUSE_CLASSES:
        triggers.append("CAUSE_DESIGN_OR_TOOLING")
    if safety_related and sev in REFLOW_SEVERITIES:
        triggers.append("SAFETY_CRITICAL")
    if affected_batches >= 2 and sev in REFLOW_SEVERITIES:
        triggers.append("MULTI_BATCH_SPREAD")
    if sev == "P0":
        triggers.append("P0_AT_GATE")
    if not triggers:
        return {"found_stage": stage, "reflow_to": None, "decision": "NO_REFLOW",
                "triggers": [], "reverify": ["RERUN_CURRENT_STAGE_ONLY"]}
    return {"found_stage": stage, "reflow_to": target, "decision": "REFLOW",
            "triggers": sorted(set(triggers)),
            "reverify": [f"RETEST_AFFECTED_ITEMS_IN_{target}", f"RERUN_GATE_{target}",
                         f"REISSUE_CONTROLLING_RECEIPTS_{target}", "REFREEZE_TOOLING_AND_BOM"]}


# ── R38 补强 ③：对象真态核对接口（放行前核实物批号，与回执绑定）──────────────
def verify_object_truth_state(receipt: Dict[str, object], physical: Dict[str, object]) -> Dict[str, object]:
    """把回执与实物台账对撞：型号/批号/测试项一致且批次处于可放行态才算真态成立."""
    audit = audit_controlled_receipt(receipt)
    mismatches: List[str] = list(audit["reasons"])
    if audit["status"] != "PASS":
        mismatches.append("RECEIPT_NOT_" + audit["status"])
    for field in ("model", "batch_no", "test_item"):
        if _blank(physical.get(field)):
            mismatches.append("PHYSICAL_FIELD_MISSING:" + field)
        elif not _blank(receipt.get(field)) and str(physical[field]).strip() != str(receipt[field]).strip():
            mismatches.append(f"{field.upper()}_MISMATCH")
    ledger = [str(b) for b in physical.get("ledger_batches", [])]
    if not _blank(physical.get("batch_no")) and str(physical["batch_no"]) not in ledger:
        mismatches.append("BATCH_NOT_IN_LEDGER")
    state = str(physical.get("batch_state", "")).strip().upper()
    if state not in TRUTH_OK_BATCH_STATES:
        mismatches.append("BATCH_STATE_NOT_RELEASE_READY:" + (state or "UNKNOWN"))
    return {"status": "TRUTH_MISMATCH" if mismatches else "TRUTH_OK",
            "mismatches": sorted(set(mismatches)),
            "receipt_digest": audit["digest"]}


def _match_physical(receipt: Dict[str, object], ledger: Sequence[Dict[str, object]]) -> Dict[str, object]:
    key = (str(receipt.get("model", "")), str(receipt.get("batch_no", "")), str(receipt.get("test_item", "")))
    for row in sorted(ledger, key=lambda r: tuple(str(r.get(f, "")) for f in ("model", "batch_no", "test_item"))):
        if (str(row.get("model", "")), str(row.get("batch_no", "")), str(row.get("test_item", ""))) == key:
            return row
    return {}


def evaluate_stage_release_with_receipts(
    stage: str,
    gate_inputs: Dict[str, object],
    receipts: Sequence[Dict[str, object]],
    physical_ledger: Sequence[Dict[str, object]],
) -> Dict[str, object]:
    """合成一次阶段放行裁决：阶段门槛 + 受控回执 + 真态核对 + 跨阶段回流。

    优先级 INVALID_STAGE > REFLOW > WITHHELD > HOLD > PASS —— 回退动作不得被回执瑕疵掩盖，
    但只要有一份回执受控性不足，即使其余指标达标也一律不得判 PASS。
    """
    base = evaluate_npi_stage_gate(stage, **gate_inputs)  # type: ignore[arg-type]
    if base["decision"] == "INVALID_STAGE":
        return {"stage": stage, "decision": "INVALID_STAGE", "blockers": list(base["blockers"]),
                "receipt_summary": {}, "reflow": {}}

    blockers: List[str] = list(base["blockers"])
    passed = withheld = failed = 0
    bound_digests: List[str] = []
    reflow: Dict[str, object] = {}
    for receipt in sorted(receipts, key=lambda r: (str(r.get("test_item", "")), str(r.get("batch_no", "")))):
        audit = audit_controlled_receipt(receipt)
        if audit["status"] == "FAIL":
            failed += 1
            blockers.append("RECEIPT_VERDICT_FAIL:" + str(receipt.get("test_item", "?")))
            reflow = decide_defect_reflow(
                stage,
                str(receipt.get("severity", "P2")),
                str(receipt.get("cause_class", "workmanship")),
                int(receipt.get("affected_batches", 1) or 1),
                bool(receipt.get("safety_related", False)),
            )
            continue
        if audit["status"] != "PASS":
            withheld += 1
            blockers.append("RECEIPT_WITHHELD:" + str(receipt.get("test_item", "?")) + "=" + "/".join(audit["reasons"]))
            continue
        truth = verify_object_truth_state(receipt, _match_physical(receipt, physical_ledger))
        if truth["status"] != "TRUTH_OK":
            withheld += 1
            blockers.append(f"TRUTH_MISMATCH:{receipt.get('test_item', '?')}=" + "/".join(truth["mismatches"]))
            continue
        passed += 1
        bound_digests.append(f"{receipt.get('test_item', '?')}={truth['receipt_digest']}")
    if not receipts:
        withheld += 1
        blockers.append("NO_CONTROLLING_RECEIPT")

    if isinstance(reflow, dict) and reflow.get("decision") == "REFLOW":
        decision = "GATE_REFLOW_" + str(reflow["reflow_to"])
    elif withheld:
        decision = "GATE_WITHHELD"
    elif blockers:
        decision = "GATE_HOLD"
    else:
        decision = "GATE_PASS"
    return {"stage": base["stage"], "decision": decision, "blockers": sorted(set(blockers)),
            "receipt_summary": {"pass_count": passed, "withheld_count": withheld,
                                "fail_count": failed, "bound_receipts": bound_digests},
            "reflow": reflow}


if __name__ == "__main__":
    dvt_ok = evaluate_npi_stage_gate("DVT", test_pass_rate=0.99, fpy=0.90, open_p0=0, open_p1=1, compliance_prescan_done=True)
    assert dvt_ok["decision"] == "GATE_PASS"

    pvt_hold = evaluate_npi_stage_gate("PVT", test_pass_rate=0.995, fpy=0.92, open_p0=0, open_p1=1, compliance_prescan_done=True)
    assert pvt_hold["decision"] == "GATE_HOLD"
    assert "FPY_BELOW_TARGET" in pvt_hold["blockers"]
    assert "OPEN_P1_EXCEEDED" in pvt_hold["blockers"]

    # ── R38 fixture：输入 → 期望输出，断言兜底 ────────────────────────────
    FIXTURE_GOOD = {"model": "WM-210", "batch_no": "PVT-2026W48-B03", "test_item": "DRY-HEAT-01",
                    "measured": "1.8s 断电（限值 ≤3s）", "verdict": "PASS", "issuer_seal": "SGS-LAB-0417"}
    FIXTURE_UNSIGNED = dict(FIXTURE_GOOD, test_item="NTC-ACC-02", measured="0.3", issuer_seal="")
    FIXTURE_STUB_MEASURED = dict(FIXTURE_GOOD, test_item="DROP-05", measured="见报告")
    FIXTURE_FAIL = dict(FIXTURE_GOOD, test_item="MOULD-BURR-07", measured="3 件/50 件", verdict="FAIL",
                        severity="P1", cause_class="tooling", affected_batches=2, safety_related=False)
    FIXTURE_LEDGER = [
        {"model": "WM-210", "batch_no": "PVT-2026W48-B03", "test_item": "DRY-HEAT-01",
         "batch_state": "AVAILABLE", "ledger_batches": ["PVT-2026W48-B03"]},
        {"model": "WM-210", "batch_no": "PVT-2026W48-B03", "test_item": "NTC-ACC-02",
         "batch_state": "AVAILABLE", "ledger_batches": ["PVT-2026W48-B03"]},
    ]
    GATE_OK = {"test_pass_rate": 0.995, "fpy": 0.97, "open_p0": 0, "open_p1": 0,
               "compliance_prescan_done": True}

    # 1) 缺"回执方签章"→ WITHHELD，不得 PASS
    unsigned = evaluate_stage_release_with_receipts("PVT", GATE_OK, [FIXTURE_GOOD, FIXTURE_UNSIGNED], FIXTURE_LEDGER)
    assert unsigned["decision"] == "GATE_WITHHELD", unsigned
    assert "RECEIPT_WITHHELD:NTC-ACC-02=RECEIPT_FIELD_MISSING:issuer_seal" in unsigned["blockers"], unsigned
    assert unsigned["receipt_summary"]["pass_count"] == 1

    # 2) 实测值写成"见报告"→ 同样 WITHHELD
    stubbed = evaluate_stage_release_with_receipts(
        "PVT", GATE_OK, [FIXTURE_GOOD, FIXTURE_STUB_MEASURED],
        FIXTURE_LEDGER + [dict(FIXTURE_LEDGER[0], test_item="DROP-05")])
    assert stubbed["blockers"] == ["RECEIPT_WITHHELD:DROP-05=MEASURED_VALUE_PLACEHOLDER"], stubbed
    assert stubbed["decision"] == "GATE_WITHHELD"

    # 3) 六字段齐全但实物批次不在台账 / 样品已隔离 → 真态不成立
    quarantined = evaluate_stage_release_with_receipts(
        "PVT", GATE_OK, [FIXTURE_GOOD],
        [dict(FIXTURE_LEDGER[0], batch_state="QUARANTINED", ledger_batches=["PVT-2026W48-B01"])])
    assert "TRUTH_MISMATCH:DRY-HEAT-01=BATCH_NOT_IN_LEDGER/BATCH_STATE_NOT_RELEASE_READY:QUARANTINED" in \
        quarantined["blockers"], quarantined
    assert quarantined["decision"] == "GATE_WITHHELD"

    # 4) 回执 + 真态双齐全、门槛达标 → PASS，并留回执指纹
    clean = evaluate_stage_release_with_receipts("PVT", GATE_OK, [FIXTURE_GOOD], FIXTURE_LEDGER)
    assert clean["decision"] == "GATE_PASS", clean
    assert clean["receipt_summary"]["bound_receipts"] == ["DRY-HEAT-01=" + receipt_digest(FIXTURE_GOOD)]

    # 5) PVT 模具因 P1 跨批缺陷 → 回流 DVT 重验（压过回执态）
    reflowed = evaluate_stage_release_with_receipts("PVT", GATE_OK, [FIXTURE_GOOD, FIXTURE_FAIL], FIXTURE_LEDGER)
    assert reflowed["decision"] == "GATE_REFLOW_DVT", reflowed
    assert reflowed["reflow"]["triggers"] == ["CAUSE_DESIGN_OR_TOOLING", "MULTI_BATCH_SPREAD"]
    assert "RERUN_GATE_DVT" in reflowed["reflow"]["reverify"]

    # 6) 单批线边作业因 P2 → 不回退，仅本阶段重跑
    local = decide_defect_reflow("PVT", "P2", "workmanship", 1, False)
    assert local["decision"] == "NO_REFLOW" and local["reflow_to"] is None

    # 7) 无受控回执 → 不得 PASS
    empty = evaluate_stage_release_with_receipts("PVT", GATE_OK, [], FIXTURE_LEDGER)
    assert empty["decision"] == "GATE_WITHHELD" and "NO_CONTROLLING_RECEIPT" in empty["blockers"]

    # 8) 阶段名非法 → 原样透传
    bad_stage = evaluate_stage_release_with_receipts("MP", GATE_OK, [FIXTURE_GOOD], FIXTURE_LEDGER)
    assert bad_stage["decision"] == "INVALID_STAGE"

    print(f"[✓] EVT/DVT/PVT 阶段验证门禁测试通过: dvt={dvt_ok['decision']} pvt_blockers={pvt_hold['blockers']}"
          f" | R38 回执/真态/回流: clean={clean['decision']} unsigned={unsigned['decision']}"
          f" truth={quarantined['decision']} reflow={reflowed['decision']}")
```

### R38 fixture 样例（输入 → 期望输出）

最小输入：一份受控回执 + 它的实物台账行。

```json
{"model": "WM-210", "batch_no": "PVT-2026W48-B03", "test_item": "DRY-HEAT-01",
 "measured": "1.8s 断电（限值 ≤3s）", "verdict": "PASS", "issuer_seal": "SGS-LAB-0417"}
{"model": "WM-210", "batch_no": "PVT-2026W48-B03", "test_item": "DRY-HEAT-01",
 "batch_state": "AVAILABLE", "ledger_batches": ["PVT-2026W48-B03"]}
```

阶段门槛入参固定为 `test_pass_rate=0.995, fpy=0.97, open_p0=0, open_p1=0, compliance_prescan_done=True`（PVT 全达标）。

| # | 相对基线的输入改动 | 期望输出 |
|---|---|---|
| 基线 | 六字段齐全 + 真态一致 | `GATE_PASS`，`bound_receipts=["DRY-HEAT-01=sha256:<16位>"]` |
| 1 | 删 `issuer_seal` | `GATE_WITHHELD` + `RECEIPT_WITHHELD:DRY-HEAT-01=RECEIPT_FIELD_MISSING:issuer_seal` |
| 2 | `measured` 改成 `见报告` | `GATE_WITHHELD` + `…=MEASURED_VALUE_PLACEHOLDER` |
| 3 | 台账批次换成上一批且状态 `QUARANTINED` | `GATE_WITHHELD` + `TRUTH_MISMATCH:DRY-HEAT-01=BATCH_NOT_IN_LEDGER/BATCH_STATE_NOT_RELEASE_READY:QUARANTINED` |
| 4 | 追加 `verdict=FAIL, severity=P1, cause_class=tooling, affected_batches=2` | `GATE_REFLOW_DVT`，`reflow_to="DVT"` + 四项重验清单 |
| 5 | 回执列表置空 | `GATE_WITHHELD` + `NO_CONTROLLING_RECEIPT` |

上表每行都对应 ③ `__main__` 里的一条 assert；③ 另加两条负例——单批次线边作业因 `P2` 判 `NO_REFLOW`（不回退、仅本阶段重跑），以及阶段名非法时原样透传 `INVALID_STAGE`。断言兜底，跑不过直接抛错，不靠人工比表。

## ④ 技能关联

- **工程边界**：[Skill-Hardware-Engineering-Requirement-Tolerance-Review](../04-供应链/Skill-Hardware-Engineering-Requirement-Tolerance-Review.md)
- **端侧算法**：[Skill-Embedded-Firmware-Algorithm-Benchmarking](Skill-Embedded-Firmware-Algorithm-Benchmarking.md)
- **证据同族**：[[Skill-External-Lab-Report-Physical-Receipt-Reconciliation]] — 外部测试报告与实物回执按同一实体对齐，六字段与 sha256 指纹口径同源。
- **上游门槛**：[[Skill-Stage-Gate-Requirement-Traceability-Completeness]] — 先查需求↔测试项覆盖，回执只证明"做了"，覆盖表才证明"该做的都做了"。
- **下游处置**：[[Skill-Batch-Lot-Recall-Traceability-Isolation]] — 回流时按批号隔离与追溯，真态台账即其入口。

## ⑤ 商业价值评估

- **杜绝“带病转量产”造成的海外召回与批量退货**：把每阶段准出标准量化为刚性门禁。
- **缩短研发项目扯皮周期**：用统一通过率与缺陷阈值对齐研发、质量与供应链结论。

## R38 补强复跑记录（2026-12-18）

- 抽取 ③ 首块（站点自己的 `section_map` + `_extract_first_code_block` 路径，抽后与脚本逐字符相同）存 `tmp/scratch/tmp-code3-evt-dvt-pvt-stage-gate-u1.py`（tmp 产物不入库，③ 为唯一代码真值），`python3 -I -W error -X hashseed=N`（N=1/7/42）三跑 rc 全 0、stderr 全空、末行 `[✓]`，stdout 三跑逐字节一致（MD5 `8beaabf7a3b39656a6ae60f04bff4c31`／sha256 `c2f6a719…7a78d9d9`）；该命令钉不住哈希盐（见下条），这三跑的真实身份是随机盐复跑。
- **哈希口径如实记**：`-X hashseed=N` 不是 CPython 3.12 认识的选项（未知 `-X` 项被静默接受、只落进 `sys._xoptions`，字符串 `hash()` 仍逐进程随机），写成 `-X hash_seed=N` 同样钉不住，且 `-I` 含 `-E` 会丢掉 `PYTHONHASHSEED`（`PYTHONHASHSEED=n python3 -I …` 无效），故这三跑实际跑在**随机盐**下，不是定盐扫描。真正的定盐写法是环境变量配 `-S`（跳 site、保留 env、不带 `-I`）：`PYTHONHASHSEED=1/7/42 python3 -S -W error` 三档 stdout MD5 均为 `8beaabf7a3b39656a6ae60f04bff4c31`，与早前不带 `-I` 的 `PYTHONHASHSEED=1/7/42 python3 -W error` 扫描、再加 20 次随机盐运行逐字节一致，所以结论是**输出与哈希盐无关**，不是"三颗种子一致"。结论成立的原因是 ③ 不用内建 `hash()`、不裸遍历 set：回执按 `(test_item, batch_no)` 排序、blockers 走 `sorted(set(...))`、指纹用 sha256。
- **分支咬住**：用例 1、2 同落 `audit_controlled_receipt` 的 WITHHELD 分支（字段缺失 vs 实测值占位，分别断言串），用例 3 落 `verify_object_truth_state` 的 TRUTH_MISMATCH 分支，三者互不遮蔽；用例 4 的 `GATE_REFLOW_DVT` 走"回流压过 withheld"优先级——优先级若写反（先判 withheld）该断言即红；用例 5 断言 `bound_receipts` 等于 `receipt_digest` 现算值，指纹口径一改就失败。
- **投影核对（只读，本轮不改 yaml）**：`skill_biz_map.yaml` 本卡条目 `lane=cvs / value_stream=CVS-03 / role_fallback_agt=AGT-013 / deliverable=C-054 EVT/DVT/PVT 阶段测试与直通率放行门禁` 与 `skill_ps_override.yaml` 一句话仍覆盖补强后的正文语义，判 consistent；后续若要刷写，deliverable 可补"受控回执 + 真态核对"字样。
