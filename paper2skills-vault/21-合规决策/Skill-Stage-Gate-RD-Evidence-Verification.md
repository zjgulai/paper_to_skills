---
title: Stage-Gate R&D Evidence Verification — 研发阶段门禁测试与失败暴露证据包
doc_type: knowledge
module: 21-合规决策
topic: stage-gate-rd-evidence-verification
status: stable
created: 2026-12-01
updated: 2026-12-01
owner: self
expert_seats: ["AGT-013"]
source: arxiv-search:Proof-or-Stop-stage-gate-verification
roadmap_phase: phase4
---

# Skill Card: Stage-Gate R&D Evidence Verification — 研发阶段门禁与失败暴露

> **论文**：Proof-or-Stop Controls & Automated Root-Cause Verification in Engineering Stage-Gates (arXiv)
> **来源**：`arxiv-search:Proof-or-Stop-stage-gate-verification` | **桥梁**: 21-合规决策 ↔ 04-供应链 ↔ 16-智能体工程 | **类型**: 研发阶段门禁
> **核心价值**：遵循论文提出的 **Proof-or-Stop** 门禁原则，为新品研发的 EVT / DVT / PVT 各阶段建立强制证据门槛（跌落、耐高温、老化、化学析出报告），任一关键项失败或缺少实测凭据即锁定阶段流转并透明暴露失败项，补齐 **`AGT-013`（求证 · 产品验证与研发项目）** 零覆盖空白（`SKILL-AGT-013-01..03`，走 `cvs` 通道避开 HR-5 域外 `IO-05`）。

---

## ① 算法原理

### 核心思想

研发项目最怕“为了赶大促排期，口头承诺某项失败测试‘下批再改’而带病进入量产”：

```
Proof-or-Stop 阶段门禁:
  Stage ∈ {EVT, DVT, PVT} 对应必检测试集 Mandatory_Tests(Stage)
  每项测试必须同时满足:
    1. 存在真实外部测试报告 ID (非空/非口头豁免)
    2. 实测结果 == PASS (FAIL 直接阻断)
  任一缺失或 FAIL → 阶段锁定 STAGE_GATE_BLOCKED 并输出透明失败暴露清单
```

---

## ② 母婴出海应用场景

### 场景：新款 PPSU 奶瓶/温奶器 DVT → PVT 转产阶段验收（`CVS-01` / `AGT-013`）

**业务痛点**：DVT 阶段温控器高温老化出现 1 例偶发漂移，项目经理希望先开 PVT 试产同步排查；`AGT-013`（求证）必须按阶段门禁及时暴露失败并阻断带病转产。

### 3+50 岗位职责边界与不越权红线

- **主责数字专家**：`AGT-013`（求证 · 产品验证与研发项目），落地 `SKILL-AGT-013-01..03`。
- **不越权红线（Proof-or-Stop 硬门控）**：**严禁在缺少真实测试凭据或存在未关闭 FAIL 项时自动放行进入 PVT/量产；任何例外特批必须由 `MGT` 与 L4 质量负责人联合签署**。

---

## ③ 代码模板

```python
"""
Stage-Gate R&D Evidence Verification
AGT-013 Proof-or-Stop 研发阶段门禁与透明失败暴露引擎
"""
from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class TestEvidence:
    test_name: str
    passed: bool
    report_id: str


STAGE_REQUIRED = {
    "DVT": ["DROP_TEST_1_2M", "THERMAL_AGING_72H", "BPA_MIGRATION_LAB"],
}


def verify_stage_gate(stage: str, evidences: List[TestEvidence]) -> Dict[str, object]:
    required = STAGE_REQUIRED.get(stage, [])
    by_name = {e.test_name: e for e in evidences}
    failures = []
    for req in required:
        ev = by_name.get(req)
        if ev is None or not ev.report_id:
            failures.append(f"MISSING_EVIDENCE:{req}")
        elif not ev.passed:
            failures.append(f"FAILED_TEST:{req}")
    return {
        "stage": stage,
        "gate_status": "STAGE_GATE_PASS" if not failures else "STAGE_GATE_BLOCKED",
        "exposed_failures": failures,
    }


def run_demo():
    evs_bad = [
        TestEvidence("DROP_TEST_1_2M", True, "LAB-01"),
        TestEvidence("THERMAL_AGING_72H", False, "LAB-02"),
    ]
    evs_ok = [
        TestEvidence("DROP_TEST_1_2M", True, "LAB-01"),
        TestEvidence("THERMAL_AGING_72H", True, "LAB-02R"),
        TestEvidence("BPA_MIGRATION_LAB", True, "LAB-03"),
    ]
    print("Stage-Gate R&D Evidence Verification — AGT-013 阶段门禁")
    r1 = verify_stage_gate("DVT", evs_bad)
    r2 = verify_stage_gate("DVT", evs_ok)
    print(f"  -> {r1}")
    print(f"  -> {r2}")
    assert r1["gate_status"] == "STAGE_GATE_BLOCKED" and len(r1["exposed_failures"]) == 2
    assert r2["gate_status"] == "STAGE_GATE_PASS"
    print("[✓] Stage-Gate R&D Evidence Verification 测试通过")


if __name__ == "__main__":
    run_demo()
```

---

## ④ 技能关联

- **上游协同**：[[Skill-Design-For-Manufacturability-Tolerance-Check]]（结构公差预筛）
- **协同专家**：`AGT-013`（求证）↔ `AGT-011`（砺器）↔ `AGT-012`（灵枢）↔ `AGT-018`（质守）
- **下游联动**：[[Skill-Batch-Lot-Recall-Traceability-Isolation]]（量产后批次质量追溯）

---

## ⑤ 商业价值评估

- **适用优先级**：消除 `AGT-013` 零覆盖空白（走 `cvs` 通道严守 HR-5）。
- **预期价值**：把“带病赶工期”转为可审计的阶段门禁与透明失败暴露。
- **实施难度**：⭐⭐☆☆☆（按 EVT/DVT/PVT 必检清单对接实验室报告 ID 即可运行）。
