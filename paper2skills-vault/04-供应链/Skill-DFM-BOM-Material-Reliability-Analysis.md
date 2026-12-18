---
doc_type: skill-card
module: 04-供应链
topic: 硬件结构可制造性与BOM材料可靠性分析
title: Skill-DFM-BOM-Material-Reliability-Analysis
domain: 04-供应链
expert_seats: ["AGT-011"]
tags: [dfm, bom, reliability, hardware-engineering, agt-011]
source: literature-review
created: 2026-12-01
roadmap_phase: phase4
---

# 硬件结构可制造性与 BOM 材料可靠性分析（DFM & BOM Material Reliability Analysis）

> **归属数字专家**：`AGT-011`（砺器 · 硬件结构与材料工程） | **画布定位**：新品主链 · 工程需求审查、BOM 与材料分析、可制造性分析

## ① 算法原理

母婴硬件（温奶器、吸奶器、智能婴儿床、安全座椅）在量产前常因结构件公差累积、食品接触材料（PPSU/液态硅胶/TPE）耐老化不足或 BOM 单一料源断供而导致批量质量事故。本方法将 **DFMA（面向制造与装配的设计）复杂度指数** 与 **BOM 可靠性边界分析（RBDO）** 统一为量化门禁模型：

1. **装配效率指数（DFA Index）**：
   $$\eta_{\text{DFA}} = \frac{N_{\min} \cdot t_0}{\sum_{i=1}^{N} t_i}$$
   其中 $N_{\min}$ 为理论最少零件数，$t_0$ 为基准标准件装配工时，$\sum t_i$ 为当前 BOM 总装配工时。
2. **结构公差与材料可靠性余量**：对关键配合尺寸链计算 RSS（均方根）公差累积 $\sigma_{\text{stack}} = \sqrt{\sum \sigma_j^2}$，并与材料高温/跌落安全系数 $SF_m$ 联合校验。
3. **BOM 供应韧性惩罚**：识别单源（Single-Source）且长交期（Lead Time $> 45$ 天）的关键结构料件，输出试产放行建议（`APPROVE_EVT` / `HOLD_FOR_DFM`）。

## ② 母婴出海应用场景

1. **食品接触材质与耐高温蠕变校验**：校验奶瓶消毒器、辅食机腔体所用 PPSU 与硅胶密封圈在 100°C 湿热循环下的尺寸稳定性与安全余量。
2. **推车/安全座椅紧固件与模具简化**：通过 DFMA 合并冗余卡扣与异形螺丝，降低产线误装率并缩短单台装配节拍。
3. **跨工厂 BOM 替代料与长交期预警**：在 EVT/DVT 评审前标出单一供应商定制件与长交期模具件，避免新品上市爬坡期断料。

## ③ 代码模板

```python
import math
from typing import Dict, List


def analyze_dfm_bom_reliability(
    bom_items: List[Dict[str, object]],
    theoretical_min_parts: int,
    base_assembly_sec: float = 3.0,
    max_stackup_mm: float = 0.45,
) -> Dict[str, object]:
    """执行 DFMA 装配效率、RSS 公差累积与 BOM 供应风险联合评估."""
    total_parts = sum(int(item["qty"]) for item in bom_items)
    total_time = sum(int(item["qty"]) * float(item["assembly_sec"]) for item in bom_items)
    dfa_index = round((theoretical_min_parts * base_assembly_sec) / max(total_time, 1e-6), 4)

    rss_stackup = round(math.sqrt(sum(float(item.get("tol_mm", 0.0)) ** 2 for item in bom_items)), 4)
    min_safety_factor = min(float(item.get("safety_factor", 1.0)) for item in bom_items)
    single_source_risks = sorted(
        str(item["part_id"]) for item in bom_items
        if int(item.get("supplier_count", 1)) < 2 and int(item.get("lead_days", 0)) >= 45
    )

    blockers: List[str] = []
    if dfa_index < 0.35:
        blockers.append("LOW_DFA_INDEX")
    if rss_stackup > max_stackup_mm:
        blockers.append("TOLERANCE_STACKUP_EXCEEDED")
    if min_safety_factor < 1.5:
        blockers.append("LOW_MATERIAL_SAFETY_FACTOR")

    return {
        "total_parts": total_parts,
        "dfa_index": dfa_index,
        "rss_stackup_mm": rss_stackup,
        "min_safety_factor": round(min_safety_factor, 2),
        "single_source_risks": single_source_risks,
        "blockers": sorted(blockers),
        "decision": "APPROVE_EVT" if not blockers else "HOLD_FOR_DFM",
    }


if __name__ == "__main__":
    good_bom = [
        {"part_id": "BODY-PPSU", "qty": 1, "assembly_sec": 4.0, "tol_mm": 0.15, "safety_factor": 2.1, "supplier_count": 2, "lead_days": 30},
        {"part_id": "SEAL-SIL", "qty": 1, "assembly_sec": 3.5, "tol_mm": 0.10, "safety_factor": 1.8, "supplier_count": 2, "lead_days": 20},
        {"part_id": "PCB-MAIN", "qty": 1, "assembly_sec": 5.0, "tol_mm": 0.12, "safety_factor": 2.5, "supplier_count": 1, "lead_days": 50},
    ]
    res_ok = analyze_dfm_bom_reliability(good_bom, theoretical_min_parts=2)
    assert res_ok["decision"] == "APPROVE_EVT"
    assert res_ok["single_source_risks"] == ["PCB-MAIN"]

    bad_bom = good_bom + [
        {"part_id": "LATCH-ABS", "qty": 4, "assembly_sec": 8.0, "tol_mm": 0.45, "safety_factor": 1.2, "supplier_count": 1, "lead_days": 60}
    ]
    res_bad = analyze_dfm_bom_reliability(bad_bom, theoretical_min_parts=2)
    assert res_bad["decision"] == "HOLD_FOR_DFM"
    assert "LOW_MATERIAL_SAFETY_FACTOR" in res_bad["blockers"]
    print(f"[✓] 硬件结构 DFM 与 BOM 可靠性分析测试通过: dfa={res_ok['dfa_index']} blockers={res_bad['blockers']}")
```

## ④ 技能关联

- **上游设计输入**：[Skill-Industrial-Design-Ergonomic-Usability-Validation](../07-NLP-VOC/Skill-Industrial-Design-Ergonomic-Usability-Validation.md)
- **下游验证与量产**：产品验证与研发阶段门禁（`16-智能体工程`）、OEM 供应商协同与质量控制（`04-供应链`）
- **同族方法（combinable）**：[[Skill-Design-For-Manufacturability-Tolerance-Check]] — 公差累积校核与 DFA 指数互为量产门禁

## ⑤ 商业价值评估

- **压缩试产返工**：在 EVT 前发现公差堆叠与材料安全系数不足，显著降低模具二次修改与产线停线损失。
- **提升单台制造毛利**：通过 DFMA 精简冗余紧固件与标准件通用化，直接降低 BOM 成本与人工装配工时。
