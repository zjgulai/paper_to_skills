---
doc_type: skill-card
module: 04-供应链
topic: 工程需求审查与公差跌落边界
title: Skill-Hardware-Engineering-Requirement-Tolerance-Review
domain: 04-供应链
expert_seats: ["AGT-011"]
tags: [tolerance-analysis, hardware-requirements, drop-test, wca, rss, agt-011]
source: arxiv:1604.08784
created: 2026-12-02
roadmap_phase: phase4
---

# 硬件工程需求审查与公差/跌落边界校核（Hardware Requirement & Tolerance Review）

> **归属数字专家**：`AGT-011`（砺器 · 硬件结构与材料工程） | **画布定位**：新品主链 · 工程需求审查、公差最坏情况（WCA）与可靠性边界

## ① 算法原理

工业设计定稿后进入结构工程化时，常见失误是只看单件标称尺寸，忽略装配公差极值与跌落/热胀冷缩叠加，导致试产时出现外壳开裂、卡扣过松或防水密封失效。参考 **Worst-Case Analysis (WCA)** 与近似容差约束验证（`arXiv:1604.08784`），本 Skill 对关键配合尺寸链与结构强度执行双重边界校核：

1. **极值法（WCA）与统计法（RSS）双校核**：
   $$\Delta_{\text{WCA}} = \sum_{i=1}^{m} t_i, \quad \Delta_{\text{RSS}} = \sqrt{\sum_{i=1}^{m} t_i^2}$$
   要求装配间隙名义值 $G_0$ 满足 $G_0 - \Delta_{\text{WCA}} \ge G_{\min,\text{safe}}$（防干涉卡死），且 $G_0 + \Delta_{\text{RSS}} \le G_{\max,\text{seal}}$（防密封失效）。
2. **跌落与热循环裕度**：校验包装与裸机在标准跌落高度（如 $1.0\text{ m}$ 六面跌落）及高低温交变下的应力安全系数，未通过项阻断开模。

## ② 母婴出海应用场景

1. **便携调奶器防水密封圈压缩率边界审查**：校核杯盖螺纹与硅胶圈在注塑极限公差下的压缩量，避免低温漏水或旋盖过紧。
2. **婴儿车折叠铰链防夹手与顺滑度公差校核**：确保大批量冲压/注塑波动下铰链既不卡滞也不产生超出标准的安全缝隙。
3. **海运高湿高温仓储下的材料翘曲预检**：在开硬模前审查 ABS/PP/PPSU 件热变形余量与跌落脆裂风险。

## ③ 代码模板

```python
import math
from typing import Dict, List


def review_tolerance_and_drop_boundary(
    nominal_gap_mm: float,
    tolerances_mm: List[float],
    min_safe_gap_mm: float,
    max_seal_gap_mm: float,
    drop_test_height_m: float,
    required_drop_m: float = 1.0,
) -> Dict[str, object]:
    """执行结构公差 WCA/RSS 双校核与跌落边界审查."""
    wca = round(sum(abs(t) for t in tolerances_mm), 4)
    rss = round(math.sqrt(sum(t ** 2 for t in tolerances_mm)), 4)
    min_gap_wca = round(nominal_gap_mm - wca, 4)
    max_gap_rss = round(nominal_gap_mm + rss, 4)

    flags: List[str] = []
    if min_gap_wca < min_safe_gap_mm:
        flags.append("WCA_INTERFERENCE_RISK")
    if max_gap_rss > max_seal_gap_mm:
        flags.append("RSS_SEAL_GAP_EXCEEDED")
    if drop_test_height_m < required_drop_m:
        flags.append("DROP_REQUIREMENT_NOT_MET")

    return {
        "wca_mm": wca,
        "rss_mm": rss,
        "min_gap_wca_mm": min_gap_wca,
        "max_gap_rss_mm": max_gap_rss,
        "flags": sorted(flags),
        "decision": "RELEASE_TOOLING" if not flags else "REVISE_ENGINEERING_SPEC",
    }


if __name__ == "__main__":
    ok = review_tolerance_and_drop_boundary(0.50, [0.10, 0.10, 0.08], 0.15, 0.75, 1.2)
    assert ok["decision"] == "RELEASE_TOOLING"

    bad = review_tolerance_and_drop_boundary(0.35, [0.15, 0.15, 0.12], 0.10, 0.65, 0.8)
    assert bad["decision"] == "REVISE_ENGINEERING_SPEC"
    assert "WCA_INTERFERENCE_RISK" in bad["flags"]
    assert "DROP_REQUIREMENT_NOT_MET" in bad["flags"]
    print(f"[✓] 工程需求审查与公差跌落边界测试通过: ok_wca={ok['wca_mm']} bad_flags={bad['flags']}")
```

## ④ 技能关联

- **设计输入**：[Skill-User-Journey-Friction-Industrial-Design-Brief](../07-NLP-VOC/Skill-User-Journey-Friction-Industrial-Design-Brief.md)
- **DFM 与 BOM**：[Skill-DFM-BOM-Material-Reliability-Analysis](Skill-DFM-BOM-Material-Reliability-Analysis.md)
- **阶段验证**：[Skill-EVT-DVT-PVT-Stage-Gate-Verification](../16-智能体工程/Skill-EVT-DVT-PVT-Stage-Gate-Verification.md)

## ⑤ 商业价值评估

- **开模前拦截结构性装配不良**：用 WCA/RSS 数学边界替代经验拍脑袋公差，减少 T1 试模修模次数。
- **降低海外运输破损与漏水客诉**：把跌落与密封公差裕度前置到工程冻结阶段。
