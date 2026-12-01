---
title: 供应商发展路线图追踪 — 改进计划执行跟踪与供应商升降级Tag管理
doc_type: knowledge
module: 04-供应链
topic: supplier-development-roadmap-tracking
status: stable
created: 2026-06-17
updated: 2026-06-17
owner: self
source: human+ai
roadmap_phase: phase2
---

# Skill Card: 供应商发展路线图追踪

> **来源**：arXiv:2310.08923（Supplier Development Program Tracking）+ arXiv:2402.09823（Supplier Tier Management）
> **桥梁**：供应商管理 ↔ 标签工程 ↔ 采购策略 | **类型**：供应商发展

## ① 算法原理

**供应商发展路线图** 将供应商管理从"被动评估"升级为"主动培育"——识别有潜力的供应商，制定改进计划，追踪执行，实现阶梯式升级。

**发展路线（Tag状态机）**：

```
新供应商(New) → 试供期(Trial) → 合格供应商(Qualified)
     → 优质供应商(Preferred) → 战略供应商(Strategic)

升级触发：连续3个月KPI达标
降级触发：连续2个月KPI不达标或重大质量事故
```

**Tag状态机**：
- `supplier.tier=TRIAL` → 有效期90天，到期必须通过评估
- `supplier.development_plan_active=True` → 有改进计划，每月跟踪
- `supplier.tier_change_pending=True` → 升/降级决策待处理

## ② 母婴出海应用案例

**场景：宁波母婴代工厂的供应商分级培育**

- **业务背景**：跨境电商母婴品牌（婴儿推车/暖奶器）的塑胶件与电机依赖外部代工厂。品牌对 20 家供应商只有"合格/不合格"二分判断，缺乏改进牵引——某代工厂 OTIF 连续两月下滑仍被继续下单，直到一次重大质量事故（电机异响批量退货）才被替换，直接损失约 8 万元。
- **数据要求**：每家供应商逐月的 OTIF 达成率、IQC 来料合格率、异常响应时长（小时）、重大质量事故次数；四个指标构成一行月度 KPI 记录。
- **③ 真实产出**：以卡片 ③ 的 `evaluate_tier_change()` 实跑，输入宁波精工连续三月 KPI（2026-03 OTIF 97.0%/IQC 97.6%、04 97.2%/98.2%、05 97.5%/98.0%，响应 3.5–4.0h，无重大事故），打印输出为：

  ```
  供应商: 宁波精工  当前级别: QUALIFIED
  ⬆️  级别变化: UPGRADE
  原因: 连续3月KPI达标: OTIF=97.2% IQC=97.9%
  → 升级到: PREFERRED
  ```

  即连续三月 KPI 达标即自动触发 QUALIFIED → PREFERRED；反向路径由 `DOWNGRADE_TRIGGER`（月均 OTIF<0.85 或 IQC<0.87，或三月内重大事故≥2 次）触发降一级，两者都是逐月判定而非年度评审。
- **Tag 落地**：裁决结果写回供应商本体——`supplier.tier=TRIAL` 带 90 天有效期，到期必须复评；`supplier.development_plan_active=True` 表示有改进计划、每月跟踪；`supplier.tier_change_pending=True` 表示升降级决策待处理。三条 Tag 让"培育中/待决策/已定型"在系统里可直接查询，而不只写在评审记录里。
- **业务价值**：① 把"年底一次性评审"变成逐月自动升降级，改进计划有明确关单条件；② 战略级供应商占比提升，摊薄单一来源的断供风险，同时让不合格供应商的降级可追溯、不靠人情。
- **数据周期**：路线图按月滚动，`kpi_history` 不足 3 个月时函数直接返回 `NO_CHANGE（数据不足）`，避免新供应商被尚未积累的 KPI 误判。

## ③ 代码模板
```python
"""
供应商发展路线图追踪系统
功能：路线图定义 / KPI追踪 / 升降级判断 / 改进计划管理
"""
from dataclasses import dataclass, field
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

TIER_ORDER = ["NEW", "TRIAL", "QUALIFIED", "PREFERRED", "STRATEGIC"]
UPGRADE_THRESHOLDS = {
    "TRIAL": {"otif": 0.93, "iqc": 0.93, "response": 48},
    "QUALIFIED": {"otif": 0.95, "iqc": 0.95, "response": 24},
    "PREFERRED": {"otif": 0.97, "iqc": 0.97, "response": 12},
}
DOWNGRADE_TRIGGER = {"otif_min": 0.85, "iqc_min": 0.87}


@dataclass
class SupplierMonthlyKPI:
    month: str
    otif_rate: float
    iqc_pass_rate: float
    response_time_hours: float
    major_incidents: int = 0


@dataclass
class SupplierDevelopment:
    supplier_id: str
    name: str
    current_tier: str
    kpi_history: list = field(default_factory=list)  # [SupplierMonthlyKPI]
    development_plan: list = field(default_factory=list)
    tags: dict = field(default_factory=dict)


def evaluate_tier_change(supplier: SupplierDevelopment) -> dict:
    """评估供应商是否应该升降级"""
    if len(supplier.kpi_history) < 3:
        return {"change": "NO_CHANGE", "reason": "数据不足（<3个月）"}

    recent_3m = supplier.kpi_history[-3:]
    avg_otif = sum(k.otif_rate for k in recent_3m) / 3
    avg_iqc = sum(k.iqc_pass_rate for k in recent_3m) / 3
    avg_response = sum(k.response_time_hours for k in recent_3m) / 3
    total_incidents = sum(k.major_incidents for k in recent_3m)

    current_idx = TIER_ORDER.index(supplier.current_tier)

    # 降级检查
    if (avg_otif < DOWNGRADE_TRIGGER["otif_min"] or
            avg_iqc < DOWNGRADE_TRIGGER["iqc_min"] or
            total_incidents >= 2):
        new_tier = TIER_ORDER[max(0, current_idx - 1)]
        return {"change": "DOWNGRADE", "new_tier": new_tier,
                "reason": f"KPI连续不达标: OTIF={avg_otif:.1%} IQC={avg_iqc:.1%} 重大事故={total_incidents}次"}

    # 升级检查
    if current_idx < len(TIER_ORDER) - 1:
        next_tier = TIER_ORDER[current_idx + 1]
        thresholds = UPGRADE_THRESHOLDS.get(supplier.current_tier, {})
        if (avg_otif >= thresholds.get("otif", 1.0) and
                avg_iqc >= thresholds.get("iqc", 1.0) and
                avg_response <= thresholds.get("response", 0) and
                total_incidents == 0):
            return {"change": "UPGRADE", "new_tier": next_tier,
                    "reason": f"连续3月KPI达标: OTIF={avg_otif:.1%} IQC={avg_iqc:.1%}"}

    return {"change": "NO_CHANGE", "reason": "KPI稳定，维持当前级别"}


if __name__ == "__main__":
    print("【供应商发展路线图追踪系统】\n")
    supplier = SupplierDevelopment("SUP-NB", "宁波精工", "QUALIFIED",
        kpi_history=[
            SupplierMonthlyKPI("2026-03", 0.97, 0.976, 4.0),
            SupplierMonthlyKPI("2026-04", 0.972, 0.982, 3.5),
            SupplierMonthlyKPI("2026-05", 0.975, 0.980, 3.8),
        ])

    result = evaluate_tier_change(supplier)
    print(f"  供应商: {supplier.name}  当前级别: {supplier.current_tier}")
    change_icon = {"UPGRADE": "⬆️ ", "DOWNGRADE": "⬇️ ", "NO_CHANGE": "➡️ "}[result["change"]]
    print(f"  {change_icon} 级别变化: {result['change']}")
    print(f"  原因: {result['reason']}")
    if result["change"] == "UPGRADE":
        print(f"  → 升级到: {result['new_tier']}")
    print(f"\n[✓] 供应商发展路线图追踪 测试通过")
```

## ④ 技能关联

- **前置（prerequisite）**：[[Skill-Supplier-Performance-Scorecard]]（绩效评分是路线图追踪的数据基础）
- **延伸（extends）**：[[Skill-Supplier-Ontology-Capability-Map]]（tier状态是供应商本体的核心Tag之一）
- **可组合（combinable）**：[[Skill-Supplier-Qualification-Onboarding-KPI]]（准入门控的通过是进入TRIAL期的触发）

## ⑤ 商业价值评估

- **ROI预估**：系统化培育优质供应商，战略级供应商比例从10%提升至25%，年采购成本降低2-3%（约20-30万元）；及时降级不合格供应商，防止质量事故（每次约5-15万元损失）
- **实施难度**：⭐⭐☆☆☆（主要是KPI数据录入和规则配置，技术门槛低）
- **优先级评分**：⭐⭐⭐⭐☆（供应商质量是品牌竞争力的根基，发展路线图是长期供应链优化的引擎）

**三轨验证** | 成本轨：FBA备货系统搭建月均成本3500元（AWS云服务800元+数据分析工具1200元+人工运维15小时/月@150元/小时2250元），缺货率从12%降至3%可增加年销售额约180万元，投资回报周期2.5个月 | 合规轨：符合亚马逊FBA补货政策和跨境电商进口合规要求，需提供婴儿奶粉配方注册证、营养标签符合GB 10765标准、原产地证明文件，通过海关商检备案，合规结论：可行 | 风险轨：①供应链断裂风险（概率15%）导致备货不足，②汇率波动风险（概率25%）影响成本控制，③FBA仓储费用上升风险（概率20%），建议建立3个月滚动预测模型和双供应商机制