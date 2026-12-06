---
title: Supplier Relief Ex Ante — 供应商断供救济可事前估计：89-91% 救济发生在 7 天内
doc_type: knowledge
module: 04-供应链
topic: supplier-relief-exante-timing-estimation
status: stable
created: 2026-12-08
updated: 2026-12-08
owner: self
source: arXiv:2609.07293
roadmap_phase: phase4
expert_seats:
  - AGT-016
---

# Skill Card: 供应商救济事前估计——断供损失不是黑天鹅，93.5% 救济由持续关系承载

> **论文**：Ex Ante Estimation of Payable Relief and Compensation Timing for Supplier Selection (2026)
> **arXiv**：2609.07293 | **画布机制**: `C-012 库存计划` | **席位**: `AGT-016`
> **反直觉来源**：供应商违约救济通常被当作事后追讨的黑天鹅事件，但论文在 749,952 张分析发票（2012-2023）上证明救济可**事前估计**：log-CCA 指标与未来综合救济的中位 Spearman 相关 0.638；**持续关系承载 93.5% 的救济**；时序上 89-91% 的归因救济发生在发票开出后 7 天内、94-96% 在 30 天内（平均约 16 天）。供应商风险评估的输入不是「会不会违约」而是「违约后多久能追回多少」——**救济速度和救济率是供应商选择的隐藏维度**。
> **业务桥**：供应链席（AGT-016 知量）供应商准入与组合评估——把可恢复性纳入评分卡。

---

## ① 算法原理

### 核心思想

用冻结的九个月历史发票模式预测未来救济：关系持续性（不是交易规模）是救济承载主渠道；救济时序高度集中（7 天/30 天窗口）使补偿现金流可建模。

### 关键机制

- **log-CCA 事前指标**：冻结九个月历史即可预测，无需事后数据。
- **关系持续性主渠道**：93.5% 救济来自持续关系——一次性供应商违约后基本无从追讨。
- **时序集中**：89-91% 在 7 天内、94-96% 在 30 天内——补偿现金流可贴现进采购成本。

### 关键数字

749,952 发票 2012-2023；Spearman 0.638；93.5% 持续关系承载；平均约 16 天救济周期。

---

## ② 母婴出海应用案例

**AGT-016 知量的供应商可恢复性三闸**：母婴代工供应商（纸尿裤/奶瓶/童装）断供时的损失控制。第一闸，**准入评分加可恢复性维度**——供应商准入评分卡除价格/质量/交期外，必须加「违约后可恢复性」：持续合作历史、质保金/账期结构、母公司担保——一次性低价供应商的隐性成本是违约零救济；第二闸，**账期与救济窗口对齐**——付款节奏对齐 7 天/30 天救济窗口：大额尾款支付前设置质量确认期，窗口内发现问题救济成功率最高——错过 30 天窗口的追讨成功率断崖下跌；第三闸，**关系分层管理**——93.5% 救济由持续关系承载意味着战略供应商不能只按价格轮换：核心 SKU 保留持续关系供应商为主供应源，比价供应商只做弹性补充——纯轮换策略在断供时暴露为零救济裸奔。

---

## ③ 代码模板

```python
"""供应商可恢复性：准入评分、救济窗口、关系分层"""

def recoverability_score(supplier: dict) -> float:
    """可恢复性四维评分：历史/质保金/担保/账期结构"""
    s = 0.0
    s += min(supplier.get("relation_months", 0) / 24, 1.0) * 40
    s += 20 if supplier.get("deposit") else 0
    s += 20 if supplier.get("parent_guarantee") else 0
    s += 20 if supplier.get("milestone_payment") else 0
    return s

def payment_window_check(invoice_age_days: int, dispute: bool) -> dict:
    """救济窗口对齐：7 天/30 天"""
    if not dispute:
        return {"action": "正常付款"}
    if invoice_age_days <= 7:
        return {"action": "冻结付款+启动救济", "success_rate": "89-91% 窗口内"}
    if invoice_age_days <= 30:
        return {"action": "冻结付款+加急追讨", "success_rate": "94-96% 累计窗口内"}
    return {"action": "法务评估", "warning": "错过 30 天窗口追讨成功率断崖下跌"}

def relationship_tier(is_core_sku: bool, rotation_only: bool) -> dict:
    """核心 SKU 必须持续关系主供"""
    if is_core_sku and rotation_only:
        return {"approved": False, "rule": "纯轮换策略在断供时=零救济裸奔"}
    return {"approved": True, "rule": "持续关系承载 93.5% 救济"}

# 场景 1：准入评分
s1 = recoverability_score({"relation_months": 18, "deposit": True, "parent_guarantee": False, "milestone_payment": True})
assert s1 == 30 + 20 + 0 + 20

# 场景 2：窗口对齐
w = payment_window_check(5, True)
assert "冻结" in w["action"]
assert payment_window_check(45, True)["action"] == "法务评估"

# 场景 3：关系分层
assert not relationship_tier(True, True)["approved"]
print(f"[✓] 可恢复性三闸：准入评分 {s1}、5 天争议冻结付款、核心 SKU 轮换拦截")
```


---

## ④ 技能关联

- 供应链中断联动：[Skill-SupChain-Disruption-EarlyWarning-MinimalShare](Skill-SupChain-Disruption-EarlyWarning-MinimalShare.md)——预警是事前，救济估计是事后补救能力
- 库存鲁棒同族：[Skill-Robust-Inventory-Advertising-Under-Returns](Skill-Robust-Inventory-Advertising-Under-Returns.md)——供应不确定性都需要鲁棒规划
- 配置优化同族：[Skill-ORLA-MultiWarehouse-Allocation-SolverVerified](Skill-ORLA-MultiWarehouse-Allocation-SolverVerified.md)——供应商结构与仓储网络同为配置层

---

## ⑤ 商业价值评估

| 维度 | 评估 |
|---|---|
| 落地难度 | 低——评分卡与付款流程改造即可 |
| 效果杠杆 | 中高——断供事件低频高损，可恢复性是损失控制关键 |
| 风险点 | 历史数据不足的供应商评分失真 |
| 母婴适配 | 食品类目（奶粉/辅食）断供不可容忍，可恢复性权重应最高 |
