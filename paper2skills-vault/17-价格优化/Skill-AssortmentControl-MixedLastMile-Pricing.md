---
title: Assortment Control Mixed Last-Mile — 配送组合控制解锁动态定价：AHD 成本高企下集收点+定价联动
doc_type: knowledge
module: 17-价格优化
topic: assortmentcontrol-mixed-lastmile-pricing
status: stable
created: 2026-12-08
updated: 2026-12-08
owner: self
source: arXiv:2609.13539
roadmap_phase: phase4
expert_seats:
  - AGT-026
---

# Skill Card: 组合控制解锁动态定价——末端配送盈利困境的答案不是降价揽客而是「选项组合×价格」联合设计

> **论文**：Assortment Control Unlocks the Value of Dynamic Pricing in Mixed Last-Mile Delivery (2025)
> **arXiv**：2609.13539 | **画布机制**: `C-019 动态定价` | **席位**: `AGT-026`
> **反直觉来源**：物流服务商（LSP）在末端配送持续面临盈利困境：专人到家配送（AHD）的处理时间长、城市拥堵、停车难、失败配送进一步推高成本。替代方案是把包裹集中到共享取货点（储物柜/零售点/杂货店）。论文核心发现：**动态定价的价值被组合控制解锁**——单独做动态定价效果有限，只有当「提供哪些配送选项组合」与「每个选项怎么定价」联合优化时盈利能力才显著改善。**定价杠杆的效力取决于选项菜单的设计**——菜单错了价格怎么调都是拧错阀门。
> **业务桥**：定价席（AGT-026 衡价）服务定价层——配送费定价不是成本加成而是组合-价格联合博弈。

---

## ① 算法原理

### 核心思想

配送选项菜单（家配/集收点/时间窗升级）是 assortment 决策，每个选项的价格是 pricing 决策——二者强耦合：选项组合决定需求分布，需求分布决定定价空间。联合优化>>序贯优化。

### 关键机制

- **AHD 成本结构**：处理时间+拥堵+停车+失败配送四重成本。
- **集收点分流**：定价差引导客户自选低成本渠道——价格这里不是收入工具而是分流工具。
- **联合优化**：assortment 与 pricing 序贯决策丢失协同价值。

### 业务含义

母婴重物配送：家配 vs 集收点的价差设计直接影响分流率——价差小了分流不足、价差大了客户流失到竞对。

---

## ② 母婴出海应用案例

**AGT-026 衡价的配送定价三闸**：母婴跨境配送费定价长期当成本加成处理，忽视其分流与组合价值。第一闸，**配送选项菜单审计**——当前 checkout 提供的配送选项组合是什么：只有「标准家配」一个选项=把所有客户推向最高成本渠道——菜单审计先于定价优化，选项数量与结构（免费慢配/付费快配/集收点折扣）是定价杠杆的载体；第二闸，**分流定价校准**——家配与集收点的价差不是拍脑袋：价差应≈两者的履约成本差×分流弹性系数，按季度用实际分流率校准——母婴重物（纸尿裤整箱）自提意愿低，价差弹性小于轻小件，统一价差政策在重物上失效；第三闸，**免费配送门槛联合设计**——满额免运费门槛与配送选项联动：凑单门槛提高到覆盖 AHD 成本的水平，同时给集收点选项免门槛——让价格信号引导客户自选低成本路径，而不是平台硬吞成本。

---

## ③ 代码模板

```python
"""配送定价：菜单审计、分流校准、门槛联动"""

def menu_audit(options: list) -> dict:
    """选项组合是定价杠杆载体"""
    if len(options) <= 1:
        return {"approved": False,
                "rule": "只有标准家配一个选项=把所有客户推向最高成本渠道"}
    types = {o.get("type") for o in options}
    needed = {"免费慢配", "付费快配", "集收点"}
    return {"approved": True, "coverage": types, "gap": needed - types}

def spread_calibration(home_cost: float, locker_cost: float, elasticity: float) -> dict:
    """价差=成本差×弹性系数，重物弹性小"""
    base_spread = home_cost - locker_cost
    return {"recommended_spread": round(base_spread * elasticity, 2),
            "rule": "统一价差政策在重物上失效——纸尿裤整箱自提意愿低需品类分层"}

def threshold_design(avg_order: float, ahd_cost: float, locker_free: bool) -> dict:
    """免邮门槛覆盖 AHD 成本+集收点免门槛"""
    min_threshold = ahd_cost * 5  # 简化：门槛应使毛利覆盖配送
    return {"home_threshold": min_threshold, "locker_threshold": 0 if locker_free else min_threshold,
            "rule": "让价格信号引导客户自选低成本路径，而不是平台硬吞成本"}

# 场景 1：菜单审计
assert not menu_audit([{"type": "标准家配"}])["approved"]
m = menu_audit([{"type": "免费慢配"}, {"type": "付费快配"}])
assert "集收点" in m["gap"]

# 场景 2：分流校准
s = spread_calibration(8.0, 3.0, 0.6)
assert s["recommended_spread"] == 3.0

# 场景 3：门槛联动
t = threshold_design(50, 8.0, True)
assert t["locker_threshold"] == 0
print(f"[✓] 配送定价三闸：菜单缺口 {len(m['gap'])}、价差 {s['recommended_spread']}、集收点零门槛")
```


---

## ④ 技能关联

- 末端服务联动：[Skill-LastMile-CustomerPreference-BilevelRouting](../18-物流履约/Skill-LastMile-CustomerPreference-BilevelRouting.md)——偏好路由的执行面与本卡定价面互为表里
- 竞价博弈同族：[Skill-SellerCompetition-Commission-Ranking-Pricing](Skill-SellerCompetition-Commission-Ranking-Pricing.md)——定价永远在博弈结构中而非真空
- 退货政策联动：[Skill-ReturnCostSharing-Policy-Advertising](Skill-ReturnCostSharing-Policy-Advertising.md)——服务政策定价族：谁付钱决定行为分布

---

## ⑤ 商业价值评估

| 维度 | 评估 |
|---|---|
| 落地难度 | 低中——菜单与价差调整是配置变更 |
| 效果杠杆 | 中高——配送成本是出海毛利的第一挤压项 |
| 风险点 | 价差过大流失价格敏感客户到竞对 |
| 母婴适配 | 重物占比高使分流定价弹性特殊，品类分层必需 |
