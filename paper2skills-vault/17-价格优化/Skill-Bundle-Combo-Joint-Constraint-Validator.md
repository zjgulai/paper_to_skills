---
title: Bundle Combo Joint Constraint Validator — 组合叠价联合可行性校验
doc_type: knowledge
module: 17-价格优化
topic: bundle-combo-joint-constraint-validator
status: stable
created: 2026-12-17
updated: 2026-12-17
owner: self
source: arxiv:2509.22557
expert_seats:
  - AGT-026
  - MGT-002
roadmap_phase: phase4
---

# Skill Card: Bundle Combo Joint Constraint Validator — 组合叠价联合可行性校验

> **论文**：Self-Improving Neural-Guided Pruning: A Graph Neural Network Framework for Scalable Mixed Bundle Pricing (CUHK-Shenzhen, arXiv v5 2026-07-09)
> **arXiv**：2509.22557 | **桥梁**: 17-价格优化 ↔ 04-供应链 ↔ 15-营销投放分析 | **席位**: `AGT-026`, `MGT-002`
> **反直觉来源**：下架一个组合，会让剩下的组合**定得起更高价**——Appendix A.3.2 (p29–30) 反例：三品三客群下全菜单最优利润 60，只留成交组合后涨到 62（Ξ(S\*) ≥ Ξ(F) 可严格），删菜单等于删自选择与次可加约束。反向更致命：单品 129.00、新手礼包 129.90 名义价完全单调，礼包叠 10% 平台券后 116.91 < 122.55 就已倒挂。
> **业务桥**：大促期同一条 SKU 同时挂在单品、新手礼包、三件套餐和清货包里，平台券+店铺券叠加后要同时满足自选择、价格单调、拆买次可加、利润底线、库存容量五件事；逐条改价改不完，必须先算折后可行域再按触线清单一次性收敛。

## ① 算法原理

### 核心思想

关键实证锚点：FCP 每客群只留一个候选组合（|B_FCP| ≤ m+1，§4.5 p13–14）仍恢复 ≥98% 最优 Mixed-Bundling 利润（Table 2, mtest=10/ntest=10：FCP 0.989±0.007、0.021 s，BSP 仅 0.879），Theorem 2 (p18) 证得 1/2 阈值化恰好还原最优 0-1 指派矩阵——**被剪掉的组合必不优于保留组合**。本卡反向使用这套结构：不定价，只判定叠完券的整张菜单是否仍在可行域内，并输出每个组合的可行价带。

### 数学直觉

固定其余组合价，b 的可行域是一段价带 `[L_b, U_b]`：L_b 取三者最大——成本×(1+π_min)、真子集最高折后价、b 充当覆盖件时的补差下界 `p_d − Σ_{c≠b}p_c`；U_b 取两者最小——真超集最低价、覆盖 b 的最小集合 `Σ_{c∈C}p_c`。下界主体是 Assumption 1 价格单调性（§3 p6 套利：A(b₁)⊆A(b₂) 且 p₂<p₁ ⇒ 买超集丢件），上界主体是覆盖式次可加 SC,K（p29）。**L_b > U_b 即该组合无可行价**。叠券把 p 换成折后价后，券深压 U 比压 L 更快，故"组合参加券、单品不参加"最容易整段无解。

### 关键假设与迁移

- 自由处置在母婴实物成立（套餐多出的储奶袋可闲置）；平台若限"每单一张券/禁拆单"，须把覆盖族换成"单可用组合族"再算。
- 论文全文 0 次 inventory——容量线 `Σ_b 承诺量_b·1{j∈A(b)} ≤ 可售_j` 与利润底线属本卡外生叠加层，非论文结论。
- 下架等于删约束，其余组合可行域会外扩（A.3.2 (p29–30) 的 60→62），故告警须连带给出下架后的上界变化与新的倒挂对。

**实测锚点（首屏数字的含义）**：
`129.00` / `129.90` = 单品与新手礼包的名义价（名义上完全单调），礼包叠 `10%` 平台券后实付 `116.91` 已低于单品侧 `122.55` → 折后倒挂，该组合无可行价带。

## ② 母婴出海应用案例

### 场景1：黑五叠券上架预检

- **业务问题**：运营只逐个看单组合折扣是否达标，看不见折后整张菜单一致性，上线后礼包比单品便宜引发比价投诉。
- **预期产出**：折后可行价带表 + 触线清单（倒挂对/拆买套利对/利润击穿）+ 无可行价组合名单及归因（哪个券层造成）。
- **三轨验证**：成本是纯静态校验、不吃实验流量；合规上避免低价条款与比价纠纷；风险是叠券口径（可叠与否、每单限几张）填错即全表失真。

### 场景2：清货包与在售单品冲突审计

- **业务问题**：库存健康卡推的"储奶袋+消毒器"清货包折后 22.95，低于消毒器单品 59.00，清货卖得动却在杀死最高毛利单品。
- **预期产出**：倒挂对与处置建议——清货包价带 [59.00, 66.11] 说明其折后价只能提到 59 以上（下界即消毒器单品折后 59.00），否则停发该券层或下架清货包；并给出泵体 125>120 的超卖缺口。
- **三轨验证**：成本是不动手就暴露的丢单面；现金上防止清货误杀高毛利单品；风险是预测销量偏乐观会漏报库存线（本例 ster 零余量属边界）。

## ③ 代码模板

```python
"""组合装 × 大促叠价 × 库存 × 利润底线 联合可行性校验（可行域线锚 arXiv:2509.22557 §3）"""
from itertools import combinations

ITEMS = {"pump": (45.0, 120), "bags": (6.0, 400), "ster": (28.0, 90)}  # 单位成本, 可售库存
# 组合: 件集合, 名义价, 可叠加折扣层, 大促预测销量
MENU = {"b_pump":    (("pump",),                129.00, [("seller", .05)],                   40),
        "b_bags":    (("bags",),                  7.90, [("platform", .10)],                 60),
        "b_ster":    (("ster",),                 59.00, [],                                  20),
        "b_starter": (("pump", "bags"),        129.90, [("platform", .10)],                  55),
        "b_clear":   (("bags", "ster"),         30.00, [("platform", .10), ("seller", .15)], 40),
        "b_kit":     (("pump", "bags", "ster"), 189.00, [("platform", .10), ("seller", .05)], 30)}
MIN_MARGIN, EPS = 0.15, 1e-6


def eff_price(b, menu):
    """叠价走乘法链——名义价合规不代表折后价合规。"""
    p = menu[b][1]
    for _, r in menu[b][2]:
        p *= 1 - r
    return round(p, 2)


def minimal_covers(t, A, keys):
    """SC,K 覆盖族: A(t) ⊆ ∪A(c) 且每个 c 都不可省（非最小覆盖在非负价下冗余）。"""
    for k in (2, 3):
        for C in combinations([x for x in keys if x != t], k):
            if A[t] <= set().union(*(A[c] for c in C)) and all(
                    A[t] - set().union(*(A[x] for x in C if x != c)) for c in C):
                yield C


def validate(menu=MENU, min_margin=MIN_MARGIN):
    p = {b: eff_price(b, menu) for b in menu}
    A = {b: set(menu[b][0]) for b in menu}
    alerts, band = [], {}
    for b in sorted(menu):
        lo = sum(ITEMS[i][0] for i in menu[b][0]) * (1 + min_margin)   # 利润底线
        if p[b] < lo - EPS:
            alerts.append(("profit_floor", f"{b} 折后 {p[b]:.2f} < 底线 {lo:.2f}"))
        hi = float("inf")
        for d in sorted(menu):                    # d==b 时两个集合比较均为假，自然跳过
            if A[d] < A[b]:                                            # Assumption 1 单调性
                lo = max(lo, p[d])
                if p[b] < p[d] - EPS:
                    alerts.append(("monotonicity", f"{d}⊂{b} 折后 {p[d]:.2f}>{p[b]:.2f} → 买{b}丢件"))
            elif A[d] > A[b]:
                hi = min(hi, p[d])
        for C in minimal_covers(b, A, menu):                           # SC,K 拆买上界
            s = sum(p[c] for c in C)
            hi = min(hi, s)
            if p[b] > s + EPS:
                alerts.append(("subadditivity", f"{'+'.join(C)} 覆盖 {b}: 拆买 {s:.2f}<{p[b]:.2f}"))
        for d in menu:                                                 # b 充当覆盖件 → 反推下界
            for C in minimal_covers(d, A, menu):
                if b in C: lo = max(lo, p[d] - sum(p[c] for c in C if c != b))
        band[b] = (round(lo, 2), round(hi, 2)) if lo <= hi + EPS else None
    for j in sorted(ITEMS):                       # 外生库存层（论文 0 次 inventory）
        taken = sum(menu[b][3] for b in menu if j in A[b])
        if taken > ITEMS[j][1]:
            alerts.append(("inventory", f"{j} 承诺 {taken} 件 > 可售 {ITEMS[j][1]}"))
        elif taken == ITEMS[j][1]:
            alerts.append(("inventory_headroom", f"{j} 承诺 {taken} 件 = 可售 {ITEMS[j][1]}，零余量"))
    return p, band, alerts


if __name__ == "__main__":
    p, band, alerts = validate()
    for line, msg in alerts:
        print(f"[{line}] {msg}")
    for b in sorted(band):
        rng = "无可行价 → 下架或改叠价规则" if band[b] is None else f"[{band[b][0]:.2f}, {band[b][1]:.2f}]"
        print(f"可行域 {b}: {rng}  折后 {p[b]:.2f}")
    expect = ["profit_floor"] + ["monotonicity"] * 2 + ["subadditivity"] * 2 + ["inventory", "inventory_headroom"]
    assert sorted(k for k, _ in alerts) == sorted(expect), alerts
    assert band["b_ster"] is None and band["b_starter"] is None   # 叠券后菜单本身不可 reconcile
    assert band["b_kit"] and band["b_kit"][1] < p["b_kit"]        # 套餐价已越过拆买上界
    assert validate(min_margin=1.0)[1]["b_kit"] is None           # 底线抬到 100% 加成 → 套餐无解
    print("[✓] 组合叠价联合可行性校验测试通过")
```

## ④ 技能关联

- **前置/须被本卡校验**：[[Skill-Dynamic-Bundle-Pricing]]：该卡产出套餐候选与定价，本卡是其上架前的联合可行性门控——它优化单套餐利润，不校验折后整菜单一致性。
- **前置/可组合**：[[Skill-Flash-Sale-Price-Optimization]]：大促折扣层与消化量预测由该卡给出，作为本卡 `MENU` 中折扣层与预测销量两项的输入。
- **前置/可组合**：[[Skill-BOM-Component-Allocation-Bottleneck-Solver]]：泵体 120 件被 `b_pump/b_starter/b_kit` 共享，容量占用逻辑与该卡组件瓶颈分配同构。

## ⑤ 商业价值评估

- **ROI 预估（业务假设，非生产事实）**：按演示菜单口径，6 个组合中 3 个叠券后无可行价、2 处拆买套利、1 处负毛利（清货包折后 22.95 对成本 34.00）；假设大促 GMV 300 万元、组合装占 35%，规避 1–2 个百分点折让泄漏与倒挂退款即约 10–20 万元量级，代价是一次静态校验（无训练、无实验流量）。**该口径为业务假设，非生产事实**，须用真实券规则与成交结构重算。
- **实施难度**：⭐⭐☆☆☆；判定本身只是合取运算，成本在折扣层可机读化（能否叠加、每单限几张）与组合级预测销量口径。
- **优先级**：⭐⭐⭐⭐⭐；直接作用于毛利与现金，且是大促价格配置上线前唯一的硬门控。
