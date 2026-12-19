---
title: Unsellable Loss Writeback & Joint Acceptance Ledger — 不可售损耗回账与共同受理台账
doc_type: knowledge
module: 23-运营财务
topic: unsellable-loss-writeback-joint-acceptance
status: stable
created: 2026-12-18
updated: 2026-12-18
owner: self
source: arxiv:2506.05357
roadmap_phase: phase4
expert_seats:
  - AGT-017
  - AGT-020
  - AGT-040
---

# Skill Card: Unsellable Loss Writeback & Joint Acceptance Ledger — 不可售损耗回账与共同受理台账

> **论文**：Inventory record inaccuracy in grocery retailing: Impact of promotions and product perishability, and targeted effect of audits（arXiv 2506.05357v3，q-fin.GN，Rekik/Oliva/Glock/Syntetos；v1 2025-05-22、v3 2026-06-08，无 journal_ref → 按 preprint 田野研究处理）
> **arXiv**：2506.05357 | **桥梁**：23-运营财务 ↔ 04-供应链 ↔ 12-ML基础 | **画布机制**：`TP-06 商品渠道订单级成本利润与贡献分析` | **席位**：`AGT-017`, `AGT-020`, `AGT-040`
> **反直觉来源**：盘点不是清点，而是恢复可见性的动作——11 店约 24,000 SKU、150,000 条盘点记录里 64.7% 的 SKU 账实不符，且**负向 IRI（账面 > 实物）显著多于正向**；一次全店盘点带来两个月销售 +11.2%（DID γ=0.396, p=0.000），但增益 100% 落在被负向修正的商品上（效应 2.67× 全店均值），"盘了却没改"的商品完全不显著（p=0.786）。
> **业务桥**：母婴跨境的账面虚高就是**没回账的损耗**——库存减值被低估、SKU 贡献毛利虚高，补货与选品全部按假账跑；本卡把"盘到→回账→多方签认"做成一条带口径的台账，复用 [[Skill-FBA-Stranded-Unfulfillable-Inventory-KPI]] 的处置分支作为受理动作。

---

## ① 算法原理

### 核心思想

关键实证锚点：论文 §3.2 把 `IRI` 定义为盘点实数减系统账面数，`IRI<0` 即账面虚高；样本 64.7% SKU 存在 IRI 且负向占多，生鲜比非生鲜高 6.4%、促销项反而低 1.2%（Table 3：STOCK 0.521、REPLEN 0.056、PER 0.064、PROMO −0.012，均 p=0.000）。DID 分解显示销售增益只来自被**负向修正**的商品（γ+δ_NEG=1.052, p=0.000），正向修正（γ+δ_POS=−0.188, p=0.427）与被审未改项（p=0.786）都无增益。

### 数学直觉

搬到账上：`待回账量 = max(0, system − counted)`，`回账额 = 待回账量 × 单位成本`，同一笔额同时修库存减值与 SKU 贡献口径；回账台账交出的是带口径、依据和假设边界的成本与贡献影响，消除账面虚高造成的库存减值低估与利润失真。选点沿用论文系数序：高库存、高补货频次、易腐/临期优先盘，促销 SKU 降权。

### 关键假设与迁移

- 共同受理（仓储+补货+财务三方签认）是本项目机制假设，论文只给出"促销赔付需 auditable records"的钩子，非其结论。
- 论文测的是生鲜门店销售提升，不是会计减值；11.2%、2.67×、3× 只作量级锚点，不外推到母婴 ROI。

**实测锚点**：样本为 11 店约 24,000 SKU、150,000 条盘点记录；+11.2% 的 DID 拟合 γ=0.396（p=0.000），且增益 100% 落在被负向修正的商品上。

## ② 母婴出海应用案例

### 场景1：FBA 与海外仓账面虚高的损耗回账

- **业务问题**：某段奶粉 SKU 系统账面 120 件、实盘 96 件，差额 24 件从未回账；库存减值少提、该 SKU 贡献毛利被虚高，补货与选品继续按假账加单。
- **数据要求**：仓/平台库存快照 + 第三方盘点实数 + 单位成本 + 责任方（仓储 AGT-020、补货 AGT-017、财务 AGT-040）签认记录。
- **预期产出**：负向差异清单与回账金额，写入共同受理台账；三方齐才过账，缺签认留在待办并挂"回账未受理"。
- **三轨验证**：成本是盘点频次（论文里第三方最多 4 次/年）；合规上每笔回账可追溯到实盘依据；风险是实盘本身错，需与处置分支互验。

### 场景2：临期破损定向盘点与多方共同受理

- **业务问题**：湿巾、辅食类临期与运输破损集中，全店盘点人力不够；谁的责任（仓内损坏/承运破损/卖家过期）无人签认，损耗最终挂成"不明差异"。
- **预期产出**：按 IRI 风险式排序选点，优先高库存+高补货+临期 SKU；每条损耗记录带责任分摊与三方签认，复用 [[Skill-FBA-Stranded-Unfulfillable-Inventory-KPI]] 的保留/闪购/移除/索赔四分支作为受理动作。
- **三轨验证**：成本是选点替代全盘；合规上形成可向平台索赔的证据包；风险是受理方拖延导致跨期回账。
- **边界**：论文效应量属英国生鲜门店，母婴场景的损耗结构与索赔规则需自有数据重估。

## ③ 代码模板

```python
# 不可售损耗回账 + 三方共同受理 + 定向盘点选点（arXiv:2506.05357 机制迁移；业务参数为假设）
# 口径按论文 §3.2：IRI = counted_record − system_record，负向即账面虚高（不可售/损耗未回账）
REVIEWERS = {"warehouse", "replen", "finance"}

def iri(system_qty, counted_qty):
    return counted_qty - system_qty

def writeback(rows, unit_cost):
    """只回账账面虚高（IRI<0）；正向差异不回账（论文 γ+δ_POS 不显著）。"""
    out = []
    for sku, system_qty, counted_qty, perished in rows:
        gap = iri(system_qty, counted_qty)
        if gap < 0:
            out.append({"sku": sku, "units": -gap, "amount": round(-gap * unit_cost[sku], 2),
                        "perished": perished, "state": "pending_acceptance"})
    return out

def accept(entries, accepted):
    """共同受理门禁：仓储+补货+财务三方齐才过账，缺一方留在台账。"""
    for e in entries:
        e["state"] = "posted" if set(accepted.get(e["sku"], ())) >= REVIEWERS else "pending_acceptance"
    return entries

def iri_risk(stock, replen, perished, promo_days):
    # Table 3 系数与方向：STOCK 0.521 / REPLEN 0.056 / PER 0.064 / PROMO −0.012
    return 0.521 * stock + 0.056 * replen + 0.064 * perished - 0.012 * promo_days

def select_audit(feats, capacity):
    """有限盘点人力按 IRI 风险选点（论文 §6.3 selective audit logic）。"""
    ranked = sorted(feats, key=lambda r: -iri_risk(*r[1:]))
    return [r[0] for r in ranked[:capacity]]

ROWS = [("SKU-A 米粉", 120, 96, 1), ("SKU-B 奶瓶", 80, 80, 0), ("SKU-C 湿巾", 40, 52, 0)]
COST = {"SKU-A 米粉": 18.5, "SKU-B 奶瓶": 22.0, "SKU-C 湿巾": 9.0}

# 自检1 方向语义：账面>实物=负向 IRI=待回账损耗；反向差异不回账
assert iri(120, 96) == -24 and iri(40, 52) == 12
entries = writeback(ROWS, COST)
assert [e["sku"] for e in entries] == ["SKU-A 米粉"] and entries[0]["amount"] == 444.0
# 自检2 零差异不回账（不虚增减值）
assert writeback([("SKU-B 奶瓶", 80, 80, 0)], COST) == []
# 自检3 受理两条分支都可达：缺 finance 留在台账，三方齐才 posted
pending = accept(entries, {"SKU-A 米粉": {"warehouse", "replen"}})
assert pending[0]["state"] == "pending_acceptance"
assert accept(pending, {"SKU-A 米粉": REVIEWERS})[0]["state"] == "posted"
# 自检4 风险方向：生鲜抬升、促销压制、库存主导（0.521 > 0.064 > 0.056 > 0.012）
base = iri_risk(10, 20, 0, 0)
assert iri_risk(10, 20, 1, 0) > base > iri_risk(10, 20, 0, 30)
assert iri_risk(11, 20, 0, 0) - base > iri_risk(10, 20, 1, 0) - base
# 自检5 选点：capacity=0 空集，capacity=2 取高风险两项
FEATS = [("SKU-A 米粉", 120, 90, 1, 12), ("SKU-C 湿巾", 40, 20, 0, 30), ("SKU-B 奶瓶", 60, 15, 0, 2)]
assert select_audit(FEATS, 0) == []
assert select_audit(FEATS, 2) == ["SKU-A 米粉", "SKU-B 奶瓶"]
print(f"writeback_amount={entries[0]['amount']} state={entries[0]['state']} audit_plan={','.join(select_audit(FEATS, 2))}")
print("[✓] 不可售损耗回账与共同受理台账自检通过")
```

## ④ 技能关联

- **前置/可复用**：[[Skill-FBA-Stranded-Unfulfillable-Inventory-KPI]]——滞销/不可售/封存三分类与保留·闪购·移除·索赔处置树，本卡把处置结果接成回账分录。
- **前置**：[[Skill-Inventory-Write-Down-Impairment]]——减值政策与计提科目口径是回账分录的落点，本卡补差异来源与受理证据。
- **可组合**：[[Skill-Financial-Evidence-Graph-Reconciliation-Trace]]——每笔回账沿证据图回溯到实盘记录与责任方，缺证据即禁止过账。
- **可组合**：[[Skill-PL-Attribution-Analysis]]——回账后的减值与费用需落进利润归因，否则失真只是搬家。
- **延伸**：[[Skill-Anomaly-Queue-Governance-Registry]]——"回账未受理"作为待办队列项纳入治理台账与到期升级。

## ⑤ 商业价值评估

- **ROI 预估（业务假设，非生产事实）**：论文量级锚点为 64.7% SKU 存在账实不符、负向修正商品效应 2.67× 均值。按母婴卖家常见结构假设：月 GMV 200 万元级、账面虚高库存占 1%–3%，则未按成本回账的库存额约 2 万–6 万元/月量级；回账修的是 SKU 毛利排名与减值计提，一次误判加单（单 SKU 数万元级备货）即可覆盖选点盘点成本。
- **实施难度**：⭐⭐⭐☆☆；难点不在公式，在拿到第三方实盘数据、单位成本口径与三方签认流程。
- **优先级**：⭐⭐⭐⭐☆；直接影响库存减值、SKU 贡献利润与补货资金占用，临期/生鲜型母婴品类先行。
