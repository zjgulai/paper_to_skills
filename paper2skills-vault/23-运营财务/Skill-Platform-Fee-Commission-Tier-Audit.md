---
title: Platform Fee Commission Tier Audit — 平台费率与佣金档位审计
doc_type: knowledge
module: 23-运营财务
topic: platform-fee-commission-tier-audit
status: stable
created: 2026-12-18
updated: 2026-12-18
owner: self
source: arxiv:2611.06989
roadmap_phase: phase4
expert_seats:
  - AGT-040
  - AGT-025
---

# Skill Card: Platform Fee Commission Tier Audit — 平台费率与佣金档位审计

> **论文**：The Two-Ledger Model: Transaction-Grain Cost Accounting for Multi-Agent AI Systems Across Clouds, Models, and Systems of Record (2026)
> **arXiv**：2611.06989 | **桥梁**: 23-运营财务 ↔ 16-智能体工程 ↔ 17-价格优化 | **画布机制**: `C-036 经营经济性评估 / 结算差异追索` | **席位**: `AGT-040`, `AGT-025`
> **反直觉来源**：隐性费用不需要人去抽审。该论文的植入式审计实验只改账单、不告知引擎植入值，就能把 0–8% 的影子消耗还原到账单 0.24pp 以内，并把某 SKU 植入的 3% 单价多收"以精确植入额点名、其他 SKU 零误报"（§XI-C E2 / Table IX）。§IX 样例把 V=7.4% 拆成 1.1% 费率漂移 + 0.8% 账期时点 + 1.5% 池闲置 + 4.0% 未计量，作者明写这 4.0% 是账本差额产出的、不是靠人工审计产出的（§IX 原句 "…ledger delta, not by an audit"）。
> **业务桥**：平台账单只显示"扣了多少"，不显示"按哪版费率、哪档规则扣的"。佣金上调、月累计销量越档、坑位承诺未用满、归因外的影子扣费，四种成因混在同一个差额里，必须分开定性才能索赔。

## ① 算法原理

### 核心思想

实证锚点（§XI-C E2）：账单植入 3% 单价多收、2% 用量漏计、0–8% 未计量，引擎不知植入值仍把未计量残差还原到账单 0.24pp 内，多收 SKU 按植入额点名且其余零误报；§IX 样例 V=7.4% 拆为 1.1% 费率漂移 + 0.8% 时点 + 1.5% 池闲置 + 4.0% 未计量。

机制：费率表建成**版本化价格簿**（§IV-C），归因行写入即锁当时的价簿版本、事后不追改；期终算 Δ = Billed − Σĉ、V = Δ/Billed（§VIII 式7），把 Δ 四分为费率漂移（按结算价重述当期行次）、账期时点、承诺池闲置、未计量——末项即隐性费用点名清单，作者称这笔钱"是账本差额产出的，不是靠人工审计产出的"。

### 数学直觉

档位跳升是口径问题：同一阶梯 `cliff`（越档全量适用末档）与 `progressive`（仅越档部分适用高档）金额不同；两口径同时重算，账单命中哪个即认定哪个，都不命中入差异台账。承诺档按池自身计量 `m` 归一化摊销（式2 `r_eff = C/Σm`），原始量不可替代。

### 关键假设与迁移

论文对象是 AI/云账单，合成仿真、单作者 preprint、无生产部署（§X 自陈）；本卡只取"价簿版本化 + 残差四分"骨架，佣金档位语义（类目费率、月累计越档、坑位承诺）由母婴出海侧重写，结算侧只有净额时须先拆单。

## ② 母婴出海应用案例

### 场景1：佣金上调与月累计越档的当期定性

- **业务问题**：平台月中上调类目佣金（示例 v1→v2 各档 +1.0pp），月末账单比自算多出 728 元，说不清是涨价、越档还是算错。
- **预期产出**：归因行按写入版本计价、按结算版重述，把差额定性为费率漂移 728 元并出当期重述表，判定是否构成追溯调价。
- **三轨验证**：成本是费率表结构化与历史版本留存；合规上索赔依据是平台价格页快照；风险是档位规则读错导致误索赔。

### 场景2：坑位承诺闲置与隐性费用点名

- **业务问题**：海外仓坑位费全额扣款但只用了 85%，另有入库预约费、退货处理费在费用明细里出现而业务流水一行都没有。
- **预期产出**：池闲置 360 元进政策口径讨论（是否集中承担），未计量 388 元按费用类型点名进索赔清单。
- **三轨验证**：成本是账单行到业务对象的映射；合规上区分合同费与合同外费；风险是 V 阈值过严造成误停结算。

## ③ 代码模板

```python
# 机制来源 arXiv:2611.06989 §IV-C 版本化价格簿 / §VI 式1-2 有效费率与承诺摊销 / §VIII 式7 残差四分
CARDS = {"v1": {"mode": "cliff", "tiers": [(0, 2000, .075), (2000, 10 ** 9, .095)], "commit": (2400.0, 1200)},
         "v2": {"mode": "cliff", "tiers": [(0, 2000, .085), (2000, 10 ** 9, .105)], "commit": (2400.0, 1200)}}
SETTLED, CUTOFF = "v2", "2026-08-31T18:00"      # 结算侧真值价簿版本 / 期末 6 小时延后入账窗口
# 归因行写入即锁定当时价簿版本（rate_card_version），事后不追改；结算行末两笔归因侧一行都没有 → 未计量
ROWS = [{"cat": "formula", "qty": 2600, "price": 28.0, "ver": "v1", "ts": "2026-08-03"},
        {"cat": "diaper", "qty": 900, "price": 19.5, "ver": "v2", "ts": "2026-08-22"},
        {"cat": "food", "qty": 300, "price": 12.0, "ver": "v2", "ts": "2026-08-31T21:40"},
        {"cat": "slot-pool", "units": 1020, "ver": "v2", "ts": "2026-08-20"}]
BILL = [{"cat": "formula", "amount": 7644.0}, {"cat": "diaper", "amount": 1491.75},   # 金额均为示例口径
        {"cat": "slot-pool", "amount": 2400.0}, {"cat": None, "amount": 240.0}, {"cat": None, "amount": 148.0}]

def fee(row, card):
    if row.get("units"):                                # 承诺池按池自身计量摊销（式2），禁用原始销量替代
        return round(row["units"] * card["commit"][0] / card["commit"][1], 6)
    if card["mode"] == "cliff":                         # 越档跳升：全量适用最高档费率
        return round(row["qty"] * row["price"] * max(r for lo, hi, r in card["tiers"] if row["qty"] >= lo), 6)
    return round(sum((min(row["qty"], hi) - lo) * row["price"] * r                    # 累进：仅越档部分
                     for lo, hi, r in card["tiers"] if row["qty"] > lo), 6)

def reconcile(rows, bill, cards=CARDS, settled=SETTLED, cutoff=CUTOFF):
    """式7：Δ = Billed − Σĉ，V = Δ/Billed，残差四分为漂移/时点/池闲置/未计量。"""
    lock = {id(r): fee(r, cards[r["ver"]]) for r in rows}          # 归因侧：锁版价
    stat = {id(r): fee(r, cards[settled]) for r in rows}           # 重述侧：结算价簿
    pool = {r["cat"] for r in rows if r.get("units")}
    orphan = sorted(b["amount"] for b in bill if b["cat"] not in {r["cat"] for r in rows})
    comp = {"rate_drift": round(sum(stat.values()) - sum(lock.values()), 6),
            "timing": -round(sum(stat[id(r)] for r in rows if str(r["ts"]) >= cutoff), 6),
            "pool_idle": round(sum(b["amount"] for b in bill if b["cat"] in pool)
                               - sum(stat[id(r)] for r in rows if r.get("units")), 6),
            "unmetered": round(sum(orphan), 6)}
    billed, attr = round(sum(b["amount"] for b in bill), 6), round(sum(lock.values()), 6)
    return {"billed": billed, "attributed": attr, "delta": round(billed - attr, 6), "V": round((billed - attr) / billed, 6),
            "components": comp, "unmetered_lines": orphan}

def tier_register(rows, bill, cards=CARDS, settled=SETTLED, cutoff=CUTOFF, tol=0.01):
    """两侧校验：账单 ≠ 结算价簿重算即入差异台账；档位口径互换单独点名。"""
    card = cards[settled]
    alt = {**card, "mode": "progressive" if card["mode"] == "cliff" else "cliff"}
    live = [r for r in rows if not r.get("units") and str(r["ts"]) < cutoff]   # 池行与时点行另按各自分量处理
    out = []
    for cat in sorted({r["cat"] for r in live}):
        sub = [r for r in live if r["cat"] == cat]
        exp, got = round(sum(fee(r, card) for r in sub), 6), round(sum(b["amount"] for b in bill if b["cat"] == cat), 6)
        if abs(got - exp) > tol:
            swap = round(sum(fee(r, alt) for r in sub), 6)
            out.append({"cat": cat, "gap": round(got - exp, 6),
                        "kind": "tier_mode_swap" if abs(got - swap) <= tol else "amount_mismatch"})
    return out

def gate(v, theta):
    return "escalate_close" if v >= theta else "auto_close"

if __name__ == "__main__":
    rec = reconcile(ROWS, BILL)
    assert abs(rec["delta"] - sum(rec["components"].values())) < 0.01     # 四分闭合：删任一分量即不成立
    assert (rec["attributed"], rec["billed"], rec["delta"], round(rec["V"], 4)) == (10753.75, 11923.75, 1170.0, 0.0981)
    assert rec["components"] == {"rate_drift": 728.0, "timing": -306.0, "pool_idle": 360.0, "unmetered": 388.0}
    assert rec["unmetered_lines"] == [148.0, 240.0] and tier_register(ROWS, BILL) == []   # 干净账单零误报
    swap = [dict(b) for b in BILL]
    swap[0]["amount"] = 6524.0                                            # 奶粉改按累进口径开票
    assert tier_register(ROWS, swap) == [{"cat": "formula", "gap": -1120.0, "kind": "tier_mode_swap"}]
    plant = [dict(b) for b in BILL]
    plant[0]["amount"], plant[3]["amount"] = 7873.32, 540.0               # 植入 3% 单价多收 + 300 元影子扣费
    p = reconcile(ROWS, plant)
    assert p["components"]["unmetered"] == 688.0 and abs(p["delta"] - 1699.32) < 0.01
    assert tier_register(ROWS, plant) == [{"cat": "formula", "gap": 229.32, "kind": "amount_mismatch"}]
    assert gate(rec["V"], 0.05) == "escalate_close" and gate(rec["V"], 0.15) == "auto_close"
    print(f"V={rec['V']:.2%} Δ={rec['delta']} 四分={rec['components']} 点名={rec['unmetered_lines']} 台账={tier_register(ROWS, swap)} 植入={tier_register(ROWS, plant)}")
    print("[✓] 平台费率与佣金档位审计测试通过")
```

## ④ 技能关联

- **前置**：[[Skill-Platform-Commission-Fee-Tracker]] — 只做费率变更追踪，不做当期重述与残差定性，本卡补上对账闭环。
- **前置/可组合**：[[Skill-Three-Way-Invoice-Settlement-Matching]] 给出订单↔发票粒度，本卡在其上按价簿版本重算；[[Skill-Payment-Gateway-Fee-Leakage-Audit]] 的通道侧泄漏与本卡平台侧残差共用同一差异台账。
- **延伸**：[[Skill-Settlement-Reconciliation-Rule-Sink-Audit]] 把已确认的档位与豁免口径沉为可审计规则；[[Skill-Unit-Economics-Decomposition]]、[[Skill-FBA-Fee-Waterfall-Attribution]] 承接审计后的费用进订单级贡献。
- **能力供给**：[[Skill-Agent-Cost-Optimization-Budget-Control]] — 同一"版本化价簿 + 残差四分"骨架用于 Agent 调用成本侧。

## ⑤ 商业价值评估

- **ROI 预估（业务假设，非生产事实）**：示例口径未计量 388 元/月、V=9.81%（四分量见③）；若中型店铺月平台费用 8–30 万元，按 1%–4% 检出隐性费用与档位误用，量级 **0.8k–1.2 万元/月、年化 1 万–15 万元**，费率追溯调价一次性挽回按 0.5–3 个月费用增量计。论文侧 0.24pp 还原精度属合成仿真，只作机制可检出性参考；V 门控阈值 θ 与未计量豁免规则均为 BUSINESS_ASSUMPTION，需生产对账回执后才升级。
- **实施难度**：⭐⭐⭐☆☆；主要成本在把各平台费率页与结算报告结构化为版本化价簿并留痕，不在算法。
- **优先级**：⭐⭐⭐⭐☆；已有费用流水与账单明细即可接入，是 TP-01 关账与索赔的前置控制件（证据等级：实现 + 合成仿真，无同行评审、无真实平台部署）。
