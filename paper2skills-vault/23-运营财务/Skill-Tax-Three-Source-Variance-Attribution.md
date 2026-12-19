---
title: Tax Three-Source Variance Attribution — 税务三源差异归因
doc_type: knowledge
module: 23-运营财务
topic: tax-three-source-variance-attribution
status: stable
created: 2026-12-18
updated: 2026-12-18
owner: self
source: arxiv:2606.15949
roadmap_phase: phase4
expert_seats:
  - AGT-042
  - AGT-040
---

# Skill Card: Tax Three-Source Variance Attribution — 税务三源差异归因

> **论文**：FinBalance: A Multi-Document Accounting Reconciliation Benchmark (2026)
> **arXiv**：2606.15949v1, cs.CL, 2026-06-14 | **桥梁**: 23-运营财务 ↔ 21-合规决策 | **画布机制**: `C-036 经营经济性评估 / 结算对账` | **席位**: `AGT-042`, `AGT-040`
> **反直觉来源**：自报对账数会骗人。FinBalance 六个 LLM 里四个有 26–41 pp 的「聚合缺口」：DeepSeek Chat 把分录喂回账簿重放得 0.473，自报报表只有 0.067（40.6 pp）；GPT-5 自洽（46.5% vs 46.3%）。说明「申报数＝账载数」这种表面一致根本不可信，必须独立重算第二个数才能测出差异。
> **业务桥**：母婴跨境店铺的 VAT/GST 申报数、ERP 账载数、平台结算单三个口径经常不齐；只有让其中至少两个可独立重放、且版本对齐，才能把差额定位到科目—期间—单据，而不是靠调平把窟窿抹平。

---

## ① 算法原理

### 核心思想

实证锚点：FinBalance 用 `BS_exact`（自报报表）与 `BS_recon`（把模型自己的分录喂进确定性账簿重放所得报表）双指标测一致性，二者之差即 aggregation gap；四个模型缺口 26–41 pp，DeepSeek 0.473 vs 0.067＝40.6 pp。52% 分录账号金额都对却引错单据，严格联合准确率从 57%（忽略引用）塌到 5%——**差异归因的瓶颈是证据绑定，不是算术**（§3 Metrics、§5、§6）。

迁移到税务三源（申报—账载—平台结算）：三源比较只在「科目表版本＋政策版本＋税率/汇率假设版本」三元组对齐时合法，否则差异归因结论无效（口径漂移 vs 业务差异不可分）。差异不靠「调平」处置，而是按 FinBalance 的「码表＋空分录」结构做「分类＋挂起」：能独立重放并绑定到单据的分歧编码，绑定不了的挂 NEED_EVIDENCE。

### 数学直觉

分解树节点＝（报表节, submitted, replayed, delta, code）。父节点是逐节 delta，叶节点是分录级 doc 引用。三数一致需三个源全部可独立重放且版本对齐，否则 status 强制 NEED_EVIDENCE——这是 STG-08 不可证三数一致的机制依据。检出（矛盾码）与调平互斥：论文里同一轮 ledger-feedback 修报表 −13～−52 pp 掉检出，故本卡禁止让模型看到 delta 后自行收敛申报数。

**实测锚点**（FinBalance 六个 LLM）：四个有 26–41 pp「聚合缺口」，如 DeepSeek Chat 重放 0.473、自报 0.067（差 40.6 pp）；GPT-5 则自洽（46.5% vs 46.3%）。

## ② 母婴出海应用案例

### 场景1：韩国站 VAT 申报数 vs ERP 账载数差额归因

- **业务问题**：季度 VAT 申报销售额与 ERP 收入账载差 3.4%，会计直接改账凑申报数。
- **预期产出**：版本对齐后逐节重放，输出 delta＋绑定单据的差额项；改账凑数处若无法独立重放即挂 NEED_EVIDENCE，不得调平。
- **三轨验证**：成本是三源口径版本表建设；合规上保留可审计分解树；风险是平台结算源明细缺失使第三数不可重算。

### 场景2：平台结算单与申报退税基数一致性门控

- **业务问题**：亚马逊/独立站结算回款与申报用的销售基数对不上，运营按结算数倒推申报数。
- **预期产出**：申报—账载—结算三源门控，结算源缺明细或版本不对齐时整树判 NEED_EVIDENCE，只放行可重放的两源差异分解。
- **三轨验证**：成本是结算单结构化；合规上避免倒推造数；风险是结算口径与账载口径不可比。

## ③ 代码模板

```python
# 三源口径版本对齐 + 账载独立重放 + 逐节 delta + 差异码归因（标准库最小模型）
SOURCES = {
  # 申报数含 refund 挂账项：账载侧既无重放金额也无单据 → 该节只能挂起，不能归因
  "declared": {"acct_ver":"coa-2026Q2","policy_ver":"vat-kr-v3","rate_ver":"fx-2026-06",
               "bs":{"rev":1000,"payable":200,"cash":500,"refund":300}},
  "book": {"acct_ver":"coa-2026Q2","policy_ver":"vat-kr-v3","rate_ver":"fx-2026-06",
           "opening":{"rev":0,"payable":0,"cash":0},
           "entries":[{"sec":"rev","amt":1000,"doc":"D1"},{"sec":"cash","amt":520,"doc":"D2"},
                      {"sec":"payable","amt":200,"doc":"D1"}]},
  # 平台结算源无独立重算明细 → 三数一致不可证
  "settle": {"acct_ver":"settle-v2","policy_ver":"settle-v2","rate_ver":"fx-2026-06","bs":None},
}

def aligned(a, b):  # 科目表+政策+税率/汇率假设版本三元组全对齐，两数比较才合法
    return (a["acct_ver"] == b["acct_ver"] and a["policy_ver"] == b["policy_ver"]
            and a["rate_ver"] == b["rate_ver"])

def replay_book(src):  # 无期初或无分录 → 不可重放，返回 None
    if src.get("entries") is None or src.get("opening") is None:
        return None
    out = dict(src["opening"])
    for e in src["entries"]:
        out[e["sec"]] = out.get(e["sec"], 0) + e["amt"]
    return out

def attr(delta, has_doc):  # 归因到码需单据绑定，否则挂 NEED_EVIDENCE
    if delta == 0:
        return "consistent"
    return "replay_divergence" if has_doc else "NEED_EVIDENCE"

def reconcile():
    decl, book, settle = SOURCES["declared"], SOURCES["book"], SOURCES["settle"]
    if not aligned(decl, book):
        return {"status":"NEED_EVIDENCE","reason":"caliber_version_misaligned","tree":{}}
    replayed = replay_book(book)
    if replayed is None:
        return {"status":"NEED_EVIDENCE","reason":"book_not_replayable","tree":{}}
    tree = {}
    for sec in decl["bs"]:
        delta = replayed.get(sec, 0) - decl["bs"][sec]
        has_doc = any(e["sec"] == sec and e.get("doc") for e in book["entries"])
        tree[sec] = {"delta":delta,"code":attr(delta, has_doc)}
    # 结算源必须独立可重算且版本对齐，否则三数一致不可证（即便申报==账载）
    if settle.get("bs") is None or not aligned(decl, settle):
        return {"status":"NEED_EVIDENCE","reason":"third_source_not_independently_replayable","tree":tree}
    return {"status":"OK","reason":"","tree":tree}

r = reconcile()
assert r["tree"]["cash"]["delta"] == 20 and r["tree"]["cash"]["code"] == "replay_divergence"
assert r["tree"]["rev"]["delta"] == 0 and r["tree"]["rev"]["code"] == "consistent"
assert r["tree"]["refund"]["delta"] == -300 and r["tree"]["refund"]["code"] == "NEED_EVIDENCE"
assert r["status"] == "NEED_EVIDENCE" and r["reason"] == "third_source_not_independently_replayable"
# 结算源版本对齐但没有可重算明细 → 三数一致仍不可证
SOURCES["settle"].update({"acct_ver":"coa-2026Q2","policy_ver":"vat-kr-v3"})
assert reconcile()["reason"] == "third_source_not_independently_replayable"
# 结算源补上明细、税率/汇率假设版本却不对齐 → 依旧不可证
SOURCES["settle"]["bs"] = {"rev":1000,"payable":200,"cash":500,"refund":300}
SOURCES["settle"]["rate_ver"] = "fx-2026-07"
assert reconcile()["reason"] == "third_source_not_independently_replayable"
SOURCES["book"]["policy_ver"] = "vat-kr-v9"; assert reconcile()["reason"] == "caliber_version_misaligned"
SOURCES["book"]["policy_ver"] = "vat-kr-v3"
SOURCES["declared"]["rate_ver"] = "fx-2026-07"; assert reconcile()["reason"] == "caliber_version_misaligned"
SOURCES["declared"]["rate_ver"] = "fx-2026-06"
SOURCES["book"]["entries"] = []; SOURCES["book"]["opening"] = None
assert reconcile()["reason"] == "book_not_replayable"
print(f"status={r['status']} cash_delta={r['tree']['cash']['delta']} refund_code={r['tree']['refund']['code']} rev_code={r['tree']['rev']['code']}")
print("[✓] 税务三源差异归因测试通过")
```

## ④ 技能关联

- **前置**：[[Skill-Three-Way-Invoice-Settlement-Matching]] 三单/结算匹配，本卡供其差异分解树与挂起码。
- **前置**：[[Skill-Tax-Nexus-Filing-Authority-Gate]] 申报主体资格门控，决定哪套申报口径参与比较。
- **可组合**：[[Skill-VAT-GST-Compliance-Automation]] 21-合规决策侧的 VAT/GST 申报口径，供本卡取申报数与税率/汇率假设版本。
- **可组合**：[[Skill-Financial-Evidence-Graph-Reconciliation-Trace]] 证据链回溯，为 delta 叶节点补 doc 绑定。
- **可组合**：[[Skill-Settlement-Reconciliation-Rule-Sink-Audit]] 差异规则下沉审定，消费本卡的差异码。
- **延伸**：[[Skill-LLM-Financial-Anomaly-Root-Cause-Analysis]] 把可重放 delta 喂给异常归因；[[Skill-Tax-Evasion-Risk-Signal-Monitor]] 消费 NEED_EVIDENCE 挂起项做阈值预警。

## ⑤ 商业价值评估

- **ROI 预估（业务假设，非生产事实）**：母婴 2 场景（业务假设）；避免一次「改账凑申报数」或「倒推造数」即覆盖版本表接入成本，量级区间 ¥5k–¥30k/季/主体（假设）。论文 `BS_exact` 46%、缺口 26–41 pp、反馈 +30～33 pp 只作机制量级参考，**不得折算为对账工时节省或税务风险下降**。
- **实施难度**：⭐⭐⭐⭐☆；主要成本在三源口径版本化与结算源可重放接入，不在分解算法。
- **优先级**：⭐⭐⭐⭐☆；涉及申报口径、退税基数、资金入账的场景优先，但本卡结论止于「差异可测/可分解/可分类」，三数一致不可证，STG-08 维持 NEED_EVIDENCE。
