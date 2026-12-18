---
title: Delivery Breach Claim Evidence Pack — 交期违约索赔取证包
doc_type: knowledge
module: 04-供应链
topic: delivery-breach-claim-evidence-pack
status: stable
created: 2026-12-18
updated: 2026-12-18
owner: self
source: arxiv:2110.01799
roadmap_phase: phase4
expert_seats:
  - AGT-015
  - AGT-014
---

# Skill Card: Delivery Breach Claim Evidence Pack — 交期违约索赔取证包

> **论文**：ContractNLI: A Dataset for Document-level Natural Language Inference for Contracts (Findings of EMNLP 2021)
> **arXiv**：2110.01799 | **桥梁**: 04-供应链 ↔ 21-合规决策 ↔ 23-运营财务 | **席位**: `AGT-015`, `AGT-014`
> **反直觉来源**：合同审查不是"有没有这条款"，而是"这条款对本笔违约判 E/C/N 中哪一类"。ContractNLI 上 Majority-vote 文档级准确率仅 .674，Span NLI BERTlarge 也只到 .875，且矛盾类 F1(C) 只有 .357——模型认得出"提到了"，却常判错"这一条到底支持还是反驳索赔"。
> **业务桥**：向供应商就交期违约索赔，靠的不是"预测会延误"，而是把合同条款与到货事实组装成一份可核查的取证包，逐要件判"支持/反驳/未提及"，缺证据的要件不能计入索赔。

---

## ① 算法原理

### 核心思想

关键实证锚点：ContractNLI 给定合同 + 固定假设集，判 ENTAILMENT/CONTRADICTION/NOTMENTIONED 并指出支撑 span。607 份 NDA（423/61/123 切分），17 条固定假设，文档均 43.7 段、77.8 span、2,254 token（86% 超 BERT 512 上下文）。Span NLI BERTlarge evidence mAP .922、P@R80 .793、NLI Acc .875；喂 oracle 证据 span 后矛盾类 F1(C) 从 .490 升到 .657，说明"证据定位准 = 判得准"。

迁移到交期索赔：把"索赔要件"当假设集（合同是否约定交期、实际是否构成违约、有无免责/宽限条款反证），把"合同条款 + 到货记录"当证据文档，逐要件判三态并回填可引用条款。NOTMENTIONED（未约定）必须区别于 CONTRADICTION（条款反证免责），否则会把"没这条"误判成"这条不支持"。

### 数学直觉

要件状态是三值判决 × 证据存在性的合取，而非单一布尔：
`supported = (verdict==E) ∧ (∃ span: score≥τ)`；`rejected = verdict==C`；其余 `unverified`。
`claim_ready = ∧(所有必备要件 supported)`。任一要件 unverified 或 rejected 都不计入索赔，证据 span 用多标签选择（≥τ 全部入包）而非预测首尾 token。

### 关键假设与迁移

- 假设集固定（17 条），业务侧须先把"交期违约索赔要件"写成可判定的闭集，不能每次现编。
- 异常否定（"除……外"式免责）最伤判决：ContractNLI 中带 local negation-by-exception 的样本加权准确率从 .84 掉到 .66、少数类 .77→.40，免责/宽限条款是本机制的高危区。
- 论文语料是 NDA，非采购/物流合同；卡片只迁移"假设=要件、判决+span=取证包"的判定机制，业务阈值 τ、金额、ROI 全为本项目假设，不是论文结论。

## ② 母婴出海应用案例

### 场景1：大促备货交期违约索赔取证

- **业务问题**：奶粉/纸尿裤大促备货，供应商 PO 承诺交期晚到，业务想索赔但合同免责条款、宽限窗口、到货签收记录散在多份文档，法务每次重读。
- **预期产出**：按"是否约定硬交期 / 到货是否超期 / 有无 force majeure 反证"三要件逐条判 E/C/N，回填条款 span 与签收记录，输出"可索赔要件清单 + 缺证据要件清单"的取证包。
- **三轨验证**：成本是把索赔要件闭集化一次到位；合规上每条结论都带可核查条款引用；风险是异常否定式免责条款误判（见①高危区），需人工复核 NOTMENTIONED 类。

### 场景2：跨境头程延误的拒赔抗辩取证

- **业务问题**：头程物流延误导致断货，供应商反称"延误由买方变更清关资料引起"，双方各指合同不同条款，责任判定悬空。
- **预期产出**：把每条反证假设单独判 E/C/N，区分"合同未约定（unverified）"与"合同明确免责（rejected）"，产出带条款引用的责任取证包，供商务谈判或仲裁取数。
- **三轨验证**：成本是证据 span 抽取代替全文人读；合规上责任链可追溯；风险是 NOTMENTIONED 与 CONTRADICTION 混判会把"没约定"错当"约定了免责"。

## ③ 代码模板

```python
E, C, N = "ENTAILMENT", "CONTRADICTION", "NOT_MENTIONED"

def select_evidence(spans, threshold):
    # Span NLI: 多标签选择，score>=threshold 的 span 全部入证据包
    return [sid for sid, sc in spans if sc >= threshold]

def judge(match):
    # 文档级三态判决：矛盾优先，其次蕴含，否则未提及
    if match["contradicts"]:
        return C
    if match["entails"]:
        return E
    return N

def element_status(verdict, spans):
    if verdict == C:
        return "rejected"                                   # 条款反证免责 -> 该要件不成立
    if verdict == E:
        return "supported" if len(spans) >= 1 else "unverified"  # E 无引用 span 不可核查
    return "unverified"                                     # NOTMENTIONED: 未约定 != 被反驳

def claim_pack(elements, threshold):
    pack = []
    for el in elements:
        verdict = judge(el["match"])
        # 论文：evidence span 仅在 E/C 时定义，N 不回填
        spans = select_evidence(el["spans"], threshold) if verdict in (E, C) else []
        pack.append({"id": el["id"], "verdict": verdict,
                     "evidence": spans, "status": element_status(verdict, spans)})
    ready = all(p["status"] == "supported" for p in pack)   # 索赔 = 必备要件合取
    return pack, ready

THRESH = 0.5
# 场景A：约定交期(边界span=0.5入包) + 超期(无span达阈) + 无免责反证(未提及)
A = [{"id": "deadline", "match": {"entails": True, "contradicts": False}, "spans": [("para3", 0.50)]},
     {"id": "breach",   "match": {"entails": True, "contradicts": False}, "spans": [("log7", 0.42)]},
     {"id": "no_excuse","match": {"entails": False, "contradicts": False}, "spans": [("para9", 0.80)]}]
pa, ready_a = claim_pack(A, THRESH)
assert pa[0]["status"] == "supported" and pa[0]["evidence"] == ["para3"]   # 咬 >= 边界
assert pa[1]["status"] == "unverified" and pa[1]["evidence"] == []         # 咬 E无证据分支
assert pa[2]["status"] == "unverified" and pa[2]["verdict"] == N           # 咬 N!=C 三态
assert pa[2]["evidence"] == []                                             # 咬 N不回填证据
assert ready_a is False                                                    # 咬合取(缺证据不计入)
# 场景B：条款明确免责(矛盾) -> rejected，且 C 回填证据 span
B = [{"id": "excuse", "match": {"entails": False, "contradicts": True}, "spans": [("para12", 0.77)]}]
pb, ready_b = claim_pack(B, THRESH)
assert pb[0]["status"] == "rejected" and pb[0]["evidence"] == ["para12"]   # 咬 C 分支
assert ready_b is False
# 场景C：两要件均 E 且有证据 -> 合取成立，索赔可提交
Ck = [{"id": "deadline", "match": {"entails": True, "contradicts": False}, "spans": [("p1", 0.9)]},
      {"id": "breach",   "match": {"entails": True, "contradicts": False}, "spans": [("p2", 0.6), ("p3", 0.55)]}]
pc, ready_c = claim_pack(Ck, THRESH)
assert ready_c is True and len(pc[1]["evidence"]) == 2                     # 咬多标签全选
print(f"claim_ready={ready_c} rejected={sum(p['status']=='rejected' for p in pb)} unverified_A={sum(p['status']=='unverified' for p in pa)}")
print("[✓] 交期违约索赔取证包自检通过")
```

## ④ 技能关联

- **上游协同**：[[Skill-Supplier-OTIF-Leadtime-Drift-Predictor]]（变点检测给出"交期恶化"事实，本卡把该事实升级为带条款引用的索赔取证包）
- **上游协同**：[[Skill-Natural-Language-Contract-Execution-Eval]]（谈判/履约理性评估判"该不该签/罚则是否生效"，本卡判"违约后能否索赔"）
- **延伸技能**：[[Skill-Financial-Evidence-Graph-Reconciliation-Trace]]（索赔金额进入应收/扣款后接证据链对账）
- **延伸技能**：[[Skill-Warehouse-Outbound-Fulfillment-SLA]]、[[Skill-Lead-Time-Distribution-Risk-GenQOT]]（交期提前期分布提供违约量化基线）

## ⑤ 商业价值评估

- **ROI 预估（业务假设，非生产事实）**：一次交期违约索赔若漏证据被拒赔，母婴大促备货断货的 GMV 损失常为单笔货值的数倍；本卡把"法务逐份读合同"压成"要件闭集 + 条款 span 回填"，单次取证人力假设从数十小时降至数小时，量级约 10× 缩短（区间 5×–20×，取决于合同数与要件数）。
- **实施难度**：⭐⭐⭐⭐☆；主要成本在把索赔要件写成固定闭集、异常否定式免责条款易误判需人工复核，算法本体（三态判决 + 多标签 span）成熟。
- **优先级**：⭐⭐⭐☆☆；涉及可回收资金与供应商责任的场景优先，但依赖 OTIF 漂移事实与合同条款库先就位。
