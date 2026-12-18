---
title: Related-Party Interest Declaration Registry — 关联方主数据与利益申报台账
doc_type: knowledge
module: 21-合规决策
topic: related-party-interest-declaration-registry
status: stable
created: 2026-12-18
updated: 2026-12-18
owner: self
source: arxiv:2611.27835
expert_seats: [MGT-001, MGT-003]
roadmap_phase: phase4
evidence_status: method_only_pending_fixture
---

# Skill Card: Related-Party Interest Declaration Registry — 关联方主数据与利益申报台账

> **论文**：Auditable Financial Knowledge Graphs: Schema-Driven Construction and Intrinsic Quality Evaluation（arXiv:2611.27835v1，published 2026-11-20，cs.AI+cs.CE；arxiv:comment 记 "The paper was accepted in ICAIF Conference 2026 and presented in Milan, Italy"，DOI 10.1145/3858063.3858826；BlackRock, Inc. 团队）
> **arXiv**：2611.27835 | **桥梁**：21-合规决策 ↔ 08-知识图谱 ↔ 23-运营财务 | **席位**：`MGT-001`, `MGT-003`（SKILL-MGT-001-04 / MGT-003-07 P0 槽，本轮只交方法半件）
> **反直觉来源**：主数据建得全不等于能用。同一套图 KG 质量 95%（阈值 92.75%）、实体消解 99%，下游 GraphRAG 只答对 123/150 = 82.00%；temporal consistency 实测 95% 恰踩阈值、零余量，权重只给 5%（Table 4）。更硬的一条：schema 合规与 provenance 完整是一票否决门禁，总分再高也不过（§6.3）。
> **业务桥**：母婴出海的关联方事故极少是"查不到关系"，多数是**错并与漏并**——两家同名不同主体的辅食原料厂被并成一节，真实回避关系被抹掉；同一厂商的法定全称、缩写、海外贸易名被拆成三节，它的实控人于是变成"独立第三方"。台账要交付的是带作用域、带期间、带申报人与复核人的关系主数据，供回避判定消费。卡内数字均出自该论文（§/式/表就地标注），阈值容差与 ROI 是业务假设。

## ① 算法原理

**实证锚点**：语料为 FinanceBench 10,231 问答-证据三元组 / 40 家美国上市公司 / 368 份披露，评测取其 150 例人工金标子集（§3.1 L187-192）。Table 4 实测：双硬门禁 schema 合规与 provenance 完整各 99%（阈值 ≥95.00%，L682-687），实体消解 ED 99%（权重 10%），加权 KG 质量 95%（阈值 92.75%），下游 GraphRAG 只 123/150 = 82.00%（Eq 12），27 例失败按五桶归因（图缺失/无证据/检索未命中/计算/答案生成，L708-713）。⇒ 内在质量分高≠回避判定可用；temporal consistency 恰踩阈值零余量、权重仅 5%（L738），本卡升为准入门禁。

**核心思想**：把关联方台账做成**可审计主数据**——节点身份键 κ(v)=⟨类型,作用域,规范名⟩（Eq 4 L283），主体类取 global scope、事项类取所属决策单元 scope；LLM 抽出的每条关系先当候选，"LLM outputs are never inserted directly"（§4 L243），过结构/语义/时序约束才入库；边去重签名 δ(e)=⟨u,r,v,m(e)⟩（Eq 5 L411）；每条观察挂八元组 provenance（源文档、页、窗口、证据片段、期间、抽取时间、置信度、运行号，L440）。

**四条可迁移机制**：
1. **作用域不对称**（§4.2 L284-288）：跨 issuer 保持 `distinct`，同 issuer 内别名才 `consolidate` → 同一实控人跨 BU 必须归一（否则穿透断裂），同名"采购返点政策"在两个 BU 是两个实体、不得合并。
2. **precision-first 级联**（§4.4 L392/L402）："A merge is permitted only when type, scope, and temporal context are compatible"，否则另建确定性标识 → 错并不如漏并：漏并可由 coreference 阶段安全补，错并不可逆。亲属/代持边只认强标识符（注册号、证件号），弱标识符只产候选不建边。
3. **矛盾申报并存**（L414 "Conflicting observations are preserved as reviewable records rather than discarded"、L449 "no value is silently overwritten"）：某人既是被审厂商的采购经办人又申报无关联，系统不判谁假、不删记录 → 删掉等于销毁审计线索。
4. **独立审计三重分离**（§6 L499/L510/L533）：构造 GPT-5.4 与裁判 GPT-5.5 分离、裁判盲评、完备性参考集由裁判**不看已建图**独立抽取（"prevents the graph from defining its own completeness criterion"）→ 台账的漏报率不能由台账自己定义；"证据不足"计为失败而非通过（L522），稀有高危类别全检（L537-539）。

**证据边界**：本卡只交付方法半件。D-60 §3 要求的原始证据与 Sage fixture 前置未解除——论文建的是美国上市公司财务披露 KG，**无回避动作、无申报表单、无交接记录**（这三段本卡自建），40 家发行人不覆盖境外厂商/代持/亲属穿透，Table 4 的 ≥92% 不可当跨域保证；卡内 `FUZZY_TH`、复核队列抽样量与 ROI 全为业务假设。本卡不表示 MGT-001/MGT-003 席位已胜任，也不表示 SKILL-MGT-001-04 / MGT-003-07 P0 缺口已闭合，不得以卡片数量占位。

**实测锚点**：上述 Table 4 各实测值均出自该论文（ICAIF 2026，DOI 10.1145/3858063.3858826），非本卡 fixture 复算值。

## ② 母婴出海应用案例

### 场景1：新厂商准入的关联方建图与错并拦截

- **业务问题**：采购提交东南亚辅食原料厂商 "Sunrise Foods Co Ltd"，台账里已存在其缩写与海外贸易名三个节点，于是该厂商实控人（本区采购经理配偶）被当成独立第三方放过；另一批同名不同主体的代工厂被相似度阈值错并，真实关联被抹掉。
- **预期产出**：按 κ 三元组键判定作用域兼容性，同主体别名并入、跨主体一律保持 distinct；亲属/代持候选只在强标识符一致时建边，其余只产候选不建边、进复核队列；台账同时输出错并/漏并双向名单与漏并记账，不得静默。
- **三轨验证**：成本是工商与合同资料的第二路径抽验；合规上把"没查到关联"与"查到但证据不足"分开记；风险是供应商量级到数千至上万时 precision-first 必然推高漏并，论文无此规模证据。

### 场景2：逐事项利益申报与回避交接的记录闭环

- **业务问题**：委员会审批某代运营合同时经办人填报"无关联关系"，三个月后工商穿透显示其为返佣受益人，系统直接把新值覆盖旧值；另一例引用已离职高管的历史关系做回避判定，同时把 schema 外的新边型当作自动判定依据。
- **预期产出**：事项 × 申报人 × 申报时点的三元记录，冲突申报并存为可复核项而非覆盖；关系按期间存储，过期即判 `expired` 不参与回避，未扩 schema 校验的边型一律落 `unknown_rel` 转人工；回避后补记替代决策人与签字权剥离。
- **三轨验证**：成本是申报表单与复核人字段（论文没有，本卡自建）；合规上矛盾申报留痕支撑事后追责；风险是漏报基准须由第二路径独立生成，台账不得自定完备标准。

## ③ 代码模板

```python
# 关联方台账：作用域身份键 + precision-first 合并 + 冲突申报并存 + 双硬门禁（arXiv:2611.27835 §4/§6）
EMBED_TH, FUZZY_TH = 0.88, 0.70                            # §4.1 L259 论文消解阈值
KQ_W = {"FA":.25,"SC":.15,"CP":.15,"ID":.15,"RQ":.15,"ED":.10,"TC":.05}   # Eq 11 L672
GATE, KQ_MIN, TC_MIN = 95.0, 92.75, 95.0                  # §6.3 双硬门禁同阈值 / Table 4 验收线
PROV = ("doc","page","evidence","period","run","conf","declarant","reviewer")  # L440 八元组 + 台账自建两项
CONTROL = {"PARENT_OF","HAS_SUBSIDIARY"}                  # Table 2 结构边：控制 ≠ 被控制，方向即语义
def norm(s): return "".join(str(s).lower().split())
def ident(n): return (n["type"], n["scope"], norm(n["name"]))   # Eq 4 κ=⟨类型,作用域,规范名⟩
def sim(a,b): return 1.0 if norm(a["name"])==norm(b["name"]) else b.get("emb",0.0)
def mergeable(a,b,s):
    # L402：类型+作用域兼容才谈相似度；亲属/代持只认强标识符——precision-first，默认不并
    if (a["type"],a["scope"])!=(b["type"],b["scope"]): return False
    if a.get("high_risk") or b.get("high_risk"): return bool(a.get("strong_id") and a.get("strong_id")==b.get("strong_id"))
    return s >= EMBED_TH
def resolve(ms):
    out=[]
    for m in ms:
        hit=next((n for n in out if mergeable(n["m"],m,sim(n["m"],m))),None)
        if hit: hit["alias"].append(norm(m["name"]))
        else: out.append({"m":m,"key":ident(m),"alias":[norm(m["name"])]})
    return out
def dup_keys(ns):                                          # 同 κ 未并＝漏并，必须记账而不是静默
    ks=[n["key"] for n in ns]; return sorted({k for k in set(ks) if ks.count(k)>1})
def hard_neg(ms):                                          # L606：最相似却未并的对＝最易错并，优先复核
    return [(norm(a["name"]),norm(b["name"])) for i,a in enumerate(ms) for b in ms[i+1:]
            if (a["type"],a["scope"])==(b["type"],b["scope"]) and FUZZY_TH <= sim(a,b) < EMBED_TH]
def declare(reg,item,rec):
    row=reg.setdefault(item,{"primary":None,"reviewable":[]}); cur=row["primary"]
    if cur is None or rec["conf"]>cur["conf"]:
        if cur: row["reviewable"].append(cur)              # L449 高置信转主观察，旧值不删、不静默覆盖
        row["primary"]=rec
    else: row["reviewable"].append(rec)                    # L414 冲突申报并存为可复核记录
    return row
def recusal(rel,period):
    if not rel["start"] <= period <= rel["end"]: return "expired"   # L432 关系是有效期事实，不是当前态
    if rel["type"] in CONTROL and rel["dir"]!="forward": return "no_recusal"
    return "recuse" if rel["type"] in CONTROL | {"KIN_OF","NOMINEE_OF"} else "unknown_rel"
def ed(tp,fp,fn): p,r = tp/(tp+fp), tp/(tp+fn); return 2*p*r/(p+r)  # Eq 9 fp=over-merge / fn=under-merge
def admission(rows,scores):                                # §6.3 双硬门禁一票否决，不参与加权
    sch = 100*sum(r["schema_ok"] for r in rows)/len(rows)
    prov = 100*sum(all(r["prov"].get(k) for k in PROV) for r in rows)/len(rows)
    if sch < GATE: return f"BLOCK:schema={sch:.1f}"
    if prov < GATE: return f"BLOCK:provenance={prov:.1f}"
    if scores["TC"] < TC_MIN: return "BLOCK:temporal"      # 本卡上调：TC 零余量，5% 权重升为准入门禁
    return "PRODUCTION_READY" if sum(KQ_W[k]*scores[k] for k in KQ_W) >= KQ_MIN else "BLOCK:kq"
M=[{"type":"Company","scope":"global","name":"Sunrise Foods Co Ltd"},
   {"type":"Company","scope":"global","name":"SUNRISE FOODS","emb":0.93},        # 同主体别名 → 并
   {"type":"Company","scope":"vendor-sea","name":"Sunrise Foods","emb":0.93},    # 异作用域 → 不并
   {"type":"Company","scope":"global","name":"Sunrise Food Trade","emb":0.75},   # 未达 0.88 → 只进复核
   {"type":"Person","scope":"global","name":"Chen Wei","high_risk":True,"emb":0.99},
   {"type":"Person","scope":"global","name":"Chen Wei","high_risk":True,"emb":0.99}]
N, L = resolve(M), {}
FULL={k:True for k in PROV}; GOOD=[{"schema_ok":True,"prov":FULL}]*3
PARTIAL=GOOD[:2]+[{"schema_ok":True,"prov":{**FULL,"run":None}}]                # 缺运行号
SCORES={"FA":97,"SC":96,"CP":92,"ID":93,"RQ":96,"ED":99,"TC":95}                # Table 4 实测
declare(L,"PO-114",{"who":"AGT-014","claim":"none","conf":0.60})
row=declare(L,"PO-114",{"who":"MGT-001","claim":"kin_of_vendor_owner","conf":0.92})
assert len(N)==5 and N[0]["alias"]==["sunrisefoodscoltd","sunrisefoods"]        # 同 issuer 别名并入
assert N[1]["key"]==("Company","vendor-sea","sunrisefoods") and dup_keys(N)==[("Person","global",norm(M[4]["name"]))]  # 跨主体 distinct、同名亲属挂账
assert hard_neg(M)==[("sunrisefoodscoltd","sunrisefoodtrade"),("sunrisefoods","sunrisefoodtrade")]
assert row["primary"]["claim"]=="kin_of_vendor_owner" and [v["claim"] for v in row["reviewable"]]==["none"]   # 矛盾申报不删
assert declare(L,"PO-114",{"who":"AGT-014","claim":"none","conf":0.50})["primary"]["conf"]==0.92              # 低置信覆不动
RELS=[{"type":"KIN_OF","dir":"forward","start":2025,"end":2026},{"type":"KIN_OF","dir":"forward","start":2023,"end":2024},
      {"type":"PARENT_OF","dir":"reverse","start":2025,"end":2026},{"type":"REF_BENEFIT","dir":"forward","start":2025,"end":2026}]
assert [recusal(r,2026) for r in RELS]==["recuse","expired","no_recusal","unknown_rel"]  # 时效/方向/未扩 schema 分流
assert round(sum(KQ_W[k]*SCORES[k] for k in KQ_W),2)==95.45 and admission(GOOD,SCORES)=="PRODUCTION_READY"
assert admission(PARTIAL,SCORES)=="BLOCK:provenance=66.7" and admission(GOOD,{**SCORES,"TC":94.9})=="BLOCK:temporal"  # 门禁先于总分
assert round(ed(49,1,0),4)==round(ed(49,0,1),4)==0.9899                         # 错并与漏并同罚
print(f"提及 {len(M)}→节点 {len(N)}，漏并记账 {len(dup_keys(N))} 键，复核队列 {len(hard_neg(M))} 对，准入 {admission(PARTIAL,SCORES)}")
print("[✓] 关联方主数据与利益申报台账自检通过")
```

## ④ 技能关联

- **上游/互补**：[[Skill-Entity-Resolution-KG-Dedup]]：通用消解给合并算法层，本卡补作用域切法与 precision-first 闸门（默认不并）。
- **下游消费**：[[Skill-Executive-Self-Dealing-Recusal-Screening]]：其 k≤3 跳遍历与回避后法定票数重算吃的正是本卡产出的可信关联边；本卡只建图，不给回避动作。
- **可组合**：[[Skill-Risk-Based-Internal-Audit-Sampling]]：把"稀有高危边型全检 + hard-negative 优先复核"落成抽样策略。
- **可组合**：[[Skill-Conflict-Of-Interest-Sampling-Audit]]：与台账共用同一份关联方主数据与独立漏报基准。
- **可组合**：[[Skill-Verifier-Judgment-Transport-Provenance-Gate]]：裁判独立性与"证据不足计失败"的通用门禁形态。
- **同批治理**：[[Skill-Management-Cadence-Governance-Registry]]：申报与回避交接挂在经营节拍的决策包上，互补不重复。

## ⑤ 商业价值评估

- **ROI 预估（业务假设，非生产事实）**：价值在挡掉错放而非新增收益——一次未识别的关联方采购（返佣受益人未被回避）按母婴单款 SKU 年度采购额与返佣率估算，损失以万元计（业务假设口径，无论文数据支撑）；错并/漏并复核成本为每主体数十对人工比对（业务假设；论文 10,231 三元组是语料级规模，不可直接套用）。
- **实施难度**：⭐⭐⭐⭐☆；主要成本在工商/合同/申报单第二路径接入与强标识符治理，不在 κ 键与消解逻辑本身。
- **优先级**：⭐⭐⭐⭐⭐；凡涉及资金承诺、供应商准入、质量放行的决策单元先建，纯信息申报后置。
- **证据边界（同 ①）**：本卡只交付方法半件，D-60 §3 原始证据与 Sage fixture 前置未解除，卡内阈值与 ROI 全为业务假设；本卡不表示 MGT-001/MGT-003 席位已胜任或 SKILL-MGT-001-04 / MGT-003-07 P0 缺口已闭合，不得以卡片数量占位。
