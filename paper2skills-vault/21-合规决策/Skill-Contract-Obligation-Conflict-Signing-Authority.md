---
title: Contract Obligation Conflict & Signing Authority — 合同义务冲突与签署权校验
doc_type: knowledge
module: 21-合规决策
topic: contract-obligation-conflict-signing-authority
status: stable
created: 2026-12-18
updated: 2026-12-18
owner: self
source: arxiv:2103.06268
roadmap_phase: phase4
expert_seats:
  - AGT-043
  - AGT-025
  - AGT-015
---

# Skill Card: Contract Obligation Conflict & Signing Authority — 合同义务冲突与签署权校验

> **论文**：CUAD: An Expert-Annotated NLP Dataset for Legal Contract Review (NeurIPS 2021)
> **arXiv**：2103.06268 | **桥梁**: 21-合规决策 ↔ 16-智能体工程 ↔ 22-数据采集工程 ↔ 24-标签工程 | **画布机制**: `C-029 供给与交付准备 / 合同约束校验` | **席位**: `AGT-043`(法务与知识产权), `AGT-025`(零售渠道与B2B拓展), `AGT-015`(采购与合同履约)
> **反直觉来源**：合同审查的瓶颈不是"读得慢"，而是跨合同对齐缺失：CUAD 上最强模型 DeBERTa-xlarge 在 90% 召回档精度只有 17.8%，即每 1 条相关约夹带 4.6 条无关；论文 §4.1 的"每 1 条相关夹带约 2 条无关"属约 30% 精度档（80% 召回档量级），不能与 17.8% 混读（§4.2 表 2、§4.1 Metrics、图 3）。所以条款抽取只能当候选集，不能直接进签署台账。
> **业务桥**：母婴出海的一个 SKU 同时压着采购、代工、仓储、经销、代运营多份合同；单份合同看没问题，跨合同的独家义务、管辖法、自动续约与签署权限会互相打架，一旦漏检就是窜货、违约或合同无效。

---

## ① 算法原理

### 核心思想

CUAD（arXiv:2103.06268）把合同审查定义为 41 类关键条款的 span 抽取，数据集 510 份合同 / 13,101 条专家标注条款，标签分三组：General information（party names、dates、governing laws、renewal terms）、Restrictive covenants（限制运营能力）、Revenue risks（额外成本或补救义务，§3）。每条标注以起止 token 定位，命中判定用 Jaccard 相似度且阈值 J≥0.5（§4.1）。关键实证：DeBERTa-xlarge 的 AUPR 47.8、Precision@80%Recall 44.0、Precision@90%Recall 17.8；BERT-base 为 32.4/8.2/0.0（§4.2 表 2）。这意味着抽取精度极低——P@90 档下每 1 条相关约夹带 4.6 条无关（论文 §4.1 的 2:1 属约 30% 精度档，非本档）。本卡不自造条款识别器，而是把 CUAD 标签当固定 schema，把抽取结果当候选集，做三件论文没做的事：**跨合同义务冲突检测**与**签署权台账**，并把 P@90=17.8% 当成强制人工复核门。

### 数学直觉

把每份合同的抽取结果归一为三元组 `义务-主体-时限 = (label, party, {effective/expiry/renewal})`。冲突是跨合同谓词：`excl_conflict = ∃ 两份合同同 (sku,territory) 且 scope∈{exclusive,non-exclusive}`；`law_conflict = |{law : 同一 party 的 Governing Law}|>1`；签署越权 = `authority ∉ SIGNING_LEDGER`。任务通过率不是单卡正确率，而是"抽取候选 ∩ 人工复核通过 ∩ 签署权命中"的合取——任一环缺失即不可签署。

### 关键假设与迁移

- CUAD 只给标签与 span，不给跨合同冲突判定、不给签署权台账、不给结构化三元组——这三层必须自建（§3 未覆盖）。
- 抽取精度低（P@90=17.8%）→ 自动结果一律走人工复核门，禁直接落台账。
- 数据量降一个数量级性能骤降（§5），新领域复用 41 标签不能只搬 prompt，须带标注规模与档位证据；标签口径源自英文合同，母婴中文/双语合同需先做 label 对齐再套用。

## ② 母婴出海应用案例

### 场景1：跨合同独家与管辖法冲突扫描

- **业务问题**：同一款 1 段奶粉的代工合同给了 A 厂独家、分销合同又允许 B 经销非独家；工厂主体一份 Governing Law 写 Delaware、一份写 Singapore，纠纷时适用法打架。
- **预期产出**：把采购、代工、仓储三份合同抽取的义务-主体-时限三元组做跨合同对齐，产出带冲突标记的供应商交付前提清单，作为能否准入与签约的依据；管辖法不一致的主体单独列出交法务裁定。
- **三轨验证**：成本是一份合同批量抽取替代逐份人工读（CUAD 原集 9,283 页、每页复核≥4 次、$500/小时，人工审阅成本量级约 $2M）；合规上锁定独家/适用法冲突；风险是 P@90 精度低，漏标或错标条款需人工复核兜底。

### 场景2：签署权台账与越权拦截

- **业务问题**：代运营续约条款由一名 Manager 签署，但其岗位不在授权签署台账内；经销合同的 Anti-Assignment 需 GC 同意却由商务代签。
- **预期产出**：对每条带签署岗位的义务条款比对 SIGNING_LEDGER，输出越权风险清单与"可签/需升级"结论，作为合同放行的前置门。
- **三轨验证**：成本是台账结构化；合规上避免越权签署导致合同无效；风险是台账未随组织变动更新需版本化。

## ③ 代码模板

```python
from collections import defaultdict

# 冻结口径：CUAD 41-label 条款 taxonomy（arXiv:2103.06268 §3）；
# 抽取按 Jaccard>=0.5 计为命中，DeBERTa-xlarge P@90Recall=17.8%（§4.2 表2）→ 候选集需人工复核。
CLAUSES = [
    {"cid": "S-工厂A", "label": "Exclusivity", "party": "工厂A", "sku": "formula1", "territory": "US", "scope": "exclusive"},
    {"cid": "S-分销B", "label": "Exclusivity", "party": "分销B", "sku": "formula1", "territory": "US", "scope": "non-exclusive"},  # 与 S-工厂A 冲突
    {"cid": "S-物流C", "label": "Exclusivity", "party": "物流C", "sku": "stroller", "territory": "EU", "scope": "exclusive"},      # 独此一家，无冲突
    {"cid": "S-采购A", "label": "Governing Law", "party": "工厂A", "law": "Delaware"},
    {"cid": "S-代工A", "label": "Governing Law", "party": "工厂A", "law": "Singapore"},  # 同一主体跨合同管辖法不一致
    {"cid": "S-仓储D", "label": "Governing Law", "party": "仓储D", "law": "Singapore"},
    {"cid": "S-代运营E", "label": "Renewal Term", "party": "代运营E", "authority": "Manager"},
    {"cid": "S-经销F", "label": "Anti-Assignment", "party": "经销F", "authority": "GC"},
]
SIGNING_LEDGER = {"GC", "CEO", "CFO", "COO"}  # 授权签署岗位台账

def exclusivity_conflicts(clauses):
    """跨合同独家冲突：同一 (sku,territory) 同时出现 exclusive 与 non-exclusive 义务。"""
    groups = defaultdict(list)
    for c in clauses:
        if c["label"] == "Exclusivity":
            groups[(c["sku"], c["territory"])].append(c)
    out = []
    for key, items in groups.items():
        scopes = {it["scope"] for it in items}
        if "exclusive" in scopes and "non-exclusive" in scopes:
            out.append(("exclusivity_conflict", key, sorted(it["cid"] for it in items)))
    return out

def governing_law_conflicts(clauses):
    """同一主体的跨合同管辖法不一致（单合同已有一张卡，本卡收窄为跨合同）。"""
    laws = defaultdict(set)
    for c in clauses:
        if c["label"] == "Governing Law":
            laws[c["party"]].add(c["law"])
    return [("governing_law_mismatch", p, sorted(ls)) for p, ls in laws.items() if len(ls) > 1]

def signing_authority_flags(clauses, ledger):
    """签署权校验：义务条款声明的签署岗位不在台账内 → 越权风险。"""
    flags = []
    for c in clauses:
        who = c.get("authority")
        if who is not None and who not in ledger:
            flags.append(("unauthorized_signer", c["cid"], who))
    return flags

def review_gate(n_candidates, p90=0.178):
    """P@90Recall=17.8% → 自动抽取候选不可直接入台账，全部走人工复核；0 候选才免复核。"""
    if n_candidates == 0:
        return "empty"
    return "human_review_required" if p90 < 0.5 else "auto_commit"

exc = exclusivity_conflicts(CLAUSES)
law = governing_law_conflicts(CLAUSES)
sig = signing_authority_flags(CLAUSES, SIGNING_LEDGER)
# 分支1 咬合：删掉 exclusive/non-exclusive 合取或放宽分组键，exc 结构即变
assert exc == [("exclusivity_conflict", ("formula1", "US"), ["S-分销B", "S-工厂A"])], exc
# 分支2 咬合：删掉 len(ls)>1 或合并 party 键，law 集合即变
assert law == [("governing_law_mismatch", "工厂A", ["Delaware", "Singapore"])], law
# 分支3 咬合：删掉 who not in ledger 判定或清空台账，sig 即变
assert sig == [("unauthorized_signer", "S-代运营E", "Manager")], sig
# 分支4 咬合：把 P@90 阈值或 0 候选分支写反，两个 review_gate 断言即失败
assert review_gate(len(exc) + len(law) + len(sig)) == "human_review_required"
assert review_gate(0) == "empty"
assert review_gate(3, p90=0.9) == "auto_commit"
n = len(exc) + len(law) + len(sig)
print(f"conflicts: exclusivity={len(exc)} governing_law={len(law)} signing_authority={len(sig)} total={n} gate={review_gate(n)}")
print("[✓] 合同义务冲突与签署权校验测试通过")
```

## ④ 技能关联

- **前置/同族**：[[Skill-LLM-Contract-Compliance-Review]] 处理单份合同的管辖/合规条款；本卡收窄为跨合同义务冲突与签署权，二者共用 CUAD 41-label schema。
- **上游输入**：[[Skill-Document-Intelligence-Parsing]] 提供合同文本→条款 span 的抽取，是三元组对齐的前置。
- **可组合**：[[Skill-Contact-vs-Commitment-Authority-Split]] 提供"接洽人 vs 承诺人"权限切分，喂给签署权台账的 SIGNING_LEDGER 判定，并接入 [[Skill-Cross-Domain-Approval-Authority-Workflow]] 的跨域审批工作流。

## ⑤ 商业价值评估

- **ROI 预估（业务假设，非生产事实）**：母婴一个 SKU 常压 4–8 份合同，人工跨合同比对义务冲突约需 2–6 人时/单，漏检一次独家冲突或管辖法不一致的窜货/违约处置成本量级在数万元，越权签署导致合同无效则是全额货款与交期风险；批量抽取+冲突扫描把逐份阅读降为候选集复核，按 20–100 份合同/月测算可省 60%–80% 审阅工时（量级区间，随合同数与条款复杂度浮动）。
- **实施难度**：⭐⭐⭐⭐☆；主要成本在 label→三元组的对齐、多合同主键（sku/party/territory）打通与签署台账维护，不在冲突规则本身。
- **优先级**：⭐⭐⭐⭐⭐；凡涉及资金占用、渠道独家或自动续约的合同放行场景优先。
