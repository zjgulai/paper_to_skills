---
title: Retailer Onboarding Automation — 零售商入驻自动化
doc_type: knowledge
module: 04-供应链
topic: retailer-onboarding-automation
status: stable
created: 2026-12-18
updated: 2026-12-18
owner: self
source: arxiv:2609.25474
roadmap_phase: phase4
expert_seats:
  - AGT-025
---

# Skill Card: Retailer Onboarding Automation — 零售商入驻自动化

> **论文**：Spectra: A Rules-Driven LLM Pipeline for Automated KYC Document Processing (2026, Royal Bank of Canada, RBC Amplify)
> **arXiv**：2609.25474 | **域**：04-供应链 | **画布机制**：CO-08 企业客户批发分销报价到订单 | **席位**：AGT-025
> **反直觉来源**：入驻慢的根因不是审核慢，而是四方串行交接；把流程并为 Gathering/Approval 两方 + 政策入库 + 六段隔离流水线后，真实文档分类 100%、合成文档抽取 89.4%，人工复核项 206→8（−96%）。
> **业务桥**：论文来自资本市场 KYC，不含 EDI/供应商门户报文对接；本卡只迁移「政策即库 + 六段隔离 + 置信度例外人审」机制，不把 EDI 归因给论文。

---

## ① 算法原理

### 核心思想

政策进可查询 DB（jurisdiction × entity_type × product_type），清单与 schema 生成零 LLM；六段隔离可审计。实证锚点：真实 21 篇/9 类分类 100%、macro F1 1.00、均置信 99.3%、11.6 秒/篇；合成 15 篇/141 字段抽取精确匹配 89.4%、F1 90.5%、11.0 秒/篇；复核项 206→8（−96%）。败象：Type A 决议 50%，powers_to_bind 0%，抽取均置信 43.3% 与 F1 90.5% 背离——置信度不能当准确率。

### 数学直觉

`required = DB.query(jurisdiction, entity_type, product_type)` 是确定性查询；`schema = must_contain ∪ doc_data_requirements` 也是确定性查询。只有分类、抽取、校验、注入检测四步走 LLM，且各段输入输出隔离，错误可定位到政策条款。复核队列 = `{字段 | confidence < 1.0}`，不是全量复核。

### 关键假设与迁移

- 政策必须结构化进库；400 页政策喂单 prompt 会超上下文、错误不可定位、重试要整链重跑。
- 置信度阈值驱动例外人审，审批权仍归人（四眼原则）；论文未测 OCR 噪声，扫描件需另测。
- 分类集仅 21 篇真实文档、抽取集 15 篇合成文档；无公开代码，数值不可外推为生产承诺。
- 迁移到零售商入驻须自建供应商门户/EDI 对接层；论文不含该能力。

## ② 母婴出海应用案例

### 场景1：跨境零售商入驻资料预筛

- **业务问题**：新零售商提交营业执照、授权书、税务表等 20+ 份异构文档，人工按 50+ 类型分类并逐字段摘录，串行交接拖成数周。
- **预期产出**：按目的国/实体类型/经营品类查询准入清单，六段流水线输出文档类型、字段值、证据页码、政策条款引用与复核队列，AGT-025 只看置信不足或校验失败的例外项。
- **三轨验证**：成本是政策入库与 6 段服务化；合规上每个字段可回溯政策条款与原文证据；风险是论文分类样本仅 21 篇真实文档、未测 OCR 噪声，扫描件须单独抽样。

### 场景2：分销商准入变更的例外复核

- **业务问题**：零售商新增品类或变更主体后，哪些资料要补、哪些豁免触发，靠人翻政策文本易漏判。
- **预期产出**：`exemptions` 表按触发字段决定加减要求，状态机 draft→pending_approval→in_review→approved/returned 留痕，输出补充清单与退回原因；AGT-025 只处理被标记的例外项。
- **三轨验证**：成本是豁免规则维护；合规上审批权保留在两方团队、全程可审计；风险是论文失败案例显示嵌套字段与受控词表缺失会造成 0%/33% 字段错误，需先做 schema 约束。

## ③ 代码模板

```python
# 政策即库 + 六段隔离的最小可执行骨架（标准库；非论文官方实现）
DOCS = {
    "business_license": {"must": ["entity_legal_name", "registration_number"]},
    "tax_certificate": {"must": ["tax_id"]},
}
RULES = {
    ("EU", "distributor", "baby_food"): ["business_license", "tax_certificate"],
    ("EU", "distributor", "diapers"): ["business_license"],
}
EXEMPT = {("tax_id", "EU"): "remove:tax_certificate"}

def checklist(jurisdiction, entity_type, product_type):
    return list(RULES[(jurisdiction, entity_type, product_type)])

def schema_for(doc_type, requirement):
    extra = ["tax_id"] if requirement == "tax_certificate" else []
    return list(dict.fromkeys(DOCS[doc_type]["must"] + extra))

def validate(fields, jurisdiction):
    # 方向语义：豁免只减要求，不新增字段
    out = dict(fields)
    if out.get("tax_id") and EXEMPT.get(("tax_id", jurisdiction)) == "remove:tax_certificate":
        out["exempted"] = "tax_certificate"
    return out

def review_queue(fields, confidence):
    return [k for k in fields if confidence.get(k, 0.0) < 1.0]

# 分支可达性 + 方向语义实测（不引入第三方依赖）
STATES = {"draft", "pending_approval", "in_review", "approved", "returned"}
def transition(state, action):
    if state == "draft" and action == "submit": return "pending_approval"
    if state == "pending_approval" and action == "claim": return "in_review"
    if state == "in_review" and action == "approve": return "approved"
    if state == "in_review" and action == "return": return "returned"
    return state

c1 = checklist("EU", "distributor", "baby_food")
c2 = checklist("EU", "distributor", "diapers")
s1 = schema_for("business_license", "business_license")
s2 = schema_for("business_license", "tax_certificate")  # 同文档不同要求 → 不同 schema
t = transition("draft", "submit"); t = transition(t, "claim"); t = transition(t, "approve")
r = transition(transition(transition("draft", "submit"), "claim"), "return")
q = review_queue({"entity_legal_name": "L", "registration_number": "R"},
                 {"entity_legal_name": 1.0, "registration_number": 0.95})
e = validate({"tax_id": "DE123"}, "EU")
assert len(c1) == 2 and c2 == ["business_license"]                 # 清单随品类收缩，方向正确
assert s1 == ["entity_legal_name", "registration_number"]
assert s2 == ["entity_legal_name", "registration_number", "tax_id"]  # 复用文档、schema 按要求扩张
assert t == "approved" and r == "returned" and len(STATES) == 5   #  approve / return 两分支都可达
assert q == ["registration_number"]                                 # 仅置信不足进人审，100% 自动过
assert e["exempted"] == "tax_certificate"                          # 豁免方向 = 减要求，不是加
assert transition("approved", "claim") == "approved"               # 非法跃迁保持原态
print(f"checklist={len(c1)}/{len(c2)} queue={q} state={t}/{r} exempt={e['exempted']}")
print("[✓] 零售商入驻自动化骨架测试通过")
```

## ④ 技能关联

- **前置/可组合**：[[Skill-Supplier-Qualification-Onboarding-KPI]]：入驻自动化的前置资质门槛与 KPI 定义。
- **前置/可组合**：[[Skill-Category-Compliance-Prescan]]：准入清单的上游品类合规预扫。
- **前置/可组合**：[[Skill-GCC-CPC-Document-Validator]]：证书类文档校验的同构机制，可复用字段证据与条款引用。
- **延伸技能**：[[Skill-Cross-Border-Storefront-Compliance-Readiness]]：入驻通过后的店铺上架合规衔接；[[Skill-Agent-Tool-Scope-Policy-Decision-Gate]]：六段流水线的工具权限边界。

## ⑤ 商业价值评估

- **ROI 预估（业务假设，非生产事实）**：论文受控用例复核项 206→8（−96%）为机制上限，不是母婴业务回执；按每个零售商 20+ 文档估算，人审工时下降量级约 50%–90%，须以自有样本复测。接入成本主要是政策入库与 EDI/门户对接，非模型本身。
- **实施难度**：⭐⭐⭐⭐☆；政策结构化、文档证据回溯与供应商门户/EDI 对接是主要工作量。
- **优先级**：⭐⭐⭐⭐☆；AGT-025 席位在 B2B 报价侧已有卡，入驻流程侧为空白，优先补流程机制卡。
