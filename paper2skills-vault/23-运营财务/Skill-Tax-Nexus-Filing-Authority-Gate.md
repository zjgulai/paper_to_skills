---
title: Tax Nexus Filing Authority Gate — 税务申报主体资格门
doc_type: knowledge
module: 23-运营财务
topic: tax-nexus-filing-authority-gate
status: stable
created: 2026-12-17
updated: 2026-12-17
owner: self
source: arxiv:2609.37819
expert_seats:
  - AGT-042
  - AGT-040
roadmap_phase: phase4
---

# Skill Card: Tax Nexus Filing Authority Gate — 税务申报主体资格门

> **论文**：Making Duplicate Reimbursement Unrepresentable: A Verified Ethereum E-Invoice System for Humans and AI Agents (arXiv:2609.37819v1, cs.CR/cs.AI/cs.CE, Jia Cai, George Mason University, 2026-09-29；API 元数据无 journal-ref/comment/DOI，未见录用信息)
> **席位**：`AGT-042`（间接税申报与法定合规）、`AGT-040`（申报台账与签署权） | **画布**：`TP-04 间接税电子发票申报与法定合规`
> **反直觉来源**：卡内数字均出自该论文。§IX-B 全部 23 例测试通过给出的不是"违规申报能被告警"，而是**未注册账号连申报对象都没有**——"an unregistered account cannot apply, mint, issue, or receive; a non-seller cannot declare or red-flush"（§IX-B）。门建在结构上，就无需事后追违规。
> **业务桥**：母婴出海在欧洲/美国/东南亚多店铺多主体经营，真正的事故不是算错税额，而是拿没有注册号的主体去提交申报、或由无签署权的代理方签字。本卡把"谁有权在这个法域申报这个动作"做成动作端硬门，与 [[Skill-Tax-Evasion-Risk-Signal-Monitor]] 的阈值预警分层互补：那张卡告诉你快要越线，这张卡让越线动作构造不出来。

---

## ① 算法原理

### 核心思想

实证锚点：卡内数字均出自该论文。§VIII 实现为单一 Solidity 0.8.24 合约 487 行配 23 例 Hardhat 套件；§VII-A 用 SMTChecker 的 CHC 引擎在所有可达交易序列上归纳证明，输出 "CHC: 5 verification condition(s) proved safe"，并以放松 guard 即产生反例 trace 作为非空洞性检查。

三段构造：**准入即对象**（§V-A 税局是 "the sole authority that admits enterprises and creates blank invoices"，未取得资格就不存在可申报项）；**规则收敛在单一可版本化执行体**（§V-C "All lifecycle rules reside in a single smart contract"，本卡以整版发布/整版回滚的规则表承接，签署权随票面归属绑定）；**不可表示优于检测**（§VII 门禁验收标准是构造不出违规动作）。放行是合取而非加权和，任一维缺失即拒并返回原因码。

### 关键假设与迁移

- 论文只建模单一 VAT 法域的发票生命周期；OECD VAT/GST、EU OSS/IOSS、US Wayfair economic nexus 的法域图谱与资格台账字段是**本卡自建层，非论文内容**。
- 代理侧安全包络迁移自 §X-A "the reasoner proposes, the policy filters, and the contract enforces" 与 §X-B：策略层被换成全部批准后，重复报销仍 "rejected by the contract itself"。故 AGT-042/AGT-040 席位上代理提示词不构成安全边界，资格门必须落在动作端。
- §IX-C/§IX-D 的 gas（issueInvoice 646,773、declareTax 32,716、部署 3,861,367）与吞吐（单节点 100 笔并发 0.73 s、约 137 invoices/s、p95 ≤ 8.2 ms）均为开发链单机测量，只作量级参考，不折算业务成本。
- 论文不保证交易真实性（§XI），虚构交易仍由风险信号卡覆盖。

## ② 母婴出海应用案例

### 场景1：多店铺欧洲 OSS/IOSS 申报前主体门控

- **业务问题**：德国、法国、荷兰三国店铺各自销售额触发注册义务，运营用同一个中国主体号段提交 VAT 申报，或 OSS 号还没下发就先按月申报，事后靠滞纳金发现。
- **预期产出**：申报动作前查资格台账，输出 (主体, 法域, 动作, 签署人) 四元一致性判定与原因码；无登记记录直接拒绝并列出该主体真实可申报面，不给"警告后继续"分支。
- **三轨验证**：成本是把注册号-平台-店铺-申报动作对齐成一张台账；合规上消除未注册申报与错主体申报；风险是法域图谱覆盖不全，未登记法域被误判为不可申报。

### 场景2：代账代理签署权与规则版本门

- **业务问题**：外部代账用上一版申报规则口径签署并提交，规则更新（如某国低税率品类调整）后旧口径仍被执行体接受，事后无法追溯到当时依据的规则版本。
- **预期产出**：规则表整版发布、整版回滚，台账记录绑定规则版本；版本不匹配即 STALE_RULES_VERSION 拒绝，申报记录带可追溯的规则版本号与签署人。
- **三轨验证**：成本是规则整版化与版本字段入台账；合规上形成"当时依据哪版规则"的审计链；风险是法域规则变更频繁导致整版回滚影响面广。

## ③ 代码模板

```python
# arXiv:2609.37819 §V-A/§IX-B — 申报主体资格门：先有资格记录，才有可申报对象
# 门禁语义（缺资格即无对象、越权即拒）锚定论文；法域字段与台账 schema 为本项目自建层，非论文内容。
RULES = "filing-authority-v2"
FILING_SCOPE = {"EU_OSS": ("declare_vat", "issue_invoice"), "US_WAY": ("declare_sales_tax",)}
LEDGER = {("DE-A", "EU_OSS"): {"rules": RULES, "active": True, "signer": "GmbH-tax"},
          ("US-B", "US_WAY"): {"rules": "filing-authority-v1", "active": True, "signer": "LLC-tax"},
          ("DE-D", "EU_OSS"): {"rules": RULES, "active": False, "signer": "GmbH-tax"}}

def gate(subject, jur, action, signer, rules=RULES):
    """合取资格门：任一前置缺失即拒，拒绝必须带原因码而不是裸 False。"""
    if jur not in FILING_SCOPE:
        return False, "UNKNOWN_JURISDICTION"
    reg = LEDGER.get((subject, jur))
    if reg is None:
        return False, "NO_FILING_AUTHORITY"        # §V-A 未准入主体没有可申报对象
    if reg["rules"] != rules:
        return False, "STALE_RULES_VERSION"        # §V-C 规则整版发布/回滚，旧台账不可续用
    if not reg["active"]:
        return False, "AUTHORITY_SUSPENDED"
    if action not in FILING_SCOPE[jur]:
        return False, "ACTION_OUT_OF_SCOPE"        # §IX-B a non-seller cannot declare
    if reg["signer"] != signer:
        return False, "UNSIGNED_BY_AUTHORITY"      # 非有权主体签署
    return True, "ALLOW"

def surface(subject, rules=RULES):
    """主体的可申报面清单；无资格记录则为空——申报对象本身不存在。"""
    return sorted(f"{j}:{a}" for (s, j), r in LEDGER.items()
                  if s == subject and r["rules"] == rules and r["active"] for a in FILING_SCOPE[j])

PROBES = [("DE-A", "EU_OSS", "declare_vat", "GmbH-tax"),          # 唯一放行组合
          ("MX-E", "EU_OSS", "declare_vat", "GmbH-tax"),          # 未注册即申报
          ("DE-A", "EU_OSS", "declare_vat", "agency-intern"),     # 非有权主体签署
          ("DE-D", "EU_OSS", "declare_vat", "GmbH-tax"),          # 资格被注销
          ("US-B", "US_WAY", "declare_sales_tax", "LLC-tax"),     # 台账停在旧规则版本
          ("DE-A", "JP_INV", "declare_vat", "GmbH-tax"),          # 图谱未登记法域，不默认放行
          ("DE-A", "EU_OSS", "declare_sales_tax", "GmbH-tax")]    # 注册号有效但动作越出申报面
codes = [gate(*p)[1] for p in PROBES]
assert len(set(codes)) == len(codes) == 7 and codes[0] == "ALLOW"      # 六类拒绝互不合并
assert all(c != "ALLOW" for c in codes[1:])                            # 合取：任一维失败即拒
assert surface("MX-E") == [] and surface("DE-A") == ["EU_OSS:declare_vat", "EU_OSS:issue_invoice"]
assert surface("DE-A", rules="filing-authority-v1") == []              # 整版回滚后旧规则全员失格

# 非空洞性（§VII-A 放松 guard 即出反例）：拒绝确实由资格记录产生，不是恒假
LEDGER[("MX-E", "EU_OSS")] = {"rules": RULES, "active": True, "signer": "GmbH-tax"}
assert gate("MX-E", "EU_OSS", "declare_vat", "GmbH-tax") == (True, "ALLOW")
del LEDGER[("MX-E", "EU_OSS")]
assert gate("MX-E", "EU_OSS", "declare_vat", "GmbH-tax") == (False, "NO_FILING_AUTHORITY")

print("拒绝码=", ", ".join(sorted(set(codes[1:]))))
print("DE-A 申报面=", surface("DE-A"), "| 未注册主体申报面=", surface("MX-E"))
print("[✓] 税务申报主体资格门测试通过")
```

## ④ 技能关联

- **下游互补**：[[Skill-Tax-Evasion-Risk-Signal-Monitor]] 做阈值预警（何时该注册），本卡做资格硬门（没资格就没有申报对象），两者是同一风险的前后两道门。
- **同构门禁**：[[Skill-Category-Compliance-Prescan]] 把品类准入做成上架前门控，与本卡把申报主体资格做成提交前门控同构，可共用台账与原因码约定。
- **前置动作面**：[[Skill-E-Invoicing-Cross-Border-Tax-Schema-Validator]] 校验票面字段，须在本卡放行之后执行；字段合规不等于主体有权申报。
- **代理席位**：[[Skill-Agent-Tool-Scope-Policy-Decision-Gate]] 给工具作用域门，本卡给资金与法定动作的资格门；§X-B 证明策略层被绕过后仍需动作端拒绝。
- **权责分离**：[[Skill-Contact-vs-Commitment-Authority-Split]] 的"工单文本永远不能成为授权证据"对应本卡的签署人校验维度。
- **同源异常**：[[Skill-Vendor-Duplicate-Invoice-Anomaly-Guard]] 处理重复票，本卡处理重复票得以入账的上游资格漏洞。

## ⑤ 商业价值评估

- **ROI 预估（业务假设口径，非生产事实）**：一次未注册申报的滞纳金与补申报行政成本即远高过把台账建起来的工时；价值主要不在省钱，而在让"谁有权申报"成为可计算、可审计的动作端约束（论文 gas/吞吐数字不参与本估算）。
- **实施难度**：⭐⭐⭐☆☆；成本在把注册号-平台-店铺-申报动作-签署人对齐成台账并让规则整版可发布，判定逻辑本身是标准库级。
- **优先级**：⭐⭐⭐⭐⭐；凡涉及法定申报提交、资金支出或代理自动执行的场景优先——本卡是 [[Skill-Tax-Evasion-Risk-Signal-Monitor]] 预警之后唯一能真正拦住动作的门。
