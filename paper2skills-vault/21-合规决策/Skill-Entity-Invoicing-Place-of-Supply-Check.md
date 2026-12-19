---
title: Entity Invoicing Place of Supply Check — 开票主体与供应地判定
doc_type: knowledge
module: 21-合规决策
topic: entity-invoicing-place-of-supply-check
status: stable
created: 2026-12-18
updated: 2026-12-18
owner: self
source: arxiv:2312.00925
roadmap_phase: phase4
expert_seats:
  - AGT-042
  - AGT-040
---

# Skill Card: Entity Invoicing Place of Supply Check — 开票主体与供应地判定

> **论文**：Towards a Software Architecture Description for Tax Compliance (2023-12 首发 / 2026-06 v4)
> **arXiv**：2312.00925v4 (cs.SE，API comment `submitted to MDPI Software`，无 journal_ref) | **桥梁**: 21-合规决策 ↔ 23-运营财务 | **画布机制**: 法定义务门（20 个专业责任节点尚未覆盖 `TP-04`，回落 `AGT-042`） | **席位**: `AGT-042`, `AGT-040`
> **反直觉来源**：开票主体写错不是"填错抬头"，而是让整条对账链失去可判定对象。同一份工业架构里 16,533 条依赖有 8,097 条（48.97%）任一侧法域不可归属，法域已知的跨境依赖只剩 2,534 条（15.33%）；税务审计师的原话是 "50% not assignable implies that 50% of all transfer prices are not properly assigned"。
> **业务桥**：母婴出海多法人（欧洲销售主体 / 品牌持有主体 / 采购主体）并存时，发票上的 seller、货物的拥有法人、供应地法域、转让定价收款方必须四者一致；任一不一致，`BVS-04 新市场与合规上架` 的首单对账无法成立——不是金额差，而是主体差。
> **证据边界（必读）**：本论文全文 `place of supply`、`EN 16931`、`Peppol` 均 0 命中，§4.1 明确"确定实际转让价格是另一项独立挑战，不在本文范围"。因此本卡只把论文的**归属机制**（四元要素、有向依赖、N/A 占比、所有权概念错配）当实证锚；place-of-supply 规则与 BIS 字段校验口径是卡片自建的业务假设，标 `BUSINESS_ASSUMPTION`，不得挂 PAPER_RESULT/L1。

---

## ① 算法原理

### 核心思想

论文把税务关切操作化为四要素 viewpoint：component、`Exactly one organizational unit`（唯一担责主体）、jurisdiction（`Country self-reported in the internal team registry`，可未知或有歧义）、dependency（有向使用关系）。聚合规则是从使用者法域聚合到拥有者法域，所以"谁有权开票、供应地在哪"是有向判定：方向一反，主体与供应地同时错配。

工业实例 `2,560 microservices in production`，排除个人所有的 `42 microservices (1.64%)` 后为 `2,518 microservices owned by 336 teams`、`16,533 dependency relationships`。其中 owner 侧法域 N/A 4,733（28.63%）、user 侧 3,364（20.35%）、任一侧不可归属 8,097（48.97%），法域已知的跨境依赖只剩 2,534 条（15.33%）；图 3 省略歧义边而表 3 保留 N/A——归属未定必须显式阻断，不得静默丢弃。

### 数学直觉

判定是合取而非评分：`issuable = 主体唯一 ∧ 法域可解 ∧ 开票法人=拥有法人 ∧ 买方=被供应方 ∧ 供应地=规则法域 ∧ 跨境时转让定价收款方=开票法人`，任一项落空即 BLOCK 而非"待补"。`Value is not counting components`——依赖计数不能当价值或税负代理；表 4 中"架构描述提供客观起点"4/4 覆盖，"不足以支撑税务评估"3/4 覆盖，判定权仍在人。

### 关键假设与迁移

- 法域来自自报注册表，须把法人登记表当唯一真值源，不可解析即记 N/A。
- 运营 owner ≠ 法律所有权是系统性错配（`this differs from legal ownership`），常设机构灰区转人工签署。
- 服务类 B2B 供应地=被供应方法域并要求反向征税标识、货物类=到货法域，均为自建业务假设。

实测锚点：任一侧法域不可归属的依赖占 48.97%（8,097/16,533），税务审计师据此说 "50% not assignable implies that 50% of all transfer prices are not properly assigned"。

## ② 母婴出海应用案例

### 场景1：欧洲新市场首单开票主体门控

- **业务问题**：德国销售子公司向波兰分销商开奶粉货件发票，发票 seller 填的是品牌持有主体（荷兰 BV），货物拥有法人与转让定价收款方另有其人，首单对账三单匹配始终不平。
- **预期产出**：首单开票前输出四元判定结果与失败原因码（开票主体≠拥有法人 / 供应地与到货法域不符 / 转让定价收款方不一致），归属不可解时 BLOCK 并要求人工补登记，而非按默认法人放行。
- **三轨验证**：成本是法人登记表与 ERP seller 主数据打通；合规上避免开错主体导致的进项抵扣争议；风险是自建供应地规则与实际税制不符，须由 L4 税务岗复核。

### 场景2：多实体内部服务复用与隐式许可

- **业务问题**：中国总部 IT 团队开发的商品内容服务被德、法子公司复用，无内部许可协议，利润全归德国主体，法/德税局认为价值贡献在本地。
- **预期产出**：按"使用者→拥有者"有向依赖生成隐式 licensing 清单与法域矩阵（含 N/A 占比），输出需补转让定价安排的主体对，并标注结构可见≠定价结论。
- **三轨验证**：成本是依赖/复用关系元数据接入；合规上补 arm's length 文档缺口；风险是组件计数被误读为价值分配依据。

## ③ 代码模板

```python
REGISTRY = {"DE": "DEU", "SE": "SWE", "NL": "NLD", "UK": "N/A"}  # N/A=自报缺失或多值
def jur(e):
    return REGISTRY.get(e, "N/A")

def invoice_gate(inv, tp_ledger):
    """四元判定：开票法人=唯一担责拥有法人；方向 user→owner；法域不可解即阻断。"""
    oj, sj, uj = jur(inv["owner_entity"]), jur(inv["issuer_entity"]), jur(inv["user_entity"])
    if "N/A" in (oj, sj, uj, inv["place_of_supply"], inv["arrival_jurisdiction"]):
        return "BLOCK", ("jurisdiction_unresolvable",)   # fail-closed，供应地/到货法域自报缺失同阻断
    why = []
    if inv["issuer_entity"] != inv["owner_entity"]:
        why.append("issuer_not_accountable_owner")
    if inv["buyer_entity"] != inv["user_entity"]:
        why.append("supply_direction_reversed")
    if inv["kind"] == "service":
        if inv["place_of_supply"] != uj:
            why.append("place_of_supply_mismatch")       # 业务假设：B2B服务供应地=被供应方法域
        if oj != uj and not inv["reverse_charge"]:
            why.append("reverse_charge_missing")         # 跨境由 oj!=uj 派生，不信调用方手填
    elif inv["place_of_supply"] != inv["arrival_jurisdiction"]:
        why.append("place_of_supply_mismatch")           # 业务假设：货物供应地=到货法域
    if oj != uj and tp_ledger.get((inv["owner_entity"], inv["user_entity"])) != inv["issuer_entity"]:
        why.append("transfer_price_missing_or_mismatch")  # arm's length 收款方须=开票法人
    if why:
        return "BLOCK", tuple(why)
    return ("REVIEW", ("legal_ownership_gray",)) if inv["gray_area"] else ("PASS", ())

def assignability(t3, cols):
    """表 3 全格：N/A 必须留在分母里，省略边的图会把它算成 100% 可归属。"""
    na = cols.index("N/A")
    total = sum(sum(r) for r in t3.values())
    owner_na = sum(r[na] for r in t3.values())
    user_na = sum(v for c, v in zip(cols, t3["N/A"]) if c != "N/A")
    known_same = sum(t3[c][cols.index(c)] for c in cols if c != "N/A")
    return {"total": total, "unassignable": owner_na + user_na,
            "unassigned_share": round((owner_na + user_na) / total, 5),
            "cross_border_known": total - owner_na - user_na - known_same}

OK = {"owner_entity": "SE", "issuer_entity": "SE", "user_entity": "DE", "buyer_entity": "DE",
      "kind": "service", "place_of_supply": "DEU", "reverse_charge": True, "arrival_jurisdiction": "DEU", "gray_area": False}
LEDGER = {("SE", "DE"): "SE"}
T3 = {"DEU": [2, 2, 0, 0, 0, 4], "GBR": [15, 164, 2, 261, 43, 141], "NLD": [3, 6, 19, 11, 5, 8], "FRA": [24, 108, 21, 4069, 850, 1767],
      "USA": [14, 24, 15, 1130, 1648, 642], "N/A": [27, 70, 14, 2283, 970, 2171]}
COLS = ["DEU", "GBR", "NLD", "FRA", "USA", "N/A"]
assert invoice_gate(OK, LEDGER) == ("PASS", ())
assert invoice_gate({**OK, "owner_entity": "UK"}, LEDGER) == ("BLOCK", ("jurisdiction_unresolvable",))
assert invoice_gate({**OK, "issuer_entity": "DE"}, LEDGER) == ("BLOCK", ("issuer_not_accountable_owner", "transfer_price_missing_or_mismatch"))
assert invoice_gate({**OK, "buyer_entity": "SE"}, LEDGER) == ("BLOCK", ("supply_direction_reversed",))
assert invoice_gate({**OK, "place_of_supply": "SWE"}, LEDGER) == ("BLOCK", ("place_of_supply_mismatch",))
assert invoice_gate({**OK, "reverse_charge": False}, LEDGER) == ("BLOCK", ("reverse_charge_missing",))
assert invoice_gate({**OK, "cross_border": False, "reverse_charge": False}, LEDGER) == ("BLOCK", ("reverse_charge_missing",))  # 手填 False 不开门
assert invoice_gate({**OK, "kind": "goods", "reverse_charge": False}, LEDGER) == ("PASS", ())
assert invoice_gate({**OK, "kind": "goods", "place_of_supply": "FRA"}, LEDGER) == ("BLOCK", ("place_of_supply_mismatch",))
assert all(invoice_gate({**OK, "kind": k, f: "N/A"}, LEDGER) == ("BLOCK", ("jurisdiction_unresolvable",))
           for k in ("service", "goods") for f in ("owner_entity", "issuer_entity", "user_entity", "place_of_supply", "arrival_jurisdiction"))
assert invoice_gate(OK, {}) == ("BLOCK", ("transfer_price_missing_or_mismatch",))
assert invoice_gate({**OK, "owner_entity": "DE", "issuer_entity": "DE", "reverse_charge": False}, LEDGER) == ("PASS", ())
assert invoice_gate({**OK, "gray_area": True}, LEDGER) == ("REVIEW", ("legal_ownership_gray",))
m = assignability(T3, COLS)
assert m == {"total": 16533, "unassignable": 8097, "unassigned_share": 0.48975, "cross_border_known": 2534}
ZEROED = {k: [0 if c == "N/A" else v for c, v in zip(COLS, r)] for k, r in T3.items()}
assert assignability(ZEROED, COLS) == {"total": 11800, "unassignable": 3364, "unassigned_share": 0.28508, "cross_border_known": 2534}
print("gate=PASS table3", m)
print("[✓] 开票主体与供应地判定门控测试通过")
```

## ④ 技能关联

- **前置**：[[Skill-VAT-GST-Compliance-Automation]]——税号与申报口径先自动化，本卡再判"谁有权开这张票"。
- **可组合**：[[Skill-E-Invoicing-Cross-Border-Tax-Schema-Validator]]——本卡判定主体与供应地，该卡执行 BIS 字段层校验，两者共同覆盖 `TP-04`。
- **下游**：[[Skill-Three-Way-Invoice-Settlement-Matching]]——主体一致后数量/金额容差才有对账意义，否则差异不可归因。
- **下游**：[[Skill-B2B-Fulfillment-Settlement-Reconciliation]]——首单履约结算对账消费本卡的门控结论与原因码。
- **同层**：[[Skill-Related-Party-Interest-Declaration-Registry]]——关联交易主体识别与本卡法人法域登记共用身份键。

## ⑤ 商业价值评估

- **ROI 预估（业务假设，非生产事实）**：一次开票主体错配导致的欧洲首单重开+进项抵扣争议，按单款 SKU 首单货值 3–8 万欧元、退单与补税处理 20–60 人时估算，避免 1 起即覆盖本卡落地成本（法人主数据与发票字段打通约 15–30 人时）；更大价值是把 `BVS-04` 首单对账从"金额核对"提到"主体可判定"。
- **实施难度**：⭐⭐⭐⭐☆；难点在法人—团队—组件三层归属登记与常设机构灰区的人工签署流程，不在规则本身。
- **优先级**：⭐⭐⭐⭐⭐；凡涉及欧洲多法人开票、跨境内部复用与转让定价文档的场景优先。
