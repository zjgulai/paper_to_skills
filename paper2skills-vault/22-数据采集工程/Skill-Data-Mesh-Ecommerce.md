---
title: 数据网格电商落地 — 域数据产品合规检查器
doc_type: knowledge
module: 22-数据采集工程
topic: data-mesh-ecommerce
status: stable
created: 2026-07-17
updated: 2026-10-04
owner: self
source: human+ai
roadmap_phase: phase3
---

# Skill Card: Data Mesh for Ecommerce — 数据网格架构

> **依据**：Data Mesh 四原则（领域所有权 / 数据即产品 / 自服务基础设施 / 联邦计算治理）／**桥梁**: 22-数据采集工程 ↔ CVS-03（数据供给底座）↔ C-039 经营数据供给／**类型**: 业务规则型（非论文萃取）
> **反直觉来源**：Data Mesh 常被当成「买一个数据目录就算落地」。但把数据集登记进 catalog、给了 owner，只要没写 SLA，在四原则下**仍是不合规**；而「域内自用」也不是免检理由。／③ 实测：4 个域数据产品只有 **1/4** 合规，3 个不合规，其中 2 个栽在契约上。

## ① 算法原理

Data Mesh 是一种去中心化的数据架构范式，用四条原则替代「一个中央数据湖 + 一个中央数据团队」：① **领域所有权**（Domain Ownership）—— 谁生产数据谁拥有并运营它，不再把数据集中收走；② **数据即产品**（Data as a Product）—— 每个可被他人消费的数据集都要有 owner 域、对外契约（schema 版本 + SLA）与可发现入口；③ **自服务数据基础设施**（Self-Serve Infrastructure）—— 消费方无需提工单，用统一的查询接口与文档自助取数；④ **联邦计算治理**（Federated Computational Governance）—— 治理规则不是口号而是**机器可校验**的策略（PII 掩码、留存期等），跨域共同定义、各域自动执行。

落地时最容易混两条边界。第一，**「有 owner」不等于「有契约」**：把数据集登记进 catalog 只是「能被发现」，不等于「能被依赖」——登记动作本身不产生 SLA。第二，**「域内自用」不是跳过契约检查的理由**：只要它作为数据产品对外暴露（哪怕暂时只有一个消费方），四原则一样适用；把 scope 当作提前放行的开关，会让不合规项在报表里被静默吞掉。

本卡把这个判断写成可执行的**域数据产品合规检查器**：输入每个域的数据产品声明，逐条判四原则并输出不合规项 —— `NO_OWNER_DOMAIN` / `NO_DATA_CONTRACT` / `NO_SLA_DECLARED` / `NO_SCHEMA_VERSION` / `NOT_SELF_SERVABLE` / `GOVERNANCE_NOT_ENFORCEABLE`。

**③ 实测**：4 个域数据产品只有 **1/4 合规**、3 个不合规。`sku_master_stale` 有 owner 但无契约 → `NO_DATA_CONTRACT`；`marketing_spend_daily` 已注册（有 `schema_version` 与 `consumers`）但**未声明 SLA** → `NO_SLA_DECLARED`，且检查器不误报 `NO_DATA_CONTRACT`；`internal_label_draft` 是**域内自用**却仍被抓出 `NO_DATA_CONTRACT` + `NOT_SELF_SERVABLE` + `GOVERNANCE_NOT_ENFORCEABLE`，证明它没有因 `scope` 提前放行。同一份输入在三个 `PYTHONHASHSEED`（1 / 42 / 7）下输出逐字节一致。

## ② 母婴出海应用案例

**场景 A：多站点订单主题域建设**
- 业务问题：亚马逊、独立站、SHEIN 三个渠道的订单数据各自维护，营销域要算 ROAS 得向每个渠道域提工单，字段与口径不一致，月度对账反复返工。
- 数据要求：合并后的 `order_fact` 必须写明 owner 域（渠道到订单），契约含 `schema_version` 与 SLA（新鲜度 ≤4 小时、完整率 ≥0.99），并提供自服务查询接口与文档。
- 预期产出（量化，按口径假设）：把 3 个渠道并入 1 个登记在 catalog 的数据产品，SLA 从「口头承诺」变成可校验的 4 小时；下游自助取数替代提工单，按「每渠道域每周 2 次取数工单、每次 0.5 人时」估算，年化释放约 150 人时（示例口径，未验证）。
- 业务价值：口径统一后，营销、财务、供应链对同一订单指标不再各说各话。

**场景 B：商品主数据回归**
- 业务问题：`sku_master` 有 owner（商品主数据域）但**没有契约**，Listing 域按上一版 schema 取数，变体（颜色 / 尺码）错配，导致 A+ 页面与库存对不上。
- 数据要求：把该产品补上 schema 版本、消费方清单与变更通知 SLA；每一次字段变更走契约版本升级。
- 预期产出（量化，按口径假设）：检查器把 `sku_master_stale` 标为 `NO_DATA_CONTRACT` 后，先补契约再放行下游接入；按「变体错配每周 3 张工单、每次 1 人时」估算，年化减少约 150 人时返工（示例口径，未验证）。
- 业务价值：主数据作为产品被依赖之前，先有可校验的契约，避免「静默换 schema」。

## ③ 代码模板

```python
"""域数据产品合规检查器 —— Data Mesh 四原则的可执行判定。"""

PRODUCTS = [
    {
        "name": "order_fact_core",
        "owner_domain": "渠道到订单",
        "scope": "cross_domain",
        "contract": {"schema_version": "v3", "consumers": ["AD-07", "OL-08"],
                     "sla": {"freshness_hours": 4, "completeness": 0.99}},
        "self_serve": {"query_api": True, "docs": True, "catalog_url": "/catalog/order_fact_core"},
        "governance": {"checks": [
            {"rule": "pii_masking", "machine_checkable": True, "pass": True},
            {"rule": "retention_policy", "machine_checkable": True, "pass": True},
        ]},
    },
    {
        # 陷阱 1：有 owner、无契约
        "name": "sku_master_stale",
        "owner_domain": "商品主数据",
        "scope": "cross_domain",
        "contract": None,
        "self_serve": {"query_api": True, "docs": True, "catalog_url": "/catalog/sku_master_stale"},
        "governance": {"checks": [
            {"rule": "pii_masking", "machine_checkable": True, "pass": True},
        ]},
    },
    {
        # 陷阱 2：注册了（有 schema_version 与 consumers），但没声明 SLA
        "name": "marketing_spend_daily",
        "owner_domain": "营销投放分析",
        "scope": "cross_domain",
        "contract": {"schema_version": "v1", "consumers": ["AD-07"]},
        "self_serve": {"query_api": True, "docs": True, "catalog_url": "/catalog/marketing_spend_daily"},
        "governance": {"checks": [
            {"rule": "spend_negative_guard", "machine_checkable": True, "pass": True},
        ]},
    },
    {
        # 陷阱 3：域内自用、无契约 —— 不许因此跳过契约检查
        "name": "internal_label_draft",
        "owner_domain": "数据采集工程",
        "scope": "intra_domain",
        "contract": None,
        "self_serve": {"query_api": False, "docs": False, "catalog_url": None},
        "governance": {"checks": []},
    },
]


def check_product(p):
    """按四条原则给出不合规项。scope 只做记录，绝不作为跳过任何检查的理由。"""
    findings = []

    # 原则一 · 领域所有权：必须写明 owner 域
    if not p.get("owner_domain"):
        findings.append("NO_OWNER_DOMAIN")

    # 原则二 · 数据即产品：必须有对外契约，且契约要声明 SLA 与 schema 版本。
    #   注意：有 owner 不等于有契约；注册了但没有 SLA 仍算不合规；
    #   「域内自用」也不构成跳过契约检查的理由 —— 本函数不读 scope 做分支。
    contract = p.get("contract")
    if contract is None:
        findings.append("NO_DATA_CONTRACT")
    else:
        if not contract.get("sla"):
            findings.append("NO_SLA_DECLARED")
        if not contract.get("schema_version"):
            findings.append("NO_SCHEMA_VERSION")

    # 原则三 · 自服务基础设施：别的域要能自助消费（查询接口 + 文档）
    ss = p.get("self_serve") or {}
    if not ss.get("query_api") or not ss.get("docs"):
        findings.append("NOT_SELF_SERVABLE")

    # 原则四 · 联邦计算治理：治理规则必须机器可校验且当前通过
    checks = (p.get("governance") or {}).get("checks") or []
    machine = [c for c in checks if c.get("machine_checkable")]
    if not machine or any(not c.get("pass") for c in machine):
        findings.append("GOVERNANCE_NOT_ENFORCEABLE")

    return {"name": p["name"], "scope": p.get("scope", "cross_domain"),
            "compliant": len(findings) == 0, "findings": findings}


VERDICTS = {v["name"]: v for v in (check_product(p) for p in PRODUCTS)}

for v in VERDICTS.values():
    tag = "合规" if v["compliant"] else "不合规"
    print(f"[{tag}] {v['name']:24s} scope={v['scope']:13s} findings={v['findings']}")

n_total = len(VERDICTS)
n_ok = sum(1 for v in VERDICTS.values() if v["compliant"])
print(f"域数据产品合规检查：{n_ok}/{n_total} 合规，{n_total - n_ok} 不合规")

# --- 断言 1：结构完整的那个产品必须被判合规 ---
assert VERDICTS["order_fact_core"]["compliant"] is True

# --- 断言 2：有 owner 但没契约 → 不合规（「有owner」不等于「有契约」）---
assert "NO_DATA_CONTRACT" in VERDICTS["sku_master_stale"]["findings"]

# --- 断言 3：已注册（有 schema_version/consumers）但未声明 SLA → 仍不合规 ---
mkt = VERDICTS["marketing_spend_daily"]["findings"]
assert "NO_SLA_DECLARED" in mkt and "NO_DATA_CONTRACT" not in mkt

# --- 断言 4：域内自用不是跳过契约检查的理由，该产品必须同样被抓 ---
intra = VERDICTS["internal_label_draft"]
assert intra["scope"] == "intra_domain"
assert "NO_DATA_CONTRACT" in intra["findings"]

# --- 断言 5：合规率不应被域内自用产品抬高 ---
assert (n_ok, n_total - n_ok) == (1, 3)

print("[✓] Skill-Data-Mesh-Ecommerce 测试通过")
```

## ④ 技能关联

- **前置**：[[Skill-Data-Provenance-Lineage]] —— 数据即产品要能回答「这列从哪来、经过谁」，血缘是契约的地基。
- **延伸**：[[Skill-Data-Quality-Monitor-Alert]] —— SLA 声明之后要有监控去兑现，否则契约只是文档。
- **可组合**：[[Skill-Ecommerce-Data-Quality-Assessment]] —— 对具体电商数据集做质量评分，可作为联邦治理里机器可校验规则的一个执行项。
- **可组合**：[[Skill-Data-Collection-Causal-Debiasing]] —— 采集侧的去偏治理，可与联邦治理策略同层落地。

## ⑤ 商业价值评估

**ROI 算式（按口径假设，未验证）**：以一个 3 渠道、约 800 SKU 的跨境母婴团队为例。引入检查器约 1 人日（规则型，不改基础设施）。按前文两场景的返工口径，年化可释放约 150 + 150 = **300 人时**；折人民币按 80 元/人时估算，约 **2.4 万元/年**。口径：工单频次与单次耗时均为示例假设，**未在任何真实企业数据上核验**；本卡只证明检查逻辑可执行，不证明该 ROI 成立。

**实施难度**：⭐⭐（规则清晰，可用标准库落地；真正的工作量在跨域对齐 owner 与 SLA 口径，不在代码）
**优先级**：⭐⭐⭐（数据供给底座类能力，是市场信号、质量监控、血缘等下游的前置约定）
**依据**：`docs/strategy/2026-10-01-skill-taxonomy-remap-to-business-value-network.md` 中 CVS-03 数据供给底座与 C-039 经营数据供给；③ 为自建业务规则型演示，非论文萃取。
