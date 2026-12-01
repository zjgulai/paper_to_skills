---
title: 3+50 第四轮 10 项新 Skill 规格说明 (Round 4 to-spec)
date: 2026-12-01
status: design_approved
scope: Batch G/H 10 项新 Skill 契约、只检不批合规红线与 1,400 卡门禁
---

# 3+50 第四轮 10 项新 Skill 规格说明 (Round 4 to-spec)

## 1. 10 项新 Skill 契约矩阵

| # | Skill ID | Vault 域目录 | `biz_primary` | `lane` | 绑定 `AGT` | L4 人工审批 / 不越权红线 |
|---|---|---|---|---|---|---|
| 1 | `Skill-Brand-Portfolio-Halo-Effect-Attribution` | `13-广告分析/` | `SP-02` | `bvs` | `AGT-001` | 跨品牌预算倾斜超过既定底线须由 `MGT` 经营例会拍板 |
| 2 | `Skill-Strategic-Scenario-War-Gaming-Simulator` | `01-因果推断/` | `SP-03` | `bvs` | `AGT-001` | 推演沙盘仅输出反事实区间，正式调价/备货响应由业务 Owner 批准 |
| 3 | `Skill-Cross-Border-Storefront-Compliance-Readiness` | `21-合规决策/` | `CO-01` | `bvs` | `AGT-024` | 只检不批：仅输出开店前缺项阻断清单，正式开店放行须 L4 合规/法务签署 |
| 4 | `Skill-B2B-Key-Account-Margin-Wallet-Share` | `17-价格优化/` | `CO-08` | `bvs` | `AGT-025` | 交叉补货捆绑让利不得击穿单客户口袋毛利底线 |
| 5 | `Skill-Audit-Trail-Variance-Narrative-Generator` | `09-DataAgent-LLM/` | `TP-07` | `bvs` | `AGT-040` | 仅生成带账目锚点的解释草稿，严禁编造未实测数值，底稿须财务负责人签发 |
| 6 | `Skill-Supplier-OTIF-Leadtime-Drift-Predictor` | `04-供应链/` | `SA-05` | `bvs` | `AGT-015` | 仅预警交期漂移并建议备选切单比例，正式违约索赔或换厂须采购负责人决定 |
| 7 | `Skill-BOM-Component-Allocation-Bottleneck-Solver` | `04-供应链/` | `SA-06` | `bvs` | `AGT-018` | 瓶颈物料优先保高毛利与断货高危款，不得私自挪用已锁定的安全认证样品料 |
| 8 | `Skill-Split-Shipment-Fulfillment-Node-Router` | `18-物流履约/` | `OL-02` | `bvs` | `AGT-020` | 拆单路由须受时效 SLA 硬约束保护，禁止为省运费牺牲承诺达日 |
| 9 | `Skill-SOX-Duty-Segregation-Access-Matrix` | `21-合规决策/` | `TP-08` | `bvs` | `AGT-005`, `AGT-045` | 只检不批：仅输出 SoD 冲突清单与缓解控制建议，实际权限回收须 L4 安全/内控批准 |
| 10 | `Skill-E-Invoicing-Cross-Border-Tax-Schema-Validator` | `23-运营财务/` | `TP-04` | `bvs` | `AGT-042` | 只检不改：仅校验 Peppol/ViDA 字段与税率逻辑，正式税务申报提交须 L4 税务岗批准 |

## 2. 验收门禁
- 10 张新卡全部通过 `verify_reproducibility.py`（3×`PYTHONHASHSEED` 一致 + `[✓]`）。
- `validate_taxonomy_assets.py` 输出 **PASS**（0 FAIL，`biz_map_evid_ps_only` 零新增）。
- `make build` 生成 **1,400** 页 Skill，实现 `in_scope` 节点 P0/P1 双清零。
