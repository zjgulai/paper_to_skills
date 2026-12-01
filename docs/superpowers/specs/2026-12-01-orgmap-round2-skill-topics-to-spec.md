---
title: 3+50 第二轮 10 项新 Skill 规格说明 (Round 2 to-spec)
date: 2026-12-01
status: design_approved
scope: Batch C/D 10 项新 Skill 契约、CO-10/TP-07 辅卡收拢规则与门禁
---

# 3+50 第二轮 10 项新 Skill 规格说明 (Round 2 to-spec)

## 1. 10 项新 Skill 契约矩阵

| # | Skill ID | Vault 域目录 | `biz_primary` / `value_stream` | `lane` | 绑定 `AGT` | L4 人工审批 / 不越权红线 |
|---|---|---|---|---|---|---|
| 1 | `Skill-DTC-Checkout-Funnel-Friction-Optimization` | `06-增长模型/` | `CO-10` | `bvs` | `AGT-023` | 禁止未经隐私授权采集或明文记录支付卡敏感字段 |
| 2 | `Skill-DTC-Subscription-Retention-Cohort-Engine` | `14-用户分析/` | `CO-10` | `bvs` | `AGT-023` | 订阅续费扣款与大额留存发券须遵循平台明示同意与预算上限 |
| 3 | `Skill-Automated-Month-End-Close-Accrual-Engine` | `23-运营财务/` | `TP-07` | `bvs` | `AGT-040` | 仅输出预提建议与差异清单；正式关账结转与审计底稿签发由 L4 财务负责人审批 |
| 4 | `Skill-Intercompany-Transfer-Pricing-Elimination` | `23-运营财务/` | `TP-07` | `bvs` | `AGT-040` | 关联交易转移定价区间调整必须经税务/财务负责人复核确认 |
| 5 | `Skill-B2B-Credit-Limit-Dynamic-Adjustment` | `19-风控反欺诈/` | `TP-02` | `bvs` | `AGT-040` | 授信额度上调或坏账核销须 L4 财务/风控批准，自动仅允许风险预警或冻结建议 |
| 6 | `Skill-Pre-Dispute-Refund-Goodwill-Optimizer` | `19-风控反欺诈/` | `OL-05` | `bvs` | `AGT-037` | 超出单笔授权额度的补偿/全额退款不退货须转 L4 客服主管审批 |
| 7 | `Skill-Batch-Lot-Recall-Traceability-Isolation` | `04-供应链/` | `SA-07` | `bvs` | `AGT-018` | 仅输出《批次隔离与召回证据包》，是否启动对外正式召回由 L4 真人 Owner 决定 |
| 8 | `Skill-Brand-Voice-Consistency-Compliance-Scorer` | `13-广告分析/` | `AD-01` | `bvs` | `AGT-031` | 命中婴幼儿功效/医疗绝对化宣称时强制阻断发布，禁止自动放行 |
| 9 | `Skill-Capital-Allocation-Payback-Stress-Test` | `23-运营财务/` | `SP-04` | `bvs` | `AGT-001` | 压力测试仅提供下行风险边界，资本开支立项与止损撤出由 `MGT` 裁定 |
| 10 | `Skill-Knowledge-Card-Evidence-Drift-Detector` | `16-智能体工程/` | `CVS-02` | `cvs` | `AGT-047`, `AGT-048` | 仅标记证据漂移与待复核状态，禁止未经审核自动删除或覆盖既有知识卡 |

## 2. `CO-10` / `TP-07` 辅卡收拢规则
- 升级候选卡必须满足：**当前主节点主卡数 >= 5**（升级后原主节点不会变空或跌破薄阈值），且卡片正文明确服务独立站（`CO-10`）或关账/合并报表（`TP-07`）。

## 3. 验收门禁
- 全部 10 张新卡通过 `verify_reproducibility.py`（3×`PYTHONHASHSEED` 逐字节一致 + `[✓]`）。
- `validate_taxonomy_assets.py` 输出 **PASS**（0 FAIL，且 `biz_map_evid_ps_only` 不得增加）。
- `make build` 成功生成 **1,380** 页 Skill，全部 **59 / 59** 节点中除 HR-5 域外（`IO-05`、`OL-07`）外 **零空节点**。
