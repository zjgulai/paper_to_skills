---
title: 3+50 第五轮 10 项新 Skill 规格说明 (Round 5 to-spec)
date: 2026-12-01
status: design_approved
scope: Batch I/J 10 项新 Skill 契约与验收门禁
---

# 3+50 第五轮 10 项新 Skill 规格说明 (Round 5 to-spec)

| # | Skill ID | Vault 域目录 | `biz_primary` | `lane` | 绑定 `AGT` | L4 人工审批 / 不越权红线 |
|---|---|---|---|---|---|---|
| 1 | `Skill-Omnichannel-Catalog-Attribute-Mapping` | `08-知识图谱/` | `CO-01` | `bvs` | `AGT-024` | 涉及安全月龄/材质成分等强制合规属性映射须人工二次确认 |
| 2 | `Skill-B2B-MOQ-Pallet-Load-Optimizer` | `04-供应链/` | `CO-08` | `bvs` | `AGT-025` | 拼柜混装不得违反危险品/电池/易碎品隔离装载规范 |
| 3 | `Skill-DTC-Post-Purchase-Upsell-Timing` | `05-推荐系统/` | `CO-10` | `bvs` | `AGT-023` | 严禁一键加购默认勾选；所有追单扣款须用户明示确认 |
| 4 | `Skill-Returnless-Refund-Abuse-Threshold` | `19-风控反欺诈/` | `OL-05` | `bvs` | `AGT-037` | 超出授权额度的仅退款或拉黑买家账号须 L4 客服主管审批 |
| 5 | `Skill-Chargeback-Alert-Preemption-Router` | `19-风控反欺诈/` | `OL-09` | `bvs` | `AGT-040` | 大额拒付预警自动退款止损上限须由 L4 风控/财务设定 |
| 6 | `Skill-New-Product-Launch-Cannibalization-Gate` | `06-增长模型/` | `SP-02` | `bvs` | `AGT-001` | 新品定价与老品清仓退市联动方案须经营例会拍板 |
| 7 | `Skill-Quarterly-OKR-Leading-Indicator-Early-Warn` | `03-时间序列/` | `SP-03` | `bvs` | `AGT-001` | 预警仅触发复盘会审，不得自动扣减部门人员绩效 |
| 8 | `Skill-Rolling-Reserve-Cash-Release-Tracker` | `23-运营财务/` | `TP-01` | `bvs` | `AGT-040` | 通道冻结或延长滚动保证金异常须由财务负责人正式申诉 |
| 9 | `Skill-B2B-Dunning-Sequence-Escalation-Cadence` | `23-运营财务/` | `TP-02` | `bvs` | `AGT-040` | 暂停供货、发律师函或坏账核销必须由 L4 财务与法务批准 |
| 10 | `Skill-Vendor-Duplicate-Invoice-Anomaly-Guard` | `23-运营财务/` | `TP-03` | `bvs` | `AGT-040` | 命中收款银行账户变更或疑似重复请款强制 `VETO_HOLD`，须电话回拨核验 |
