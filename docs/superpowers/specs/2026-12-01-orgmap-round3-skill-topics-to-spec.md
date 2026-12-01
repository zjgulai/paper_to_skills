---
title: 3+50 第三轮 10 项新 Skill 规格说明 (Round 3 to-spec)
date: 2026-12-01
status: design_approved
scope: Batch E/F 10 项新 Skill 契约、IO-06 工程红线与全门禁标准
---

# 3+50 第三轮 10 项新 Skill 规格说明 (Round 3 to-spec)

## 1. 10 项新 Skill 契约矩阵

| # | Skill ID | Vault 域目录 | `biz_primary` | `lane` | 绑定 `AGT` | L4 人工审批 / 不越权红线 |
|---|---|---|---|---|---|---|
| 1 | `Skill-Cannibalization-Aware-SKU-Line-Pruning` | `04-供应链/` | `SP-02` | `bvs` | `AGT-001` | 停产/下架品牌核心引流 SKU 必须由 `MGT` 与品牌负责人最终拍板 |
| 2 | `Skill-Quarterly-Rolling-Forecast-Rebalancing` | `03-时间序列/` | `SP-03` | `bvs` | `AGT-001` | 跨季度预算调剂超过 10% 红线须经 L4 经营委员会审批 |
| 3 | `Skill-Marketplace-Onboarding-Fee-Margin-Simulator` | `06-增长模型/` | `CO-01` | `bvs` | `AGT-024` | 平台入驻协议签署与保证金冻结须交 L4 商务/财务负责人核准 |
| 4 | `Skill-Distributor-Rebate-Volume-Tier-Design` | `17-价格优化/` | `CO-08` | `bvs` | `AGT-025` | 年末返利兑现冲抵货款须经 `AGT-040` 对账确认与 L4 财务放行 |
| 5 | `Skill-Payment-Gateway-Fee-Leakage-Audit` | `23-运营财务/` | `TP-01` | `bvs` | `AGT-040` | 仅输出费率偏离证据包，向支付通道发起正式费率索赔须财务负责人签署 |
| 6 | `Skill-Dynamic-Early-Payment-Discount-AP` | `23-运营财务/` | `TP-03` | `bvs` | `AGT-040` | 提前付款指令须绑定已通过三单匹配的应付单并由 L4 资金岗放行 |
| 7 | `Skill-Friendly-Fraud-Pattern-Cluster-Detector` | `19-风控反欺诈/` | `OL-09` | `bvs` | `AGT-040` | 疑似“友好欺诈”账号拉黑或拒单须遵循当地消费者保护法并留痕复核 |
| 8 | `Skill-Design-For-Manufacturability-Tolerance-Check` | `04-供应链/` | `IO-06` | `bvs` | `AGT-011` | 仅作工程前置预筛，**严禁替代物理实验室破坏性测试与 CPSC/CE 强制认证** |
| 9 | `Skill-Baby-Product-Ergonomic-Usability-Eval` | `11-AI人文/` | `IO-06` | `bvs` | `AGT-010` | 仅作人因设计辅助评分，**不可替代真人照护者盲测与物理安全机构认证** |
| 10 | `Skill-Cross-Currency-Liquidity-Sweep-Optimizer` | `23-运营财务/` | `TP-04` | `bvs` | `AGT-040` | 跨国资金归集与外汇锁汇指令必须由 L4 资金/司库负责人双人复核执行 |

## 2. 验收门禁
- 10 张新卡全部通过 `verify_reproducibility.py`（3×`PYTHONHASHSEED` 一致 + `[✓]`）。
- `validate_taxonomy_assets.py` 输出 **PASS**（0 FAIL，`biz_map_evid_ps_only` 零新增）。
- `make build` 生成 **1,390** 页 Skill，消除所有单卡 `P1` 脆弱节点。
