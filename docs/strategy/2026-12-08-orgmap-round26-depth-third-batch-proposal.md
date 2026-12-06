---
title: Round 26 方案——纵深第三卡批量补链
doc_type: analysis
module: orgmap
topic: round26-depth-third-batch
status: stable
created: 2026-12-08
updated: 2026-12-08
owner: self
source: ai
---

# Round 26 方案：纵深第三卡批量补链

## 背景

用户批准方向：AGT-022 搜索席与 AGT-019 物流席冲击三角闭环验收，其余席位批量补第三卡。基线 R25 本地 1610（未提交）。

## 选题（10 篇，去重 CLEAN）

| arXiv | 卡 | 席位 | 域 | 补链角色 |
|---|---|---|---|---|
| 2611.14174 | CrossBorderFC-DoublyRobust-Selection | AGT-019 | 18-物流履约 | 网络层（选址） |
| 2609.29080 | DriverMisconduct-LastMile-Productivity | AGT-019 | 18-物流履约 | 末端执行（行为） |
| 2609.16272 | BinDimensioning-Fulfillment-Packaging | AGT-019 | 18-物流履约 | 成本层（箱型） |
| 2611.05230 | LastMile-CustomerPreference-BilevelRouting | AGT-019 | 18-物流履约 | 服务层（偏好） |
| 2611.05908 | RerankingDepth-Optimal-Efficiency | AGT-022 | 25-搜索流量工程 | 效率执行 |
| 2609.11646 | QPP-DistributionShape-RetrievalQuality | AGT-022 | 25-搜索流量工程 | 质量测量核心 |
| 2610.05922 | ExperimentIncentive-Alignment-AB | AGT-021 | 02-A_B实验 | 测量治理 |
| 2609.13539 | AssortmentControl-MixedLastMile-Pricing | AGT-026 | 17-价格优化 | 服务定价 |
| 2609.01652 | RetentionFocused-Recommendation-FieldExp | AGT-034 | 06-增长模型 | 留存测量 |
| 2610.34035 | PFN-OffPolicy-Evaluation-InContext | AGT-021 | 02-A_B实验 | 测量替代 |

## 闭环逻辑

- **AGT-019 履约四角**：选址（网络）×司机行为（执行）×箱型（成本）×客户偏好（服务）+既有预警/评估/承诺/关务 → 履约全链纵深闭环
- **AGT-022 搜索测量腿**：QPP（无标注质量预测）+重排深度（效率执行）+既有理解/裁决/对齐 → 理解-匹配-测量闭环
- **AGT-021 测量双轨**：激励治理（分配）+OPE（替代）→ 流量问题双轨解法

## 关键反直觉

- FC 选址：专家方案有竞争力但不可扩展——决策流程可复制性才是资产
- 司机不端：次日妥投 -1.60% 是生产率盗窃非服务问题
- 重排深度：oracle 深度效果 +7% 且算力省 5 倍——固定深度两头输
- QPP：分布形状泄露检索器不自信——裸奔查询第一次可见
- 实验激励：流量分配是机制设计不只是优化——无视激励的中央调度被虚报架空
- 留存推荐：即时信号优化透支留存——Wantedly 实地实验
