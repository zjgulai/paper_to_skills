---
title: Round 16 广告投放·归因纵深 + 备选池薄席清偿 萃取方案
doc_type: analysis
module: strategy
topic: orgmap-round16-ads-delivery-attribution
status: stable
created: 2026-12-05
updated: 2026-12-05
owner: self
source: human+ai
---

# Round 16：广告投放·归因纵深 + 备选池薄席清偿

## 选题依据

- 用户点名必须包含「广告投放」「广告归因」。
- 库存盘点：13-广告分析 59 卡 + 15-营销投放分析 41 卡 = 100 卡，但全部产于 2026-06 前、`source: human+ai` 方法萃取、无 agentic 时代论文证据；AGT-032 效果广告投放 365 命中 / **0 显式绑定**——典型的 L1 方法层厚、L2 席位纵深空。
- 2026H2 agentic advertising 论文爆发（共进化投放、轨迹感知评估、食人修正归因、线上 A/B 创意优化），萃取窗口成熟。

## 10 卡清单（全部 2026 论文，去重 CLEAN）

| # | Skill stem | arXiv | 域 | expert_seats |
|---|---|---|---|---|
| 1 | Skill-Coevolutionary-Multiagent-Ad-Delivery | 2610.19454 | 13-广告分析 | AGT-032 |
| 2 | Skill-Ad-Analytics-Trajectory-Aware-Eval | 2602.14257 | 13-广告分析 | AGT-032 |
| 3 | Skill-Cannibalization-Corrected-Attribution-Calibration | 2606.26690 | 13-广告分析 | AGT-032, AGT-035 |
| 4 | Skill-MMM-Experimental-Benchmark-Spec-Selection | 2611.06111 | 15-营销投放分析 | AGT-032, AGT-035 |
| 5 | Skill-Reward-Guided-Agentic-Ad-Video-Generation | 2609.09187 | 13-广告分析 | AGT-032, AGT-031 |
| 6 | Skill-KOL-Cascade-Search-Cost-Aware-Matching | 2607.05968 | 15-营销投放分析 | AGT-033 |
| 7 | Skill-Agentic-CRM-Longitudinal-RCT-Curation | 2604.08621 | 06-增长模型 | AGT-034 |
| 8 | Skill-Patent-Agent-Task-Suite-Benchmark | 2610.35031 | 21-合规决策 | AGT-043 |
| 9 | Skill-Tax-Practice-Risk-Planning-Benchmark | 2604.08948 | 21-合规决策 | AGT-042 |
| 10 | Skill-Crossborder-Shop-Arena-Long-Horizon-Eval | 2608.08621 | 16-智能体工程 | AGT-024, AGT-021 |

## 关键证据数字（卡片 ① 必须织入）

1. AdCoEvo：广告主价值 +14.02%、CPA -7.07%（vs 规则基线）；vs 固定参数多 agent +3.96%/-1.24%（共进化独立有效）
2. AD-Bench：823→225 实例三难度分层；Opus 4.7 Pass@1 76.9%/Pass@3 80.4%/轨迹覆盖 82.7%，L3 掉到 61.4%/65.1%
3. Cannibalization：TikTok 全球多市场部署，食人率降约 15pp；实验为锚稀疏 lift→日常修正
4. fit-misleads：预测拟合最好的规范常不是 RoAS 恢复最好的；共线性/噪声/carryover 误设下系统性分歧
5. AgenticGen：TikTok 线上 A/B，DPO+GRPO vs SFT：CTR +2.72%、CVR +2.63%、Advv +9.61%
6. InfluMatch：94.1% P@5 匹敌前沿模型、35 倍 token 节省；pointwise 微调 inversion 现象
7. CRM RCT：11 个月纵向，主动策展期 vs 自治期的人机共生
8. PatentAgentBench：510 实例 8 套件，最强模型-harness 仅 38.4 分
9. TaxPraBen：14 数据集 7.3K 实例、三真实场景、Bloom 分层评 19 模型
10. Business Arena：真实 Alibaba.com 数据、15 模型、最强与最弱净资产差 9 倍、最强仍落后人工策略

## 排除与备选

- AdPilot（KDD'26，线上 ROAS +4.27%）无 arXiv 全文（仅 ACM 付费墙），按证据规范弃用。
- PIE 2304.06828 库存已有 Skill-PIE-Experimental-MTA，排除。
- 备选池：2608.21128（geo 结构估计）、2611.31466（AdProducer）、2611.22418（CutAgent）、2602.20684（Agile V）、2604.24929（LILT）。

## 执行管线

沿用 Round 13-15 验证链：写卡实跑 → 证据包八件套 → verify_reproducibility → claim ledger 校验 → biz_map/ps_override 追加 → baseline --force → make build → validate_taxonomy_assets → make lint → pytest 全量 → spec/ticket/ADR。
