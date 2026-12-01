# P0-8C Skill Graph owner 审阅队列

- Graph build：`p2s-sg-e9c4fff8a70e14b3`
- Evidence：`L2-fixture-or-dry-run`
- Queue SHA-256：`bedd5ec4cafbe0f60964dabfb7d958c8463785eedbfcf0ca1cc06a791d969c76`
- 待审阅项：3588
- 边界：只读候选；不授权自动删除、合并或修改 Skill，逐项决定后仍需独立执行门禁。

## 问题汇总

| 类别 | 原始行/文件 | 审阅项 |
|---|---:|---:|
| duplicate edge | 3214 | 3030 |
| self-loop | 24 | 15 |
| dangling endpoint | 665 | 525 |
| legacy content conflict | 18 | 18 |

## 优先级

P0 仅表示被 Agent 定义引用；P1 表示未被 Agent 引用但在 Runtime Graph 中有连接；P2 表示两者均无。中心性只用于排队，不证明关系正确。

| Priority | 数量 |
|---|---:|
| P0 | 1726 |
| P1 | 1862 |
| P2 | 0 |

## Owner 路由

| Owner | 数量 |
|---|---:|
| `domain:supply_chain` | 381 |
| `domain:knowledge_graph` | 301 |
| `domain:llm_agent_engineering` | 242 |
| `domain:mas` | 227 |
| `domain:ai_humanities` | 182 |
| `domain:growth_model` | 171 |
| `domain:logistics` | 159 |
| `domain:tag_engineering` | 155 |
| `domain:advertising` | 139 |
| `domain:ml_fundamentals` | 123 |
| `domain:ab_testing` | 119 |
| `domain:recommendation` | 118 |
| `domain:user_analytics` | 118 |
| `domain:time_series` | 108 |
| `domain:causal_inference` | 107 |
| `domain:risk_fraud` | 107 |
| `domain:marketing` | 104 |
| `domain:nlp_voc` | 101 |
| `domain:visual_content` | 94 |
| `domain:search_traffic` | 93 |
| `domain:compliance` | 87 |
| `domain:pricing` | 87 |
| `domain:data_collection` | 85 |
| `domain:data_agent_llm` | 81 |
| `domain:operations_finance` | 72 |
| `cross-domain:advertising+growth_model` | 3 |
| `cross-domain:advertising+knowledge_graph` | 2 |
| `cross-domain:advertising+user_analytics` | 2 |
| `cross-domain:growth_model+pricing` | 2 |
| `cross-domain:knowledge_graph+llm_agent_engineering` | 2 |
| `cross-domain:ab_testing+supply_chain` | 1 |
| `cross-domain:advertising+causal_inference` | 1 |
| `cross-domain:advertising+data_agent_llm` | 1 |
| `cross-domain:advertising+nlp_voc` | 1 |
| `cross-domain:advertising+supply_chain` | 1 |
| `cross-domain:advertising+tag_engineering` | 1 |
| `cross-domain:compliance+data_agent_llm` | 1 |
| `cross-domain:compliance+growth_model` | 1 |
| `cross-domain:compliance+knowledge_graph` | 1 |
| `cross-domain:data_agent_llm+llm_agent_engineering` | 1 |
| `cross-domain:data_agent_llm+mas` | 1 |
| `cross-domain:data_agent_llm+supply_chain` | 1 |
| `cross-domain:growth_model+nlp_voc` | 1 |
| `cross-domain:knowledge_graph+supply_chain` | 1 |
| `cross-domain:llm_agent_engineering+marketing` | 1 |
| `cross-domain:user_analytics+visual_content` | 1 |

## 前 50 项

完整队列以同目录 JSON 为准；本表仅用于首轮分派。

| Rank | Priority | Issue | Owner | Agent | Degree | Review ID |
|---:|---|---|---|---|---:|---|
| 1 | P0 | duplicate_edge | `domain:operations_finance` | agent-ad-attribution, agent-compliance-matrix, agent-epr-calculator, agent-geopolitical-risk, agent-margin-calculator, agent-pnl-analyzer | 29 | `p2s-sg-review-8d1bbb0688e20ee1` |
| 2 | P0 | duplicate_edge | `domain:operations_finance` | agent-brand-guardian, agent-compliance-matrix, agent-epr-calculator, agent-geopolitical-risk, agent-pnl-analyzer, agent-xai-compliance-auditor | 16 | `p2s-sg-review-6ac436b099f3e17f` |
| 3 | P0 | duplicate_edge | `domain:compliance` | agent-epr-calculator, agent-festival-replenishment, agent-geopolitical-risk, agent-product-radar, agent-xai-compliance-auditor | 167 | `p2s-sg-review-e70d4c10d78f7c1a` |
| 4 | P0 | duplicate_edge | `domain:supply_chain` | agent-festival-replenishment, agent-margin-calculator, agent-pnl-analyzer, agent-product-radar, agent-supply-sentinel | 167 | `p2s-sg-review-f6db3367d0e21df2` |
| 5 | P0 | duplicate_edge | `domain:compliance` | agent-brand-guardian, agent-compliance-matrix, agent-epr-calculator, agent-margin-calculator, agent-xai-compliance-auditor | 34 | `p2s-sg-review-c37a9f4814c0f2d2` |
| 6 | P0 | duplicate_edge | `domain:nlp_voc` | agent-cs-triage, agent-margin-calculator, agent-pnl-analyzer, agent-return-analyzer, agent-voc-decoder | 34 | `p2s-sg-review-f0d82da8dfe276d7` |
| 7 | P0 | duplicate_edge | `domain:ab_testing` | agent-ad-attribution, agent-causal-pricing-advisor, agent-dml-counterfactual-pricing, agent-margin-calculator, agent-pnl-analyzer | 29 | `p2s-sg-review-193c0dbe46e93ccf` |
| 8 | P0 | duplicate_edge | `domain:operations_finance` | agent-ad-attribution, agent-brand-guardian, agent-compliance-matrix, agent-margin-calculator, agent-pnl-analyzer | 29 | `p2s-sg-review-f35df19016f90d0b` |
| 9 | P0 | duplicate_edge | `domain:logistics` | agent-ad-attribution, agent-geopolitical-risk, agent-margin-calculator, agent-pnl-analyzer, agent-voc-decoder | 21 | `p2s-sg-review-bdbecaae85f30b59` |
| 10 | P0 | duplicate_edge | `domain:advertising` | agent-account-guardian, agent-brand-guardian, agent-growth-diagnostics, agent-return-analyzer, agent-voc-decoder | 18 | `p2s-sg-review-c9be22105392c817` |
| 11 | P0 | duplicate_edge | `domain:visual_content` | agent-ad-attribution, agent-margin-calculator, agent-pnl-analyzer, agent-tiktok-content, agent-video-content-mas | 17 | `p2s-sg-review-11f2410da412653e` |
| 12 | P0 | duplicate_edge | `domain:visual_content` | agent-ad-attribution, agent-margin-calculator, agent-pnl-analyzer, agent-return-analyzer, agent-tiktok-content | 17 | `p2s-sg-review-8cd24ac7c566e411` |
| 13 | P0 | duplicate_edge | `domain:compliance` | agent-account-guardian, agent-brand-guardian, agent-cold-start-advisor, agent-epr-calculator, agent-xai-compliance-auditor | 16 | `p2s-sg-review-0032728ac2765184` |
| 14 | P0 | duplicate_edge | `domain:risk_fraud` | agent-account-guardian, agent-brand-guardian, agent-epr-calculator, agent-geopolitical-risk, agent-xai-compliance-auditor | 15 | `p2s-sg-review-5cefd70241e579d6` |
| 15 | P0 | duplicate_edge | `domain:compliance` | agent-account-guardian, agent-brand-guardian, agent-compliance-matrix, agent-epr-calculator, agent-xai-compliance-auditor | 11 | `p2s-sg-review-6a86165727e9a14d` |
| 16 | P0 | duplicate_edge | `domain:risk_fraud` | agent-account-guardian, agent-cs-triage, agent-pnl-analyzer, agent-return-analyzer, agent-voc-decoder | 11 | `p2s-sg-review-c5d2704734bff95c` |
| 17 | P0 | duplicate_edge | `domain:tag_engineering` | agent-festival-replenishment, agent-margin-calculator, agent-pnl-analyzer, agent-sku-tag-scanner, agent-supply-sentinel | 9 | `p2s-sg-review-e12ce354a01734d3` |
| 18 | P0 | duplicate_edge | `domain:compliance` | agent-brand-guardian, agent-compliance-matrix, agent-cs-triage, agent-epr-calculator, agent-xai-compliance-auditor | 8 | `p2s-sg-review-7587f751c59769ff` |
| 19 | P0 | duplicate_edge | `domain:supply_chain` | agent-competitor-radar, agent-festival-replenishment, agent-product-radar, agent-sku-tag-scanner | 167 | `p2s-sg-review-291047c39dffda24` |
| 20 | P0 | duplicate_edge | `domain:advertising` | agent-cold-start-advisor, agent-festival-replenishment, agent-product-radar, agent-xai-compliance-auditor | 167 | `p2s-sg-review-639e4716fb56e305` |
| 21 | P0 | duplicate_edge | `domain:time_series` | agent-causal-pricing-advisor, agent-festival-replenishment, agent-pricing-advisor, agent-product-radar | 167 | `p2s-sg-review-ee8e83d0b6dea99b` |
| 22 | P0 | duplicate_edge | `domain:supply_chain` | agent-festival-replenishment, agent-margin-calculator, agent-pnl-analyzer, agent-supply-sentinel | 140 | `p2s-sg-review-4fbe0619a53bbbe2` |
| 23 | P0 | duplicate_edge | `domain:search_traffic` | agent-ad-attribution, agent-margin-calculator, agent-search-mas-monitor, agent-voc-decoder | 116 | `p2s-sg-review-509c4d774927cf10` |
| 24 | P0 | duplicate_edge | `domain:nlp_voc` | agent-festival-replenishment, agent-product-radar, agent-supply-sentinel, agent-voc-decoder | 67 | `p2s-sg-review-16cb6bb611504632` |
| 25 | P0 | duplicate_edge | `domain:pricing` | agent-competitor-radar, agent-epr-calculator, agent-festival-replenishment, agent-supply-sentinel | 67 | `p2s-sg-review-a1565a31434e4818` |
| 26 | P0 | duplicate_edge | `domain:supply_chain` | agent-causal-pricing-advisor, agent-margin-calculator, agent-pnl-analyzer, agent-pricing-advisor | 36 | `p2s-sg-review-4d65bb159c3c2690` |
| 27 | P0 | duplicate_edge | `domain:nlp_voc` | agent-cs-triage, agent-pnl-analyzer, agent-return-analyzer, agent-voc-decoder | 34 | `p2s-sg-review-db44eb6e44bae965` |
| 28 | P0 | duplicate_edge | `domain:compliance` | agent-brand-guardian, agent-compliance-matrix, agent-epr-calculator, agent-listing-doctor | 31 | `p2s-sg-review-7859bef020451171` |
| 29 | P0 | duplicate_edge | `domain:nlp_voc` | agent-brand-guardian, agent-compliance-matrix, agent-epr-calculator, agent-voc-decoder | 31 | `p2s-sg-review-ca4082a0ae57b0be` |
| 30 | P0 | duplicate_edge | `domain:data_agent_llm` | agent-ad-attribution, agent-growth-diagnostics, agent-margin-calculator, agent-pnl-analyzer | 29 | `p2s-sg-review-b1514e086a860a1a` |
| 31 | P0 | duplicate_edge | `domain:compliance` | agent-account-guardian, agent-epr-calculator, agent-geopolitical-risk, agent-xai-compliance-auditor | 28 | `p2s-sg-review-19e4c54d35423a75` |
| 32 | P0 | duplicate_edge | `domain:causal_inference` | agent-account-guardian, agent-causal-pricing-advisor, agent-competitor-radar, agent-dml-counterfactual-pricing | 27 | `p2s-sg-review-8f5aa6d9749f2cdd` |
| 33 | P0 | duplicate_edge | `domain:logistics` | agent-ad-attribution, agent-margin-calculator, agent-pnl-analyzer, agent-return-analyzer | 21 | `p2s-sg-review-a6b9bd38aab0ec01` |
| 34 | P0 | duplicate_edge | `domain:operations_finance` | agent-ad-attribution, agent-cold-start-advisor, agent-margin-calculator, agent-pnl-analyzer | 21 | `p2s-sg-review-e6307af083818f7a` |
| 35 | P0 | duplicate_edge | `domain:risk_fraud` | agent-account-guardian, agent-ad-attribution, agent-margin-calculator, agent-pnl-analyzer | 21 | `p2s-sg-review-fb66bbf23812f021` |
| 36 | P0 | duplicate_edge | `domain:visual_content` | agent-ad-attribution, agent-margin-calculator, agent-pnl-analyzer, agent-tiktok-content | 20 | `p2s-sg-review-20f9008f602dfb8f` |
| 37 | P0 | duplicate_edge | `domain:tag_engineering` | agent-ad-attribution, agent-margin-calculator, agent-tiktok-content, agent-video-content-mas | 20 | `p2s-sg-review-4527c0e29a6079d2` |
| 38 | P0 | duplicate_edge | `domain:advertising` | agent-ad-attribution, agent-listing-doctor, agent-margin-calculator, agent-tiktok-content | 20 | `p2s-sg-review-c7b843277ce53e09` |
| 39 | P0 | duplicate_edge | `domain:advertising` | agent-ad-attribution, agent-brand-guardian, agent-margin-calculator, agent-tiktok-content | 20 | `p2s-sg-review-ed10149caa6dd5ef` |
| 40 | P0 | duplicate_edge | `domain:compliance` | agent-brand-guardian, agent-epr-calculator, agent-geopolitical-risk, agent-xai-compliance-auditor | 20 | `p2s-sg-review-ff6608d2a42909e3` |
| 41 | P0 | duplicate_edge | `domain:user_analytics` | agent-cs-triage, agent-growth-diagnostics, agent-return-analyzer, agent-voc-decoder | 18 | `p2s-sg-review-73d7f1efd7bc50a2` |
| 42 | P0 | duplicate_edge | `domain:visual_content` | agent-growth-diagnostics, agent-return-analyzer, agent-tiktok-content, agent-voc-decoder | 18 | `p2s-sg-review-7adb04cf24be2148` |
| 43 | P0 | duplicate_edge | `domain:pricing` | agent-competitor-radar, agent-epr-calculator, agent-listing-doctor, agent-search-mas-monitor | 17 | `p2s-sg-review-2e9165ed8863aa35` |
| 44 | P0 | duplicate_edge | `domain:compliance` | agent-brand-guardian, agent-compliance-matrix, agent-epr-calculator, agent-xai-compliance-auditor | 16 | `p2s-sg-review-658163dc6f8b17f0` |
| 45 | P0 | duplicate_edge | `domain:mas` | agent-growth-diagnostics, agent-listing-doctor, agent-search-mas-monitor, agent-video-content-mas | 15 | `p2s-sg-review-51164ac11ea131b9` |
| 46 | P0 | duplicate_edge | `domain:compliance` | agent-brand-guardian, agent-epr-calculator, agent-voc-decoder, agent-xai-compliance-auditor | 15 | `p2s-sg-review-81d28953401a64f6` |
| 47 | P0 | duplicate_edge | `domain:supply_chain` | agent-festival-replenishment, agent-margin-calculator, agent-pnl-analyzer, agent-supply-sentinel | 15 | `p2s-sg-review-d51c05831b43f4d6` |
| 48 | P0 | duplicate_edge | `domain:knowledge_graph` | agent-cs-triage, agent-pnl-analyzer, agent-return-analyzer, agent-voc-decoder | 14 | `p2s-sg-review-12f43c4dc2a5b3e8` |
| 49 | P0 | duplicate_edge | `domain:pricing` | agent-causal-pricing-advisor, agent-competitor-radar, agent-dml-counterfactual-pricing, agent-pricing-advisor | 14 | `p2s-sg-review-62cc0bea1d383fbf` |
| 50 | P0 | duplicate_edge | `domain:ai_humanities` | agent-causal-pricing-advisor, agent-dml-counterfactual-pricing, agent-pricing-advisor, agent-xai-compliance-auditor | 14 | `p2s-sg-review-e9684c405852e5a5` |
