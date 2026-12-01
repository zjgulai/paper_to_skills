# P0-8C Skill Graph owner 审阅队列

- Graph build：`p2s-sg-4f69e8ecba20bffe`
- Evidence：`L2-fixture-or-dry-run`
- Queue SHA-256：`1de424a7d8df42de00f1cb11f35d7098039fa16a294bf15ab9fc9f2f25c45f63`
- 待审阅项：3174
- 边界：只读候选；不授权自动删除、合并或修改 Skill，逐项决定后仍需独立执行门禁。

## 问题汇总

| 类别 | 原始行/文件 | 审阅项 |
|---|---:|---:|
| duplicate edge | 2890 | 2792 |
| self-loop | 21 | 12 |
| dangling endpoint | 494 | 352 |
| legacy content conflict | 18 | 18 |

## 优先级

P0 仅表示被 Agent 定义引用；P1 表示未被 Agent 引用但在 Runtime Graph 中有连接；P2 表示两者均无。中心性只用于排队，不证明关系正确。

| Priority | 数量 |
|---|---:|
| P0 | 1562 |
| P1 | 1612 |
| P2 | 0 |

## Owner 路由

| Owner | 数量 |
|---|---:|
| `domain:supply_chain` | 364 |
| `domain:knowledge_graph` | 261 |
| `domain:llm_agent_engineering` | 217 |
| `domain:mas` | 209 |
| `domain:tag_engineering` | 150 |
| `domain:growth_model` | 149 |
| `domain:ai_humanities` | 127 |
| `domain:advertising` | 125 |
| `domain:user_analytics` | 119 |
| `domain:ml_fundamentals` | 113 |
| `domain:logistics` | 108 |
| `domain:recommendation` | 108 |
| `domain:risk_fraud` | 99 |
| `domain:ab_testing` | 96 |
| `domain:causal_inference` | 96 |
| `domain:time_series` | 95 |
| `domain:nlp_voc` | 94 |
| `domain:search_traffic` | 93 |
| `domain:marketing` | 86 |
| `domain:data_collection` | 79 |
| `domain:visual_content` | 78 |
| `domain:compliance` | 76 |
| `domain:data_agent_llm` | 76 |
| `domain:pricing` | 74 |
| `domain:operations_finance` | 71 |
| `cross-domain:ab_testing+supply_chain` | 1 |
| `cross-domain:advertising+knowledge_graph` | 1 |
| `cross-domain:advertising+nlp_voc` | 1 |
| `cross-domain:advertising+supply_chain` | 1 |
| `cross-domain:advertising+tag_engineering` | 1 |
| `cross-domain:advertising+user_analytics` | 1 |
| `cross-domain:compliance+growth_model` | 1 |
| `cross-domain:data_agent_llm+mas` | 1 |
| `cross-domain:growth_model+nlp_voc` | 1 |
| `cross-domain:knowledge_graph+llm_agent_engineering` | 1 |
| `cross-domain:user_analytics+visual_content` | 1 |

## 前 50 项

完整队列以同目录 JSON 为准；本表仅用于首轮分派。

| Rank | Priority | Issue | Owner | Agent | Degree | Review ID |
|---:|---|---|---|---|---:|---|
| 1 | P0 | duplicate_edge | `domain:operations_finance` | agent-brand-guardian, agent-compliance-matrix, agent-epr-calculator, agent-geopolitical-risk, agent-pnl-analyzer, agent-xai-compliance-auditor | 16 | `p2s-sg-review-6ae1889dc6574984` |
| 2 | P0 | duplicate_edge | `domain:supply_chain` | agent-festival-replenishment, agent-margin-calculator, agent-pnl-analyzer, agent-product-radar, agent-supply-sentinel | 133 | `p2s-sg-review-9260a96af32eadbf` |
| 3 | P0 | duplicate_edge | `domain:nlp_voc` | agent-cs-triage, agent-margin-calculator, agent-pnl-analyzer, agent-return-analyzer, agent-voc-decoder | 34 | `p2s-sg-review-2a8b8c0260a574ec` |
| 4 | P0 | duplicate_edge | `domain:compliance` | agent-brand-guardian, agent-compliance-matrix, agent-epr-calculator, agent-margin-calculator, agent-xai-compliance-auditor | 34 | `p2s-sg-review-d6d04d7d1f79254b` |
| 5 | P0 | duplicate_edge | `domain:operations_finance` | agent-ad-attribution, agent-brand-guardian, agent-compliance-matrix, agent-margin-calculator, agent-pnl-analyzer | 29 | `p2s-sg-review-5ba0dd612301d286` |
| 6 | P0 | duplicate_edge | `domain:ab_testing` | agent-ad-attribution, agent-causal-pricing-advisor, agent-dml-counterfactual-pricing, agent-margin-calculator, agent-pnl-analyzer | 29 | `p2s-sg-review-d02e30cbf8c105d3` |
| 7 | P0 | duplicate_edge | `domain:logistics` | agent-ad-attribution, agent-geopolitical-risk, agent-margin-calculator, agent-pnl-analyzer, agent-voc-decoder | 21 | `p2s-sg-review-0d60a120d8c6f6c9` |
| 8 | P0 | duplicate_edge | `domain:advertising` | agent-account-guardian, agent-brand-guardian, agent-growth-diagnostics, agent-return-analyzer, agent-voc-decoder | 18 | `p2s-sg-review-a03b1d0213c124e5` |
| 9 | P0 | duplicate_edge | `domain:visual_content` | agent-ad-attribution, agent-margin-calculator, agent-pnl-analyzer, agent-tiktok-content, agent-video-content-mas | 17 | `p2s-sg-review-b3e5764d93598cb2` |
| 10 | P0 | duplicate_edge | `domain:visual_content` | agent-ad-attribution, agent-margin-calculator, agent-pnl-analyzer, agent-return-analyzer, agent-tiktok-content | 17 | `p2s-sg-review-d906fa079c5ce50d` |
| 11 | P0 | duplicate_edge | `domain:compliance` | agent-account-guardian, agent-brand-guardian, agent-cold-start-advisor, agent-epr-calculator, agent-xai-compliance-auditor | 16 | `p2s-sg-review-0aa78c4074c0e9da` |
| 12 | P0 | duplicate_edge | `domain:risk_fraud` | agent-account-guardian, agent-brand-guardian, agent-epr-calculator, agent-geopolitical-risk, agent-xai-compliance-auditor | 15 | `p2s-sg-review-4f52b1c013fee532` |
| 13 | P0 | duplicate_edge | `domain:risk_fraud` | agent-account-guardian, agent-cs-triage, agent-pnl-analyzer, agent-return-analyzer, agent-voc-decoder | 11 | `p2s-sg-review-19a06eb070e4499d` |
| 14 | P0 | duplicate_edge | `domain:compliance` | agent-account-guardian, agent-brand-guardian, agent-compliance-matrix, agent-epr-calculator, agent-xai-compliance-auditor | 11 | `p2s-sg-review-95e483b146df12a0` |
| 15 | P0 | duplicate_edge | `domain:tag_engineering` | agent-festival-replenishment, agent-margin-calculator, agent-pnl-analyzer, agent-sku-tag-scanner, agent-supply-sentinel | 9 | `p2s-sg-review-9655631252ebf721` |
| 16 | P0 | duplicate_edge | `domain:compliance` | agent-brand-guardian, agent-compliance-matrix, agent-cs-triage, agent-epr-calculator, agent-xai-compliance-auditor | 8 | `p2s-sg-review-566a72f14a451d7e` |
| 17 | P0 | duplicate_edge | `domain:supply_chain` | agent-festival-replenishment, agent-margin-calculator, agent-pnl-analyzer, agent-supply-sentinel | 136 | `p2s-sg-review-3b3371de56f2a76b` |
| 18 | P0 | duplicate_edge | `domain:supply_chain` | agent-competitor-radar, agent-festival-replenishment, agent-product-radar, agent-sku-tag-scanner | 133 | `p2s-sg-review-947dc318d87c6dcb` |
| 19 | P0 | duplicate_edge | `domain:time_series` | agent-causal-pricing-advisor, agent-festival-replenishment, agent-pricing-advisor, agent-product-radar | 133 | `p2s-sg-review-b1435d59a7a9e6b3` |
| 20 | P0 | duplicate_edge | `domain:search_traffic` | agent-ad-attribution, agent-margin-calculator, agent-search-mas-monitor, agent-voc-decoder | 116 | `p2s-sg-review-e8a6b9887f37f536` |
| 21 | P0 | duplicate_edge | `domain:nlp_voc` | agent-festival-replenishment, agent-product-radar, agent-supply-sentinel, agent-voc-decoder | 66 | `p2s-sg-review-6dc1efb9a839785c` |
| 22 | P0 | duplicate_edge | `domain:pricing` | agent-competitor-radar, agent-epr-calculator, agent-festival-replenishment, agent-supply-sentinel | 66 | `p2s-sg-review-f0c669504736c2e9` |
| 23 | P0 | duplicate_edge | `domain:supply_chain` | agent-causal-pricing-advisor, agent-margin-calculator, agent-pnl-analyzer, agent-pricing-advisor | 36 | `p2s-sg-review-a2c6a497106e2511` |
| 24 | P0 | duplicate_edge | `domain:nlp_voc` | agent-cs-triage, agent-pnl-analyzer, agent-return-analyzer, agent-voc-decoder | 34 | `p2s-sg-review-b481cfc3a76435e1` |
| 25 | P0 | duplicate_edge | `domain:compliance` | agent-brand-guardian, agent-compliance-matrix, agent-epr-calculator, agent-listing-doctor | 30 | `p2s-sg-review-6db796c1e8e49e6c` |
| 26 | P0 | duplicate_edge | `domain:nlp_voc` | agent-brand-guardian, agent-compliance-matrix, agent-epr-calculator, agent-voc-decoder | 30 | `p2s-sg-review-83bcae46ca7b6ea7` |
| 27 | P0 | duplicate_edge | `domain:data_agent_llm` | agent-ad-attribution, agent-growth-diagnostics, agent-margin-calculator, agent-pnl-analyzer | 29 | `p2s-sg-review-93a7c93e96be1482` |
| 28 | P0 | duplicate_edge | `domain:causal_inference` | agent-account-guardian, agent-causal-pricing-advisor, agent-competitor-radar, agent-dml-counterfactual-pricing | 26 | `p2s-sg-review-4c8799f4b22766e3` |
| 29 | P0 | duplicate_edge | `domain:risk_fraud` | agent-account-guardian, agent-ad-attribution, agent-margin-calculator, agent-pnl-analyzer | 21 | `p2s-sg-review-04eccf08675f898e` |
| 30 | P0 | duplicate_edge | `domain:operations_finance` | agent-ad-attribution, agent-cold-start-advisor, agent-margin-calculator, agent-pnl-analyzer | 21 | `p2s-sg-review-72f4a133f9762639` |
| 31 | P0 | duplicate_edge | `domain:logistics` | agent-ad-attribution, agent-margin-calculator, agent-pnl-analyzer, agent-return-analyzer | 21 | `p2s-sg-review-a21eebfa7f780929` |
| 32 | P0 | duplicate_edge | `domain:visual_content` | agent-ad-attribution, agent-margin-calculator, agent-pnl-analyzer, agent-tiktok-content | 20 | `p2s-sg-review-4991aa6715ae36fd` |
| 33 | P0 | duplicate_edge | `domain:compliance` | agent-brand-guardian, agent-epr-calculator, agent-geopolitical-risk, agent-xai-compliance-auditor | 19 | `p2s-sg-review-6dea60f3c4b35ca7` |
| 34 | P0 | duplicate_edge | `domain:tag_engineering` | agent-ad-attribution, agent-margin-calculator, agent-tiktok-content, agent-video-content-mas | 18 | `p2s-sg-review-02f576e62122626f` |
| 35 | P0 | duplicate_edge | `domain:visual_content` | agent-growth-diagnostics, agent-return-analyzer, agent-tiktok-content, agent-voc-decoder | 18 | `p2s-sg-review-4f8978dd72a78565` |
| 36 | P0 | duplicate_edge | `domain:user_analytics` | agent-cs-triage, agent-growth-diagnostics, agent-return-analyzer, agent-voc-decoder | 18 | `p2s-sg-review-66e935eab46fbcc9` |
| 37 | P0 | duplicate_edge | `domain:advertising` | agent-ad-attribution, agent-listing-doctor, agent-margin-calculator, agent-tiktok-content | 18 | `p2s-sg-review-6c4201c7a3f45699` |
| 38 | P0 | duplicate_edge | `domain:advertising` | agent-ad-attribution, agent-brand-guardian, agent-margin-calculator, agent-tiktok-content | 18 | `p2s-sg-review-935fe7fb1f869ce2` |
| 39 | P0 | duplicate_edge | `domain:pricing` | agent-competitor-radar, agent-epr-calculator, agent-listing-doctor, agent-search-mas-monitor | 17 | `p2s-sg-review-85ca0e6056bbbf10` |
| 40 | P0 | duplicate_edge | `domain:compliance` | agent-brand-guardian, agent-compliance-matrix, agent-epr-calculator, agent-xai-compliance-auditor | 16 | `p2s-sg-review-986d491ba957eeb6` |
| 41 | P0 | duplicate_edge | `domain:mas` | agent-growth-diagnostics, agent-listing-doctor, agent-search-mas-monitor, agent-video-content-mas | 15 | `p2s-sg-review-462a90fa4ccfee24` |
| 42 | P0 | duplicate_edge | `domain:supply_chain` | agent-festival-replenishment, agent-margin-calculator, agent-pnl-analyzer, agent-supply-sentinel | 15 | `p2s-sg-review-99edee3c6016ba81` |
| 43 | P0 | duplicate_edge | `domain:compliance` | agent-brand-guardian, agent-epr-calculator, agent-voc-decoder, agent-xai-compliance-auditor | 15 | `p2s-sg-review-faf39f6786125689` |
| 44 | P0 | duplicate_edge | `domain:ai_humanities` | agent-causal-pricing-advisor, agent-dml-counterfactual-pricing, agent-pricing-advisor, agent-xai-compliance-auditor | 14 | `p2s-sg-review-064db58a2e79db5c` |
| 45 | P0 | duplicate_edge | `domain:knowledge_graph` | agent-cs-triage, agent-pnl-analyzer, agent-return-analyzer, agent-voc-decoder | 14 | `p2s-sg-review-8e7ceadc4e9d9daa` |
| 46 | P0 | duplicate_edge | `domain:pricing` | agent-causal-pricing-advisor, agent-competitor-radar, agent-dml-counterfactual-pricing, agent-pricing-advisor | 14 | `p2s-sg-review-f8e049a170631712` |
| 47 | P0 | duplicate_edge | `domain:compliance` | agent-brand-guardian, agent-compliance-matrix, agent-epr-calculator, agent-xai-compliance-auditor | 13 | `p2s-sg-review-58416de97d5c7d57` |
| 48 | P0 | duplicate_edge | `domain:ml_fundamentals` | agent-dml-counterfactual-pricing, agent-festival-replenishment, agent-product-radar, agent-supply-sentinel | 13 | `p2s-sg-review-a195a7026f174cf5` |
| 49 | P0 | duplicate_edge | `domain:causal_inference` | agent-compliance-matrix, agent-dml-counterfactual-pricing, agent-epr-calculator, agent-xai-compliance-auditor | 13 | `p2s-sg-review-cce9d5a3d56d06ea` |
| 50 | P0 | duplicate_edge | `domain:logistics` | agent-cs-triage, agent-pnl-analyzer, agent-return-analyzer, agent-voc-decoder | 12 | `p2s-sg-review-5fd7cd1ae8cd490e` |
