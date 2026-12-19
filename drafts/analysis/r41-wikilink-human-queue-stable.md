# R41 人工裁定队列（wikilink/坏链余量）

> R44 状态更新（2026-12-19）：A 组已修 2 条（UCB-LDP、DeepAnalyze/OpenWorld），余 5 条全部指向已迁出的 `07-NLP-VOC`，维持人工队列；
> B 组已裁决 9 条（3 条改写 + 6 条旧拼写在库中已零残留、视为已消解），余 11 条按 ADR 红线 4 维持冻结在棘轮基线内。

## A. 坏 .md 相对链接 7 条（R40-X2 后全库实扫，2026-12-18）
目标卡全库不存在，改链需同时改链接文字，按 R40 规则留人工。

| 卡 | 现链 | 近名候选 |
|---|---|---|
| 09-DataAgent-LLM/Skill-Argos-Agentic-Anomaly-Detection.md | `](paper2skills-vault/07-NLP-VOC/Skill-AdaNEN-Streaming-Classifier.md)` | （无强候选，见 missing 72 清单） |
| 09-DataAgent-LLM/Skill-Argos-Agentic-Anomaly-Detection.md | `](paper2skills-vault/07-NLP-VOC/Skill-ALCHEmist-Weak-Supervision.md)` | （无强候选，见 missing 72 清单） |
| 09-DataAgent-LLM/Skill-DeepAnalyze-Autonomous-Data-Science-Agent.md | `](paper2skills-vault/07-NLP-VOC/Skill-AutoTag-SelfEvolving-Label-System.md)` | （无强候选，见 missing 72 清单） |
| 09-DataAgent-LLM/Skill-DeepAnalyze-Autonomous-Data-Science-Agent.md | `](paper2skills-vault/07-NLP-VOC/Skill-Aspect-Based-Sentiment-Analysis.md)` | （无强候选，见 missing 72 清单） |
| 09-DataAgent-LLM/Skill-DeepAnalyze-Autonomous-Data-Science-Agent.md | `](paper2skills-vault/07-NLP-VOC/Skill-OpenWorld-Class-Incremental-Learning.md)` | （无强候选，见 missing 72 清单） |
| 06-增长模型/Skill-UCB-LDP-Dynamic-Pricing.md | `](Skill-Customer-LTV-Prediction.md)` | （无强候选，见 missing 72 清单） |
| 05-推荐系统/Skill-NeuralNDCG-Learning-to-Rank.md | `](paper2skills-vault/07-NLP-VOC/Skill-REVISION-无点击意图挖掘.md)` | （无强候选，见 missing 72 清单） |

## B. R39 ambiguous 20 个悬空目标（候选已列，选一并改链 / 判不立）

R44 改写 3 条：Skill-知识蒸馏→Skill-Graph-Knowledge-Distillation-Recommendation、Skill-Marketing-Attribution→Skill-DataAgent-Marketing-Attribution、Skill-Sparse-Matrix-Optimization→Skill-Sparse-Matrix-Completion。
R44 实扫零残留（前轮已消解）6 条：Skill-Churn-Prediction、Skill-Competitive-Price-Intelligence、Skill-Time-Series-Decomposition、Skill-时间序列预测、Skill-Data-Collection-Pipeline、Skill-Real-Time-Inventory-Sync。

| 悬空目标 | 候选 |
|---|---|
| Skill-Agent-Task-Classification | Skill-HTS-Agentic-Tariff-Classification、Skill-HTS-Tariff-Classification、Skill-NLP-Text-Classification |
| Skill-Churn-Prediction | Skill-CC-OR-Net-LTV-Prediction、Skill-Customer-Churn-Prediction、Skill-Uplift-Churn-Prediction |
| Skill-Competitive-Price-Intelligence | Skill-Competitor-Price-Intelligence、Skill-Competitor-Product-Intelligence、Skill-MAS-Competitive-Intelligence-Agent |
| Skill-Cross-Border-Logistics-Data-Integration | Skill-Cross-Border-Logistics-Routing、Skill-CrossBorder-Logistics-Mode-Selection |
| Skill-Customer-Complaint-Prediction | Skill-Consumer-Complaint-Recall-Prediction、Skill-Customer-Churn-Prediction、Skill-Customer-Lifetime-Value-Prediction |
| Skill-Data-Collection-Pipeline | Skill-Data-Collection-Agent-Pipeline、Skill-LLM-Data-Annotation-Pipeline |
| Skill-FBA-Inventory-Optimization | Skill-DRL-Inventory-Optimization、Skill-Inventory-Financing-Optimization |
| Skill-Inventory-Demand-Forecasting | Skill-Category-Trend-Forecasting、Skill-Inventory-Demand-Sensing |
| Skill-Inventory-Management | Skill-Agentic-Memory-Management、Skill-Inventory-Aging-Cost-Management |
| Skill-Inventory-Management-AI | Skill-Agentic-Memory-Management、Skill-Inventory-Aging-Cost-Management |
| Skill-Inventory-Positioning-Optimization | Skill-DRL-Inventory-Optimization、Skill-Inventory-Financing-Optimization、Skill-Inventory-Positioning-Multi-DC |
| Skill-LLM-Token-Optimization | Skill-ML-Model-Serving-Optimization、Skill-Markdown-Optimization、Skill-SLM-Tool-Calling-Optimization |
| Skill-Marketing-Attribution | Skill-DataAgent-Marketing-Attribution、Skill-Tag-Driven-Marketing-Attribution |
| Skill-Real-Time-Inventory-Sync | Skill-Ad-Spend-Inventory-Sync、Skill-Multi-Channel-Inventory-Sync、Skill-Real-Time-Inventory-Event-Stream |
| Skill-Sparse-Matrix-Optimization | Skill-Hyperparameter-Optimization、Skill-SERP-Feature-Optimization、Skill-Sparse-Matrix-Completion |
| Skill-Supply-Chain-Finance-Optimization | Skill-Supply-Chain-Finance-Risk-Modeling、Skill-Supply-Chain-Finance-Risk-Tag、Skill-Supply-Chain-Working-Capital-Optimization |
| Skill-Supply-Chain-Risk-Agent | Skill-Supply-Chain-Carbon-Risk-GCN、Skill-Supply-Chain-Finance-Risk-Tag |
| Skill-Time-Series-Decomposition | Skill-STL-Seasonal-Decomposition、Skill-Time-Series-Forecasting |
| Skill-时间序列预测 | Skill-Causal-Time-Series-Forecasting-GCF、Skill-Time-Series-Forecasting |
| Skill-知识蒸馏 | Skill-Graph-Knowledge-Distillation-Recommendation、Skill-ML-Model-Serving-Optimization、Skill-Agent-Knowledge-Distillation-SOP |

## C. R39 missing 72 个目标（多数无文献族，按 ADR 红线 4 不立题；此表仅作核对清单）

- Skill-...
- Skill-API-Rate-Limit-Optimization
- Skill-API-Rate-Limiting-and-Quota
- Skill-Adaptive-Chunk-Size-Optimization
- Skill-Agent-Task-Classification
- Skill-Anomaly-Detection-Ensemble
- Skill-Aspect-Sentiment-Analysis
- Skill-Attention-Mechanism-Interpretability
- Skill-Automation-Bias-Detection
- Skill-BERT-Masked-Language-Model
- Skill-Bayesian-Statistics-for-E-commerce
- Skill-Binary-Classification-Fundamentals
- Skill-Collaborative-Filtering-Basics
- Skill-Consumer-Carbon-Preference
- Skill-Content-Based-Filtering
- Skill-Coreference-Resolution
- Skill-Correlation-Causation-Distinction
- Skill-Cost-Sensitive-Learning
- Skill-Cross-Border-Logistics-Data-Integration
- Skill-Cross-Border-Risk-Management
- Skill-Customer-Complaint-Prediction
- Skill-Data-Cleaning-for-Ecommerce
- Skill-Data-Preprocessing-and-Cleaning
- Skill-Data-Preprocessing-for-ML
- Skill-Demand-Forecasting-LSTM
- Skill-Differential-Privacy-Fundamentals
- Skill-Differential-Privacy-Mechanisms
- Skill-Dynamic-Pricing-Cultural-Sensitivity
- Skill-Dynamic-Pricing-For-UGC-Content
- Skill-Dynamic-Pricing-Logistics-Cost
- Skill-E5-通用嵌入
- Skill-Emotion-Aware-LTV-Prediction
- Skill-Encrypted-Data-Matching-Fundamentals
- Skill-Ensemble-Methods-for-Imbalanced-Data
- Skill-Event-Graph-Construction
- Skill-Feature-Extraction-For-Content
- Skill-Function-Signature-Parsing
- Skill-Granger-Causality
- Skill-Growth-Hacking-Experimentation
- Skill-Homomorphic-Encryption-For-（第 755 行）
- Skill-Homomorphic-Encryption-Recommendation
- Skill-Insight-Extraction-from-Multimodal-Data
- Skill-LLaMA-多语言适配
- Skill-Marketing-Campaign-Optimization
- Skill-Multi-Model-Fallback-Strategy
- Skill-Multi-Platform-Content-Sync
- Skill-Multilingual-Content-Moderation
- Skill-OpenAPI-Documentation-Generation
- Skill-Product-Quantization-Vector-Compression
- Skill-Production-Quality-Tag-Writeback
- Skill-Regex-Pattern-Matching
- Skill-Review-Data-Standardization
- Skill-Rider-Reputation-System
- Skill-Self-Query-Metadata-Filter
- Skill-Semantic-Preservation-Verification
- Skill-Sparse-Matrix-Optimization
- Skill-Staggered-DiD与异质性处理效应
- Skill-Stationarity-Testing
- Skill-Streaming-VOC-Mining
- Skill-Supervised-Learning-Fundamentals
- Skill-Supply-Chain-RLHF-Preference-Align
- Skill-Supply-Chain-Visibility
- Skill-Temporal-Dynamics-Recommendation
- Skill-Temporal-Relation-Extraction
- Skill-Token-Importance-Scoring
- Skill-Transformer-Encoder
- Skill-User-Engagement-Prediction
- Skill-User-Segmentation-Global-Markets
- Skill-Zero-Bid-Traffic-Hijacking
- Skill-事件研究法（Event Study）
- Skill-消费者评论NLP预处理与分词
- Skill-贝叶斯统计
