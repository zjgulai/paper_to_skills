# P0-8D-R2 Skill Graph 关系 owner 审阅补充队列

- Graph build：`p2s-sg-9f821a9e25eb518d`
- Shadow evaluation：`p2s-sge-f81134186ca233fe`
- Evidence：`L2-fixture-or-dry-run`
- Queue SHA-256：`f55634c2ffba033379b5e705318ad7b0a339f04adf629d5ad41e73e6c765c428`
- 待 owner 裁决：3 项
- 边界：本队列不选择正确关系、不改边、不改 Skill；任何决定仍需独立 remediation 门禁。

## 汇总

| 类别 | 数量 |
|---|---:|
| 单关系与冻结标签不一致 | 1 |
| 同端点多关系/双向歧义 | 2 |

## 待裁决项

| Rank | Case | Issue | 端点 | 候选关系 | 冻结标签 | Owner route | Status |
|---:|---|---|---|---|---|---|---|
| 1 | `path-demand-quantile-to-safety-stock` | semantic_label_mismatch | `Skill-Demand-Quantile-Forecast` → `Skill-Safety-Stock-Replenishment` | extension | prerequisite | `03-时间序列` | pending_owner_review |
| 2 | `path-mmm-to-budget-optimizer` | multi_relation_ambiguity | `Skill-Identified-Bayesian-MMM` → `Skill-DARA-Agentic-MMM-Optimizer` | extension, prerequisite | prerequisite | `15-营销投放分析` | pending_owner_review |
| 3 | `path-auto-tagging-to-quality-kpi` | multi_relation_ambiguity | `Skill-Auto-Tagging-Pipeline-Rule-ML-LLM` → `Skill-Tag-Quality-Coverage-KPI` | extension, prerequisite | prerequisite | `24-标签工程` | pending_owner_review |

完整候选边、provenance、允许决策及空白 owner 字段以同目录 JSON/CSV 为准。
