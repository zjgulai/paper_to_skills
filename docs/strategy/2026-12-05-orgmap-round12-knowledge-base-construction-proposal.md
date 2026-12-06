---
title: Round 12 知识库构建与知识演化前沿萃取方案
doc_type: analysis
module: orgmap
topic: knowledge-base-construction-evolution
status: approved
created: 2026-12-05
updated: 2026-12-05
owner: self
source: human+ai
---

# Round 12：知识库构建与知识演化前沿萃取方案

- **基线**：Round 11 本地闭环后 `skill_pages = 1470`，尚未提交、推送或部署。
- **用户硬约束**：本轮必须增加“知识库的构建”选题，并优先使用更新、更近的论文或研究。
- **库存缺口**：现有知识类资产偏 RAG 检索、版本控制、去重、权限和增量维护；`Knowledge-Construction`、`Graph-Construction`、`Entity-Linking` 基本为空，`Knowledge-Base` 仅 1 张。缺口不是“再补一张 RAG 卡”，而是补上从语料、专家、实验和记忆到结构化知识库的构建上游。
- **事实校正**：仓库中不存在 `C-052` 节点；`/experts/` 的 `C-050..056` 是聚合展示标签。Round 12 的真实靶点是 `C-051` 知识维护的构建上游、`C-050` 候选形成、`C-054` 验证和 `C-055/056` 使用演化。
- **目标**：新增 10 张非重复 Skill 卡（`1470 -> 1480`），形成“构建—验证—扩展—演化—安全”闭环。

## 选题清单

| Skill ID | 域目录 | 机制 | 席位 | 主文献 |
|---|---|---|---|---|
| `Skill-LLM-Native-Disambiguated-KB-Construction` | `08-知识图谱` | `C-051/C-040` | `AGT-045, AGT-048` | `arxiv:2608.03729` |
| `Skill-Ontology-Grounded-Neuro-Symbolic-KG-Construction` | `08-知识图谱` | `C-051/C-054` | `AGT-045, AGT-048` | `arxiv:2612.04731` |
| `Skill-Temporal-Financial-KG-Construction-Quality-Gate` | `23-运营财务` | `C-007/008/C-040` | `AGT-040, AGT-046` | `arxiv:2611.27835` |
| `Skill-Enterprise-Corpus-Skill-Navigation-Compiler` | `16-智能体工程` | `C-051/C-053` | `AGT-048, AGT-047` | `arxiv:2604.14572` |
| `Skill-Ontology-Guided-Enterprise-Analytics-Feedback-Loop` | `12-ML基础` | `C-040/C-051` | `AGT-045, AGT-003` | `arxiv:2610.23317` |
| `Skill-Ontology-Learning-Benchmark-Evaluation-Harness` | `08-知识图谱` | `C-054/C-051` | `AGT-048, AGT-045` | `arxiv:2607.01977` |
| `Skill-Expert-Review-Knowledge-Expansion-RoA-Gate` | `08-知识图谱` | `C-050/C-054` | `AGT-048, AGT-005` | `arxiv:2609.04442` |
| `Skill-Provenance-Preserving-Knowledge-Experiment-Loop` | `22-数据采集工程` | `C-050/C-051/C-055` | `AGT-048, AGT-003` | `arxiv:2611.29255` |
| `Skill-Machine-Checked-Agent-Memory-Integrity-Gate` | `19-风控反欺诈` | `C-016/C-055/056` | `AGT-050, AGT-049` | `arxiv:2610.28987` |
| `Skill-Semantic-Boundary-Agent-Memory-Evolution` | `16-智能体工程` | `C-050/C-055/056` | `AGT-048, AGT-049` | `arxiv:2612.05645` |

## 文献选择口径

- 10 篇均为 2026 年论文或预印本，其中 `2612.04731` 与 `2612.05645` 为 2026-12 月最新条目。
- 优先选择有 benchmark、系统实验、形式化验证、代码 artifact 或真实部署迹象的研究；综述不单独萃卡。
- `2609.31663` 因 arXiv 管理员移除权利/许可版本而排除；纯 RAG 检索论文因库存饱和不优先。
- PatternBloom、OntoAxiom、Elenchus、ArcRAG 放入备选池；主选论文全文不满足证据门槛时才替换。

## 决策

- 不扩充 `biz_nodes_catalog.yaml`，不改变 53 席位和 HR-5。
- 每张卡必须绑定席位、画布机制、真实论文证据、五段式正文和可复现代码模板。
- 可运行代码继续内嵌卡片 ③，不创建独立 `paper2skills-code` 包；该口径写入每个 `bundle-manifest.json`。
- 本轮只做本地闭环；提交、推送、部署与线上核验另行授权。
