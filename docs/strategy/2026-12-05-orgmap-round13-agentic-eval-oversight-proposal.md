---
title: Round 13 Agent 评估验证与人机监督前沿萃取方案
doc_type: analysis
module: orgmap
topic: agentic-evaluation-verification-oversight
status: approved
created: 2026-12-05
updated: 2026-12-05
owner: self
source: human+ai
---

# Round 13：Agent 评估·验证·人机监督前沿萃取方案

- **基线**：Round 12 本地闭环后 `skill_pages = 1480`，尚未提交、推送或部署。
- **库存缺口**：`oversight` 全库 0 张、`rubric` 0 张、`verifier` 可靠性 1 张、LLM-as-judge 元评估 1 张、handoff 1 张。画布机制最薄的两个节点是 `C-017 承接资格`（2 张显式）和 `C-054 阶段验证`（5 张显式）；薄弱席位 `AGT-005 守衡`（内控审计，5 张主属）与 `AGT-049 稳行` 直接受益。
- **dogfood 价值**：paper_to_skills 自身的卡片验证流水线使用 LLM 裁判/验证器；评估器可靠性是本项目元能力。
- **业务桥**：母婴跨境组织的高风险动作（退款、付款、结算、改价、上架）都是不可逆事务，弃权、验证、证据新鲜度、事务完整性和人机承接资格是上线前置条件。
- **目标**：新增 10 张非重复 Skill 卡（`1480 -> 1490`），形成「评估场—验证器—裁判可靠性—人机监督」四位一体的验收能力层。

## 选题清单

| Skill ID | 域目录 | 机制 | 席位 | 主文献 |
|---|---|---|---|---|
| `Skill-Enterprise-Transactional-Agent-Reliability-Gym` | `16-智能体工程` | `C-054/C-016` | `AGT-049, AGT-005` | `arxiv:2612.01881` |
| `Skill-Agent-Error-Recovery-Checkpoint-Harness` | `16-智能体工程` | `C-054/C-055` | `AGT-049, AGT-048` | `arxiv:2611.31586` |
| `Skill-Agent-Autonomy-Completion-Eligibility-Bench` | `10-MAS` | `C-017/C-054` | `AGT-048, AGT-049` | `arxiv:2612.01122` |
| `Skill-Risk-Aware-Abstention-Evidence-Freshness-Gate` | `19-风控反欺诈` | `C-017/C-016` | `AGT-005, AGT-049` | `arxiv:2612.05236` |
| `Skill-Verifier-Judgment-Transport-Provenance-Gate` | `09-DataAgent-LLM` | `C-054/C-051` | `AGT-005, AGT-048` | `arxiv:2611.18471` |
| `Skill-LLM-Judge-Semantic-Faithfulness-Probe` | `09-DataAgent-LLM` | `C-054/C-040` | `AGT-005, AGT-048` | `arxiv:2611.25588` |
| `Skill-Consensus-Sensitive-Judge-Human-Ceiling-Eval` | `12-ML基础` | `C-054/C-040` | `AGT-005, AGT-045` | `arxiv:2611.40719` |
| `Skill-Evidence-Certificate-Agent-Verifier-Pipeline` | `16-智能体工程` | `C-054/C-007/008` | `AGT-049, AGT-005` | `arxiv:2611.34132` |
| `Skill-Intervention-Value-Oversight-Routing` | `10-MAS` | `C-017/C-055` | `AGT-049, AGT-048` | `arxiv:2606.21399` |
| `Skill-Oversight-Timing-Authority-Alignment-Design` | `11-AI人文` | `C-017/C-016` | `AGT-048, AGT-004` | `arxiv:2604.04918` |

## 文献选择口径

- 10 篇均为 2026 年论文或预印本；4 篇为 2026-11/12 最新条目，2 篇为 2026-12-01 之后。
- 优先选择有受控实验、真实人类被试、公开代码或确定性状态评估的研究；立场文不单独萃卡。
- 排除 RLVR/PRM 训练向论文（偏离业务萃取用途）、机器人/具身方向、纯立场文。
- 备选池：Oversight Capacity `2606.08919`、AGIBenchmark `2611.40700`、Agents-are-systems `2610.01618`、RAR2 `2611.39795`、RubricRobustness `2612.05184`；主选全文不满足证据门槛时按序替换。
- 去重：13 个候选 arXiv ID 在库存正文与证据包均无命中。

## 决策

- 不扩充 `biz_nodes_catalog.yaml`，不改变 53 席位和 HR-5。
- 每张卡必须绑定席位、画布机制、真实论文证据、五段式正文和可复现代码模板。
- 可运行代码继续内嵌卡片 ③，不创建独立 `paper2skills-code` 包；该口径写入每个 `bundle-manifest.json`。
- 本轮只做本地闭环；提交、推送、部署与线上核验另行授权。
