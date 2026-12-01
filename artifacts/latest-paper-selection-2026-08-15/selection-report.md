# 2026 最新 Paper-to-Skill 首候选研究报告

## Executive Summary

本轮检索以“能否直接增强 paper2skills 的证据型业务诊断”为主线，而不是按论文热度或模型规模排序。检索覆盖 2025-11 至 2026-08 的 12 篇一手论文和 1 个作者公开代码仓库，重点比较任务可验证性、引用真实性、错误信息抵抗、行动克制、业务分析状态与工程复现难度。最新一批研究形成了一个一致信号：长报告、更多检索和流畅引用都不能单独证明诊断可靠；系统必须把任务拆成可核验单元，在中间状态持续校验来源，并在条件不足时拒绝行动。[1] [3] [4] [5]

首候选确定为 **From Simple QA to Deep Research: A Verifiable Benchmark Constructed through Iterative Task Evolution**（arXiv:2608.02163v1，2026-08-03）。论文用 Explorer–Formalizer–Challenger 循环把开放问题转成证据节点与分析节点构成的 DAG；每个节点带可独立核验的 checkpoint，并由 DAG 反向传播权重生成 pointwise rubric。[1] 作者仓库公开了任务演进、DAG/rubric 和奖励计算实现。[2] 这一结构与当前产品主线“业务问题 → 证据计划 → 数据缺口 → 可复核诊断”高度同构，同时本库未发现论文 ID、标题或 TaskEvolving 的既有实现。

本轮评分结论是 `9.16/10`，超过 `7/10` 萃取门槛。该分数是项目侧选题判断，不是论文结果。业务 ROI、诊断准确率和生产效果仍为 L0 假设；候选只进入本地、同 ID、串行的 extracted → reviewed 门禁，不触发同步、部署或在线 Agent。

**Primary Recommendation:** 冻结候选 ID `p2s-2608.02163-verifiable-diagnosis-dag-v1`，以“可验证诊断 DAG”而非“自动深度研究 Agent”为 Skill 边界执行首个 v1 Claim Ledger 萃取。

**Confidence Level:** 中高。论文方法、实验和代码可由一手来源核验；从研究基准构造迁移到母婴跨境诊断仍需本地 fixture 与后续真实试点证据。

## Introduction

### Research Question

在 paper2skills 已完成证据台账、失败关闭与网站可信表面修复后，哪一篇最新论文最适合成为第一个真实的 v1 Paper-to-Skill 候选，并能对网站核心诊断链路产生最大结构性增益？

### Scope & Methodology

范围限定为 2025-11 至 2026-08 的深度研究、证据验证、Agent 克制和业务分析论文。纳入条件为：有原创方法、有实验、有足够明确的实现路径、可在六个月内转化为本地 Python 决策组件，并与“证据型诊断”直接相关。综述、纯立场文和无实验理论文被排除。

检索只以 arXiv 论文页、arXiv HTML 正文和作者从论文公开的 GitHub 仓库作为论文事实的一手来源。项目适配度来自当前本地站点契约、Claim Ledger 和图谱扫描，是项目侧推断。图谱扫描解析 1373 个节点并返回 580 个原始缺口；人工复核发现高频缺口中存在别名噪声，例如 `Skill-Ad-Creative-Optimization` 已有语义近邻，因此没有机械选择最高频缺口。

### Key Assumptions

- “最新”指截至 2026-08-15 可由一手来源验证、且满足项目质量门槛的最近论文，不等同于绝对发布日期第一。
- 首候选优先增强证据型诊断主链，暂不追求直接销售数字或在线 Agent 执行。
- 上游大型多 Agent/RL 代码不是本地复现前提；本地 Skill 将实现论文结构的最小、确定性、无 provider 版本。
- 论文 benchmark 结果只能进入 `PAPER_RESULT`；本地 fixture 只能进入 `LOCAL_REPRO`。

## Main Analysis

### Finding 1: 研究前沿已从“会检索”转向“能否逐声明验证”

arXiv:2605.06635 对深度研究报告中的引用做三层检查：链接可访问、内容相关、事实支持。论文报告强模型的链接有效率可高于 94%、相关性可高于 80%，但事实准确率只有 39%–77%；当工具调用从 2 增加到 150 时，两种前沿模型的事实检查准确率平均下降约 42%。[5] 这直接反驳“更多来源自然带来更可靠结论”的产品直觉。

arXiv:2607.20891 从另一方向验证同一风险：向 Deep Research 流程注入一份误导文档后，论文报告平均错误结论采纳率从对照组的 0% 升到 54.7%，前置或后置防御只能缓解，不能消除。[4] DREAM 则指出表面流畅度和 citation alignment 会形成“综合幻象”，主张评估器本身也必须具备工具能力，才能检查时效性和事实正确性。[10]

这些论文共同支持一个项目决策：paper2skills 不能只在最终报告末尾附来源，而应在研究步骤、中间证据和最终声明三层留下可检查对象。该结论也是选择带原子 checkpoint 的 TaskEvolving，而不是只提升搜索召回率的方法的原因。

### Finding 2: TaskEvolving 提供了与当前产品骨架最接近的结构

arXiv:2608.02163 用 `G=(V,E)` 表示开放研究任务，每个节点包含唯一 ID、步骤描述、节点类型和 checkpoint；节点分为外部事实证据节点与基于既有证据的分析节点，边表示逻辑依赖。[1] Explorer 收集轨迹，Formalizer 删除无关节点、合并等价节点、构造依赖并生成 rubric，Challenger 只从“已探索但尚未纳入图”的相关线索扩展下一轮问题。[1]

该方法还定义了可执行的停止条件：至少第三轮后，完整 DAG 连续两轮不变才停止。论文构造了 500 个任务，覆盖 31 个主题和 10 个类别；报告的任务平均有 20.85 个节点、104.85 个 checkpoint、DAG 深度 6.21，并对 100 个任务做人工质量评审。[1] 这些都是论文场景的 L1 结果，不应改写成 paper2skills 的性能。

作者仓库将同一个 DAG/rubric 表示同时用于任务合成和奖励计算，公开了 `synthesis_v2`、checkpoint 轨迹、Formalizer/Challenger 记录及结构加权评分代码，许可证为 Apache-2.0。[2] 因而工程落地不是“根据摘要猜算法”，而是有正文公式与作者实现双重参照。

映射到网站后，证据节点对应数据来源与事实，分析节点对应推断；checkpoint 对应 Claim Ledger 的具体 statement 与 receipt；依赖边控制“缺少上游证据就不运行下游分析”；结构权重用于判断哪些缺口会阻断诊断。这个映射是项目推断，不是论文原结论。

### Finding 3: 备选论文各自重要，但不如首候选覆盖完整诊断链

AgentAbstain 构建了 263 对任务、42 个可执行 sandbox、8 类 abstention 场景，并在 17 个模型和 4 个 harness 上评估；最佳系统 paired accuracy 只有 59.5%，且论文观察到“先执行不可逆动作、后识别应拒绝”的 post-hoc abstention。[3] 它非常适合成为第二候选“行动前置拒绝门”，但当前公开 Agent 本就失败关闭，新增价值主要落在未来执行层，不如 TaskEvolving 直接补齐当前诊断中间层。

FinResearchBench II 从 104 个真实金融查询生成 14,450 条候选 rubric，经一致性与区分度过滤后保留 2,600 条；三位专家和三模型 judge 在共同全票样本上的标签一致率为 98.67%。[6] 其共识筛选适合后续增强审核器，但依赖多 judge，首个本地无 provider Skill 的工程成本更高。

TwinBI 通过共享交互日志维持 dashboard 与对话的分析状态，论文报告 exact-match 从 43.3% 提高到 63.3%、partial-credit 从 48.3% 提高到 70.8%、timeout 从 40.0% 降到 10.0%。[7] 它与未来报告台很契合，但需要可执行 dashboard 状态；当前更紧迫的是先定义证据计划与检查点。

DR-rubric 把 rubric 构造本身视为研究任务，通过搜索领域事实、约束与失败模式，再蒸馏成原子可验证约束，并在 6 个 benchmark 上评估。[8] SPIRE 把来源发现、证据标注、对比、provenance、citation binding 和综合分配给多个角色，并发布代码与复现实验。[9] 二者支持“证据和 rubric 必须共同生成”的方向，但 TaskEvolving 的 DAG、权重和停止条件更适合首个确定性代码模板。

“From Intent to Evidence”在 296 个双语问题、16 个系统上测试多跳证据链、交叉验证、碎片重排和错误前提拒绝，最佳平均准确率只有 19.9%。[11] ResearchRubrics 用 2,800 小时以上人工工作建立 2,500 余条专家 rubric，领先系统平均遵循率仍低于 68%。[12] 这些结果说明结构化研究评估仍很难，也意味着首个 Skill 应保持人工确认和失败关闭。

文学检索论文将 RollingEval-Jun25 的召回率从低于 20% 提升到高于 80%，同时发现人类引用列表只有 51% 被 judge 认为达到中等相关，而强 AI reranker 为 86%–88%。[13] 它强调多指标检索评价，但目标更偏论文搜索本身。因而列入后续 `paper-选题` 改进，不作为本轮诊断 Skill。

### Finding 4: 候选评分与选择

下表按项目固定权重计算：算法创新 20%、实验完整 30%、工程可落地 30%、业务适配 20%。分数来自项目侧阅读判断，不能作为论文证据。

| 排名 | 候选 | 创新 | 实验 | 工程 | 业务 | 加权分 | 决策 |
|---:|---|---:|---:|---:|---:|---:|---|
| 1 | TaskEvolving / 2608.02163 [1] [2] | 9.0 | 9.0 | 9.2 | 9.5 | **9.16** | 首候选 |
| 2 | AgentAbstain / 2607.10059 [3] | 8.8 | 9.3 | 9.0 | 9.2 | **9.09** | 第二候选 |
| 3 | MisKnow-Agent / 2607.20891 [4] | 8.7 | 9.2 | 8.5 | 9.2 | **8.89** | 防误导候选 |
| 4 | Cited but Not Verified / 2605.06635 [5] | 8.5 | 8.8 | 8.7 | 9.4 | **8.83** | 引用审计候选 |
| 5 | TwinBI / 2606.13731 [7] | 8.2 | 8.8 | 8.8 | 9.4 | **8.80** | 报告台候选 |
| 6 | FinResearchBench II / 2607.12252 [6] | 8.4 | 9.1 | 8.3 | 8.7 | **8.64** | 多 judge 审核候选 |
| 7 | DR-rubric / 2606.01091 [8] | 8.7 | 8.7 | 8.1 | 8.5 | **8.48** | rubric 训练候选 |
| 8 | SPIRE / 2605.30947 [9] | 8.5 | 8.4 | 8.4 | 8.3 | **8.40** | 多源证据候选 |

首候选同时满足：近两周、非综述、有算法与公式、有实验、有作者代码、无本地重复、可用标准库实现最小核心、可直接映射当前产品主链。推荐 Skill 名为 `Skill-Verifiable-Diagnosis-DAG`，领域为 `16-智能体工程`，代码目录为 `paper2skills-code/llm_agent_engineering/verifiable_diagnosis_dag/`。

## Synthesis & Insights

本轮证据显示，网站下一阶段不应先把 unavailable Agent 打开，而应把诊断“可证伪化”。TaskEvolving 的真正迁移价值不是自动增加研究难度，而是把一个开放问题转成最小充分的检查图：什么是外部事实、什么是分析、哪些事实缺失、哪些分析因此不得执行、最终结论覆盖了多少重要 checkpoint。

Claim Ledger 已解决“声明属于哪种证据等级”，TaskEvolving 可补上“这些声明在任务中如何依赖”。二者结合后，ledger 是声明纵向治理，DAG 是诊断横向结构。只有 ledger 没有 DAG 时，声明可以逐条合规但缺少整体覆盖；只有 DAG 没有 ledger 时，流程清晰但来源等级可能被混写。这是跨本地实现和论文方法得到的综合推断。

第一个本地实现不应复刻上游多 Agent 和 RL 训练栈。更稳妥的核心是：定义 evidence/analysis 节点；校验 DAG 无环、依赖存在、checkpoint 非空；从叶节点反向传播权重；用已满足 checkpoint 计算覆盖分；在证据依赖未满足时返回 blocked。该实现能用确定性 fixture 证明结构契约，却不会伪装成论文 benchmark 复现。

## Limitations & Caveats

### Counterevidence Register

TaskEvolving 的实验目标是构造和评估深度研究 benchmark，不是母婴跨境经营诊断。[1] 因此“能提升网站诊断质量”目前是有结构依据的商业迁移假设，不是论文证明。AgentAbstain 对不可逆操作风险的直接覆盖更强，[3] TwinBI 对 dashboard/聊天一致性的用户界面证据更直接，[7] 但二者分别位于执行层与交互层，不覆盖本轮优先的证据计划结构。

上游仓库包含模型 API、RL 框架和多个 submodule，[2] 本地不会运行或声称复现整套系统。没有客户数据、真实诊断 gold set、生产延迟、成本或 ROI 回执；这些必须在 ledger 中保持 `BUSINESS_ASSUMPTION` 或 `UNKNOWN`。

### Known Gaps

- 尚未对 2608.02163 PDF 做逐页本地验证；这是下一阶段 extracted 前置。
- 尚未建立本地代码 fixture、测试回执或 reviewed receipt。
- 图谱的 580 个原始缺口含别名与格式噪声，不能当作 580 个真实选题需求。
- 本次只使用公开一手技术来源，没有客户访谈或生产诊断数据。

### Areas of Uncertainty

结构加权 rubric 是否比当前固定质量评分更适合真实企业问题尚未知；需要至少一组人工标注 fixture，再做后续企业试点。不同 DAG 可能覆盖同一问题，论文也明确 rubric 不要求模型复现唯一解题路径。[1] 本地实现必须评估 checkpoint 覆盖，而不是强迫诊断过程复刻模板图。

## Recommendations

### Immediate Actions

1. 冻结 candidate ID `p2s-2608.02163-verifiable-diagnosis-dag-v1`，manifest 与 ledger 必须同 ID。
2. 下载 arXiv v1 PDF 到新的论文目录并记录 SHA-256、页数、版本与来源。
3. 先写本地代码测试，覆盖环检测、缺依赖、证据阻断、权重归一化和 checkpoint 评分，再实现最小模型。
4. 生成五模块 Skill、notes、extract、verification report 与 `claim-ledger.json`；论文数字只标 `PAPER_RESULT`。
5. extracted validator 通过后冻结产物，再串行执行 reviewed validator 和五维质量审核。

### Next Steps

AgentAbstain 作为第二候选，目标是给未来工具调用增加“行动前 abstain”门。[3] MisKnow-Agent 与 Cited but Not Verified 分别作为第三、第四候选，形成中间证据抗污染和引用事实核验能力。[4] [5] TwinBI 推迟到报告台具备可执行共享状态后再萃取。[7]

### Further Research Needs

后续需建立 10–20 个母婴跨境诊断 fixture，由人工定义最小充分 DAG 与 checkpoint；比较固定 checklist、TaskEvolving 式结构权重和多 judge rubric 的一致性。任何业务准确率、节省工时和 ROI 都必须等待相应 L2/L3/L4 回执。

## Bibliography

[1] Wang, C., Chen, H., Gao, H., Ding, H., Liu, Z., and Tu, Z. (2026). "From Simple QA to Deep Research: A Verifiable Benchmark Constructed through Iterative Task Evolution". arXiv. https://doi.org/10.48550/arXiv.2608.02163 (Retrieved: 2026-08-15)

[2] Wang et al. (2026). "TaskEvolving: Automatic Task Evolution for Deep Research". GitHub author repository. https://github.com/chr6192/TaskEvolving (Retrieved: 2026-08-15)

[3] Liu, X. et al. (2026). "AgentAbstain: Do LLM Agents Know When Not to Act?". arXiv. https://doi.org/10.48550/arXiv.2607.10059 (Retrieved: 2026-08-15)

[4] Zhu, P., Li, L., Yang, L., Su, S., and Shao, J. (2026). "Is Deep Research Reliable? Misleading Knowledge Induces False Conclusions". arXiv. https://doi.org/10.48550/arXiv.2607.20891 (Retrieved: 2026-08-15)

[5] Onweller, H., Lumer, E., Huber, A., Ramchandani, P., Subbiah, V. K., and Feld, C. (2026). "Cited but Not Verified: Parsing and Evaluating Source Attribution in LLM Deep Research Agents". arXiv. https://doi.org/10.48550/arXiv.2605.06635 (Retrieved: 2026-08-15)

[6] Luan, B. et al. (2026). "FinResearchBench II: A Deep Research Benchmark with Consensus-Derived Gold Rubrics for Distinguishing Financial Report Quality". arXiv. https://doi.org/10.48550/arXiv.2607.12252 (Retrieved: 2026-08-15)

[7] Jang, J. and Li, W.-S. (2026). "TwinBI: An Agentic Digital Twin for Efficient Augmented Interactions with Business Intelligence Dashboards". arXiv. https://doi.org/10.48550/arXiv.2606.13731 (Retrieved: 2026-08-15)

[8] Mei, W. et al. (2026). "Deep Research as Rubric for Reinforcement Learning". arXiv. https://doi.org/10.48550/arXiv.2606.01091 (Retrieved: 2026-08-15)

[9] Pan, Y., Zhang, J., Wang, J., and Su, Q. (2026). "Extending AI for Research to the Humanities: A Multi-Agent Framework for Evidence-Grounded Scholarship". arXiv. https://doi.org/10.48550/arXiv.2605.30947 (Retrieved: 2026-08-15)

[10] Ben Avraham, E. et al. (2026). "DREAM: Deep Research Evaluation with Agentic Metrics". arXiv. https://doi.org/10.48550/arXiv.2602.18940 (Retrieved: 2026-08-15)

[11] Liu, S. et al. (2026). "From Intent to Evidence: A Categorical Approach for Structural Evaluation of Deep Research Agents". arXiv. https://doi.org/10.48550/arXiv.2603.25342 (Retrieved: 2026-08-15)

[12] Sharma, M. et al. (2025). "ResearchRubrics: A Benchmark of Prompts and Rubrics For Evaluating Deep Research Agents". arXiv. https://doi.org/10.48550/arXiv.2511.07685 (Retrieved: 2026-08-15)

[13] Sahu, G., Charlin, L., and Pal, C. (2026). "Rethinking Literature Search Evaluation: Deep Research Helps, and Human Citation Lists Are Not a Ground Truth". arXiv. https://doi.org/10.48550/arXiv.2605.29234 (Retrieved: 2026-08-15)

## Appendix: Methodology

### Research Process

Phase 1 将目标限定为“首个可执行、可审计的真实候选”，排除部署和同步。Phase 2 把研究拆成网站主链适配、论文质量、工程实现、去重和证据边界。Phase 3 以四组并行检索覆盖 deep research verification、abstention、business intelligence 和最新 2608 论文，并只保留一手来源。Phase 4 对方法、实验、代码与本地重复做交叉检查。Phase 4.5 在发现图谱高频缺口含别名噪声后，从“机械填最高频缺口”调整为“优先补当前产品的证据计划结构”。Phase 5 完成权重评分和路线排序。Phase 6 用怀疑型业务用户、审核者和实现工程师三种视角检查外推。Phase 7 将所有业务效果降级为假设。Phase 8 生成本报告并运行结构与引用验证。

### Sources Consulted

- Total Sources: 13
- Academic primary sources: 12
- Author code repository: 1
- Temporal coverage: 2025-11-10 to 2026-08-03
- Local evidence: current graph scan, site evidence contract, Claim Ledger v1

### Verification Approach

论文事实只取自 arXiv 与作者仓库；跨论文一致性用于识别研究趋势，不把多个 benchmark 的数值直接合并。候选评分是透明的项目判断。所有将论文方法迁移到母婴跨境诊断的说法均标为推断或待验证，不写成论文结论。

### Claims-Evidence Table

| Claim ID | Major Claim | Evidence Type | Supporting Sources | Confidence |
|---|---|---|---|---|
| C1 | 更多检索与有效链接不等于事实可靠 | paper experiments | [4], [5], [10] | High |
| C2 | 开放诊断需要原子 checkpoint 与任务结构 | paper methods | [1], [8], [11], [12] | High |
| C3 | 工具 Agent 必须在执行前识别拒绝条件 | paper benchmark | [3] | Medium |
| C4 | TaskEvolving 有可检查作者实现 | author repository | [2] | High |
| C5 | TaskEvolving 最适合本项目首候选 | project synthesis | [1], [2], [3], [4], [5], [7] | Medium-high |

## Report Metadata

- Research Mode: Standard, project-scoped
- Total Sources: 13
- Generated: 2026-08-15 22:40 +08:00
- Deployment / sync / provider execution: not performed
- Validation Status: PASS — report structure 9/9 checks; citations 13/13 verified (12 DOI, 1 URL); `sources.json` parsed as 13 records on 2026-08-15
