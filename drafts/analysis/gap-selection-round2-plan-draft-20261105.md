---
title: 第二轮 GAP 选题与萃取方案（R3 轮）
doc_type: analysis
module: paper2skills
topic: gap-selection-round2
status: draft
created: 2026-11-05
updated: 2026-11-05
owner: self
source: human+ai
---

# 第二轮 GAP 选题与萃取方案

## 1. 决策摘要

**下一轮先做图卫生（0 篇论文），再做一张卡：设计型置信序列（S1）。** 上一轮计划里的 R3（广告矩阵补全）降级为储备，原因是数据门对卖家不成立且来源 PDF 带 AI 使用限制；R5（补货控制权）保持储备，全文仍未取得。`Staggered DiD` 是真实缺口且业务价值高，但需要先做定向检索，作为下一轮的候选（S2）。

三条硬证据改变了排序：

1. `[事实]` 278 条图谱缺口里只有 **5 条是真实方法缺口**（2.5%）。198 条去重关系中 162 条（81.8%）活动库已有等价卡，18 条是概念表述噪声，13 条是源卡过度声明。
2. `[事实]` R3/R4 服务的 AD-07 已有 **98 张主归属卡**、SA-02 有 74 张，均为 P3「已足」。它们是方法深度缺口，不是业务覆盖缺口，按项目规则需要显式方法差异审批。
3. `[事实]` R4 的冻结源是 arXiv v4（可萃取）；R3 的冻结源是带 INFORMS 前言的出版版 PDF，末页写明 content may not be used with any artificial intelligence tools——**这条是许可闸门，不是转载注意事项**。

**owner 已批准两项例外（2026-11-05）**：

- 期刊规则例外：把 Journal of Econometrics / AER / QJE 等方法期刊写进选题白名单，用于 Staggered DiD（S2）。
- AD-07 方法差异审批：S1（设计型置信序列）独立成卡，不受 AD-07「P3 已足」的配额限制。

W1 的第一项（R2 业务归属补录）已执行完毕。本轮产出仍是执行方案，不是建卡授权；W2 进入冻结前需要单独的冻结指令。

## 2. 本轮新增事实

### 2.1 缺口真实性

对 `tmp/outputs/gap-round-r3/graph-gaps.txt`（278 条）与 `candidate_queue.json`（200 条候选、199 pending）做了逐簇分诊：

| 判定 | 条数 | 占比 | 含义 |
|---|---:|---:|---|
| `already_covered` | 162 | 81.8% | 活动库已有等价卡，只是 wikilink 名字对不上 |
| `linkage_noise` | 18 | 9.1% | 概念/治理/教科书表述，不是可萃取方法 |
| `authoring_overreach` | 13 | 6.6% | 单张卡列了不切实际的前置，应改卡 |
| `real_method_gap` | **5** | **2.5%** | 真正缺方法 |

根因：图谱把卡片 ④ 里所有未解析的 wikilink 一律标成 `missing_prerequisite`。198 条中只有 41 条真的写在「前置」小节，43 条在「延伸」、25 条在「可组合」、89 条无小节标注。

**结论：在修好别名解析与 ④ 小节解析之前，任何「按缺口数量选题」的动作都会把 95% 的噪声当成需求。**

### 2.2 节点饱和度

`[事实]` 来自 `artifacts/p4-quota-2026-10-01.json` 的 supply 表：

| 节点 | 名称 | 主归属卡数 | 次归属卡数 | 配额档位 |
|---|---|---:|---:|---|
| AD-07 | 增长实验、归因与增量评估 | **98** | 80 | P3 已足 |
| SA-02 | 库存策略分配调拨与补货 | **74** | 65 | P3 已足 |
| SA-04 | 供应商准入合同与绩效管理 | 18 | 8 | P3 已足 |
| IO-06 | 品类商品组合与生命周期 | 3 | 43 | P2 偏薄 |
| OL-05 | 取消退款补偿与争议前处置 | 2 | 11 | P1 薄 |
| CO-01 | 渠道店铺与交易模式接入 | **0** | 0 | P0 硬缺口 |
| CO-08 | 企业客户批发分销报价到订单 | **0** | 1 | P0 硬缺口 |
| SP-02 | 品牌、产品线与渠道组合设计 | **0** | 2 | P0 硬缺口 |
| SP-03 | 年度季度战略与目标体系 | **0** | 2 | P0 硬缺口 |
| CO-10 | DTC 独立站建设与持续运营 | **0** | 38 | P0 硬缺口 |
| TP-07 | 关账合并管理报告与审计准备 | **0** | 15 | P0 硬缺口 |

计数口径：`skill_biz_map.yaml`（1346 条映射）的 `biz_primary` / `biz_secondary` 出现次数。`artifacts/p4-quota-2026-10-01.json` 的 `effective_primary` 是扣掉占位卡后的口径（AD-07=81、SA-02=74、SA-04=18、IO-06=3、OL-05=1），两个数字不是同一件事，不混用。

`[推断]` 零主归属的 P0 节点（CO-01/CO-08/SP-02/SP-03/CO-10/TP-07）是运营配置与财务流程，UTD24 期刊在这三个月的窗口里没有对应方法论文——上一轮的 gap-assessment 也把 CO-08 判为 HOLD。**这不构成「应该去 AD-07 加卡」的理由，只说明论文源覆盖不到这些节点，需要另找来源（手册、平台文档、审计准则），不要用论文硬凑。**

### 2.3 候选论文复核

| 编号 | 论文 | 首次在线 | 冻结源 | 复核结论 |
|---|---|---|---|---|
| 原 R3 | Ignoring the Ignorability Assumption（Marketing Science） | 2026-10-29 | 出版版 PDF，**带 INFORMS AI 使用限制** | 降级储备。方法增量真实，但需要平台级 user/targeting-profile × campaign 面板与拍卖日志；卖家只有聚合报表 |
| 原 R4 | Design-Based Confidence Sequences（Management Science） | 2026-08-10 | **arXiv:2210.08639v4**（2026-08-20） | 保留为首选。纯标准库可实现，方法增量清晰 |
| 原 R5 | Who Directs the Control Tower?（Management Science） | 2026-09-28 | 仅摘要与机构页 | 储备。全文未取得，上轮 6.5 分低于门槛 |

R3 的许可问题：出版版 PDF 末页原文为 `content may not be used with any artificial intelligence tools or machine learning technologies`。**改写与引用不能消除这条限制**。若日后重启，必须改从 SSRN 预印本或作者稿获取，并把许可核对写进 G1。

## 3. 下一轮工作包

### W0 图卫生（0 篇论文，先做）

目标：把 278 条缺口降到约 10 条真实缺口，让后续每一轮选题不再重复分诊同一批噪声。

| 动作 | 判据 | 产出 |
|---|---|---|
| 别名映射 | 把 162 条 `already_covered` 的名字映射到现有卡 | `config/skill_aliases.yaml` |
| ④ 小节解析 | 区分前置/延伸/可组合，只有「前置」才计入 missing_prerequisite | analyzer 补丁 + 回归测试 |
| 源卡降噪 | 13 张过度声明的卡删掉不切实际的依赖 | 改动清单，逐卡复核 |
| 孤立节点 | 46 个 `isolated_skill` 各补 ≥2 条真实关联 | 关联回填清单 |

验收：`skills_graph_analyzer.py --gaps` 的 `missing_prerequisite` 从 221 降到 ≤15，且 5 条真实缺口仍在列表里。**不改任何卡片的①③⑤内容。**

**执行结果（2026-11-05）：已达成。**

| 指标 | 执行前 | 执行后 |
|---|---:|---:|
| `missing_prerequisite`（P0） | 221 | **10** |
| `missing_relation_target`（P2，新增类型） | — | 158 |
| `isolated_skill`（P0） | 46 | 46 |
| 候选队列 pending | 28 | **5**（默认限额） |
| 契约测试 | 176 passed | 176 passed |

改了三处：

1. **边类型区分**：`find_knowledge_gaps` 原来对全部边一视同仁。现在 prerequisite 边指向缺失卡片才产出 P0；extension / combinable 边指向缺失卡片产出新的 `missing_relation_target`（P2）——这类是「卡里承诺了但没写」的储备线索，不是缺了就跑不起来的前置。5 条真实缺口正在这一类里，没有被丢掉。
2. **别名补录**：`paper2skills-vault/07-资源库/skill-aliases.json` 从 171 条补到 208 条，新增 37 条经验证的同义映射（A/B 实验族、贝叶斯、交叉验证、矩阵分解、差分隐私、GDPR、MCP、沙箱、Prophet、文本分类等），每条都确认了目标卡片存在。
3. **抑制清单**：同一文件新增 `suppressed_gaps`（15 条），只收录教科书基础与概念表述（监督学习基础、BM25、BERT-MLM、平稳性检验、Agent 任务分类等），每条带理由，可逐条复核撤销。

剩余 10 条 P0 前置缺口都是具体业务能力（内容特征抽取、品牌合规卫士、评论数据标准化、促销预测精度、竞品 ASIN 反查、跨境物流数据接入、用户互动预测、供应链风险中断、供应商信用评估、跨境平台数据接口），不是噪声。

**已知遗留**：158 条 `missing_relation_target` 里约有 20 条其实也是别名（如 `Skill-Advertising-Attribution-Model` → `Skill-Ad-Attribution-Modeling`、`Skill-因果推断与倾向得分` → `Skill-Propensity-Score-Matching-QuasiExp`），本轮未逐条核对，留作下一轮图卫生的第二批。它们不影响 P0 判断。

### W1 归属补录与占位卡治理

| 动作 | 事实依据 |
|---|---|
| ~~把 `Skill-Ising-Basket-Assortment-Optimization` 补进 `skill_biz_map.yaml`~~ **已完成**（1346 → 1347，IO-06 主归属，CO-03 / SP-02 次归属，role_node C-021） | 该卡已同步进 vault 但 map 里没有它；vault 1359 张 vs map 1346 条，缺 13 张，本次补掉 1 张 |
| 清理 AD-07 的 39 行 prod-sync 占位卡 | `Skill-Sensitivity-Analysis-Rosenbaum`、`Skill-Causal-Forest-HTE-Experiment`、`Skill-Double-Robust-Cross-Fitting` 等与同题长卡重复 |

不先清占位卡就新增 AD-07 卡片，会直接放大平行重复版本（违反项目 CLAUDE.md 14.10）。

### W2 首选新卡：S1 设计型置信序列

| 项 | 内容 |
|---|---|
| 目标卡 | `Skill-Design-Based-Confidence-Sequences` |
| 领域 / 业务节点 | `02-A_B实验` / AD-07（**方法差异已获批 2026-11-05**：已有 `Skill-Sequential-AB-Testing` 是 Pocock/OBF alpha-spending，不是 anytime-valid CS） |
| 论文 | Ham, Lindon, Tingley & Bojinov, *Design-Based Confidence Sequences*, Management Science，arXiv:2210.08639v4 |
| 业务决策 | 每天收盘对 panel/switchback/标准 A/B 实验判「停并回滚 / 停并放量 / 继续」，用事前写死的 α、δ_harm、δ_gain、t_min 把置信序列翻译成动作 |

**必须写进卡的六条修正**（来自对抗复核，按严重度排）：

1. **半宽标度**：Theorem 4.3 的半宽是 `(1/(t·n))·sqrt(((S_t·η²+1)/η²)·log((S_t·η²+1)/α²))`，其中 `S_t` 随 n 增长，净收缩约 `1/sqrt(n·t)`（论文原文 approximately `1/sqrt(n)`）。**不是 `1/n`**——照 1/n 实现会把区间做窄 √n 倍，直接导致假停。
2. **CTE ≠ 累计效应**：决策规则里的「放量」只适用于重复日度处理的场景（CTE 即每日效应）；一次性活动必须走 carryover gate，禁止把 running mean 当 total effect 做年度 ROI。
3. **纳入 Lemma 4.2**：标准 A/B（N 个非干扰单元）是特例，卖家最常跑的是这种，不能只写 panel。
4. **单一主指标**：time-uniform guarantee 是对单条序列的；多指标同时看会膨胀 FWER，必须预注册一个主指标，其余只做诊断。
5. **`t_min = 5` 个周期，不是 5 个自然日**：论文 §6.1 的约束来自渐近近似，取决于 n 和 t。
6. **商业价值要能算**：用「早停节省的单元-天 × 单单元日成本」建模，不要写「提升决策效率」。

**数据要求（缺一不可）**：`unit_id`、`period_id`、`W_{i,t}`、`p_{i,t|t−1}`（逐单元逐期实际分配概率，事后回算无效）、`Y_{i,t}`（二值或有界）、`active_{i,t}`，以及事前写死的 `α / η / δ_harm / δ_gain / t_min`。

**实现方案**：Python 标准库 + `math`；Theorem 4.3/5.2 只用四则运算与 `sqrt/log`，Appendix F 的 `Lambert W_{−1}` 用约 10 行 Newton 迭代。合成 panel = n 单元 × T 期 + Bernoulli 分配 + 二值结果。**不实现** Theorem 3.2 的 exact CS（需 Kummer 合流超几何并对 τ 反演，stdlib 数值不稳），在卡里声明只做 asymptotic 档。

**测试（缺一不可）**：①零效应下的 time-uniform 覆盖率 Monte Carlo（≥1000 次，报告与标称 α 的偏差）；②有真实效应时的停时分布；③`p` 记录错误时的敏感性；④多单元相关性下的表现。不允许只报单时点边际覆盖。

### W3 候选新卡：S2 Staggered DiD（需先定向检索）

`[事实]` 真实缺口 #1：`Skill-DiD-Difference-in-Differences` 的 ④ 承诺了「渐进式干预用 Callaway-Sant'Anna 或 Sun-Abraham」，但该卡 ①③ 只实现 2×2 DiD + 事件研究。全库无 group-time ATT、负权重修正的实现。

`[推断]` 业务价值高：分市场/分阶段关税、EU 合规、按国家滚动上线的促销与定价，都是交错处理。

**闸门**：这条与「最近三个月 UTD24」的选题规则冲突——Staggered DiD 的方法论文主要在计量期刊，不在 UTD24。**owner 已于 2026-11-05 批准显式例外**：把 J. Econometrics / AER / QJE 写进方法来源白名单（写进规则，不是临时放行）。

下一步是定向检索（尚未执行）：窗口沿用 2026-08-04 至 2026-11-04，按首次在线日期筛选，优先 Callaway–Sant'Anna group-time ATT、Sun–Abraham interaction-weighted、Borusyak et al. imputation 三类方法。检索结果仍要过 G0（版本、日期、许可、附录）。

## 4. 储备与不做

| 项 | 状态 | 重新打开的条件 |
|---|---|---|
| 原 R3 广告矩阵补全 | 储备 | 拿到 SSRN 预印本（解决许可）+ 平台级 unit×campaign 面板或授权数据 |
| 原 R5 补货控制权 | 储备 | 取得全文与 CMI/SMI 均衡、成本分摊参数 |
| Fairness-Aware Ranking | 储备（真实缺口） | 需要 KDD/WWW/SIGIR 来源，超出当前期刊规则 |
| Rider Reputation | 不做（本轮） | 母婴跨境用不上众包骑手信誉 |
| Consumer Carbon Preference | 储备 | 与 EU 绿色声明合规绑定后再评估 |
| Alert Triage Prioritization | 储备 | 需 OR/IJDS 来源 |
| CO-01 / CO-08 / SP-02 / SP-03 / CO-10 / TP-07 | 不靠论文补 | 这些 P0 节点需要手册、平台文档或审计准则，不是学术方法 |

## 5. 闸门

| 闸 | 内容 | 不通过会怎样 |
|---|---|---|
| G0 资源冻结 | 论文版本、首次在线日期（Crossref + 首页双向核对）、**许可条款**、附录可得性 | 停在储备，不进入萃取 |
| G1 独立实现 | 只实现论文明确写出且可验证的部分，差异逐条写进 `extract.md` | 不允许用「近似」掩盖未实现的核心步骤 |
| G2 数值自检 | 覆盖率/停时/边界各有一条可复跑的 Monte Carlo，回执带种子与哈希 | 不许只跑一次 demo |
| G3 独立审核 | 五维评分 + 对抗复核，阻断项清零才可晋级 | 分数过线但有阻断项时仍不晋级 |
| G4 同步 | owner 明确授权，写 `sync-receipt.json` | 不自动同步 |

## 6. 证据文件

| 文件 | 内容 |
|---|---|
| `tmp/outputs/gap-round-r3/graph-gaps.txt` | 278 条缺口原始信号 |
| `tmp/outputs/gap-round-r3/candidate_queue.json` | 200 条候选队列，199 pending |
| `tmp/outputs/gap-round-r3/workflow-result.json` | 分诊 + 覆盖 + 两篇评估 + 对抗复核的完整结果 |
| `artifacts/p4-quota-2026-10-01.json` | 节点配额与有效主归属 |
| `tmp/outputs/paper-selection-20261104/source-pdfs/{ad-overlap-author,design-based-cs}/` | R3/R4 冻结 PDF 与提取文本 |

## 7. 未验证

- AD-07 的 98 张主归属里有多少是真正的方法卡、多少是占位或重复，本轮只抽查了 31 张与非重叠/补全相关的，未做全量普查。
- 5 条真实缺口的业务价值排序是判断，不是测算。
- Staggered DiD 的论文可得性本轮**没有检索**，只确认了缺口存在。
- 主归属卡数取自 `skill_biz_map.yaml`；`artifacts/p4-quota-2026-10-01.json` 的 `effective_primary`（AD-07=81）与 `tmp/outputs/paper-selection-20261104/quota.json`（AD-07=92）是另外两个扣减口径，三者差异来自占位卡与排除规则，未逐一核对。本方案只用它们判断「节点是否已足」，不用绝对值做产量目标。
