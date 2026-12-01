---
title: 近三个月顶刊论文驱动的 Skill Graph 缺口选题与萃取方案
doc_type: analysis
module: paper2skills
topic: recent-journal-gap-extraction
status: draft
created: 2026-11-05
updated: 2026-11-05
owner: self
source: human+ai
---

# 顶刊论文选题与 Skill 创建方案

## 1. 决策摘要

**建议先做 2 个新方法候选，不批量扩卡：免退货部分退款政策、购物篮商品组合优化。** 两者分别服务 `OL-05` 和 `IO-06`，处于本次业务配额范围内。广告 CATE 矩阵补全、设计型置信序列、库存控制权分配作为第二梯队；必须先确认方法增量、全文、数据及新增配额，不能因为期刊好就直接建卡。

- 本任务时间窗冻结为 **2026-08-04 至 2026-11-04（含端点）**，按任务发起日计算；跨日完成研究不自动平移窗口。
- 以**期刊首次在线发表日期**为准。接收日期、DOI 年份、Crossref `created`、卷期年月、预印本更新日期均不替代该日期。无可靠首次在线日期时保持待核验，不回退为“已满足窗口”。
- 本轮产出是研究与实施草案，不是正式 Skill、运行证明或发布授权。
- `[事实]` 表示本轮可核对的来源或脚本结果；`[推断]` 表示缺口/迁移判断；`[方案]` 表示尚未执行的实现与验收设计。

**首批成功不是增加节点数，而是：两项具体决策各有清楚的数据要求、可复算实现、真实来源、适用限制及独立审核回执。**

## 2. 顶刊与证据口径

### 2.1 期刊范围

主筛选采用 [UT Dallas 官方 24 leading business journals](https://jsom.utdallas.edu/the-utd-top-100-business-school-research-rankings/) 中与本项目相关的期刊：Management Science、Operations Research、Manufacturing & Service Operations Management、Marketing Science、Information Systems Research、Journal of Operations Management、Production and Operations Management。

Nature Machine Intelligence 作为 AI 方法补充检索，不混称 UTD24；EJOR、International Journal of Forecasting 作为领域补充。**本轮没有核验 JCR 分区、影响因子或所有学科的期刊排名，不据此作断言。**

检索了上述 10 个期刊的 Crossref `published-online` 窗口。8 个期刊返回共 396 条记录，均未触发本次响应条数上限；EJOR/IJF 在这个日期字段过滤下返回 0，**不等于两个期刊没有近期论文**。Management Science 首次请求 429，后续有限重试取得 107 条完整结果。计数包含评论等类型，不能读成 396 篇适合萃取的研究论文。

日期和题名通过 Crossref DOI 记录与出版社正文、作者机构页面或作者稿交叉核对。网页搜索用于发现，不是发表与实验结论的最终证明。Exa 缓存内容也记录具体 URL、抓取时间及字数；截断文本不作为完整全文。

### 2.2 必须排除

- Review、Survey、Meta-analysis、Position、Editorial、News & Views、Research Commentary、勘误/撤稿通知。
- 没有实验或数值验证证据的纯理论候选；暂时读不到实验节时列为 HOLD，不直接断言论文没有实验。
- 只有题名相近、却不能支持目标业务决策的论文。
- 只靠更换期刊引用，重复已有算法、输入输出和业务交付物的卡片。

### 2.3 论文类型与代码可得性分开

`journal-article` 元数据不能证明一定是原创研究；出版社类型、正文的方法与实验必须核验。论文公开不代表代码、原始数据和商业再分发也开放。**本轮未执行任何作者代码，未声称复现论文指标。**

## 3. Skill Graph 缺口：先排除伪缺口

### 3.1 本轮重新计算的基线

通过 `doctor` 后，使用现有 analyzer、candidate 和 quota 脚本重新计算，没有手改正式图谱或候选队列。

| 层 | 本轮观察 | 解读 |
|---|---|---|
| 源图 | 1,357 个 Skill、10,796 条原始关系行 | 原始行包括双向表示及重复声明，不是独立证据数量 |
| 方法缺口信号 | 278 条：221 前置目标、46 孤立节点、3 延伸、8 跨域连接缺口 | 缺口信号，不是 278 个新方法 |
| 不截断的研究用候选视图 | 331 项：229 pending、101 already_exists、1 external_migrated | pending 仍需内容判重；不采用默认前 30 条作为全貌 |
| Runtime 对照快照 | `p2s-sg-8d0744b6739048fd`，7,291 条 advisory 边 | 来自此前本地候选，不是生产版本声明 |
| Runtime 审计口径 | duplicate rows 3,117、self-loop 19、dangling endpoint 369 | 与图报告中的单向/唯一声明计数不可混用；不为清零而删关系 |

证据：`tmp/outputs/paper-selection-20261104/graph-gaps.json`、`quota.json`；Runtime 对照位于 `tmp/outputs/graph-retrieval-preview-20261104/assets/`。

`gap-assessment.json` 中将部分单向悬空声明计数写作 dangling rows，和 Runtime 的 369 行不在同一口径；本方案不沿用其 267 行作为 Runtime 总量。相似检索分数也不视为“同一 Skill”的证明。

### 3.2 三个需求池不合并

**B 手册硬需求**：最新 HR-7 登记为空；历史缺失 ID 已经重定向，目标在当前库中存在。该特定清单的残余缺口为 0，**不代表所有手册已验证或商业流程全覆盖**。不得重新创建已解决的旧 ID。

**A 业务覆盖**：59 个节点中，56 个在检索范围；排除 `IO-04 / IO-05 / OL-07`。有效主归属为 0 的在范围节点为 `CO-01 / CO-08 / CO-10 / SP-02 / SP-03 / TP-07`。这是映射数，不是逐卡内容充分性证明。

**C 卡片悬空引用**：quota 使用的 C 池来自 2026-10-01 的历史 harvest；其中的 318 种目标不能作为今天的新方法数量。只将其当线索，使用当前 ID、别名、正文及方法目标复核。不能从名字相近自动补造关系。

### 3.3 缺口分流

| 业务节点/方法缺口 | 已有资产与局限 | 本轮决定 |
|---|---|---|
| `OL-05` 取消退款补偿 | 有退款成本、退货处置、欺诈检测；缺 keep-item partial refund 的政策因果评估和净收益权衡 | **首批新方法候选 R1** |
| `IO-06` 商品组合与生命周期 | 有 MNL、PASTA、嵌套替代、组合推荐；需区分单件选择与购物篮联购的组合决策 | **首批新方法候选 R2**；不扩成整个 `SP-02` 战略 |
| `AD-07` 广告非重叠识别 | DML/部分识别/稀疏补全各有覆盖，但估计目标和缺失机制不同 | **储备 R3**；P3 节点本轮无新增基础配额，需显式方法差异审批 |
| `AD-07` 随时查看实验的推断 | 序贯 AB 卡是 alpha-spending；Switchback 卡侧重实验设计 | **储备 R4**；需要独立方法配额而非重复建普通 AB 卡 |
| `SA-02 / SA-04` 补货控制权 | 多阶库存、集中式 DRL、固定 VMI 已有；谁控制补货与成本分摊不同 | **储备 R5**；先拿全文和合同参数，非配额内首批 |
| `CO-08` B2B 报价到订单 | 应收、合同审核、采购账期分散；渠道议价论文只解决局部合同形式 | HOLD；不得借一篇理论论文包装全链路报价系统 |
| `TP-07` 关账、`OL-09` 拒付 | 需求明确；部分现有主归属可能偏离实际交付，需要审核 | HOLD；本轮未定位到可按全部条件接收的直接方法论文，不宣称不存在 |
| `CO-10 / TP-07` 主归属零但有辅标签 | quota 标记 consolidate_first | 先内容归属复核，不自动建卡填数字 |
| 孤立/断链 | 可能是独立方法、历史引用、迁移或内容问题 | 审核队列，非本次批量合并/删除授权 |

配额不是产量指标：本轮脚本建议 OL-05 检索 4 篇、IO-06 检索 2 篇；首批只从其中接收经核验候选，不凑满数量。AD-07、SA-02 的前沿方法建议与 A 池配额分账，不悄悄增加其配额。

## 4. 近期顶刊短名单

“入选准备”仍须通过全文/版本/资源、代码和证据门，**不是 approved / reviewed / synced**。

| 编号 | 论文与期刊 | 首次在线 | 处理与当前准备状态 |
|---|---|---|---|
| R1 | **Returnless Partial Refunds: A Large-Scale Field Experiment in E-Commerce** — Marketing Science；[DOI](https://doi.org/10.1287/mksc.2025.0618) | 2026-09-23 | 首批新方法；出版社 PDF 的可检索全文已读关键设计/估计部分；平台数据、实现代码与补充材料待验证 |
| R2 | **Assortment Optimization Given Basket Shopping Behavior Using the Ising Model** — Production and Operations Management；[DOI](https://doi.org/10.1177/10591478261502217) | 2026-10-18 | 首批新方法；已取得 [arXiv v3](https://arxiv.org/abs/2502.16260v3) PDF，须完成期刊版差异表；开放实现未定位 |
| R2-alt | **Assortment Optimization in the Presence of Context Effects** — M&SOM；[DOI](https://doi.org/10.1287/msom.2021.0606) | 2026-09-28 | IO-06 的替代候选；CMNL 单件选择与 Ising 多件购物篮不混为一个算法；暂不同时开两种模型模式 |
| R3 | **The Problem of Ignoring the Ignorability Assumption in Advertising Measurement: A Matrix Completion Solution** — Marketing Science；[DOI](https://doi.org/10.1287/mksc.2023.0382) | 2026-10-29 | 方法储备；[作者托管出版版 PDF](https://omidraf.github.io/data/Overlap.pdf) 已下载，含期刊 front matter；数据权限是关键门槛 |
| R4 | **Design-Based Confidence Sequences: A General Approach to Risk Mitigation in Panel Experiments** — Management Science；[DOI](https://doi.org/10.1287/mnsc.2024.08235) | 2026-08-10 | 方法储备；[作者稿 arXiv:2210.08639v4](https://arxiv.org/abs/2210.08639v4) 已取得；需逐定理对照出版版 |
| R5 | **Who Directs the Control Tower? Customer vs. Supplier-Managed Inventory in Supply Chains** — Management Science；[DOI](https://doi.org/10.1287/mnsc.2025.02137) | 2026-09-28 | 条件储备；出版社摘要+[Stanford 页面](https://www.gsb.stanford.edu/faculty-research/publications/who-directs-control-tower-customer-vs-supplier-managed-inventory)相互核对，完整政策/案例参数尚未取得 |

**新发表不等于新出现**：R2 的预印本来自 2025 年；R4 来自 2022 年；R3 有 SSRN 2023 旧题名；R5 有 SSRN 2025；R2-alt 有 SSRN 2021。期刊日期满足窗口，但旧稿也必须参与去重与版本对照。

定向去重记录见 `novelty-business.json` 与 `novelty-methods.json`。本轮未发现所列 DOI/预印本 ID 在活动卡及已查文本档案中重复；未扫描全部存量 PDF，**不是全库绝对不存在证明**。

### 4.1 初筛评分，不代替审核

按 `paper-选题` 的创新 20% / 实验 30% / 工程 30% / 业务 20% 做人工初筛：

| 题目 | 创新 | 实验 | 工程 | 业务 | 加权估计 | 未满足的门 |
|---|---:|---:|---:|---:|---:|---|
| R1 | 8 | 9 | 6 | 10 | 8.1 | 平台数据不公开、补充材料及成本定义待逐项冻结 |
| R2 | 8 | 8 | 7 | 9 | 7.9 | v3 与出版版对照、算法参数及许可证复核 |
| R3 | 9 | 9 | 6 | 8 | 7.9 | 用户×campaign 同源面板/倾向分数权限、代码资源、配额审批 |
| R4 | 9 | 8 | 7 | 8 | 7.9 | 定理条件与出版版对照、实验随机化数据、配额审批 |
| R5 | 8 | 7 | 4 | 8 | 6.5 | 全文/数值实验设置/分摊机制未读，暂不达到萃取推荐线 |

这些分数是研究者判断，不是论文客观排名，也不是已跑出的质量分。工程分不表示代码已执行。R5 保留为检索储备，不降低 ≥7 的选题门槛。

## 5. 每项候选的完整萃取设计

### R1：免退货部分退款政策

- **拟建**：`Skill-Returnless-Partial-Refund-Policy`；领域 `operations_finance / 23-运营财务`；拟代码 `paper2skills-code/operations_finance/returnless_partial_refund_policy/`。该 code 域目前不存在，只有经批准晋升此模块时才按需创建，不预建空架构。
- **业务问题**：母婴非安全类低风险售后，采用保留商品部分退款，还是退货后全额退款？先限定适用品类/订单/渠道政策，不输出自动退款指令。
- **论文支持**：Lu Fang、Chunhua Wu、Zhe Yuan、Kaifu Zhang。用户级随机分配，853,521 名符合条件的客户；研究先后有高/低退款阶段。主文 §2.2、§3.2.1 式(4)、Table 2、后续消费与净价值分析为萃取锚点。
- **关键限制**：约 41% 是经济模型在研究设置下校准的平均比例，不是母婴跨境最优阈值；阶段变化不等于每个退款比例均独立随机分配。RCT 识别的是政策 offer 的 ITT，不是“接受 offer 人群”的因果效应，也不单独识别 AI 相比人工的净价值。
- **输入**：脱敏 customer/order ID、随机分配与分层、是否获得/接受 offer、退款金额、原交易金额、处理/回运/残值成本、固定 30/90 天后续交易、观察截止日、重复索赔指标。原始平台数据未确认可得，先用带真实潜在结果的合成数据验证实现。
- **输出**：ITT/不确定性区间、处理成本与退款成本分解、复购净价值、机会主义风险分层、适用/人工复核清单；货币和归因窗口必须一致。
- **实现边界**：按主文定义构建成本与 ITT；不复刻平台多模态 AI，不调用退款接口，不生成未经验证的个性化赔付政策。
- **对照与测试**：传统退货全额退款；固定政策模拟；随机分配平衡、分母为全部分配对象、拒绝 per-protocol 偏差、未满随访窗不当完整样本、客户级重复记录、零成本边界、货币/金额校验。对合成已知效应做多次模拟误差评估，不用单次 CI 覆盖充当有效性证明。
- **三轨验证**：成本含客服/回运/折旧；合规包含消费者法定权益、平台政策、隐私和数据授权；安全缺陷、召回、污染/卫生风险转人工，不能因节省退货成本鼓励继续使用问题母婴产品。风险侧监控重复索赔而非据推测惩罚客户。
- **已有关系**：`[[Skill-Refund-Rate-Financial-Impact]]` 提供成本；`[[Skill-Return-Value-Recovery-Auction]]` 提供退货后的残值；`[[Skill-Return-Fraud-Detection]]` 提供风险观察。具体关系方向须人审，不自动改旧卡。
- **资源状态**：出版社 PDF 的提取文本显示 CC BY 4.0；这是文章许可，不推定数据/代码同许可。仍需下载核验可固定的 PDF/附录字节及许可页。未定位开放作者实现。

### R2：购物篮互补性下的商品组合优化

- **拟建**：`Skill-Ising-Basket-Assortment-Optimization`；`supply_chain / 04-供应链`；拟代码 `paper2skills-code/supply_chain/ising_basket_assortment_optimization/`；业务主归属 `IO-06`，辅 `CO-03`，均待业务映射审核。
- **论文支持**：Andrey Vasilyev、Sebastian Maier、Ralf W. Seifert；二元 Ising 联购模型、参数转换、商品集合优化、模拟退火和数值实验。已保存 `2502.16260v3`（20 Oct 2026）PDF/哈希；v2 较旧，不能将其 APX-hard 等表述不加核对抄入出版版结论。
- **方法增量**：已有 MNL/PASTA 更偏单件选择；组合推荐不等于带利润目标的商品去留优化。R2 显式处理“移除 A 导致互补品 B 的需求一起下降”。
- **业务场景**：DTC 奶瓶、替换奶嘴、清洁附件的商品组合；只研究上架组合而非捆绑标价，不将统计联购关系当作因果效应。
- **输入**：订单篮筐、多件购买二元向量、SKU 主数据、当时可售集合、断货/曝光约束、单品边际贡献。无可售集合记录时不能把未购买误当偏好为零。
- **输出**：保留/清退集合、模型期望利润及不确定性、互补/替代敏感性、停止条件。Ising 图仅为候选方法内部数据结构，不扩张 Runtime Graph schema。
- **实现**：从 v3 §3 参数化、§5.1–5.3 抽模型与求解步骤；Algorithm 3（PDF 第 23 页）为退火参考，§6 为实验参考。小规模枚举所有篮筐和所有候选集合，作为概率归一化和优化正确性 oracle；随后按原文 Gibbs/模拟退火做可控规模实现。超参数从选定版本抄录到 dossier，不自行猜常数。
- **对照与测试**：全上架、revenue-ordered、随机集合；零交互回到独立购买、spin/binary 转换后概率等价、归一化、对称交互、空集、互补删除损失、固定 seed 可复现、枚举最优差距及 Monte Carlo 标准误。
- **边界**：论文约 15%/5% 为数值实验结果，不作品牌收益承诺；不是“上任何品类都增加利润”。原始算法/数据代码未取得开放许可，先独立实现并记录依据，不复制无许可源码。
- **已有关系**：`[[Skill-PASTA-Offline-Assortment]]`、`[[Skill-MNL-Purchase-Choice-Model]]`、`[[Skill-Bundle-Recommendation-Complementary]]`；只做知识关联，不推导可执行流水线。
- **R2-alt**：若只有单件选择且可观察展示集合，则改选 CMNL 论文；它需要集合变动/选择日志与可识别性条件。**首轮不把 CMNL 与 Ising 塞进一个“万能组合模型”。** 两篇共用 IO-06 的检索配额，不代表批准同时创建两卡。

### R3：跨 campaign CATE 矩阵补全

- **拟建**：`Skill-Cross-Campaign-CATE-Matrix-Completion`；`causal_inference / 01-因果推断`；拟代码 `causal_inference/cross_campaign_cate_matrix_completion/`；业务 `AD-07`。
- **来源**：Omid Rafieian 的出版版 PDF，Algorithm 1、§3 识别与两阶段估计、§4 模拟/广告数据、SoftImpute 与 resampling 附录。DOI/发表日可在 PDF front matter 核验。
- **新增之处**：即使条件无混杂，拍卖仍可能令曝光概率接近 0/1，破坏 overlap；先从有重叠区域估计 CATE，再借跨 campaign 低秩结构补全。**不是以补全修复一切未观测混杂**，低秩和可比 campaign 是额外假设。
- **输入/输出**：同一脱敏单位跨 campaign 的特征、曝光、结果、可解释的 propensity/auction 数据 → CATE/ATE、缺失区间/overlap 诊断、重采样区间及失配警告。普通 Amazon 卖家聚合报表不提供这些观测单位，不假设天然可用。
- **实现门**：合成真值只用于评估，不得把 true CATE 直接喂给算法冒充学习；第一阶段只能见观察数据且采用合法交叉拟合，之后才 SoftImpute；选择秩/惩罚使用独立验证集。无观测行列、严重秩失配或完全无 overlap 时明确不识别/不足。
- **测试**：oracle ground truth 与训练数据隔离、masked-cell held-out、秩/overlap 敏感性、完全缺失行列、普通 DML/complete-case 对照。不可预设每个 seed 都战胜基线。
- **已有关系**：`[[Skill-Partial-Identification-Bounds]]`、`[[Skill-Sparse-Matrix-Completion]]`、`[[Skill-Auction-Theory-Advertising-Bidding]]`。它与转移矩阵补全的 estimand 不同，因此可成为独立方法，而不是改名复制。
- **晋级前条件**：补充材料与代码/数据许可；明确平台级/授权数据服务对象；AD-07 方法型新增配额审核。未满足前仅储备。

### R4：设计型置信序列

- **拟建**：`Skill-Design-Based-Confidence-Sequences`；`ab_testing / 02-A_B实验`；拟代码 `ab_testing/design_based_confidence_sequences/`；主业务 `AD-07`。
- **来源**：Dae Woong Ham、Michael Lindon、Martin Tingley、Iavor Bojinov；期刊首次在线 2026-08-10；已保存 arXiv v4（20 Aug 2026）的 PDF，版本对照仍是正式萃取前置。
- **增量**：已有 `Sequential-AB-Testing` 的固定期中检查 alpha-spending，和 `Switchback-Experiment-Design` 的设计选型，不等于这里的 design-based inference。
- **必须分清保证**：v4 有有界结果和分配概率条件下的非渐近构造（如 Theorem 3.2），也有渐近置信序列（如 Theorem 4.1）。**有限样本 estimand 不等于有限样本覆盖保证。** 根据实际 panel/time-series/switchback 设置选定定理，不把所有结果统一称“渐近”或“精确”。
- **输入/输出**：随机分配机制及概率、时间/单位、结果、预先声明界限与 carryover 假设、alpha、协变量 → running estimand、置信序列、可停止提示与假设诊断。
- **实现/测试**：先实现一种有完整来源的设置；按定理复核分配概率下界、结果界/矩条件、估计方差和预测协变量时序。比较朴素反复看 CI、固定 horizon，以及论文适用对照；用多 seed 路径覆盖/错误率及 Monte Carlo 误差评估。不能仅重复检验每时点 CI 的边际覆盖。
- **已有关系**：`[[Skill-Sequential-AB-Testing]]`、`[[Skill-Switchback-Experiment-Design]]`、`[[Skill-CUPED-Variance-Reduction]]`。
- **业务边界**：只输出实验风控提示，不自动改线上流量；Netflix 历史案例不作母婴客户效果证明。配额与数据机制未批准前保持储备。

### R5：库存控制塔决策权分配

- **拟建储备**：`Skill-Control-Tower-Decision-Rights`；`supply_chain / 04-供应链`；拟代码 `supply_chain/control_tower_decision_rights/`。
- **来源**：Shi Chen、Morris A. Cohen、Hau L. Lee；两阶单供应商—多仓客户，比较 CMI/SMI、分散式与集中式，以及 holding-cost sharing；4 个行业案例的校准数值研究。
- **输入/输出**：仓别需求、提前期、缺货惩罚、持有成本、网络不对称及相关性 → 控制模式比较、各方与全链成本、成本分摊参数与情境敏感性。
- **独立性**：`[[Skill-Multi-Echelon-Inventory]]`、`[[Skill-Two-Echelon-Inventory-DRL]]`、`[[Skill-VMI-DRL-Inventory-Routing]]` 默认控制权既定；R5 研究控制权和合同机制。
- **暂缓原因**：只核验摘要/机构页，没有读取足以实现 equilibrium/policy 的全文参数；选题初筛低于 7。不用几个规则判断“惩罚高就 CMI”冒充论文算法。
- **后续测试计划**：集中式基准、双方成本加总一致、对称/不对称网络、成本分摊可行性、需求相关性；只有模型条件支持时才检查政策优势，不构造普适排序。

## 6. 增强、暂缓与排除清单

| 论文/方向 | 决定 | 原因与重新打开条件 |
|---|---|---|
| [HASTERAD — JOM, 2026-08-19](https://doi.org/10.1002/joom.70058) | IO-06 储备 | 从 SKU-store-week 估计替代树不同于分层时间序列调和；IRI 数据/许可、递归拆分/估计细节和全文附录未完成审核；不按“hierarchical”自动并入 HiFoReAd |
| [Joint pricing/advertising/inventory learning — M&SOM, 2026-08-27](https://doi.org/10.1287/msom.2024.1182) | 暂缓新方法 | 现有 FSDA-DRL、Ad-Spend-Inventory-Sync 覆盖部分动作，但精确学习条件/策略未读取；取得全文后再定，不用自造 explore-then-commit 冒名 |
| [Biased offline data — OR, 2026-10-15](https://doi.org/10.1287/opre.2025.2135) | 暂缓 | 出版社声明有复现 code/data，尚未下载检查；不能沿用早先“没有代码”判断，也不能凭声明说复现成功；需确认数值实验与策略细节 |
| [Fast selection — ISR, 2026-08-27](https://doi.org/10.1287/isre.2024.1537) | 暂缓/增强候选 | package 线索未定位，完整方法和比较设置待核；不能用普通 O’Brien–Fleming 规则替代新方法 |
| [Clickstream GNN — POM, 2026-09-16](https://doi.org/10.1177/10591478261490953) | 增强候选，非首批 | 作者 AAM 与图示可得，[仓库](https://github.com/ZihanChen1995/A-Graph-Neural-Network-Approach-to-Sales-Forecasting)不是开放实现；代码请求制、数据许可未清。先明确 ForecastClickGraph 与已有点击流/预测卡的独立增量；不得以树模型代理声称复现 Graph Transformer/LSTM |
| [Bargaining/slotting fees — MS, 2026-10-23](https://doi.org/10.1287/mnsc.2025.03426) | 不接收为首批萃取 | 当前读到多方议价理论，未确认实验验证；更不能据此交付“授信+报价+赢单概率+订单”全流程 |
| [NMI evidence synthesis, 2026-10-01](https://www.nature.com/articles/s42256-026-01313-w) | 排除 | News & Views；评论 DeepEvidence，不是本文原创方法/实验 |
| [ISR Model-World Fit, 2026-09-22](https://doi.org/10.1287/isre.2023.0031) | 排除本批方法卡 | 作者称 Research Commentary，当前可读内容是概念框架/研究议程，未证明可复现算法实验 |
| `TP-07 / OL-09 / CO-08` | 需求保留，论文待补 | 本轮检索范围有限；未用会计顶刊做系统二轮检索。不得宣称近三个月无论文；不以厂商博客替代顶刊 |

## 7. 实施流程与验收门

### G0：候选身份、资源和差异冻结

1. 阅读论文全文与必要附录，逐条记录 DOI、作者、期刊/ISSN、首次在线/print/接收/预印本日期、article type、版本/撤稿情况。
2. 对每项建立 `new / augment / defer` 内容差异表：目标问题、输入单位、estimand、假设、算法、输出、最近已有卡及不重合部分。
3. 确认 PDF、数据、代码、模型分别的许可；私有数据不出授权环境。下载文件在独立空目录检查，不在下载目录执行解释器或作者脚本。
4. 冻结 paper bytes/正文定位、实验基线、参数、随机种子、时间预算和依赖；不允许看结果后换指标或丢 seed。
5. `candidate_id` 使用稳定值，例如 `recent-journal-20261104-r1`；同步到 topic_id、manifest、ledger。来源变化或方法变化必须重新冻结。

**退出条件**：没有全文的关键算法、不可澄清版本差异、缺必要数据/代码许可、与已有方法重复或初筛<7 → HOLD/augment，不进入正式创建。主文可以支持独立实现，不要求一定有开源作者代码；但不得借独立实现声称复现原实验。

### G1：草稿萃取与可运行模块

- 仍按 MasterPrompt 五模块：①算法原理 ≤300 字；②1–2 个具体母婴出海场景；③完整 Python 模板和测试；④至少 2 个存在且有理由的 Obsidian wikilink 关联；⑤有成本/数据依据的 ROI 情景与难度/优先级。
- I/O 用明确标签，确保新构建器能读到：`- **数据要求**：…`、`- **预期产出**：…`；不要以段落猜测填入 runtime。
- 每场景写成本、合规、次生风险三轨验证。ROI 使用“业务量 × 单次成本差 − 实施/维护/风险成本”等公式和假设范围；未知参数保持假设，禁止套论文百分比。
- Python 模板按当前项目规则用独立 3.14 环境；契约/构建/MCP 保持 3.12。依赖先标准库/既有包，再决定 numpy/scipy 等必要依赖；不改全局依赖锁或加入网络 LLM 作为测试必需项。
- 模块包含 `__init__.py`、`model.py`、`example.py`、`test_model.py`；无 TODO/占位、完整类型注解、明确异常和随机性。对有意义的新逻辑写失败测试，再实现。

### G2：声明证据账本

每个实质声明必须有 `claim_id`，ledger 根级 `candidate_id` 与 manifest 相同。

| 声明 | evidence_type / grade | 要求 |
|---|---|---|
| 论文作者报告结果 | PAPER_RESULT / L1 | 版本、citation、页/节/式/表 locator；不能称客户效果 |
| 实现/fixture 本地验证 | LOCAL_REPRO / L2 | 可解析且绑定当前代码的回执；不升级生产 |
| 合成数据实验 | SIMULATION / LO-S | 数据生成假设、seed、模拟回执；不是论文原始数据 |
| 母婴迁移与 ROI 假设 | BUSINESS_ASSUMPTION / L0 | 假设、敏感性、下一步证据；不能支撑 verified |
| 未确定信息 | UNKNOWN / L0 | blocker、next_evidence；不得作为验证依据 |

`material_claims_complete: true` 只能在逐项清点后填写。候选状态验证与商业效果验证分开；即使 reviewed，商业指标仍可保持 `retain_pending_validation`，不得靠“清空 pending”通过。

### G3：独立审核

审核者不能审核一个还在修改的 bundle；同候选串行，跨候选可以并行。审核固定哈希的 card/code/ledger/receipts。

按 `paper-审核`：算法25%、应用25%、代码25%、关联10%、商业15%；**总分≥7，代码≥7，其余维度≥6**。另外检查：原文与实现是否同一算法；测试是否真运行；引用是否支持而非只相关；商业结果是否越级；缺失数据/长尾/失配是否明确处理。

不满足任何硬门则退回草稿；修改后重新冻结和回归，不能给 `pass with excuses`。

### G4：本地集成与可逆晋升

- 审核前不写正式 Skill 域或 `paper2skills-code`。只保留一个候选目录，避免创建并行重复版本。
- 业务主/辅归属经实际交付范围裁决；R1 的 OL-05 在 quota 中仍有角色映射待确认，先确认人类 owner，不伪造已批准岗位。
- 关联仅用已存在正式 ID；只表达前置/延伸/可组合，不把 workflow 顺序或统计相关性转成因果/执行边。
- 校验代码模块路径、可运行性、五模块、内链、证据等级与 Runtime 投影；对新 I/O 做源文→页面→runtime spot check。
- 晋升是明确批准后移动/复制审核字节并复验目标路径，不自动调用 GitHub/飞书/生产部署。
- 现有脚本存在边界：`paper_search` 侧重 arXiv；DOI/first-online/venue/license 仍需人工 gate；`sync.py` 不是证据门且会漏带测试文件，不能单独代表全包发布。此批不重写这些基础设施。

## 8. 产物路径与命令

### 8.1 分层

```text
tmp/outputs/paper-selection-20261104/         本轮检索、文献元数据和下载回执（已存在）
drafts/analysis/paper-selection-extraction-plan-draft-20261105.md
                                             当前方案（本文件）
drafts/skill-candidates/<candidate_id>/      获批执行后才创建
  source-manifest.json                      原文版本/来源/许可/哈希/差异/门状态
  bundle-manifest.json                      单候选身份、镜像根、相对路径、文件哈希
  project-root/                            独立候选项目根；整个目录仍属草稿
    CLAUDE.md                              复制本次冻结的注册表，不另写域映射
    paper2skills_common/                   本次冻结的项目代码副本
    paper2skills-skills/                    本次冻结的构建/审核脚本与配置副本
    paper2skills-services/                  构建所需能力配置等本地依赖副本
    paper2skills-vault/                     当前知识库的候选镜像，包含关联目标
      <中文领域>/Skill-*.md                 在镜像中加入候选，不写回正式库
      papers/<中文领域>/<paper_id>/
        paper.pdf
        notes.md
        extract.md
        claim-ledger.json
        verification_report.md
    paper2skills-code/<domain_key>/<module_name>/
      __init__.py
      model.py
      example.py
      test_model.py
    tmp/receipts/                          所有回执路径相对此候选项目根
```

**候选镜像不是另一个人工事实源**：从当前项目冻结复制，仅作为可丢弃验证环境；源文件/配置/所需测试资源保持相同相对布局，只允许一个候选写入者。构建代码以脚本路径解析部分配置，故须调用镜像内脚本，不能只把正式脚本的 `--root` 改成一个空目录。需要写入的文件禁止硬链接/符号链接回正式目录，避免候选操作污染源库。无需复制凭据、Host 配置或历史临时产物；执行前列出构建依赖和文件清单。

`project_root_from()` 通过 `CLAUDE.md + paper2skills-vault/` 识别根；镜像必须自身满足条件。`detect_code_path()` 只在该根的 `paper2skills-code/<domain_key>/<module_name>/` 查代码，不会读取任意 `code/` 暂存目录。

以镜像根调用 `build_skill_bundle_manifest()`，其 `claim_ledger_path` 必须与镜像中实际的 `paper2skills-vault/papers/<registry.vault_dir>/<paper_id>/claim-ledger.json` 相同。ledger 的所有 receipt 也相对此根，不混用外层仓库路径。**函数存在，但没有对应的暂存目录/顶刊一键萃取 CLI**；实现时由已有 Python 函数生成 manifest，不能捏造命令行接口。

正式目标仍由 `paper2skills_common/extraction.py` 与领域注册表决定，论文 `paper_id` 按 `_safe_paper_id()` 安全化，DOI 中的 `/` 不直接作目录层。审批晋升时只转移审核候选的卡、代码、论文证据包和必要映射差异，不把整个镜像同步回正式库；转移后重新校验哈希、路径与证据台账。

### 8.2 已验证存在的命令模板（本轮未执行创建）

以下 `<...>` 是执行时必须替换的参数，不是可原样执行的命令。`REPO_ROOT`、`CANDIDATE_ROOT`、`PREVIEW_OUT` 都使用绝对路径；`LEDGER_REL` 和 ledger 内 receipt 使用相对候选根的路径。

```bash
REPO_ROOT=/absolute/path/to/paper_to_skills
CANDIDATE_ID=recent-journal-20261104-r1
CANDIDATE_ROOT="$REPO_ROOT/drafts/skill-candidates/$CANDIDATE_ID/project-root"
PREVIEW_OUT="$REPO_ROOT/tmp/outputs/<batch-id>/playbook"
LEDGER_REL="paper2skills-vault/papers/<中文领域>/<safe-paper-id>/claim-ledger.json"
MODEL_DIR="$CANDIDATE_ROOT/paper2skills-code/<domain_key>/<module_name>"

# 每批开始，在原项目根执行；通过后才推进
python3 -m paper2skills_common.doctor --json
python3 paper2skills-skills/paper-选题/scripts/build_candidate_queue.py --dry-run
python3 paper2skills-skills/playbook-generator/scripts/p4_quota.py \
  --json-out "$REPO_ROOT/tmp/outputs/<batch-id>/quota.json"

# 镜像准备完成后：契约环境 Python 3.12
python3 "$CANDIDATE_ROOT/paper2skills-skills/paper-审核/scripts/validate_evidence_ledger.py" \
  --root "$CANDIDATE_ROOT" --ledger "$LEDGER_REL" \
  --expected-candidate-id "$CANDIDATE_ID" --target-state extracted --json

# 使用模型模板独立 Python 3.14 环境；运行自己的受审代码，不执行下载目录里的脚本
<model-python> -m py_compile "$MODEL_DIR/model.py"
<model-python> -m pytest -o addopts='' "$MODEL_DIR/test_model.py" -q

# 五模块/frontmatter/代码结构；只读，不传 --write-baseline
python3 "$CANDIDATE_ROOT/paper2skills-skills/playbook-generator/scripts/card_structure.py" \
  --vault "$CANDIDATE_ROOT/paper2skills-vault"

# 独立审核冻结 bundle 后才验证 reviewed 状态
python3 "$CANDIDATE_ROOT/paper2skills-skills/paper-审核/scripts/validate_evidence_ledger.py" \
  --root "$CANDIDATE_ROOT" --ledger "$LEDGER_REL" \
  --expected-candidate-id "$CANDIDATE_ID" --target-state reviewed --json

# 调用镜像内构建器；绝对输出路径避免相对 --out 被解析到候选根
python3 "$CANDIDATE_ROOT/paper2skills-skills/playbook-generator/scripts/build_playbook.py" \
  --root "$CANDIDATE_ROOT" --vault paper2skills-vault --out "$PREVIEW_OUT"
python3 "$CANDIDATE_ROOT/paper2skills-skills/playbook-generator/scripts/check_internal_links.py" \
  "$PREVIEW_OUT"

# 对候选镜像跑契约回归，与模型模板测试分开
python3 -m pytest -o addopts='' -q \
  "$CANDIDATE_ROOT/mas/tests" \
  "$CANDIDATE_ROOT/paper2skills-services/tests" \
  "$CANDIDATE_ROOT/paper2skills-skills/playbook-generator/tests"
```

环境没有 pytest 时复用隔离 uv 环境，不修改系统 Python。上轮 393 项契约通过不证明新候选代码或模型运行时通过；新批必须重新测。镜像需包含所列 `mas/tests` 及其实际 fixture 依赖；正式执行前校验根解析、manifest 解析路径与冻结文件清单，不能声称本轮已跑过候选镜像。

**本轮不运行** `sync.py --target github,feishu`、`make deploy`、MCP host activation，也不批量改别名或删卡。

## 9. 批次顺序、停止条件与成本

1. **W0 资源/候选冻结**：先 R1，随后 R2。完成全文+附录差异表、真实数据可得性、许可、owner 与目标指标；任一阻断则不实现猜测版本。
2. **W1 R1 单候选试点**：论文与实现核对、合成测试、独立审核、本地候选构建。通过才扩大到 R2。
3. **W2 R2**：小规模 exact oracle 先行，确认 spin/binary、概率归一化与优化目标，再做 Gibbs/退火；保持可审计的误差与运行预算。
4. **W3 方法型储备**：R3/R4 先作配额和数据机制决策；R5 先全文重新评分。若目标只是增强已有卡，则保留既有 ID，以明确 delta 候选走同样审核，而不是无用新版本。

工作量是 `[估算]`：W0 约 1–2 人日；R1 约 3–5 人日；R2 约 4–6 人日，**不含等待数据/许可、作者答复和人工审核排队**。不是自动化代理保证的耗时，也不是收益承诺。

验收检查：
- 每个候选的窗口、期刊身份、文章类型、原文版本可追溯。
- 每个新增方法有明确差异，不依赖“名字没出现”证明新颖性。
- 数值结果有可复算回执；原文结论、独立实现与业务假设三者分离。
- 至少两个真实已有 Skill 关系有方向与理由；新卡不产生新悬空 ID。
- 不把 current graph edge count、pending 数或商业声明数量当成功门槛，不为完成数量而改变基线。
- 真实母婴数据缺失时，交付限定为方法卡和合成/离线模板；不能叫上线业务决策系统。

## 10. 本轮证据与已知限制

研究产物：`tmp/outputs/paper-selection-20261104/` 下 `graph-gaps.json`、`quota.json`、`novelty-business.json`、`novelty-methods.json`、`crossref-discovery/`、`exa-public-contents/`、`exa-fulltext-check/`、`pdf-receipts.json`、`ising-v3-receipt.json`。

- R2/R3/R4 已下载到独立源文件目录并记录 SHA-256；R1 的长文本来自 Exa 缓存 PDF 提取，需冻结可获取原始 PDF/附录后才进入正式萃取。
- 代理早期报告的“publisher 403/未读全文/没有定位资源”是当时状态；后续 Exa 和直接作者稿扩大了可读范围，本方案以具体来源及版本为准，不以早期结论覆盖新证据。
- 方法差异核对是活动卡文件名、题名、DOI/预印本标识和重点正文的有界检查；不是逐页全文审计整个 vault。
- 某些候选的论文指标来自原作者报告，未独立复现；本轮未运行新模型、创建正式卡、修改图边或执行同步。
- 本地 Nowledge Mem 连接拒绝。已尝试且失败；不是“无记忆”。规划可继续，正式创建前按仓规恢复并显式 `--space paper2skills` recall，不能默默跳过。
- Exa 凭据仅用于本轮公开检索，无仓库/永久配置/记忆写入。没有把私有卡全文或客户数据发送给 Exa。agent-reach CLI 不在环境中，更新检查未运行。
- `doctor` 返回成功但仍报告 `matplotlib/openai` 模板依赖缺项；不据此称所有模型环境可用。

**保留反面论点**：近期顶刊并不一定比成熟论文更适合工程化；更强方法通常需要更细数据、更严格识别和更多审核。如果 R1/R2 的输入机制不成立，优先增强现有卡的边界或继续找论文，而非强行新增。
