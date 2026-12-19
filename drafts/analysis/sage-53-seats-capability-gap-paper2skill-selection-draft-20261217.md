---
title: Sage 53 席数字员工能力缺口盘点与 paper2skill 补充选题
doc_type: analysis
module: paper2skills
topic: sage-53-seats-capability-gap
status: draft
created: 2026-12-17
updated: 2026-12-17
owner: self
source: ai
---

# Sage 53 席数字员工能力缺口盘点与 paper2skill 补充选题

## 0. 目的（行业表达）

以 Sage 53 席数字员工岗位规格作为需求侧，以 paper2skills 现有 Skill 卡片作为供给侧，做一次「岗位 → 交付物 → 方法卡」三层对账：每个席位列出它要交付什么、上游给它什么、下游谁等它交付；把 53 席铺到现有卡片底册上做覆盖判定——covered 的归位、partial 的标注断在哪个子步骤、gap 的直接转成选题队列。下一轮跑 paper2skill 流水线时不再"论文驱动找落点"，而是"岗位缺口驱动找论文"：先圈定卡点（尤其 PRD 已自认的 P0 治理缺口），按业务承重分波萃取，让每张新卡落地时就知道它服务哪一席、补上哪条 BVS/CVS 链。

## 1. 输入与口径

- 图纸：`sage-design-dual-product-atlas-draft-20261216.html`（已抓取解析；嵌入 design-trace JSON：108 原子能力 / 114 仓 / 337 对照 / 116 工作包 / 25 页面 / 6 接缝）。图纸本身不列 53 席，席位规格在：
- 席位权威名册：`paper2skills-skills/playbook-generator/scripts/config/orgmap_experts_3plus50.json`（3 MGT + 50 AGT = 53 席）。
- 席位规格册：`sage-prd-modules-and-nodes-spec-stable.md` Part D（五平面：MGT 3 / PLN-MGT 5 / PLN-OPS 35 / PLN-CTL 5 / PLN-PLT 5），含 D-59 职责槽基线与 D-60 基线处置。
- 上下游承接：13 条 MECE 价值流（9 业务 BVS + 4 能力 CVS）、20 场景、八阶段门禁；主责绑定见 Part C。
- 现状底册：vault 1703 张 Skill 卡片；已确认 P0 证据缺口 = MGT 9 槽 + `SKILL-AGT-005-03` 利益冲突检查 + `DUTY-AGT-004-01` 组织供需研判 + `DUTY-AGT-049-02` 接管恢复（D-60 裁定仅局部步骤映射，不构成覆盖）。

**审查方法**：9 平面逐席审查 + 逐平面对抗核验（19 agent / 220 万 token / 1195 次工具调用）。判定口径：covered=每条核心交付有卡片直接支撑；partial=主交付有支撑但关键子步骤或护栏缺失；gap=核心交付整体无支撑。相邻方法不算覆盖。

## 2. 覆盖率结论

核验后 53 席分布（两平面分歧按证据卡存在改判）：

| 判定 | 席数 | 席位 |
|---|---:|---|
| covered | 12 | AGT-006/009/010/011/012/016/019/028/032/036/038/039 |
| partial | 41 | MGT-001/002/003 + AGT-001/002/003/004/041 + AGT-005/007/008/013/014/015/017/018/020–027/029–031/033–035/037/040/042–050 |
| gap（零证据） | 0 | 无席位核心交付完全无支撑 |

53 席全数过两轮：首轮 9 平面 19 agent（审查+对抗核验+合并），次轮 PLN-MGT 5 席补审（2 agent）。补审 5 席（衡远/枢衡/明镜/知人/守金）经卡片级正文核验后全部 partial，且 15 个候选选题**净新增论文选题 0 张**：全部消解为并入既有波次或转"补强既有卡/交付物模板"。详见 §7。

**结构性判断**：缺口最重的两个域是 21-合规决策（15 张新卡）与 16-智能体工程（11 张新卡）——缺口性质是"治理证据链 + 权限门控"不足，不是算法建模能力不足。控制平面（AGT-005/042/043/044/050）与数据平台平面（AGT-045～049）全数 partial，全部卡在可审计交付物层。

**选题总量（两轮合计）**：新卡 64 张（波1 33 / 波2 21 / 波3 10）+ 补强既有卡 15 项；剔除核验判"已覆盖"的伪缺口 22+5 条、跨席合并 9 组。

## 3. 波 1 — P0（33 张；卡住 BVS 主链交付与 D-60 已确认 P0 治理缺口）

| ID | 卡片标题 | 方法族 / 论文方向 | 服务席位 | 域 | 业务理由（摘要） |
|---|---|---|---|---|---|
| W1-01 | Global-Portfolio-Governance-Decision-Framework | 多目标约束优化 / Pareto 前沿 / 治理护栏 | MGT-001, AGT-001, AGT-003 | 06-增长模型 | 跨域取舍与再分配无治理决策框架 |
| W1-02 | Strategic-Stop-Evidence-Evaluation-Gate | 反证式停止准则 + 前瞻 NPV（real options）+ 在途义务五元证据链 | MGT-001 | 21-合规决策 | D-60 SKILL-MGT-001-03 证据链缺失，止损不可独立复核 |
| W1-03 | Related-Party & Interest-Declaration Registry | 实体关系图谱 + 申报台账 + 决策权血缘 + 误报复盘 | MGT-001, MGT-003 | 21-合规决策 / 08-知识图谱 | 回避只有图遍历，无主数据与申报记录 |
| W1-04 | Constraint Registry & Boundary Governance Engine | 规则即代码 + 版本化约束传播 + 边界案例库 | MGT-003 | 21-合规决策 | 规则无 ID/版本/范围/生效时间即不可追溯 |
| W1-05 | Capability Supply & Registration Audit | 身份/范围注册表 + 七维登记一致性 + 配额日志 + 独立审计 | MGT-003, AGT-047, AGT-050 | 16-智能体工程 | "登记了什么 vs 实际挂了什么"无核验件 |
| W1-06 | Management Cadence Governance Registry | 节拍日历/议程版本化 + 口径快照 + 清结闭环 | MGT-003 | 21-合规决策 | 节拍卡只做逾期扫描，无批准与清结证据 |
| W1-07 | BVS07 Quality & Account Event Governance Ledger | 不可变事件日志 + 外部权威回执 + CAPA + 召回赔偿台账 | MGT-003, AGT-018, AGT-027, AGT-038 | 10-MAS / 21-合规决策 | 五态机已有但证据链缺失 |
| W1-08 | Anomaly Queue Governance Registry | 队列/SLA 规则版本化 + 改派日志 + 超时升级 | MGT-002, AGT-002 | 10-MAS | 简单分派无审计闭环 |
| W1-09 | Rule-Sinking Governance Decision Gate | 规则版本 + 例外史 + 权限冲突 + 回滚监控 | MGT-002, AGT-002 | 16-智能体工程 / 21-合规决策 | 下沉判定只剩 LCB 阈值 |
| W1-10 | Demand-Side Incrementality Portfolio | 因果多触点 + 反事实 uplift + 跨渠道×内容×达人×履约组合优化 | MGT-002, AGT-021, AGT-035 | 15-营销投放分析 / 01-因果推断 | CGO 核心使命"可归因增量组合"欠缺 |
| W1-11 | Falsification-Gate-Refutation-Ensemble | DoWhy 四类 refuter + ACH 竞争假设 + LLM 反例生成 | AGT-005, AGT-007, AGT-029, AGT-030 | 01-因果推断 / 16-智能体工程 | STG-05 MECH-01 硬门禁全库无证伪产物卡 |
| W1-12 | Assurance-Independence & Same-Source-Exposure Gate | 审计独立性 + LLM 自偏好误差 + 溯源污点传播 | AGT-005, AGT-035, AGT-048 | 21-合规决策 / 22-数据采集工程 | 血缘传导不到结论与残余敞口声明 |
| W1-13 | New-Product-Experiment-Portfolio-Orchestration | Bayesian optimal experimentation / EIG + bandit 分配 + 序贯约束 | AGT-008, AGT-035, AGT-024 | 02-A_B实验 | D-60 SKILL-AGT-008-02：无实验组合层 |
| W1-14 | External-Lab-Report & Physical-Receipt Reconciliation | 文档智能取证 + lab↔report↔sample↔SKU 实体消解 | AGT-013, AGT-010, AGT-044 | 21-合规决策 / 22-数据采集工程 | "核报告真伪"全库无卡 |
| W1-15 | Supplier-Capacity Onsite Verification | 设备台账/排产/工时实地核对 + 弹性实测 | AGT-014, AGT-016 | 04-供应链 | D-60 SKILL-AGT-014-02 retain GAP |
| W1-16 | Return-Replacement Idempotent-Budget Workflow | 业务级幂等键 + 额度预算 + 审批状态机 | AGT-037, AGT-020, AGT-033, AGT-015 | 16-智能体工程 / 19-风控反欺诈 | 补发/退款重复执行是资金损失红线 |
| W1-17 | Creator-Seeding Sample-Logistics-ROI Gate | budgeted seeding 组合 + 库存预留 + 因果增量 ROI 门 | AGT-033, AGT-016, AGT-032 | 15-营销投放分析 / 04-供应链 | 寄样核心交付零命中 |
| W1-18 | BVS05 Contact-vs-Commitment Authority Split | 权限分离状态机 + 承诺权策略门 | AGT-034, AGT-036 | 16-智能体工程 | D-36 要求沟通权/承诺权分离 |
| W1-19 | Brand-Ideal Positioning-Asset-Versioning | Keller CBBE + 定位陈述版本化 + claim-evidence 快照 | AGT-029, AGT-030, AGT-031 | 15-营销投放分析 / 08-知识图谱 | BVS-09 定位基线无卡 |
| W1-20 | Brand-Equity-GMV Dual-Layer KPI Reconciliation | BSV 领先 vs GMV 滞后 + Bayesian MMM 长短期分解 | AGT-029, AGT-035, MGT-003 | 15-营销投放分析 | 品牌资产+GMV 双复核无编排卡 |
| W1-21 | BVS01 Dual-Verify Contribution-Profit Gate | 边际 ROAS + 库龄持有边际 + 广告费核销五维对账 | AGT-021, AGT-040, AGT-037, AGT-025 | 23-运营财务 / 06-增长模型 | GMV+贡献利润双核验是 BVS-01 完成条件 |
| W1-22 | Bundle-Combo Joint Constraint Validator | 组合装×大促折扣叠加的库存×利润×底线联合求解 | AGT-026, MGT-002 | 17-价格优化 / 04-供应链 | 叠加折扣后无联合可行性校验 |
| W1-23 | BVS-04 Five-Question Closure Validator | 机会/路径/准入/首单对账/接续闭环 + 移交状态机 | AGT-024, AGT-042, AGT-025 | 06-增长模型 | 相邻卡各答 2–3 问，无统一闭合件 |
| W1-24 | Tax-Nexus Filing-Authority Gate | 法域知识图谱 + 版本化规则引擎 + 申报主体资格台账 | AGT-042, AGT-040 | 21-合规决策 / 23-运营财务 | 未注册即申报、非有权主体签署无阻断 |
| W1-25 | IP-Enforcement Claim-Basis Pack | 全要素规则对照 + DuPont 混淆因素 + DMCA/海关证据要件 | AGT-043, AGT-029, AGT-025 | 21-合规决策 | 现有卡不答"能不能索赔/下架" |
| W1-26 | Market-Certification Dossier Verifier | 证书↔报告↔DoC↔型号实体对齐 + 有效期规则库 | AGT-044, AGT-013, AGT-010 | 21-合规决策 / 22-数据采集工程 | 缺证/过期证书可直接上架 |
| W1-27 | Medical-Claim Redline Detector | structure-function vs disease-claim 语义边界 + FDA/EU MDR 分级 | AGT-044, AGT-022, AGT-028, AGT-030 | 21-合规决策 / 13-广告分析 | 母婴功效宣称是最常见封店触发点 |
| W1-28 | Parallel-Entry-Point Detection | 影子 API 发现 + 网关/DB 授权矩阵差分 | AGT-050, AGT-047 | 16-智能体工程 / 19-风控反欺诈 | DUTY-AGT-050-02 的证据源 |
| W1-29 | Dual-Track Delegation-Boundary Audit | 委托逻辑形式化校验 + 范围/期限/撤权台账版本化 | AGT-050, MGT-003, AGT-033 | 16-智能体工程 | 双轨委托是 Policy Gate 最易绕过边界 |
| W1-30 | Usage-Aware Data Sufficiency Scoring | 按用途的效用型质量读数 + 不确定性量化 | AGT-046, AGT-003, MGT-003 | 12-ML基础 / 09-DataAgent-LLM | 同一份数据对监控够用、对高风险决策不够用 |
| W1-31 | RoleReleaseBundle Seven-State Gate | 七态迁移门禁 + Quarantined 语义衔接 | AGT-049, MGT-003, AGT-050 | 16-智能体工程 / 10-MAS | CVS-04 发布门禁无卡 |
| W1-32 | Takeover-Recovery Workflow | 影响隔离 + 边界冻结 + known-good + Shadow 复验 | AGT-049, AGT-002 | 10-MAS / 16-智能体工程 | D-60 裁定仅局部步骤映射 |
| W1-33 | K0-K8 Knowledge Admission & Dual-Review Pack | 来源分层/哈希/边界 → 双人审核包聚合 | AGT-048, MGT-003, AGT-004 | 08-知识图谱 / 09-DataAgent-LLM | CVS-02 缺的是聚合交付物 |

## 4. 波 2 — P1（21 张；扩面）

| ID | 卡片标题 | 服务席位 | 域 |
|---|---|---|---|
| W2-01 | Cross-Source Market Corroboration & Regime-Shift Watch | AGT-007 | 22-数据采集工程 / 08-知识图谱 |
| W2-02 | Staged-Tranche-Gate Portfolio Investment | AGT-008, MGT-001 | 17-价格优化 / 06-增长模型 |
| W2-03 | Supplier Audit-Pack Deliverable Template | AGT-014 | 04-供应链 |
| W2-04 | Cross-Domain Approval & Authority Workflow | AGT-014, AGT-017 | 24-标签工程 / 16-智能体工程 |
| W2-05 | Production Defect-Rate SPC Alert | AGT-018 | 04-供应链 / 12-ML基础 |
| W2-06 | Quality Isolation Decision Engine | AGT-018, MGT-003 | 04-供应链 / 19-风控反欺诈 |
| W2-07 | Unsellable-Loss Writeback & Joint Acceptance | AGT-017, AGT-020, AGT-040 | 23-运营财务 / 04-供应链 |
| W2-08 | Return-QC Inspection Record Ticket | AGT-020, AGT-018 | 04-供应链 |
| W2-09 | Idempotent-Outbox & Connector Receipt Adapter | AGT-047, AGT-015, AGT-033 | 16-智能体工程 |
| W2-10 | Appeal-Material Auto-Generator | AGT-027, AGT-043 | 21-合规决策 / 09-DataAgent-LLM |
| W2-11 | Retailer Onboarding Automation | AGT-025 | 04-供应链 / 23-运营财务 |
| W2-12 | B2B Fulfillment-Settlement Reconciliation | AGT-025, AGT-040 | 23-运营财务 |
| W2-13 | Entity Invoicing Place-of-Supply Check | AGT-042, AGT-040 | 23-运营财务 / 21-合规决策 |
| W2-14 | Contract Obligation Conflict & Signing Authority | AGT-043, AGT-025, AGT-015 | 21-合规决策 |
| W2-15 | Brand Enforcement Takedown Closed Loop | AGT-043, AGT-029, AGT-021 | 21-合规决策 / 19-风控反欺诈 |
| W2-16 | Evidence-Bound Creative Brief Compiler | AGT-030, AGT-006, AGT-032 | 16-智能体工程 / 13-广告分析 |
| W2-17 | Insight-to-Testable Creative Hypothesis Compiler | AGT-030, AGT-035 | 15-营销投放分析 / 02-A_B实验 |
| W2-18 | Brand×Channel Spec Asset Acceptance Gate | AGT-031, AGT-032 | 20-AI视频生成 |
| W2-19 | Metric-Definition Freeze Workflow | AGT-045, MGT-003 | 09-DataAgent-LLM |
| W2-20 | Skill-Blind-Test-Oracle | AGT-048, AGT-004 | 10-MAS / 16-智能体工程 |
| W2-21 | Industry-Version-Adoption Assessment | AGT-048 | 08-知识图谱 / 16-智能体工程 |

## 5. 波 3 — P2（10 张；技术储备）

W3-01 Quote-Grounded Demand Evidence Pack（AGT-006）；W3-02 Target-Cost Teardown Modeling（AGT-009）；W3-03 ID-UX Review Acceptance-Pack Formulation（AGT-010）；W3-04 ECO Verification Closeout（AGT-011）；W3-05 OTA Canary & On-device KPI Acceptance Gate（AGT-012）；W3-06 Delivery-Breach Claim Evidence Pack（AGT-015/014）；W3-07 Platform-Fee & Commission-Tier Audit（AGT-040/025）；W3-08 Tax Three-Source Variance Attribution（AGT-042/040）；W3-09 DSAR & Child-Data Request Workflow（AGT-044/034）；W3-10 Multilingual Product-Spec KG QA（AGT-036）。

## 6. 补强既有卡（15 项，非新论文选题）

首轮 8 项：U-1 `16-智能体工程/Skill-EVT-DVT-PVT-Stage-Gate-Verification`（AGT-013/011）；U-2 `20-AI视频生成/Skill-Visual-Brief-Asset-Version-Control`（AGT-031）；U-3 `15-营销投放分析/Skill-MMM-Budget-Reallocation-Executor`（AGT-032）；U-4 `06-增长模型/Skill-Tiered-Member-Campaign-Lifecycle-Activation`（AGT-034）；U-5 `24-标签工程/Skill-Decision-Audit-Trail-Ontology`（AGT-035/005）；U-6 `12-ML基础/Skill-Data-Quality-Monitor-Alert`（AGT-046）；U-7 `19-风控反欺诈/Skill-Security-Incident-Containment-Credential-Revoke`（AGT-050）；U-8 `20-AI视频生成/Skill-KOL-Video-ROI-Attribution`（AGT-033，39 行 prod-sync 占位需补全正文）。

PLN-MGT 补审新增 7 项：

- U-9 `23-运营财务/Skill-Portfolio-Channel-Resource-Allocation`（AGT-001）：margin_floor 从权重改为硬约束，补现金时序与版本化审批出口。
- U-10 `16-智能体工程/Skill-Business-World-Model-Goal-Driven-Planning`（AGT-003/001）：输出加多方案 P&L/现金流/风险对比底稿 schema 与停止条件。
- U-11 `01-因果推断/Skill-Strategic-OKR-Causal-Decomposition` + `Skill-Sensitivity-Analysis-Rosenbaum`（AGT-003）：偏差解释底稿强制填写置信分层与反例字段（机制接 W1-11）。
- U-12 `23-运营财务/Skill-Cross-Currency-Liquidity-Sweep-Optimizer`（AGT-041）：代码模板补 `Expected_Inflow` 与备货占用；与 `Skill-Intercompany-Transfer-Pricing-Elimination` 合并为多实体头寸件。
- U-13 `11-AI人文/Skill-Role-Competency-Agent-Qualification-Audit` + `16-智能体工程/Skill-Agent-Workforce-Replacement-Calculator`（AGT-004）：供需矩阵按品牌×市场×渠道×期间聚合并出假设清单（前置：D-60 要求先补 fixture）。
- U-14 `10-MAS/Skill-Agent-Human-Handoff-Competency-Eligibility-Gate`（AGT-004，P2）：补 Lead/Worker 协作拓扑与交接契约。
- U-15 `23-运营财务/Skill-Capital-Allocation-Payback-Stress-Test` + `19-风控反欺诈/Skill-Least-Privilege-Action-Authorization-Gate`（AGT-041）：划拨建议包字段模板 + GO/NO-GO 条件集合形式化（接 W2-09）。

## 7. 跨平面合并（首轮 9 组 + PLN-MGT 补审 5 组）

首轮：M1 证伪门禁 → W1-11；M2 关联方主数据 → W1-03；M3 BVS-07 重大事件台账 → W1-07；M4 幂等/防重/额度 → W1-16 + W2-09；M5 能力登记与供给审计 → W1-05（与 W1-31 划接口）；M6 增量归因组合 vs 约束校验 → W1-10 + W1-22；M7 贡献利润与多源对账 → W1-21 + W2-12；M8 分析独立性与同源敞口 → W1-12；M9 平行入口检测（槽位由 AGT-047 移交 AGT-050）→ W1-28。

PLN-MGT 补审（核验方逐卡读正文后，15 个候选选题消解为以下归属，**净新增论文选题 0 张**）：

| # | 候选选题 | 处置 | 去向 |
|---|---|---|---|
| M10 | AGT-001 Management-Portfolio-Quota-Versioning-Gate（组合配额版本化审批） | 并入 | W1-01（Global-Portfolio-Governance 增"配额包出口"） |
| M11 | AGT-001 Cross-Constraint-Quota-Feasibility-Solver | 转补强 | U-9 + U-15 |
| M12 | AGT-002 Scenario-Institution-Versioning-Registry（场景制度版本化） | 并入 | W1-04（Constraint Registry 增"场景制度"对象类） |
| M13 | AGT-002 Anomaly-Rule-Sink-or-Escalate-Decider | 并入 | W1-09（既有 01/Rule-Sink 卡给三档门禁，缺版本/例外史/回滚） |
| M14 | AGT-003 Decision-Option-Comparison-Workbench 等 3 题 + AGT-004 供需矩阵/五契约包 + AGT-041 GO/NO-GO/资金池 3 题 | 转补强/移交 | U-10～U-15；W1-05/W1-08/W1-11/W2-19 增服务席位 |

关键事实：`DUTY-AGT-004-01` 供需研判与 `SKILL-MGT-002-05` 规则下沉在 vault 已有方法半件（Role-Competency 的 R_c/C_c/Δ_c、Growth-Portfolio-Rule-Sink 三档门禁、Settlement-Reconciliation-Rule-Sink-Audit 双硬门禁），缺的是聚合封装与治理台账，不是论文方法；五契约包无文献族，按论文选题立项只会产出概念卡。

## 8. 边界与未决

1. 真人签署与外部权威行为（申报/发票签署、董事会回避表决、实验室与海关回执、律师主张、资金审批）算法只能交付"该不该签、有无资格签、签了什么"的可审计判定，选题不越界。
2. AGT-004 知人的人事/培训/编制属真人职能，只对可数据化部分立题（W1-33/W2-20 间接相关）。
3. D-60 §3 前置未解除：W1-02/03/04/05/06/07/08/09、W1-12、W1-33 属治理证据补证型，须先补原始证据与 Sage fixture，paper2skill 只供方法半件。AGT-004 的 DUTY-AGT-004-01 供需矩阵同样受此约束（D-60 裁定"待 fixture 证明稳定缺口后再立显式决策"），U-13 排在 fixture 之后。
4. 库内待修复（非选题）：15+ 处错误路径与卡名（补审新增 1 处：`Skill-Agent-Workforce-Replacement-Calculator` 实际在 `16-智能体工程/`，首轮报告写 `10-MAS/` 有误）；`expert_seats` 元数据回填；22/Skill-Privacy-GDPR-CCPA-Collection 为 stub 不得计入覆盖（改引 21/CTrace-Runtime-GDPR-Conformance）；"七维"口径与 DUTY-AGT-047-01 五项明细需对齐。
5. 未核查项：g8 平面约 15 张卡按卡名判断未读正文；若其中某张实质覆盖，对应 gap 应再降级。
6. **补审已收口**（2026-12-17）：PLN-MGT 5 席全部 partial，15 个候选选题净新增 0 张——全部并入既有波次（W1-01/04/05/08/09/11/21/29、W2-09/19/20）或转补强清单 U-9～U-15。首轮报告中"本批未审查 5 席"条目作废。
7. 一个被反复验证的方法学事实：覆盖判定必须落到卡片正文的 `expert_seats` 与机制段——按名相邻会系统性高估覆盖（AGT-041 三题全因漏读同域 own 卡被否），按名判缺口会低估覆盖（AGT-002 两 gap 被 own 卡正文推翻）。后续轮次的选题立项一律要求引用正文证据。

## 9. 数据来源

- 首轮审查原始结果：`tmp/scratch/sage-53-audit-result.json`（9 平面 19 agent 完整审查/核验/合并结论）。
- 补审原始结果：`tmp/scratch/sage-53-pln-mgt-audit-result.json`（PLN-MGT 5 席审查 + 逐卡正文核验）。
- 席位规格节选：`tmp/scratch/seat-registry-part-d.md`；平面切片在 `tmp/scratch/review/`（tmp 区，非长期资产）。
- 席位权威名册：`paper2skills-skills/playbook-generator/scripts/config/orgmap_experts_3plus50.json`（3 MGT + 50 AGT）。
- 设计追溯 JSON：图纸 HTML 内嵌 `design-trace-data`（schema design-trace-20261216，hashes 绑定外部四份来源快照）。
