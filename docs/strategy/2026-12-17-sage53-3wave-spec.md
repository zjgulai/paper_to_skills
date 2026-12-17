---
title: Sage 53 席三波选题执行规格（to-spec）
doc_type: spec
module: orgmap
topic: sage53-3wave-spec
status: stable
created: 2026-12-17
updated: 2026-12-17
owner: self
source: ai
---

# Sage 53 席三波选题执行规格

总则（每卡通用验收）：

- 卡片 5 模块齐全；frontmatter 含 `expert_seats`（本规格已给）。
- 业务场景绑定母婴出海跨境，禁止泛化空谈。
- 代码模板 `PYTHONHASHSEED=1/7/42` 三跑复现；证据包七件套落 `paper2skills-vault/papers/<slug>/`。
- `skill_biz_map.yaml` 新增裁决带 `role_fallback_agt`；`skill_ps_override.yaml` 一句话问题—机制投影。
- 域归属沿用该席位既有卡所在域，不新开目录（R29 决策 1 口径）。
- 审核门：总分 ≥7/10、代码 ≥7/10。

## R32（波1 第一批，立即执行）

### S-01 Falsification-Gate-Refutation-Ensemble
- 席位：AGT-005/007/029/030 · 域：01-因果推断（辅以 16-智能体工程）
- 交付：STG-05 MECH-01 证伪门禁产物卡——对任一经营结论输出 DoWhy 四类 refuter（placebo treatment / random common cause / data subset / unobserved confounder）+ 竞争假设（ACH）打分 + LLM 反例生成，落盘 `FalsificationPacket`（反例、替代解释、边界条件、处置记录）。
- 检索：`arXiv "refutation tests" causal DoWhy`、`adversarial causal testing`、`falsification LLM hypothesis`；基线文献 DoWhy arXiv:2206.11151、ACH 族。
- 验收：既有 Sensitivity-Analysis-Causal / Rosenbaum 卡被引用但不重复其单点功能；卡输出是**门禁判定**而非敏感性数值。
- 红线：通过门禁 ≠ 决定正确；卡内明示。

### S-02 Return-Refund-Idempotent-Budget-Gate
- 席位：AGT-037/020/033/015 · 域：16-智能体工程（辅 19-风控反欺诈）
- 交付：退货/补发/退款业务级幂等键设计 + 额度预算约束 + 审批状态机；与既有 Atomix/Payment-Finality/Least-Privilege 卡划接口（引用，不重建事务内核）。
- 检索：`exactly-once side effects LLM agent`、`idempotency key distributed checkout`、`refund abuse detection e-commerce`。
- 验收：给出重复补发拦截的可运行 demo（同键二次调用返回既有回执）；未知态不按成功结案。

### S-03 Medical-Claim-Redline-Detector
- 席位：AGT-044/022/028/030 · 域：21-合规决策（辅 13-广告分析）
- 交付：structure-function vs disease-claim 语义边界分类器 + FDA/EU MDR 宣称分级 + warning-letter 评测集构建方法；输出越线宣称的 BLOCK/REWRITE 判定。
- 检索：`health claim NLP detection`、`dietary supplement claims FDA`、`medical claim extraction regulatory`。
- 验收：母婴样例（"帮助泌乳/改善睡眠" vs 越线表述）判定可复现；词表兜底被明确否定。
- 红线：缺证宣称属不可豁免红线，卡不做豁免判定。

### S-04 Contribution-Profit-Dual-Verify-Gate
- 席位：AGT-021/040/037/025 · 域：23-运营财务（辅 06-增长模型）
- 交付：BVS-01 GMV+贡献利润双核验底账——边际 ROAS、库龄持有边际、广告费核销五维台账、three-way match 扩展；输出联合行动包的利润可行域判定。
- 检索：`incremental profit attribution advertising`、`marketplace fee reconciliation anomaly`、`contribution margin estimation retail`。
- 验收：既有 Contribution-Margin-By-Channel / P&L-Attribution 卡被引用为底件；新卡交付"双核验门"。

### S-05 New-Product-Experiment-Portfolio-Orchestration
- 席位：AGT-008/035/024 · 域：02-A_B实验
- 交付：新品实验组合分配——Bayesian optimal design/EIG + bandit 型组合 + 序贯资源约束；输出继续/转向/停止的实验队列。
- 检索：`Bayesian experimental design portfolio`、`multi-armed bandit experiment allocation`、`sequential testing product launch`。
- 验收：对照单实验卡的差异写明（组合层 vs 单实验层）；D-60 SKILL-AGT-008-02 对应关系注明。

### S-06 Bundle-Combo-Joint-Constraint-Validator
- 席位：AGT-026/MGT-002 · 域：17-价格优化（辅 04-供应链）
- 交付：组合装×大促折扣×库存×利润底线的联合可行性校验（约束求解）；输出叠价后的可行域与触线告警。
- 检索：`promotional pricing constrained optimization`、`bundle pricing integer programming`、`markdown optimization inventory`。
- 验收：基于 Compliancy/Dynamic-Bundle-Pricing 既有卡扩展，给出叠加冲突反例。

### S-07 Demand-Side-Incrementality-Portfolio
- 席位：MGT-002/AGT-021/035 · 域：15-营销投放分析（辅 01-因果推断）
- 交付：流量×内容×达人×履约的跨渠道联合增量归因 + 组合优化；输出 CGO 层可归因增量组合账。
- 检索：`incrementality measurement cross-channel`、`geo experiments marketing mix`、`attribution portfolio optimization`。
- 验收：与既有 MMM 族卡接口写明（增量归因 vs 历史拟合）；杜绝"各渠道单体相加"口径。

### S-08 Creator-Seeding-Sample-ROI-Gate
- 席位：AGT-033/016/032 · 域：15-营销投放分析（辅 04-供应链）
- 交付：budgeted influencer seeding 组合优化 + 样品库存预留 + 因果增量 ROI 门 + 寄样事务动作（引用 Atomix）。
- 检索：`influencer selection budget optimization`、`seeding campaign causal ROI`、`creator attribution incrementality`。
- 验收：寄样-内容-归因断链处给出可运行分配 demo。

### S-09 Contact-vs-Commitment-Authority-Split
- 席位：AGT-034/036 · 域：16-智能体工程
- 交付：客服沟通权/承诺权分离状态机 + 承诺动作策略门（额度/品类/时限）；复用 A2B-Commitment-Design / SOX-SoD 件。
- 检索：`LLM agent policy enforcement authority`、`conversational agent commitment guardrail`、`service recovery authorization`。
- 验收：越权承诺样例被拦、标准回复放行的可复现判定。

### S-10 Parallel-Entry-Point-Detection
- 席位：AGT-050/047 · 域：16-智能体工程（辅 19-风控反欺诈）
- 交付：同范围写入口盘点方法——影子 API 发现（OWASP API9 族）、网关/DB 授权矩阵差分、路由图差分；输出未受控入口证据与封顶 L1 标记。
- 检索：`shadow API discovery`、`authorization drift detection`、`attack surface management graph`。
- 验收："未发现≠不存在"声明入卡；与 DUTY-AGT-050-02 对应注明。

## R33（波1 第二批，非补证型，12 张）

| 卡 | 席位/域 | 检索串（核心） |
|---|---|---|
| W1-14 External-Lab-Report-Reconciliation | AGT-013/010/044 · 21/22 | `document intelligence lab report extraction`、`LayoutLM conformance check` |
| W1-15 Supplier-Capacity-Onsite-Verification | AGT-014/016 · 04 | `supplier capacity verification`、`production audit anomaly detection` |
| W1-19 Brand-Ideal-Positioning-Asset-Versioning | AGT-029/030/031 · 15/08 | `brand equity measurement versioning`、`claim evidence graph` |
| W1-20 Brand-Equity-GMV-Dual-Layer-KPI | AGT-029/035/MGT-003 · 15 | `brand performance long short term MMM`、`adstock decomposition Bayesian` |
| W1-23 BVS04-Five-Question-Closure-Validator | AGT-024/042/025 · 06 | `market entry decision framework data`、`new channel onboarding validation` |
| W1-24 Tax-Nexus-Filing-Authority-Gate | AGT-042/040 · 21/23 | `VAT compliance automation nexus`、`tax rule engine versioning` |
| W1-25 IP-Enforcement-Claim-Basis-Pack | AGT-043/029/025 · 21 | `trademark infringement detection e-commerce`、`counterfeit listing evidence` |
| W1-26 Market-Certification-Dossier-Verifier | AGT-044/013/010 · 21/22 | `certificate verification document AI`、`product compliance knowledge graph` |
| W1-29 Dual-Track-Delegation-Boundary-Audit | AGT-050/MGT-003/033 · 16 | `delegation logic macaroons capability`、`policy diff access control` |
| W1-30 Usage-Aware-Data-Sufficiency-Scoring | AGT-046/003/MGT-003 · 12/09 | `data utility decision context`、`conformal coverage data quality` |
| W1-31 RoleReleaseBundle-Seven-State-Gate | AGT-049/MGT-003/050 · 16/10 | `LLM agent release gating shadow evaluation`、`agent version promotion` |
| W1-32 Takeover-Recovery-Workflow | AGT-049/002 · 10/16 | `agent failure recovery known good rollback`、`incident takeover runbook` |

## R34（波1 补证型，11 张；一律标 `method_only_pending_fixture`）

W1-01 Global-Portfolio-Governance-Decision-Framework（MGT-001/AGT-001/003 · 06）；W1-02 Strategic-Stop-Evidence-Evaluation-Gate（MGT-001 · 21）；W1-03 Related-Party-Interest-Declaration-Registry（MGT-001/003 · 21/08）；W1-04 Constraint-Registry-Boundary-Governance（MGT-003/AGT-002 · 21，含场景制度对象类）；W1-05 Capability-Supply-Registration-Audit（MGT-003/AGT-047/050 · 16，与 W1-31 划接口）；W1-06 Management-Cadence-Governance-Registry（MGT-003 · 21）；W1-07 BVS07-Quality-Account-Event-Governance-Ledger（MGT-003/AGT-018/027/038 · 10/21）；W1-08 Anomaly-Queue-Governance-Registry（MGT-002/AGT-002 · 10，并入仲裁包字段）；W1-09 Rule-Sinking-Governance-Decision-Gate（MGT-002/AGT-002 · 16/21，基于 01/Rule-Sink 既有卡扩写门禁）；W1-12 Assurance-Independence-Same-Source-Exposure-Gate（AGT-005/035/048 · 21/22）；W1-33 K0-K8-Admission-Dual-Review-Pack（AGT-048/MGT-003/004 · 08/09，聚合层不重建检测件）。
检索方向：每卡按方法族列 2–3 串，例 W1-03 `conflict of interest detection entity graph`；W1-07 `recall traceability incident ledger blockchain`；W1-12 `LLM self-preference bias evaluation`、`provenance taint tracking`。

## R35–R37（波2/波3）

逐卡字段同上总则 + 盘点报告 §4/§5 的标题/席位/域；检索串在各轮票内展开。波2 重点域分布：21×5、23×4、04×4、16×3、15×2、其余散点；波3 全为窄环节储备，允许合并轮次。

## R38（补强批 U-1～U-15）

原卡扩写清单见盘点报告 §6；每张补强票交付：新增章节 + fixture 样例 + 复跑记录；触旧卡文件的提交彼此串行。
