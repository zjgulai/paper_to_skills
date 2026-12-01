---
title: native.sagegogo.com 3+50 岗位职责边界与 paper2skills Skill 选题查漏补缺方案
date: 2026-12-01
status: approved
scope: 3+50 组织映射审计、10 个新 Skill 选题、4 步 Paper→Skill 流水线规划
evidence_sources:
  - native.sagegogo.com:/opt/sanbao-orgmap/src/orgmap/sources/source-snapshot.json
  - artifacts/taxonomy-baseline-2026-12-01.json
  - paper2skills-skills/playbook-generator/scripts/p4_quota.py
  - paper2skills-skills/playbook-generator/scripts/config/biz_nodes_catalog.yaml
---

# native.sagegogo.com 3+50 岗位职责边界与 paper2skills Skill 选题查漏补缺方案

## 1. 背景与实测基线

### 1.1 `paper_to_skills` 资产基线（2026-12-01）
- **Skill 卡片总量**：**1,360** 张（有效 **1,312** / 空壳 **48**，占比 3.5%）。
- **业务轴裁决覆盖**：**7 业务域 × 59 业务节点**（`biz_nodes_catalog.yaml`），`skill_biz_map.yaml` 已裁决 **1,348** 条（有效 1,311 + 空壳 37），`validate_taxonomy_assets.py` 为 **PASS**。
- **站点图谱**：`make build` 实测站点边 **10,443** 条，线上已同步至 `https://skill.sagegogo.com`。

### 1.2 `native.sagegogo.com` 3+50 组织实测结构
从 `81.68.192.59:/opt/sanbao-orgmap/src/orgmap/sources/source-snapshot.json` 提取的 `dossiers` 共 **53 席位**：
- **3 席管理层**：`MGT-001`..`MGT-003`
- **50 席专业 Agent**：`AGT-001`..`AGT-050`，每席位均定义 `soul.who`、`duty.{mission, artifact, metrics, playbook_steps, cr_ao_001_overlay}` 及 3–4 项核心能力标签（`SKILL-AGT-XXX-01..04`）。

---

## 2. 3+50 职责边界 vs 现有 Skill 库交叉审计

### 2.1 业务节点缺口（`p4_quota.py` 实测）
1. **8 个零主卡空节点（`nodes_empty`）**：
   - **在编硬缺口**：`SP-02`（`AGT-001` 品牌/产品线/渠道组合设计）、`SP-03`（`AGT-001` 年度季度战略与目标体系）、`CO-01`（`AGT-024` 渠道店铺与交易模式接入）、`CO-08`（`AGT-025` 企业客户批发分销报价到订单）。
   - **已有辅卡需先收拢（配额减半为 3）**：`CO-10`（`AGT-023`，主 0 / 辅 38）、`TP-07`（`AGT-040`，主 0 / 辅 15）。
   - **HR-5 域外节点（`retrieval_out_of_scope`）**：`IO-05`（人力资源）、`OL-07`（线下门店）。
2. **6 个薄节点（主卡 1–2 张）**：
   - `OL-09` (1，`AGT-040` 支付争议/拒付与资金恢复)
   - `TP-03` (1，`AGT-040` 采购应付发票匹配与付款)
   - `TP-01` (2，`AGT-040` 支付平台结算回款费用与对账)
   - `TP-02` (2，`AGT-040` 企业应收信用催收与坏账管理)
   - `OL-05` (2)
   - `IO-04` (2，HR-5 域外)

### 2.2 3+50 岗位覆盖盲区（`orgmap_snapshot.json` 实测）
- **5 席完全未映射到 59 个业务节点**：`AGT-002`（枢衡·场景自主编排与异常协调）、`AGT-048`、`MGT-001..003`。
- **16 个 `AGT` 在其主导节点上主卡数为 0**：`AGT-004/005/010/011/012/013/021/025/028/031/036/038/039/047/049/050`。
- **6 个 `AGT` 在至少一个主导节点上主卡 `<=2` 或为 0**：`AGT-001/009/018/023/024/025/040`。

---

## 3. 10 个新 Skill 选题方案（已排除现有库重复卡）

已核对现有 `paper2skills-vault/*/*.md` 文件名（排除 `Multi-Currency-PnL-Reconciliation`、`Cross-System-Data-Reconciliation`、`Return-Value-Recovery-Auction`、`POMDP-Customer-Service-Triage-Routing`、`Data-Agent-Error-Recovery`、`Compliance-Violation-Auto-Escalation` 等既有卡），提出 **10 个高杠杆新选题**（分 Batch A / Batch B 两批推进）：

### Batch A：5 个 `bvs` 经营、渠道与财务硬缺口卡

| 序号 | 拟定 Skill ID | 目标节点 / 负责岗 | 对应 3+50 业务场景与边界 | 源头路由 |
|---|---|---|---|---|
| 1 | `Skill-Portfolio-Channel-Resource-Allocation` | `SP-02` / `AGT-001` 衡远 | 品牌/产品线/渠道组合多目标预算分配与资源情景比较（`SKILL-AGT-001-02`） | Track 1 (arXiv/运筹优化) |
| 2 | `Skill-Strategic-OKR-Causal-Decomposition` | `SP-03` / `AGT-001` 衡远 | 年度/季度经营目标树拆解与月度经营方差因果归因复盘（`SKILL-AGT-001-01/03`） | Track 1 (arXiv/因果归因) |
| 3 | `Skill-Cross-Channel-Assortment-Localization` | `CO-01` / `AGT-024` 拓域 | 新市场/新平台冷启动选品、本地化定价与交易模式匹配（`SKILL-AGT-024-01..03`） | Track 2 (INFORMS/SSRN + 迁移学习) |
| 4 | `Skill-B2B-Tiered-Contract-Quote-Optimization` | `CO-08` / `AGT-025` 联商 | 企业批发分销阶梯报价、账期信用约束与 Quote-to-Order 转化（`SKILL-AGT-025-01..03`） | Track 2 (INFORMS/SSRN 定价) |
| 5 | `Skill-Three-Way-Invoice-Settlement-Matching` | `TP-01`, `TP-03` / `AGT-040` 清账 | PO-收货-发票三单匹配与平台结算费用容差核对（`SKILL-AGT-040-01..03`；大额核销/打款须 L4 人工放行） | Track 2 (图匹配/实体对齐 + 工程规范) |

### Batch B：5 个 `cvs`、拒付恢复与治理平台零主卡缺口卡

| 序号 | 拟定 Skill ID | 目标节点 / 负责岗 | 对应 3+50 业务场景与边界 | 源头路由 |
|---|---|---|---|---|
| 6 | `Skill-Chargeback-Dispute-Evidence-Scoring` | `OL-09` / `AGT-040` 清账 | 支付拒付/争议胜率预测、证据包组装与申诉 ROI 门控 | Track 2 (成本敏感分类/风控顶刊) |
| 7 | `Skill-Multi-Agent-Dependency-Freeze-Recovery` | `CVS-03` / `AGT-002` 枢衡 | 场景自主编排中的需求分诊、DAG 依赖协调与异常冻结/Saga 回滚（`SKILL-AGT-002-01..04`） | Track 1 (arXiv MAS/工作流恢复) |
| 8 | `Skill-Risk-Based-Internal-Audit-Sampling` | `CVS-05` (`G-05`) / `AGT-005` 守衡 | 风险分层内控抽样审计、证据链交叉复核与利益冲突检测（`SKILL-AGT-005-01..03`） | Track 1 (arXiv 异常图/审计抽样) |
| 9 | `Skill-PreSales-Consultative-Fit-Guidance` | `SA-06`, `AD-03` / `AGT-036` 安心 & `AGT-038` 回声 | 售前高客单母婴场景多轮追问澄清、月龄/尺码适配推荐及体验痛点回流 | Track 1 (arXiv 多轮澄清/推荐) |
| 10 | `Skill-Agent-Runtime-Guardrail-Least-Privilege` | `CVS-04`, `CVS-05` (`G-01/G-02`) / `AGT-049` 稳行 & `AGT-050` 门卫 | Agent 运行期熔断降级、工具调用最小权限校验与越权拦截（`SKILL-AGT-049/050`） | Track 1 (arXiv Agent 安全护栏) |

---

## 4. Paper → Skill 4 步流水线执行设计

1. **Step 1 选题（`paper-选题`）**：
   - 运行 `p4_quota.py` 锁定配额；按 Track 1 / Track 2 双轨检索并执行 `archived_arxiv_ids()` 去重；每题按 10 分制评分，`< 7` 分淘汰。
2. **Step 2 萃取（`paper-萃取`）**：
   - 严格按 `MasterPrompt.md` 生成 ①–⑤ 完整结构；③ 为自包含可运行 Python 参考实现（不依赖外网或未装重型库，打印 `[✓]`）；② 与 ④ 显式写入对应 `AGT-XXX` 权责边界与 L4 人工审批红线。
3. **Step 3 审核（`paper-审核`）**：
   - 逐卡通过 `verify_reproducibility.py`（3 组 `PYTHONHASHSEED` 下 stdout 逐字节一致、`rc=0`、`[✓]` 落在执行块内）；检查 `source:` 真实可溯源（严禁伪造 `NNNN.12345` 占位号）。
4. **Step 4 同步（`paper-同步`）**：
   - 更新 `skill_biz_map.yaml`（含 `evidence_refs` 锚回卡片正文）、`skill_ps_override.yaml`（禁止套模板或编造提升百分比）；运行 `validate_taxonomy_assets.py`（PASS）→ `make build` → `build_taxonomy_baseline.py` → 发布至 `skill.sagegogo.com`。

---

## 5. 已确认的 4 项关键决策与关联文档

1. **覆盖与 HR-5**：聚焦 6 个在编空/薄节点 + 4 个治理/平台零主卡 AGT 缺口，严守 HR-5，`CO-10`/`TP-07` 先收拢辅卡。
2. **双轨源头路由**：ML/治理走 arXiv + 顶会；B2B/财务/渠道走 INFORMS/SSRN/IS 期刊 + 开源工程规范，诚实标注 `source:`。
3. **岗位与节点绑定**：不扩充 `biz_nodes_catalog.yaml`（维持 59 节点），沿用 `bvs`/`cvs` 契约，在卡 ②/④ 显式固化 3+50 红线，单向绑定。
4. **分批与门禁**：先落本套设计文档，再分 Batch A/B（5+5）执行并过全量门禁后上线。

- 规格文档（to-spec）：`docs/superpowers/specs/2026-12-01-orgmap-skill-topics-to-spec.md`
- 拆解工单（to-ticket）：`docs/superpowers/plans/2026-12-01-orgmap-skill-topics-to-ticket.md`
- 架构决策记录（ADR）：`docs/adr/ADR-2026-12-01-orgmap-role-skill-alignment.md`
