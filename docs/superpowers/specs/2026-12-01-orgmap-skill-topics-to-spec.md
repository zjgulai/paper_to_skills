---
title: 3+50 岗位查漏补缺 10 项新 Skill 规格说明 (to-spec)
date: 2026-12-01
status: design_approved
scope: 10 项新 Skill 卡片契约、双轨源头路由、3+50 权责红线与质量门禁
evidence_grade: L0-design
production_status: unchanged
implementation_authorized: false
---

# 3+50 岗位查漏补缺 10 项新 Skill 规格说明 (to-spec)

## 1. 目标与非目标

### 1.1 目标
- 围绕 `native.sagegogo.com` 的 3+50 组织能力需求，新增 **10 张高完整性（`ok`）Skill 卡片**，覆盖 `SP-02`、`SP-03`、`CO-01`、`CO-08`、`TP-01/03`、`OL-09` 业务缺口及 `AGT-002`、`AGT-005`、`AGT-036/038`、`AGT-049/050` 岗位能力空白。
- 所有新卡严格遵循 `MasterPrompt.md` 5 段结构、`skill_biz_map.schema.yaml` 契约与站点同源 ③ 可运行门禁。

### 1.2 非目标（明确边界）
- **不修改** `biz_nodes_catalog.yaml` 既有的 59 个业务节点与 `G-01..G-05` 定义。
- **不触碰** HR-5 明确排除的 `retrieval_out_of_scope` 节点（`IO-04`、`IO-05`、`OL-07`）。
- **不反向修改** `native.sagegogo.com` 线上 orgmap 代码或运行态配置（仅单向引用 `AGT-XXX` 与 `SKILL-AGT-XXX-NN`）。

---

## 2. 10 项新 Skill 卡片契约矩阵

| # | Skill ID | Vault 域目录 | `primary_node` | `secondary_nodes` | `lane` | 绑定 `AGT` 岗位 | L4 人工审批 / 不越权红线（须写入 ②/④） |
|---|---|---|---|---|---|---|---|
| 1 | `Skill-Portfolio-Channel-Resource-Allocation` | `23-运营财务/` | `SP-02` | `SP-03`, `CO-04` | `bvs` | `AGT-001` (衡远) | 仅输出资源情景对比与敏感度区间，年度预算最终拍板由 `MGT` 执行 |
| 2 | `Skill-Strategic-OKR-Causal-Decomposition` | `01-因果推断/` | `SP-03` | `SP-02`, `TP-05` | `bvs` | `AGT-001` (衡远) | 方差归因不得直接触发跨部门绩效惩罚，须经经营复盘会确认 |
| 3 | `Skill-Cross-Channel-Assortment-Localization` | `06-增长模型/` | `CO-01` | `CO-03`, `SA-02` | `bvs` | `AGT-024` (拓域) | 新市场合规准入与开店主体资质校验须交 `AGT-045/合规` 复核 |
| 4 | `Skill-B2B-Tiered-Contract-Quote-Optimization` | `17-价格优化/` | `CO-08` | `CO-04`, `TP-02` | `bvs` | `AGT-025` (联商) | 超出标准折扣底线或长账期授信报价必须经 L4 财务/风控审批 |
| 5 | `Skill-Three-Way-Invoice-Settlement-Matching` | `23-运营财务/` | `TP-03` | `TP-01`, `TP-07` | `bvs` | `AGT-040` (清账) | 仅输出匹配结果与差异证据；实际资金打款、调账与坏账核销须 L4 财务放行 |
| 6 | `Skill-Chargeback-Dispute-Evidence-Scoring` | `19-风控反欺诈/` | `OL-09` | `TP-01`, `OL-08` | `bvs` | `AGT-040` (清账) | 高金额拒付自动放弃申诉或法务升级须由风控/财务负责人审批 |
| 7 | `Skill-Multi-Agent-Dependency-Freeze-Recovery` | `10-MAS/` | `CVS-03` | `CVS-04` | `cvs` | `AGT-002` (枢衡) | 异常冻结仅阻断下游自动流转，解除冻结与业务补偿执行须由业务 Owner 确认 |
| 8 | `Skill-Risk-Based-Internal-Audit-Sampling` | `21-合规决策/` | `CVS-05` | `TP-03`, `TP-07` | `cvs` | `AGT-005` (守衡) | 发现利益冲突或舞弊线索时必须独立上报，禁止由被审计岗自身闭环 |
| 9 | `Skill-PreSales-Consultative-Fit-Guidance` | `05-推荐系统/` | `SA-06` | `AD-03`, `SA-03` | `bvs` | `AGT-036` (安心), `AGT-038` (回声) | 涉及婴幼儿医疗/过敏/安全警示问题必须拒答并转人工客服，不做医疗建议 |
| 10 | `Skill-Agent-Runtime-Guardrail-Least-Privilege` | `16-智能体工程/` | `CVS-04` | `CVS-05` | `cvs` | `AGT-049` (稳行), `AGT-050` (门卫) | 严禁运行期动态放宽工具权限白名单；权限提升请求统一 fail-closed |

---

## 3. 双轨源头路由与溯源规范

1. **Track 1（arXiv + 计算机/运筹顶会）**：适用于 `#1, #2, #7, #8, #9, #10`。
   - 必须通过 `paper-选题` 查重（`archived_arxiv_ids()`），并在 `paper2skills-vault/papers/<arxiv_id>/` 落盘 PDF 与摘要。
   - 卡片 frontmatter 写 `source: arxiv:<id>`。
2. **Track 2（INFORMS / SSRN / IS 顶刊 + 开源工程规范）**：适用于 `#3, #4, #5, #6`（纯 arXiv 命中率低的 B2B/财务/渠道节点）。
   - 允许选用可公开核验的运筹/管理期刊论文、SSRN 工作论文或成熟开源工程规范（如 ERP 三单匹配 / 支付拒付风控标准框架）。
   - 卡片 frontmatter 必须写明真实可核验的 DOI / URL / 规范标识，**严禁编造 `NNNN.12345` 占位 arXiv ID**。

---

## 4. 卡片结构与自动化验收门禁

每张新增卡片在进入 `make build` 前必须满足以下硬性检查：

1. **完整性（`card_integrity`）**：状态必须为 `ok`（非 `stub` / `thin`），包含完整 ①–⑤ 段。
2. **③ 代码可运行与可复现（`verify_reproducibility.py`）**：
   - 使用站点同源抽取器定位 ③ 首段 ```python 围栏块。
   - 在仓库根目录 `PYTHONPATH=.` 下，使用 3 个不同 `PYTHONHASHSEED` 运行，**退出码均为 0、stdout 逐字节一致、且 `[✓]` 落在被执行代码段内**。
   - 禁止调用内建 `hash()`（`[CARD-HASH-NEW]` 零容忍），禁止依赖未安装重型库或外部网络请求。
3. **业务轴真值表与校验门（`validate_taxonomy_assets.py`）**：
   - `skill_biz_map.yaml` 记录必须符合 `skill_biz_map.schema.yaml`；`evidence_refs` 必须锚回卡片自身正文（禁止仅锚在 `ps` 上造成循环引用）。
   - `skill_ps_override.yaml` 须手写具体问题陈述，禁止套模板或写入未经 ③ 实测证实的百分比收益数字。
   - `validate_taxonomy_assets.py` 必须输出 **PASS**（0 FAIL）。
4. **站点构建与基线快照**：
   - `make build` 成功生成 `playbook/` 与 `build-report.json`。
   - `build_taxonomy_baseline.py` 生成新快照文件，确认新增卡全部计入有效卡且无新零度节点。
