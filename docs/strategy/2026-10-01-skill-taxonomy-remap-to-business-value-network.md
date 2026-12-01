# Skill 存量重分类：对齐三宝 59 业务节点与原生 3+50 组织

- 日期：2026-10-01
- 状态：**P1 契约资产已落地并通过门禁；P0 已完成（剩 2 项待用户裁定）；修正版已部署上线；P2 阶段 2 已完成（25 个方法域 1,352 条，有效卡片 1,209/1,209 = 100% 覆盖，门禁 PASS）**；P3–P5 待执行
- 线上：`https://skills.lute-tlz-dddd.top`（当前 `build-report` = 1374 页 / 25 方法域 / 9,694 关系行 / 2026-10-01T14:46:17）
- 范围：`paper2skills-vault` 全部 1374 张 Skill 卡片的分类轴改造 + 论文检索/萃取方向重定
- 决策依据：用户 2026-10-01 确认 4 项裁定（见 §2）
- 参照系：`Sage_hub/Sanbao/SanBao_web`（全业务域节点）、`zjgulai/AI-Native-Organization`（原生 3+50 组织，本地镜像 `Sage_hub/AI组织变革`）、`Sage_hub/Career/.codex/context-pack.md`（三宝 C-0xx 已确认决定）

---

## 1. 一句话结论

现有 1374 条 Skill 的**内容覆盖远好于标签覆盖**：知识大体在，但没有一条业务轴能把"业务问题"定位到"该用哪条知识、由哪个岗位交付"。因此第一步不是多买论文，而是**加一条以 59 业务节点为主轴、以 20 个已确认专业责任节点为交付契约的关系轴**，并把选题打分器从"电商关键词命中"改为"缺口配额驱动"；重分类跑完后的 `NONE` 队列会自动给出真实语料缺口，那才是新一轮检索与萃取的方向。

---

## 2. 四项裁定（本文档所有设计的前提）

| # | 裁定 | 后果 |
|---|---|---|
| 1 | 责任轴以**三宝自下而上确认的 20 个专业责任节点**（C-018…C-051）为主，`AGT-001…050` 作为其上的第二视角映射 | 与已定组织设计零冲突；避开 53/55/50 口径争议；**不新增第 21 专业身份** |
| 2 | 主分类轴 = **Sanbao 7 业务域 × 59 场景节点**（非 20 个 SCN 候选场景，非 12 条价值流） | 59 节点自带 owner/deliver/question 与 `lead_agt` 指派，粒度合适且已交叉验证 |
| 3 | 现有 25 个 `NN-中文` 技术域降级为「**方法域 method_domain**」第二视图，对外不再称"业务域" | 消除"25 业务域"与"7 业务域"的口径冲突；不搬文件 |
| 4 | 新品工程侧（IO-04 规格/BOM、IO-05 样品验证、OL-07 保修翻新，对应 AGT-009/010/011/012/013）**显式声明为检索范围外** | 保留标签能力，不投论文检索配额；理由与边界写在 `scope_status: retrieval_out_of_scope` |

---

## 3. 事实基线（全部由文件实测，非引用 AGENTS.md）

### 3.1 存量规模与文档偏差

| 项 | AGENTS.md 声称 | 实测 | 处理 |
|---|---|---|---|
| Skill 数 | 1373 | **1374** 唯一卡片 / 1392 文件（`07-NLP-VOC`、`10-MAS` 下 `00-知识库-Skill卡片` 有 18 张**同 ID 版本分叉**卡片，非重复） | 逐张裁定内容后再决定归档或合并；已发布的 1373 页另缺 1 张卡片（`Skill-Verifiable-Diagnosis-DAG`） |
| 各域合计 | 1034 | 1374 | 表内 340 条陈旧，最严重 `08-知识图谱` 52→**115** |
| 风险事件 | 17 事件 / 193 映射 | **21 事件 / 219 映射**（192 去重，4 条 Skill ID 已悬挂） | P0 修悬挂 + 合并近重复（9≈19、14≈11） |
| ps_override | 1326 | **1341** | 以文件为准 |

### 3.2 卡片元数据实为"文档模式"，不是业务模式

1374 张卡片的 frontmatter 高度一致：`title / doc_type: knowledge / module / topic / status / created / updated / owner / source / roadmap_phase`，另有 **70 种键组合**。其中：
- `owner` 在 1320 张里恒为 `self` —— 占位符，不是 accountable owner；
- `domain` 仅 22 张有，`module` 是事实上的域字段；
- `business_context / maturity / risk_events / agents / playbooks` 等业务字段在 frontmatter 中**接近于零**；
- 业务语义全在正文散文：`⑤ 商业价值评估` 存在率 96.4%，但可解析 ROI 仅 25.5%、可解析优先级仅 44.1%。

### 3.3 现有"业务角色"回答的是"谁建模"

`skill_ps_override.yaml` 的 `{业务角色}面临{场景}` 句式共出现 **315 种自由文本角色**，Top 位：

```
运营 82 · 数据工程师 39 · 算法工程师 19 · 数据分析师 17 · 数据团队 16
运营团队 15 · 数据科学家 15 · 增长运营 14 · 广告投手 12 · 内容运营 12 · 合规运营 12
```

技术职能占据头部，经营岗位（客服负责人 / 选品负责人 / 合规官等）各只有 4–7 条，且**没有任何权威岗位清单可归一**。这是本次重分类要解决的核心缺陷。

### 3.4 跨索引分叉

四套**以文件名字符串为键**的带外索引互不同源、基数各异（25 方法域 / 15 个 agent `cat_key` / 37 个唯一 playbook `tag` / 21 风险事件），并集覆盖 1345/1374 = 97.6%，**33 条 Skill 不在任何索引中**。

### 3.5 溯源是硬约束

`source:` 为 `human+ai`(873) 或 `prod-sync`(165) 的占 **1038/1374 = 75.5%**；仅 256 张卡片 frontmatter 带 arXiv ID；`papers/` 实存 712 个 arXiv 目录（732 PDF）。即 **≥700 张卡片无法回溯到已存档 PDF**，且不存在 card↔paper 索引。

### 3.6 上游选题与萃取没有"缺口导向"能力

- `paper-选题/SKILL.md` 只列 **8 个可选域** → **25 域中 17 个没有上游检索关键词**；
- 选题打分器的「业务适配度」（权重 20%）实为电商词汇命中计数（`_BUSINESS_TERMS`，`cross-border`=1.2，`score=min(10, 3.0+Σw×1.2)`），不含任何岗位/价值流术语；
- `MasterPrompt.md` 有 **18 个按技术域的适配规则块，0 个按岗位的**；
- 三者共同决定"厚域越来越厚"是**机制结果**，不是偶然。

### 3.7 参照系已互相咬合

- Sanbao `index.html`：7 域（战略与经营规划 5 / 洞察到产品创新 8 / 供应到可售库存 10 / 认知到需求 9 / 渠道到订单 10 / 订单到忠诚 9 / 交易到利润与现金 8）= **59 节点**，每节点带 `scope/question/deliver/owner/kpi`；**21 条跨域链 J-01…J-21** 带 `trigger/options/gate/steps/recovery/verify/learning`；**59→`{lead, others}` 岗位指派表**覆盖 48/50 岗（AGT-002、AGT-048 从不出现）。
- AI-Native-Organization：**决策权平面 3**（MGT-001 天時 CEO / MGT-002 地利 38 岗 / MGT-003 人和 12 岗，38+12=50 无重无漏）⊥ **责任平面 4**（经营管理 5 / 业务运营 35 / 独立控制 5 / 数据与Agent平台 5）⊥ **责任域 8**（DOM-01…08）+ **50 岗各自的核心交付**；再叠 **12 条 MECE 价值流（8 BVS + 4 CVS）** 与 20 个 SCN 候选场景。

---

## 4. 六个洞察

**I1｜缺陷在可定位性，不在知识量。** 规则交叉表实测：1374 条按 59 节点词表做 top-1 归属，**1269 可归属 / 105 无处安放**；而这 105 条中 **34 条来自 `08-知识图谱`、13 条 `16-智能体工程`、10 条 `22-数据采集工程`** —— 恰是 3+50 里 AGT-045…050 平台平面 + AGT-005 独立控制的语料。内容在，标签不在。

**I2｜缺口分两种，必须先分层再补，否则会重复采购知识。**（见 §6 的分级）约 7–8 成是**标签缺口**，2–3 成是**内容缺口**。

**I3｜paper2skills 的正确身份是 CVS-02，不是 BVS 页面。** 12 条价值流中 CVS-02「知识与Skill供应 / Skill供应链」结果负责人为 **AGT-048 积知**，而 AGT-048 在 Sanbao 59 节点指派中**从未出现** —— 供给层不进业务指派。本项目缺的正是这一层的自我定位：无版本、无评测绑定、无退役，只有"越来越多的页"。

**I4｜正确形态是多标签关系，不是文件重排。** 一条 Skill 常同时服务 2–4 个节点（价格弹性 → CO-04/CO-05/TP-06）。物理搬目录会同时打断 9,404 个图谱唯一点对、4 套带外索引、`[[双括号链接]]` 与 `paper2skills-code/` 的 23 个目录，收益为负。

**I5｜参照系自身有未定义节点，且正是平台侧 Skill 的落点。** 21 条链的 `steps` 引用了 **G-01…G-05**（法规适用性 / 规则版本 / 合同条款授信 / 全局口径规则 / 合规审计归档），但 **59 节点目录中没有定义它们**（已用脚本在 index.html 中确认：`{"id":"G-.."}` 命中数为 0，仅有引用）。这不是 Sanbao 的笔误可以忽略——它恰好是 AGT-045…050 与 AGT-005 的岗位落点，也就是 I1 里那 105 条无处安放的 Skill 应有的家。

**I6｜重分类本身会制造幻觉标签。** 75.5% 卡片不可回溯，若直接让 LLM 给 1374 条打业务标签，会产生"看似有据"的归属。必须沿用 `MasterPrompt.md` 已有的 claim-ledger 纪律（`L0-unverified`、`material_claims_complete` 缺失即 fail-closed）：标签是**待验证主张**，`label_source=llm` 必须带原文引用。

**I7（2026-10-01 重建后新增）｜"源已修好、站点还是坏的"是本项目最大的隐性风险面。**
为验证诊断页修复而做的这次重建，暴露了三件光读文档读不出来的事：

1. **那 4 条悬挂映射在线上是真的 404**，不是内部数据瑕疵：`https://skills.lute-tlz-dddd.top/skills/{旧ID}.html` 4/4 全 404，修正后的大小写版本 4/4 全 200。
   macOS 文件系统大小写不敏感，本地 `playbook/skills/` 会同时"存在"两种写法，**本地复验必然假阳性**——必须打线上或区分大小写的卷。
2. **站点图谱边数一直被解析器 bug 撑高**：旧构建 15,337 行里，同一对 Skill 被重复挂 `prerequisite`/`extension`/`combinable`，
   同对挂 ≥2 种类型的点对 **3,494** 个；重建后只剩 **183** 个，而**唯一点对只从 9,593 降到 9,404（−1.9%）**。
   也就是说连通性几乎没变，变的是重复计数。根因与修复凭据在 `artifacts/p0-8d-r2c-relation-remediation-2026-08-22/`
   （`parser_subsection_leak_confirmed=true`：兜底逻辑把整段「④ 技能关联」复制进每个关系桶）。
3. **修复完成时间是 2026-08-22，而上一次构建是 2026-08-14** —— 源修好后没重建，所以修正一直没进站点，
   文档也继续引用被 bug 撑高的数字。这类"滞后 8 天且无人察觉"只能靠 *构建产物 vs 源* 的定期对照发现。

推论：P2/P3 的验收不能只看文件与文档，必须**跑一次真实构建 + 链接完整性 + 线上回读**三件齐全才算数
（`check_internal_links.py playbook` 本次结果：81,255 个内部引用，missing 0）。
同时本次产出一个新的缺口信号：**新图上 134 / 1374（9.7%）节点零度**（无任何关联边），
集中在 `08-知识图谱`18、`02-A_B实验`14、`01-因果推断`14、`22-数据采集工程`14 —— 这些 Skill 既无图谱邻接又最可能缺业务标签。

**I8｜站点是 vault 的有损投影，"页面上看不到"不等于"知识库没有"。** 页面不是整篇 Markdown 渲染，而是**按字段抽取**
（`build_playbook.py:2638-2652`）：① 只取第一行进 `algorithm_summary`；② 只取前 8 个 bullet + 前 3 段散文；
③ 只取第一个 code block；④ 关系链接整块渲染；⑤ 前 6 条。实测后果：

- **567 / 569 张含 `$$…$$` 的卡片，其公式在发布页整块消失**（内容也没，不是不渲染）；
  例：`BERT-SRL` 的 `softmax`/`F_j`/`[CLS]`、`HGCN` 的 `d_{\mathbb{D}}(x,y)=\frac{2}{\sqrt{c}}…` 修复前 md 有而 html 无。
  （本文初稿曾把 HGCN 那条写作 `d_D(x,y)=2c⁻¹`，那是我自己探针里的简化串，源文件实际写法如上——已按源文件更正。）
- 因此 §I7 里"摘进 ① 让公式上线"当时是**无效动作**。**2026-10-01 已修**：`PlaybookSkill.algorithm_body` + `render_md_body()` 把 ① 整节渲染上线，含公式块页面 **2 → 569 张**，页数与边数不变、`check_internal_links` missing 0；②/③/⑤ 仍按截断口径抽取（残留 1 张卡 `Skill-IV-Instrumental-Variables` 的公式在 ② 内，仍未上线）。**已部署**（2026-10-01 15:45 构建 → 线上回读：BERT-SRL 4 个公式块、HGCN 2 个、Ontology-Schema-Design 2 个均在页面出现；`/build-report.json` = 1374 页 / 9,708 边 / `2026-10-01T15:45:36`；6 个关键路径首跳全 200）。
- 反向结论仍然成立：②/③/⑤ 还是截断的，**给 Agent 消费应优先读 vault**，抓站点会稳定丢内容。这条决定 KB-For-Agent 的接法。

另三项同期暴露的存量质量缺口（均未修）：
**311 张卡完全无论文来源标记**（严格口径：`## 参考论文` 段 79 张 / 含 arXiv ID 1,015 张 / 任一 1,063 张 = 77.4%）；
**318 种 / 347 次 `[[wikilink]]` 指向不存在的卡片** —— 这就是"**已声明但未建**"的需求加权清单，
比我自己造的关键词包更有依据（如 `Skill-Agent-AB-Testing` 被 4 个域引用），
清单在 `artifacts/p1-harvest-2026-10-01/dangling-links.json`（先前测得 507 种，其中 189 种是代码块内 `[[ ]]` 噪声，已剔除）；
以及 `Skill-BERT-SRL-Event-Frame-Extraction` 已发布版 ⑤ **在算式中途截断**（末行 `= $24,140 /`），
全库另有 17 张疑似截断收尾（多为斜体页脚误报，需细筛定性）。

**测量偏差声明**：§6 的 hit 数来自"中英词表 top-1"规则法，非语义法。已知系统性偏差：`IO-05` 会吸走本该属 `AD-07` 的实验类卡片；`08-知识图谱` 技术词主导导致业务对象漏匹配；纯英文命名（1372/1374）放大中英桥接噪声。因此**方向可信，绝对数字待 P2 用 LLM 裁决 + 人审重新校正**。

---

## 5. 分类模型与契约

### 5.1 三轴 + 一横切

| 轴 | 内容 | 基数 | 性质 |
|---|---|---|---|
| 轴1 业务节点（主分类轴） | 7 域 → 59 场景 | 多标签：1 主 + ≤3 辅 | 帮谁解决哪段业务问题 |
| 轴2 岗位交付 | 20 确认责任节点（主）+ AGT-001…050（第二视角） | 由轴1 派生，不独立打 | 喂进哪个岗位的哪份交付物 |
| 轴3 价值流 | 8 BVS + 4 CVS + 21 链 J-xx(/G 关口) | 多标签 | 处在链条哪一段、哪道关口之前 |
| 横切 方法域 | 现有 25 技术域 | 单值 | **不删、不改名、不搬文件** |
| 决策层（非分类轴） | MGT-001/002/003 | 3 | 仅作视图分组 |

三条车道（lane）：`bvs`（可直接定位业务节点）/ `cvs`（能力供给，走价值流，`biz_primary` 允许为 null）/ `cross_cutting`（方法基础件，多节点复用无单一归属）。后两者存在的意义是**拒绝假归属**——把 RAG 框架或保形预测硬塞给某个业务节点，是比缺标签更糟的错误。

### 5.2 落地产物（P1，已通过门禁）

| 文件 | 作用 |
|---|---|
| `config/skill_biz_map.schema.yaml` | 记录契约（12 字段规则）+ 20 责任节点词表 + 12 价值流 + 21 链 + role_gaps 集群 + 7 条硬性规则 HR-1…HR-7 |
| `config/biz_nodes_catalog.yaml` | 59 节点全量（名称/owner/deliver/question/scope 逐字来自 Sanbao 源）+ lead/contrib 岗位 + role_node/scope_status/gap/映射证据/判定备注；含 `referenced_undefined: G-01…G-05` |
| `config/biz_node_lexicon.yaml` | 59 节点 × 中英双语召回词表（每节点 ≥3 中 + ≥3 英），带防交叉污染约束 |
| `config/taxonomy_gold_labels.yaml` | 27 条金标准：25 方法域各 1 条 + 2 条跨节点歧义裁定样本，含裁定理由与"词表陷阱"记录 |
| `scripts/validate_taxonomy_assets.py` | P1 资产门；`--self-test` 注入 24 类违规验证门禁会变红（主检查 ~2 s / self-test ~30 s） |

`skill_biz_map.yaml`（1374 条的实际标签表）本身在 P2 生成，P1 只交付契约、词表与金标准 —— 避免在没有回归基线前批量写标签。

### 5.3 派生与真值源关系

```
biz_nodes_catalog.yaml ──(59 节点 + role_node)──┐
skill_biz_map.schema.yaml ──(20 节点 / 12 VS / 21 链)──┤
                                                      ├─→ skill_biz_map.yaml (P2 生成，1374 条)
taxonomy_gold_labels.yaml ──(回归基线)───────────────┘        │
                                                              ├→ frontmatter 注入（Obsidian 侧同源）
                                                              └→ 派生：ps_override / handbook_map
                                                                 / risk_events / agents_data（HR-7）
```

现有四套索引的业务归属字段改为派生，只保留各自专有字段；派生 diff 非空即构建失败。

---

## 6. 缺口分层与检索方向

### 6.1 标签缺口（语料在，标签缺）— 占大头，不需检索

| 节点 | 名称命中 | 判定依据 |
|---|---:|---|
| TP-06 商品渠道订单级成本利润 | 126 | 存量最大聚集点 |
| CO-03 站内搜索推荐与商品发现 | 71 | 沉在 25/13 域 |
| SA-02 库存策略分配调拨补货 | 71 | 沉在 04 域 |
| IO-08 产品准入合规与上市后安全 | 62 | 沉在 21/19 域 |
| IO-02 客户声音需求与问题发现 | 59 | 沉在 07 域 |
| OL-02 拣配发运与仓作 | 45 | 沉在 04/18 域 |
| IO-07 / CO-02 商品主数据与刊登 | 29 | 沉在 08/22 域 |
| CO-05 促销折扣清货 | 24 | 被并入定价表述 |
| AD-09 测量事件质量与 Catalog Match | 29 | 沉在 22/13 域 |
| AGT-050 安全权限策略 | 28 | 沉在 19/21 域 |

### 6.2 内容缺口（真缺）— 新检索方向

| 优先级 | 节点 | 现状 | 新关键词包（arXiv 可搜） |
|---|---|---|---|
| **P0** | OL-09 支付争议·拒付·资金恢复 | name_hits=**2** | chargeback prediction, dispute reason-code classification, representment evidence selection, card-network appeal, net fund recovery |
| **P0** | OL-05 取消退款补偿·争议前处置 | name_hits=2 | refund propensity, goodwill compensation uplift, pre-dispute intervention, cancellation save offer |
| **P0** | TP-07 关账·审计准备·内控 | audit 命中 6 条**全为 AI 伦理审计** | continuous auditing, internal control monitoring, close automation anomaly, audit evidence sufficiency, segregation-of-duties mining |
| **P1** | CO-08 企业客户批发分销报价到订单 | name_hits=**1** | B2B quote optimization, trade credit scoring, deal-desk discount ML, wholesale demand aggregation |
| **P1** | OL-04/06/07 服务与体验 | 8 | customer effort score, service recovery paradox, return root-cause taxonomy, reverse logistics grading |
| **P1** | SA-06 产能·排产·生产协同 | 12（多为假命中） | production scheduling RL, capacity planning under uncertainty, supplier lead-time variability, digital-twin shop-floor |
| **P2** | AD-08 品牌资产·知识产权·反仿冒 | 11 | trademark infringement detection, design-patent retrieval, counterfeit listing detection, jurisdiction conflict NLP |
| **P2** | AGT-045/046 口径与主数据治理 | 37（多为 RAG 假命中） | metric definition consistency, ontology matching, schema migration validation, data lineage inference |
| **P2** | AGT-047/048/049/050 平台与能力治理 | 105 无处安放 | tool-use reliability, API hallucination mitigation, skill library procedural memory, agent capability eval, playbook adherence, prompt injection defense, control-plane policy enforcement, agent regression detection, cost-aware routing |

**第二类真缺：手册自己声明要的 Skill（16 条，已登记）**。上表按业务节点算缺口；
`artifacts/hr7-declared-step-gaps-2026-10-01.json` 是从 37 份场景手册的 steps 里反向掉出来的另一份清单——
手册明写要用、库里却没有的卡：`pb-asin-traffic-diagnosis` 8 条、`pb-multi-account-risk-defense` 7 条、
`pb-d2c-brand-building` 1 条。它比节点缺口更硬，因为**已有交付场景在等**，P4 检索配额应与 §6.2 并列输入。
| — | IO-04/05·OL-07 工程与实物服务侧 | 真为空 | **不投配额**（裁定 4），保留标签，理由写入 `scope_status` |

### 6.3 责任网络缺口（回到 Career 讨论，不在本项目自造节点）

59 节点中 **15 个（25.4%）尚无已确认专业责任节点**，聚成 5 簇：

| 簇 | 节点 | 来源侧岗位 | 说明 |
|---|---|---|---|
| 服务与体验 | OL-04, OL-06, OL-07 | AGT-036/037/038/039 | 三宝 20 节点内无任何服务侧责任节点 |
| 交易后资金与争议 | OL-05, OL-09 | AGT-037/040/050 | 与 §6.2 最硬语料缺口重合 |
| 留存与私域经营 | AD-06, OL-08 | AGT-034/039 | C-037 明写不并达人/PR/CRM |
| 独立控制与法定义务 | AD-08, TP-04, TP-07 | AGT-043/042/005 | 属独立控制平面，不属业务专业节点 |
| 渠道手段与经营治理 | CO-03, CO-09, IO-01, SP-03, AD-04 | AGT-022/023/007/001/033 | 搜索推荐/支付预筛/市场情报/目标体系/达人合作 |

**这是本次重分类最重大的发现之一**：三宝已确认的 20 个责任节点覆盖了新品链与持续经营首场景，但**服务与体验、交易后资金、忠诚留存、独立控制四类业务节点仍无责任归属**。这些是 Career 项目的输入，不是本项目可以自行补齐的。

---

## 7. 执行 TODO

**P0 基线冻结（2026-10-01 部分完成）**
- [x] 冻结现状快照 → `artifacts/taxonomy-baseline-2026-10-01.json`
      （生成器 `scripts/build_taxonomy_baseline.py`；连续两次运行输出**字节一致**，可跨进程复现。
      修复前快照留在 `artifacts/p0-taxonomy-baseline-2026-10-01/`）
- [x] 修 AGENTS.md 滞后数字：方法域表 1034→**1374**（约 340 条滞后）、ps 1326→**1341**、
      风险 17/193→**21/219/192**、Solutions 15→**19**、Workflows 27→**32**、Playbooks 33→**37**、
      Skills 页 1037→**1374**；25 技术域对外改称「方法域」。
      边数一开始按旧构建写成 **15,337**，重建后判定该值本身被解析器 bug 撑高，改为双口径
      **站点 9,694 行 / 运行时 6,783 暴露边**（见 §4 I7 与 AGENTS.md「知识图谱边数说明」）
- [x] 修 `risk_events_ontology.yaml` 4 条悬挂 Skill ID（备份留档；diff 恰好 4 行；映射总数不变）
- [x] **为验证修复而做的整站重建（2026-10-01）**：`build_playbook.py` exit 0、零 WARN；
      重建后 `assets/risk-events.json` 悬挂归零、`check_internal_links.py` 81,255 引用 missing 0、
      1374 页全部发布。同时暴露 I7 的三条事实（404 是真的、边数曾虚高、修复后 8 天未重建）。
      **已于 2026-10-01 部署上线**（部署前服务端备份 `html.pre-deploy-20261001.tar.gz`；
      上传 sha 两端逐字一致后才覆盖；覆盖后 5 个抽查文件 sha 与本地全等；
      线上 `build-report` = 1374 页 / 25 域 / 9,694 边 / `2026-10-01T14:46:17`；
      4 条修复链接 4/4 由 404 转 200，4 条旧大小写版本 4/4 为 404）。
      部署中还发现并修掉两个真实缺陷：`tar` 缺 `COPYFILE_DISABLE=1` 导致 1,575 个 macOS `._*`
      文件进了 web 根（已清），以及鉴权层对不存在路径 302→登录页会让"跟随重定向"的状态码验证误判。
      两者已写进 AGENTS.md 的 Build & Deploy SOP。
- [x] **18 张同 ID 版本分叉卡片 → 已取证，14 张判定为旧草稿并归档**（2026-10-01）。
      证据：`artifacts/p0-version-fork-adjudication-2026-10-01/adjudication-evidence.json`；
      动作：`archive/version-fork-2026-10-01/MANIFEST.json`（copy→sha→删源，14/14 相符，顶层未触碰）。
      **本条推翻本文档先前"未发布版更完整、疑似内容回退"的判断**：16/18 的副本是 2026-05-10 旧格式草稿，
      无 python 代码块、无 `[✓] 测试通过` 标记，已发布版反而更长且五模块合规。
      移动为构建中性（`assets.py:33` 非递归 glob；实测 `iter_skill_files` 返回 1374 项含嵌套 0 项）。
- [x] **第 4 张 `VOC-Proxy` 已裁定并合并**（2026-10-01）：归一化重测后**真缺口只有 4 项**
      （`conflict` 人工复核分支 / 否定词检测 / 竞品品牌清单 / 三大断层问题陈述），另摘六维扩展契约 + 四路数据源规模；
      而 **55 原子画像标签、376 标签种子、AIPL 7 主阶段、标签优先级法 是我先前的误报**
      （"55 原子" vs 发布版的 "55个原子" 写法差异导致字符串漏判）——**第四次同类自纠**。
      合并时把扩展契约与四路量级**显式标注"已知未实现 / 未经企业数据核验"**，未改动 ③ 代码与测试标记。
      合并后实测（验证 I8）：② 新增段上线可见，① 新增五块**全部只在 vault**。
- [x] **剩 4 张已逐张裁定并执行**（其中 3 张见上表）：`Semantic-Blueprint` 摘 5 条关系链接后归档；
      `BERT-SRL` 摘 4 条链接 **+ 整个「参考论文」段**（arXiv 1904.05255 / 2104.09570）后归档；
      `ReAct` **决定不摘**（其 5 条边在图谱中已全部存在，摘了是重复；调用链样例落在发布窗口外）；
      `VOC-Proxy` 待你裁定。累计 **17/18 已归档**（第 18 张 `ReAct` 裁定为不摘、副本保留），逐条 sha 校验、顶层卡片未触碰。
      取证第三次纠正了我的判断：我原以为 BERT-SRL 要摘的是"43 行公式"，实测那 4 条 `$$`
      **已发布版全都有且更完整**（`F_j` 多 `(s_k,e_k)`、`G_event` 多 `Δt`）——
      **照原建议动手会摘掉没用的、丢掉有用的**；`## 在工作流中的位置` ASCII 流程图属 vault-only，留在归档副本可取回。
- [x] harvest 后重建验证：页面「论文来源」区出现两条 arXiv 链接、`check_internal_links` 81,266 引用 missing 0、
      门禁 PASS；图谱站点口径 9,694 → **9,708 行 / 9,417 唯一点对（+13）**，
      一条链接会产生正向与反向两类关系行，所以 +9 链接 ≠ +9 点对。
- [ ] 合并 2 组近重复风险事件（9≈19、14≈11）——会改变 diagnostic.html 的症状按钮与映射，属产品可见面变更，待裁定

**P1 契约设计 — 已完成（本文档 §5.2）**
- [x] 59 节点目录 + 7 域 + 21 链 + G-01…G-05 未定义登记
- [x] 20 责任节点词表 + 15 个 UNMAPPED 集群
- [x] 59 × 中英召回词表
- [x] 27 条金标准（25 方法域各 1 + 2 歧义裁定）
- [x] 资产门 `validate_taxonomy_assets.py`：正式跑 PASS，`--self-test` 15/15 违规变红
- [ ] 交第二次独立复核（制作自检不证明有效，依 C-054）

**P2 存量重分类（分批，约 2 周）— 下一步**
- [x] **规则高召回预筛器已完成**（2026-10-01）：`scripts/prefilter_biz_nodes.py` →
      `artifacts/p2-prefilter-2026-10-01/prefilter.json`。1374 张中 1226 有候选、148 判 NONE；
      19 条业务金标准 recall@1 63.2% / **recall@5 89.5%**，歧义样本 1/2；
      带 `--min-recall5` 门槛（不达标退出码 1）；两种 `PYTHONHASHSEED` 下输出字节一致。
      结构性产出：148 张 NONE 里 106 张（72%）来自 `08/16/10/09/22/12` 六个平台/方法域 → 该走 `lane=cvs`；
      候选覆盖最低 8 个节点（`CO-01` 0、`SP-05` 1、`IO-07` 2、`SP-02` 2、`TP-03` 5、`OL-09` 6、`CO-08` 7）
      = 真实缺口排序，取代我此前凭关键词猜的配额依据。
- [x] 金标准回归已内建为门禁：`prefilter_biz_nodes.py` 在 19 条业务用例上 recall@1 63.2% / **recall@5 89.5%**，
      歧义样本 top-5 命中 1/2；`--min-recall5` 不达标退出码 1；两种 `PYTHONHASHSEED` 输出字节一致
- [x] 裁决改为**会话内分批**（`/api/agent` 失败关闭，不可用）：落盘器 `apply_adjudication.py` 拒绝任何手填派生字段、
      写前校验证据必须是 ps 或卡片原文、写后 YAML 回读条数一致才替换文件。
      **已落 16 批 974 条**（16 个方法域；bvs 743 / cvs 168 / cross_cutting 63），
      有效进度 **908/1,209 = 75.1%**（其中 66 条是空壳卡，不计入有效覆盖）；剩余 9 域 301 张有效卡待裁。
- [x] **P2 阶段 2 完成（2026-10-01）：全部 25 个方法域、1,352 条裁决**
      → bvs 1075 / cvs 193 / cross_cutting 84；**有效卡片 1,209/1,209 = 100% 覆盖**（143 条空壳标签按 HR-8 剔除分母）；
      门禁 PASS，主节点 top：CO-03 105、AD-07 97、SA-02 76、SA-01 69、IO-08 65、AD-05 47、OL-08 45、AD-03 44。
- [x] **22 张空壳显式不裁决（已实测，非推断）**：165 张空壳里 23 张无 ps_override，其中 22 张正文 ② 段
      **实质行数 = 0**（逐张数过），按 HR-4 给不出原文引用就无法裁决；第 23 张
      `Skill-Out-of-Distribution-Detection`（771 字节）正文尚存一句可引用描述，已裁但继续按空壳扣分母。
- [ ] **P2 退出标准里还没做的两项**：① 500 条分层抽检 + 同法族一致性的**独立复核**
      —— `audit_family_consistency.py` 显示 7 个方法族无主导节点（uplift 32%、RFM/受众 35%、不确定性 32%、
      本体/主数据 43%、检索/RAG 44%、安全/权限 48%、合规/准入 47%），我逐族看过判为"交付物不同"，
      **但这是我本人的复核，按 C-054「制作自检不证明方法有效」不能算数**；② HR-7：缺陷级 diff 已清零并接成阻断门
      （见下条），但**四索引仍是手写**——handbook_map 只做了增量对齐，risk_events/agents/ps 的归属仍是人工策展，
      真正的"从本表派生 + 站点业务轴投影"属 P3。
- [x] **HR-10：通用技术族的归属判据**（2026-10-01，由第 6 次金标准纠偏确立）。
      HR-9 说"按交付物归属"，但"这是不是方法基础件"仍会误判：我把共形预测三张卡按 schema 里
      「保形预测=方法基础件」的例子统一判成 cross_cutting，金标准把 `Skill-Conformal-Prediction-Demand-UQ`
      纠正回 **SA-01**——判据应是**这张卡片有没有把技术绑定到一个具名业务对象**；
      绑上了（需求情景、安全库存、欺诈检测、VOC 打标）就归该对象走 bvs，
      只有真正无单一归属的通用底座才 cross_cutting。据此回溯纠正 10 条同族判定（含 24 域因果/特征选择族、10 域 Reflexion/Subagent）。
- [x] **同法族一致性检查已工具化**：`scripts/audit_family_consistency.py`（只读，不自动改判）+
      `scripts/p2_queue.py`（按有效卡片排批，分母口径与门禁一致）。审计结果 5 个族无主导节点
      （本体/主数据 47%、检索/RAG 48%、合规/准入 44%），逐族确认后均为"交付物不同"，非判错。
- [x] **门禁自测夹具的静默失效（2026-10-01，实测复现）**：`--self-test` 从 23/23 掉到 **21/23**。
      根因不在地图数据，在**夹具**：地图级变异按 `next(iter(skills))` 取"字典第 1 条"，
      而地图从 86 条长到 974 条后，按字母序排第一变成 `Skill-A-MEM-Agentic-Memory-System`（`lane=cvs` 的空壳卡）。
      隔离复现（直接注入并跑 `validate()`）：
      「bvs 缺主节点」→ 对 cvs 记录置 `biz_primary=null` **是合法值**，错误 0 条；
      「role 手填偏离」→ 对 cvs 记录写 `role_node=C-018` **也是合法值**（cvs 的 role 本就由裁决显式给出），错误 0 条。
      即这两条变异**根本没在测它声称测的东西**，而 self-test 只报"21/23"、不报为什么掉。
      **修法**：变异目标改为按属性挑选（`lane=="bvs"` 的记录、`label_source=="llm"` 的记录），
      挑不到就打印「跳过变异…这不是通过」并拒绝计为通过；顺带把变异夹具文件名加 PID
      （两个 self-test 并发时共用 `/tmp/map_mut_<key>.yaml` 会互相覆盖，读到的可能是对方的地图）。
      教训延伸：门禁增长后必须**重跑 self-test**，否则"门还在"只是上次的事实。
- [x] **HR-7 保守默认口径落地 + 门禁接成阻断（2026-10-01）**：原 19 条 playbook steps 坏引用——
      **3 条重指向**（`Skill-GEO-Generative-Engine-Optimization`、`Skill-Willingness-to-Pay-Estimation` 两条大小写漂移，
      `Skill-Search-Traffic-Ad-Organic-Synergy`→`Skill-Sponsored-Organic-Rank-Synergy` 复用 P0 改名裁定；
      写入前逐条断言目标卡在 vault 存在），**16 条登记为缺口**
      （`artifacts/hr7-declared-step-gaps-2026-10-01.json`：pb-asin-traffic-diagnosis 8 / pb-multi-account-risk-defense 7 /
      pb-d2c-brand-building 1）。9 条 difflib 相近候选**没有一条被自动接受**——里面确有假朋友，逐条裁定成本高于登记。
      渲染层由"灰字裸 ID"改为 **「待建 Skill · 已登记缺口」徽章**，让缺口在页面上可见而不是伪装成引用。
      门禁侧：`validate_taxonomy_assets.py` 调 `hr7.summarize()`，**未登记坏引用直接 FAIL**，已登记只出 WARN（棘轮），
      self-test 加第 24 类注入并反向断言基线缺陷 = 0。实测 `gate=0 selftest=0 hr7=0 queue=0 family=0`，
      `缺陷（必须修）= 0 条；需裁定 = 11 条`（11 条是跨域风险事件/多域 Agent 的画像分散，**属人裁定项，不是缺陷**）。
- [x] **门禁自身的 O(n) bug：135 秒 → 2.2 秒（2026-10-01，cProfile 定位）**：`--self-test` 跑到 45 分钟以上没输出，
      我第一反应是"卡死了"。profile 单次 `validate()` 显示 135.2 s 里 **132.9 s 全在 `validate_biz_map()` 的一行**：
      `sum(1 for k in skills if k in {i for i, v in card_integrity.scan(VAULT).items() if …})` ——
      Python 对 `in` 右侧的集合推导**每条记录重新求值一次**，于是 1,352 × 1,374 = **186 万次文件读**
      （`open` 1,860,389 次）。把扫描提到局部变量后主检查 **2.2 s**、self-test **30 s**，
      而打印出来的统计一个都没变（1209/1209、143 空壳、1081/195/76）——即这纯粹是复杂度 bug，不是口径问题。
      **两条可迁移的结论**：① 门禁慢到没人愿意每批跑，它就等于不存在（HR-7 之所以"一直没接"，部分原因就是这个）；
      ② 输出重定向时 stdout 是块缓冲，"半天没输出"不等于卡住，要判进度看 CPU 时间或加 `-u`。
- [x] **一次自我误报的更正**：我一度据两条"文件不存在/ID 查不到"的检查推断说 05/22 批次可能含臆造 ID。
      复核后的事实是：`batch_05/batch_22/batch_07.json` 里的 ID 全部真实存在且证据为原文，
      累计条数链 800→847→893→932→974 与 `[MAP-NOSKILL]/[MAP-HR4]` 双重校验一致；
      臆造的是我自己回忆里的 ID 名（`Skill-Api-Token-Bucket-Rotation` 等），不在任何已落盘批次里。
      **教训**：判"数据被污染"要用可复跑的校验（门禁+条数链），不能用记忆里的名字去比对。
- [x] **HR-9 裁决口径确立：归属按交付物、不按受益方**（2026-10-01，由金标准连抓两次后写进 schema）。
      两次都是我先按预筛 top1 挂到"谁受益"，门禁报 `[MAP-GOLD]` 才纠正：
      `Skill-AutoPKG-Multimodal-Product-Attribute-KG` CO-03 搜索 → **IO-07 商品主数据**（属性图谱的交付物是可复核的资料包，
      搜索只是受益方，而这正是金标准 `lexicon_trap` 预警的坑）；
      `Skill-Decision-Audit-Trail-Ontology` TP-07 审计准备 → **lane=cvs / C-040 治理资产**。
      同一口径复查后 `Skill-Graph-OKB-Design-SC` 也由 IO-07 改 cvs。**含义**：预筛 top1 只能当线索，不能当裁决。
- [x] **11 张空壳卡本轮显式不裁决**（不是遗漏）：全库 165 张空壳有 23 张连 ps_override 都没有，正文只剩
      "已从生产站点同步"占位，按 HR-4 给不出原文引用就无法裁决。已覆盖 8 域里占 11 张
      （`08-知识图谱` 8、`16-智能体工程` 2、`12-ML基础` 1），等内容重建后补。
- [ ] 500 条分层抽检（每方法域 20）+ 同法族同主节点一致性检查
 → 注入 frontmatter → 四索引改派生 → diff 必须为空
- [ ] 退出标准：100% 卡片有 `biz_primary` 或显式 `null+lane`；≥90% 有 `label_source∈{rule,human}`；
      构建后 1374 页；**图谱基线以 2026-10-01 harvest 后为准（站点 9,708 行 / 唯一点对 9,417 / 运行时 6,783 暴露边）**，
      业务轴重分类本身**不得改动图谱边**；任何边的增减都必须是有登记的有意新增/删除（见 §4 I8 与 AGENTS.md ⑥），
      不允许"数字自己动了"；并跑 `check_internal_links.py playbook` 要求 missing 0

**P3 投影与导航（3–5 天）**
- [x] **第一刀已完成并上线（2026-10-01 22:09）**：新增 `scripts/builders/biz_axis_builder.py`
      （纯函数投影，写盘仍由 `build_playbook.py` 负责）→ `/business/index.html` + **59 个节点页**，
      侧边栏加「业务价值网络」区。投影成员数**逐条对齐真值表**：1,081 条主归属、辅标签 0 偏差，
      构建期两条断言（节点页数 == 59；节点页主归属合计 == 真值表 `biz_primary` 条数）。
- [x] **Skill 详情页业务条带已完成**：1,374 页全出（1,352 条显示主/辅节点 + 车道 + 责任节点或兜底岗；
      22 张未裁决卡显示"未裁决业务归属"并说明原因，**不留白**，否则空洞会被读成"没这个区"）。
- [x] **投影口径的三条诚实约束**（写进 builder 的模块注释，实现时逐条落地）：
      ① 空壳卡单独计数并从有效分母扣除，节点页显示"105 张（有效 93 / 空壳 12）"这种形式；
      ② cvs 195 / cross_cutting 76 **在总览页独立成区**——只按节点列目录会让它们整体隐身，制造新的假覆盖；
      ③ 8 个无主节点（CO-01/CO-08/CO-10/IO-05/OL-07/SP-02/SP-03/TP-07）在页面上标"真实内容缺口，
      已计入 P4 配额依据"，与 §6.2 的节点缺口并列成两份输入。
- [x] **投影 ↔ 真值表对账已接成门**：`validate_taxonomy_assets.py::check_projection()` 读
      `playbook/build-report.json` 的 `business_axis` 与门禁自己算出的 `stats` 比对（两边都不手抄常量）；
      self-test 第 25 类注入 `adjudicated + 7` 断言变红 + 反向断言基线一致。
      **站点未重建时该项拒绝计为通过**（打印"跳过变异…这不是通过"、self-test 退出码 1），
      报告里没有该块时只出 WARN——不做成永远红的门。
- [x] **一次被自家治理挡下的构建**：业务轴页面首次生成即 `fail_unscoped_metric_pages: business/index.html`。
      根因不是页面有商业声明，而是指标正则把节点问句与紧邻计数连成一体
      （"增长究竟来自投放、促销还是自然变化？ CVS 195" 命中 `增长…\d`）。
      **没有去放宽正则**，而是给每页补 `render_evidence_statement` 证据契约，
      写明"这些是标注计数，不是客户覆盖率；卡片自带 ROI 与百分比仍是待企业数据验证的估算"。
- [x] **站点文案「业务域」→「方法域」**：实测**已无** "25 业务域" 这类错标（残留 84 处 `业务域` 里
      60 处是新建 `/business/` 页对 7 个业务域的正确用法，其余是卡片正文里"开拓新业务域"＝业务线语义）；
      导航文案 `按领域浏览` 已改为 **`按方法域浏览`**。
- [x] **第二刀已完成并上线（2026-10-01 22:09）**：
      ① `/roles/index.html` + **20 个 C-xx 责任节点页**（该职责覆盖哪些节点、能调用哪些 Skill，按节点分组并列有效/空壳）
      + 15 个无责任节点的**簇表**（兜底岗与缺口原因逐字来自 `role_gaps.clusters`）
      + **48 个被指派岗**（AGT 编号）能力清单表；**明确不复制 50 岗名单**——名称与编制真值在外部
      `AI-Native-Organization/docs/05-agents/ROSTER.md`（只读），抄进来会造出第二个真值源并混用 50/53/55 口径。
      ② `/value-stream/index.html` + **12 流页 + 21 链页** + **26 Agent ↔ 业务轴落点表**（只读派生，未改 `agents_data.py`）。
      诚实口径：283 条流标注里 7 条 BVS 行**记录级归属为 0**，页面写"这是标签缺口不是内容缺口"
      （bvs 记录按契约靠节点定位）；21 条链 1,056 条标注**全部停在链级**，`chain_gate` 带 G 后缀 **0 条**，
      页面据此声明"G 级关口未落地（HR-6），不推断进度"。
      ③ **诊断页症状 → 业务节点绑定**：`risk-events.json/js` 每条事件加 `biz_nodes`（成员 Skill 主归属并集，构建期现算），
      浏览器实测点击「用户流失风险」出 6 个节点芯片（OL-08 13 / AD-06 3 / AD-07 2 …），链接可达。
      ④ **业务节点进全局搜索**：`PLAYBOOK_DATA.biz_nodes` 59 条，节点命中排在 Skill 前并带自己的证据契约
      （"标注计数 · 非效果证明"）。
      ⑤ **投影对账扩到 6 项**（`roles_pages / stream_pages / chain_pages / chain_records_total /
      stream_records_total / agts_referenced`），期望值全部由门禁从契约与真值表现算
      （`biz_roles_total=20 / biz_streams_total=12 / biz_chains_total=21 / chain_records=1056 /
      stream_records=283 / agts_referenced=48`）；self-test 的 P3 注入升级为**一次三处分叉、要求三处全被抓**，
      防"只比对了第一个字段"的字段级漏检。实测 `gate=0 selftest=0(25/25) baseline=0`，
      内部引用 89,931 → **97,198、missing 0**。
- [x] **第二刀顺手修掉一个会咬人的旧实现**：`rootPrefix()` 原来写死目录清单
      （`skills/domains/topics/workflows/playbooks/graph`）判断相对深度。新增一级目录不在清单里，
      于是从 `/business/` 页面点搜索结果指向 `business/business/OL-09.html` —— **真实 404，
      而 `check_internal_links.py` 查不出来**（它静态解析 HTML 里的 href，不执行 JS 拼出的链接）。
      改为从页面自己的 `link[rel=stylesheet]` 前缀反推根路径（每页都是 `{nav}assets/style.css`，
      该前缀就是深度），旧清单退化为兜底分支；浏览器内 `new URL()` + `fetch` 实测解析正确。
      **可迁移结论**：任何"枚举已知目录"的启发式，在新增目录时都是隐性负债；能从产物自身读出深度就别枚举。
- [x] 回归：页数、边数、既有视图不破 —— 两刀之后仍为 **1374 页 / 25 域 / 9,708 边**（不变），
      内部引用 81,423 → 89,931 → **97,198、missing 0**；`build-report.json` 新增 `business_axis` 块，

**部署侧的额外一课（2026-10-01 22:09，写在这里因为它属于同一类错误）**：新页面部署后全部 302 到登录页，
而 `nginx -t` 绿、`nginx -s reload` 成功、宿主机上 `grep` 也确实看得到新配置。根因是
`skills.conf` 以**单文件**方式 bind mount，Docker 钉的是 inode，我的补丁脚本用 `os.replace`
（改名替换）换了 inode → 容器读的还是老文件。**"配置改了 + 测试通过 + 重载成功"三件齐全，
仍然不等于被验证方（容器 / 线上）读到了它**。最终经批准重建容器（4.4 s，共享反代秒级中断）才生效。
反向断言也补上了：未知路径仍 302（证明没有把鉴权兜底一起放宽）。
      旧字段一个没动；诊断页 / 手册页 / Skill 页在浏览器实测均无横向溢出（711px 视口）。

**P4 缺口闭环（第一轮新萃取，2 周）**
- [x] **配额不再手工估**：新增 `scripts/p4_quota.py` + `artifacts/p4-quota-2026-10-01.json`，
      三池分列（A 供给侧有效主归属分档 / B 手册登记 16 条 / C 悬空链接 318 种加权），
      合计 **35 节点 112 篇**，P0 六节点 33 篇。HR-5 范围外节点由工具内自检强制排除（违规 exit 1）。
      一次真实事故记录：第一版把枚举值写死成 `out_of_scope`（实际是 `retrieval_out_of_scope`）→
      排除数 0，给三个裁定不投的节点分了 22 篇。**"写死字面量"和"手抄数字"是同一类错误。**
- [x] **§6.2 关键词包写入 `关键词库.md`**（19→33 个 `###` 块，每块带节点交付原文 + 配额篇数 + 档位；
      包内是检索词数，**不等于篇数**，已在文件头声明）。
- [x] **`paper-选题` 可选域从 8 扩到"以目录为准"**：`SKILL.md:31-38` 原硬编码 8 个领域，
      与 25 个方法域脱节且无篇数参数 → 改为列目录（实测 25）+ 新增「按业务缺口配额选题」章节。
- [x] **补上已存档去重守卫**（原先完全没有）：`paper_search.py::archived_arxiv_ids()`，
      两级布局 `papers/<域>/<arxiv_id>/` 实测 745 个存档目录 → 索引 711 个 id，
      17 个 slug 命名且正文取不到 id 的目录**显式列进 `archived_unresolved_list`**（不猜标题去重：
      抽查发现这类目录是多论文打包，标题行格式不统一，猜出来的去重比不去重更危险）。
      命中项标 `already_archived` 排到末尾而非丢弃。函数级 + run 链路（stub fetcher）双验证。
- [x] 清掉 `paper-选题` / `paper-同步` 里写死的 `/Users/lute/...` 绝对路径（换机即失效）。
- [ ] **两项影响面更大、需单独决定（未动）**：`paper-审核` 增「岗位交付对齐」维度
      （现 算法25/案例25/代码25/关联10/商业15，无此维）、`MasterPrompt.md` 增模块 ⓪
      （现只有 ①–⑤，全文零"岗位"二字）。
- [ ] `MasterPrompt.md` 增**模块 ⓪ 岗位交付对齐**（业务节点 / 责任节点 / 价值流关口 / 交付物原文 / 不覆盖边界 / 上下游）；审核权重重排为 算法 20 / 案例 20 / **⓪对齐 20** / 代码 25 / 关联 10 / 商业价值 5；⓪ 缺失或填泛称即不通过
      （此条是**待批方案**，原文保留于此；上一版我在改写 P4 清单时把它整条删掉过，
      可再生成的产物里唯一不可再生的是人写下的判断——已按原样补回）
- [ ] 打分器改造：缺口匹配 30% / 实验完整性 25% / 工程可落地 25% / 岗位交付相关度 15% / 创新性 5% + 按缺口配额、厚域封顶（HR-5 强制 `retrieval_out_of_scope` 不入配额表）
- [ ] 先打 3 个最硬缺口：`OL-09 拒付争议`、`OL-05 退款处置`、`TP-07 内控审计`，各 5–8 篇，走全流水线验证闭环可用

**P4 前两轮实测结论（2026-10-01，`artifacts/p4-round-1/` 与 `p4-round-2/`）**

- [x] **改法 1｜放宽查询不得冒充高分**：`build_search_run` 在"原查询 0 命中"时会自动退到 2 词宽查询，
      第一轮这使 **36% 的候选来自兜底路径**（其中仅 24% 带商业信号）——**"查无"被静默转换成"查到了高分"**。
      现在兜底命中一律 `broadened_query=true` 且**最高只能 watchlist**，降级理由写进 `score_reasons`，
      summary 出 `broadened_queries / downgraded_by_broadening`。用 100 分样本做过反证测试（不降到 watchlist 即失败）。
- [x] **改法 2｜关键词包带业务上下文 OR 组**：14 个节点包各加一行「上下文」，
      `build_arxiv_query()` AND 到查询尾部；上下文按节点语义定（TP-07 用 auditing / internal control / ERP，
      不是电商词）。第二轮同批 32 条查询：候选 **91 → 40**，兜底贡献 **36% → 0**（34 条显式降级），
      含商业信号 40% → 47%，**去重守卫首次真实命中**（`2604.25977` 已在 `papers/15-营销投放分析/`）。
- [x] **两条被实测推翻的判断，原文留档**：
      ① 我曾据 `thin_biz_nodes` 说"CO-01/CO-08/CO-10/SP-02/SP-03 在 arXiv 上薄" —— 该字段第一版按
      "任一查询 0 命中"判薄，把**其实有候选**的节点标成没文献；已改为"全部查询都 0 命中才算薄"，
      并另列 `nodes_with_zero_primary_query_partial`。**会驱动"要不要换信息源"的字段，判据方向写反比没有更糟。**
      ② 上一轮我断言"TP-07 在 arXiv 上真薄"，依据是**我自己临时造的一条查询**；
      第二轮用包内 3 条查询实测 18 命中 / 8 候选，**结论作废**（CO-10 仍偏薄：4 条查询 3 条空）。
- [x] **第 3 项已批准并落地（第三轮）**：`score_paper_for_candidate()` 加**节点感知**的 `business_fit_hits`
      （取候选「上下文」OR 组的词，无上下文才退回通用电商词表），命中 0 时**分数照算但 recommendation
      压到 watchlist**，summary 出 `fit_floor_capped`。四条反证测试含"TP-07 用 accounting/ERP 语境必须仍判
      candidate"——证明这道门不是电商专属；并复算确认 R1 那条 93 分 Massive MIMO 已被挡。
      第三轮：候选 91→40→**27**（下限挡 14 条），去重 1 条，`thin_biz_nodes` 空。
- [ ] **但真实精度经人工抽查只有 1/10**（`artifacts/p4-round-3/manual-review-10.json`，我本人判定，
      按 C-054 不算独立复核）：唯一相关的是 CO-01 税号预测（节点交付明写「税务配置」）；
      8 条不相关全部源于**词义歧义**：`wholesale`=电力批发市场、`marketplace`=证券市场、
      `resource allocation`=无线频谱、`control`=控制系统、`audit`=代码审计。
      **所以 47% 那个「含商业信号」指标是虚的，评分下限必要但不充分。**
- [ ] 下一瓶颈不是权重而是**信息源与词义**：① 歧义词须与 `ecommerce|retail|online shopping` 共现才计入 fit；
      ② `fetch_arxiv_results` 目前不支持 `categories`、`sortBy` 写死 `submittedDate`——按节点限定
      `econ.GN / cs.IR / cs.CY / cs.SE` 才是结构性修法；③ CO-10、TP-07 这类节点应换源
      （KDD/NeurIPS 应用赛道、行业白皮书），arXiv 上确实没有。

### P4 策略迭代：冻结决定（2026-10-01，用户裁定）

**五轮 arXiv 检索实验到此停止调规则。** 结论与依据：

| 轮 | 改动 | 候选 | 人工精度 |
|---|---|---|---|
| R1 | 原始流水线 | 91 | 未测（代理指标 40%） |
| R2 | 上下文 OR 组 | 40 | 未测（代理指标 47%） |
| R3 | 商业契合下限 | 27 | 1/10 |
| R4 | +分类过滤 +锚点共现 | 4 | 0/4 |
| R5 | 修「放宽无条件降级」 | 20 | **2/20 = 10%** |

约 130 条查询 → **2 条可用论文**（均属 SP-02：`2511.11646` 产品线扩展 What-If 决策支持、
`2508.06824` 品牌资产与垂直整合）。逐条人工结论见 `artifacts/p4-round-5/manual-review.json`。

**为什么停**：精度在 R3 与 R5 都是 10%，**不随规则松紧变化**——继续加启发式不会把 10% 抬上去，
因为瓶颈是「领域应用型」节点（CO-01 渠道店铺接入 / CO-08 B2B 报价到订单 / SP-03 年度战略目标体系）
在 arXiv 上根本没有对口文献，命中的全是同名不同义的电信/能源/推荐系统论文。

**保留的改动**（净正面，不回滚）：锚点共现规则、`(cat:…)` 分类过滤、`--sort-by relevance`、
非 arXiv 信息源路由（CO-10/TP-07）、已存档去重守卫、放宽只留痕不自动降级。

**恢复迭代的前置条件（二选一，都要先跑实验再动规则）**：
1. **B 池实验**：16 条手册点名缺口（多账号关联检测、设备指纹聚类、流量漏斗归因…）是**方法型**需求，
   arXiv 正好高产。若其精度显著高于 A 池，则 P4 配额应从"节点缺口"倾斜到"手册缺口"——
   这才是能改变决策的证据。
2. **端到端验证**：把 SP-02 那 2 条送完 萃取 → 审核 → 同步，看整条流水线在真实新论文上的产出质量
   （目前 P4 只验证到"选题"这一步）。

**本轮同时记下的自身错误（防止重犯）**：① 给 CO-01 选 `cs.IR` 分类是有害的，分类必须按节点语义选；
② 从 R3 起把「含商业信号」（词表命中率）当精度代理，虚高近 4 倍——**代理指标必须在第一轮就配一列人工抽查**。
      （注：实测后 `TP-07` 属 `consolidate_first`——主 0 / 辅 17，配额已降到 3 篇，先收拢已有卡）

**P5 治理与验收（1 周）**
- [ ] `build-report.json` 增 `taxonomy_version` + `label_source` 分布
- [ ] 验收判据：任一业务节点页可回答"有什么知识 / 缺什么 / 谁负责 / 喂给哪份交付"
- [ ] 把 `NONE` + `contested` 队列长度设为常态化缺口输入（并入 VOID 月度问题银行维护）

---

## 8. 未决问题（不得由本项目单方面定）

1. **G-01…G-05 被引用未定义**（I5）：需 Career 侧确认是否为正式治理节点及其定义。在此之前，平台侧 Skill 一律走 `lane=cvs`，不得临时挂到 AD-09 等邻近节点（HR-6）。
2. **15 个业务节点无专业责任节点**（§6.3 五簇）：需 Career 逐节点讨论，不新增第 21 身份。
3. **Sanbao 两套场景命名不一致**：`index.html` 的 `scenarios` 块与 `assignments` 块在 IO-06/IO-07 顺序、AD/CO/OL 编号上存在两套措辞，尚未统一。本目录以 `scenarios` 块为准，`lead_agt` 以 `assignments` 块为准。
4. **官网 7 业务域 vs 来源 8 责任域**（DOM-01…08）：并存且未映射，本方案不合并。
5. **旧门户 55 角色 / 53 员工能力 Bundle 的口径来源**：至今无核对记录；本方案不使用这些数字。

---

## 9. 复现与验证记录

抽取 59 节点与岗位指派（源文件为单页内嵌数据）：

```bash
# 节点：{"id":"XX-NN","name":…,"scope":…,"question":…,"deliver":…,"owner":…,"kpi":…,"domain":…}
python3 - <<'PY'
import re,json
s=open('/Users/pray/project/Sage_hub/Sanbao/SanBao_web/index.html',encoding='utf-8').read()
pat=re.compile(r'\{"id":"([A-Z]{2}-\d{2})"')
# …字段用 seg.find('"name":"') 逐项取，见 /tmp/gen_assets.py 同源逻辑
PY
# 岗位指派：{"IO-01":{"lead":"AGT-007","others":[…]}}  共 59 条，覆盖 48/50 岗
# G 节点核查：{"id":"G-..", 命中数 = 0；\bG-\d{2}\b 在 chains.steps 中出现 18 次
```

P1 当时的门禁实测（2026-10-01 早段，self-test 此后随 P2/HR-7 扩到 24 类）：

```
$ python3 paper2skills-skills/playbook-generator/scripts/validate_taxonomy_assets.py
  stat nodes = 59 | domains = 7 | lexicon = 59 | gold = 27 | gold_domains = 25
  stat unmapped_roles = 15 | out_of_scope = ['IO-04','IO-05','OL-07'] | skill_files = 1374
  WARN [BASELINE] 存在同名重复卡片：文件 1392 / 去重 1374（差 18 条）
  ✓ PASS 业务分类轴资产自洽                                   EXIT=0

$ ... --self-test
  self-test 15/15 类违规被捕获                                  EXIT=0
```

门禁在 P1 期间实际拦下的 5 个真实缺陷（不是理论风险）：价值流枚举混入非流字段（13≠12）、金标准把 `J-16` 写成业务节点、`Skill-Promotion-ROI-Pre-Post-Analysis` 方法域误标（实为 23-运营财务）、词表交叉污染（IO-05 含"实验/A B"）、基线计数自身有 bug（同名重复被算成 89510）。
