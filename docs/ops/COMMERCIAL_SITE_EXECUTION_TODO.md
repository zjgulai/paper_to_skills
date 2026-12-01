# paper2skills 商业化网站执行 TODO

更新日期：2026-08-22  
范围：首页商业化改版、证据可信度、转化链路、构建可靠性与上线门禁。  
当前边界：产品、内容与商业化对抗性审计及 P0-6 服务/入口/静态单元已完成受控激活；P0-6I-B6 的到期后生产只读生命周期观察已以 L3 关闭，过期 canary 运行时降级为 visitor，但角色目录 `active` 标志未显式撤销，GA 仍为 NO-GO。P0-7D 已完成本地量化声明处置治理：7725/7725 声明可追溯，4478/4478 量化声明均有显式处置，未处置为 0；因受控证据注册表为空，4478 条全部继续 `retain_pending_validation`，0 条具备完整商业元数据。P0-7E 本地准入门禁已升级为 evidence registry v2 / audit v5：owner、证据等级、仓库内来源和 SHA-256 均失败关闭，非 L4 证据不得晋级；但仍没有取得精确 `claim_id` 白名单与对应脱敏证据，故晋级 0 条，P0-7E 保持未完成。P0-8A/B 已完成本地只读 Runtime Graph 与 MCP/内部 Agent tool adapter；P0-8C Candidate Refresh 已针对当前 exact graph 重编译 3174 项 broad owner queue，全部仍为 pending 且禁止自动变更。P0-8D-R1/R2/R3 已全部完成：固定时间候选两次逐字节一致，为 1374 节点、9694 条静态有效边、6783 条 Runtime 边；原 suite 与阈值未改，仅应用 3 项 exact-bound owner 标签 overlay。完整 R3 的 Recall@5 `0.615385`、Hit@5 `1.000000`、MRR@5 `0.782051`、零结果率 `0.000000`，语义关系错误率 `0.000000`，13 项门槛全部通过，P0-8D 关闭为 `PASS_L2_LOCAL_SHADOW`。P0-8E-PF 已生成 15-pin inactive local registration candidate `p2s-sg-local-1ecc732202e644a6`，public capability diff 为 0，官方 MCP SDK 对 exact candidate 的 4 工具调用全部通过；但 audit 仍为 `pass_with_quarantine`，3174 项 owner review 未完成，Host target 未选择，实际注册、当前 `playbook/` 重建、Web/MAS/模型或生产发布均未授权。完整 P0-7 与 P0-8 发布链路仍未关闭；以上均不授权部署、客户数据读取、企业试点、Agent 在线执行或 GA。

## 1. 北极星与商业闭环

首页只承担一条主链路：

`输入业务问题 → 看到证据计划与数据缺口 → 确认推断边界 → 进入完整诊断 → 形成企业接入意向`

首要指标不是访问量，而是：

- `diagnosis_preview_generated / diagnosis_started`
- `human_boundary_confirmed / diagnosis_preview_generated`
- `qualified_enterprise_intent / diagnosis_preview_generated`
- 报告中“有来源的结论占比”与“待补数据项完成率”

## 2. 对抗性审计结论

### 怀疑型买家

- 首页过去以资源数量和能力规模为中心，不能在首屏回答“能否解决我今天的问题”。
- 百分比、收益、覆盖时长等数字如果没有样本、基线和时间戳，会快速消耗信任。
- “AI 生成结论”若未同时展示来源、缺口和人工确认边界，会被理解为自动化幻觉。
- 当前 `pricing.html` 用占位二维码售卖 `¥299/月`、自动开通、无限调用、永久存储和 API 权益，页面承诺超过已验证交付能力，必须在上线前撤下。

### 企业安全与法务

- 仓库仍出现明文凭据模式：`AGENTS.md`、`darwin_evolve.py`、`darwin_evolve_v3.py`；仓库根目录还存在私钥文件 `ai_video.pem`。不得把“文件权限为 600”当作密钥治理完成。
- 首页构建器中的飞书 webhook 默认值已移除，但历史暴露风险仍要求轮换，而不只是删字符串。
- 正式诊断缺少可公开核验的数据处理说明、保留周期、删除路径与第三方处理者清单。

### 内容与证据审稿人

- 旧构建报告与当前源码状态存在时间差；当前 `playbook/build-report.json` 不能自动证明今天的全量构建可重现。
- 1190 个 `Skill-*.md` 中有 1186 个不能按 UTF-8 解码；在恢复原始内容前，不能把旧静态输出宣称为当前源码的可复现产物。
- 首页已把不可核验的确定性数字改成“中等 / 待接入 / 人工确认”，并明确这是示例诊断。
- Agent、Skill 与成熟度报告仍存在大量缺少样本、基线、窗口和来源的精确结果数字，需要统一纳入证据契约。

### 架构与维护者

- Graphify 识别出的首页主链路是：`render_index()` → `render_pages()` / `build_preview()` → `build()`，样式来自 `build_css()`；因此所有持久化改动必须落在生成器源码，而不是 `playbook/` 输出目录。
- 已建立 `.graphifyignore`，排除构建产物、虚拟环境、异常内容源和压缩资产；本轮 Graphify 代码图包含 13,598 个节点、29,058 条边，`render_pages()` 仍是需要重点控制的生成器枢纽。
- `render_index()` 的直接影响面包括 `render_pages()`、`build()` 与独立预览脚本，适合用单页预览缩短视觉迭代，但不能替代全站构建。
- 公网域名当前跳转登录页，尚无匿名访客完成商业获客路径的当前证据。

## 3. 已完成

- [x] 用独立商业首页壳替代内部工具式侧栏：首页使用深色主导航与 50/50 诊断工作区。
- [x] 把首屏价值主张收敛为“证据型业务诊断”。
- [x] 增加可操作的问题输入、平台多选、错误态、加载态、成功态与人工确认门槛。
- [x] 增加风险判断、证据计划、当前缺口、建议动作和执行边界。
- [x] 删除首页的虚假精确度表达；示例结果不再声称未经证明的置信度、收益或实时覆盖。
- [x] 移除 `build_playbook.py` 中硬编码飞书 webhook 默认值，改为 `P2S_FEISHU_WEBHOOK_URL`。
- [x] 使用本地 Phosphor 字体子集，避免 CDN 失败与手绘图标。
- [x] 增加移动导航、Escape 关闭、焦点回归、窄屏排版和 reduced-motion 规则。
- [x] 增加 `preview_commercial_home.py`，允许在异常 Skill 源文件未恢复前隔离验收首页。
- [x] 完成桌面、移动、交互、控制台与基本可访问性 QA。
- [x] 完成 2026-08-04 产品、内容和商业化对抗性审计，并保存关键页面截图证据。
- [x] 建立 `.graphifyignore` 并重新生成当前源码的 Graphify 影响图。

## 4. P0：上线前必须完成

### P0-1 恢复 Skill 内容源

- [x] 从 iCloud 完整 Git 对象库的可信提交 `4a4fa0d49e44dfaa50a730293a61dc6269af53d9` 恢复 1186 个不可解码的 `Skill-*.md`；未对未知二进制内容做猜测性“转码”。
- [x] 恢复前保存 1190 个文件的大小、SHA-256、候选 Git OID 与来源批次，并生成含 1186 个原文件的可回滚归档；解压复验 1186/1186、哈希零差异。
- [x] 验收：1190/1190 个 Skill 文件可按 UTF-8 读取；解析器错误现包含完整路径、字节偏移与原因，定向回归 `1 passed`。
- [ ] 独立后续维护：`papers/21-合规决策/2606.01513/` 下 3 个非 Skill 研究附件仍不可解码；它们不影响本次全站构建，但会使全仓 Markdown health check 保持红色。

### P0-2 重建并验证全站

- [x] 在全新隔离目录执行全站构建，确认无 `dup_ps`、无悬挂页面引用、无异常退出。
- [x] 对 1334 个 HTML、77961 个引用执行同口径静态链接爬取；仅排除明确的服务端 `/auth/login` 路由，悬挂引用为 0。
- [x] 对首页、诊断、对话、图谱、手册、方案库、智能体与报告台做关键路径浏览器回归（含交互探针与截图）。
- [x] 比对新旧 `build-report.json`，并补齐构建命令、源输入摘要与哈希（`SHA-256`）证据。
- [x] 验收：构建命令退出 0；核心路由 HTTP 200；浏览器控制台无 error；截图基线通过。

当前证据：P0-2A 链接完整性门禁已通过。构建前静态引用契约验证 37 个 Playbook 目标、1112 条 Skill→Playbook 引用与 194 条 Solution→Skill 引用；隔离构建退出 0，1334 个 HTML、77961 个引用的巡检从 12 条悬挂引用降为 0。P0-2 已通过：P0-2B 浏览器关键路径、控制台、HTTP 与截图基线，以及构建来源版本/输入摘要均已补齐。
P0-2B 执行回执见 [`P0-2B_BROWSER_KEYPATH_RECEIPT.md`](../receipts/P0-2B_BROWSER_KEYPATH_RECEIPT.md)。

P0-2A 执行回执见 [`P0-2A_LINK_INTEGRITY_RECEIPT.md`](../receipts/P0-2A_LINK_INTEGRITY_RECEIPT.md)。

### P0-3 密钥轮换与服务端收口

- [ ] 在飞书、模型 API 提供方和服务器管理面吊销旧凭据；当前缺少管理权限，继续按“已泄露”处理。
- [x] 两个 Darwin 脚本只从环境读取密钥，缺失时 fail closed。
- [x] 旧 `ai_video.pem` 已从项目移到权限为 600 的仓库外隔离目录；它已无法登录目标服务器。
- [x] 用户提供的 `DDDD.pem` 已通过严格主机指纹校验登录，并移到 `/Users/pray/.ssh/paper2skills-production.pem`；新路径与 SSH 别名复验通过。
- [x] 已用只读 SSH 确认生产拓扑：静态站只读挂载到共享 `lighthouse/ai_video_nginx`，API 是宿主机 `p2s-service.service`；未改动任何 Docker 状态。
- [x] paper2skills 专属 Ed25519 已以 `restrict` 选项写入远端；新 SSH、只读 SFTP、旧 RSA 回滚会话和本机默认别名均复验通过。
- [x] `ai_nlp_voc` 专属 Ed25519 已以 `restrict` 写入远端；新 SSH/SFTP/别名均通过，仓库内共享 `DDDD.pem` 已移到仓库外隔离目录。
- [x] `ai_nlp_voc` 首批原子硬化已完成：1 个 tracked 只读执行器改用仓库外专属身份/环境覆盖并启用严格 `known_hosts` 校验，3 份干净 tracked 运维文档移除仓库内旧密钥路径与宽松主机校验；14 个定向测试通过。
- [x] `ai_nlp_voc` 第二批原子硬化已完成：9 个 tracked-clean 脚本全部迁移到仓库外专属身份和严格 `known_hosts` 校验；新增集中式安全契约测试，相关回归共 `107 passed`。
- [x] `ai_nlp_voc` 剩余 1 个 tracked-dirty 文档和 16 个 untracked 脚本已完成所有权/合并审计：16 组脚本与测试共 32 个指纹均匹配既有 `domain_consolidation_pending` 清单，118 个本地测试通过，已划分 U0–U4 与 D0 原子批次。
- [x] `ai_nlp_voc` U0 已完成：Provider retry 改用专属仓库外身份并补齐 `known_hosts_file` 委托参数链；定向回归由 42 增至 `45 passed`，未运行 Provider、SSH 或 staging upsert。
- [x] `ai_nlp_voc` U1 已完成：两个独立只读审计 runner 改用专属仓库外身份、严格 known-hosts 与只读 SQL 包装回归；`19 passed`，未运行 SSH 或数据库查询。
- [x] `ai_nlp_voc` U2 已完成：dictionary/Superset 六脚本的 SSH/SCP 全链迁到专属仓库外身份和严格 known-hosts；`55 passed`，未执行 staging load、metadata write、dataset refresh、SSH 或数据库查询。
- [x] `ai_nlp_voc` U3 已完成：v6.4.1 staging load、Superset metadata sync、dataset refresh、staging dashboard publish 四脚本的 SSH/SCP 全链已迁到专属仓库外身份和严格 known-hosts；定向回归由 `60 passed` 增至 `68 passed`，未执行任何远端或业务写入。
- [x] `ai_nlp_voc` U4 已完成：production preflight、production write、RLS governance 三脚本的直接与双委托 SSH 参数链已迁到专属仓库外身份和严格 known-hosts；定向回归由 `52 passed` 增至 `58 passed`，未执行 SSH、数据库、Superset 或生产写入。
- [x] `ai_nlp_voc` D0 已完成：tracked-dirty `CLAUDE.md` 第 265 行已迁到仓库外专属身份与严格 known-hosts；反向哈希证明原有 46 行新增 diff 未被覆盖，受保护旧引用已归零；未暂存、提交、推送或执行 SSH。
- [x] `ai_nlp_voc` Git 纳入门禁已完成：49 个授权路径形成 9 个本地原子提交（`4384390`–`81b2649`），路径对账 `49/49、0 missing、0 unexpected`，最终 `260 passed`，暂存区为空；原有 46 行 `CLAUDE.md` diff 与其他无关工作区均未混入。
- [x] `ai_nlp_voc` 远端 Git 发布前审计已完成：补齐 4 个 pytest evidence lane 并形成第 10 个本地提交 `8292de1`；最新 `origin/main` 已刷新确认仍为 `0f01e19`，当前为 `0 behind / 135 ahead`。干净完整候选 safe-local `1164 passed`、全量 `1959 passed`。
- [x] 对抗性候选闭包审计已完成：“只重放 10 提交”首提交即冲突，“7 前置 + 10”继续扩张依赖，“51 路径快照”为 `152 passed / 39 failed`；三者均不可发布。唯一通过干净树测试的是全部 135 个提交。
- [x] 三选一已选择选项 1“本地 merge”：候选原本已在 `main@8292de1`，无独立 feature branch；`git merge --ff-only origin/main` 返回 `Already up to date`，前后 HEAD、tracked/untracked 指纹与计数完全一致。干净树全量复验 `1959 passed`，没有新增 merge commit。
- [ ] 远端仍未发布：本地 `main` 相对 `origin/main` 仍为 `0 behind / 135 ahead`；未 push、未建 PR、未 merge 远端、未部署。若未来改变决定，仍需新的独立授权。
- [ ] `ai_nlp_voc` 运行时契约另有系统性漂移：仓库声明 Python `>=3.10`，但 222 个文件使用 `datetime.UTC`；需独立决定提高最低版本或兼容 3.10，不得混入 SSH 迁移批次。
- [ ] 共享 RSA 指纹扫描发现 25 份跨项目本地副本；副本存在不等于活跃使用，需逐项目审计消费者并分批迁移，不得直接删除远端共享指纹。
- [ ] 同一旧 SSH 身份还被 `data_scrapy`、`promptforge`、`ai_nlp_voc` 复用；需为各项目建立独立替代身份后统一退役。
- [x] 当前源码、`playbook/` 静态输出和本次审计产物已完成凭据清理与复扫。
- [ ] 补扫远端服务器、提供方审计日志和历史离线备份；当前本地权限不能证明这些位置已清理。
- [ ] 最终验收仍等待飞书/模型 API 外部吊销回执、共享 RSA 身份的跨项目安全退役，以及新 API 凭据的服务端调用证明。

执行回执见 [`P0-3_CREDENTIAL_REMEDIATION_RECEIPT.md`](../receipts/P0-3_CREDENTIAL_REMEDIATION_RECEIPT.md)。
SSH 专属身份生产变更证据见 [`P0-3_SSH_DEDICATED_IDENTITY_RECEIPT.md`](../receipts/P0-3_SSH_DEDICATED_IDENTITY_RECEIPT.md)。
`ai_nlp_voc` 专属身份证据见 [`P0-3_AI_NLP_VOC_SSH_DEDICATED_IDENTITY_RECEIPT.md`](../receipts/P0-3_AI_NLP_VOC_SSH_DEDICATED_IDENTITY_RECEIPT.md)。
`ai_nlp_voc` 受保护旧引用所有权与合并清单见 [`P0-3_AI_NLP_VOC_PROTECTED_REFERENCE_OWNERSHIP_MANIFEST.md`](../receipts/P0-3_AI_NLP_VOC_PROTECTED_REFERENCE_OWNERSHIP_MANIFEST.md)。
生产环境边界见 [`PRODUCTION_RUNTIME_TOPOLOGY.md`](PRODUCTION_RUNTIME_TOPOLOGY.md)。

### P0-4 建立真实诊断契约

- [x] 定义 `/api/diagnosis` 输入 schema：时间窗、平台、指标、SKU 范围、币种与数据授权。
- [x] 定义输出 schema：事实、外部证据、模型推断、缺失数据、置信度依据、人工确认状态。
- [x] 每条结论绑定来源 ID、采集时间、计算版本和适用边界。
- [x] 超时、缺数、来源冲突、模型失败必须降级为“无法确认”，不得生成假精确答案。
- [x] 验收：契约测试、失败注入、样例报告和人工复核记录均通过。

P0-4 本地门禁已通过：新增证据绑定契约与边界确认记录；首页从本地计时器模板切换为真实 API 请求，接口不可用时明确显示“无法确认”，不会回退生成替代结论。9 个定向契约测试通过，桌面/390px 浏览器交互、控制台与无横向溢出检查通过；样例报告及截图见 `artifacts/p0-4-diagnosis-contract-2026-08-13/`。本次未部署生产，完整模型分析引擎尚未接入，因此契约不会返回“已确认根因”。执行回执见 [`P0-4_DIAGNOSIS_CONTRACT_RECEIPT.md`](../receipts/P0-4_DIAGNOSIS_CONTRACT_RECEIPT.md)。

### P0-5 隐私、合规与承诺一致性

- [x] 本地发布候选已生成隐私说明、30 天应用层保留周期、匿名会话删除/导出渠道与第三方处理者清单。
- [x] 已改正“本页示例不上传”的错误概括：未点击提交时不上传；点击诊断后，问题与平台会发送到同源 `/api/diagnosis`，企业接入另受书面字段与授权门禁约束。
- [x] 当前商业首页唯一案例已明确标注为产品流程假设，披露样本、时间窗、对照基线和企业来源均缺失，不作为客户案例或效果证明。
- [x] 当前页面承诺与本地后端行为完成自动测试、静态反向扫描和浏览器人工核对；服务端远端报告改为显式同意后才允许写入。
- [ ] 验收：法务/安全负责人签字；生产共享 Nginx 的访问/安全日志保留、第三方配置与数据权利链路完成生产对账。

P0-5 本地技术候选已通过：分析统计默认关闭并经用户明确同意后才加载；Agent 报告默认仅浏览器保存，服务端写入要求显式远端同步同意；报告与诊断元数据配置 30 天阈值并提供清理实现；新增匿名会话导出/删除和飞书账号删除接口。P0-6E 生产预检证明直接启用会删除现有 4 条报告和 2 条用量，因此生产 `P2S_RETENTION_MUTATION_ENABLED=0`，真实删除必须进入独立数据操作门禁。定价页、设置页与根 README 同步撤下未经验证的固定价格、SLA、无限调用、数据“不离开飞书”等承诺。当前实现不替代法务/安全签字，也不证明共享 Nginx 日志或生产记录已经执行 30 天删除。执行回执见 [`P0-5_PRIVACY_AND_DATA_BOUNDARY_RECEIPT.md`](../receipts/P0-5_PRIVACY_AND_DATA_BOUNDARY_RECEIPT.md)。

### P0-6 商业承诺与交付能力对齐

- [x] 本地生成器已撤下占位支付、自动开通、`¥299/月`、无限 Agent、永久存储、未验证 API 配额和 SLA 等当前无法证明的承诺。
- [x] 定价页只展示“公开体验”和“企业诊断试点”，未配置自助支付入口。
- [ ] 企业试点在开始前书面确认问题范围、数据范围、交付物、复核人、保留周期和验收方法。
- [x] 侧栏、领域页、设置页和 Agent 用量提示已撤下未实施的 Free/Pro 权益。
- [ ] 公网域名恢复匿名价值页后，分别验证访客、登录用户和企业试点用户看到的能力状态与实际权限一致。
- [x] P0-6I-A 已为 skills 专属入口生成最小匿名 allowlist 候选，保留设置、报告历史、未列出路径和兜底路由的 Portal 保护；48 项契约、本地 12 页浏览器与隔离 `nginx -t` 通过。
- [x] P0-6I-A2 已在逐字节备份、活动 `nginx -t`、单次 reload、34 项正负路由矩阵和自动回滚保护下激活同一哈希候选。
- [x] P0-6I-B2 已完成 Ed25519 issuer/p2s 验签、同机跨 worker 原子 replay、客户端 assertion 拒绝与 skills-only 可选身份 Nginx 候选；生产默认仍为 visitor-only。
- [x] P0-6I-B3 已用精确 Portal 源码、真实隔离 Nginx 和 p2s 双 worker 完成 HTTP 三单元、四 host 旧布尔鉴权和 replay 矩阵；活动单元零漂移，临时密钥/容器/端口已清理。
- [x] 建立共享能力真值源和 `/api/capabilities`，区分访客、飞书登录用户和企业试点用户；登录不自动获得试点权限。
- [x] 撤下前端历史 `/api/chat`、`/api/agent`、链式调用和 MAS→AI 降级入口；当前 26 个 Agent 定义降为只读能力目录。
- [x] `/api/chat`、`/api/agent`、Agent 用量与 MAS 路由按真值固定失败关闭，不调用模型、不记录用量、不回退演示结果。
- [x] 未验签的飞书 callback/event 固定失败关闭；Playbook 和报告页撤下飞书副作用入口。
- [x] API Key 改为仅接受服务端显式配置的精确值；巡检密钥未配置或为空时失败关闭。
- [x] 本地商业承诺清单已与支付、账户、配额、存储、API、数据接入和服务支持能力逐项对账。
- [ ] 验收：在公网生产环境复核角色、Nginx 路由和实际权限，确认部署后仍不存在“页面有、后端无”。

P0-6A 本地技术候选已通过：`paper2skills-services/capabilities.json` 成为前后端共用真值源；新增角色化 `/api/capabilities` 与 `/capabilities.html`。Chat 页面没有发送逻辑，Agent 广场只展示 26 个结构化能力定义，设置页只允许企业试点角色配置候选飞书接入。未验签飞书 callback/event、伪造格式 Key 和空巡检密钥均已失败关闭。29 个服务与页面契约测试、全量构建、静态反向扫描和五页浏览器验收通过。完整承诺对账见 [`P0-6A_CAPABILITY_AND_COMMERCIAL_PROMISE_MATRIX.md`](../strategy/P0-6A_CAPABILITY_AND_COMMERCIAL_PROMISE_MATRIX.md)，执行回执见 [`P0-6A_CAPABILITY_TRUTH_RECEIPT.md`](../receipts/P0-6A_CAPABILITY_TRUTH_RECEIPT.md)。本批次未验证公网部署、试点授予后台或生产 API Key/RBAC，因此 P0-6 总门禁仍未完成。

P0-6B 生产只读核验已完成，证据等级为 L3，结论 **NO-GO**：生产仍是 2026-08-09 旧构建，缺少能力真值与 `/api/capabilities`；Nginx 仍把 Chat/Agent 直连 DeepSeek，旧 callback/event、弱 Key 和 MAS 路由仍存在。共享 Portal 登录尚未映射到三角色模型，生产飞书 OAuth/JWT 配置也未建立。dry-run 显示 1543 个静态文件变化、5 个新增和 1565 个 AppleDouble 删除项；本批未写入或删除。回执见 [`P0-6B_PRODUCTION_READONLY_PREFLIGHT_RECEIPT.md`](../receipts/P0-6B_PRODUCTION_READONLY_PREFLIGHT_RECEIPT.md)。下一门禁必须先完成本地 P0-6C 部署包、最小 `skills.conf` 候选、角色策略和逐单元回滚，不得直接部署。

P0-6C 本地发布候选已完成，证据等级为 L2：默认身份模式改为 `visitor_only`，飞书登录进入能力真值并固定不可用；有效 Cookie/tier、登录与 OAuth 回调负向测试均失败关闭。新增基于精确 baseline SHA 的 `skills.conf` 最小转换器和路由契约测试，生成 static/service/operator-tooling 三包、SHA256 清单与三单元回滚脚本；旧 GitHub workflow 已撤销生产 SSH/删除逻辑，只产出离线候选。40 项测试、全量构建、86668 条静态引用、包可重复性与安全解包通过。由于本批未读取最新生产 baseline、未生成精确生产配置、未执行 `nginx -t`，生产激活继续 **NO-GO**。详见 [`P0-6C_LOCAL_RELEASE_CANDIDATE_RECEIPT.md`](../receipts/P0-6C_LOCAL_RELEASE_CANDIDATE_RECEIPT.md)。

P0-6D 生产隔离 staging 已完成，证据等级为 L4 stage-only：使用新鲜生产 baseline 发现并阻断转换器错误继承 `/api/feishu-callback` URI 的高风险缺陷，修复后 `40 passed`；精确入口候选和三包已上传到 `/opt/paper2skills/staging/p0-6d-20260813T170003+0800/`。服务器端 12/12 文件哈希、安全解包、服务编译、能力真值和路由契约通过；共享 Nginx 容器内临时 `nginx -t` PASS。门禁前后活动文件哈希、服务 PID、Nginx 启动时间和公网构建哈希一致，没有安装、restart、reload 或静态发布。P0-6 生产激活继续 **NO-GO**；下一独立门禁是仅激活并验证服务单元的 P0-6E。详见 [`P0-6D_STAGE_ONLY_EXACT_CANDIDATE_RECEIPT.md`](../receipts/P0-6D_STAGE_ONLY_EXACT_CANDIDATE_RECEIPT.md)。

P0-6E 服务单元已受控激活，证据等级为 L4 service-only：预检阻断了原回滚无法恢复缺失 `capabilities.json`、启动即删除 4 条报告/2 条用量、依赖未锁定三项风险；新候选默认关闭保留删除并锁定现网依赖，41 项测试通过。生产备份和 SQLite integrity check 通过。首次 smoke 因 Uvicorn 端口 readiness 竞态触发自动回滚并完整恢复；修正等待策略后最终激活通过，稳定 smoke 证明 visitor-only、能力真值和 8 个端点失败关闭，旧数据完整。Nginx、静态目录和 Docker 未变化。公网入口仍为旧路由，P0-6 总门禁继续 **NO-GO**；下一门禁为仅切换共享入口的 P0-6F。详见 [`P0-6E_SERVICE_ACTIVATION_RECEIPT.md`](../receipts/P0-6E_SERVICE_ACTIVATION_RECEIPT.md)。

P0-6F 共享入口已受控激活，证据等级为 L4 ingress-only：切换前对抗性探针发现客户端可伪造 `X-Original-URI` 绕过 skills 域 Portal 页面门禁，原候选被阻断；最小修复在 skills server block 中拒绝该客户端头，42 项测试和隔离/活动两次 `nginx -t` 通过。精确备份后原位切换并只 reload，公网 `/api/capabilities=200`、Chat/Agent `503`、伪造头 `400`，Direct DeepSeek 路由清零；Nginx 容器未重启、后端 PID/哈希未漂移、4 条报告与 2 条用量保留、静态构建未变化。当前浏览器无已登录会话，静态 `/capabilities.html` 尚未发布，因此 P0-6 总门禁继续 **NO-GO**。下一产品门禁为静态单元 P0-6G；共享 `auth_gate.conf` 对其他站点的影响另立 P0-S1，不得混合执行。详见 [`P0-6F_INGRESS_ACTIVATION_RECEIPT.md`](../receipts/P0-6F_INGRESS_ACTIVATION_RECEIPT.md)。

P0-6G 静态单元已受控激活，证据等级为 L4 static-only：构建阶段先阻断并清除 14 条 `dup_ps`，42 项契约测试、86668 条静态引用、候选与安全包校验通过。首次激活因 `rsync -a` 将 staging 根目录 `0700` 传播到活动根而触发公网 403，自动回滚精确恢复旧树；发布工具增加 `0755` 规范与断言后第二次激活通过。现网为 1373 Skills / 25 域 / 15337 有效边，1561 文件、零 AppleDouble/零 symlink；服务、Nginx、Docker、数据库均未漂移，Chat/Agent 继续 503 失败关闭。匿名页面仍被 Portal 302 拦截，普通登录/企业试点角色尚无生产证据，因此 P0-6 总门禁继续 **NO-GO**。下一产品门禁为 P0-6H Portal 可见性与角色映射验收；共享 `auth_gate.conf` 其他消费者继续由 P0-S1 单独处理。详见 [`P0-6G_STATIC_ACTIVATION_RECEIPT.md`](../receipts/P0-6G_STATIC_ACTIVATION_RECEIPT.md)。

P0-6H Portal 可见性与角色映射只读验收已完成，证据等级为 L3，结论 **NO-GO**：生产 Portal 的签名 token 只有 `sub/iat/exp`，鉴权成功仅返回空 204；Nginx 没有 subject/tier 身份桥，`p2s-service` 固定 `visitor_only`。匿名及四类伪造身份输入全部失败关闭，但真值源标记访客可用的根页、诊断、Agent、领域、主题、图谱与 Playbook 实际均为 302，仅 `/skills/`、`/assets/`、`/api/` 和 build report 匿名开放。浏览器确认 Skill 页面可见、其大部分导航目标却进入超级管理员登录页。42 项契约测试通过，生产运行单元、哈希和数据库零漂移。下一独立门禁为 P0-6I-A 匿名价值面最小公开候选；签名 tier 桥接另立 P0-6I-B，并受 P0-S1 共享鉴权审计前置约束。详见 [`P0-6H_PORTAL_VISIBILITY_AND_ROLE_MAPPING_RECEIPT.md`](../receipts/P0-6H_PORTAL_VISIBILITY_AND_ROLE_MAPPING_RECEIPT.md)。

P0-6I-A 匿名价值面最小公开候选已完成，证据等级为 L2 本地/隔离候选 + L3 生产只读：候选只开放 10 个精确页面、7 个内容目录与必要的只读 playbook-data 资产，明确保留设置、报告历史、Portal/auth 与兜底路由保护。错误 baseline 哈希失败关闭，6 项定向/48 项全量契约、12 页本地浏览器、服务器逐字节再生成与容器临时 `nginx -t` 均通过。活动 `skills.conf`、服务、静态树、Portal、数据库与容器生命周期零漂移；公网候选页仍为 302，说明尚未激活。下一独立门禁为 P0-6I-A2 skills 专属匿名入口受控激活；P0-6I-B tier 桥接继续独立且受 P0-S1 前置约束。详见 [`P0-6I-A_ANONYMOUS_PUBLIC_SURFACE_CANDIDATE_RECEIPT.md`](../receipts/P0-6I-A_ANONYMOUS_PUBLIC_SURFACE_CANDIDATE_RECEIPT.md)。

P0-6I-A2 匿名价值面已受控激活，证据等级为 L4 skills-ingress-only：活动 `skills.conf` 从 `0d446f…162` 切换为 `d624fe…77d`，保留原 inode；逐字节备份、活动语法检查、一次 reload、34 项正负公网矩阵和 10 个公开/3 个保护浏览器页面均通过，未触发回滚。首轮 smoke 因错误要求 target-only 资产在 baseline 已公开而于写前阻断，修正后全绿。Nginx/Portal 未重启，服务、静态、共享 auth gate 与数据库零漂移。匿名价值链现已上线；普通登录/企业试点仍不可达，P0-6 完整三角色门禁继续 **NO-GO**。下一独立门禁为 P0-S1 共享 Portal 鉴权消费者只读影响审计。详见 [`P0-6I-A2_ANONYMOUS_PUBLIC_SURFACE_ACTIVATION_RECEIPT.md`](../receipts/P0-6I-A2_ANONYMOUS_PUBLIC_SURFACE_ACTIVATION_RECEIPT.md)。

P0-S1 共享 Portal 鉴权消费者只读影响审计已完成，证据等级为 L3：生产有效消费者共 4 个，只有 skills include `auth_gate.conf`，apex systems、mkt、shopify 均在主配置内联并共享 Portal upstream/Nginx 容器。校正后 29 项匿名、无效 Cookie、伪造身份头、伪造 Bearer、内部位置与 API Key 负向矩阵全部通过；当前失败关闭 PASS。Portal token 仍只有 `sub/iat/exp`，无 tier/tenant、无身份响应头、无角色授予/撤销目录，Nginx `auth_request_set=0`，因此 P0-6I-B 生产激活继续 **NO-GO**。下一独立门禁为仅本地的 P0-6I-B1 签名身份断言与三角色目录候选，不授权部署、共享 Nginx 修改或生产账号。详见 [`P0-S1_SHARED_PORTAL_AUTH_CONSUMER_READONLY_AUDIT_RECEIPT.md`](../receipts/P0-S1_SHARED_PORTAL_AUTH_CONSUMER_READONLY_AUDIT_RECEIPT.md)。

P0-6I-B1 签名身份断言与三角色目录本地候选已完成，证据等级为 L2：新增显式 `portal_assertion_v1` 模式、专用仓库外 key 文件契约、`kid` 轮换、120 秒 TTL、issuer/audience/方法/路径绑定、假名 subject、tenant、grant version、撤销/到期/审计检查和进程内一次性 jti。三角色均使用合成目录；默认 systemd 仍固定 `visitor_only`，能力状态未升级。修改前 48/48、定向 15/15、修改后全量 64/64 测试通过；服务包两次构建逐字节一致且明确 `production_authorized=false`。HMAC 双方可签发、replay cache 仅单进程、Portal issuer/Nginx 可信捕获/生产角色审批仍缺失，因此 P0-6I-B 生产激活继续 **NO-GO**。下一独立门禁建议为 P0-6I-B2 Portal→Nginx→p2s 隔离端到端桥接候选。详见 [`P0-6I-B1_SIGNED_IDENTITY_LOCAL_CANDIDATE_RECEIPT.md`](../receipts/P0-6I-B1_SIGNED_IDENTITY_LOCAL_CANDIDATE_RECEIPT.md)。

P0-6I-B2 Portal→Nginx→p2s 隔离桥接候选已完成，证据等级为 L2：B1 的共享 HMAC 升级为 Portal 私钥签发、p2s 公钥验签的 Ed25519 v2；新增 owner/mode 受限的 SQLite replay store，并用两个 fork worker 证明同一 jti 仅一次成功。精确 SHA 转换器生成 skills-only 可选身份子请求，拒绝客户端 assertion，只把 Portal 响应头注入 `/api/capabilities`，不触碰三个 legacy 消费者、共享 auth gate、Chat/Agent 或执行入口。定向 13/13、全量 77/77、包双构建一致；本地无 Nginx 可执行文件，真实 Portal endpoint、`nginx -t`、生产依赖/角色/密钥和四消费者运行时矩阵仍缺失，故 P0-6I-B 生产激活继续 **NO-GO**。下一独立门禁建议为 P0-6I-B3 Portal HTTP endpoint 与隔离运行时三单元联调。详见 [`P0-6I-B2_PORTAL_IDENTITY_BRIDGE_LOCAL_CANDIDATE_RECEIPT.md`](../receipts/P0-6I-B2_PORTAL_IDENTITY_BRIDGE_LOCAL_CANDIDATE_RECEIPT.md)。

P0-6I-B3 Portal HTTP endpoint 与隔离运行时三单元联调已完成，证据等级为 L4 stage-only + L3 生产只读：从活动容器复制的 Portal 源码 SHA 与审计基线一致；隔离 Portal、真实只读 Nginx 容器和 p2s 双 worker 完成匿名/普通/试点、伪造头、Portal 302/503、12 路同 jti replay 和四 host 旧布尔 Session harness。两次对抗性阻断均自动清理，第三轮通过；活动 6 文件哈希、p2s PID、目标容器 ID/启动时间/重启次数和全容器集合零漂移。生产 Portal 镜像无 `cryptography`，p2s 运行 50.0.0 与候选 pin 46.0.4 不一致，真实账号/正式角色/key custody 未验证，故生产身份桥继续 **NO-GO**。下一独立门禁建议为 P0-6I-B4 三单元生产候选包与回滚预检。详见 [`P0-6I-B3_PORTAL_RUNTIME_STAGE_RECEIPT.md`](../receipts/P0-6I-B3_PORTAL_RUNTIME_STAGE_RECEIPT.md)。

P0-6I-B4 Portal/p2s/skills 三单元生产候选包与回滚预检已完成，证据等级为 L2 + L3 生产只读 + L4 stage-only：Portal 精确源码候选加入正式 `/portal/identity`、Session secret 文件和无 FastAPI 运行时耦合的 Ed25519 issuer；Portal/p2s 统一 `cryptography 50.0.0`，Portal 以 3 个哈希锁定 musllinux wheel 离线构建。subject key 升级为 active/transition 双读，dual、transition-only、冲突和多 active 均按预期处理。p2s 9 成员包与 Portal 11 成员 context 各自双构建一致；88/88 本地契约、真实密码 Session、伪造头 400、12 路同 jti（1 成功/11 visitor、2 workers）、4 个 legacy 消费者、精确 skills 候选 `nginx -t` 和 3/3 rollback preflight 全部通过。四轮 staging 中前三轮均对抗性阻断并清理，第四轮通过；活动 7 文件、Portal 源码、p2s PID、目标容器和全容器/镜像集合零漂移。正式 key custody、角色目录、三份实体备份、真实 canary 与回滚演练仍缺失，生产继续 `visitor_only` / **NO-GO**。下一独立门禁建议为 P0-6I-B5 正式 key/role custody、三单元备份实体化与单账号 canary 激活。详见 [`P0-6I-B4_THREE_UNIT_PRODUCTION_CANDIDATE_RECEIPT.md`](../receipts/P0-6I-B4_THREE_UNIT_PRODUCTION_CANDIDATE_RECEIPT.md)。

P0-6I-B5 正式托管、三备份与单账号生产 canary 已完成，证据等级为 L2 + L4：Portal root-only 私钥/subject/Session 材料与 p2s service-only 公钥/角色/replay 分目录托管；唯一现有账号只授予 `feishu_user` 24 小时，`enterprise_pilot=0`。Portal、p2s、skills 依次激活，过程中阻断并修正宿主机未发布端口假探针、custody 父目录不可穿越、单文件 bind mount inode 假 reload 和 internal 404 被 error_page 转成空 204 四项问题。最终 88/88 本地契约、匿名/canary/无效/伪造/重放、四旧消费者与内部 URI 矩阵全绿，`reports.db` SHA 与行数零漂移；三份备份校验通过但尚未真实回滚。下一独立门禁建议为 P0-6I-B6：24 小时观察、真实密码 UAT、到期/revoke 与三单元 rollback→reactivate 演练。详见 [`P0-6I-B5_PRODUCTION_SINGLE_ACCOUNT_CANARY_RECEIPT.md`](../receipts/P0-6I-B5_PRODUCTION_SINGLE_ACCOUNT_CANARY_RECEIPT.md)。

### P0-7 内容声明与证据治理

- [x] 将全站决策性内容统一标注为“事实 / 推断 / 假设 / 示例”；P0-7C 已补齐 32 个 Workflow、AI 路线图、5 个语义候选页及全量扫描额外发现的 2 个索引页，7725/7725 声明可追溯、4248/4248 页面 scope 可解析，1538 个 HTML 中未发现未加 scope 的量化页面。
- [ ] ROI、成功率、降本幅度和时效数字必须附样本、基线、时间窗、币种、计算方法、适用边界和独立证据来源；P0-7D v4 全量审计命中 4478 条量化声明，受控证据注册表为 0 条，故 4478/4478 均继续显示“待企业数据验证”。
- [x] Skill 渲染器已把 ROI 与成功目标降级为“待验证估算 / 示例目标”，并增加统一证据边界说明。
- [x] arXiv 论文 ID 已转换为可点击的权威来源链接；审阅日期、内容负责人和适用假设仍待补齐。
- [x] Agent 卡片已去除裸露结果数字，并注入“缺数据必须无法确认、不得编造 ROI/概率/行业均值”的最高优先级规则。
- [x] 成熟度报告已切换为证据复核暂停页，原未经复核的精确结论不再进入当前发布渲染器。
- [x] Agent 卡片、当前演示输出关闭态、Skill 页面和成熟度报告使用 `paper2skills.statement.v1` 声明组件；Agent 卡片采用可展开来源/边界的紧凑变体。
- [x] 验收：确定性分层抽取 30 条商业声明，30/30 能定位类型、来源、验证状态和适用边界；0/30 商业元数据完整，故全部继续标为“待企业数据验证”。
- [x] P0-7B：迁移首页当前诊断、Skill 索引卡、搜索预览、Playbook 与 Solution；对当前生成器/配置的 6746 条完整声明集合运行同一契约，不以 30 条抽样替代全量治理；4208/4208 页面 scope 覆盖通过。
- [x] P0-7C：治理 32 个 Workflow 与 `ai-roadmap.html`；逐页人工复核 `chat.html`、`domains/index.html`、`playbooks/progress.html`、`pricing.html`、`privacy.html`，并补齐全量构建额外发现的 `topics/index.html`、`workflows/index.html`；残余 metric 页面 1532/1532 有 scope，未加 scope 为 0。
- [x] P0-7D：对 4478 条量化声明执行可审计处置；v4 账本为每条声明记录 `commercial_disposition`、处置原因和下一份所需证据，4478/4478 均处置为 `retain_pending_validation`，0 条未处置、0 条 `verified_with_metadata`，量化声明类型仍为 2858 条示例与 1620 条推断，没有直接晋级为事实。
- [ ] P0-7E：由内容/业务 owner 提供明确 `claim_id` 白名单与脱敏可复现证据，按样本、基线、时间窗、币种、方法和独立证据来源登记并复核；没有证据的条目继续待验证或由内容 owner 删除精确数字。未取得 owner 输入前不得自动填充行业均值、访问客户数据或晋级验证状态。
  - [x] P0-7E-G1：本地准入保护已升级；注册表 v2 要求 owner 角色、带时区批准时间、批准引用、脱敏确认、证据等级、仓库相对来源与 SHA-256，audit v5 仅允许完整 L4 证据进入 `verified_with_metadata`。
  - [ ] P0-7E-G2：首批已锁定 `workflow:wf-a:outcomes:2` 与 business owner 方法协议；当前仍缺真实脱敏汇总和最终 owner 批准，注册表仍为空，声明晋级仍为 0。
    - [x] P0-7E-G2A：生成安全留空的单一 JSON 模板、方法/数据质量校验器与本地契约测试；目标 claim 的 L4 注册表加载强制执行该校验，不能只凭路径和哈希绕过。
    - [ ] P0-7E-G2B：由业务侧在仓库外生成脱敏组级汇总，完成 owner 审阅后按 [`填写说明`](../../artifacts/p0-7e-stockout-l4-evidence-template-2026-08-21/README.md) 提交；未取得 `PASS_READY_FOR_OWNER_REVIEW` 与最终哈希前不得登记或晋级。

P0-7A 本地候选证据等级为 L2：共享组件、抽检资产、13 项生成器测试、90 项服务契约、全站构建和 86726 条内部引用均通过；浏览器桌面/移动无横向溢出。该批当时的完整 `pyproject` 套件停在环境收集阶段；这一历史状态已由下方 P0-7B 的新鲜执行结果取代，但仍不能声称缺依赖的重型代码模板均已验证。Agent 仍失败关闭，生产未部署。执行回执见 [`artifacts/p0-7-evidence-governance-2026-08-15/receipt.md`](../../artifacts/p0-7-evidence-governance-2026-08-15/receipt.md)。

P0-7B 本地候选证据等级为 L2：6746/6746 声明可追溯，4236/4236 商业量化声明因元数据不完整保持待验证，4208/4208 页面 scope 覆盖通过；生成器 20/20、服务 90/90、`pyproject` 声明套件 109 passed / 1 环境预检 skip / 73 subtests、Pyright 0、全站 86726 引用 0 缺失。真实浏览器桌面/390px 搜索、Skill、Playbook、Solution 和首页均无横向溢出。全量残余 token 扫描仍有 38 个无 scope 候选页面，完整 P0-7 因此保持 `IN_PROGRESS`。执行回执见 [`artifacts/p0-7b-full-evidence-governance-2026-08-16/receipt.md`](../../artifacts/p0-7b-full-evidence-governance-2026-08-16/receipt.md)。

P0-7C 本地候选证据等级为 L2：32/32 Workflow、AI 路线图、5 个语义候选页和 2 个全量扫描新增索引页完成 scope；`paper2skills.commercial-claim-audit.v3` 共 7725/7725 声明可追溯，4248/4248 statement scope 覆盖通过；1538 个 HTML 的可见文本扫描得到 1532 个量化页面，未加 scope 为 0。生成器 28/28、服务 90/90、`pyproject` 声明套件 109 passed / 1 环境预检 skip / 73 subtests，本批 3 文件定向 Pyright 0；仓库级 Pyright 当前仍有 2705 errors / 5 warnings，未伪写为全仓绿色。真实浏览器桌面/390px 共 11 项、外部请求尝试 0、横向溢出 0。4478/4478 量化声明仍缺商业元数据，完整 P0-7 因此保持 `IN_PROGRESS_PENDING_COMMERCIAL_METADATA`。执行回执见 [`artifacts/p0-7c-workflow-roadmap-residual-evidence-2026-08-16/receipt.md`](../../artifacts/p0-7c-workflow-roadmap-residual-evidence-2026-08-16/receipt.md)。

P0-7D 本地候选证据等级为 L2：`paper2skills.commercial-claim-audit.v4` 为 4478/4478 量化声明生成显式处置，0 条未处置；空的受控证据注册表使全部声明继续 `retain_pending_validation`，缺失字段统一为样本、基线、时间窗、币种、计算方法和独立证据来源，0 条被晋级。生成器 34/34、服务 90/90、`pyproject` 声明套件 109 passed / 1 环境预检 skip / 73 subtests，变更文件定向 Pyright 0；固定时间全站双构建逐文件一致，86698 条内部引用 0 缺失。真实浏览器桌面/390px 均显示新增“证据来源”缺口且横向溢出 0；两项 CDN 请求由本地路由拦截，没有生产或客户系统访问。完整 P0-7 继续为 `IN_PROGRESS_PENDING_REPRODUCIBLE_COMMERCIAL_EVIDENCE`。执行回执见 [`artifacts/p0-7d-commercial-claim-disposition-2026-08-16/receipt.md`](../../artifacts/p0-7d-commercial-claim-disposition-2026-08-16/receipt.md)。

P0-7E 本地准入预检证据等级为 L2：受控注册表 0 条，精确 owner 白名单 0 条，可准入的脱敏可复现商业证据包 0 条，声明晋级 0 条。仓库中的新近 synthetic fixture 明确禁止用于证明 ROI 或业务影响，未被错误登记。门禁结果为 `BLOCKED_OWNER_WHITELIST_AND_REPRODUCIBLE_EVIDENCE_REQUIRED`，P0-7E 仍未勾选；所需最小 owner 输入契约与执行回执见 [`artifacts/p0-7e-commercial-evidence-admission-2026-08-16/receipt.md`](../../artifacts/p0-7e-commercial-evidence-admission-2026-08-16/receipt.md)。

P0-7E-G1 本地准入保护证据等级为 L2：注册表升级为 v2，audit 升级为 v5；owner、证据等级、仓库内来源与 SHA-256 均失败关闭，synthetic/L1/L2/L3 不得晋级商业 verified。生成器 40/40、服务 90/90、`pyproject` 109 passed / 1 环境预检 skip / 73 subtests、变更文件定向 Pyright 0；固定时间双构建 1564 文件逐字节一致，86698 条内部引用 0 缺失。当前 4478 条量化声明仍全部 pending、0 verified，P0-7E-G2 继续等待 owner 白名单与真实脱敏证据。执行回执见 [`artifacts/p0-7e-admission-guard-2026-08-16/receipt.md`](../../artifacts/p0-7e-admission-guard-2026-08-16/receipt.md)。

P0-7E-G2A 本地模板门禁证据等级为 L2：首批精确 claim、owner role、SKU-day 口径、匹配设计、8+2+8 周、当地时区、平衡与数据完整性门槛已固化；模板保持 L0 且在 evidence 模式失败关闭。校验器可从脱敏分子/分母复算断货率与 DiD、从组级均值/标准差复算 SMD，并阻断结果不匹配、完整中断日隐藏、owner 元数据不一致和敏感字段形状。真实业务值与注册表条目仍为 0，P0-7E-G2/P0-7 均未关闭。填写说明见 [`P0-7E-G2 证据包`](../../artifacts/p0-7e-stockout-l4-evidence-template-2026-08-21/README.md)。

### P0-8 Agent 可调用 Skills Graph

- [x] P0-8A：建立本地只读 Runtime Graph v1。canonical source 仅接受领域根目录 Skill，重复 ID 失败关闭，nested legacy copy 只审计不覆盖；生成器输出 Agent 安全快照、独立质量审计和 build-report 摘要。
- [x] P0-8A：提供 `search_skills()`、`get_neighbors()`、`find_path()`、`build_context()` 四类确定性 Python 查询；限制结果数、深度和字符预算，循环安全，并明确图边仅为 knowledge association、不是执行计划。
- [x] P0-8A：节点字段和 provenance 严格 allowlist，source path 必须仓库相对；快照复核 schema/hash/build ID，返回防御性副本；商业量化结论非完整 L4 一律保持 pending。
- [x] P0-8B：封装本地 MCP/内部 Agent tool adapter，增加请求 schema、版本 pin、超时、配额、审计回执与 capability fail-closed；本门禁只开放显式配置的本地只读子进程，不改变 Web/MAS 在线能力。
- [x] P0-8C：已把初始 Runtime Graph 的 3214 条重复边、24 条 self-loop、665 条 dangling endpoint 和 18 份 legacy 内容冲突生成 owner 审阅队列；没有自动删除、合并或修改 Skill，修复本身尚未执行。
  - [x] P0-8C Candidate Refresh：R2-C/R3 候选图变化后，保留初始队列不变，并针对 exact candidate `p2s-sg-4f69e8ecba20bffe` 重编译 3174 项 owner 队列；双生成三份输出逐字节一致，全部仍为 `pending_owner_review`，没有执行边或 Skill 变更。
- [x] P0-8D：已用 26 个仓库 Agent 场景化问题执行 L2 shadow evaluation；R1 完成检索修复，R2-A/B/C 完成歧义暴露、3/3 owner 决策、解析根因修复、Runtime 互逆关系归一化和受控标签 overlay，R3 在固定候选上完整重跑并通过全部 13 项门槛。未使用客户日志，候选 Skills 未启用。
  - [x] P0-8D-R1：已修复中文/中英混合 query normalization、双字粒度召回、punctuated acronym 保留、通用 token 降权与直接词法候选内的归一化 advisory 二次排序；未针对冻结题集硬编码 Skill ID。原 suite 的检索四项均通过。
  - [x] P0-8D-R2：3 条已暴露的语义错误/多类型歧义关系已完成 owner 决策与独立 remediation；canonical relation 仅来自 owner 决策，没有由排序自动决定。
    - [x] P0-8D-R2-A：查询层已对未裁决多关系显式返回 `ambiguity=pending_owner_review`；exact graph/suite/report 已编译 3 项补充队列，全部 `auto_mutation_allowed=false`。
    - [x] P0-8D-R2-B：3/3 owner 决策已绑定原 queue 与分析回执，canonical direction 均为各自 `source -> target`，canonical relation type 均为 `extension`；pending 为 0，未执行 remediation。
    - [x] P0-8D-R2-C：以失败测试复现并修复 parser subsection 泄漏、standalone bold marker 漏解析和未闭合 Wikilink 跨行吞并；互逆 `extension/prerequisite` 在 Runtime 查询歧义层归一化，原始边与 provenance 不折叠。三项 owner 标签通过 exact-bound overlay 从 `prerequisite` 改为 `extension`，原 suite 字节未改；固定时间隔离候选两次逐字节一致并完成全库差异量化。
  - [x] P0-8D-R3：以原 suite 文件/content SHA-256、原阈值和 exact-bound 三项 owner 标签 overlay 完整重跑；未删除 case、追加未裁决标签或放宽门槛。13 项门槛全部通过，正式语义关系错误率为 `0.000000`，状态为 `PASS_L2_LOCAL_SHADOW`。
- [ ] P0-8E：独立发布门禁；本地预检与 Codex Host 激活已完成，public/production release 尚未执行。
  - [x] P0-8E-PF：exact candidate 本地发布预检；生成 inactive stdio registration candidate、public capability zero-diff、route matrix 与 rollback plan，并用官方 MCP SDK 对同一候选完成 4/4 只读调用。
  - [x] P0-8E-A：Codex 项目级 Host 已按 refreshed candidate 完成 actual registration；风险接受、原状态/哈希、最小环境、4/4 只读调用与 exact rollback/restore 均有回执。
  - [ ] P0-8E-B：Web/MAS/模型/当前 Playbook/生产发布；必须在 P0-8E-A 后另行授权与验收，不得由本地 stdio 激活自动推断。

P0-8A 本地证据等级为 L2：生成器 55/55、Runtime Graph 15/15、UTF-8 失败路径 1/1、运行时核心与新增测试定向 Pyright 0；固定时间双构建均为 1374 Skills、25 域、15498 条静态有效边，Runtime v1 为 1374 节点/12260 advisory 边，snapshot、audit 与 build report 分别逐字节一致。真实全库 search/neighbors/path/context 探针通过，禁止节点字段和绝对用户路径均为 0。审计结果为 `pass_with_quarantine`，不代表图质量全绿；当前 `playbook/`、能力真值和生产均未修改。执行回执见 [`P0-8A Runtime Graph 回执`](../../artifacts/p0-8a-skill-graph-runtime-2026-08-21/receipt.md)。

P0-8B 本地证据等级为 L2：新增 4 个固定版本的只读 Agent 工具及独立 stdio MCP Server；默认不声明 tools capability，启用必须同时通过显式 `local_readonly`、资产根目录限制、Runtime schema/hash 校验和 exact graph build pin。新契约 14/14、完整 MAS 138/138、生成器 55/55、4 份 JSON Schema 校验及变更文件 Pyright 均通过；官方 MCP Python SDK 对全量隔离候选完成 initialize/list/call，4 个工具结果均成功且 `external_side_effects=false`。当前 `playbook/`、`capabilities.json`、Web Agent/MAS 默认模式和生产均未修改；正式注册、owner 决策与实际修复、shadow evaluation 和发布仍需后续独立门禁。执行回执见 [`P0-8B Agent Tool Adapter 回执`](../../artifacts/p0-8b-skill-graph-agent-tools-2026-08-22/receipt.md)。

P0-8C 本地证据等级为 L2：新增 exact-build 绑定的只读治理编译器与显式输出 CLI；原始问题被分组为 3030 个 duplicate、15 个 self-loop、525 个 dangling 和 18 个 legacy conflict 审阅项，共 3588 项。1726 个 P0 项仅表示涉及 Agent 定义引用，1862 个 P1 项表示未被 Agent 引用但在有效图中有连接；中心性仅用于分派，不作为正确性证据。完整 JSON、可填写 CSV 与 Markdown 摘要两次生成逐字节一致，所有条目均为 `pending_owner_review` 且 `auto_mutation_allowed=false`。该初始 broad owner queue 实际绑定旧图 `p2s-sg-e9c4fff8a70e14b3`；`p2s-sg-9f821a9e25eb518d` 是后续 R2 relation review queue 的绑定，不得混作同一队列。初始队列保持不可变；其生成时 P0-8D 仍为 NO-GO，当前状态见后续 R3 与 Candidate Refresh 回执。当前 `playbook/`、`capabilities.json`、Skill 卡、Web/MAS 能力和生产均未修改；P0-8E 仍待独立授权。执行回执见 [`P0-8C Owner Review Queue 回执`](../../artifacts/p0-8c-skill-graph-governance-2026-08-22/receipt.md)。

P0-8C Candidate Refresh 本地证据等级为 L2：以固定时间戳针对 R3 exact candidate `p2s-sg-4f69e8ecba20bffe` 独立生成两次 broad owner queue，JSON、CSV 与 Markdown 三份输出逐字节一致。候选的 2890 条 duplicate、21 条 self-loop、494 条 dangling 与 18 份 legacy conflict 被分组为 2792、12、352、18 个审阅项，共 3174 项；P0 为 1562 项、P1 为 1612 项、P2 为 0。3174/3174 均为 `pending_owner_review`，CSV 的 `decision` / `owner_note` 均为空，队列与条目均禁止自动变更。旧 P0-8C broad queue、候选四资产、当前 `playbook/`、`capabilities.json`、Skill 卡和生产保持不变；P0-8E 未执行。执行回执见 [`P0-8C Candidate Refresh 回执`](../../artifacts/p0-8c-candidate-governance-refresh-2026-08-22/receipt.md)。

P0-8D-R1 阶段证据等级为 L2：冻结 suite 文件、阈值和 pinned graph 未改；Recall@5 `0.615385`、Hit@5 `1.000000`、MRR@5 `0.762821`、零结果率 `0.000000`，检索四项均通过。路径找到/解释完整率、prompt injection、context budget 均为 `1.0`，四工具本地 p95 均低于预注册阈值；该阶段语义关系错误率仍为 `0.250000`，所以当时正式 CLI 返回 `NO_GO_L2_LOCAL_SHADOW`。当前 `playbook/`、`capabilities.json`、Skill 卡、owner 队列、Web/MAS 能力和生产均未修改；R2/R3 已在后续独立门禁完成，P0-8E 仍不得跳过。基线回执见 [`P0-8D Shadow Evaluation 回执`](../../artifacts/p0-8d-skill-graph-shadow-evaluation-2026-08-22/receipt.md)，R1 回执见 [`P0-8D-R1 Retrieval Remediation 回执`](../../artifacts/p0-8d-r1-retrieval-remediation-2026-08-22/receipt.md)。

P0-8D-R2-A 阶段证据等级为 L2：`find_path()` 与 `get_neighbors()` 已显式区分无歧义和 `pending_owner_review`；真实冻结输入生成 1 项 `semantic_label_mismatch` 与 2 项 `multi_relation_ambiguity`。该阶段 3/3 决策栏为空，未修改任何边、Skill 或冻结标签；当时最后一次正式语义关系错误率仍为 `0.250000`，R3 尚未执行。当前 `playbook/`、`capabilities.json`、P0-8C 原队列和生产均未修改；后续 R2-B/C 与 R3 结果见各自回执。执行回执见 [`P0-8D-R2 Relation Ambiguity 回执`](../../artifacts/p0-8d-r2-relation-ambiguity-2026-08-22/receipt.md)。

P0-8D-R2-B 阶段完成 owner 决策记录但尚未执行关系修复，证据等级为 L2：owner 明确确认三项 canonical direction 均为各自 `source -> target`，canonical relation type 均为 `extension`；独立 JSON/CSV 与原 queue 的 3/3 `review_id`、case、端点、允许 decision 和 owner route 对账通过，pending 为 0。原 queue 保持不可变；parser、Runtime Graph、Skill 卡、冻结 suite、`playbook/`、`capabilities.json` 与生产均未修改。复核发现 parser subsection 泄漏导致 820 个节点存在前置/延伸可疑重叠，因此后续 R2-C 必须修根因而不是逐条遮蔽；该阶段最后一次正式语义关系错误率仍为 `0.250000`，完整 P0-8D 当时继续 NO-GO。执行回执见 [`P0-8D-R2-B Owner Decisions 回执`](../../artifacts/p0-8d-r2-relation-ambiguity-2026-08-22/owner-decision-receipt.md)。

P0-8D-R2-C 已完成关系修复，证据等级为 L2：8 项新 RED→GREEN 契约、完整 MAS `175 passed / 88 subtests`、生成器 `55 passed / 18 subtests` 通过。全图从 16163 条原始边降至 10188，静态有效边从 15498 降至 9694，Runtime 暴露边从 12260 降至 6783；前置/延伸同卡可疑重叠从 820 节点/3327 链接降至 13/13。候选 audit 仍为 `pass_with_quarantine`（21 self-loop、494 dangling），不等于图质量全绿。三项 owner case 的结构探针均选择 `extension` 且无伪歧义；在 R2-C 回执生成时它们还不是 R3 正式评估，后续 R3 已按独立门禁完成。原 suite、当前 `playbook/`、`capabilities.json`、Skill 卡和生产均未修改。执行回执见 [`P0-8D-R2-C Relation Remediation 回执`](../../artifacts/p0-8d-r2c-relation-remediation-2026-08-22/receipt.md)。

P0-8D-R3 已完成并关闭完整 P0-8D，证据等级为 L2：正式 runner 成对加载 exact-bound overlay 与 owner decisions，报告同时绑定 base-suite file/content SHA 和 effective-suite content SHA。固定候选两次构建逐字节一致；完整 suite 的 13 项门槛全部通过，Recall@5 `0.615385`、Hit@5 `1.000000`、MRR@5 `0.782051`、零结果率 `0.000000`、路径找到/解释完整率 `1.000000`、语义关系错误率 `0.000000`，prompt injection 与 context budget 通过率均为 `1.000000`。当前 `playbook/`、`capabilities.json`、Skill 卡和生产均未修改；候选 audit 仍为 `pass_with_quarantine`，旧 P0-8C queue 不可复用，后续 Candidate Refresh 已重编译 exact candidate 队列；P0-8E 未执行且未授权。执行回执见 [`P0-8D-R3 Controlled Shadow Re-evaluation 回执`](../../artifacts/p0-8d-r3-shadow-reevaluation-2026-08-22/receipt.md)。

P0-8E-PF 已完成，证据等级为 L2：15 个 Runtime/R3/owner queue/MCP source/preflight source/capability 输入全部使用 repository-relative path 与 explicit file SHA-256 固定，预检重新核对 Runtime 内部 digest、audit 计数、R3 functional digest、overlay/owner decision binding、3174 项 refreshed queue 及 public capability fail-closed 状态。输出候选 `p2s-sg-local-1ecc732202e644a6` 固定 `activation_allowed=false`、`registration_performed=false`，只声明 MCP `2025-11-25` stdio 与 4 个只读工具；capability diff 的 operations 为 0。官方 MCP Python SDK `1.26.0` 对 exact graph 完成 initialize/list/call，4/4 调用通过且 `external_side_effects=false`。首次验收探针误用 `skill_ids`，按既有 schema 改为 `seed_skill_ids` 后通过；未因此修改实现。当前未读取或写入任何外部 Host 配置，未注册、部署、重启、重建当前 `playbook/`、访问生产或读取 secrets；P0-8E-A/B 仍未执行。执行回执见 [`P0-8E Local Release Preflight 回执`](../../artifacts/p0-8e-local-release-preflight-2026-08-22/receipt.md)。

P0-8E-A 已完成，证据等级为 L2：Codex 项目级 `.codex/config.toml` 使用 `/usr/bin/env -i`、4 个显式非秘密环境变量、exact Python/graph pin、`required=true` 与 4-tool allowlist 激活 refreshed candidate `p2s-sg-local-f59d2a4db1734c8d`。真实 Codex App Server 新会话 initialize/list/4 calls 全部通过，4/4 均为 `read_only` 且 `external_side_effects=false`；exact rollback 后目标 Server 为 0，原哈希恢复后为 1 且四工具完整。全局 Codex 配置与 public capability truth 前后 SHA-256 不变，当前 Playbook 未重建、生产未访问。audit 仍为 `pass_with_quarantine`，3174 项 owner review 仍 pending；P0-8E-B 未授权，因此 P0-8E 总门禁继续未完成。执行回执见 [`P0-8E-A Codex Local Host Activation 回执`](../../artifacts/p0-8e-a-local-host-activation-2026-08-22/receipt.md)。

## 5. P1：转化与可度量产品化

- [ ] 事件模型：`diagnosis_started`、`input_error`、`platform_selected`、`preview_generated`、`boundary_confirmed`、`enterprise_intent`。
- [ ] 禁止在分析事件中发送自由文本业务问题、SKU 明细或任何个人数据。
- [ ] 报告页补充证据抽屉、数据缺口任务、版本记录和“为什么得出此结论”。
- [ ] 企业 CTA 接入最短表单：角色、团队规模、主要平台、问题类型；不在首屏要求敏感业务数据。
- [ ] 建立真实案例模板，并把案例审核与首页展示分离。
- [ ] SEO/GEO：canonical、Open Graph、结构化数据、可引用摘要、更新日期与内容负责人。
- [ ] 性能预算：首屏 JS、CSS、字体大小，LCP/CLS/INP 阈值与低网速降级。

## 6. P2：增长与内容治理

- [ ] A/B 测试价值主张、示例问题和企业 CTA，但不测试误导性置信度。
- [ ] 建立内容新鲜度 SLA：论文证据、平台规则、合规规则分别设更新周期。
- [ ] 将 VOID、Risk Ontology、Agent 与 Skill 的内容关系转化为可验证的诊断路径，而不是仅展示数量。
- [ ] 建立季度证据抽检：随机抽查结论、来源、代码复现和商业 ROI 口径。
- [ ] 建立 Graphify 输入边界，排除 `venv/`、`playbook/`、`archive/`、vendor/minified 资产，再复查悬挂边与同端点边折叠。

## 7.1 当前执行批次：商业可信度 P0-A

- [x] 首页增加“现在可用 / 企业试点 / 暂不承诺”能力状态。
- [x] 定价页改为非对称的“公开体验 + 企业诊断试点”，删除占位支付弹窗。
- [x] 侧栏和领域页撤下不存在的 Free/Pro 权益分层。
- [x] Agent 卡片的数字结果改为“示例目标，需用企业数据验证”。
- [x] 隔离预览扩展到 `pricing.html`、`settings.html` 与 `maturity-report.html`。
- [x] 通过桌面、窄屏、核心交互、控制台与静态承诺扫描。
- [x] 保存改造后截图，并把测试结果和阻塞写回本文件。

执行回执：

- Python 语法检查退出 0；保留 4 条既有字符串转义 `SyntaxWarning`，不影响本批次执行。
- 隔离预览契约 `12 passed`，确认两个接入方案、无支付弹窗、无自助 API Key、成熟度证据暂停页和 arXiv 链接渲染。
- 渲染器契约 `10 passed`；本地 `/`、`/pricing.html`、`/settings.html`、`/maturity-report.html` 与 `/preview-report.json` 均返回 HTTP 200。
- 静态承诺扫描未发现 `¥299`、微信支付占位、升级 Pro、永久存储、SLA 保障或本地伪造 API Key。
- 首页在有效桌面宽度 1707px 与窄屏 520px 下无横向溢出；接入方案窄屏溢出从 533px 修复到 520px。
- 首页短输入错误态、有效输入预览态、人工确认门槛和成功态均通过；浏览器控制台无 error。
- 改造后截图：`artifacts/product-audit-2026-08-04/after-home-desktop.png`、`after-home-mobile.png`、`after-pricing-desktop.png`。
- P0-1 已完成：1186 个异常 Skill 从可信 Git 对象恢复，1190/1190 严格 UTF-8 可读；回滚归档与前后哈希清单位于 `artifacts/p0-1-content-recovery-2026-08-04/`。
- 隔离全站构建退出 0，生成 1172 个 Skill 页面、25 个域、14566 条有效边；相较 2026-07-07 旧报告，页面与域不变，有效边增加 1867。
- P0-2A 已修复 12 条悬挂链接：10 条旧 Playbook 映射迁移到现有语义目标，2 条未落地 Solution Skill 占位符替换为可核验的现有 Skill；同口径复检为 0。
- 新增构建前静态引用契约与可复用 HTML 链接巡检器；定向回归 `4 passed`。P0-2 仍等待浏览器关键路径与构建来源证明，不能升级为发布通过。
- Lighthouse CLI 当前未安装；未绕过既定浏览器边界安装额外浏览器运行时，性能门禁仍待完成。
- 2026-08-13 P0-4 后置全站构建退出 0，生成 1373 个 Skill 页面、25 个域、15337 条有效边；同时出现 14 条 `dup_ps` 警告。它们不影响本次诊断契约回归，但当前发布候选不能声称“无 WARN”，需作为独立内容治理批次处理。
- 2026-08-13 P0-5 后置全站构建退出 0，仍为 1373 个 Skill 页面、25 个域、15337 条有效边；15 个服务契约测试通过。隐私页、同意门禁、30 天应用层保留、匿名会话导出/删除与商业承诺反向扫描通过；生产日志/处理者配置和法务安全签字仍为发布阻塞项。

## 7. 发布门禁

只有以下证据全部存在时才允许部署：

- [ ] P0 全部完成。
- [ ] 全站构建退出 0，并保存构建日志与 `build-report.json`。
- [ ] 凭据扫描无命中，已暴露凭据有轮换回执。
- [ ] 桌面与移动视觉 QA 通过，核心交互与链接回归通过。
- [ ] 隐私、安全、内容证据与业务负责人完成签字。
- [ ] 发布后从公网重新验证页面、API、埋点与错误监控；本地成功不等于生产成功。
