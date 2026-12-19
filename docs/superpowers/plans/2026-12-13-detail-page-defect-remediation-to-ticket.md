---
title: 下一批推荐——Skill 详情页与移动端体验缺陷修复批（分档，D1 可自动验证）
doc_type: workflow
module: paper2skills
topic: detail-page-defect-remediation-to-ticket
status: proposed
created: 2026-12-13
updated: 2026-12-13
owner: self
source: ai
---

# 下一批推荐执行批次

证据底座是 [`docs/receipts/2026-12-13_skill_detail_page_visual_audit.md`](file:///Users/pray/project/paper_to_skills/docs/receipts/2026-12-13_skill_detail_page_visual_audit.md)
的 D1–D10 / O1–O3。本文件只写**选哪一批、为什么不是别批、怎么做、怎么验收**。

---

## 一、先说结论：推荐修缺陷批，不推荐现在动色板或影子评估

| 候选 | 判定 | 理由（带实测） |
|---|---|---|
| **详情页 + 移动端缺陷修复** | **推荐** | 缺陷是刚量出来的、用户直接感知的，且**根因已逐条定位到源文件行**（见下）。用户的产品裁定是「以自己最佳使用体验为主」，这批直接服务它 |
| Ticket B 色板重排 | **不推荐现在做** | ① ADR 自己写的硬前置是「A、A2 已合入**且线上验证过一轮**」，A 票今天才落盘未发布；② 代价是 **93/126 实体换色**，而 §1.7.5 的既有裁定原文是「**勿按色相重排此表**」；③ 收益（距离档从 1 扩到 1–4）是抽象保证，与用户可感知的体验无关 |
| R4 影子评估重钉 | **不推荐** | 阻塞在 owner 裁定：改那 1 个 `target_skill_id` 等于改预登记套件，harness 在**代码层**重算 suite sha256 与 canonical content sha 并对账，且 overlay 的 `gate_authorization.confirmation_text_sha256` 钉的是当次授权原文。需要「新的 base suite + 新的 overlay 绑定」或「声明 R3 仅适用于旧图、当前构建另起 R4」，两条都属 owner，我不能代签 |
| ② W0 钉住范围残留 | **不做** | 2026-12-13 已裁定「不清，且清不动」，全量 grep 确认引用 100% 落在钉住范围内 |

---

## 二、根因已量清的四条（不是推断，是定位）

1. **D2 搜索触发器塌缩**有精确公式解：`css_builder.py:389` 写 `width: min(260px, 24vw)`，
   390px 视口下 `24vw = 93.6px`，与审计实测的 **94×34** 逐位吻合；
   `page_shell.py:139-146` 的 `search_trigger()` 在该宽度里塞了 17 字标签 + `<kbd>⌘K</kbd>`，于是折成 3 行。
   **D1 的溢出源也是 `header.topbar`**（`scrollWidth 402 / clientWidth 390`）——两者同在顶栏，
   **可能一处修复带走两个缺陷，但必须实测，不能假设**。
2. **D4 的 440px 天花板**在 `css_builder.py:908`：`.code-wrap .code-preview { max-height: 440px }`；
   「完整显示」这句措辞在 `page_shell.py:1006`（`f"{line_count} 行 · 完整显示"`）。
3. **D6 论文来源死胡同**整节在 `page_shell.py:777-778`，纯静态文案，**零链接是结构性的**，不是数据缺失。
4. **D8 路径断行**源于 `overflow-wrap: anywhere`（`css_builder.py:1024` 的 `.evidence-statement-meta dd` 等）。
   改法有争议（`break-word` / `keep-all` / `nowrap` + 横滚三种口径效果不同），**执行时逐个实测断行位置再定，不预设结论**。

所有落点都在 `css_builder.py` / `page_shell.py` / `interactive_pages.py` 三个单真值 builder 里，
**没有一处需要手改 `playbook/**` 产物**。

---

## 三、拆票

### Ticket D-1 · 纯布局与可点击性（零内容变化，可自动验证）——建议本批主体

| 项 | 缺陷 | 改法方向 | 验收读数 |
|---|---|---|---|
| D1 | 390 宽整页横溢 12px，右缘被裁 | 顶栏右侧控件宽度与 `overflow-x` 收口 | `documentElement.scrollWidth == 390`，`header.topbar` 不再溢出 |
| D2 | 触发器把 placeholder 折成 3 行、高 34 < 44 | 窄视口下标签缩短或省略号收口；高度进 44px | 按钮单行、`clientHeight >= 44`、文本不再折行 |
| D9 | 浅色分节 chip 描边对比 ≈1.1:1，等于没有 | 描边改走 `--line-strong` 类既有令牌（**不新增裸色**，过 token lint） | 浅/深两主题 chip 描边对比 ≥3:1 且两侧一致 |
| D10 | 19 个可见 `a/button` 高度 <44px | `@media (pointer: coarse)` 下最小命中区 | 同口径复测 **<44px 计数 = 0** |
| D5 | 面包屑末级是未链接 slug，且与 H1 下副标题重复 | 末级要么可点、要么去掉重复串（**二选一，需裁定**，见 D-2） | 同一 slug 同页出现次数 ≤1 |

**必须配套的门禁**（否则修完还会回来）：把「390 宽无页面级横溢」「可见点击目标 ≥44px」
写成合同测试，放进既有测试目录。这两条是**可机器判定**的，不该靠人眼回归。

### Ticket D-2 · 需要产品裁定（登记选项，不自行决定）

- **D3 代码面板宽度**：1440 视口 `.content` 1220px 而 `.code-preview` 620px，利用率 **0.51**，
  同时 `scrollWidth 908 > clientWidth 620` 仍要横滚。选项：① 铺满内容列；② 保持窄栏但给横滚提示。
  两者观感差异大，**属设计取舍**。
- **D4 「完整显示」措辞 vs 440px 窗口**：DOM 内 578 行、`scrollHeight 12,897`，视口内只见约 14 行。
  选项：① 改措辞为「前 N 行 / 共 578 行」；② 放开 `max-height`；③ 加折叠展开。
- **D6 论文来源死胡同**：选项 ① 接 arXiv 链接（需确认每张卡溯源字段是否都有号——仓库已有分层溯源计数口径，
  **不能假设 1,660 张全有**）；② 保留纯文本但把「来源」`<dd>` 做成可点路径；③ 整节降级为说明。
- **D5 末级面包屑**：链接到自身（无意义）还是删掉重复副标题（改内容结构）。

### Ticket D-3 · 内容层，单独裁（本批不做）

- **D7 同页重复段落**：107 字论断在声明卡与业务视角卡各出现一次。
  **这可能是设计意图而非缺陷**（两个视角各自成立），动它等于改 1,660 张卡的正文口径，
  影响面远超视觉批。建议先裁定「是否算缺陷」，再谈怎么改。

### 观察项（明确不进本批）

- O1 声明陈述字号 13px vs 正文 14px；O2 暗色粉色 pill 色相跳跃（质量徽章 4.94:1 仍过 AA）；
  O3 代码块无语法着色。**O3 是新可见面，须另批**；O1/O2 是设计取舍，与 D-2 一起裁。

---

## 四、验收口径（沿用既有规矩，不新造尺）

1. `make check` 全绿，且**新增的横溢/命中区测试必须先红后绿**（反向验证一次，像 C3 那样）。
2. 改前改后各截一组图：首页 + 详情页 + 图谱页，**浅/深 × 1440/390 四组**，截图留 gitignored 目录。
3. **发布前给用户看过图再发**——这批改的是可见面，与 A 票的「视觉惰性」性质不同。
4. 若要发布：`P2S_LIVE_GATE=DEPLOY-AUTHORIZED` 逐步授权，唯一目标 `skill.sagegogo.com`，
   发布后按**发布产物的 `provenance.commit`** 判生效，不看 HEAD 祖先。
5. 脱戳对照仍可用作「没碰别的东西」的证据，但注意本批**就是要改可见面**，
   整树对照的期望值不是「全等」而是「只有预期文件变」。

---

## 五、本批明确不做

- 不动色板顺序、不改任何颜色值（Ticket B 整段仍属未授权面）。
- 不重钉 R3、不改预登记套件、不碰 W0 owner-decisions 钉住的 9 个文件。
- 不动 48 张 `stub_prod_sync` 空壳卡；不改 P4 冻结的 A 池检索启发式。
- 不手改 `playbook/**`；不 `git add -A`；不触碰并行会话在飞文件。
- **本文件只是方案，未执行任何修改**；开工前需用户对 D-1 范围点头，D-2/D-3 逐条裁定。

---

## 六、执行记录（2026-12-13，用户裁定「1. 同意；2. 论文来源接 arXiv；3. 先判性质再谈改法」后执行）

### 6.1 Ticket D-1 —— 已完成，逐条实测

| 项 | 改前实测 | 改后实测 | 判定 |
|---|---|---|---|
| D1 | `scrollWidth 402 > 390`，溢出 12px | `scrollWidth == clientWidth == 390`，页面横溢 **0**；顶栏子件 42+155+156 = **353 ≤ 390** | ✅ |
| D2 | 触发器 94×34，17 字标签折 3 行 | **44×44** 纯图标，`span`/`.kbd` `display:none`，`aria-label="打开搜索面板（⌘K）"` 保留 | ✅ |
| D9 | 浅 1.11:1 / 暗 1.19:1（**两主题都不可见**，原审计「暗色可见」已更正） | **未改**——全站 chip 描边属新可见面，超出 D-1 授权范围，转裁 | ⏸ 登记 |
| D10 | 19 个可见目标 <44px | 触发器走视口口径 `min-height:44px` 已实测 44×44；其余仍只有 `(pointer:coarse)` 口径，桌面 headless **不可测** | ⚠ 部分，边界已登记 |
| D5 | 末级未链接 + 与副标题重复 | **未改**——属 D-2 裁定项 | ⏸ 转裁 |

门禁配套：新增 `tests/test_paper_source_and_mobile_contract.py`（17 项），
其中「390 无横溢」「触发器高度护栏」两条按 §四.1 要求做了**先红后绿**反向验证
（临时撤掉 `min-height` → 该条 FAILED；恢复 → 全绿）。
`make check` 全绿：**461 passed / 202 subtests**（+1 即本批新增）。

### 6.2 Ticket D-6 —— 已完成（用户裁定「接 arXiv」）

- `skill_parser.py`：新增 `is_arxiv_id()` 形状门并接入 `extract_papers()`，`arxiv:1969.0001`（不可能月份）被拒。
- `page_shell.py`：`_paper_titles()` 读 `artifacts/local-paper-titles.json`（lru_cache，缺文件降级为空表不抛错）；
  `render_paper_sources()` 改为**标题作链接文字 + 灰色裸号作次级**；空态改为「本卡未登记论文来源。」，
  不再承诺链接、不再指向未发布的 vault 路径；免责句移入渲染器，**只在真有链接时出现**。
- 构建产物分类计数（自洽校验 463+591+606 = **1660** = 卡数）：
  空态 **463** / 带标题链接 **591** / 裸号链接 **606**。`1969.0001` 在全站不再出现为链接。
- **执行期新发现（另批）**：frontmatter `arXiv` 单槽存在**伪造号**，形状合法、语义错（4/4 抽样经 arXiv 实时 API 核验）。
  标题富化让这类错引在可见面上暴露。详见审计回执 §5.2。本批只登记、不修内容。

### 6.3 Ticket D-3 / D-7 —— 只判性质，未改

- **D7 改判「设计意图」**：重复论断是同源双投影（证据声明卡受 `data-evidence-contract="paper2skills.statement.v1"` 管辖、
  业务视角卡是 `skill.problem_solved` 投影），删任一处即破坏另一处契约。详见审计回执 §5.3。
- D3（代码面板宽度）、D4（「完整显示」措辞 vs 440px 窗口）**仍待用户裁定**，本批未动。

### 6.4 未做与边界

- 未发布：无 `make deploy`；`P2S_LIVE_GATE` 未置位。
- 截图在仓库内 gitignored `.preview/2026-12-13-after/`（两张：390 顶栏、390 论文来源段）。
- 本批改动面 = `css_builder.py` / `page_shell.py` / `skill_parser.py` + 一个新测试文件 + 两份文档；**未手改 `playbook/**`**。

---

### 6.5 D-2 与 D-9 执行记录（2026-12-13 第二批，用户放行「D-2 的 D3/D4/D5、D-9 全站 chip」）

用户未逐条选边，按推荐项执行并留可回退提交；选项编号如与用户预期不符，改回是单提交级代价。

| 项 | 选定做法 | 实测结果 |
|---|---|---|
| **D9** | 新增 `--chip-line` 令牌（浅 `#7A8CB8` / 暗 `#8496C2`），chip 族全部改走它 | 浅色实算 **3.05:1**、暗色 **3.93:1**（`.skill-toc a` / `.tag` / `.skill-domain-chip` 逐个页内 `getComputedStyle` 复算）；截图两主题描边均肉眼可见 |
| **D3** | **不加宽**，改给可见滚动条（`scrollbar-color` + `::-webkit-scrollbar*`） | 前提被实测推翻：主列 622 + 右栏 340 + 间隙 162，「600px 空白」是右栏不是空白（见回执 §5.1.4）。`scrollWidth 992 > clientWidth 620` 仍在，但现在有可见滚动条公告 |
| **D4** | 措辞改「N 行 · 完整收录，窗口内滚动查看」，保留 440px 窗口 | 页内 `.code-meta` 实读：`214 行 · 完整收录，窗口内滚动查看`；`scrollHeight 4798 / clientHeight 440` 由滚动条公告 |
| **D5** | 删 H1 下 `<p class="skill-skill-id">` 与其 CSS 规则（面包屑末级已承载同一 slug） | 页内 `headerHasSlug = false`；正文剩余 3 次同串是面包屑 1 次 + 证据「来源」文件路径 2 次，**不是重复展示**——原验收「同页出现 ≤1 次」把文件路径也算进去了，该阈值本身不成立 |

新增 5 项合同测试（共 22 项），`make check` **466 passed / 202 subtests** 全绿。

**一处测量教训（差点误报缺陷）**：在同一个 `browser_evaluate` 里先 `setAttribute('data-theme','dark')`
再立即读 `getComputedStyle`，拿到的是样式重算前的旧值——曾据此以为 `.tag` 在暗色下没跟着换令牌（读出浅色
`rgb(122,140,184)`）。分两次调用后复测为 `rgb(132,150,194)` / 3.93:1，正常。凡「改主题后取样式」必须跨调用，不能同帧。

**本批仍未做**：D7 内容去重（已改判非缺陷）、O1/O2/O3（字号、暗色 pill 色相、代码语法着色）、
F-1 伪造号修复（已立项 [`2026-12-13-fabricated-arxiv-id-remediation-batch.md`](file:///Users/pray/project/paper_to_skills/docs/superpowers/plans/2026-12-13-fabricated-arxiv-id-remediation-batch.md)，
其 §四 三选项仍待裁）、任何 `make deploy`。
### 6.6 发布 + 一处自查发现的悬停倒退（2026-12-13 第三批）

**先更正 §6.5 末行**：那句「本批仍未做……任何 `make deploy`」已被后续授权作废。用户「推送，授权发布」后已发布，
且**上面 §6.1–§6.5 的全部改动都在线上**：

- 推送 `7ff05e2..053222e`（divergence 0/0）；发布产物 = 不可变标签 **`053222e0e8d0`**（全 sha `053222e0e8d0adfbb6b3636e0d437b8613d24113`），
  `built=2026-12-13T05:08:41`，回滚标签 `pre-20261213-050840`。
- 生效判定按 §四.4 的规矩看发布产物而不是 HEAD 祖先：线上 `build-report.json` 实测
  `provenance.commit=053222e0e8d0…` / `branch=fix/merge-readiness` / `dirty=false`，与本地三元组全等。
- **计数与上一批全等是预期结果**：`skill_pages=1660 / domains=25 / edges=11879`、运行时边 8,123、零度 45、
  `business_axis` 逐字段相等。本批改可见面不改语料，**不得把「计数没变」读成「发布没生效」**。
- 可见面逐条实测（HTTPS 回读）：`assets/style.css` 含 `--chip-line` ×8、`min-height: 44px` ×3、
  `code-preview::-webkit-scrollbar-thumb` ×2；详情页 `skill-skill-id` ×0、`完整显示` ×0、`完整收录，窗口内滚动查看` 在。
  `Skill-3D-Bin-Packing-Optimization` 渲染出带标题的 arXiv 链接 + 灰色裸号；`Skill-Sequential-AB-Testing` 是真实空态，
  **`1969.0001` 在全站不再是链接**。
- 11 条路径状态位复测：`/healthz` `/api/capabilities` `/agents.html` `/chat.html` `/graph/overview.html` **200**；
  `/api/agent` `/api/reports` `/api/diagnosis` `/auth/login` `/agent-report.html` 未知路径 **404**。
  `/domains/index.html` 大写 href 仍 **0 处**，`07-NLP-VOC.html` **404** / `07-nlp-voc.html` **200**（上一批的修复没被带回）。

### 6.7 自查发现：D9 把 `.tag` 的悬停态改成了「描边消失」

发布后核对 DESIGN.md 时才看见——**这是我自己在 §6.5 引入的回归，不是既有缺陷**。

`--chip-line` 上线前，`.tag` 静止态是 `--line`、hover 是 `--line-strong`，递进方向正确。
静止态升到 `--chip-line` 之后，同一个 hover 档位反而**比静止态更弱**：

| 态 | 描边令牌 | 对底色实算（浅 / 暗） | 判定 |
|---|---|---|---|
| 静止 | `--chip-line` | **3.05 / 3.93** : 1 | 达标（≥3:1） |
| hover（改前） | `--line-strong` | **1.23 / 1.41** : 1 | ❌ 悬停时描边几乎消失 |
| hover（改后） | `--accent` | **4.27 / 3.69** : 1 | ✅ 递进方向恢复 |

根因是**拿令牌名字比强弱，没拿对底色的实际对比比强弱**——`--line-strong` 名字叫「强」，
但它在 `--panel-3` 上只有 1.23:1。同族另外四个 chip（`.wf-skill-chip:1283`、`.agent-skill-chip:1479`、
`.bz-chip:1949`、`.bz-axis-chip:1983`）本来就 hover 转 `--accent`，只有 `.tag:763` 用了 `--line-strong`。

修法：`.tag:hover` 描边改 `var(--accent)`——**不新增颜色、不新增令牌**，与既有四族约定和
DESIGN.md:580 搜索触发器的「hover 描边转 `--accent`」一致。合同测试
`test_tag_hover_does_not_retreat_below_its_resting_border` 钉住，并按 §四.1 做了先红后绿
（临时改回 `--line-strong` → 该条 FAILED；恢复 → 全绿）。`make check` **467 passed / 202 subtests**。
真浏览器分帧实测（本地 8791 起 http 服务，`file:` 协议被 playwright MCP 拒）：
静止 `rgb(122,140,184)` → 悬停 `rgb(88,107,159)`，与令牌表逐位吻合。

**这条改动尚未发布**，线上 `.tag:hover` 仍是 `--line-strong`。要不要单独起一次发布，等你点头。

顺带把 DESIGN.md 与已上线产物对齐（原文不改写，只补与更正）：
① 令牌表加 `--chip-line` 行（含四个候选档位的实测对比，说明为什么必须单开一档）；
② §1.x 那条「静止 `--line` → hover `--line-strong`」的递进规矩改写为**方向只能变强**并给出实测反例；
③ §4.5 补 ≤680px 触发器收成 44×44 纯图标的规格与「`min-height` 走视口而非 `(pointer: coarse)`」的理由；
④ §4.8 补代码面「滚动必须自我公告」与措辞口径，同时记下 D3 那个被推翻的前提
（620px 是 74ch 正文可读宽度，右侧 340px 是 ROI/雷达面板，不是空白）。

### 6.8 发布悬停补丁 + main 重新覆盖线上标签（2026-12-13 第四批，用户裁定「1. 需要；2. 需要」）

**推送**：`053222e..3e88200` → `origin/fix/merge-readiness`（推送后 0/0 同步）。

**① 悬停补丁已发布**：标签 **`3e88200aada6`**，`built=2026-12-13T05:59:45`，回滚标签 `pre-20261213-055944`。
- `live-gate` 七项全过、exit 0；`make deploy` 容器 `p2s-api` healthy / `p2s-web` started，脚本自检
  `live == local : 1660 Skills / 25 Domains / 11879 Edges`、`/healthz` 首跳 200、未知路径 404。
- 按 §四.4 的规矩**看发布产物不看 HEAD 祖先**：线上 `provenance.commit=3e88200aada6` /
  `branch=fix/merge-readiness` / `dirty=false`。
- 计数与上一批全等是本批预期（只改一条 CSS 悬停声明，不动语料），**不构成「发布没生效」的证据**。
- 可见面核验取最强口径：不只 grep 规则，而是把线上 `assets/style.css` 与本地构建做 **sha256 全等比对**
  （`a0bf5c1aa7f2…` 两侧相同），线上实读 `.tag:hover { … border-color: var(--accent); … }`。
- 13 条路径状态位在新标签上复测：5 个存活面 **200**，5 个已删面 + 未知路径 **404**，
  `/domains/07-NLP-VOC.html` **404** / 小写 **200**（上一批修复未被带回）。

**② main 已重新覆盖线上标签**：`a421edb..4069ec6`，`--no-ff` 合并，**零文件变更**——
`main^{tree}` 与分支树全等（`18d09b1c6eab`），且取证 `a421edb` 本身的树也等于其第二父树（`b50f15b84936`），
说明上次那次合并同样没带内容。`d8be2d0826d8` / `053222e0e8d0` / `3e88200aada6` 三个线上标签现均从 main 可达。
- 合并前预演：`origin/main` 只比分支多两个 merge 提交（`a421edb`、`ecca758`），`git merge-tree` 冲突标记 **0**。

**⚠ 一个结构性问题登记，留给后续裁定**：发布取标签用的是 `git rev-parse --short=12 HEAD`，
而实际发布一直从 `fix/merge-readiness` 出（本次 `provenance.branch` 即为此值）。
所以「main 覆盖线上标签」这个性质**每从分支发一次就失效一次**——`a421edb` 就是这么过期的。
两种收口方式：以后从 main 发，或把「发布后立即同步 main」写成流程里的固定步骤。本轮只按裁定补了这一次，
没有擅自改发布流程。

**③ 删除动作未执行**：用户回「不入库，删除」，但核对后发现——`不入库` 这半已成立（`.preview/` 被
`.gitignore:26` 忽略，从没进过 git），而全仓 **零未跟踪文件**，`artifacts/taxonomy-baseline-2026-12-09*.json`、
`artifacts/p17-dup-adjudication-draft.json`、`artifacts/local-paper-titles.json` 均**早已入库**，
其中前两者是门禁 `sorted(glob("taxonomy-baseline-*.json"))[-1]` 的基线选取对象、后者是 `page_shell`
的构建期输入，删了 `make check` 直接红。可删的实际只剩本轮截图，且散在三处（仓库 976K / `~/.qoder/` 根目录
一张 / `.playwright-mcp/` 6.8M 且混有其他会话 12-07 起的产物）。范围不明而删除不可逆，已列清单待点名，未动任何文件。

### 6.9 「发布后同步 main」写成固定步骤（2026-12-13 第五批，用户裁定选项二）

上面登记的那个结构性问题按裁定收口为**固定步骤**（不是改成「从 main 发布」）：

- 新增 `deploy/sync_main.sh`，接进 `Makefile` 作为 `make deploy` 的 **第 8 步**（原 7 步编号改为 `[N/8]`），
  并单列 `make sync-main` 供补账重跑；`help` 与 `.PHONY` 同步。
- **为什么这一步必须免切分支**：它跑在发布尾巴上，此时 `playbook/` 是刚构建的发布产物，
  `git checkout main` 会让后续核验对着错的东西。所以整段只用
  `merge-tree --write-tree` 预演 + `commit-tree` 造补账合并 + 非 force 推 ref，**只动 ref**。
- **五道拒绝，宁可留待办也不硬推**：① HEAD 不在 `origin/<branch>` 上（否则 main 会收到远端从未有过的代码）；
  ② 合并树 ≠ HEAD 树 → 说明 main 上有本分支没有的文件改动，那是**真实分叉**不是补账，须人工裁定；
  ③ 预演有冲突；④ detached HEAD 或工作树脏（脏树发布 `P2S_ALLOW_DIRTY=1` 时必定走到这条）；
  ⑤ push 被拒（远端 main 期间前进）→ 不 `--force`，改用 `make sync-main`。
  已覆盖 `origin/main` 时幂等退出 0，不重复造合并。
- **第 8 步失败不等于发布失败**：产物已上线，它只说明 main 仍落后，补账跑 `make sync-main` 即可。
  脚本末尾用 `git fetch` + `merge-base --is-ancestor` **回读远端**判定，不看本地缓存。
- 合同测试 `WorkbenchReleaseSafetyTests` 增 3 条断言（`test_syncing_main_is_the_eighth_fixed_step_of_deploy` /
  `test_sync_main_moves_only_refs` / `test_sync_main_refuses_to_invent_history_or_carry_content`），
  按禁改注释行的代码行判定，避开脚本注释里对 `git checkout` 的**反面引用**。
- **沙箱验证**（`/tmp/p2s-syncmain-sandbox`，一次性 `git init --bare -b main origin.git`，未碰生产远端）7 项：
  快进成功（树全等 + HEAD 可达）/ 幂等 / 脏树拒 / 未推 HEAD 拒 / 已在 main 上空操作 / detached 拒 /
  main 带真实内容时拒且 `origin/main` 未变动。
  反向验红：删掉第 8 步、把 push 改成 `checkout . && push --force`、去掉树比对与 ① 号守卫后，
  对应 3 条断言各自 **FAIL**，恢复后 470 passed + 202 subtests 全绿（`make check`，2026-12-13）。

