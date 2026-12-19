# 2026-12-13 Skill 详情页视觉审计（只取证，不改可见面）

对象页：`playbook/skills/Skill-LLM-Experiment-Hypothesis-Generation.html`（1,660 页中体量最大的一张，非空壳）。
视口：1440×900 与 390×844；主题：浅 / 深各一轮。取证方式 = 无头 Chromium（playwright MCP）+ 页内 `getComputedStyle` 实算，
**没有改任何构建产物或源码**。截图在 gitignored 目录 `/Users/pray/.qoder/.playwright-mcp/`：
`skill-light-top.png` / `skill-light-code.png` / `skill-dark-top.png` / `skill-mobile-390.png`（共 730 KB，未入库）。

对比度按 WCAG 相对亮度算，半透明背景逐层 alpha 合成后再比（第一版量尺漏了合成，把 `rgba(...,0.14)` 当不透明底，
量出 1.31:1 的假缺陷；合成后该徽章实为 4.94:1，已纠正）。

## 一、缺陷清单（按严重度排）

| # | 现象 | 实测证据 | 影响 |
|---|---|---|---|
| D1 | 移动端整页横向溢出 12px，右缘内容被裁 | `documentElement.scrollWidth = 402 > 390`；溢出源 `header.topbar`（`scrollWidth 402 / clientWidth 390`，`overflow-x: visible`）；截图中「访客模式」只剩「访客模」 | 390 宽下整页可左右晃，顶栏右侧控件被切 |
| D2 | 移动端搜索触发器把 placeholder 当标签渲染 | `#search-trigger` 实为 94×34 的 `button`，文本即「搜索技能 / 业务节点 / 常用入口…」，折成 3 行；真 `input[type=search]` 在移动端 `width 0`（改由 ⌘K 面板承接） | 控件看起来像坏掉；且该按钮高度 34 < 44 |
| D3 | 代码面板只用了内容列一半宽，同时行仍被截断 | 1440 视口 `.content` 1220px、`.code-preview` 620px（利用率 **0.51**）；同一元素 `scrollWidth 908 > clientWidth 620` | 约 600px 空白与「长行要横滚」并存 |
| D4 | 578 行代码塞进 440px 窗口且无滚动提示 | `.code-preview`：`clientHeight 440 / scrollHeight 12,897`，DOM 内确为 **578 行**；头部标「578 行 · 完整显示」，视口内只见约 14 行 | 「完整显示」与观感冲突；用户不知道下面还有 12,457px |
| D5 | 面包屑第三级是未链接的原始 slug，且与 H1 下副标题重复 | `[class*=breadcrumb] a` 仅 2 个（首页、02-A_B实验）；第三级为纯文本 `Skill-LLM-Experiment-Hypothesis-Generation`，同串在 H1 下方再出现一次 | 同一页同一 slug 出现两次；末级不可点 |
| D6 | 「8. 论文来源」是死胡同 | 未抽取时全文仅「论文链接用于核验方法来源，不自动证明本页商业结果。」+「未自动抽取；请查看原始 Skill 卡片。」，**零链接**；上方「来源」字段是 `<dd>` 纯文本路径，同样点不动 | 读者无路可走 |
| D7 | 同页重复段落 | 遍历 `main p, main li`（>20 字）：107 字「实验团队面临『一次生成40条假设只有20条可测…』」出现 **2 次**（声明卡与业务视角卡各一） | 同一论断读两遍 |
| D8 | 来源路径在连字符处断行 | 该 `<dd>` 为 `overflow-wrap: anywhere` + 12px；`…md#business-value` 断成 `business-` / `value`；移动端更碎（`…-LLM-` / `Experiment-Hypothesis-` / `Generation.md`） | 路径读不出文件名边界 |
| D9 | 分节 chip 的描边在浅色下等于没有 | 浅色 `border 1px rgb(226,232,249)` on `bg rgb(241,244,253)`（对比 ≈1.1:1）；暗色 `border rgb(53,67,106)` on `bg rgb(43,56,89)` 可见 | 同一组件两主题边界处理不一致 |
| D10 | 移动端点击目标偏小 | 可见 `a/button` 中 **19 个**高度 <44px：面包屑 18px、分节 chip 31px、复制 27px、主题切换 32×32 | 触屏命中率低 |

## 二、观察项（不是缺陷，需产品裁定）

- O1 声明陈述 `.evidence-statement-text` 为 13px/20.8px，比正文 14px/23.1px 小一级，而它承载的是页面主论断。是否上调属设计取舍。
- O2 质量徽章 4.94:1 是本页最低对比（仍过 AA 4.5:1）；暗色下粉色 pill 与周围蓝灰体系色相跳跃明显。
- O3 代码块无语法着色（578 行单色等宽），长块阅读负担大。是否引入着色属新可见面，须另批。

## 三、实测排除项（避免把「没测」写成「没问题」，或反向造假）

- 对比度全部过 AA：浅色 6.58–15.23:1（正文 15.23、侧栏 13.22、代码 13.68、徽章 6.58）；暗色 4.94–15.23:1。
- 移动端导航**可用**：`#hamburger` 有 `aria-label="打开导航菜单"`，点击后 `aria-expanded false→true`、侧栏 `display none→flex`。
  （第一版曾据「侧栏 display:none」误判为移动端无导航，已撤回。）
- `img` 无 `alt` 0 个、无文本链接 0 个、无标签按钮 0 个；`h1` 唯一；`lang="zh-CN"`；标题 51 字符；`meta` 13 个。
- 主题切换走真实用户路径（点 `#theme-toggle`），持久化在 `localStorage["p2s-theme"]`，两主题均生效。
- 标题层级无跳级：H1×1 → H2 八节 → H3 子节。
- 1200 视口下无页面级横向溢出（`doc_scroll_width == viewport == 1200`）；溢出只出现在 390 宽（D1）。

## 四、本批明确不做

- 不改任何可见面：D1–D10 与 O1–O3 全部只登记，未动 `css_builder` / 模板 / 数据。
- 不发布：本审计不触发 `make deploy`。
- 截图不入库：留在 gitignored 目录；若要把证据固化进仓库，需另裁（二进制入仓是内容决定）。

---

## 五、2026-12-13 复核与更正（D-1/D-6 修复批执行期追加，原文不改写）

### 5.1 对本文三条原文的更正

1. **D9「暗色可见」不成立。** 实算暗色 chip 描边对比 ≈**1.19:1**，与浅色 **1.11:1** 同级——两主题都几乎不可见。
   且浅色下 `--panel-2 == --bg == #F1F4FD`，`.tag` 等组件在浅色下本就没有背景区分。
   故 D9 应改述为**全站性 chip 可见性缺陷**，不是「同一组件两主题处理不一致」。修它等于动全站 chip/标签描边，范围远超单页。
2. **D2 根因已定位到行。** `css_builder.py` 顶栏触发器写 `width: min(260px, 24vw)`；390 视口下 `24vw = 93.6px`，
   与本文实测的 **94×34** 逐位吻合。17 字标签塞进 93.6px 才折成 3 行。不是「渲染异常」，是宽度公式 + 标签长度共同作用。
3. **D6 重分类。** 本文写「零链接是结构性的」——**不准确**。arXiv 链接机器（`extract_papers` → `arxiv.org/abs/`）早已存在；
   真实缺口是三条：① 个别**伪造号**（见 5.2）；② 本地已有权威标题（`artifacts/local-paper-titles.json`，arXiv API 来源）
   却只显裸号；③ 空态文案指向未发布的 vault 路径「请查看原始 Skill 卡片」，是站内死胡同。
4. **D3 的「约 600px 空白」不成立。** 1440 视口实算：`.content` 1220、栅格 1124 = 主列 **622** + 右侧 `.relation-panel` **340** + 间隙 **162**。
   代码区的 620px 来自 `.skill-main-col { max-width: 74ch }`（正文可读宽度），**不是浪费空间**——那 600px 里 340px 是装着 ROI/雷达的右栏。
   真实缺陷只剩「内部横滚无提示」：`.code-preview` `scrollWidth 992 > clientWidth 620`（本文原写 908 是另一张页的读数）。
   因此修法是**可见滚动条 + 措辞**，不是加宽；加宽主列会连带把正文拉到 74ch 以上。

### 5.2 新发现：frontmatter `arXiv` 单槽引用存在伪造号（内容完整性，另批处理）

594 张卡在第 17 行带 `> **arXiv**：<id> | **桥梁**: … | **类型**: …` 单槽引用。抽样 4 张经 **arXiv 实时 API** 逐条核验：
号真实存在、论文真实存在，但**与卡片主题无关**——

| 卡 | 引用号 | arXiv 实际标题 |
|---|---|---|
| Skill-Thompson-Sampling-Traffic-Allocation | 2401.15892 | A generalization of the Romanoff theorem |
| Skill-STL-Seasonal-Decomposition | 2406.09234 | Determination of the distance from a projection to nilpotents |
| Skill-AB-Testing-Platform-Infrastructure | 2407.08452 | MITL Model Checking via Generalized Timed Automata… |
| Skill-3D-Bin-Packing-Optimization | 2406.12089 | Many-Body Quantum Geometric Dipole |

标题表本身**无误**（`local-paper-titles.json` 与 API 返回逐条一致），错在卡里的号。
`skill_parser.is_arxiv_id()` 的形状门（含 `1969.0001` 那种不可能月份）**拦不住这一类**：形状合法、语义错。
粗测「论文标题词与卡片标识+frontmatter+正文英文零交集」为 191/603 = 31.7%，但该尺过粗
（卡片正文多为中文，英文标题词天然零交集），**不作为率引用**；定性结论以上表人工核验为准。
含义：标题富化上线后，这类错引会在可见面上**暴露**（读者看到量子偶极子挂在装箱卡下）。
这是特性不是回归——裸号会把缺陷完全藏起来——但错引本身须另批修正，本批只登记。

### 5.3 D-7 性质判定（按用户「先判性质再谈改法」裁定：登记不改）

**同源双投影，非缺陷。** 重复的 107 字论断出现两次，但两处各有契约：
occurrence 1 是 `<article class="evidence-statement">` → `<p class="evidence-statement-text">`，
受 `data-evidence-contract="paper2skills.statement.v1"` 管辖、由 `builders/evidence_audit.py:345` 渲染；
occurrence 2 是 `skill.problem_solved` 在 `<h2 id="s-problem">1. 解决的问题</h2>` 下的正文投影。
删任一处即破坏另一处投影契约。故 D7 从「缺陷」改判为「设计意图」，不动内容。

### 5.4 可测性边界与两处附带登记

- **D10 的运行时高度在桌面 headless 不可测**：44px 护栏挂在 `@media (pointer: coarse)`，无头桌面 Chromium 报 `false`。
  本批把搜索触发器的高度护栏**另加一份视口口径**（`≤680px` 块内 `min-height: 44px`），使其在可测环境成立并实测 **44×44**；
  其余选择器（面包屑、TOC、复制按钮）仍只有 coarse 口径，**未实测**，合同测试对此只断言样式表、不假绿。
- **旧域名残留 48 处**：`grep -rl "skills.lute-tlz-dddd.top" playbook/skills` 实测 **48** 个文件命中，
  全部是 `stub_prod_sync` 空壳卡 ③ 代码块里硬编码的同步打印地址。该域名已于 2026-12-08 退役。属内容层，本批不动。
- **截图位置更正**：playwright MCP 的 workspace root 是 `/Users/pray/.qoder/` 而非仓库根；
  本批改后截图落在仓库内 gitignored 的 `.preview/2026-12-13-after/`（`detail-390-light.png` / `detail-390-papersources.png`）。
## 六、截图证据的处置（2026-12-13 裁定「不入库，删除」，追加不改写）

本文 §一 抬头与 §5.4 曾按文件名登记 9 张截图作为视觉证据。裁定结果与执行如下：

- **仓库内 5 张已删除**：`.preview/2026-12-13-after/`（`detail-1440-dark-chips.png`、
  `detail-1440-light-chips.png`、`detail-390-light.png`、`detail-390-papersources.png`、
  `tag-hover-1440-light.png`，共 976K）。删除前逐个 `git check-ignore` 确认全部被
  `.gitignore:26 .preview/` 忽略，**从未进过 git**，因此这次删除不产生任何仓库内容变更，
  也不影响 `3e88200aada6` 等线上标签的可达性（复测仍从 main 可达）。
- **§一 抬头那 4 张 `skill-*.png` 不在仓库内**：它们一直落在 playwright MCP 的工作区
  `/Users/pray/.qoder/.playwright-mcp/`（该目录 MCP 解析相对路径的根，非仓库），本轮未删；
  同目录还有 12-07 起其他会话的产物，不在本次授权范围内。仓库内另有一份
  `/Users/pray/.qoder/tag-hover-1440-light.png` 同样未删。
- **对证据链的影响要说清**：删的是二进制快照，**不是测量本身**。本文所有判定都带页内
  `getComputedStyle` 数值、`scrollWidth/clientWidth` 读数与 WCAG 实算对比度，可复现路径是
  「按 §对象页 重建同版本产物 → 同视口同主题重跑量尺」，不依赖截图存在。
  因此**引用本文时以数值为准，不要再去找这些图片文件**。
- 若将来需要把视觉证据固化进仓库，那是新的内容决定（二进制入仓），须另裁——
  本轮的裁定是明确不做这件事。
