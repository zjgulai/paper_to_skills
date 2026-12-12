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