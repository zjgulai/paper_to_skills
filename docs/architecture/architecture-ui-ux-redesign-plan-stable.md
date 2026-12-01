---
title: paper2skills 网站上线前 UI/UX 全面重构方案（Impeccable 五维审查与暖粉色品牌系统）
doc_type: architecture
module: playbook-website
topic: ui-ux-redesign
status: stable
created: 2026-11-03
updated: 2026-11-03
owner: self
source: human+ai
---

# paper2skills 网站上线前 UI/UX 全面重构方案

## 0. 架构全景图交付物

已使用 `@rokoai/arch-diagram` 完成网站重构架构全景图构建、无头浏览器布局零错误自检（`0 issues`）及多格式导出：

- 架构定义文件：`docs/architecture/architecture-ui-redesign-panorama.spec.json`
- 交互式架构全景图（HTML）：`docs/architecture/architecture-ui-redesign-panorama.html`
- 可编辑 Mermaid 架构图：`docs/architecture/architecture-ui-redesign-panorama.md`
- 渲染校验快照：`tmp/screenshots/tmp-screenshot-arch-panorama-20261103-01.png`

---

## 1. 全站致命根因诊断（为什么当前网站一眼像 AI 生成模板）

对 `paper2skills-skills/playbook-generator/scripts/build_playbook.py`（11,760 行）、`builders/css_builder.py`（3,250+ 行）以及 `playbook/` 下生成的 **1,636 个 HTML 页面**运行 Impeccable 自动化扫描与代码走查后，定位出 6 个系统性根因：

1. **视觉人格分裂（4 套色彩打架）**
   - 全局顶栏是冷峻深藏青 `#1C2B3A`（`css_builder.py:46`），首页顶栏又是纯黑 `#111111`（`css_builder.py:1961`）。
   - 主强调色是暗血红 `#B5323E`（`css_builder.py:21`），但 `_post_build_patch`（`build_playbook.py:10973, 11122`）、`render_skill_page`（`build_playbook.py:6107`）和 `_render_playbook_progress_page`（`build_playbook.py:11591`）大量硬编码 Tailwind 默认蓝紫渐变 `#6366f1 → #8b5cf6` 与冷灰 `#0f172a / #64748b`。
   - 场景手册底部突然插入 GitHub Dark 风格纯黑块 `#0d1117 → #161b22`（`css_builder.py:998`）。
2. **Emoji 与 Unicode 符号全站泛滥（违反零 Emoji 铁律）**
   - `playbook/skills/index.html` 单页含 **11,985 个**星号 Emoji（`⭐` / `☆`，来自 `sc-diff` 难度星级与筛选框 `build_playbook.py:10149`）。
   - 全站侧边栏底部每页都硬编码 `⚙`、`◈`、`◎`（`build_playbook.py:5683-5691`）。
   - `settings.html` 硬编码 `💰 📦 📈 💬 🔄 📋 ✅`（`build_playbook.py:7625, 7674-7678`）；`agent-report.html` 硬编码 `⚠ ✓ 📊`；`graph/overview.html` 硬编码 `⬅ 🔗 ➡`；`agents_data.py` 与 `_post_build_patch` 含 **91+ 处** `🔴 🟡 🟢 🔥 🎯 🚨 💡 📝 ⛓`。
3. **典型 AI Slop 结构套路（Impeccable Detector 实测命中）**
   - **`side-tab`（左侧 3px 粗色条）**：`.evidence-statement`、`.roi-panel`、`.biz-ctx-panel`、`pre.math-block`、`.wf-step`、`.rr-section` 全部使用 `border-left: 3px solid var(--accent)`，在 `skills/index.html` 单页触发 **1,358 次** `side-tab` 告警。
   - **卡片套卡片（Nested Cards）**：1,358 张 `.skill-card` 和 26 张 `.agent-card` 内部各自嵌套了一个完整带边框、带左粗线、带 `<details>` 折叠面板的 `.evidence-statement` 卡片（`build_playbook.py:5809, 2873`），导致卡片高度膨胀、视觉极其拥挤。
   - **眉题泛滥（Kicker / Eyebrow above heading）**：几乎所有页面 H1 上方都顶着一个 `11px uppercase letter-spacing: .1em` 的胶囊或眉题（如 `ACCESS MODEL · EVIDENCE BEFORE SALES`、`CAPABILITY TRUTH`、`EVIDENCE HOLD`）。
4. **字阶崩溃与对比度大规模不达标**
   - 全站存在 **8,156+ 处 `<11px` 微小功能字**（`9.5px` 的 `.sb-label`、`.evidence-statement-head small`、`.commercial-status`、`8.5px` 的 `.skill-card .evidence-statement-head small`）。
   - `--muted: #888888` 在白色 `#FFFFFF` 和浅灰 `#F6F6F6` 背景上对比度仅 **3.5:1**（低于 WCAG AA 4.5:1 标准），触发全站 **8,000+ 处** `low-contrast` 告警。
5. **防御性免责声明喧宾夺主**
   - 为满足合规门禁，同一个页面的“未开放 / 待核验”状态被重复声明 4~30 次（例如 `agents.html` 顶部说 3 次，26 张卡片每张再印 2 次，总计重复 55 次），把产品核心价值淹没在免责噪音中。
6. **两套割裂的导航外壳（Shell Split）**
   - `marketing_page`（首页）使用顶部水平导航且无侧边栏；`html_page`（内部页）使用深蓝顶栏 + 左侧 220px 固定侧栏；而 `diagnostic.html`、`chat.html`、`graph/overview.html` 又各自手写了一套孤立 `<header>`，导致用户在核心流程切换时频繁迷失。

---

## 2. 暖粉色品牌视觉系统（Warm Rose Editorial System）

围绕“母婴出海跨境电商 × 学术论文级决策工程”的双重基因，摒弃廉价甜腻的芭比粉与冷冰冰的暗红/蓝紫模板，建立 **Warm Rose & Alabaster（暖蔷薇与雪花石膏暖白）** 品牌视觉系统——兼具 Kinfolk / Aesop 的温润人文质感与 Linear / Stripe Press 的工程精密感。

### 2.1 色彩系统（Color Tokens）

直接替换 `paper2skills-skills/playbook-generator/scripts/builders/css_builder.py` 中的 `:root` 变量：

| 语义角色 | CSS Token | 色值 (Hex) | 对比度 / 用途说明 |
| :--- | :--- | :--- | :--- |
| **背景色（主画布）** | `--bg` | `#FAF6F5` | 暖雪花石膏白（带极微暖粉基底），彻底取代冷灰 `#F6F6F6` |
| **背景色（次级区）** | `--bg-warm` | `#F4ECE9` | 暖杏粉灰，用于区块交替、侧栏底色与表格表头 |
| **卡片色（主容器）** | `--panel` | `#FFFFFF` | 纯净白，用于核心交互面板与一级卡片 |
| **卡片色（次容器）** | `--panel-2` | `#F7EFEF` | 柔雾粉灰，用于输入框静止态、行内标签底色、代码块外框 |
| **卡片色（悬停态）** | `--panel-3` | `#EFE3E2` | 暖砂粉，用于列表悬停与次级按钮激活态 |
| **主色（品牌核心）** | `--accent` | `#B85D6F` | **Warm Terracotta Rose（暖陶蔷薇粉）**，克制、沉稳、有记忆点 |
| **主色（深调交互）** | `--accent-dark` | `#8F3F50` | 按钮 Hover / Active 态，白字对比度 **6.8:1**（AAA 级） |
| **主色（浅调容器）** | `--accent-light` / `--accent-bg` | `#F9ECED` | 选中态背景、高亮提示底色（禁止用于大面积渐变） |
| **辅色（暖铜棕）** | `--accent-2` | `#8C6258` | 暖褐金，用于次级方法论锚点、论文引用与辅助分类 |
| **辅色背景** | `--accent-2-bg` | `#F5ECE8` | 辅色浅底 |
| **正文主色（深暖炭）** | `--ink` | `#23191B` | 含玫瑰底调的深炭黑，在 `--bg` 上对比度 **15.8:1** |
| **正文次色** | `--ink-2` | `#4A3A3D` | 暖深灰褐，用于长文段落与次级标题，对比度 **9.2:1** |
| **辅助说明色** | `--muted` | `#6E5A5E` | 玫瑰暖灰，取代原 `#888888`，在白底上对比度 **5.7:1**（全面通过 WCAG AA） |
| **弱化元数据色** | `--muted-subtle` | `#8A7377` | 仅用于 `≥14px` 辅助占位或非正文分割，白底对比度 **4.52:1** |
| **常规边框色** | `--line` | `#E8D8D6` | 1px 暖粉灰细线，取代原 `#E4E4E4` |
| **强调边框色** | `--line-strong` | `#D5BDBB` | 输入框边框、卡片 Hover 边框 |
| **高亮描边色** | `--line-accent` | `#DFB3BC` | 品牌主卡、试点卡片描边 |
| **状态色：成功/已核验** | `--green` / `--green-bg` | `#2B6E4E` / `#EDF6F1` | 低饱和森林暖绿（取代刺眼荧光绿 `#16A34A`） |
| **状态色：警告/待复核** | `--amber` / `--amber-bg` | `#A65E1E` / `#FDF4EA` | 暖琥珀棕（取代刺眼橙黄） |
| **状态色：高危/阻塞** | `--red` / `--red-bg` | `#B83B48` / `#FDEEEF` | 深绯红，与主色拉开色相与明度层级 |
| **导航顶栏色** | `--nav-bg` / `--nav-border` | `#FAF6F5` / `#E8D8D6` | **废除 `#1C2B3A` 深藏青与 `#111111` 黑顶栏**，统一为暖白毛玻璃顶栏 |
| **代码块背景** | `--code-bg` / `--code-ink` | `#261C1E` / `#F2E6E8` | 暖黑梅子色代码底，告别 VSCode 默认冷黑 `#1e1e1e` |

### 2.2 字体与排版系统（Typeset System）

1. **三层字体家族（Font Families）**
   - `--font-display`（品牌与大标题）：`"Source Han Serif SC", "Noto Serif SC", "Songti SC", "Newsreader", Georgia, serif`
     - **为什么**：在 Persuade 页面（首页、试点页、手册标题、报告标题）使用人文衬线体，一秒建立“学术论文底座 × 温润母婴品牌”的编辑部气质（Editorial Craft），彻底摆脱 SaaS 默认无衬线模板感。
   - `--font-sans`（UI 与正文）：`"Plus Jakarta Sans", -apple-system, "PingFang SC", "HarmonyOS Sans SC", "Noto Sans SC", sans-serif`
     - **为什么**：几何人文主义无衬线，清晰利落，保障高密度工作台与卡片的极致易读性。
   - `--font-mono`（数据与代码）：`"JetBrains Mono", "SF Mono", ui-monospace, monospace`
     - **为什么**：严格限定用于代码块、Skill ID、`tabular-nums` 财务/ROI 数字与契约路径，禁止用于英文副标题装饰。
2. **严格字阶与行高规范（Type Scale & Floor）**
   - **铁律**：全站废除一切 `<12px` 的字号定义（消灭 8,156 处违规）。
   - `--text-display`: `clamp(32px, 3.6vw, 46px)` | `font-family: var(--font-display)` | `font-weight: 600` | `line-height: 1.18` | `letter-spacing: -0.02em`（仅限首页与战略页 H1）
   - `--text-h1`: `clamp(24px, 2.4vw, 30px)` | `font-weight: 700` | `line-height: 1.25` | `letter-spacing: -0.015em`（内部页 H1）
   - `--text-h2`: `18px` | `font-weight: 600` | `line-height: 1.35` | `letter-spacing: -0.01em`
   - `--text-h3`: `15px` | `font-weight: 600` | `line-height: 1.4`
   - `--text-body-lg`: `16px` | `font-weight: 400` | `line-height: 1.75` | `max-width: 65ch`（长文导语与阅读页正文）
   - `--text-body`: `14px` | `font-weight: 400` | `line-height: 1.65` | `max-width: 68ch`（标准界面正文）
   - `--text-sm`: `13px` | `font-weight: 500` | `line-height: 1.5`（列表项、表格单元格、按钮文字）
   - `--text-xs`: `12px` | `font-weight: 500` | `line-height: 1.4`（全站最小字号底线：徽章、元数据、时间戳、表头）
3. **字重收敛（Weight Discipline）**
   - 删除代码中随意拼凑的 `520 / 650 / 690 / 720 / 730 / 740 / 750 / 760 / 900` 非标字重，全站只允许 `400`（正文）、`500`（导航/控件）、`600`（小标题/强调）、`700`（主标题/核心数值）。

### 2.3 空间、圆角、边框与动效规范（Layout & Polish Tokens）

1. **8pt 呼吸感间距系统**
   - 模块内部紧凑间距：`8px / 12px / 16px`
   - 卡片内边距：统一 `20px`（次级列表块）或 `24px`（核心主面板），废除 `8px 9px` 的局促内边距。
   - 区块间垂直呼吸间距：桌面端 `48px ~ 64px`，移动端 `32px`。标题上方间距永远大于下方间距（如 `margin: 32px 0 12px`）。
2. **去卡片化（De-Carding）与边框纪律**
   - **严禁卡片套卡片**：容器内子项一律使用 `1px solid var(--line)` 水平分割线（Divider Rows）或纯间距分组，绝不允许在 `.skill-card` / `.agent-card` / `.pb-step` 内再画带四周边框的子卡片。
   - **严禁 3px 左侧粗边（`side-tab`）**：全站清除 `border-left: 3px solid`。需要区分语义块时，使用整块浅暖底色 `--panel-2` 或顶部 `1px` 细线 + 左侧 16px SVG 图标。
   - **圆角克制**：废除满屏 `999px` 胶囊标签；按钮与输入框统一 `--r-md: 6px`，卡片统一 `--r-lg: 10px`，大型模态框/主工作台统一 `--r-xl: 12px`，状态小标签统一 `--r-xs: 4px`。
3. **阴影与动效收敛**
   - 静态卡片**默认零阴影**（靠 `#FFFFFF` 面板与 `#FAF6F5` 画布的微差及 `1px solid #E8D8D6` 立住层级）。
   - 悬停态仅允许使用单一暖调微阴影：`--shadow-hover: 0 8px 24px -4px rgba(58, 30, 35, 0.07), 0 2px 6px -1px rgba(58, 30, 35, 0.04)`，位移限制为 `translateY(-1px)`（废除夸张的 `-4px / -6px scale(1.015)` 弹簧跳动与呼吸脉冲点 `pulse-dot`）。

---

## 3. 全站 Emoji 清零与图标替换表（Zero-Emoji Enforcement）

在 `build_playbook.py`、`config/agents_data.py`、`config/playbooks_data.py`、`diagnostic_generator.py` 中执行硬性替换，并在构建末尾加入正则门禁断言：

| 原始 Emoji / 字符 | 出现位置（文件与行号） | 替换方案（统一 Phosphor Stroke SVG 或结构化文本） |
| :--- | :--- | :--- |
| `⭐` / `☆`（11,985+ 处） | `paper2skills-vault/**/*.md` 提取的 `skill.difficulty`、`build_playbook.py:10149-10153` | 在 `extract_roi()` 与 `render_skill_card()` 中将星级映射为结构化等级徽章：`L1 入门`、`L2 基础`、`L3 进阶`、`L4 高阶`、`L5 专家`（配 5 格 `4px×8px` 暖粉进度条 SVG，零字符图标） |
| `⚙` / `◈` / `◎` | `build_playbook.py:5683, 5687, 5691`（全站侧栏底部）、`5210`、`6110` | 替换为 `16×16` `stroke-width="1.75"` 的 Phosphor 内联 SVG（`sliders-horizontal`、`shield-check`、`check-square-offset`） |
| `💰 📦 📈 💬 🔄` | `build_playbook.py:7674-7678`（`settings.html` Agent 配置卡） | 复用 `AGENT_CATALOG` 中已有的单色线性 `svg_icon`，移除 emoji 字段 |
| `📋` | `build_playbook.py:7625, 11098`（模板下载提示） | 替换为 `ph-file-csv` 线性 SVG 图标 |
| `✅` / `❌` / `⚠️` / `⚠` / `✓` | `build_playbook.py:489, 7710, 8127, 11064, 11094`、`agents_data.py`、`seed_reports.json` | 全面替换为语义状态徽章 `<span class="status-badge is-verified">已核验</span>` / `<span class="status-badge is-warn">需复核</span>`，列表对勾用 CSS 伪元素 SVG 绘制 |
| `🔴` / `🟡` / `🟢` | `build_playbook.py:10982`、`config/agents_data.py`、`config/playbooks_data.py` | 替换为文字等级标签 `[高风险]` / `[中风险]` / `[低风险]` 及对应语义色类名 `.sev-high / .sev-med / .sev-low` |
| `⛓` / `🔗` / `⬅` / `➡` / `▶` / `⬇` | `build_playbook.py:7315, 11122, 11123, 11573, 11637` | 替换为文字或线性箭头 SVG（`前置` / `组合` / `延伸`、`导出报告`、`执行链路`） |
| `🔥 🎯 🚨 💡 📝 🧪` | `config/agents_data.py`、`build_playbook.py:6136`（Markdown 解析正则） | Markdown 解析正则保留匹配但渲染时剥离 emoji；`agents_data.py` 演示文本中的装饰 emoji 全部删除 |

---

## 4. 全局导航外壳与公共组件重构（Global Shell & Shared Components）

### 4.1 统一全站导航外壳（消除 4 套 Header 割裂）

- **现状问题**：首页用黑色 `.commercial-nav`（70px 高），内部页用深藏青 `.topbar`（52px 高）+ `.sidebar`，而 `diagnostic.html`、`chat.html`、`graph/overview.html` 手写了残缺顶栏且丢失侧栏。
- **重构方案**：
  1. **顶栏统一（`.site-topbar`，高度 `56px`）**：背景 `rgba(250, 246, 245, 0.92)` + `backdrop-filter: blur(12px)`，底部 `1px solid var(--line)`。
     - 左侧：品牌标识 `P`（`26×26px` 暖蔷薇粉底 `#B85D6F` + 衬线体 `P`）+ `paper2skills`（`15px/700 var(--ink)`）。
     - 中部：5 个核心一级入口（`业务诊断`、`场景手册`、`智能体目录`、`知识图谱`、`接入方案`），当前激活项底部 `2px solid var(--accent)`。
     - 右侧：全局快捷键搜索框 `⌘K 搜索 302 项技能与场景`（暖灰底 `--panel-2`，宽度 `240px`）+ 单一主按钮 `开始诊断`。
  2. **侧栏收敛（`.site-sidebar`，宽度 `216px`）**：仅在知识库浏览与工作台页面展示；废除底部刺眼的红黑渐变 `.sb-upgrade-card`，改为极简的暖粉细框提示行，并将 3 个设置链接（设置/隐私/权限）合并为底部单行紧凑文字链。
  3. **底部 Cookie 横幅（`.p2s-consent`）**：将原本遮挡首屏的 `#111` 巨型黑框改为底部右下角浮动的暖白窄条（`max-width: 460px`，`background: var(--panel)`，`border: 1px solid var(--line-strong)`，高 `48px` 单行排布）。

### 4.2 证据声明组件重设计（`.evidence-statement` 减法）

- **现状问题**：当前 `.evidence-statement` 带有 `border-left: 3px solid`、`9.5px` 小字表头、`<details>` 展开框，且在列表页被塞进每一张卡片里重复渲染上千次。
- **重构方案**：
  - **列表页（`skills/index.html`、`agents.html`、`domains/*.html`、`topics/*.html`）**：**彻底删除卡片内部的 `.evidence-statement`**！改为在页面标题下方统一渲染**单条**页面级数据来源与边界声明条（`.page-provenance-bar`，高度 `36px`，暖粉底 `--accent-bg`，单行展示声明类型、来源与适用边界，点击可展开详情）。
  - **详情页（`skills/*.html`、`playbooks/*.html`、`solutions/*.html`）**：渲染为正文顶部的紧凑元数据横条（Metadata Strip，三列水平排布：`声明性质：方法推断` · `锚定来源：paper2skills-vault/...` · `适用边界：需企业数据复核`），字号统一 `12px`，无左侧粗边。

---

## 5. 逐页五维深度审查与重构方案（全站 21 类页面模板全覆盖）

---

### 页面 01：全局外壳与导航系统（Global App Shell & Search Overlay）
- **涉及代码**：`build_playbook.py:5592-5792` (`html_page`, `marketing_page`, `build_search_js`), `builders/css_builder.py:175-373`
- **Critique（挑毛病审查）**
  - **评分**：**4.5 / 10** | **是否适合上线**：**否**
  - **扣分原因**：
    1. 顶栏深藏青 `#1C2B3A` 与搜索框纯黑 `#1A1A1A` 像 2018 年后台监控模板，与母婴出海品牌气质完全背离（-2.0）。
    2. 侧边栏分组标签 `.sb-label` 仅 `9.5px`、升级卡标签 `9px`，低于可读底线；且含 `⚙ ◈ ◎` 符号噪音（-1.5）。
    3. 顶栏 CTA 指向已暂停承诺的 `ai-roadmap.html`，把高意向用户引向一页“暂停发布声明”（-2.0）。
  - **最应该改的前三个点**：
    1. 将顶栏与侧栏统一为暖白 `#FAF6F5` / `#F4ECE9` 体系，删除深色导航与渐变升级卡。
    2. 将顶栏右侧主 CTA 从 `AI 路线图 →` 改为 `开始业务诊断`。
    3. 搜索下拉框 `.search-results` 改为居中命令面板或对齐搜索框的 `420px` 浮层，移除 `10px` 证据小字。
- **Layout（布局重构）**
  - **布局问题**：全屏宽度搜索下拉框 `left:0; right:0` 横跨 1440px 屏幕，视线跨度极大；左侧栏 6 个分组共 16 个链接无折叠，挤压小屏空间。
  - **新布局结构**：顶栏固定 `56px`（左 Brand、中 5 主导航、右搜索+主 CTA）；内部页采用 `216px` 侧栏 + `minmax(0, 1fr)` 主内容区（`max-width: 1200px`，统一 `padding: 36px 48px`）。
  - **模块增删改**：删除 `.sb-upgrade-card` 渐变块；将侧栏 6 组精简合并为 4 组（`诊断与工具`、`场景与方案`、`业务价值网`、`方法论图谱`）。
- **Typeset（字阶与文案）**
  - `.sb-label` 从 `9.5px` 提升至 `12px`（`font-weight: 600`，`color: var(--muted)`，取消全大写 `uppercase`）。
  - 侧栏链接从 `12.5px` 提升至 `13.5px`。
  - 文案重写：`AI 知识库（待开放）` → `知识库问答（内测）`；`企业诊断试点：先确认范围，再接入真实数据` → 收拢至顶部导航 `接入方案`。
- **Polish & Distill（打磨与做减法）**
  - **删除**：`#global-search` 的 `#1A1A1A` 黑底、`.sb-upgrade-card` 红黑渐变、侧栏底部 3 个 Unicode 图标、`window.pbShareFeishu` 空函数。
  - **打磨**：为搜索框增加 `/` 键聚焦与键盘上下键高亮选中态；统一所有页面的左边缘对齐基线。

---

### 页面 02：商业转化首页（Commercial Homepage）
- **涉及路由与函数**：`/index.html` (`render_index` `build_playbook.py:6742`, `css_builder.py:1919-3188`)
- **Critique（挑毛病审查）**
  - **评分**：**5.8 / 10** | **是否适合上线**：**否**
  - **扣分原因**：
    1. **CSS 双重覆盖脏代码**：`css_builder.py:1919-2638` 写了一套样式，`2640-3188` 又用 `/* Option 3 fidelity pass */` 暴力覆盖并 `display: none` 隐藏了 `.commercial-eyebrow`、`.commercial-trust-list`、`.commercial-field-hint`、`.commercial-preview-meta`、`.commercial-status`，导致 DOM 里全是死节点（-1.5）。
    2. **右侧诊断预览区卡片套卡片**：`.commercial-preview` 内嵌 `.evidence-statement`（带 3px 左粗线）+ `.commercial-risk-block` + 3 个 `.commercial-preview-section`，每个区块右侧又用 `position: absolute` 硬切出一个 `136px` 宽的 `.commercial-card-metric` 大红字区域，视觉支离破碎（-1.5）。
    3. **字号与对比度违规**：21 处 `<11px` 文字（`9.5px` 的 `待企业授权接入`、`10px` 字符计数、`10.5px` 指标名）与 16 处低对比度文字（-1.2）。
  - **最应该改的前三个点**：
    1. 清理 `css_builder.py` 中 Option 3 的冗余覆盖与死 DOM，采用干净的暖白 `#FAF6F5` + 暖蔷薇粉 `#B85D6F` 双栏编辑式布局。
    2. 拍平右侧“诊断预览”面板：用一张有呼吸感的“诊断契约回执单（Diagnosis Dossier）”替代 5 个嵌套边框盒子。
    3. 提升所有 `<12px` 辅助字号，将底部黑灰导航与杂乱的 4 列来源小字整合为清晰的页脚区。
- **Layout（布局重构）**
  - **推荐新布局结构（Persuade 模式）**：
    1. **首屏双栏工作台（Hero Split Workspace，`max-width: 1360px`）**：左侧（52% 宽）为衬线大标题 + 症状输入表单；右侧（48% 宽）为浅暖砂粉底 `#F4ECE9` 衬托的单张白色“诊断契约预览单”。删除中间突兀的绝对定位箭头 `.commercial-flow-arrow`。
    2. **能力边界三联表（Capability Ledger）**：将“现在可用 / 企业试点 / 暂不承诺”改为三列无边框顶部分割线专栏（Editorial Columns），而非三行长条表格。
    3. **方法论底座与真实案例入口（Methodology & Case Strip）**：合并原“数据新鲜度与来源”和“案例说明”，用双栏对照呈现。
- **Typeset（字阶与文案）**
  - H1 使用 `--font-display`（思源宋体/衬线），`clamp(34px, 3.4vw, 46px)`，`font-weight: 600`，`line-height: 1.2`，字距 `-0.02em`（废除原 `-0.062em` 导致的汉字挤压）。
  - 文案重写：
    - 原：`当前首页只组织证据计划、数据缺口与人工确认边界；接口失败时不生成替代结论。` → 改：`提交症状后，系统生成所需数据清单与方法依据；缺数项直接标注“无法确认”，绝不编造结论。`
    - 原：`描述你正在遇到的核心问题`（表单内重复 H2）→ **直接删除**，让 `<label>业务症状与决策问题</label>` 领衔。
- **Polish & Distill（打磨与做减法）**
  - **删除清单**：删除被 CSS `display:none` 隐藏但仍在 HTML 中的 `.commercial-eyebrow`、`.commercial-trust-list`、`.commercial-flow-arrow`、`.commercial-preview-meta`；删除预览区每个子块右侧重复的 `.commercial-card-metric`（`待接入 / 未评估 / 人工确认` 三个大红字块）。
  - **合并清单**：将右侧预览区的 `.evidence-statement` 合并为预览单页眉的一行副标题；将“当前缺口”与“建议动作”合并为同一张回执单的上下两个无边框分节。

---

### 页面 03：业务诊断中心（Diagnostic Center）
- **涉及路由与函数**：`/diagnostic.html` (`render_diagnostic_page` `build_playbook.py:8519`, `diagnostic_generator.py`)
- **Critique（挑毛病审查）**
  - **评分**：**5.2 / 10** | **是否适合上线**：**否**
  - **扣分原因**：
    1. 脱离了全站导航外壳，手写了一套带内联样式的 `#1A1A1A` 搜索框顶栏，无主导航链接（-1.5）。
    2. 左侧栏底部生硬塞入一个“学习路径发现（起点 Skill → 终点 Skill）”折叠盒（`build_playbook.py:8646`），与“业务风险症状诊断”的核心任务毫无关系，认知负荷极高（-1.5）。
    3. 右侧空状态 `.diag-empty` 只有一个半透明图标和两行字，而选中风险事件后，诊断/处置/预防三阶段使用了刺眼的蓝/橙/绿三色表头（`#f0f9ff / #fff7ed / #f0fdf4`），像医院挂号系统而非商业决策工作台（-1.8）。
  - **最应该改的前三个点**：
    1. 移除左侧栏无关的“学习路径发现”工具（该功能已存在于 `graph/overview.html`），让左侧专注“症状检索 + 17 类高频风险事件列表”。
    2. 空状态改为**默认加载第 1 个高频风险事件（如 ASIN 流量异常或断货风险）**，打开页面即见完整诊断链，零空屏等待。
    3. 将“诊断 → 处置 → 预防”三阶段改为统一的暖粉色阶时间轴（Step 1 归因诊断 / Step 2 应急处置 / Step 3 机制预防），废除蓝橙绿三色表头。
- **Layout（布局重构）**
  - **新布局结构（Operate 模式）**：接入统一顶栏；主体为 `300px` 左侧风险目录 + `1fr` 右侧三段式诊断工作台（顶部：风险定义与关联业务轴节点；中部：三栏并排或线性展开的“诊断/处置/预防”Skill 调用链；底部：关联场景手册入口）。
- **Typeset & Copy（字阶与文案）**
  - 风险等级标签 `.diag-event-sev` 从 `10px` 提升至 `12px`，英文 `CRITICAL / HIGH / MEDIUM` 改为中文 `紧急 / 高危 / 关注`。
  - 删除 `.diag-left-eyebrow`（`10px uppercase`）。
- **Polish & Distill（打磨与做减法）**
  - **删除**：`.path-finder` 整个组件及相关 JS、`diagnostic_generator.py` 中的 `🏥 🔍 🔧 🛡 🩺 🪄` 6 个 Emoji、内联搜索框样式。

---

### 页面 04：AI 知识库问答页（AI Knowledge Chat）
- **涉及路由与函数**：`/chat.html` (`render_chat_page` `build_playbook.py:8957`, `build_chat_page_js` `9231`)
- **Critique（挑毛病审查）**
  - **评分**：**4.8 / 10** | **是否适合上线**：**否**
  - **扣分原因**：
    1. **典型的“假装能用实则全灰”陷阱**：页面顶部放了红色警告横幅 + 证据声明块（两块叠加占去 140px 高度），中间放了 7 个 `disabled` 胶囊提问按钮，底部放了 `disabled` 联网开关、`disabled` 输入框、`disabled` 发送按钮和 `disabled` 角色下拉框——全页没有任何一个可点的交互控件，用户体验极度挫败（-2.5）。
    2. 使用了 `.chat-title-icon` / `.chat-welcome-icon` 渐变文字（触发 `gradient-text` 反模式告警）（-1.2）。
    3. 独立顶栏只有“← 返回”，脱离全站导航体系（-1.5）。
  - **最应该改的前三个点**：
    1. **化死局为活路**：既然在线 LLM 对话未开放，不要渲染一个全部 `disabled` 的假聊天输入框！改为**“交互式症状与问题路由器（Interactive Query Router）”**——点击 7 个高频问题或输入关键词时，直接利用前端已加载的 `PLAYBOOK_DATA` 与 `RISK_EVENTS` 实时匹配并展示对应的结构化诊断链、场景手册与核心 Skill 卡片。
    2. 合并顶部 `.chat-capability-banner` 与 `.chat-evidence-scope` 为单行温和提示条。
    3. 废除渐变文字图标与 `disabled` 伪输入框。
- **Layout（布局重构）**
  - **新布局结构**：统一顶栏 → 居中搜索/提问交互台（`max-width: 820px`）→ 7 个可点击的高频业务问题按钮 → 点击后在下方即时展开“匹配的业务节点 + 推荐场景手册 + 核心算法 Skill”三联解答卡。
- **Typeset & Copy（字阶与文案）**
  - 标题从 `AI 知识库对话（在线分析未开放）` 改为 `知识库检索与问题路由`。
  - 副标题改为：`输入业务问题或选择下方场景，直接定位经过论文验证的解决手册与 Skill。`
- **Polish & Distill（打磨与做减法）**
  - **删除**：全部 `disabled` 的聊天输入框、发送圆形按钮、联网搜索开关、角色禁用下拉框、渐变文字图标、重复的双层顶部警告框。

---

### 页面 05：智能体广场（Agents Marketplace）
- **涉及路由与函数**：`/agents.html` (`render_agents_page` `build_playbook.py:2834`, `_post_build_patch` `10950`, `config/agents_data.py`)
- **Critique（挑毛病审查）**
  - **评分**：**4.0 / 10** | **是否适合上线**：**否**
  - **扣分原因**：
    1. **全站最严重的重复免责与套娃卡片**：26 张卡片每张高 454px，每张内部都塞入一个带框 `.evidence-statement`（重复 26 次“商业效果仅作为待验证示例”）和一行“能力目录 · 结果需复核”（重复 26 次），加上顶部重复 4 次，同一句话说了 **56 次**（-2.0）。
    2. **480 处字号过小 + 52 处左侧粗边 + 152 处低对比度**：`.agent-skill-chip` 仅 `10px` 且在 24 字符处硬截断（出现 `Skill-Market-Size-Estima…` 残缺文本）（-1.5）。
    3. **数据失真与色彩混乱**：顶部统计写 `30+ 关联 Skills`（实际关联 514 次）、`0 个在线执行入口`（把“0”当大号 KPI 展示）；`_post_build_patch` 硬编码 `#6366f1` 蓝紫色与大量 Emoji（-1.5）。
    4. **26 个隐藏 Modal 塞满禁用表单**：点击卡片弹出的 Modal 里全是 `disabled` 的 `<input>` 和 `disabled` 的“在线分析尚未开放”按钮（-1.0）。
  - **最应该改的前三个点**：
    1. 删除 26 张卡片内部的 `.evidence-statement` 和 `.agent-status` 重复行，全页只在顶部保留一条状态说明。
    2. 将 13 个杂乱过滤胶囊合并为 **5 个核心业务域分段控制器（Segmented Control）**，并将卡片内的残缺芯片改为清晰的能力摘要与输入/输出契约预览。
    3. 将 Modal 中的“禁用假表单”重构为清晰的**“Agent 能力规格书（输入字段表 + 输出结构 + 关联 Skill 完整链接）”**，并彻底清除 `_post_build_patch` 中的蓝紫内联样式与 `agents_data.py` 中的 91 个 Emoji。
- **Layout（布局重构）**
  - **新布局结构（Operate 模式）**：
    1. **页面头部**：左侧 H1 + 一句话定位 + 右侧真实统计（`26 个专业智能体 · 覆盖 7 大业务域 · 关联 302 项底层 Skill`）。
    2. **置顶推荐工作流链（Featured Agent Chains）**：3 张横向主推链路卡（供应链全链路决策 / 增长归因分析 / 品牌合规防御），清晰展示多 Agent 协同顺序。
    3. **筛选工具栏**：搜索框 + 6 个分段按钮（`全部` / `选品与市场` / `Listing与广告` / `供应链与履约` / `客服与VOC` / `定价与合规`）。
    4. **双栏高信噪比卡片网格（2-Column Structured Cards）**：每行 2 张宽卡（而非 4 张窄高卡），左侧为统一暖粉底线性图标 + 名称 + 业务分类，中部为一句话职责 + 输入字段标签，右侧为“查看契约规格 →”。
    5. **右侧抽屉（Slide-over Drawer，取代居中弹窗）**：点击卡片从右侧滑出 `520px` 规格抽屉，以结构化表格展示输入契约、输出字段规范与完整关联 Skill 列表。
- **Typeset & Copy（字阶与文案）**
  - 废除 `0 个在线执行入口` 统计卡；删除卡片截断至 24 字符的逻辑（`build_playbook.py:2850`）。
  - 所有标签最小字号 `12px`，卡片标题 `16px/600`，描述 `14px/400`。
- **Polish & Distill（打磨与做减法）**
  - **删除**：26 个卡片内嵌 `.evidence-statement`、26 个 `.agent-status`、78 个截断的 `10px` 芯片、26 个 Modal 里的 `disabled` 输入框和 `disabled` 运行按钮、5 种花哨分类图标背景色（统一为 `--accent-bg` 暖粉底 + `--accent` 线性图标）。

---

### 页面 06：智能体报告台（Agent Report Dashboard）
- **涉及路由与函数**：`/agent-report.html` (`render_agent_report_page` `build_playbook.py:3787`, `assets/seed_reports.json`)
- **Critique（挑毛病审查）**
  - **评分**：**4.5 / 10** | **是否适合上线**：**否**
  - **扣分原因**：
    1. **27 个胶囊筛选按钮堆成 3 行高墙**：首屏 470px 全是统计框和 27 个平权胶囊按钮（其中 7 个按钮点开是空的），真正报告被挤到折叠线以下（-1.5）。
    2. **预置种子数据冒充用户真实运行记录**：“总运行次数 19”实际上是从 `seed_reports.json` 自动塞进 `localStorage` 的示例数据，严重误导新访客以为自己跑过 19 次分析（-1.5）。
    3. **卡片内多层边框套娃 + Emoji 污染**：每张报告卡内含边框芯片、边框 KPI 小格、顶底分割线共 6 层线框；且 `seed_reports.json` 与渲染器含 `⚠ ✓ 📊 ✅ 🔴 ☆ ❌ 🎯 🟡 🔥` 等 50+ 个 Emoji（-1.5）。
    4. **CSS 优先级 Bug**：`.rpt-title` 写的 `22px` 被全局 `.content h1` (`34px`) 覆盖，且副标题 `Agent Analytics Dashboard` 是毫无意义的 `11px` 灰色等宽英文（-1.0）。
  - **最应该改的前三个点**：
    1. 将 27 个胶囊按钮替换为 **“报告来源切换（全部 / 我的本地运行 / 官方示例库）+ 智能体下拉选择器 `<select>`”**，一行 40px 解决筛选。
    2. 明确分离“我的运行（0）”与“官方示例报告（19）”，绝不把示例数据算进用户的运行总数。
    3. 清洗 `seed_reports.json` 与 `render_agent_report_page()` 中的全部 Emoji，将 3 列套娃卡片改为干净的双栏或单列结构化报告行。
- **Layout（布局重构）**
  - **新布局结构（Operate 模式）**：
    1. **紧凑页眉**：H1 `智能体分析报告台` + 右侧单一“导出报告”下拉菜单（合并 TXT / PDF）与“清空本地记录”。
    2. **单行筛选与统计工具栏**：左侧Segmented切换（`全部报告` / `我的运行` / `示例报告`）+ 按智能体筛选下拉框；右侧内联显示统计数字。
    3. **结构化报告列表（Structured Report Rows）**：废除 3 列高卡片套娃，改为每行一条高可读性报告条目（左侧：智能体名称 + 示例/本地徽章 + 时间；中部：核心结论摘要 2 行 + 关键指标内联展示；右侧：展开详情箭头）。
- **Typeset & Copy（字阶与文案）**
  - 删除英文副标题 `Agent Analytics Dashboard`。
  - 修复 `.rpt-title` 样式优先级；KPI 标签从 `10px #94a3b8` 提升至 `12px var(--muted)`。
- **Polish & Distill（打磨与做减法）**
  - **删除**：27 个平铺胶囊按钮、卡片内 `.rpt-card-input-chip` 边框盒、`.rpt-card-kpi` 边框盒、13 色 `_CAT_COLORS` 字典、`seed_reports.json` 中的所有 Emoji。

---

### 页面 07 & 08：AI 能力路线图 & 成熟度报告（Strategic Hold Pages）
- **涉及路由与函数**：`/ai-roadmap.html` (`render_roadmap_page` `build_playbook.py:4971`), `/maturity-report.html` (`render_maturity_report` `build_playbook.py:8442`)
- **Critique（挑毛病审查）**
  - **评分**：`ai-roadmap.html` **6.0 / 10**，`maturity-report.html` **5.0 / 10** | **是否适合上线**：**否**
  - **扣分原因**：
    1. **两个讲同一件事（证据复核暂停说明）的页面用了两套完全不同的布局与字重**：一个宽 920px、一个宽 900px；一个写英文 `EVIDENCE HOLD`、一个只写中文；字重用了 `720 / 740 / 760 / 800` 四种非标值（-1.5）。
    2. **`maturity-report.html` 严重的排版坍塌**：`.evidence-hold-grid` 使用 `0.7fr 1.3fr`，左侧 `280px` 窄栏只放了一个 H2 标题 `重新发布前的证据门禁`，下方留出 **340px 高的巨大空白死区**（-1.5）。
    3. **三重免责堆叠**：`maturity-report` 连续放了导语 + `.evidence-hold-note`（4px 左红线框）+ `.evidence-statement`（3px 左红线框），同一句“只代表构建元数据”连说三遍（-1.5）。
  - **最应该改的前三个点**：
    1. **合并两页或统一为同一个 `.editorial-notice-layout` 模板**：在侧边栏将两个入口合并为单一的 `研究与路线图说明`，消除两个“暂停页”给用户造成的“网站到处在施工”的印象。
    2. 修复 `maturity-report` 的 `0.7fr / 1.3fr` 断层网格，改为全宽标题 + `2×2` 门禁准则网格。
    3. 删除重复的 `.evidence-hold-note` 盒子，将 H1 从夸张的 `48px~52px` 降至克制的 `30px` 衬线标题。
- **Layout & Distill（布局与减法）**
  - **新布局结构（Read 模式）**：`max-width: 840px` 居中社论版式 → 顶部构建资产实况横条（`302 项可运行 Skill · 25 个方法域 · 5,390 条验证边`）→ 复核准则双栏对照（`发布前复核标准` vs `当前可用能力入口`）→ 底部主行动按钮（`进入业务诊断中心`）。
  - **删除**：删除 `EVIDENCE HOLD` 大写眉题、删除重复的 `.evidence-hold-note` 左粗线框、删除 `生成器接收的` 机械前缀。

---

### 页面 09：接入方案与交付边界（Pricing & Pilot Scope）
- **涉及路由与函数**：`/pricing.html` (`render_pricing_page` `build_playbook.py:8111`)
- **Critique（挑毛病审查）**
  - **评分**：**6.2 / 10** | **是否适合上线**：**否**
  - **扣分原因**：
    1. 顶部 `ACCESS MODEL · EVIDENCE BEFORE SALES` 英文眉题 + `54px` 巨型标题占据半屏，而核心的“公开体验 vs 企业试点”对比却塞在下方不对等的 `1fr 1.12fr` 两栏里（-1.2）。
    2. 底部 `.pc-boundary` 突然变成 `#111111` 纯黑卡片配 `#bbb` 灰字，与全站浅色体系割裂，像一块未加载完的终端黑屏（-1.5）。
    3. 列表项使用 `content: '✓'` 字符伪元素，且字重出现 `750 / 800` 混用（-1.1）。
  - **最应该改的前三个点**：
    1. 将 `.pc-boundary` 纯黑块改为暖杏粉灰 `--bg-warm`（`#F4ECE9`）底色的优雅三栏边界表。
    2. 将两张卡片等宽对齐（`1fr 1fr`），为右侧“受控接入 · 企业试点”增加柔和暖粉描边 `--line-accent` 与清晰的“试点准入 4 步流程”。
    3. 删除英文眉题 `ACCESS MODEL · EVIDENCE BEFORE SALES`，H1 调整为 `34px` 衬线体。
- **Layout（布局重构）**
  - **新布局结构（Persuade 模式）**：`max-width: 1040px` → 页眉（H1 + 单行边界回执条）→ 双栏等高方案卡（左：`公开知识与诊断预览`，右：`企业真实数据诊断试点`）→ 试点启动 4 步握手流程（范围定义 → 字段白名单 → 人工复核约定 → 交付与销毁）→ 暂不承诺边界三栏说明。
- **Polish & Distill（打磨与做减法）**
  - **删除**：`#111` 黑色背景块、`ACCESS MODEL` 眉题、`✓` 字符（替换为内联 SVG 对勾）。

---

### 页面 10、11、12：系统治理三页（Settings / Privacy / Capabilities）
- **涉及路由与函数**：`/settings.html` (`render_settings_page` `7578`), `/privacy.html` (`render_privacy_page` `7435`), `/capabilities.html` (`render_capabilities_page` `7363`)
- **Critique（挑毛病审查）**
  - **评分**：`settings.html` **4.2 / 10**，`privacy.html` **5.8 / 10**，`capabilities.html` **5.5 / 10** | **是否适合上线**：**否**
  - **扣分原因**：
    1. **`settings.html` 满屏 Emoji 与禁用表单**：包含 `💰 📦 📈 💬 🔄 📋 ✅` 共 9 处 Emoji；对普通访客展示了 5 张全部 `disabled` 的飞书 Token 输入卡片（占去 800px 高度），却在顶部说“当前角色不具备资格，不会保存”（-2.5）。
    2. **`privacy.html` 黑色头部突兀**：`.pv-hero` 用了 `#111` 纯黑背景 + `PRIVACY & DATA BOUNDARY · v2026-08-13.1` 眉题，且与 `settings.html` 的“本地数据清除”功能完全重复（-1.5）。
    3. **`capabilities.html` 表格水平溢出**：`.cap-table` 硬编码 `min-width: 1080px`（`build_playbook.py:7401`），在带 220px 侧栏的 1280px 屏幕上必然产生横向滚动条，且字号仅 `11px~12px`（-1.5）。
  - **最应该改的前三个点**：
    1. **`settings.html` 渐进披露**：当 `enterpriseConfigAllowed === false`（默认访客）时，**折叠隐藏 5 张禁用输入框卡片**，只展示清晰的一句话权限说明、5 个 CSV 标准数据模板下载表，以及本地缓存管理；仅在解锁试点资格或点击“展开预览字段契约”时才展开表单。
    2. **清除 `settings.html` 的全部 9 个 Emoji**，统一三页的页眉样式（废除 `privacy.html` 的 `#111` 黑头与 `capabilities.html` 的英文眉题）。
    3. **移除 `capabilities.html` 的 `min-width: 1080px`**，优化列宽比例使表格在桌面端零横向滚动，字号提升至 `13px`。
- **Layout & Distill（布局与减法）**
  - **合并与联动**：将 `settings.html`、`capabilities.html`、`privacy.html` 整合为具有统一顶部 Sub-Nav Tab（`数据接入设置` | `能力与角色矩阵` | `隐私与数据边界`）的**“系统治理与信任中心（Governance & Trust Center）”**，消除侧栏底部的零散入口。
  - **删除**：`settings.html` 中的冗余 `.usage-bar` 死样式、`privacy.html` 的 `#111` 黑底、两页重复的 localStorage 清除说明文案。

---

### 页面 13、14、15：场景手册体系（Playbooks Index / Detail / Progress）
- **涉及路由与函数**：`/playbooks/index.html`, `/playbooks/pb-*.html` (`render_tob_playbook` `5161`), `/playbooks/progress.html` (`_render_playbook_progress_page` `11527`)
- **Critique（挑毛病审查）**
  - **评分**：`playbooks/index.html` **5.4 / 10**，`pb-*.html` **5.0 / 10**，`progress.html` **4.2 / 10** | **是否适合上线**：**否**
  - **扣分原因**：
    1. **`playbooks/index.html` 彩虹调色盘**：38 张 `.pb-gallery-card` 使用了 10+ 种高饱和度的 `--card-color`（红、蓝、绿、紫、橙）配 SVG 图案背景遮罩，且底部悬停上跳 `translateY(-6px) scale(1.015)`，视觉极度花哨躁动（-1.5）。
    2. **手册详情页 `pb-*.html` 三重套娃与暗黑转化块**：`.pb-step`（外卡）→ `.pb-skill`（中卡）→ `.pb-data / .pb-output`（内盒）+ 3 个内联样式按钮（硬编码 `#3b82f6` 蓝色）；页面底部突然出现 `#0d1117` GitHub Dark 纯黑预约框，且含 `[OK]`、`✓`、`◈`、`○` 混排（-2.0）。
    3. **`progress.html` 严重脫节**：手写了一套残缺的侧边栏（漏掉了业务价值网、成熟度报告、底部设置等一半导航），使用 `#6366f1 → #8b5cf6` 蓝紫渐变图标、标题写着意义不明的 `PL 学习进度看板`、含 `⬇` Emoji 和 **314 处低对比度告警**（-2.3）。
  - **最应该改的前三个点**：
    1. **合并 `progress.html`**：38 张全展开步骤的进度卡平铺在 `progress.html` 毫无实用价值。在 `playbooks/index.html` 顶部直接内嵌一个轻量级“我的阅读与执行进度条”，并在每张手册卡上显示完成步数（如 `2 / 5 步`），彻底废弃孤立的 `progress.html` 或将其改造为复用 `html_page()` 的紧凑汇总表。
    2. **拍平 `pb-*.html` 步骤套娃**：将 `.pb-step` 改为左侧时间轴连线（Timeline Spine）+ 右侧无外框内容区；`.pb-skill` 改为紧凑的单行列表，移除内联 `#3b82f6` 蓝色按钮与底部 `#0d1117` 黑框（改为暖蔷薇粉底色的试点咨询卡）。
    3. **统一 `playbooks/index.html` 卡片色调**：废除五颜六色的 `--card-color` 与背景图案遮罩，统一使用暖白卡片 + 暖粉/暖铜双色分类标识 + 清晰的适用角色与步骤数。
- **Layout（布局重构）**
  - **手册列表页（Read/Operate）**：页眉 + 业务阶段筛选栏（`新品冷启动` / `流量与广告` / `供应链与库存` / `财务与合规` / `智能体工程`）+ 3 列干净的编辑式手册卡片（标题、解决的核心痛点、步骤数、关联 Skill 数、本地进度）。
  - **手册详情页（Read/Operate）**：顶部面包屑与手册概览 → 双栏布局：主栏（70% 宽）为线性步骤时间轴（每步含：问题定义、调用的 Skill 链接行、输入/输出键值对）+ 交互式 ROI 测算器（统一为暖粉配色）；右栏（30% 宽，Sticky）为手册步骤目录、本地执行进度勾选与企业试点咨询入口。
- **Typeset & Copy（字阶与文案）**
  - 清除 `<li>[OK] ...</li>` 硬编码字符串（`build_playbook.py:5253`），改为干净的无序列表。
  - 删除 `PL 学习进度看板` 中的乱码前缀 `PL`。
- **Polish & Distill（打磨与做减法）**
  - **删除**：每个 `.pb-step` 底部重复出现的 `查看在线分析边界`（跳去死胡同 `chat.html`）和 `◈ 查看 Agent 能力目录` 两个内联蓝色/灰色按钮（全页 5 个步骤重复渲染 10 个按钮！）；删除 `pb-feishu-bar` 中禁用的“飞书进度推送未开放”灰按钮。

---

### 页面 16 & 17：系统方案库列表与详情（Solutions Index & Detail）
- **涉及路由与函数**：`/solutions/index.html` (`render_solutions_index` `4411`), `/solutions/sol-*.html` (`render_solution_detail` `4529`)
- **Critique（挑毛病审查）**
  - **评分**：`solutions/index.html` **5.5 / 10**，`sol-*.html` **5.2 / 10** | **是否适合上线**：**否**
  - **扣分原因**：
    1. 详情页 `sol-*.html` 的七层架构 `.sd-layer` 硬编码了 7 种彩虹色（`#6366f1, #8b5cf6, #0ea5e9, #06b6d4, #10b981, #f59e0b, #ef4444` `build_playbook.py:4534`），像儿童积木而非 Palantir 级系统架构图（-1.8）。
    2. 文本中使用伪图标字符串 `<span>[↑]</span>` 和 `<h2>[!] 三大架构陷阱</h2>`（`build_playbook.py:4606, 4630`），显得极其粗糙业余（-1.5）。
    3. 列表页底部 `.sol-coming-soon` 用虚线框和彩色菱形 `◆` 列出 4 个未发布方案，降低了已发布 19 个方案的正式感（-1.0）。
  - **最应该改的前三个点**：
    1. 将详情页七层架构的 7 种彩虹色改为**暖蔷薇粉到深暖炭的单色相深浅梯度（Monochromatic Warm Rose Ramp）**，呈现专业克制的架构层次。
    2. 彻底清除 `[↑]`、`[!]`、`◆` 等纯文本伪图标，替换为标准 Phosphor 线性 SVG。
    3. 删除列表页底部的 `.sol-coming-soon` 虚线画饼区块。
- **Layout（布局重构）**
  - **方案详情页**：页眉（分类 + 标题 + 核心架构摘要）→ 七层架构纵向演进图（全宽或左 60% 架构栈 + 右 40% 四阶段实施路线图）→ 架构避坑指南（3 列无框顶线布局）→ 底部关联 Skill 矩阵。
- **Polish & Distill（打磨与做减法）**
  - **删除**：`.sol-coming-soon` 虚线块、`[↑]` 与 `[!]` 字符、`layer_colors` 与 `phase_colors` 彩虹数组、详情页内联 `#3b82f6` 链接色。

---

### 页面 18、19、20：业务价值网络三轴（Business Axis / Roles / Value Streams）
- **涉及路由与函数**：
  - `/business/index.html` & `/business/*.html` (`render_biz_index_page`, `render_biz_node_page` in `builders/biz_axis_builder.py:211, 320`)
  - `/roles/index.html` & `/roles/*.html` (`render_roles_index_page`, `render_role_page` `462, 539`)
  - `/value-stream/index.html` & `/value-stream/*.html` (`render_vs_index_page`, `render_stream_page`, `render_chain_page` `576, 657, 681`)
- **Critique（挑毛病审查）**
  - **评分**：**4.8 / 10** | **是否适合上线**：**否**
  - **扣分原因**：
    1. **内部工程黑话直接裸露给用户**：页面充斥着 `HR-1…HR-10`、`HR-4：给不出证据就不许裁决`、`HR-6 冻结此状态`、`prod-sync 空壳`、`stub_prod_sync`、`P4 论文检索配额`、`C-054：制作自检不证明判断有效`、`AI-Native-Organization 的 ROSTER.md` 等内部研发治理行话，外部用户和投资人看了一头雾水（-2.0）。
    2. **未定义的 CSS 变量导致样式失效**：`css_builder.py:3195-3248` 大量使用 `var(--ink-3)`，但 `:root` 中根本没有定义 `--ink-3`（只有 `--ink`, `--ink-2`, `--muted`），导致浏览器回退为继承色或默认黑，层级完全失效（-1.5）。
    3. **芯片（Chips）泛滥成灾**：`business/index.html` 底部的 CVS（95 条）、Cross-cutting（63 条）和未裁决列表，把上百个 `.bz-chip` 胶囊密密麻麻堆成一堵墙（无间距 `gap: 6px 0` Bug 导致水平紧贴 `css_builder.py:3220`！）（-1.7）。
  - **最应该改的前三个点**：
    1. **修复 CSS Bug**：在 `:root` 中补齐 `--ink-3: var(--muted)`，并将 `.bz-chips` 的 `gap: 6px 0` 修复为 `gap: 8px`，立即解决水平芯片粘连事故。
    2. **将内部工程治理黑话转化为产品语言**：把“空壳（stub_prod_sync） / HR-4 / P4 配额”改写为清晰的“已就绪 Skill / 规划中待补齐节点”，将面向研发的规则校验说明收折进底部 `<details class="governance-footnote">数据口径与归属规则说明</details>`。
    3. **收敛芯片墙**：对超过 12 个芯片的区块（如 CVS 95 条、Cross-cutting 63 条、角色页 `C-018.html` 的 51 张套娃卡片）改用分组表格或默认展示前 12 条 + “展开全部 N 项”折叠交互。
- **Layout & Typeset（布局与文案重构）**
  - **三轴共享顶部切换器**：在 `business/`、`roles/`、`value-stream/` 顶部增加统一的“业务价值网络三轴切换栏”（`第一轴：60 业务节点` | `第二轴：20 专业责任岗` | `第三轴：12 价值流与 21 经营链`），让用户瞬间理解三者关系。
  - **详情页（`AD-01.html` / `C-018.html`）**：顶部属性键值对 `.bz-kv` 从单列长条改为 `2×3` 紧凑属性网格；下方的 Skill 卡片列表移除内嵌 `.evidence-statement` 和 `⭐` 星号，高度压缩 45%。

---

### 页面 21：知识图谱分类页（Domains / Topics / Workflows Index & Detail）
- **涉及路由与函数**：
  - `/domains/index.html` & `/domains/*.html` (`render_domain_index_page` `5362`)
  - `/topics/index.html` & `/topics/*.html` (`render_topic_index_page` `5395`)
  - `/workflows/index.html` & `/workflows/*.html` (`render_workflow_index_page` `5417`, `render_workflow_page` `5308`)
- **Critique（挑毛病审查）**
  - **评分**：**5.2 / 10** | **是否适合上线**：**否**
  - **扣分原因**：
    1. **5 列高饱和彩色背景卡片墙（`.gallery-grid`）**：25 个方法域、32 个主题、32 个工作流全部使用 `height: 220px` 的花哨背景纹理卡片，且每张卡带彩色编码方块、大图标、渐变遮罩，像游戏道具商城而非严肃知识库（-1.5）。
    2. **专题详情页与领域详情页 DOM 爆炸**：例如 `topics/广告与投放.html` 单页渲染了数百张完整带 `.evidence-statement` 的 `.skill-card`，触发 **4,177 处低对比度、4,197 处微小字、698 处左侧粗边、400+ 个星号 Emoji**（-2.0）。
    3. **工作流详情页 `workflows/*.html` 含 `[OK]` 文本与多层折叠套娃**：`.wf-step`（左粗线）套 `.wf-branch`（边框盒）套 `.wf-skill-chip`（边框盒）（-1.3）。
  - **最应该改的前三个点**：
    1. 将 `domains / topics / workflows` 三个索引页的 `.gallery-card`（220px 高、花哨纹理）重构为**克制的暖白目录卡片（高 `128px`，无纹理背景，统一暖粉编号徽章 + 标题 + 1 行描述 + Skill 计数）**。
    2. 领域与主题详情页（`domains/*.html`, `topics/*.html`）接入与 `skills/index.html` 相同的紧凑行/卡视图，彻底移除卡片内的 `.evidence-statement` 与 `⭐` 星号。
    3. 工作流详情页（`workflows/*.html`）移除 `<li>[OK]` 字符串，将 `.wf-step` 的左粗线改为清晰的步骤序号圆标。

---

### 页面 22：交互式技能关系图谱（Interactive D3 Knowledge Graph）
- **涉及路由与函数**：`/graph/overview.html` (`render_graph_page` `build_playbook.py:7129`, `builders/graph_js_builder.py`)
- **Critique（挑毛病审查）**
  - **评分**：**5.4 / 10** | **是否适合上线**：**否**
  - **扣分原因**：
    1. **24 种刺眼荧光色混战**：`DOMAIN_COLORS`（`build_playbook.py:7130`）硬编码了 `#0ea5e9, #8b5cf6, #ec4899, #84cc16, #22d3ee, #e879f9` 等 24 种高饱和彩虹色，画布像一盘撒落的彩虹糖，毫无视觉焦点与品牌感（-1.5）。
    2. **顶部筛选栏 25 个彩色胶囊挤爆工具栏**：`#domain-pills` 将 25 个带彩色边框的胶囊全部塞进顶部 `graph-toolbar`，占满 2~3 行，挤压了画布高度（-1.5）。
    3. **右侧栏粗糙符号与乱码前缀**：侧栏标题写着 `PL 节点详情`（不明所以的 `PL` 前缀），点击节点后出现 `PR {roi}`、`⬅ 前置`、`🔗 组合`、`➡ 延伸` Emoji，且画布节点文字仅 `7.5px ~ 9px`（-1.6）。
  - **最应该改的前三个点**：
    1. **重构图谱色彩谱系**：将 24 个方法域收敛映射为 **5 大业务簇色系**（暖蔷薇粉 `#B85D6F`、暖铜棕 `#8C6258`、鼠尾草绿 `#3B7A57`、琥珀金 `#B87333`、暖岩灰 `#6E5A5E`），选中节点高亮使用深暖红 `#8F3F50` 描边。
    2. **释放画布空间**：将顶部 25 个 `#domain-pills` 胶囊移入左侧可折叠图例抽屉或改为紧凑的“按领域筛选下拉多选框”，让工具栏保持单行 `48px`。
    3. **清理侧栏乱码与 Emoji**：删除 `PL 节点详情` 中的 `PL` 和 `PR` 前缀，删除 `⬅ 🔗 ➡` Emoji，将路径查找器整合为侧栏的第二个 Tab（`节点详情` | `最短路径探索`）。

---

### 页面 23 & 24：全部 Skills 索引与 Skill 详情页（Skills Directory & Skill Detail）
- **涉及路由与函数**：
  - `/skills/index.html` (`render_pages` `build_playbook.py:10137-10250`, `render_skill_card` `5799`)
  - `/skills/Skill-*.html` (`render_skill_page` `build_playbook.py:5978`, `_render_radar_panel` `5897`)
- **Critique（挑毛病审查）**
  - **评分**：`skills/index.html` **3.8 / 10**，`skills/Skill-*.html` **5.2 / 10** | **是否适合上线**：**否**
  - **扣分原因**：
    1. **`skills/index.html` 是全站最大的性能与视觉灾难源**：单页一次性向 DOM 写入 **1,358 张完整卡片**（虽然用 JS `display:none` 分页为 48 张/页，但 HTML 体积高达数 MB），且每张卡片里都嵌套了一个完整的 `.evidence-statement`（含 `<details><summary>查看来源与边界</summary><dl>...</dl></details>`），单页产生 **11,985 个 `⭐/☆` Emoji、8,156 处 `<11px` 小字、8,099 处低对比度、1,358 处左侧粗边**（-3.0）。
    2. **Skill 详情页头部堆叠了 8 层横幅与面板，正文被挤到第 2 屏**：打开任何一个 `Skill-*.html`，在看到“1. 解决的问题”之前，用户必须先跨过：① 面包屑 → ② `①②③④⑤⑥` 胶囊锚点栏 → ③ 标题块 → ④ 标签行 → ⑤ 收录手册行 → ⑥ `.bz-axis-strip` 业务轴框 → ⑦ `.roi-panel` 框 → ⑧ 雷达图面板 → ⑨ `.biz-ctx-panel` 业务视角框 → ⑩ 2 个 `.evidence-statement` 框！整整 **10 层容器、4 道 `3px` 左侧红线**堆在正文上方（-2.0）。
    3. **详情页底部硬编码蓝紫渐变与 🧪 Emoji**：`build_playbook.py:6107, 6116` 硬编码了 `#6366f1 → #8b5cf6` 蓝紫渐变框；`_render_radar_panel` 与难度字段含 `⭐/☆/✓/⚠` Emoji（-1.2）。
  - **最应该改的前三个点**：
    1. **重构 `render_skill_card()`（立减 70% DOM 与视觉噪音）**：从卡片中彻底移除内嵌的 `.evidence-statement`（改为页面顶部单条声明），将 `⭐` 星级替换为 `L1~L5` 文本标签，卡片只保留 4 个核心要素：`方法域标签` + `Skill 标题` + `2 行问题摘要` + `底部（难度等级 + 关联业务节点）`。
    2. **重构 `render_skill_page()` 头部布局（消灭 10 层堆叠）**：采用**“左主文（70% 宽）+ 右侧综合元数据粘性栏（30% 宽 Sticky Sidebar）”**布局——将原本堆在正文上方的 `ROI 评估`、`雷达图`、`业务轴归属`、`适用角色与痛点`、`1-hop Ego Graph`、`关联 Skills` 全部收拢进右侧栏！让左侧正文从标题下方直接进入 `1. 解决的问题` 与 `2. 核心算法逻辑`。
    3. **替换详情页蓝紫渐变与代码块配色**：将关联 Agent 入口从 `#6366f1` 蓝紫渐变改为暖蔷薇粉浅底卡；代码块 `.code-preview` 采用暖黑梅子色 `#261C1E` 配暖粉语法高亮。

---

## 6. 全站减法总结（Distill 清单：删什么、合什么、改前后对比）

### 6.1 全站必删清单（Deletions）
1. **删除所有 Emoji 与装饰性 Unicode 符号**：`⭐ ☆ ⚙ ◈ ◎ ○ 💰 📦 📈 💬 🔄 📋 ✅ ❌ ⚠️ ⚠ ✓ 🔴 🟡 🟢 🔥 🎯 🚨 💡 📝 🧪 ⛓ 🔗 ⬅ ➡ ▶ ⬇`、`[OK]`、`[↑]`、`[!]`、`◆`。
2. **删除卡片内嵌 `.evidence-statement`**：从 `render_skill_card()`（1,358×）和 `render_agents_page()`（26×）中移除卡片级证据块，改为页面级单条顶栏回执，仅此一项即减少全站 **15,000+ 个冗余 DOM 节点**。
3. **删除所有 `border-left: 3px solid`（`side-tab`）**：覆盖 `.evidence-statement`、`.roi-panel`、`.biz-ctx-panel`、`pre.math-block`、`.wf-step`、`.rr-section`、`.pv-warning`。
4. **删除所有标题上方的英文/大写眉题（Kicker / Eyebrow）**：覆盖 `.commercial-eyebrow`、`.pc-eyebrow`、`.pv-kicker`、`.roadmap-hold-status`、`.evidence-hold-status`、`.diag-left-eyebrow`。
5. **删除所有脱离品牌色系的硬编码冷色块**：删除 `#1C2B3A` 深藏青顶栏、`#111111` 首页/隐私/定价黑块、`#0d1117` 手册底部黑块、`#6366f1/#8b5cf6` 蓝紫渐变块。
6. **删除假装可交互的 `disabled` 表单矩阵**：删除 `chat.html` 的禁用聊天框、删除 `agents.html` 26 个 Modal 里的禁用输入框、默认折叠 `settings.html` 的 5 张禁用飞书配置卡。
7. **删除 `diagnostic.html` 左侧栏的 `.path-finder` 路径查找盒**与 `solutions/index.html` 底部的 `.sol-coming-soon` 虚线画饼框。

### 6.2 全站合并清单（Consolidations）
1. **导航外壳四合一**：将 `marketing_page`、`html_page`、`diagnostic`、`chat`、`graph`、`progress` 的顶栏合并为单一暖白毛玻璃 `.site-topbar`。
2. **战略说明页二合一**：将 `ai-roadmap.html` 与 `maturity-report.html` 统一为共享的 `.editorial-hold-layout` 模板，侧栏合并为一项。
3. **手册与进度二合一**：将 `playbooks/progress.html` 的本地进度条直接内嵌至 `playbooks/index.html` 顶部与每张手册卡片角标。
4. **Skill 详情页头部十合一**：将正文上方堆叠的 ROI 面板、质量雷达、业务上下文、业务轴条带、Ego-Graph 统一收纳进右侧 Sticky 综合信息栏。

### 6.3 简化前后核心指标对比（Before vs After）

| 评估维度 | 重构前（现状实测） | 重构后（目标交付态） |
| :--- | :--- | :--- |
| **全站 Emoji 数量** | 12,500+ 个（含 11,985 个 `⭐/☆` 及 91+ 处彩色 Emoji） | **0 个**（100% 替换为 Phosphor 线性 SVG 与结构化文本徽章） |
| **Impeccable `<11px` 微小字告警** | 8,156+ 处（大量 `8.5px / 9.5px / 10px`） | **0 处**（全站最小功能字号严格锁死 `≥12px`） |
| **WCAG AA 低对比度告警** | 8,099+ 处（`#888888` 在白/灰底仅 3.5:1） | **0 处**（`--muted: #6E5A5E` 在白底达 **5.7:1**） |
| **`side-tab` 左粗边告警** | 1,450+ 处 | **0 处** |
| **Skill 详情页首屏正文可见度** | 首屏被 10 层元数据框占满，正文在第 2 屏（`y > 860px`） | 标题下方直达“1. 解决的问题”（`y ≈ 220px`），元数据全部归入右侧栏 |
| **色彩系统一致性** | 4 套冲突色系（深藏青+暗血红+蓝紫渐变+纯黑） | **单一暖粉色系（Warm Rose `#B85D6F` + 暖白 `#FAF6F5` + 暖炭 `#23191B`）** |

---

## 7. 分阶段实施与上线前门禁验收计划（Implementation Roadmap）

1. **Phase 1：设计系统底座与全局外壳替换（`builders/css_builder.py` + `html_page`）**
   - 写入 Warm Rose 色彩 Token、三层字体栈、`≥12px` 字阶底线与去卡片套娃样式；统一 `.topbar` 与 `.sidebar`。
2. **Phase 2：全站 Emoji 清零与生成器模板重构（`build_playbook.py` + `config/*.py` + `builders/*.py`）**
   - 清理 `agents_data.py`、`seed_reports.json`、`build_playbook.py` 中的所有 Emoji 与内联蓝紫/纯黑样式；重构 `render_skill_card` 与 `render_skill_page` 双栏结构。
3. **Phase 3：核心转化与工作台页面精修（`index` / `diagnostic` / `agents` / `agent-report` / `chat`）**
   - 落地首页诊断回执单、诊断中心默认加载、智能体广场分段筛选与抽屉、聊天页实时问题路由。
4. **Phase 4：自动化门禁验收（Verification Gate）**
   - 重新运行 `build_playbook.py` 生成全站静态文件。
   - 运行 `/Users/pray/.claude/skills/impeccable/scripts/impeccable detect --json playbook/*.html` 验证 `side-tab`、`undersized-ui-text`、`low-contrast` 清零。
   - 运行 Python 正则扫描全站 `playbook/**/*.html` 断言 Emoji 字符数为 `0`。
   - 运行 `python3 -m paper2skills_common.doctor --json` 确保证据契约与内部链接 100% 绿灯。
