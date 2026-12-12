# DESIGN.md — paper2skills Playbook 设计系统

> 版本 **v7 · Lapis × Stripe**
> 生效范围：`paper2skills-skills/playbook-generator/scripts/builders/` 全部生成器
> 唯一真值源：`builders/css_builder.py` 的 `build_css()`。**`playbook/` 下的产物是构建输出，永远不要直接改。**

---

## 0. 这套系统解决什么问题

v6（Warm Rose Editorial）的问题不是不好看，而是**没有系统**：

| 症状 | 证据 | v7 的解法 |
|---|---|---|
| 品牌色与内容色互相抢 | 玫红 `#A8485B` 与 37 个手册封面的 Tailwind 随机色（`#7c3aed` / `#dc2626` / `#15803d`…）同屏出现 | 品牌色独占 Lapis；分类色改为**从 Lapis 600 的 OKLCH 锚点旋转色相**派生，天然同族 |
| 焦点态是模糊光晕 | `#global-search:focus` 用 `box-shadow: 0 0 0 3px rgba(168,72,91,.12)` | 全站统一 **2px 实线 outline + 2px 间隙**，浅色用 600 / 深色用 400 |
| 数字不专业 | 只有 `.roi-value` 开了 `tabular-nums`，其余数字宽度随字符跳动 | **所有数字强制 tabular**，配 `font-feature-settings: "tnum" 1, "lnum" 1` |
| 大标题太重 | `h1` / `.skill-main-title` 用 700 字重衬线 | 展示级标题统一 **300 细字重**无衬线 + 负字距 |
| 阴影带暖色且偏重 | `rgba(35,25,27,…)` 五档 | 改为**极轻蓝调**阴影，全部以 Lapis 950 为基色、透明度 ≤ 0.10 |
| 只有一个主题 | 全站无深色模式 | Lapis 自带 600/400 明暗配对 → 完整深色模式 |
| 搜索是最弱的一环 | 右上角下拉、无键盘导航、无 ⌘K、无高亮、必须 ≥2 字符 | 升级为 **⌘K 命令面板**：全键盘、命中高亮、分组、零延迟 |

设计原则三条：

1. **颜色只来自 Lapis。** 附件 1 的 11 级矿物色阶是唯一色源；中性色阶就是 Lapis 色阶本身（它本身就是一条蓝调灰阶），不另建灰阶。
2. **形体只来自 Stripe。** 附件 2 贡献几何、字重、数字排版、阴影气质与动效，**不贡献它的紫色**。
3. **克制优先于表现。** 一个区块里最多一个实心主按钮；阴影只做分层不做装饰；动效时长 ≤ 260ms。

---

## 1. 色彩系统 · Lapis 矿物色阶

### 1.1 色阶（附件 1 原文值，禁止重算）

| Token | Hex | OKLCH L | 角色 |
|---|---|---|---|
| `--lapis-50` | `#F1F4FD` | 97% | 页面画布（浅色）/ 主文字（深色） |
| `--lapis-100` | `#E2E8F9` | 93% | 分隔线 / 选中段填充 |
| `--lapis-200` | `#C6D2F1` | 86% | 卡片描边 / 强分隔线 |
| `--lapis-300` | `#A7B8E4` | 78% | 强调描边 / 深色次文字 |
| `--lapis-400` | `#8A9FD3` | 71% | **深色模式主色** |
| `--lapis-500` | `#6F84B9` | 62% | 悬停中间态 / 禁用文字 |
| `--lapis-600` | `#586B9F` | 53% | **浅色模式主色**（`--pigment-lapis-600`） |
| `--lapis-700` | `#485987` | 47% | 主色按下态 / 次要文字 |
| `--lapis-800` | `#35436A` | 39% | 深色描边 / 浅色三级文字 |
| `--lapis-900` | `#242F4D` | 31% | 深色卡片面 / 浅色次级标题 |
| `--lapis-950` | `#151D32` | 23% | 浅色正文 / 深色画布 |

锚点：`--lapis-600` = `oklch(53.5% 0.085 268°)`。

### 1.2 明暗配对（附件 1 规定的用法）

| 语义 | 浅色 | 深色 |
|---|---|---|
| 主色 / 焦点环 / 链接 | `--lapis-600` | `--lapis-400` |
| 主色按下 | `--lapis-700` | `--lapis-300` |
| 选中段填充 | `--lapis-100` | `--lapis-800` |
| 选中段文字 | `--lapis-700` | `--lapis-200` |

### 1.3 对比度（实测）

| 组合 | 比值 | 判定 |
|---|---|---|
| `--lapis-600` 文字 / 白纸 | 5.23:1 | AA ✅ |
| `--lapis-600` 文字 / `--lapis-50` 画布 | 4.75:1 | AA ✅（附件 1 标注 4.8:1） |
| `--lapis-700` 文字 / 白纸 | 6.88:1 | AA ✅ |
| `--lapis-700` 文字 / `--lapis-50` | 6.25:1 | AA ✅ |
| `--lapis-800` 文字 / `--lapis-50` | 8.83:1 | AAA ✅ |
| `--lapis-950` 文字 / 白纸 | 13.22:1 | AAA ✅ |
| 白字 / `--lapis-600` 底 | 5.23:1 | AA ✅ |
| `--lapis-400` 文字 / `--lapis-950` | 6.37:1 | AA ✅（附件 1 标注 7.2:1） |
| `--lapis-300` 文字 / `--lapis-950` | 8.47:1 | AAA ✅ |

**硬约束**：任何前景/背景组合实测比值必须 ≥ 4.5:1（正文）或 ≥ 3:1（≥18px 粗体 / 图标 / 描边）。新增颜色前先算 `contrast()`。

### 1.4 焦点环（附件 1 的 USE 条款，不可协商）

```css
/* 浅色 */
:focus-visible {
  outline: 2px solid var(--lapis-600);
  outline-offset: 2px;
}
/* 深色 */
[data-theme="dark"] :focus-visible {
  outline: 2px solid var(--lapis-400);
}
```

> **禁止**：任何 `box-shadow: 0 0 0 Npx rgba(...)` 形式的模糊光晕焦点环。
> 附件 1 明确点名 `#6A45FA` 那种柔光圈为反例。焦点环必须是**实线、有 2px 间隙、不发散**。

唯一例外：`outline` 会被圆角容器裁切时，改用 `box-shadow: 0 0 0 2px var(--panel), 0 0 0 4px var(--lapis-600)` —— 两段都是硬边，不是光晕。

### 1.5 语义 Token（映射到既有 CSS 变量名）

保留 v6 的全部变量名，只换值。这样几百处 `var(--accent)` 一行都不用改。

| 变量 | 浅色 | 深色 | 用途 |
|---|---|---|---|
| `--bg` | `#F1F4FD` | `#151D32` | 页面画布 |
| `--bg-warm` | `#FFFFFF` | `#101829` | 侧栏导轨 |
| `--panel` | `#FFFFFF` | `#242F4D` | 卡片 / 顶栏 / 浮层 |
| `--panel-2` | `#F1F4FD` | `#2B3859` | 内嵌面（标签、行内代码、表头） |
| `--panel-3` | `#E2E8F9` | `#35436A` | 悬停填充 |
| `--ink` | `#151D32` | `#F1F4FD` | 正文 |
| `--ink-2` | `#242F4D` | `#C6D2F1` | 次级标题 |
| `--ink-3` | `#485987` | `#A7B8E4` | 三级文字 |
| `--muted` | `#485987` | `#A7B8E4` | 说明文字 |
| `--muted-subtle` | `#6F84B9` | `#8A9FD3` | 占位符 / 禁用 |
| `--line` | `#E2E8F9` | `#35436A` | 常规分隔线 |
| `--line-strong` | `#C6D2F1` | `#485987` | 强分隔线 |
| `--line-accent` | `#A7B8E4` | `#6F84B9` | 悬停描边 |
| `--chip-line` | `#7A8CB8` | `#8496C2` | **chip / 标签描边专用**（2026-12-13 增）。`--line` 只有 1.11/1.19:1、`--line-strong` 1.38/1.69:1、`--line-accent` 1.80/3.13:1，对各自主题底色都够不到 WCAG 非文本 3:1，所以单开一档；本档实算 **3.05:1 浅 / 3.93:1 暗** |
| `--accent` | `#586B9F` | `#8A9FD3` | 品牌主色 |
| `--accent-dark` | `#485987` | `#A7B8E4` | 主色按下 |
| `--accent-bg` | `#F1F4FD` | `#2B3859` | 主色浅底 |
| `--accent-light` | `#E2E8F9` | `#35436A` | 主色浅底（强） |

#### 1.5.1 本轮落地下沉出的三组新 token

上表是 v6 原有的 17 行。把站点迁到 Lapis 时又长出三组，**都在 `css_builder.py` 的 `:root`
与 `[data-theme="dark"]` 两块里成对声明**，因此可以直接 `var()` 使用：

**焦点几何**（§1.4 那条不可协商条款的实现载体）

| 变量 | 值 | 用途 |
|---|---|---|
| `--focus-ring` | `var(--lapis-600)`，深色 `var(--lapis-400)` | 焦点环颜色，跟着主题走 |
| `--focus-w` | `2px` | 线宽。**不用 `box-shadow` 扩环** |
| `--focus-gap` | `2px` | 环与控件的间距（`outline-offset`） |

**阴影与遮罩**（附件 2 的「冷蓝投影」口径）

| 变量 | 浅色 | 深色 | 用途 |
|---|---|---|---|
| `--shadow-sm` / `--shadow` / `--shadow-lg` | 基色 `rgba(21,29,50,α)` | 基色 `rgba(8,12,22,α)` | 抬起态；静止卡片一律无阴影 |
| `--shadow-accent` | `0 6px 16px -4px rgba(88,107,159,.28)` | `… rgba(138,159,211,.24)` | 主按钮 hover（`.btn-primary`）。原「顶栏主 CTA」已随商务层删除 |
| `--scrim` | `rgba(21,29,50,.45)` | `rgba(6,10,20,.62)` | 模态遮罩。原先各处手写 `.45` 且**没有深色对应值** |
| `--amber-line` | `rgba(148,80,22,.2)` | `rgba(195,153,101,.3)` | 浅琥珀底上的描边 |
| `--grad-glow` | `transparent` | `transparent` | 保留 v6 变量名但**关掉渐晕**（附件 2：无发光装饰） |

**代码面 = 唯一被认可的「恒暗」调色板**

| 变量 | 值 | 说明 |
|---|---|---|
| `--code-bg` | `#151D32` | 两块主题里逐字节相同，**不翻转** |
| `--code-bar` / `--code-line` | `#242F4D` / `#35436A` | 同上 |
| `--code-ink` / `--code-badge` / `--code-meta` | `#E2E8F9` / `#C6D2F1` / `#A7B8E4` | 恒暗底上的文字：13.68:1 / 8.47:1 |

同理，**色阶原始变量 `--lapis-50…950` 在深色块里也不翻转**（翻转的只有语义 token）。
需要一块「两种主题下都保持深色」的面板时，用 `var(--code-bg)` 或 `--lapis-950` 配 `--code-ink` 系文字；
**不要**在这种底上用 `var(--muted)`——`#485987` on `#151D32` 只有 2.44:1。

#### 1.5.2 图谱与分类 token

| 变量 | 浅色值 | 用途 |
|---|---|---|
| `--edge-prerequisite` / `--edge-combinable` / `--edge-extension` / `--edge-neutral` | `#586B9F` / `#2D7D67` / `#845C8B` / `#C6D2F1` | 关系图谱三类边 + 兜底 |
| `--node-center` / `--node-neighbor` | `#586B9F` / `#485987` | 当前节点 / 邻居节点 |
| `--node-ring` / **`--node-ring-active`** | `#FFFFFF` / **`#151D32`**（本轮新增） | 节点描边。active 值必须随主题翻转，否则深色底上不可见 |
| `--domain-1 … --domain-12` | 见 §1.7 十二色循环 | 卡片、封面线条、图例的分类标识 |

#### 1.5.3 组件级调色板必须**别名**，不允许平行复制一套字面量

历史条款（示例文件已在 v8 删除）：`commercial_pages.py` 的 `.commercial-*` 区块原先自带一套只用字面量
写的浅色 palette，深色模式下整页不翻转。修法是**保留变量名、把值改成语义 token**，而不是另写一份深色镜像。
该区块与全部 `--commercial-*` 别名已随商务层删除，**当前代码里不再有 `--commercial-*`**；
本条作为规则保留：任何组件级调色板都必须别名到语义 token，不得平行复制字面量。
别名之后，凡是 solid-fill（背景给 token、文字写死 `#fff`）处必须补 `color: var(--panel)`，见 §8。

### 1.6 状态色（不参与品牌，仅表达语义）

| 变量 | 浅色 | 深色 |
|---|---|---|
| `--green` / `--green-bg` | `#2F6B4A` / `#EAF5EE` | `#7FB082` / `#1E341F` |
| `--amber` / `--amber-bg` | `#8F6326` / `#FDF4EA` | `#C39965` / `#3C2A11` |
| `--red` / `--red-bg` | `#A8323E` / `#FDEEEF` | `#D28C89` / `#422423` |

深一档变体用于**浅底上的文字与描边**（背景取 `--*-bg`，文字取 `--*-dark`），保证小字号在浅底上仍达标：

| 变量 | 浅色 | 深色 |
|---|---|---|
| `--green-dark` | `#1D4F37` | `#9CC79E` |
| `--amber-dark` | `#7A400F` | `#D8B385` |

红色没有 `-dark` 变体——`--red` 本身在浅底上已够深，再压一档会读成棕色。
也不要发出 `var(--red-dark)`：它从未定义过。

描边另有一档，**只在需要「浅底 + 可见边框」时用**：

| 变量 | 浅色 | 深色 | 说明 |
|---|---|---|---|
| `--amber-line` | `rgba(148,80,22,.2)` | `rgba(195,153,101,.3)` | 配 `--amber-bg` 的边框，已成对，可直接用 |
| —— | 无 `--green-line` | —— | 绿色没有对应档位。**用 `var(--line-strong)`**（`#C6D2F1` / `#485987`），它本身就是主题成对的强分隔线 |
| —— | 无 `--red-line` | —— | 同上，用 `var(--line-strong)`；只有需要区分状态时才补 `--amber-line` 那类色线 |

一条 **base → hover 的边框递进**要保留，且**方向只能是变强**：`.tag` 族静止态用 `var(--chip-line)`、hover 用 `var(--accent)`（4.27:1 浅 / 3.69:1 暗）。
原写法「静止 `--line` → hover `--line-strong`」在 chip 静止态升到 `--chip-line` 之后会**反向**——hover 反而掉到 1.23/1.41:1，等于悬停时描边消失（2026-12-13 实测并已改，`.wf-skill-chip` / `.agent-skill-chip` / `.bz-chip` 早就是 hover 转 `--accent`，现在全族统一）。
判断档位是否成立要看**对底色的实际对比**，不能只看令牌名字里谁「更强」。

状态色**禁止**用于装饰。徽章语义必须能被读成「通过 / 待办 / 阻断」。

### 1.7 分类色（手册封面 / 工作流 / 方法域 / 主题）

> 标题原先写「37 个手册封面 / 工作流 / **Agent 分类**」。Agent 分类色实测**没有任何消费者**（`_CAT_COLORS` / `.cat-*` 全被 `!important` 覆盖），本轮已连同死管道一起删除，不再列入本节适用范围。

从 `--lapis-600` 的真实锚点 `oklch(53.5% 0.085 268°)` 旋转色相派生，**L 与 C 完全一致**，因此整组天然同族、同亮度、同样克制。

| 名 | Hue | 浅色 | 对白纸 | 深色 | 对 950 |
|---|---|---|---|---|---|
| lapis | 268° | `#586B9F` | 5.23 | `#8BA0D7` | 6.47 |
| azure | 236° | `#357598` | 5.06 | `#6BAAD0` | 6.61 |
| cyan | 200° | `#187C81` | 4.95 | `#59B2B6` | 6.75 |
| teal | 172° | `#2D7D67` | 4.95 | `#66B39B` | 6.77 |
| green | 146° | `#4B7A4F` | 5.00 | `#7FB082` | 6.73 |
| lime | 118° | `#697437` | 5.06 | `#9CA96B` | 6.62 |
| amber | 72° | `#8C6530` | 5.22 | `#C39965` | 6.43 |
| orange | 46° | `#965D41` | 5.33 | `#CE9174` | 6.32 |
| crimson | 22° | `#995857` | 5.40 | `#D28C89` | 6.26 |
| rose | 350° | `#925874` | 5.43 | `#CB8CA9` | 6.27 |
| magenta | 322° | `#845C8B` | 5.41 | `#BB90C1` | 6.28 |
| violet | 298° | `#736298` | 5.34 | `#A896D0` | 6.33 |

**全部 12 色在白底 ≥ 4.95:1、在深色画布 ≥ 6.26:1**，无需为分类色单独做对比度豁免。

配套浅底/描边（用于徽章、色片）：

| 名 | 浅底 / 描边 | 深底 / 描边 |
|---|---|---|
| lapis | `#E5F0FF` / `#BFD0FC` | `#242D46` / `#364367` |
| azure | `#D9F5FF` / `#A9D8F6` | `#133142` / `#1E4A63` |
| cyan | `#D3F9FA` / `#9FDEE1` | `#073537` / `#074F52` |
| teal | `#D7F9ED` / `#A7DFCC` | `#10352B` / `#175041` |
| green | `#E1F8E1` / `#B7DDB8` | `#1E341F` / `#2D4E30` |
| lime | `#EDF4D8` / `#CDD7A8` | `#2C3114` / `#424A1F` |
| amber | `#FFEDD5` / `#ECCBA3` | `#3C2A11` / `#5A3F1A` |
| orange | `#FFE9DB` / `#F6C5AE` | `#412619` / `#613A27` |
| crimson | `#FFE7E5` / `#F8C1BE` | `#422423` / `#633635` |
| rose | `#FFE6F4` / `#F3C0D7` | `#3F2431` / `#5F364A` |
| magenta | `#FDE8FF` / `#E5C4EA` | `#39263C` / `#553959` |
| violet | `#F3EBFF` / `#D6C9F6` | `#312942` / `#493D63` |

**规则**：分类色只用于**标识**（封面线条、分类圆点、图例），不用于大面积填充，不用于按钮。相邻两个分类在同屏出现时，色相差必须 ≥ 30°。

#### 1.7.1 分配机制

`site_config.py` 不再手写分类色，而是由 `_apply_category_ramp()` 按**位置取模**统一灌入：

```python
cfg[key]["color"] = CATEGORY_RAMP[i % CATEGORY_N]   # 12
cfg[key]["bg"]    = CATEGORY_TINTS[i % CATEGORY_N]  # 与主色同索引，必须成对置换
```

调用面四次：`PB_CARD_CONFIG`（按 `num` 排序）、`WF_CARD_CONFIG`、`DOMAIN_CARD_CONFIG`（按 `num`）、`TOPIC_CARD_COLORS`；`_WF_DEFAULT_COLORS` 直接被替换为 `list(CATEGORY_RAMP)`。

> ⚠ `site_config.py:293` 那行 `_WF_DEFAULT_COLORS = ["#555", "#0369a1", ...]` 是**死赋值**——`:445` 无条件覆盖它。`WF_CARD_CONFIG` / `TOPIC_CARD_COLORS` 尾部同样保留着一批 pre-ramp 的 Tailwind 字面量（`#b45309`、`#15803d`、`#0891b2` …），全部就地覆盖。**读代码时别看声明区，要看 `_apply_category_ramp` 之后的值。**

#### 1.7.2 两套顺序并存，引用槽位前必须核对

- **CSS 槽位顺序**（= `--domain-1..12`，`css_builder.py:164-175` 浅色 / `:265-276` 深色 = `CATEGORY_RAMP`）是**刻意交错**的：`lapis, amber, azure, orange, cyan, crimson, teal, rose, lime, magenta, green, violet`。
- **本节表格顺序**是**色相轮转**：`lapis → azure → cyan → teal → green → lime → amber → orange → crimson → rose → magenta → violet`。

因此 `--domain-5` 是 **cyan**、`--domain-11` 是 **green**、`--domain-12` 是 **violet**，与表格第 5/11/12 行不是一回事。任何正文里写「`var(--domain-N)`」的地方都要按 **CSS 声明顺序**核对，不能按本节表格。

> 本节表格的 `Hue` 列是 **oklch 色相角**（由 `oklch(53.5% 0.085 268°)` 旋转得到）。sRGB 直接算出的角度不同（lapis 在 sRGB 是 223.94°）。**凡声明「色相差 ≥ 30°」必须写明在哪个色彩空间测量**——两个空间给出相同的圆周**次序**，但给出不同的**数值**。

#### 1.7.3 实测分离度与可行性

当前槽位顺序下，同屏位置距离 $d$ 的最小色相差（min over 所有距离为 $d$ 的色对）：

| 距离档 | sRGB 最小 | okLCH 最小 | 联合判定（≥30° 两空间都要过） |
|---|---|---|---|
| 1 | 99.79°（rose↔lime） | 127.88° | ✓ |
| 2 | 14.80°（amber↔orange） | 23.46°（magenta↔violet） | ✗ — 联合口径下 9 对不合格，仅 teal↔lime 双过（92.68/53.80） |
| 3 | 69.91° | 96.57° | ✓ |
| 4 | 33.66° | 25.39°（teal↔green） | ✗ |
| 5 | 51.05° | 71.31° | ✓ |
| 6 | 57.75° | 53.92° | ✓ |

病根在色相轮上的**邻居**：12 色等距排布，相邻边的缺口为

```
crimson 21.28 →(25.26) orange 46.54 →(25.95) amber 72.49 →(45.36) lime 117.85
→(28.41) green 146.26 →(25.39) teal 171.65 →(28.53) cyan 200.18 →(35.23) azure 235.41
→(32.74) lapis 268.15 →(29.80) violet 297.95 →(23.46) magenta 321.41 →(28.56) rose 349.97
→(31.31) crimson
```

12 条边里只有 **4 条 ≥ 30°**（amber-lime 45.36 / cyan-azure 35.23 / azure-lapis 32.74 / rose-crimson 31.31）。所以「≥30°」这条规则**不是色板问题，是排列问题**：它约束的是「色相邻居被放到相距几个位置」。

穷举 + 成对交换爬山，**同时**优化 min(sRGB, okLCH) 的最佳最坏值：

| 需要保证的距离档 | 可达最好最坏值 | 结论 |
|---|---|---|
| 1–2 | 76.11° | 宽裕 |
| 1–3 | 52.02° | 宽裕 |
| **1–4** | **37.71°** | **≥30°，可达** |
| 1–5 | 28.56° | **不可能** ≥30° |
| 1–6 | 25.39° | 不可能 |

1–4 的最优解**不唯一**（多个排列并列 37.71°），代表解之一：

```
lapis, amber, cyan, green, rose, violet, orange, azure, lime, teal, magenta, crimson
```

另有一条结构性上限：12 个顶点上长度 ≥6 的边只构成一个完美匹配（0↔6, 1↔7, …, 5↔11），不是哈密顿回路，因此**不可能**把 8 条 <30° 的色相邻居边全部推到距离 ≥6。

#### 1.7.4 距离档到底可达几档——按实测布局而非直觉

`auto-fill` 网格在 C 列布局下，位置距离 1…C−1 出现在同一行内、距离 C 出现在上下相邻行，所以**列数决定可达的距离档上界**。实测（不是估算）：

| 网格 | `minmax / gap` | 定义处 | 1144px 下列数 |
|---|---|---|---|
| `.cards, .biz-grid, .ds-grid` | 290px / 16px | `css_builder.py:705` | 3 |
| `.grid` | 220px / 12px | `:712` | 4 |
| `.agent-grid` | 320px / 16px | `:1460` | 3 |
| `.gallery-grid` | 240px / 16px | `:1581` | 4 |
| `.bz-grid` | 270px / 14px | `:2168` | 4 |

可用宽度 1144px 的来源，逐条都是文件里读到的：

- `css_builder.py:304` `*, *::before, *::after { box-sizing: border-box; }` —— **`max-width` 含 padding**。
- `:586-589` `.content { padding: 36px 48px 64px; max-width: 1240px; }` → 1240 − 2×48 = **1144px**。
- `:88` `--sidebar-w: 220px`，`:486-490` `.layout { grid-template-columns: var(--sidebar-w) minmax(0, 1fr); }` —— 侧栏占第一轨，只会让第二轨更**窄**，永远不会把内容拓宽超过 1240px 上限。
- 全文件只有两个 ≥1000px 的元素 `max-width`：`:588` 1240px（`.content`）与 `:1741` 1120px（`.wb` 工作台首页容器，**比 `.content` 更窄**，不构成例外）。其余 `max-width` 都小于 1000px（`.cmdk` 620px、`.skill-main-col` 74ch、若干 `ch`/`px` 阅读行宽）或是媒体查询条件。**商务层删除前这里还有三个 1400px / 1280px 的 `.commercial-*` 固定列包裹，现已随文件删除**（见 §9 v8）。
- 响应式：≤1024px `.content` padding 降到 `24px 28px`、`.layout` 200px 1fr；≤900px 降到 `20px 16px`、`.layout` 单列——**列数只减不增**。
- `:2317-2321` `@media print { .content { padding: 0 !important; max-width: 100% !important; } }` 是**打印专用**（按纸张宽度排版，且侧栏/命令面板被隐藏），不构成屏幕上的例外。

**因此屏幕上最多 4 列 → 实际可达距离档只有 1–4**，而 §1.7.3 证明 1–4 的联合最优 **37.71° ≥ 30°**。

边界敏感性要记一句：`.grid` 放 5 列只需 1148px，比当前 1144px 只宽 4px。**任何一处加宽 padding 或 max-width 都会把它顶到 5 列**，届时距离档 5 也进入可达集合（当前顺序在 5 档本身是干净的 51.05/71.31，但 1–5 的联合上限只有 28.56°，换任何排列都保不住）。

#### 1.7.5 本轮裁定与遗留

**裁定：保留现有交错顺序，把「≥30°」这条规则收窄为「距离档 1 保证，档 2/4 不保证」**，并把 §1.7.3 的代表解作为**待授权的候选**记在这里。

收窄后的准确表述：

> 分类色按渲染顺序取模分配，同屏**紧邻**（距离档 1）的两个分类色相差 ≥ 99.79°（sRGB）/ 127.88°（okLCH），必然可区分。**距离档 2 与 4 不满足 ≥30°**——这是 12 色等亮度色轮上只有 4 条边 ≥30° 的带宽上限决定的，不是本次排布的疏漏。

换成 §1.7.3 的代表解可以覆盖全部可达档（1–4，最坏 37.71°），但代价是**纯位置置换**、零逻辑改动，却会改变**身份识别**：色板槽位是**按渲染顺序取模**分配的，重排 `CATEGORY_RAMP` 会让每一张手册 / 工作流 / 方法域 / 主题卡片换色。当前仍按槽位取色的消费者（商务层删除后实测，行号以本轮 `css_builder.py` 80,464 字节版本为准）：

| 消费者 | 取色方式 |
|---|---|
| `site_config.py:436-452` `_apply_category_ramp()` | 对 `PB_CARD_CONFIG`（按 `num` 排序）、`WF_CARD_CONFIG`（按 dict 序）、`DOMAIN_CARD_CONFIG`（按 `num` 排序）、`TOPIC_CARD_COLORS` 逐条写 `CATEGORY_RAMP[i % 12]` / `CATEGORY_TINTS[i % 12]`，**导入即生效** |
| `site_config.py:426-433` `ramp_var()` | 把色板字面量反查成 `var(--domain-N)`，供宿主页 inline style 使用（data-URI SVG 是独立文档，解析不到自定义属性，必须留字面量） |
| `interactive_pages.py:129-134` `assignDomainColors()` | 图谱页按**卡片数降序**（同数按名）mod-12 分配 `var(--domain-N)`——注释明确写了「按渲染位置而非域键取槽，否则计数降序会把相差 <30° 的色相排到相邻」 |
| `graph_js_builder.py:163-165` | 12 个 `var(--domain-N)` 组成的调色数组 |
| `catalog_pages.py:727` | 工作台首页域列表 `style="--domain-color:{r['color']}"`；色值由 `build_playbook.py:394-399` 的 `ramp_var(DOMAIN_CARD_CONFIG[域]["color"])` 给出 |

另外 `site_config.py:412` 的注释本身就写着「**勿按色相重排此表**」。这属于产品可见的身份重分配，**需要用户明确授权**，本轮不做。

顺带记录一条被测量推翻的旧顾虑：**重排不会带来对比度风险**。这套色板是等亮度等彩度（实测 oklch L 53.37–53.61%、C 0.0841–0.0862），12 个浅色值在白底一律 4.95–5.43:1、在恒暗面板 `#151D32` 上一律 3.09–3.38:1，深色值在 `#151D32` 上 6.26–6.77:1。**任何置换都同时保住 §8 的 4.5:1 文本线与 3:1 描边线**，所以重排的决策依据只有「色相分离」与「身份稳定性」两项，与可达性无关。

> **⚠ 2026-12-13 实测更正（本条不改写上面的裁定，只撤回其中一处前提）**
>
> 上面那句「代价是**纯位置置换**、零逻辑改动」中，**「零逻辑改动」不成立**，本轮取证如下（完整数据见
> [`docs/adr/ADR-2026-12-13-category-ramp-resort-proposal.md`](file:///Users/pray/project/paper_to_skills/docs/adr/ADR-2026-12-13-category-ramp-resort-proposal.md)）：
>
> 1. **色板有三份互不派生的字面副本**：`site_config.py:412-415` 的 `CATEGORY_RAMP`（Python 真值）、
>    `css_builder.py:164-175` 的 `--domain-1…12` **浅色块**（逐条手抄，脚本比对当前逐项相等，但**不是生成的**）、
>    `css_builder.py:265-276` 的**暗色块**（**唯一出处，`site_config` 里没有对应表**）。
> 2. **没有任何门禁守住这个同步**：`lint_design_tokens.py` 全文对 `domain` / `RAMP` 零引用，只判「未登记裸色」。
>    只改 Python 侧而忘改 CSS → 构建、token lint、链接门禁、424 条合同测试**全绿静默上线**。
> 3. **影响面量化**：代表解下 **126 个实体-颜色绑定有 93 个换色（74%）**，只有 `i % 12 ∈ {0,1,8}`（槽位 1/2/9）保持不变。
>    分桶 PB 27/37、WF 24/32、DOMAIN 18/25、TOPIC 24/32。
> 4. **另有一条不经过 `_apply_category_ramp()` 的旁路**：`config/playbooks_data.py:324/350/371` 直接写
>    `var(--domain-3)` / `var(--domain-12)` / `var(--domain-7)`——绑的是**槽位**不是**色**，重排后静默指向别的颜色。
>
> **因此裁定需要拆成两个独立决定**（原裁定把两者当一个，是「零逻辑改动」这句话造成的）：
>
> - **Ticket A（不受本轮授权限制、无视觉风险，建议先做）**：把三份副本收敛成单真值 + 加同步合同测试。
>   纯内部重构，验收线是重建后 `playbook/assets/style.css` **逐字节不变**。它修的是今天真实存在的那个风险——
>   **没人守着的色板副本**——而不是色距本身。
> - **Ticket B（重排本身，仍需用户明确授权，且必须排在 A 之后并单独一批发布）**：原裁定「本轮不做」继续有效。
>
> 附带结论：§1.7.4 的 4px 列数边界（1144 → 1148 即变 5 列、1–5 档联合上限 28.56° < 30°）**不因重排而解除**，
> 重排收益绑定在当前列数上，建议同步加一条列数守卫。


---

## 2. 排版 · Stripe 金融级

### 2.1 字体栈

```css
--font-display: "Sohne", "Inter", "PingFang SC", "HarmonyOS Sans SC",
                "Noto Sans SC", -apple-system, BlinkMacSystemFont, sans-serif;
--font:         "Inter", "PingFang SC", "HarmonyOS Sans SC", "Hiragino Sans GB",
                "Noto Sans SC", -apple-system, BlinkMacSystemFont, sans-serif;
--font-num:     "JetBrains Mono", "SF Mono", ui-monospace, monospace;
```

v6 的衬线展示字体（Source Han Serif）**退役**。附件 2 的核心字体特征是「Sohne 300 细字重」——细字重无衬线是这套气质的来源；衬线 + 700 字重与之互斥。

### 2.2 字重（附件 2「必须」条款）

| 层级 | 字重 | 说明 |
|---|---|---|
| 展示标题（`h1` / `.skill-main-title` / hero） | **300** | 附件 2 硬性要求 |
| `h2` / 区块标题 | 400 | |
| `h3` / 卡片标题 | 500 | |
| 正文 | 400 | |
| 强调 / 按钮文字 | 500 | |
| 标签 / 徽章 | 600（`letter-spacing: .04em`） | |

**中文注意**：300 字重只用于 ≥ 24px 的中文标题。低于 24px 的中文用 400，否则笔画会断。

### 2.3 字号与行高

| Token | 值 | 行高 | 字距 |
|---|---|---|---|
| `--text-5xl` | 46px | 1.12 | −0.025em |
| `--text-4xl` | 38px | 1.15 | −0.02em |
| `--text-3xl` | 30px | 1.2 | −0.015em |
| `--text-2xl` | 24px | 1.25 | −0.01em |
| `--text-xl` | 20px | 1.35 | −0.005em |
| `--text-lg` | 17px | 1.5 | 0 |
| `--text-md` | 15px | 1.6 | 0 |
| `--text-base` | 14px | 1.65 | 0 |
| `--text-sm` | 13px | 1.6 | 0 |
| `--text-xs` | 12px | 1.5 | 0.01em |

负字距只加在 ≥ 20px 的标题上；正文一律 0。

### 2.4 数字（附件 2「必须」条款）

```css
.num, .roi-value, .sc-roi, .metric-value, .topbar-stat,
table td, table th, .code-meta, .badge, .stat {
  font-variant-numeric: tabular-nums lining-nums;
  font-feature-settings: "tnum" 1, "lnum" 1, "cv11" 1;
}
```

**所有**出现数字的地方都要开 tabular：ROI、指标、表格、代码行数、计数徽章、统计条。理由：等宽数字让纵向对齐成立，这是「金融级」观感的全部来源。

---

## 3. 形体参数

### 3.1 间距（8px 栅格）

`--sp-1: 4px` · `--sp-2: 8px` · `--sp-3: 12px` · `--sp-4: 16px` · `--sp-5: 20px` · `--sp-6: 24px` · `--sp-8: 32px` · `--sp-10: 40px` · `--sp-12: 48px` · `--sp-16: 64px`

### 3.2 圆角（附件 2：圆角按钮 12px）

| Token | 值 | 用途 |
|---|---|---|
| `--r-xs` | 4px | 行内代码、kbd |
| `--r-sm` | 6px | 徽章、标签 |
| `--r-md` | 8px | 输入框、小卡片 |
| `--r-lg` | 12px | **卡片、按钮（附件 2 指定 12px）** |
| `--r-xl` | 16px | 大面板、命令面板 |
| `--r-pill` | 999px | **主按钮胶囊（附件 2「主按钮全面胶囊」）** |

v6 的 `--r-md: 6px` / `--r-lg: 10px` 偏小，与 Stripe 的 12px 形体不符，全线上调。

### 3.3 阴影（附件 2「避坑」条款：只用极轻蓝调）

全部以 Lapis 950 `#151D32` 为基色，**不用纯黑、不用暖色**。

```css
--shadow-xs:  0 1px 2px rgba(21, 29, 50, 0.05);
--shadow-sm:  0 2px 5px -1px rgba(21, 29, 50, 0.07), 0 1px 2px rgba(21, 29, 50, 0.04);
--shadow-md:  0 6px 16px -4px rgba(21, 29, 50, 0.10), 0 2px 6px -1px rgba(21, 29, 50, 0.05);
--shadow-lg:  0 14px 30px -8px rgba(21, 29, 50, 0.14), 0 4px 10px -2px rgba(21, 29, 50, 0.06);
--shadow-xl:  0 24px 48px -12px rgba(21, 29, 50, 0.18);
--shadow-accent: 0 6px 16px -4px rgba(88, 107, 159, 0.28);
```

**默认态零阴影**：卡片静止时只有 `1px solid var(--line)`，无 box-shadow。阴影只在悬停 / 浮层 / 拖拽时出现。

**深色模式的阴影例外（唯一允许偏离本节基色处）**：`[data-theme="dark"]` 下六个阴影 token 改用 `#080C16`
（= lapis-950 `#151D32` 逐通道压暗约 0.38×，同一蓝色色相族），alpha 提到 0.24–0.60。
原因是深色画布本身就是 `#151D32`，用同色阴影等于没有阴影；仍**不是纯黑**，§5.3「不使用 `#000`」与
§5.4「深色不用纯黑」两条继续成立。深色下的 `--shadow-accent` 用 `rgba(138, 159, 211, α)`（lapis-400），
不是加深而是提亮。浮层遮罩同理：浅色 `rgba(21, 29, 50, .42)`，深色 `rgba(8, 12, 22, .62)`。
新增阴影一律照此双轨写，**不得只写浅色一份**让深色回落到暖色或纯黑。

### 3.4 描边

`1px` 是唯一的描边宽度。禁止 `2px` 描边（焦点环例外，焦点环走 `outline`）。

---

## 4. 组件规范

### 4.1 按钮

| 类型 | 底 | 字 | 描边 | 圆角 |
|---|---|---|---|---|
| 主按钮 `.btn-primary` | `--accent` | `#FFFFFF` | 无 | `--r-pill` |
| 次按钮 `.btn-secondary` | `--panel` | `--ink-2` | `1px var(--line-strong)` | `--r-lg` (12px) |
| 文字按钮 `.btn-ghost` | 透明 | `--accent` | 无 | `--r-lg` |
| 危险按钮 `.btn-danger` | `--red` | `#FFFFFF` | 无 | `--r-lg` |

- 高度：`--btn-h: 36px`（sm 30px / lg 44px）；左右内边距 = 高度 × 0.5。
- 悬停：主按钮底色 → `--accent-dark`，`box-shadow: var(--shadow-accent)`，不上移。
- 按下：`transform: scale(0.975)`，`--accent-dark`。
- **每个区块最多一个实心主按钮**（附件 2「避坑」条款）。同一屏出现第二个主按钮时降级为次按钮。
- 图标与文字间距固定 `8px`，图标 `16px`，线宽 `1.6`。

### 4.2 卡片

```css
.skill-card, .biz-card, .ds-card, .metric-card, .domain-card {
  background: var(--panel);
  border: 1px solid var(--line);
  border-radius: var(--r-lg);          /* 12px */
  padding: var(--sp-5);                /* 20px */
  box-shadow: none;                    /* 静止态零阴影 */
  transition: transform var(--t-card), box-shadow var(--t-card), border-color var(--t-card);
}
.skill-card:hover {
  transform: translateY(-2px);
  border-color: var(--line-accent);
  box-shadow: var(--shadow-md);
}
```

- 卡片内**不再套卡片**。内嵌内容用分隔线或 `--panel-2` 平铺，不用第二层边框。
- 卡片标题 `--text-md` / 500；描述 `--text-sm` / `--muted`，最多 3 行。
- 卡片底部元信息行用 `--text-xs` + tabular 数字。

### 4.3 输入框 / 搜索

- 高度 36px，圆角 `--r-md` (8px)，底 `--panel`，描边 `1px var(--line-strong)`。
- 聚焦：`outline: 2px solid var(--accent); outline-offset: 2px;`（**不是** box-shadow 光晕）。
- 占位符 `--muted-subtle`。
- 左侧图标 16px，颜色 `--muted`，与文字间距 8px。

### 4.4 命令面板（⌘K）— 已落地实现

> 本节记的是**站点当前实际行为**（`builders/interactive_pages.py::build_cmdk_js` + `css_builder` 的 `.cmdk-*`）。
> 此前这里写的是规格草案，其中 `/` 键触发、「最近访问」首屏、每行右侧 ROI 数字**均未实现**，
> 且面板 markup 长期没有任何控制器绑定（触发器与 ⌘K 都是死键）。死键已于本轮补上，未实现项照旧标注。

触发：`⌘K` / `Ctrl+K` 切换、点击顶栏搜索触发器、点击首页搜索按钮（`[data-open-cmdk]`）。**未实现**：`/` 键。

| 项 | 规格（实测） |
|---|---|
| 位置 | `top: 11vh`，水平居中，宽 `min(680px, 100vw - 32px)`；关闭态 `translate(-50%, -8px) scale(.985)`，打开态 `scale(1)` |
| 底 | `var(--panel)` + `1px var(--line-strong)` + `--r-xl` + `--shadow-xl` |
| 遮罩 | `rgba(21, 29, 50, .42)` + `blur(3px)`，深色 `rgba(8, 12, 22, .62)`；点击关闭 |
| 输入行 | 高 52px，字号 15px，无描边；面板 `overflow: hidden` 会裁掉外扩焦点环，故环画在整行上（`outline-offset` 取负 `--focus-gap`） |
| 语料 | `PLAYBOOK_DATA.skills`（1,660）+ `PLAYBOOK_DATA.biz_nodes`（59）+ 14 条常用入口 + 1 条命令（切换深浅色主题） |
| 分组 | `常用入口` / `命令` / `技能` / `业务节点`；组标题 `--text-xs` / `--w-label` / `letter-spacing: .06em` / `--muted-subtle` |
| 排序 | 命中字段加权：入口与命令标题 100，卡标题 64，ID 32，标签/主题 16，域 8，正文 4，摘要 2；词首命中 +1；同分按标题。先按分数取前 30，再按组聚合，因此组标题**不会重复出现** |
| 结果行 | 两栏 grid：标题在左（可省略号截断），所属域 · 难度右对齐（`--font-num` + tabular）；`padding: 9px 18px`，圆角 `--r-md` |
| 命中说明 | 命中标题以外的字段时，追加一行 `.cmdk-item-hit`：从命中位置前 14 字符起取 88 字符窗口，前后补省略号，命中处 `<mark>` |
| 命中高亮 | `<mark>`：亮色底 `--lapis-100` / 字 `--lapis-950`，深色底 `--lapis-700` / 字 `--lapis-50` |
| 选中态 | 悬停与键盘选中同一套：底 `--panel-3` + 左侧 2px `--accent`（实现为 `box-shadow: inset`）；`aria-selected` 与输入框 `aria-activedescendant` 同步指向 `#cmdk-opt-<i>` |
| 键盘 | `↑` `↓` 循环移动、`Enter` 打开、`Esc` 关闭、`⌘K` 切换、`Tab` 不逃逸（焦点留在输入框，避免掉进面板后面的页面） |
| 底部提示条 | `↑↓ 移动 · ↵ 打开 · Esc 关闭`，`--text-xs` / `--muted` |
| 空态 | 未输入时列出全部入口与命令，并给出一行动态提示（语料规模由 `PLAYBOOK_DATA` 现算，不写死数字）；无命中时「没有匹配的入口、技能或业务节点。」 |

**证据契约的归属（纠正旧表述）**：证据声明契约挂在**旧检索覆盖层**与页面正文的证据声明块上，
⌘K 面板的结果行**不携带** `data-evidence-contract`。两者不可互相顶替：

- 图谱页 `graph/overview.html` 的顶栏 `#global-search` + `#search-results` 覆盖层仍由 `build_search_js()` 驱动，
  每条结果带 `data-evidence-contract="paper2skills.statement.v1"`、`data-statement-id`、`data-evidence-surface="search-preview"`、
  `data-evidence-status="awaiting_enterprise_validation"` 与「标注计数 · 非效果证明」。
- 其余页面已**不再渲染**这两个元素（原来是隐藏的死 markup），脚本以
  `if (!input || !box || !window.PLAYBOOK_DATA) return;` 自行退出；`assets/search.js` 仍同时发布两段控制器。
- `rootPrefix()` 必须继续从本页 `link[rel="stylesheet"]` 的 href 反推根路径（历史上写死目录清单导致
  `/business/` 页跳到 `business/business/XX.html` 404）；所有插入 DOM 的文本必须过 `esc()`。

**回归守卫**：`paper2skills-skills/playbook-generator/tests/test_cmdk_palette_contract.py`
断言「控制器查找的每个元素 id 都在 shell markup 里存在」「控制器随 `build_search_asset()` 一起发布」
「旧覆盖层在缺少元素时失败关闭」——这三条正是死键缺陷的类别。

### 4.5 顶栏

- 高 `--topbar-height: 56px`，`position: sticky; top: 0; z-index: 200`，`padding: 0 24px 0 0`。
- 底 `color-mix(in srgb, var(--panel) 94%, transparent)` + `backdrop-filter: blur(12px) saturate(1.2)`（含 `-webkit-` 前缀），下描边 `1px var(--line)`。
- 左侧：汉堡按钮（默认 `display: none`，≤900px 才 `inline-flex`）+ 品牌链接 `.brand`（宽 `--sidebar-w`、右描边 `1px var(--line)`、`padding: 0 20px`），内含品牌标（26px 方块，`--r-sm`，`--accent` 底 / `--panel` 字，13px display 字体）+ 品牌名 `paper2skills` 与 `.brand-tag` 后缀「Playbook」。
- 右侧（`.topbar-right`，`margin-left: auto`，`gap: 12px`）三件：**搜索触发器 + 主题切换按钮 + 身份控件**。
  - 搜索触发器：外观是输入框、实际是按钮。`width: min(260px, 24vw)`、高 34px、`padding: 0 12px 0 32px`（左侧 32px 留给图标位），`--r-md` + `1px solid var(--line-strong)`，`--panel` 底 / `--ink` 字 / 13px，hover 描边转 `--accent`，尾部 `⌘K` kbd 提示。
    **≤680px 收成 44×44 纯图标**：`width: 44px; min-height: 44px; padding: 0; background-position: center`，`.search-trigger span` 与 `.kbd` 一并 `display: none`，可访问名由按钮 `aria-label="打开搜索面板（⌘K）"` 承载。原因是 `24vw` 在 390 宽下只有 93.6px，塞 17 字标签必折 3 行并把顶栏撑到横溢 12px（实测 `scrollWidth 402`）。**`min-height` 走视口而非 `(pointer: coarse)`**——桌面 headless 不匹配 coarse，只有视口口径才能让「≥44px」这条验收在可测环境里成立。
  - 主题切换按钮：32px 圆形（`--r-pill`），`1px solid var(--line)`、透明底、`--ink-2` 字，内部 svg 16px，hover 底 `--panel-3` / 字 `--ink` / 描边 `--line-strong`；图标随主题切换（太阳 / 月亮），`aria-label` 说明当前动作。
  - **原「主 CTA 胶囊」已随商务层删除**：`.topbar-cta` 规则块、它在 `:focus-visible` 清单里的项、≤680px 的隐藏项与 reduced-motion 项一并移除；`.topbar-stat` 统计条同批删除（顶栏不再有数字块）。

### 4.6 侧栏

- 宽 `--sidebar-w: 220px`，`position: sticky`，底 `--bg-warm`。
- 分组标题 `--text-xs` / 600 / `letter-spacing: .08em` / `--muted`，上下 `16px` 间距。
- 链接：高 34px，圆角 `--r-md`，内边距 `8px 10px`，字 `--text-base` / `--ink-2`。
- 悬停：底 `--panel-3`，字 `--ink`。
- 激活：底 `--accent-bg`，字 `--accent-dark`，字重 500，左侧 `2px solid var(--accent)` 指示条。
- 移动端（≤900px）：`.sidebar` 转 `position: fixed` 抽屉——`display: none`，`.sidebar.open` 才 `display: flex; flex-direction: column`；宽 **240px**（固定值，不是视口比例）、`top: var(--topbar-height)`、`height: calc(100vh - var(--topbar-height))`、`z-index: 195`、`box-shadow: var(--shadow-lg)`。遮罩 `#mobile-overlay` / `.mobile-nav-overlay`：`position: fixed; inset: 0`、底 `var(--scrim)` + `blur(2px)`、`z-index: 190`，`.show` 才 `display: block`。汉堡按钮三线在 `.open` 态合成 ×（上下各平移 6.5px 旋转 ±45°，中间线 `opacity: 0`）。

### 4.7 表格（金融级）

- 表头：`--panel-2` 底，`--text-xs` / 600 / 大写 / `letter-spacing: .06em` / `--muted`，`position: sticky; top: 0`。
- 单元格：`--text-base`，数字列右对齐 + tabular，`padding: 10px 14px`。
- 行分隔：`1px var(--line)`；行悬停底 `--panel-2`。
- 首列固定（宽表时）；斑马纹**不用**，靠分隔线。
- 表头排序按钮与列对齐，排序箭头用 `currentColor`。

### 4.8 代码块

- 容器：`1px solid var(--lapis-800)`，底 `--lapis-950`，圆角 `--r-lg`。
- 头部条：底 `--lapis-900`，下描边 `1px var(--lapis-800)`，高 36px。
- 语言徽章：`--lapis-200` 字，`--text-xs` / 600 / `letter-spacing: .06em`。
- 元信息（行数 / 状态）：`--lapis-300`，tabular。
- 正文：`--lapis-100` 字，`--font-num`，`13px`，行高 1.6，`tab-size: 4`。
- 复制按钮：默认 `--lapis-300` 字，悬停底 `--lapis-800`；成功后 1.6s 内显示「已复制 ✓」并转 `--green`。
- 复制失败必须显式提示「无可复制代码」，**不许静默报成功**（历史缺陷：按钮取错节点，复制到空串却显示已复制）。
- **滚动面必须自我公告**（2026-12-13 补）。`.code-preview` 被 `max-height: 440px` 卡住、长行又超出宽度（实测 `scrollWidth 992 > clientWidth 620`），此前**没有任何提示**，读者不知道下面还有上万像素。改法是给可见滚动条（`scrollbar-color` + `::-webkit-scrollbar{track,thumb,thumb:hover}`），**不改布局宽度**——那 620px 来自 `.skill-main-col { max-width: 74ch }` 的正文可读宽度，右侧 340px 是装着 ROI/雷达的 `.relation-panel`，不是空白（原审计「约 600px 空白」把右栏算成浪费，已更正）。
- 元信息措辞要跟得上窗口：截断时写「N / M 行 · 已截断，复制不等于完整代码」；未截断但受 440px 窗口限制时写「N 行 · 完整收录，窗口内滚动查看」。**「完整显示」这句话在 440px 窗口下不成立**（页内 578 行 / `scrollHeight 12,897`，视口内只见约 14 行），已从渲染器移除并由合同测试钉住。

### 4.9 徽章 / 标签

- 高 22px，圆角 `--r-sm` (6px)，内边距 `0 8px`，`--text-xs` / 600 / `letter-spacing: .03em`。
- 分类标签：分类色浅底 + 分类色文字（见 §1.7 配套表）。
- 状态标签：`--green-bg`/`--green` 等语义配对，**必须**带状态词。
- 计数徽章：`--panel-2` 底 + `--ink-2` 字 + tabular。
- 缺口徽章 `.gap-badge`：保留既有语义「待建 Skill · 已登记缺口」。

### 4.10 证据声明（既有契约，不可降级）

`.evidence-statement` 系列样式必须满足：正文 ≥ 12px、不得置于卡片内的第二层卡片、状态词必须可见。渲染层若把节点问句里的数字当指标命中，会让站点自身的 residual-metric 治理 fail closed —— 新增文案时避免在问句里写裸数字。

### 4.11 首页 · 知识工作台（`.wb-*`）

> 原「Hero（商业首页）」随商务层一起删除：`builders/commercial_pages.py`、`.commercial-*` 样式
> （约 15.8 KB）与只为商务市场标签页存在的 `P2S Phosphor Brands` 图标子集都已移除。
> 首页现在是个人知识工作台，只使用既有 token，不引入新色值。

结构（`catalog_pages.py::render_workbench_home`，由 `build_playbook.py` 注入计数）：

1. `.wb-hero`：eyebrow（图标 + 一句话定位）→ `h1`「把论文读成能直接查的决策卡」→ `.wb-lead`（语料规模与四条组织路径）。
2. `.wb-search`：整宽搜索按钮，`data-open-cmdk` 打开 ⌘K 面板，右侧 `⌘K` kbd 提示。
3. `.wb-stats`：6 块统计——Skill 卡 1,660 / 方法域 25 / 关系边 11,879 / 业务节点 59 / 场景手册 37 / 决策工作流 32；
   数字用 `--font-num` + `tabular-nums`。列数：≥1241px 一行六列；1001–1240px 三列两行
   （**避免 5+1 孤儿块**，这是本轮实测后改的）；≤1000px 两列；≤560px 一列。
4. 证据声明块：`workbench:index:taxonomy-boundary`（`compact` 变体，来源 `build-report.json`，状态 `verified`，
   边界写明「计数是构建产物实测，不是客户覆盖率、成熟度或商业效果」）。
5. `.wb-grid`：8 条主路径入口（图标 + 标题 + 一句说明 + 计数）。
6. `.wb-domains`：25 个方法域，每块一个色点（`var(--domain-color, var(--accent))`）+ 域名 + 卡数。
7. `.wb-foot`：构建日期（`<code>`）+ 五个二级页面链接。

硬约束：

- 颜色全部取自既有 token（`--panel` / `--line` / `--ink*` / `--muted*` / `--accent` / `--domain-N`），**零字面色值**。
- 图标只用自托管 `P2S Phosphor` 子集，且容器必须带 `.p2s-icons`（规则写成 `.p2s-icons .ph…`）；
  漏掉这个类会让全部图标变豆腐块——本轮实测踩过一次。
- 计数一律由构建参数注入，首页不写死数字，也不出现未经核验的效果指标。

### 4.12 站点图标（favicon）

品牌标在 32px 方形上的复刻，与 §4.5 的 `.brand-icon` 同一形状语言：圆角方块 + 居中 `P`。

| 参数 | 取值 | 依据 |
|---|---|---|
| 画布 | `viewBox="0 0 32 32"` | 单一矢量源，倍率无关 |
| 圆角 | `rx="7"` | `.brand-icon` 是 26px 方块 + `--r-sm: 6px`，等比放大到 32 即 7.4 → 取 7 |
| 浅色 | 底 `#586B9F` / 字 `#FFFFFF` | `--accent` / `--panel`（§1.5） |
| 深色 | 底 `#8A9FD3` / 字 `#242F4D` | 同组 token 的暗值，经 SVG 内 `@media (prefers-color-scheme: dark)` 生效 |

三条实现约束：

1. **色值必须写成字面量**。作为图标加载的 SVG 与文档隔离，`var(--accent)` 在它内部不解析——这不是风格选择，是渲染前提。
2. **只有 SVG，没有 `.ico` / PNG**。声明 `<link rel="icon" type="image/svg+xml">` 后，Chrome 不再隐式探测 `/favicon.ico`（实测：页面资源计时里只有 `assets/favicon.svg`，访问日志中唯一的 `favicon.ico` 记录来自人为 `curl`）。代价是**不支持 SVG 图标的旧客户端直接访问 `/favicon.ico` 仍得 404**——这是已知且被接受的边界，没有为此新增栅格化资产。
3. **两个 head 模板都要挂**。站点有 `page_shell.html_page` 与 `interactive_pages.render_graph_page` 两套 head；只改前者会漏掉图谱页。实测重建后 **1,932 / 1,932** 页均含且仅含一个 `rel="icon"`。

### 4.13 静态引用门禁（图标为什么不会再悄悄丢掉）

`check_internal_links.py` 原先只读 `a / form / link / script` 四类引用，并把**任何带 scheme 的 URL 一律记为 external 跳过**——所以社交卡图 `og:image`、`twitter:image` 指向 `{SITE_URL}/assets/og-cover.svg` 完全不在检查范围内。

现在改为：**以页面自己声明的 `og:url` 主机名作为同源基准**，同源绝对 URL 与相对引用一样解析到构建根并验存在性；外域仍然跳过。这样不需要新增 CLI 参数、环境变量或 `build-report` 字段，判定也不依赖构建器之外的第二处配置。实测（本仓全量重建）：`same_origin_absolute_checked = 3,862`（≈1,931×2），`missing_count = 0`。

反证也已固化为合同测试（`tests/test_static_reference_lint_contract.py`，9 例）：同源死链必报、外域同类 URL 仍不纳入、缺 `favicon.svg` 资产时该引用出现在 `missing` 里、补上即消失。

---

## 5. 交互与动效

### 5.1 时长与缓动

```css
--t:        150ms cubic-bezier(.22, 1, .36, 1);   /* 常规 */
--t-card:   180ms cubic-bezier(.22, 1, .36, 1);   /* 卡片 */
--t-slow:   260ms cubic-bezier(.22, 1, .36, 1);   /* 抽屉 / 面板 */
--t-spring: 320ms cubic-bezier(.34, 1.56, .64, 1); /* 弹出（仅命令面板 / 提示） */
```

上限 320ms。**不做视差、不做滚动劫持、不做入场长动画。**

### 5.2 交互反馈矩阵

| 元素 | 悬停 | 按下 | 聚焦 |
|---|---|---|---|
| 按钮 | 底色加深 + `--shadow-accent` | `scale(.975)` | 2px outline + 2px 间隙 |
| 卡片 | 上移 2px + `--shadow-md` + 描边转 `--line-accent` | — | 2px outline |
| 链接 | 字色 → `--accent-dark`，下划线偏移 3px | — | 2px outline |
| 表格行 | 底 `--panel-2` | — | 2px outline |
| 侧栏链接 | 底 `--panel-3` | — | 2px outline |

### 5.3 无障碍

- 所有可交互元素命中区 ≥ 44×44px（触摸），桌面可 36px 但外扩 `::after` 命中区。
- `prefers-reduced-motion: reduce`：所有 `transition` / `animation` 降为 `0.01ms`，位移效果取消。
- 焦点顺序与视觉顺序一致；模态层打开时焦点锁在层内，`Esc` 关闭后焦点回到触发元素。
- 图标按钮必须有 `aria-label`；主题切换按钮的 `aria-label` 描述**动作**（「切换到深色」）而非状态。
- 文字对比度见 §1.3；深色模式不使用纯黑 `#000`。

### 5.4 深色模式

- 触发：顶栏主题按钮 / 系统 `prefers-color-scheme` / `localStorage["p2s-theme"]`。
- 实现：`<html data-theme="light|dark">`，所有语义 token 在 `[data-theme="dark"]` 下重定义。
- **必须无闪烁**：`<head>` 内联同步脚本在首帧前写入 `data-theme`。
- 深色画布 `--lapis-950`，卡片 `--lapis-900`，分隔线 `--lapis-800`。**不用纯黑**。
- 代码块在深色模式下与画布同色系，靠 `1px var(--lapis-800)` 描边区分。

---

## 6. 布局与响应式

| 断点 | 变化（行号以本轮 `css_builder.py` 80,464 字节版本为准） |
|---|---|
| ≥ 1280px | `.content` `max-width: 1240px`，`padding: 36px 48px 64px`，侧栏固定 220px；工作台首页 `.wb` 另收一道 `max-width: 1120px` |
| ≤ 1024px | `.layout` 侧栏轨 220px → 200px；`.content` `padding: 24px 28px`；`.two-col` 从 `minmax(0,1fr) 340px` 降为单列；`.relation-panel` 从 sticky 转 `position: static` |
| ≤ 900px | `.layout` 转单列；`.hamburger` 出现；`.brand` 宽度转 `auto`；侧栏转为固定抽屉（240px，见 §4.6） |
| ≤ 680px | `.content` `padding: 20px 16px`；图谱页旧检索覆盖层 `#global-search` 隐藏（shell 页已不再渲染它）；`.calc-panel.active` 与 `.bz-kv` 转单列；命令面板 `top: 6vh`、宽 `calc(100vw - 16px)`、footer `gap: 8px / padding: 8px 12px` |

- 正文栏宽上限 `74ch`（Skill 详情页），保证阅读行长。
- 数字与表格允许横向滚动，**不允许**为了塞进视口而缩小字号。
- 打印：`@media print` 去掉顶栏 / 侧栏 / 浮层，正文黑字白底，链接后附 URL。

---

## 7. 落地映射（旧值 → 新值）

以下映射由一次性脚本按**大小写不敏感**方式应用到 `builders/*.py`。品牌玫红族必须全部消失。

### 7.1 品牌 / 玫红族 → Lapis

| 旧 | 新 | 语义 |
|---|---|---|
| `#A8485B` | `#586B9F` | 主色 |
| `#863445` | `#485987` | 主色按下 |
| `#B5323E` | `#586B9F` | 旧品牌红（遗留） |
| `#B85D6F` | `#6F84B9` | 主色中间态 |
| `#9c5455` / `#9b1a2a` / `#6b2730` | `#35436A` | 旧深红 |
| `#F9ECED` / `#FAF6F5` / `#F4ECE9` / `#F7EFEF` / `#fff7f8` / `#fff9f9` / `#fff5f5` | `#F1F4FD` | 浅底 / 画布 |
| `#F2D5DA` / `#EFE3E2` / `#F5ECE8` / `#E8D8D6` | `#E2E8F9` | 浅底（强）/ 分隔线 |
| `#D5BDBB` / `#C9B2B6` / `#E5B7BD` / `#E5C7CA` / `#f0c0c0` / `#F5D5DC` | `#C6D2F1` | 描边 |
| `#DFB3BC` | `#A7B8E4` | 强调描边 |
| `#23191B` / `#261C1E` / `#0c0c0c` / `#1A1A2E` | `#151D32` | 正文 / 深面 |
| `#312427` | `#242F4D` | 深面次级 |
| `#3A2C2F` / `#423236` / `#4A3A3D` / `#5E4B4F` / `#5E3F38` | `#35436A` | 深面描边 / 次级标题 |
| `#6E5A5E` / `#786266` / `#8a7f82` | `#485987` | 说明文字 |
| `#F2E6E8` | `#E2E8F9` | 深面文字 |
| `#7A544B` | `#35436A` | 旧 accent2 |

### 7.2 Tailwind 中性灰 → Lapis 中性

| 旧 | 新 |
|---|---|
| `#f8f9fa` `#fafafa` `#f9fafb` `#f8f8f8` `#f3f4f6` `#f0f0f0` | `#F1F4FD` |
| `#e5e7eb` `#d1d5db` | `#E2E8F9` / `#C6D2F1` |
| `#9ca3af` | `#A7B8E4` |
| `#6b7280` `#64748b` `#475569` `#4b5563` | `#485987` |
| `#374151` `#334155` `#1f2937` `#1e293b` | `#35436A` |

### 7.3 分类色 → §1.7 色板

`site_config.py` 的**手册封面 / 工作流 / 方法域 / 主题**四类分类色由 Tailwind 随机色改为 §1.7 的
12 色循环，由 `_apply_category_ramp()` 在配置装载后**统一覆写**（按 `num` 或插入顺序取模）。
Agent 分类色不在其列——实测该字段无任何消费者，已随本轮删除，不要再按「Agent 也有分类色」理解本节。

三条引用前必须核对的事实：

1. **槽位顺序 ≠ 色相顺序。** CSS 侧 `--domain-1…12` 与 `CATEGORY_RAMP` 是**刻意交错**的排列，
   §1.7 表格里那份是色相轮转排列。两者成员相同、次序不同，所以「第 5 个颜色」这类说法必须声明是哪一份。
2. **「同屏相邻 ≥ 30°」只在位置距离 1 档成立。** 当前排列在距离 2 与距离 4 上都有低于 30° 的配对，
   逐档实测数值与联合最优解见 §1.7.3，不要在本节复述一份会漂移的副本。
3. **重排是产品可见的识别性变更。** 改写 `CATEGORY_RAMP` 会同时改变所有手册卡 / 工作流卡 / 域页 / 主题页
   的配色身份（`--domain-N` 按位置消费），属需要单独授权的 reshuffle，见 §1.7.5。
   若真要重排，`CATEGORY_RAMP`、`CATEGORY_TINTS`、`css_builder.py` 的两段 `--domain-1..12`
   必须**锁步置换**，否则主色与底色会错配。

---

## 8. 验收清单

改动合并前逐项检查，任何一项不过即视为未完成。

**色彩（清账口径必须先声明范围，否则永不可能为绿）**

- [ ] 旧品牌色族清零，按**两个范围分别断言**，不写「全库」——历史归档与本报告第 7 节的旧值列天然保留旧色。
  族 = `#B5323E` / `#A8485B` / `#0C0C0C` / `#F6F6F6`（v5 全部 token 值），两种写法都算：
  - **源码面** `paper2skills-skills/playbook-generator/scripts/**`：命中 **0 / 47 个 `.py`**。
  - **构建产物面** `playbook/**`：命中 **21 处 / 3 个文件**（分母 1,960 个 web 资产文件 = `.html/.js/.json/.css`；
    `playbook/` 另有 8 个文件——`README.md`、`assets/monthly-digest.md`、`assets/og-cover.svg`、5 份 `assets/templates/*.csv`——
    这些不在检索扩展名内，已单独扫过，旧色 **0**；`og-cover.svg` 现在是 `#8A9FD3`/`#A7B8E4`/`#151D32`/`#242F4D`，已在板上），
    构成为 `#0C0C0C` ×9 + `#F6F6F6` ×9 + `#B5323E` ×3，三份镜像各 7 处（`#B5323E`×1 + `#0C0C0C`×3 + `#F6F6F6`×3），
    落在 `assets/playbook-data.js`、`assets/playbook-data.json`、
    `skills/Skill-Inclusive-Design-Accessibility-AI.html`——同一份来源的三份副本；`rgb()` 写法 **0**。
    来源已逐行取证为该卡 ③ 段的无障碍对比度夹具（`paper2skills-vault/11-AI人文/Skill-Inclusive-Design-Accessibility-AI.md:209-223`
    把旧品牌红当成**被测样本** `{"id":"cta_buy_now","fg":"#FFFFFF","bg":"#B5323E"}` 算对比度），
    **属卡片推理的数据，不是站点配色**；改它会让卡片自己的断言失效，故列为**永久例外**。
  - ⚠ **本条先前写的是「命中 12 / 1,963 个文件」，是我自己漏计**：造普查时只列了 `#0C0C0C` 与 `#B5323E`，
    没把同一族的 `#F6F6F6`（v5 的 `--bg`）放进色族清单，于是少算 9 处、并把文件数从 1,960 误报成 1,963
    （后者是分母而非命中数，两个数字混在一句话里更容易看漏）。**这正是本清单下面那条「坏尺子」规则的第 N 次显形**，
    区别是这次被测对象是我自己刚写下的结论。
- [ ] 命名永久例外（普查时按路径剔除，不迁移）：`archive/**`（含 `snapshots`、`cleanup-2026-12-01`、
  `fix-scripts-2026`）、`.preview/**`、`graphify-out/**`、`docs/architecture/architecture-ui-redesign-panorama.html`、
  本文件第 7 节的旧值列、`AGENTS.md` 的 v5 token 表、
  `paper2skills-vault/07-资源库/实施指南/session-summary-20260618.md`（v5 令牌历史快照）、
  以及上条那个 ③ 夹具所在的卡片正文。
- [ ] 计数脚本必须**空白不敏感**地匹配 `rgba?\(\s*(\d+)\s*,\s*(\d+)\s*,\s*(\d+)` 并按数值三元组比对。
  用字面子串（如 `'181,50,62'`）普查会假绿——真实代码写的是 `rgba(181, 50, 62, 0.05)`，带空格。
  **一把坏尺子给出的干净结果，比没有结果更贵。**

**裸色账目（新增机器门禁 `make lint-tokens`；脚本 `paper2skills-skills/playbook-generator/scripts/lint_design_tokens.py`）**

- [ ] 对**构建产物** `playbook/**` 跑普查，八类**必须闭合**（`raw` = 六子类之和）。**最新实测 2026-12-11（商务层删除后）**；括注里是 2026-12-09 那一轮的同表读数，差额全部来自商务 CSS 移除：

  | 类别 | 处数（12-11） | 含义与判据 |
  |---|---|---|
  | `raw` | **28,499**（12-09：47,879） | 掩蔽注释后按出现次数（非行数）计的十六进制总量 |
  | `chart_skin` | 3,320 | D3 图谱的 `SKIN={light:[…],dark:[…]}` 双份数组——SVG 呈现属性不吃 `var()`，按 §8「隔离文档」保留 |
  | `token_fallback` | 24,869（12-09：44,249） | `var(--x,#hex)` 形式的兜底值 = 板色本身，**不是**板外色 |
  | `css_comment` | 61 | 注释里的说明性色值 |
  | `token_decl` | 171 | `:root` 与 `[data-theme]` 里的**定义**（此处必须是字面量，token 不能自我引用） |
  | `hex3_ambiguous` | 6 | 三位简写且上下文像序号的串（见下方 `#180` 教训） |
  | `live` | **72** | 真正参与渲染的板外裸色，需逐处归属 |
  | 闭合 | 28,499 == 28,499 | **OK** |

  差额可读作一条独立的量：**商务层带走 19,380 处裸色**（47,879 − 28,499），且**全部落在 `token_fallback`
  这一子类**（44,249 − 24,869 = 19,380；其余五类一个没动）。也就是说被删掉的商务 CSS 写的全是
  `var(--x,#hex)` 兜底形态，**其中没有一处板外裸色**——`live` 删除前后都是 72、`chrome` 未登记例外都是 0，
  门禁的「只看 chrome」判据在大删之后仍然成立，不需要重开归属账。

- [ ] `live` 的 72 处按**归属**再拆三类，只有第三类才是缺陷：

  | 归属 | 处数 | 为什么不算缺陷 |
  |---|---|---|
  | `content_payload` | 57 | 卡片正文里的对比度夹具 / 绘图调色板 / 品牌色引用——**是知识不是样式**，改色会让卡片自己的断言失效 |
  | `isolated_doc` | 12 | `agent-report.html` 用 `doc.write()` 写出的独立 PDF 文档，宿主 `var()` 解析不到 |
  | `chrome` | 3 | 站点 chrome——**这里才该只有 token**，故必须逐处登记理由 |
  | `chrome 未登记例外` | **0** | 门禁的退出码只看这一项 |

  已登记的 3 处 chrome 及理由（`assets/style.css`，行号为 12-11 构建）：`:900 .copy-btn.copied` 的 `#7FB082` + `#C6E8CC`
  在恒暗代码面上（`--code-bg` 两主题同值、不翻转）；`:2045 body{background:#FFFFFF}` 在 `@media print` 内——
  **这一处用 token 反而是 bug**：暗色模式下 `var(--bg)` 会把打印背景翻成深色，纸面输出应当恒白。
- [ ] **不设数字棘轮基线**。`skills/` 正文里的裸色会随卡片内容合法增删（补一个案例就多一个夹具色），
  把它钉进基线只会制造无意义的红。门禁的形态是：**按归属分桶 + 只让 chrome 未登记项决定退出码 + 显式 allowlist**。
- [ ] 门禁自身的两道标定证据：① 已知答案的 fixture 精确复现（raw 8 / css_comment 4 / token_decl 1 /
  token_fallback 1 / live 2 / chrome 2 / 未登记 2 / **EXIT=1**，0.27 s）；② 反向测试——往真实构建里注入一条
  chrome 裸色，门禁**变红**；同时注入 `skills/` 与 `agent-report.html` 的裸色**被容忍**，证明分桶不是装饰。
- [ ] 两把说谎的尺子（都产生过**干净的错结果**，比无结果更贵）：
  ① 把 `var(--ink-2,#35436A)` 这类兜底当板外裸色计数 → 虚报 44,249 处；
  ② 用 `grep -c` 量「改动行数」→ 这些页面整张卡片是**一行**，行数把 231 处压成了个位数。
  ③ 三位简写与正文序号撞车——`#180` 在卡片里其实是「第 180 名」这类排名文本被 `#` 前缀误配成色值，
  所以三位简写必须带上下文判据（`HEX3_CTX`），否则一个纯文本巧合就能污染裸色账目。
  一律改为**按出现次数**计，且**先按文件掩蔽注释**再匹配（否则说明性注释混进 `live`：`style.css` 曾因此报 6，实际 3）。
- [ ] 所有前景/背景组合 ≥ 4.5:1（正文）/ ≥ 3:1（大字、图标、描边）
- [ ] 分类色在白底与深色画布均达标
- [ ] 深色模式无纯黑 `#000000`

**可见面差分（拿迁移前的构建快照逐文件比，不靠「应该没变化」的印象）**

`playbook/` 是 gitignore 的构建输出，`git diff` 看不到它，所以验收前必须先存一份 pre-image
（本轮存在 `/tmp/pb-before/`）。九个受影响文件的实测：

| 文件 | 迁移前 | 迁移后 | Δbytes | Δlines | 页面侧裸色（非兜底） |
|---|---|---|---|---|---|
| `index.html` | 28,075 | 28,075 | 0 | 0 | 0 → 0 |
| `assets/style.css` | 93,004 | 93,715 | +711 | +20 | 177 → 178 |
| `playbooks/index.html` | 88,966 | 86,681 | −2,285 | +4 | **111 → 0** |
| `domains/index.html` | 52,000 | 51,756 | −244 | +4 | **50 → 0** |
| `workflows/index.html` | 58,690 | 58,952 | +262 | +4 | **32 → 0** |
| `topics/index.html` | 57,586 | 57,848 | +262 | +4 | **32 → 0** |
| `agent-report.html` | 61,715 | 61,715 | 0 | +2 | — |
| `diagnostic.html` | 15,744 | 15,744 | 0 | +4 | — |
| `playbooks/pb-agent-replace.html` | 41,286 | 41,336 | +50 | +10 | **6 → 0** |

- **页面侧清掉 231 处裸色**（111+50+32+32+6），四张索引页与手册页归零。
  `style.css` 的 +1 是我自己写的一句 CSS 注释里的色值（落进 `css_comment`，`live` 仍为 3）——
  这提醒**注释也要在断言前分类**，否则一次文档改动会让「裸色清零」的结论假红。
- **机制可核对**：页面侧 `--card-color` 的行内赋值次数不变（37 / 25 / 32 / 32），`--tc` 仍 6 次；
  变的是 `style.css` 里新增了读者（`--card-color` 0→4、`--tc` 0→5、`--depth` 0→2），
  页面新增 `var(--domain-` 读取（0→37 / 25 / 32 / 32 / 6）。即**颜色从行内字面量搬进了「祖先设变量、CSS 读变量」**。
- **进度条这一处不只是重构，是行为修复**。迁移前每个注入都是
  `el.innerHTML='<div style="width:'+pct+'%;height:2px;background:#586B9F;border-radius:2px"></div>'`
  （37 张卡各带一个写死的分类色）；迁移后是 `el.innerHTML='<div style="width:'+pct+'%"></div>'`，
  `background: var(--card-color, var(--accent))` 交给 `.pb-gallery-prog > div` 规则（`css_builder.py:1677`）。
  效果：进度条填充色**现在会跟随主题翻转**——这正是「JS 注入的子元素继承祖先 `--card-color`」这条机制的价值。
- **用户看得见的变化**（必须如实披露，不能只说「纯重构无可见变化」）：
  ① `playbooks/index.html` 图标墨色改为 token 驱动、暗色下翻转；进度条填充随之翻转。
  ② `domains|workflows|topics/index.html` 卡片 hover 边框改为分类色；不再输出 `--card-bg`。
  ③ `pb-agent-replace.html` 的 ROI 计算器：页签激活色、底边、结果数字统一走 `--tc`。
  ④ `index.html` / `diagnostic.html` / `agent-report.html` 除 `?v=` 缓存位外**字节不变**。
  ①②中「hover 边框分类色 / 去掉 `--card-bg`」应归因于本轮之前的 v6→v7 迁移，不是这次改动。

**本轮顺手查出的死代码与零读者属性（登记，未清理）**

- `_render_index_legacy`（`builders/commercial_pages.py:42`，在 `build_playbook.py:79-81` 被导入）**从未被调用**。
- `_WF_DEFAULT_COLORS` 重复定义，且 `builders/catalog_pages.py:37` 的导入未使用。
- `--tc` / `--card-color` / `--card-bg` / `--depth` 在迁移前**一个读者都没有**——
  变量被设了却没人读，等于把配色写在了没人看的地方。本轮给前三者补上了 CSS 读者。
- 「`.gallery-card-bg` 是可见 SVG 封面」这一说法**已被证伪**：`css_builder.py:1612` 就写着
  `.gallery-card-bg { display: none !important }`。所以它输出的 base64 / 编码 SVG 是**纯死重**，
  清理属可选优化（未做，因为要改 1,960 个页面的体积口径）。
- `diagnostic_generator.py:256` 的 `#EFF6FF` / `#2563EB`，以及 `solutions_data.SOLUTIONS_CATALOG`
  全部 9 个 `icon_color` 字面量，**在构建产物中出现 0 次**——即这两处不是可见面缺陷，
  而是「改了也不上页面」的那一类（此前被我当作待迁移项列进过计划）。

**v8（商务层删除）后逐条复核 —— 上面五条里有三条已经变了，按实测改账：**

| 登记项 | v8 后现状（实测） |
|---|---|
| `_render_index_legacy` 从未被调用 | **条目作废**：它随 `builders/commercial_pages.py` 一起被删除（§9 v8 ①），`build_playbook.py` 的导入也同批去掉 |
| `_WF_DEFAULT_COLORS` 重复定义 + `catalog_pages.py` 导入未使用 | **半条作废**：现在全仓只有一处定义（`site_config.py:453`，`list(CATEGORY_RAMP)`），「重复定义」的那份已随商务层消失；`build_playbook.py:68` 导入并在 `:957` **实际使用**；`catalog_pages.py:36` 的导入**仍未使用**——只剩这一处死导入 |
| `diagnostic_generator.py` 的 `#EFF6FF` / `#2563EB` | **条目作废**：该文件已随商务层删除 |
| `SOLUTIONS_CATALOG.icon_color` 字面量在产物中 0 次 | **仍然成立，且量变了**：现为 **19 条 / 9 个唯一字面量**；逐个 hex 回读 `playbook/` 全目录，**9 个全部命中 0 个文件**（`#059669` `#0ea5e9` `#10b981` `#7c3aed` `#8b5cf6` `#dc2626` `#ec4899` `#ef4444` `#f59e0b`）。仍是「改了也不上页面」的死重，未清理 |
| `.gallery-card-bg` 的 base64 是纯死重 | **仍然成立**：规则现位于 `css_builder.py:1583`，与 `.gallery-card::before` / `::after` 共用 `display: none !important`；行号从 1612 前移是删规则所致，不是规则消失 |

**主题翻转义务（本轮扫出的系统性缺陷类）**

- [ ] **solid-fill 处不得写死白字。** 形如 `background:<会翻转的 token>; color:#fff` 在深色下必崩
  （`--accent` 深色翻成淡长春花蓝 `#8A9FD3`，与白字仅约 1.9:1）。一律改 `color: var(--panel)`。
  实测 36 处，已转 35，唯一豁免是恒暗代码面上的 `.copy-btn.copied`（它所在的底不翻转）。
- [ ] **隔离文档必须保留字面量。** 判据只有一条：*渲染出来的那份文档是否链式加载了定义 `:root` 的样式表*。
  `make_pattern_svg()` → `svg_to_css_bg()` 生成的 `url("data:image/svg+xml,…")`、以及 `doc.write()` 写进
  iframe 的独立文档（agents 页 PDF 导出），两者都拿不到 `:root`，写 `var()` 会解析成黑色或空。
  反过来，`<!doctype html>` 独立文档若 `<link>` 了 `assets/style.css` 则 `var()` 有效。
  D3 的 SVG 呈现属性走 `attr()` 同样不解析 `var()`，所以图谱侧用双份明暗数组。
- [ ] **组件级调色板只能别名，不能平行复制一套字面量**（见 §1.5.3）。
  曾出现的 `rgba(21,29,50,.45)` 遮罩在多处手写且**没有深色对应值**，现统一为 `var(--scrim)`。
- [ ] **改文字色为 token 时，成对的背景/边框也必须一起 token 化**，否则明暗只翻一半。
  典型陷阱：`background: {col}18` 这种「十六进制 + 透明度拼接」在 `col` 变成 `var()` 后就是非法值，
  必须换成 `--red-bg` / `--amber-bg` / `--accent-bg` / `--panel-2`。
- [ ] **`rgba()` 字面量与十六进制字面量同属一类缺陷**，只普查十六进制会系统性漏报：
  `rgba(168,72,91,.12)` 就是旧品牌玫红、`rgba(181, 50, 62, 0.05)` 就是旧品牌红，
  换一种写法就躲过十六进制普查。
- [ ] **不要用 `var(--muted-subtle)` 承小字**：`#6F84B9` on 白底仅 3.70:1。正文次级文字用 `var(--muted)`（6.88:1）。
- [ ] **恒暗底上不要用 `var(--muted)`**：`#485987` on `#151D32` 仅 2.44:1。代码面文字用不翻转的
  `--code-ink` / `--code-meta`（13.68:1 / 8.47:1）。
- [ ] **焦点环要能在 `overflow:hidden` 的父级里活下来。** 站点里曾有**零条** `:focus-within` 规则，
  任何写了 `outline:none` 的输入框等于完全没有焦点指示。若输入框所在面板是 `overflow:hidden`
  （命令面板 `.cmdk` 即是），光删 `outline:none` 会得到一个**被裁掉的环**，必须向内画：
  `outline-offset: calc(var(--focus-gap) * -1)`。
  允许保留 `outline:none` 的**唯一**前提：同一处有显式的 `:focus` / `:focus-within` 规则补上环。
- [ ] **页面级 `<style>` 注入在外链样式表之后**，所以组件规则会以同等或更高优先级**静默盖掉全局焦点环**
  （实测 `.diag-input{…outline:none…}` 就是这样）。改完全站焦点样式后必须逐类组件复核，不能只看全局块。

**焦点与无障碍**
- [ ] 全站 `:focus-visible` 均为 2px outline + 2px offset，无 `box-shadow` 光晕
- [ ] `prefers-reduced-motion` 生效
- [ ] 所有图标按钮有 `aria-label`
- [ ] 模态层焦点锁定、`Esc` 关闭后焦点归位

**排版**
- [ ] 展示级标题字重 = 300
- [ ] 所有数字元素 `font-variant-numeric: tabular-nums`
- [ ] 中文 300 字重只出现在 ≥ 24px

**形体**
- [ ] 卡片圆角 12px，主按钮胶囊
- [ ] 卡片静止态无 box-shadow
- [ ] 阴影基色为 `rgba(21,29,50,…)`，无暖色、无纯黑
- [ ] 每区块实心主按钮 ≤ 1

**交互**
- [x] `⌘K` / `Ctrl+K` / 顶栏触发器 / 首页搜索按钮可打开命令面板（**`/` 键规格未实现**，见 §4.4）
- [x] `↑` `↓` `Enter` `Esc` 全键盘可用；`Tab` 不逃逸（焦点留在输入框）
- [x] 命中标题时标题内 `<mark>` 高亮；命中标题以外字段时追加一行带高亮的上下文摘要
- [x] 结果按命中字段加权排序，常用入口/命令优先；同组相邻，组标题不重复出现
- [x] 图谱页旧覆盖层结果仍携带 `data-evidence-contract` 全套属性（⌘K 面板结果行**不携带**，见 §4.4）
- [x] 死键回归守卫：`test_cmdk_palette_contract.py` 断言 markup id ↔ 控制器查找 id 全等
- [ ] 深色模式切换无闪烁（首帧前写入 `data-theme`）——机制在，但本轮**未逐项实测**

**构建门禁**
- [ ] **改过任何 builder 之后必须先重建，再跑断言。** 只 grep 源码分不清「没迁移」和「迁移了但没重建」——
  本轮就被这一点骗过一次：源码已全量 token 化，`playbook/assets/style.css` 仍是迁移前的旧构建，
  里面 `--lapis-600` / `--focus-ring` 一个都不存在、旧十六进制 25 种齐全。
  正确的双向探针是**同时断言**「旧值缺席」与「新 token 在场」，并比对源码与产物的 mtime。
- [ ] `build_playbook.py` 输出 **WARN = 0**。**必须用不被截断的方式取**（`... | grep -c 'WARN'`，
  不要用 `| tail -8` —— 那样 WARN 行可能整段被丢掉，我上一轮就因此报过一次假的 0）。本轮实测 0。
- [ ] `make lint-tokens` 通过（已接进 `make check`：`lint: build lint-tokens`）。chrome 未登记例外 = **0**。
- [ ] **门禁 WARN 要分清是谁发的。** `validate_taxonomy_assets.py` 另有存量 WARN
  （`[PS-LOADER]` 12、`[MAP-EVID-PS-ONLY]` 38/38、`[MAP-PROGRESS]` 1648/1660、8 条 `[HR7-REVIEW]`、
  `[CARD-ANCHORS]` 5/13、`[CARD-GAP]` 1、`[CARD-ROADMAP]` 66）——**这些不是本次迁移引入的**，
  归因凭据是 `git status` 只列出 11 份生成器脚本 / builder + `config/playbooks_data.py` + `Makefile`（接门禁）
  + 1 份测试文件（解释器写死修复，见 §9 v7.2 的超范围声明）；
  `paper2skills-vault/` 与业务轴真值文件（`skill_biz_map.yaml` / `biz_nodes_catalog.yaml` /
  `skill_ps_override.yaml` / `risk_events_ontology.yaml` / `agents_data.py`）**一字未动**；
  `--self-test` 29/29 且报「✓ 基线一致」。
- [ ] `check_internal_links.py` **missing_count = 0**
- [ ] `validate_taxonomy_assets.py` **PASS**，`--self-test` 全绿
      （`--self-test` 的 `[MAP-PROJECT]` 项拿 `build-report.json` 对真值表，站点不重建时它会**主动判失败**，
      而不是把「报告里还没有这一项」当成通过）
- [ ] `build_taxonomy_baseline.py` 成功。**注意基线按文件名取序、且默认拒绝改写已存在的当天基线**，
      同日二次落盘要换 `--out` 或带批次后缀。
- [ ] 读数分两套口径，引用时写明是哪一个：**站点口径**（`build-report.json`：页数 / 边数 / 业务轴投影）
      与**基线口径**（`taxonomy-baseline-*.json`：全库卡片完整性）。本轮实测 ——
      站点 `1660 页 / 11879 边 / 已裁决 1648 / 有效 1611`；
      基线 `1660 卡 / 有效 1612 / 空壳 48 (2.9%) / 偏薄 22 / ps 1643 / 悬挂 0`。
      ⚠ **两套都与 `AGENTS.md` 的 Current State 表不一致**（该表写 `1,357 页 / 10,406 边 / 有效 1,304`，
      是 2026-10-08 第三十一批的口径）。本轮**验收断言一律取当场构建的 `build-report.json`**，
      不引用 `AGENTS.md` 的历史数字；差值 `+303 页 / +1,473 边` 属那次文档冻结之后的内容批次累积，
      **未逐批对账，不要当成异常，也不要反过来用它判断本次迁移有没有生效**。
- [x] 首页（浅色 / 深色）+ ⌘K 面板截图人工过目（本轮已做，见 §9 v8）；Skill 详情页截图**已做**（2026-12-13，
      缺陷清单 D1–D10 + 观察项 O1–O3 见 `docs/receipts/2026-12-13_skill_detail_page_visual_audit.md`，只取证未改可见面）；
      「商业首页」一项随商务层删除而作废

---

## 9. 变更记录

| 版本 | 日期 | 内容 |
|---|---|---|
| v8 | 2026-12-11 | **商务层移除 + 个人知识工作台首页 + ⌘K 面板真正落地**（按用户裁定「跟商务相关的所有页面和源码都删除掉」「以自己最佳使用体验为主」）。① 删除 4 个源文件：`builders/commercial_pages.py`、`preview_commercial_home.py`、`diagnostic_generator.py`、`paper2skills-services/tests/test_commercial_home_diagnosis_contract.py`；`build_playbook.py` 不再写 `capabilities.html` / `diagnostic.html` / `ai-roadmap.html` / `maturity-report.html` / `pricing.html` / `privacy.html` / `settings.html`（共 7 个顶级页面），`index.html` 从营销首页换成 `render_workbench_home`。② `site_config.py` 去掉 `GA4_MEASUREMENT_ID` 与 `ENTERPRISE_EMAIL`；`evidence_audit.py` 的 `static_claims` 去掉 4 条商务声明，受管声明数 39 → 35。③ `css_builder.py` 93,900 → **80,464 字节**：删 `.pb-lead-capture` 线索捕获块、`P2S Phosphor Brands` 图标子集与 4 条品牌字形规则、`body.commercial-home` 与全部 `commercial-*` 规则（含 `--commercial-*` 别名）、四个断点内的商务规则；26 处 `.commercial-home .ph` 改挂到可复用的 `.p2s-icons` 作用域；本轮结束时 `commercial` 与 `Phosphor Brands` 在该文件出现 **0 次**。收尾再删两条**纯死规则**：`.topbar-cta` 块（含它的 `:focus-visible` 项、≤680px 隐藏项、reduced-motion 项）与 `.topbar-stat` 规则及其 tabular-nums 选择器条目——顶栏已无 CTA 胶囊与统计条，81,399 → 80,464 字节就是这一步。④ 新首页规格见 §4.11；`.wb-stats` 列数改 6/3/2/1 断点，消掉 1200px 视口下的 5+1 孤儿块。⑤ **⌘K 面板此前只有 markup、没有任何控制器**（触发器与快捷键都是死键），本轮补 `build_cmdk_js()` 并接进 `assets/search.js`（新入口 `build_search_asset()`）；同时删掉 shell 里隐藏的死 `#global-search` + `#search-results`——图谱页那份模板仍带这两个元素，实测旧覆盖层 25 条结果与证据属性完好。⑥ 门禁 `make check` 全绿：**448 passed / 165 subtests**（含新增 `test_cmdk_palette_contract.py`）、WARN 0、links missing 0、design tokens OK、app.py OK；站点 1,660 页 / 25 域 / 11,879 边。⑦ **两处按实测更正本文旧表述**：§4.4 原来要求「每条搜索结果携带 `data-evidence-contract`」——对 ⌘K 面板结果行**不成立**，契约只在旧覆盖层与正文证据块上；§4.11 的 `.hero` 斜切流光规格在代码里**从未存在**，随商务层删除一并作废。⑧ **埋点死调用清零**：`page_shell.py` 的 `skill_code_copy` / `skill_view` / `skill_deep_read` 三处与 `agents_pages.py` 的 `agent_report_download` 一处 `gtag(...)` 全部删除——GA4 加载器（`GA4_MEASUREMENT_ID`）已随商务层移除，实测产物里 `googletagmanager` / `G-N9HJR3G0MR` 命中 **0 个文件**、`app.py` 与 `deploy/nginx.conf` 也不注入，四处调用因此恒为 `typeof gtag === 'undefined'` 的空操作；删除后全仓 `gtag` 命中 **0**。⑨ **本文按实测改账**：§1.7 宽度普查（≥1000px 的元素 `max-width` 由四个减为两个）、§1.7.5 色相重排的消费者表（原引 `commercial_pages.py` 三个行号，改列现存的五个槽位消费者）、§4.5 顶栏（主 CTA 与统计条已删）与 §4.6 抽屉（实测宽 **240px**，不是原文写的 `min(280px,84vw)`）、§6 断点表（≤680px 实测是 `.content padding: 20px 16px` + 隐藏 `#global-search`，不是原文的「隐藏顶栏 CTA 与统计条」）、§8 裸色账目改记 12-11 读数并登记差额归属、§8 死代码登记逐条复核（三条作废、两条仍成立且量已变）。⑩ **后端商务接口同批下线**（用户裁定「不需要关于商务的所有接口」）：`app.py` 由 **1,789 → 340 行**（实测 `git diff --stat`：+59 / −1,508），只剩 `/healthz` + `/api/capabilities` + `/api/mas/*` 七条路由；`/api/diagnosis*`、`/api/chat`、`/api/agent*`、`/api/reports*`、`/api/privacy/*`、`/api/feishu*`、`/api/v1/skills/*`、`/api/daily-inspect`、`/auth/*` 连同 SQLite 会话库、`DEEPSEEK_*` 出网、freemium 配额与 `upgrade_url`、`feishu_oauth.py`、`daily_inspect.sh`、`FEISHU_OAUTH_SETUP.md` 一并删除；`capabilities.json` 13 条 → **3 条**（`public_knowledge` / `agent_catalog` / `mas_execution`），站点侧 `assets/capabilities.json` 与服务端真值**逐字节相等**（实测 `a == b` 为 True）；`deploy/compose.yml` 去掉 3 个 env 与整个 `volumes:`，`deploy/Dockerfile.api` 去掉 `feishu_oauth.py`/`skill-index.json` 的 COPY 与 `mkdir /data`，`requirements.txt` 去掉 `requests`。⑪ **页面侧跟着清**：`render_auth_bootstrap` 与 shell 里的 `pbShareFeishu` 桩删除（实测零读者后才删）、auth widget 改为恒静态「访客模式」边界、`render_agent_report_page` 与 `agents_pages.py` 的整条可执行分支（DEMO_DATA / compute* 模拟器 / `pushToFeishu` / `/api/agent` / `/api/reports`）删除使该模块 **1,598 → 186 行**、`config/seed_reports.json` + `seed_reports_b64.txt`（19 份编造指标的种子报告）`git rm`、`/agent-report.html` 及其侧栏/搜索/页脚引用与 lint 豁免同时消失。构建产物实测 **1,932 个 HTML**、`assets/risk-events.*` 不再写出（孤儿资产，真值只留 `risk_events_ontology.yaml`）。⑫ **死链与账目收尾**：修 503 响应里指向已删页的 `capabilities_url`（原 `/capabilities.html` → `/agents.html`）；`check_internal_links.py` 的 `DEFAULT_RUNTIME_ROUTES` 由若干服务端路由**收敛为空元组**——站点不再随产物 ship 任何 `server/` 页面，留空即「默认谁都不豁免」；`COMMERCIAL_SITE_EXECUTION_TODO.md` 与其唯一约束测试 `test_ops_markdown_links_contract.py` 删除；`.env.example` 去掉 3 个已无读取方的变量并补 `app.py` 实读的 5 个；`deploy/nginx.conf` 的 `/auth/` 反代块删除（代理一个不存在的路由只会把死页变成上游 404）；`docs/ops/feishu-data-integration-guide.md`（整份描述已删能力）删除；根 `README.md` 与 `paper2skills-services/README.md` 的路由表 / env 清单 / 回滚 SOP / cron 章节按实测重写，其中旧「回滚 SOP」的 `cp app.py.bak + systemctl restart` 属退役链路且备份源已无实现，标注为**不得执行**。⑬ **溯源与门禁**：`paper2skills_common/skill_graph_release_preflight.py` 的三向钉（绑定文件哈希 + `r3_gate_report.protected_state.capabilities_sha256` + 装载校验）因真值改写而失配——**没有改 `artifacts/p0-8d-*` 任何原始证据**，改为从 git blob `a68b0d4` 回收 R3 当时字节的 `artifacts/p2s-capability-truth-r3-pin-2026-12-11/capabilities.r3-pinned.json`（sha256 `27caf193…` 已验），并新增 `test_local_capability_truth_has_drifted_from_the_r3_pin` 把「当前真值已偏离 R3 钉」变成显式断言（预检必须继续拒绝，而不是静默重钉）；**本轮结束时 `make check` 全绿：424 passed / 202 subtests / WARN 0 / links missing 0 / design tokens OK / app.py OK**（这是**最终读数**，与上文 ⑥ 的 `448 passed / 165 subtests` 不矛盾：⑥ 量的是商务页面删除那一轮；⑩–⑬ 又删掉 4 个合同测试文件（`test_diagnosis_contract.py`、`test_privacy_contract.py`、`test_commercial_home_diagnosis_contract.py`、`test_ops_markdown_links_contract.py`）并把若干按 id 硬钉的断言改写为从真值派生（subtest 展开更多），测试数因此下移、subtest 数上移；两数都只作当期证据，不可跨轮次比较），站点计数未变（1,660 页 / 25 域 / 11,879 边）。<br>⚠ **两条按实测登记的偏差，(a) 已于同日消解**：(a) ~~**线上公网仍挂旧接口**~~ 当时发布目标跑 `built=2026-12-07T23:04:58`（提交 `47dcd19`）那次构建，本轮删除未发布（`make deploy` 未获授权）；当时的只读回读是 GET `/api/agent` **405**、GET `/api/reports` **422**、GET `/api/diagnosis` **405**、GET `/agent-report.html` **200**、GET `/api/capabilities` **200**——**405/422 是「路由存在」的证据，不能拿它当「已下线」**，这条判读规则长期有效。**2026-12-11 21:11 已获授权发布**（不可变标签 `d8be2d0826d8`，`built=2026-12-11T21:11:10`，`provenance.dirty=false`），回读 `/api/agent`、`/api/reports`、`/api/diagnosis`、`/auth/login` 全 **404**，8 个商务页与 3 个孤儿资产全 **404**，站点 `1,660 页 / 25 域 / 11,879 边` 与本地三元组全等。⚠ **该批第一次发布（`a50f20a0f51c`）自检全绿却漏了 11 个已删文件**：`Dockerfile.web` 整目录 `COPY playbook`，`tar -xzf` 只写不删，服务端残留被烘进新镜像。已在 `deploy/release_workbench.sh` 的 `extract` 按包内清单剪枝 + `Makefile` 第 4 步用 `PLAYBOOK_COUNT` 做文件数硬门禁（本批实测 `剪掉包外残留 11 个文件`、`服务端=1957 本地=1957`）。**结论：设计面的删除要公网生效，验收必须逐条 `curl` 被删路径取 `%{http_code}`，不能看发布退出码。**(b) 本文与 `AGENTS.md` 原先写的 `AGENT_PROMPTS` dict **在全仓已无此符号**（实测 `git show HEAD:` 下 `build_playbook.py` 与 `agents_pages.py` 计数均为 0），属本轮之前就已存在的文档漂移，已按事实更正而非记成本轮删除。 |
| v7.2 | 2026-12-09 | **可见面收尾 + 量尺落成**。① 页面侧清掉 **231 处裸色**（`playbooks/index` 111、`domains/index` 50、`workflows/index` 32、`topics/index` 32、`pb-agent-replace` 6），改由 `--card-color` / `--tc` / `--depth` 自定义属性继承驱动——顺带修掉一个真实行为缺陷：手册卡进度条此前由 JS 内联 `background:#586B9F` 上色，**暗色模式下不变色**，现在走 `var(--card-color, var(--accent))`（见 §8「可见面差分」表）。② 新增机器门禁 **`make lint-tokens`** 并接进 `make check`：八类账目（raw 47,879 = chart_skin 3,320 + token_fallback 44,249 + css_comment 61 + token_decl 171 + hex3_ambiguous 6 + live 72）逐次闭合；`live` 归属 57 content_payload + 12 isolated_doc + 3 chrome，**chrome 未登记例外 0**；**不设数字棘轮**（卡片正文色值随内容合法变动），退出码只看 chrome。门禁配双向标定（已知答案夹具复现 8/4/1/1/2/2/2 + EXIT=1；负测试注入 chrome 色变红、注入 `skills/` 与 `agent-report.html` 容忍）。③ §8 旧色清理结论**按实测改账**：产物面由「12 处 / 1,963 文件」更正为 **21 处 / 3 个镜像文件**（每份 7 处 = `#B5323E`×1 + `#0C0C0C`×3 + `#F6F6F6`×3，分母 1,960 个 web 资产 / 全目录 1,968 文件）——漏计的是 v5 的 `--bg` 即 `#F6F6F6`，并把分母误当命中数；**这是我自己的尺子骗了我自己一次**，已按本文「坏尺子」条款逐串复测更正。④ 查出并登记死代码/零读者：`_render_index_legacy` 从未被调用、`_WF_DEFAULT_COLORS` 重复定义且未被 import、迁移前 `--tc`/`--card-color`/`--card-bg`/`--depth` **零读者**、`.gallery-card-bg { display:none !important }` 证明内嵌 SVG 封面从不上屏（其 base64 是纯死重）、`diagnostic_generator.py` 的 `#EFF6FF`/`#2563EB` 与 9 条 `SOLUTIONS_CATALOG.icon_color` 在产物中出现 **0 次**。⑤ `make check` 全绿（`449 passed / 160 subtests`、WARN 0、links missing 0、tokens OK）。<br>**⚠ 一处超出设计范围的改动（如实单独记）**：`paper2skills-services/tests/test_commercial_home_diagnosis_contract.py` 原先把解释器写死成 `"python3"` 去 spawn `preview_commercial_home.py`，而本机 homebrew `python3` 无 `yaml` → 该合同测试在本仓库**永远红**（与本次迁移无关，是 venv 仓库里的既有缺陷）。改为 `sys.executable`，并补 `import sys`。 |
| v7.1 | 2026-12-09 | 落地回写：§1.5 补焦点几何 / 恒暗代码面 / 组件别名三组 token；§1.6 补描边档位与 `base→hover` 边框递进；§1.7 拆出分配机制、两套顺序、实测分离度、可达距离档、本轮裁定五节；§7.3 撤回「同屏相邻 ≥ 30°」的全称保证（实测仅距离 1 成立）并删除「Agent 分类色」（该字段无消费者，已删）；§8 把「全库 grep 命中 0」改为**分范围断言** + 命名永久例外 + 新增「主题翻转义务」一组缺陷类。同时查出 `playbook/` 长期是迁移前的旧构建并重建，重建后门禁全绿（WARN 0 / links missing 0 / taxonomy PASS / self-test 29/29 / baseline 落 `taxonomy-baseline-2026-12-09.json`）|
| v7 | 2026-12-09 | Lapis 矿物色阶 × Stripe 组件语言；深色模式；⌘K 命令面板；焦点环改实线；300 字重展示标题；tabular 数字；蓝调阴影 |
| v6 | — | Warm Rose Editorial（玫红 `#A8485B` + 衬线展示字体） |
| v5 | — | Smartisan 克制科技感（文档见 `docs/design/`，**已过期**，与代码不符） |

> §8 的人工视觉验收：v8 已截**工作台首页（浅色 / 深色）与 ⌘K 面板**并过目；
> **Skill 详情页仍未截图**；「商业首页」一项随商务层删除作废。其余仍只完成机器可判的门禁。
>
> **v8 结束时仍待裁定的遗留（均为「登记不动」，不是缺陷漏修）**：
> ① 分类色按色相重排（§1.7.5）——改变可见面，需单独授权。
> ② 退役链路的取证工具仍在命名已删面：`build_public_surface_candidate.py` 的
> `PROTECTED_EXACT_ROUTES = ("/agent-report.html",)`、`build_skills_conf_candidate.py` 的
> `TARGET_ROUTES = ("/api/capabilities", "/api/chat", "/api/agent")` 与
> `UPSTREAM_SOURCE_ROUTES = ("/api/feishu-callback", "/api/reports", "/api/v1/", "/api/")`、
> `test_nginx_route_contract.py` 整份围绕这些路由的合成 baseline 写（它们目前**仍全绿**，
> 因为测的是脚本对合成输入的行为，不读真实文件）。
> **2026-12-13 裁定已下：不清，且清不动。** 全量 grep 后确认这类引用**100% 落在 W0 owner-decisions 钉住的范围内**（`rollback_static.sh` 等回滚单元同理），改它们要先做哈希重绑 + owner 确认；仓库侧**已无「可随手清理」的残留**。根因另有一处：`a50f20a` 删的 14 个文件里有 **9 个至今仍被该清单钉为 `retain_current_candidate`**，即清单断言着仓库里已不存在的文件。逐项 rank、`source_status`、理由码与「为何只登记不改写、不回滚」见 `docs/receipts/2026-12-13_POST_TEARDOWN_RECONCILIATION_RECEIPT.md` §B。
> ③ `paper2skills-skills/playbook-generator/scripts/config/commercial_claim_evidence.json`（实测仅 **84 字节**）
> 仍是在用的声明登记表——`builders/evidence_audit.py` 与 3 个测试文件（`test_stockout_l4_evidence_contract` /
> `test_commercial_evidence_admission_contract` / `test_evidence_disposition_contract`）以及
> `paper2skills_common/git_provenance_b1_*.py` 都读它；名字带 commercial 但**不是**死文件，未删。
> ④ Skill Graph 发布候选需针对当前 3 条真值重跑一轮 R3 影子评估才能重新可钉（见 ⑬），本轮未执行。
> ⑤ ~~线上仍有一条可点坏链~~ **已于 2026-12-11 21:11 发布修掉**（不可变标签 `d8be2d0826d8`）：回读 `/domains/index.html` 大写域名 href **0 处**，`/domains/07-NLP-VOC.html` **404** 而 `/domains/07-nlp-voc.html` **200**。修复本身在提交 `23f92d4`（slugify 口径），此前它虽在 HEAD 祖先链里却没进发布产物——**判定「某改动有没有生效」看发布产物的 `provenance.commit`，不看它是不是 HEAD 的祖先**。
> ⑥ ~~退役链路宿主机上的 `p2s-service` 进程与 crontab 仍在（仓库侧实现已删），去留待裁定~~ **已于 2026-12-13 按授权处置**：`p2s-service` 现 inactive + disabled、8765 无监听、`0 9 * * * daily_inspect.sh` 那行已摘（其余 10 条 cron 逐字保留）。处置前取证推翻了一条旧推断——`skills.lute-tlz-dddd.top/api/*` 的 502 真因是 `ai_video_nginx` 容器**连不到本机 10.0.0.16:8765**（Connection refused），不是上游已删；停服前后该域名逐项读数完全相同，同机 `video`/`kb`/`mas` 与发布目标 `skill.sagegogo.com` 全部照常，**外部零影响**。`/opt/paper2skills` 数据、`skills.conf`、共享 nginx **均未动**，脚本文件保留。见 `docs/receipts/2026-12-13_POST_TEARDOWN_RECONCILIATION_RECEIPT.md` §A。

> `docs/design/SMARTISAN_*.md` 与 `smartisan_design_tokens.md` 描述的是 v5 的 `#0073e6` 品牌蓝，
> 与现行代码不符，保留仅为历史可追溯。**以本文件为唯一设计真值。**
