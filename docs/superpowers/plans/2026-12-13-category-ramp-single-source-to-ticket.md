---
title: 分类色板治理批 ticket——单真值化（可直接执行）与重排（需授权）
doc_type: workflow
module: paper2skills
topic: category-ramp-single-source-to-ticket
status: proposed
created: 2026-12-13
updated: 2026-12-13
owner: self
source: ai
---

# 分类色板治理批 Ticket

依据与取证在 [`docs/adr/ADR-2026-12-13-category-ramp-resort-proposal.md`](file:///Users/pray/project/paper_to_skills/docs/adr/ADR-2026-12-13-category-ramp-resort-proposal.md)，
规则原文在 [`DESIGN.md` §1.7.5 及其 2026-12-13 更正块](file:///Users/pray/project/paper_to_skills/DESIGN.md)。
本文件只写**怎么做和怎么验收**，不重复证据。

**本批把一件事拆成两件**：Ticket A/A2/C 是内部重构（**视觉零变化**，可先做）；Ticket B 改可见面身份（**需用户明确授权**，且必须排在 A 之后）。

---

## Ticket A · 色板单真值化（2026-12-13 已完成）

- [x] A0 预检：开工时 `git status --porcelain` 干净，HEAD `c8ade51`（`fix/merge-readiness`）；全程未用 `git add -A`。
- [x] A1 `site_config.py` 新增 `CATEGORY_RAMP_DARK`（12 项，工作树 `:420`），值逐条来自 `css_builder` 原暗色块 `265-276`，一字未改；
  与 `CATEGORY_RAMP`（`:411`）/ `CATEGORY_TINTS`（`:415`）并列为唯一出处，附注写明暗色值此前只有 CSS 一处。
- [x] A2 基线：改动前快照 `/tmp/style.before.css` = 80,281 B / md5 `ae445dafbce20579eeba1aff8d574881`。
- [x] A3 **实现方式与原稿不同，如实记录**：原稿写「f-string 生成」，实际用**哨兵 + `.replace()`**。
  原因：那段 CSS 是两千余行的**非 f-string 三引号字面量**，改 f-string 要给上千个 `{`/`}` 逐个转义，风险大于收益。
  哨兵 `/*__P2S_DOMAIN_LIGHT__*/` 与 `/*__P2S_DOMAIN_DARK__*/`，由 `_domain_token_lines()` 产出两空格缩进的 `--domain-N: #HEX;` 行；
  产物逐字节相等证明行文本格式对齐（md5 相同、残留哨兵 0）。
- [x] A4 新增 `tests/test_category_ramp_sync_contract.py`，11 条：浅色块 `== CATEGORY_RAMP`、暗色块 `== CATEGORY_RAMP_DARK`、
  槽位号两侧对齐、`ramp_var()` 反查（含小写输入）、12 项互异且浅暗不相交、builder 源码无手抄字面量；
  变异自测篡改 `CATEGORY_RAMP[6]` 后 CSS 跟随而暗色块不受影响、还原后无残留；反向注入一块手抄字面量被源码扫描抓到。
- [x] A5 验收三件套（实测）：
  ① `make check` 全绿 —— **444 passed / 202 subtests**（基线 433 + 本票 11），随后独立 `make contract-tests` 同值；
  ② `diff /tmp/style.before.css playbook/assets/style.css` → **零输出**（md5 相同）；
  ③ 变异自测确实抓到注入（A4 所列）。
  **并加严到整树**（原稿只要求 style.css）：同一份代码连建两次有 **1,939/1,958** 文件哈希不同 —— 构建自带抖动
  （`?v=<14 位时间戳>`、`generated_at`、`graph_build_id`、`content_sha256`），所以「树级 md5 全等」这把尺本身不成立。
  脱戳器（时间戳 / `p2s-sg-[0-9a-f]{16}` / `content_sha256` 64hex）先自证同码两次构建脱戳后 **0 残差**，
  再把 4 个源文件退回 HEAD 重建与改动后构建比对 → **1,958/1,958 全等**，即 Ticket A+A2 在整个产物树上视觉惰性。
  ⚠ 图数据本体（`links` 数组）不在脱敏范围内，真改动仍会露出来；源码还原用 EXIT trap + 逐个 md5 复核，未留在 HEAD 状态。
- [x] A6 **未做**：没改任何颜色值、顺序、`var(--domain-N)` 引用点，没碰 `CATEGORY_TINTS` 内容。

## Ticket A2 · 清掉按槽位硬编码的色引用（2026-12-13 已完成）

- [x] B0 三处判定复核无误：`config/playbooks_data.py:324/350/371` 改；`builders/graph_js_builder.py:163-165`（完整 12 槽数组）不改；
  `tests/test_evidence_residual_contract.py:178`（fixture 字面量）不改。
- [x] B1 三处改为**按色名**：`#357598` / `#736298` / `#2D7D67`，由 `catalog_pages.py` 两个写入点走 `ramp_var()` 解析；
  数据层 `grep "var(--domain-[0-9]"` **零命中**。
- [x] B2 对账：产物里实际槽位 `sc→var(--domain-3)`、`da→var(--domain-12)`、`ad→var(--domain-7)`，与原硬编码**逐个相同**；
  且被 A5② 的整树对照覆盖（这三处落在 `playbook-data.json/js` 与 `agents.html`，脱戳后全等）。
- [x] B3 复跑 A5 三件套 → 同 ①②③ 全绿。

## Ticket C · 列数边界守卫（2026-12-13 已完成）

- [x] C1 `.grid` 最大列数断言：由 `minmax(220px,1fr)` + `gap 12px` + `.content` 可用宽 1144px 推出当前 4 列，超过即失败。
- [x] C2 断言并入 `make check`（与本票 sync 测试同处 `test_category_ramp_sync_contract.py`），另钉几何基线 `(1144, 220, 12)`。
- [x] C3 反向验证：内存里把 `max-width` 1240→1248（可用宽 1144→1152，列数 4→5），**两条 grid 测试都变红**，未改仓库源码。
  ⚠ 顺带修掉自己消息里的两处错：原消息在 ≥6 列分支仍引用 5 列的 28.56°（该常量随分支删除；断言只在列数 >4 时打印，
  5 列分支不可达）；并删掉未用变量 `threshold`。现消息只陈述「tier N 进入可达集合，§1.7.3 只推导到 1–4 档」。

## 本批附带 · 门禁自测的期望标记去通配符（2026-12-13 已完成）

- [x] `validate_taxonomy_assets.py`：`mk()` 删除 `tag="*"` 默认值（改为必填位置参数），四个仍吃通配符的注入钉死 ——
  noprim→`[MAP-HR2]`、derive→`[MAP-DERIVE]`、evid→`[MAP-HR4]`、sec→`[MAP-SEC]`；
  消费循环加 `tag.startswith("[MAP-")` 守卫并删除 `tag == "*"` 分支（`mkh` 本就没有默认值）。
- [x] 复跑 `--self-test`：32 类注入**各自红在自己钉的标记上**，rc=0 全绿。
- [x] 取证收窄（如实，不夸大）：逐注入探针显示 noprim / derive / sec 各只产生 **1** 条缺陷、evid 产生 **2** 条
  （`MAP-HR4` + `MAP-EVID-PS-ONLY`），期望标记都在其中 → **通配符今天并没有掩盖假绿**；
  钉死是拆掉潜在机制（将来多一个共振检查就会替它应答），不是抓出既有谎报。

---

## Ticket B · 重排（本批不做；仅在用户明确授权后单开一批）

前置：A、A2、C 已合入且线上验证过一轮。**验收顺序不可颠倒**——在双真值还在的时候重排，等于同时改三份而只有一份会被门禁看到。

- [ ] R1 三张表 `CATEGORY_RAMP` / `CATEGORY_TINTS` / `CATEGORY_RAMP_DARK` **同步换序**为 §1.7.3 代表解
  `lapis, amber, cyan, green, rose, violet, orange, azure, lime, teal, magenta, crimson`。
  ⚠ `CATEGORY_TINTS` 必须按**同槽位的色名**跟着走（不是保持原顺序）——它是浅色 tint，槽位错位会让卡片 tint 与主色脱配。
- [ ] R2 产出 126 行**换色对照表**（实体 → 旧色名 → 新色名）作为发布 PR 附件。算法与分桶数字（PB 27/37、WF 24/32、DOMAIN 18/25、TOPIC 24/32，合计 93/126）已在 ADR §2.3，脚本按 mod-12 取色复算即可。
- [ ] R3 复核 §1.7.2「两套顺序并存」：`interactive_pages.py:129-134 assignDomainColors()` 按**卡片数降序** mod-12 取槽，
  其注释里那句「否则计数降序会把相差 <30° 的色相排到相邻」在新顺序下要**重算是否仍成立**，不成立就改注释或改策略，别留假说明。
- [ ] R4 复算距离档 1–4 联合最坏 ≥30°（期望值 37.71°），并把 §1.7.3 的表刷新到本批产物里。
- [ ] R5 可见性确认：**发布前**给用户看首页 + 图谱页 + 手册索引页截图；用户看过再发。
- [ ] R6 发布纪律：单独一批，**不与任何其他可见改动混批**；发布后按既有口径回读线上
  `build-report.json` 的 `provenance.commit` 判生效（看发布产物，不看 HEAD 祖先）。

---

## 本批明确不做

- **不改任何颜色值、不改色板顺序**——站点外观零变化；Ticket B 整段属授权面，本批一律不动。
- 不执行 `make deploy`，不碰生产（唯一发布目标仍是 `skill.sagegogo.com`，且需 `P2S_LIVE_GATE=DEPLOY-AUTHORIZED` 逐步授权）。
- 不改写 `DESIGN.md` §1.7.5 的裁定正文——它是已下的裁定，只在其后追加带日期的实测更正块。
- 不动 48 张 `stub_prod_sync` 空壳卡；不改 P4 冻结的 A 池检索启发式。
- 不触碰并行会话的在飞文件，禁止 `git add -A`；`playbook/**` 为构建产物，一律改 builder 函数而非手工编辑。
