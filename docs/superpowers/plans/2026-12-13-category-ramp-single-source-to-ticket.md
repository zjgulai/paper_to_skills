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

## Ticket A · 色板单真值化（建议先做，无需产品裁定）

- [ ] A0 预检：`git status --porcelain` 确认 `builders/site_config.py` 与 `builders/css_builder.py` 干净；
  HEAD 与分支记入本文件末段。禁 `git add -A`。
- [ ] A1 `site_config.py` 新增 `CATEGORY_RAMP_DARK`（12 项），值**逐条抄自** `builders/css_builder.py:265-276` 现值，
  **一个字符都不改**；与 `CATEGORY_RAMP` / `CATEGORY_TINTS` 并列为唯一出处，附注说明暗色值此前只有 CSS 一处、本票只是把它提到真值层。
- [ ] A2 前量一次基线：`make build` 后把 `playbook/assets/style.css` 复制为 `/tmp/style.before.css`
  （本票的验收线是它**逐字节不变**，所以必须在改动前取快照，不能事后补）。
- [ ] A3 `css_builder.py` 浅色块（164-175）与暗色块（265-276）的 24 行字面量改为由三张表 **f-string 生成**；
  生成的**行文本格式**（两空格缩进、`--domain-N: #HEX;`、行序）必须与抄掉的原文一致，否则 `style.css` 会产生非零 diff 而看不出真因。
- [ ] A4 新增 `paper2skills-skills/playbook-generator/tests/test_category_ramp_sync_contract.py`：
  - 生成的 CSS 浅色 12 项 `== CATEGORY_RAMP`，暗色 12 项 `== CATEGORY_RAMP_DARK`；
  - 浅色与暗色的**槽位号对齐**（`--domain-7` 两侧都是第 7 项，防「值对了槽位错」）；
  - `ramp_var()` 反查：`CATEGORY_RAMP` 每个字面量都能反查到**自己那一格**的 `var(--domain-N)`；
  - **变异自测**：临时篡改 `CATEGORY_RAMP` 任一项而不同步另外两处，测试必须变红（这条是本票存在的理由，缺它等于没加门禁）。
- [ ] A5 验收三件套，全部实测记录进本段：① `make check` 全绿（合同测试基线 424 + 本票新增条数）；
  ② `diff /tmp/style.before.css playbook/assets/style.css` → **零输出**；③ 变异自测确实抓到注入。
- [ ] A6 **不做**：不改任何颜色值、不改任何顺序、不动 `var(--domain-N)` 的引用点、不碰 `CATEGORY_TINTS` 的内容。

## Ticket A2 · 清掉按槽位硬编码的色引用（与 A 同批）

- [ ] B0 全库清点已实跑过一轮，只有三处命中，逐条判定（见 ADR §2.4 表）：
  `config/playbooks_data.py:324/350/371` **要改**；`builders/graph_js_builder.py:163-165` 是完整 12 槽数组，**不改**；
  `tests/test_evidence_residual_contract.py:178` 是 fixture 字面量，**不改**（过一遍确认不消费真值）。
- [ ] B1 把 `playbooks_data.py` 那三处的 `var(--domain-3/12/7)` 改为**按色名**取槽：走 `ramp_var(<色名>)`，
  或改成与其他条目一致的实体键取色由 `_apply_category_ramp()` 填充。选哪种以**渲染结果不变**为准。
- [ ] B2 对账：改前后各渲染一次目标页，`grep` 出的实际 `var(--domain-N)` 槽位号必须相同
  （这是把「绑槽位」换成「绑色」而不顺手改设计）。
- [ ] B3 复跑 A5 三件套。

## Ticket C · 列数边界守卫（防 §1.7.4 的 4px 回退）

- [ ] C1 给 `.grid` 的最大列数加一条断言：由 `minmax(220px,1fr)` + `gap 12px` + `.content` 可用宽 1144px 推出当前 ≤4 列；
  超过即失败，消息里写明「距离档 5 进入可达集合后，1–5 联合上限 28.56° < 30°，全部色距保证作废」。
- [ ] C2 该断言并入 `make check`，与本票的 sync 测试同处一套合同。
- [ ] C3 反向验证：临时把 `.content` 加宽 8px 应让断言变红，改回即绿。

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
