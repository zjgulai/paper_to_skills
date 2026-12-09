---
title: 合并就绪批 提案——单一发布链路收口与上线前体检
doc_type: analysis
module: paper2skills
topic: merge-readiness-release-safety-proposal
status: stable
created: 2026-12-09
updated: 2026-12-09
owner: self
source: ai
---

# 合并就绪批 提案：单一发布链路收口与上线前体检

## 背景

上一批（收敛批）把发布链路收敛为**唯一目标** `81.68.192.59` / `skill.sagegogo.com`，并落地六个本地提交、经 PR #5 合并进 `main`：

| 提交 | 内容 | 改动面（`git show --stat` 实测） |
|---|---|---|
| `dc8e80a` | 文档与脚本收敛为单一发布链路 | 10 文件 / +437 −199 |
| `828a5d8` | `live-gate` 补发布溯源守卫，机器相关取值改走 `Makefile.local` | 7 文件 / +97 −27 |
| `daac189` | 基线文档追加 §9 单一发布目标裁定与实测差值 | 1 文件 / +296 −10 |
| `23f92d4` | 领域索引页硬编码大写域名 href 改为 slugify 口径 | 1 文件 / +1 −1 |
| `9f16f6d` | 候选包门禁由冻结等值改为派生不变量，链接检查输出逐条明细 | 3 文件 / +56 −11 |
| `fb7f0fc` | 退役 path-A 候选工作流 `deploy.yml`，合同测试改钉唯一发布链路 | 2 文件 / +21 −68 |
| `ecca758` | PR #5 合并提交（GitHub merge commit，非 squash） | — |

合并后 `main` 与本地工作树都还在动：**并行的 UI 会话正在改站点外观**（14 个已跟踪文件被改 + 3 个未跟踪新文件，详见「现状取证」），且本批起点处发现一条**先前判断是错的**——线上并非「未部署」状态。因此本批的定位不是继续改代码，而是**把发布前置条件量清楚、把已经落到盘上的事实校正到文档里**，并把「要不要发布」这个决定以完整证据交到用户手上。

## 选题（本批六步，各自可单独批准）

| # | 步骤 | 性质 | 本轮状态 |
|---|---|---|---|
| 0 | 预检：确认 step 3 的目标改动是否已在盘上 | 只读 | **已做**——改动已存在且未提交，故 step 3 不得重复施加 |
| 1 | 审计并行会话在飞的构建器是否重新引入「大小写翻转」缺陷类 | 只读 | **已测**——0 处硬编码大写域名 href；他们的构建过内链门 |
| 2 | 实测新加的 `make lint-tokens` 门当前是否挡路 | 只读 | **已测**——真实 rc=0，残留属信息性 |
| 3 | 落地 step 0 发现的那处隔离改动（独立可提交） | 本地提交 | 验证已做（4 passed / 2.17 s），**提交待发** |
| 4 | 发布 `main` 到线上（修掉线上那条 404） | 需授权 | **未做**，四个方案待用户选 |
| 5 | 文档与记忆的真值校正（AGENTS.md 线上口径行 + 域名链路记忆） | 本地写 | **未做** |
| 6 | 归属与遗留项裁定（path-A 工具、新基线、合同测试与新 lint 图、分支收口） | 需用户裁定 | **未做** |

## 现状取证

### 一、线上真实状态（推翻「未部署」前提）

本会话早前依据 AGENTS.md 的「Current State」表断言线上仍是第三十一批 `built=2026-10-08T00:31:51 / 1,357 页 / 10,406 边`、本批修复均未上线。**该说法错**。实时回读 `https://skill.sagegogo.com/build-report.json`：

```
skill_pages=1660  domains=25  edges=11879  generated_at=2026-12-07T23:04:58
```

即：线上**早已**发布 1,660 卡口径的语料，AGENTS.md 那张表是**滞后文档**而不是**发布缺口**。真正未上线的是本批之前的四个 2026-12-09 提交（`23f92d4` / `9f16f6d` / `fb7f0fc` / 合并 `ecca758`）——它们不改语料规模，只改 CI、门禁与一处 href。教训：**「线上没变」和「文档没更新」是两件事，必须分别取证**；把文档的滞后当成发布的滞后，会导出完全错误的下一步。

### 二、线上唯一可见缺陷（本批的实际收益点）

| 项 | 实测 |
|---|---|
| 位置 | `https://skill.sagegogo.com/domains/index.html` |
| 症状 | `href="/domains/07-NLP-VOC.html"` 首跳 **404**；小写 `/domains/07-nlp-voc.html` 返回 **200** |
| 范围 | 该页 **1 处**，其余抽查页面 0 处 |
| 根因 | 构建器写文件走 `skill_parser.slugify`（小写），而 `builders/catalog_pages.py:1057` 的 href 硬编码大写 |
| 本地状态 | `23f92d4` 已改为 `href='07-nlp-voc.html'`，已在 `main`，**未发布** |
| 为何本地测不出 | macOS APFS 大小写不敏感；同类缺陷此前已在线上用 HTTPS 逐跳才发现 |

### 三、并行会话的进行中改动（本批不动，只登记与审计）

`git status --short` 实测 **14 个 ` M` + 3 个 `??`**：

- 已跟踪改动：`Makefile`、`test_commercial_home_diagnosis_contract.py`、`build_playbook.py`、九个 `builders/*.py`、`config/playbooks_data.py`、`diagnostic_generator.py`
- 未跟踪：`DESIGN.md`（48,727 B，v7「Lapis × Stripe」设计系统规范，声明 `builders/css_builder.py` 的 `build_css()` 是唯一样式真值源）、`artifacts/taxonomy-baseline-2026-12-09.json`、`scripts/lint_design_tokens.py`
- 内容性质：设计 token 迁移（裸 hex → `var(--*)`），非业务逻辑改动
- 活跃证据：`playbook/build-report.json` 的 `generated_at` 在本会话内从 `18:27:09` → `20:05:38` → `20:49:54` 三次变动，`provenance.generator_sha256` 同步变化 → **他们正在重建**，所以本批**不往 `playbook/` 写**（避免踩到对方在飞的构建）

**扩展的发布链**：`Makefile:16` 新增 `TOKENS := …/lint_design_tokens.py`，`:61` 把 `lint` 改为 `lint: build lint-tokens`，`:68` 新增 `lint-tokens: build`，`:76` 的 `check: lint contract-tests` 因此间接把 token 门接进 `make check` → `make deploy`。这一改动顺带修掉一处同类缺陷（`| python3 -c` → `| $(PYTHON) -c`，与 step 3 的裸解释符是同一病）。**后果**：`make check` 的语义变了，本仓库里钉 Makefile 链路的 `WorkbenchReleaseSafetyTests` 需重新对齐——列进步骤 6。

### 四、步骤 1 与 2 的实测读数

**步骤 1（大小写翻转审计）**：对所有被改的构建器逐文件数「硬编码 href」与其中含大写者——`build_playbook.py` 4/0、`agents_pages.py` 3/0、`catalog_pages.py` 32/0、`commercial_pages.py` 43/0、`experts_view.py` 1/0、`page_shell.py` 17/0、`diagnostic_generator.py` 2/0、`interactive_pages.py` 13/**2**。那 2 处经直读为 `:1059` 与 `:1073` 的 JS 模板字面量 `` href="${rootPrefix()}business/${esc(n.id)}.html" ``，大写来自函数名 `rootPrefix()` 里的字母 P，**不是**硬编码 slug → 判定为探针假阳性。**结论：0 处真实缺陷**。以他们的当前构建跑 `check_internal_links.py`：`html_files=1940 / references_checked=110,566 / missing_count=0 / missing_unique_count=0`，rc=0。

**步骤 2（token 门）**：对他们的 `playbook/` 跑 `lint_design_tokens.py`（**不重建**，只读现成产物）：

```
raw 47,879 = isolated_datauri 0 + chart_skin 3,320 + token_fallback 44,249
           + css_comment 61 + token_decl 171 + hex3_ambiguous 6 + live 72   → 账目闭合 OK
真实退出码（不带管道取 $?）：rc=0
```

**两个都必须说清的半truth**：① rc=0 **不等于**「站点没有 token 外的颜色」——72 处 `live` 残留在**未设门的表面**（卡片正文把颜色当被讲述的知识、`agent-report.html` 内联 `<style>` 的 `#151D32`）；② rc=0 **也不等于**「有 72 个失败」——只有 chrome 参与判定，且 `assets/style.css` 的 `#7FB082` / `#C6E8CC` 由 `CHROME_ALLOWED` 显式放行（打印态与恒定深色代码区）。准确表述：**门当前为绿，信息级残留 72 处**。

另记一次探针自纠：第一次我把 `rc=$?` 取在管道 `| tail` 之后，量的是 `tail` 的退出码。改为 `> /tmp/tok.txt 2>&1; echo rc=$?` 才拿到真值。

### 五、上一批「待做」里有两项其实早已落地

scope A 原列「修 `content[:600]` 存在性尺子」与「在 `card_structure.py` 加棘轮」。逐项取证后**两项都不是本批待办**：

| 项 | 证据 |
|---|---|
| 尺子 | 全库脚本**无任何存活的 `[:600]` 代码**（只有 `builders/page_shell.py:654` 与 `card_structure.py:37` 的散文说明）。`card_structure._fm_text()`（`:33–43`）与 `page_shell.frontmatter_block()`（`:648–662`）按**整段** frontmatter 判存在性，二者同口径 |
| 病根量法 | 窗口是**字符数不是结构**：实测 5 张 `04-供应链` 卡的 `roadmap_phase:` 落在第 604 / 617 / 629 / 633 / 641 字符——字段明明存在却被判缺失 |
| 棘轮 | 框架与**已填充基线**都在盘上：`config/card_structure_baseline.json`（5,118 B）`roadmap_cards=66 / gap_slots=1 / missing_cards=1 / frontmatter_cards=0 / hash_cards=0`，并含 `rule` 与 `roadmap_rule` 两段成文理由；`write_baseline()`、hash 棘轮、`code3_unmapped` 棘轮齐备 |
| 归属 | 两者都在 `d24fb1a`，而 `d24fb1a` **是 HEAD 的祖先**，且不在本批六个提交之内 |

顺带一条：`d24fb1a` 同时新建了约 40 张实卡（`Skill-RD-Critical-Chain-Lab-Schedule-Buffer.md` 等），这是语料现为 1,660 的部分成因——引用规模时必须连带说明。

## 方案

1. **步骤 3 落一个隔离提交**：只 stage `paper2skills-services/tests/test_commercial_home_diagnosis_contract.py`（`import sys` + 四处 `python3` → `sys.executable`），`git show --stat` 验证恰好 1 文件 / +5 −4；不碰并行会话任何文件。归属上它属于「合同测试对本地解释器的鲁棒性」，与他们的 token 迁移无关，故计入本批。
2. **步骤 5 做两处真值校正**：AGENTS.md 的「线上当前口径」行按实测改写（1,660 / 25 / 11,879 / `2026-12-07T23:04:58`），并把「本批修复未上线」与「线上未发布」分开表述；记忆 `fbe99b02` 结尾那句「线上未部署」同样要改——真实缺口是**线上仍在供那条大写 href**，所以今天的 `23f92d4` 修复尚未生效。
3. **步骤 4 交给用户四选一**（推荐 a）：
   - (a) 现在发布 `main`（`ecca758`），只修线上那 1 个 404，语料规模不变，`make deploy` 全程走现有守卫。**推荐**：收益明确、面最小、回滚点由 `pre-tag` 自动建。
   - (b) 等并行会话提交后再发，一次带上外观改版——需先解决 `make check` 语义变化与合同测试对齐。
   - (c) 手工只发 `23f92d4` 那一行——绕过 `make deploy` 的守卫矩阵，本仓库已明令禁止。
   - (d) 暂不发布，接受线上继续存在 1 个 404。
4. **步骤 6 留给用户裁定的四项**：`paper2skills-services/deploy/` 里 path-A 工具（6 个 candidate 脚本、2 个 conf、4 个 stage 目录、3 个 rollback 脚本，全部指向已退役链路）的去留；是否提交未跟踪的 `artifacts/taxonomy-baseline-2026-12-09.json`（门禁按 `sorted(glob(...))[-1]` 取名，文件名即顺序）；`WorkbenchReleaseSafetyTests` 与新 lint 图的重对齐；以及待 UI 会话提交后的本地分支收口（切回 `main`、退役 `fix/merge-readiness`）。
5. **明确不做**：不部署、不推送、不合并（发布与远端动作需逐步授权）；不改并行会话任何文件；不改 `playbook/` 生成产物；不改写 `docs/receipts/`、`docs/ops/RESIDUAL_RISK_REMEDIATION_PLAN_2026-08-22.md`、`logs/`、`artifacts/p0-*` 这些时点证据。

## 过程教训（含本批自己犯的）

- **文档滞后 ≠ 发布滞后。** 我用 AGENTS.md 的表推断线上状态，得出「什么都没上线」的错误结论；一次 `curl` 就推翻了它。凡「线上是什么」必须回读 `build-report.json`，不能引用仓内表格。
- **聚合直方图会被无关文档系列污染。** 本批定 `module` 取值时先看全局频次（`paper-to-skills` 17 vs `paper2skills` 7），再看分目录直方图——两者都指向带连字符的形式，包括 `docs/adr/`。**逐文件归属**才发现带连字符那批全部是 orgmap 内容系列（round19–22 全套 + round23 的 proposal 一份），即同一系列内部的书写漂移，而 infra/运维题材（round23 spec+ticket、round24 全套、`ADR-…-round23-ops-scenario3`、`ADR-…-round24-ops-scenario4`）用的都是 `paper2skills`。本批取 **`module: paper2skills`**，依据是「最近类比 + 最新约定」双重支持；同时如实记录：**两种拼法在仓库内都成文存在（17 / 7），没有任何 infra 题材文档早于本批**。另注 `orgmap`（42 处）属并行轮次系列，不由本批占用。
- **仓库文档约定不是单值的。** 此前我仅凭 round27/28 两份样例就写下「ADR 用 `doc_type: architecture`、`topic` 前缀 `adr-`」。六份抽样即证伪：round25/26 用 `knowledge`，`topic` 有三种形状（`<slug>-adr` / `roundN-adr` / `adr-roundN-slug`）。本批仍取 `architecture`（多数且有模板样例）与 `adr-` 前缀（最近两份），但表述为**可辩护的选择**而非唯一规则。
- **退出码要取在被测命令上。** `| tail` 之后的 `$?` 量的是 `tail`。凡「这个门现在绿不绿」这类判定，先把输出重定向到文件再单独取 `$?`。
- **「门绿」必须连残留一起报。** 只说 rc=0 会让人以为颜色治理已完成；只说 72 处残留会让人以为门在挡路。设置与范围（只闸 chrome）决定这两个数字同时成立。
- **写文档前先核已落地的东西。** scope A 的两项「待办」实际已在 HEAD 祖先 `d24fb1a` 内完成。若照原计划写，会产出「本批修了尺子」这种假账，也会让人重复去改一个已经正确的实现。
- **探针的假阳性来自模式而非缺陷。** `[A-Z]` 匹配到 `rootPrefix()` 的大写 P。计数型结论在报出前必须直读命中行。
- **不要在别人正在写的目录里构建。** `generated_at` 三次跳动是他们活跃的硬证据，本批全部检查走现成产物。
