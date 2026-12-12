---
title: 合并就绪批 ticket——上线前体检逐项执行与实测结果
doc_type: workflow
module: paper2skills
topic: merge-readiness-release-safety-ticket
status: stable
created: 2026-12-09
updated: 2026-12-09
owner: self
source: ai
---

# 合并就绪批 Ticket

- [x] 纠正「线上未部署」前提（实测 `https://skill.sagegogo.com/build-report.json` → `1660 / 25 / 11879 / built=2026-12-07T23:04:58`，本会话早先的「未发布」说法作废）
- [x] 定位线上唯一可见缺陷（`/domains/index.html` 上 `href="/domains/07-NLP-VOC.html"` 恰 1 处 → 404，小写版 200；源 `builders/catalog_pages.py:1057`，修复 `23f92d4` 已在 `main` 但未发布）
- [x] 步骤 1 大小写审计（8 个被改构建器逐文件核：真实硬编码大写域名 href **0**；`interactive_pages.py:1059/1073` 两处命中经直读判为 `rootPrefix()` 假阳性；内链 `1940 页 / 110,566 引用 / missing 0 / rc=0`）
- [x] 步骤 2 token 门实测（`lint_design_tokens.py playbook` 无管道取真实 **rc=0**；账目 `raw 47,879 = isolated_datauri 0 + chart_skin 3,320 + token_fallback 44,249 + css_comment 61 + token_decl 171 + hex3_ambiguous 6 + live 72`；`live 72` 为非闸面信息级残留，`#7FB082`/`#C6E8CC` 由 `CHROME_ALLOWED` 放行 → 结论：今天不阻塞 `make check`）
- [x] 步骤 3 验证（改动已在盘上未提交：`import sys` + 四处 `python3` → `sys.executable`，`git diff --stat` = 1 文件 / +5 −4；`.venv/bin/python -m pytest -o addopts='' -q <file>` → **4 passed / 2.17 s**；按「不重复施加」纪律只做验证）
- [x] 核实范围 A 两项其实早已落地（全库无存活 `[:600]` 判据，`card_structure._fm_text` 与 `page_shell.frontmatter_block` 同一口径；`card_structure` 棘轮框架 + `config/card_structure_baseline.json` 已填充 `roadmap_cards 66 / gap_slots 1 / missing_cards 1 / frontmatter_cards 0 / hash_cards 0`；两者均在 `d24fb1a`，HEAD 祖先、非本批产出）
- [x] 摸清并行会话改动面（14 个已跟踪改动 + 3 个未跟踪新文件；`DESIGN.md` 48,727 B v7 规范声明 `css_builder.build_css()` 唯一真值；`Makefile:61` `lint: build lint-tokens`、`:68` `lint-tokens: build`、`:76` `check: lint contract-tests` → `make check` 语义将随其落地而变；`generated_at` 在会话内 18:27:09 → 20:05:38 → 20:49:54，故本批不在 `playbook/` 构建）
- [x] 四份文档 frontmatter 与命名选型定案（`module: paper2skills`，依据最近类比 + 最新约定，并如实记录 `paper-to-skills` 17 / `paper2skills` 7 两种拼法并存；descriptive slug 不续 `roundN` 计数——`docs/strategy/` 已有 round29/30/31）
- [x] 提案落档（`docs/strategy/2026-12-09-merge-readiness-release-safety-proposal.md`）
- [x] spec 落档（`docs/superpowers/specs/2026-12-09-merge-readiness-release-safety-to-spec.md`）
- [x] ticket 落档（本文件）
- [x] ADR 落档（`docs/adr/ADR-2026-12-09-merge-readiness-release-safety.md`）
- [x] 步骤 3 落隔离提交（仅 stage `paper2skills-services/tests/test_commercial_home_diagnosis_contract.py`；提交后 `git show --stat` 断言 = 1 文件 / +5 −4，并复测 4 passed）—— 已落 `0141cfe`，实测 `1 file changed, 5 insertions(+), 4 deletions(-)`；复测 `4 passed in 1.65s`
- [x] 步骤 5 AGENTS.md 真值刷新（「线上当前口径」行 `1,357 / 10,406 / built=2026-10-08T00:31:51` → `1,660 / 11,879 / 2026-12-07T23:04:58`；并把「修复未上线」与「语料未发布」分开表述；基线数字仍由 `build_taxonomy_baseline.py` 生成，不手抄）—— 已刷 10 行（含第 20 行标题的过期构建时间戳）；每个数字都标注了量尺，HR-4 那格改引门禁自打印值
- [x] 步骤 5 记忆校正（`fbe99b02-7a9f-4ee8-997a-d9ee98939d05` 结尾「线上未部署」→ 线上已含 1,660 卡语料、仍在供那条大写 href、`23f92d4` 未生效）—— 回读全文核后**未改写**：该记录第 3 段已逐条载有这三条事实，改写只会重复
- [ ] 步骤 4 发布（**待用户选定 a/b/c/d 后才动**：(a) 仅收 `23f92d4` 一行修复、最小 diff 上线；(b) 等并行会话提交后一并上线；(c) 先本地验证不上线；(d) 不发布只留档。默认推荐 (a)）
- [ ] 步骤 6 用户裁定项（`paper2skills-services/deploy/` 里 path-A 工具的处置；是否提交未跟踪的 `artifacts/taxonomy-baseline-2026-12-09.json`；`WorkbenchReleaseSafetyTests` 与新 lint 图（`Makefile:61` / `:76`）的口径调和；UI 会话提交后的本地分支收敛——切 `main` 并退役 `fix/merge-readiness`）

## 本批明确不做

- 不部署、不推送、不合并（最新批准未选发布选项，步骤 4 保持未执行）。
- 不改并行 UI 会话的任何文件，不在其正在写入的 `playbook/` 上构建。
- 不改写 `docs/receipts/`、`docs/ops/RESIDUAL_RISK_REMEDIATION_PLAN_2026-08-22.md`、`logs/`、`artifacts/p0-*` 这些时点证据。
- 不动 48 张空壳卡（范围 A 裁定），不再加 A 池检索启发式（P4 冻结）。
- 不打印、不提交任何密钥；`key_20261027.pem` 保持仓库外。
