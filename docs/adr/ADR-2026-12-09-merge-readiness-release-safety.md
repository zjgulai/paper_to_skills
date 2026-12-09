---
title: 合并就绪批 ADR——单一发布链路的上线前体检与提交隔离
doc_type: architecture
module: paper2skills
topic: adr-merge-readiness-release-safety
status: accepted
created: 2026-12-09
updated: 2026-12-09
owner: self
source: ai
---

# ADR: 合并就绪批——单一发布链路的上线前体检与提交隔离

## 决策

1. **发布目标只有 `skill.sagegogo.com`（`81.68.192.59`，`make live-gate` → `make check` → `make deploy`）这一条链路**。这是 2026-12-08 用户裁定的延续，本批据此删除 `deploy.yml`（`fb7f0fc`）——**path-A 静态目录替换链路不进 CI 就等于不存在**，留着它会让"绿"和"上线"脱钩：CI 通过的那条路径根本不产生线上变化。
2. **线上现状以 HTTPS 回读为准，不以本地 git 状态推断**。本批推翻了「这两批修复从未上到线上」的说法：`build-report.json` 实测 `1660 / 25 / 11879 / built=2026-12-07T23:04:58`，即 1,660 卡语料已在线上，缺的是 `23f92d4` 那一行 href。**「修复未上线」与「语料未发布」是两件事**，此前混为一谈导致把可发布状态误判为未发布状态。
3. **发布守卫用派生不变量，不用冻结魔数**。`build_release_candidate.py` 原先断言 `skill_pages==1373 / domains==25 / edges==15337`（`15337` 本身是被解析器 bug 撑起来的虚高值），语料增长后必然红。改为从打包目录反算 `{skill_pages, domains, edges}` 与报告比对，并保留下限 `MIN_SKILL_PAGES = 1000` 与 CI 的 `assert r['skill_pages'] > 1000` 同口径——**下限挡真坏（截断构建），等值挡不了任何事**（`9f16f6d`）。
4. **大小写类缺陷不能靠本地内链检查看守**。macOS APFS 大小写不敏感，本批实证：把 `23f92d4` 回退后重建，`check_internal_links` 仍报 missing 0。该缺陷类只能走线上 HTTPS 或专门的大小写审计。因此本批步骤 1 的读法从「跑内链门」改为「逐文件 grep 硬编码大写域名 href + 直读命中行定性」，结果真实硬编码 **0 处**（`interactive_pages.py:1059/1073` 是 `${rootPrefix()}` 模板串里的假阳性）。
5. **并行会话的改动面按读者侧吸收，不替它改代码**。UI 会话同日重写 9 个 builder + 新增 `lint_design_tokens.py` / `DESIGN.md`，并把 `check: lint contract-tests`（`Makefile:61` / `:68` / `:76`）接入。本批实测 `lint-tokens` rc=0、账目 `47,879` 闭合，故今天不阻塞 `make check`；但 **`live 72` 是信息级非闸面残留，不得报成「72 个失败」也不得报成「token 外无裸色」**。`WorkbenchReleaseSafetyTests` 与新 lint 图的口径调和留作用户单列项（步骤 6），不在本批顺手改。
6. **改动隔离优先于效率**：并行工作区下每次提交只 stage 显式路径，提交后必查 `git show --stat`（先例 `9f16f6d` 3 文件、`fb7f0fc` 2 文件）。步骤 3 因此**只做验证不做重施加**——`python3` → `sys.executable` 已在盘上，`git diff --stat` = 1 文件 / +5 −4，测试 4 passed / 2.17 s；再套一遍会造出重复改动。
7. **文档状态本身要核谱系**。上一批把「修 radar 量尺」和「补 `card_structure` 棘轮」列为待办，本批核实两者早已在 `d24fb1a`（HEAD 祖先）落地：全库无存活 `[:600]` 判据，`config/card_structure_baseline.json` 已填充（`roadmap_cards 66 / gap_slots 1 / missing_cards 1 / frontmatter_cards 0 / hash_cards 0`）。**"未验证" 不是 "已完成" 的反面**——不做这层核实就会重复劳动并把已完成的事当成绩再报一次。
8. **约定选取需双重依据且逐文件归属**。四份文档的 `module` 取 `paper2skills`：依据是最近类比（round23/24 基础设施批）+ 最新约定，而非多数票。全库直方图 `paper-to-skills` 17 / `paper2skills` 7 看似前者占优，逐文件归属后发现 17 全部来自另一条 orgmap 内容系列（作者漂移）。**聚合直方图会被无关系列污染，计数不能替代归属。**同理 slug 不续 `roundN` 计数——`docs/strategy/` 已有 round29/30/31，说明该计数正由另一条线活跃持有，本批用描述性 slug `merge-readiness-release-safety`。

## 后果

- 发布链路由 `fb7f0fc` 起**只剩 `build-check.yml`**。CI 绿不再等价于线上更新，等价关系只在 `make deploy` 的首跳断言上成立（未知路径 404 + 线上 `(skill_pages, edges, generated_at)` 三元组与本地全等）。
- `23f92d4` 的修复位于 `main` 但线上仍供那条大写 href，故**线上唯一可见缺陷仍在**。是否发布、以什么范围发布，由用户在步骤 4 的四个选项中选定；本批保持不部署、不推送、不合并。
- `make check` 的语义会随 UI 会话提交而变（新增 `lint` 依赖 `build`，且 `build` 现在被 `make check` 触发）。**本批因此不在 `playbook/` 上构建**——`generated_at` 在同一会话内移动了三次（18:27:09 → 20:05:38 → 20:49:54），证明该目录由并行会话持有写入。
- `paper2skills_common/git_provenance_b1_owner_decisions.py` 中 `.github/workflows/deploy.yml` 的两条引用（键 633、依赖值 758）**保留不动**：实测它们不产生 on-disk 存在性断言（只经 `list(_PRIMARY_DEPENDENCY_PATHS.get(...))` 消费），属冻结的 B1 owner-decision 元数据。删除工作流不会让这些条目变红，但这是个需知情的结论，已在此披露。
- `docs/receipts/`、`docs/ops/RESIDUAL_RISK_REMEDIATION_PLAN_2026-08-22.md`、`logs/`、`artifacts/p0-*` 中仍写着 `1373 / 25 / 15337` 或 `deploy.yml` 的地方**一律不改**——它们是时点证据，改写等于伪造历史。
- AGENTS.md 的 Current State「线上当前口径」行现记 `1,357 / 10,406 / built=2026-10-08T00:31:51`，与实测 `1,660 / 11,879 / 2026-12-07T23:04:58` 不符；按项目规则该段数字由脚本生成、不手抄，所以刷新动作排在文档之后的步骤 5，并把「修复未上线」与「语料未发布」拆成两种表述。
- 记忆 `fbe99b02-7a9f-4ee8-997a-d9ee98939d05` 的结尾「线上未部署」在本批被实测证伪，须在步骤 5 校正；否则下一个会话会继承同一个错误前提并重做这个判断。
