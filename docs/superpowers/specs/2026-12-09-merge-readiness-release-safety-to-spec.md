---
title: 合并就绪批 spec——上线前体检的输入、交付物与门禁
doc_type: architecture
module: paper2skills
topic: merge-readiness-release-safety-spec
status: stable
created: 2026-12-09
updated: 2026-12-09
owner: self
source: ai
---

# 合并就绪批 Spec

## 输入

| 输入 | 取值（本轮实测） |
|---|---|
| 提案 | `docs/strategy/2026-12-09-merge-readiness-release-safety-proposal.md` |
| 线上基线 | `https://skill.sagegogo.com/build-report.json` → `skill_pages=1660 / domains=25 / edges=11879 / generated_at=2026-12-07T23:04:58` |
| 本地基线 | `playbook/build-report.json` → 同 `1660 / 25 / 11879`，`generated_at=2026-12-09T20:49:54`，`provenance{commit=fb7f0fc0…, branch=fix/merge-readiness, dirty=true}` |
| 远端基线 | `main` = `ecca758`（PR #5 合并提交，2026-12-09T10:24:13Z）；本地 HEAD = `fb7f0fc`，其祖先链含 `9f16f6d / 23f92d4 / daac189 / 828a5d8 / dc8e80a / d24fb1a` |
| 工作树状态 | 14 个已跟踪改动 + 3 个未跟踪新文件，归属为并行 UI 会话的 v7「Lapis × Stripe」设计系统改版（未提交） |
| 待修缺陷 | 线上 `/domains/index.html` 有 **1** 处 `href="/domains/07-NLP-VOC.html"` → 404（小写版 200）；源 `builders/catalog_pages.py:1057`；修复 `23f92d4` 已在 `main` 未发布 |
| 唯一发布链路 | `make live-gate` → `make check` → `make deploy P2S_LIVE_GATE=DEPLOY-AUTHORIZED`，目标 `root@81.68.192.59:/opt/paper2skills-workbench`（compose 项目 `paper2skills-workbench`，容器 `p2s-web` / `p2s-api`） |
| CI | `.github/workflows/build-check.yml`（名 `Build & Check`）为 `.github/workflows/` 唯一文件（`deploy.yml` 已由 `fb7f0fc` 删除并实测确认不再触发） |
| 机器取值 | `Makefile.local`（gitignore）：`PYTHON := .venv/bin/python`、`P2S_SSH_KEY := /Users/pray/project/Sage_hub/developID/key_20261027.pem` |

## 交付物

1. **四份文档**（本批的写面）：提案、本 spec、`docs/superpowers/plans/2026-12-09-merge-readiness-release-safety-to-ticket.md`、`docs/adr/ADR-2026-12-09-merge-readiness-release-safety.md`。增量 +4 个文件，**不改任何代码与站点产物**。
2. **一个隔离提交**：`paper2skills-services/tests/test_commercial_home_diagnosis_contract.py` 的 `python3` → `sys.executable`（`import sys` + 四处 subprocess 调用）。预期 `git show --stat` = **1 文件 / +5 −4**。改动已在盘上，本批只做验证与提交，**不得重复施加**。
3. **两份审计读数**（只读，结论交并行会话）：
   - 大小写翻转审计：8 个被改构建器逐文件 `href 总数/含大写数`，真实缺陷 **0**；`interactive_pages.py:1059/1073` 两处命中判定为 `rootPrefix()` 假阳性。
   - token 门实测：`live 72` 为非闸面残留（卡片正文 + `agent-report.html` 内联 style），`assets/style.css` 的 `#7FB082` / `#C6E8CC` 由 `CHROME_ALLOWED` 放行；账目 `47,879 = 47,879` 闭合。
4. **AGENTS.md 两处真值校正**（交付物 5 的写面）：「线上当前口径」行的 `1,357 / 10,406 / built=2026-10-08T00:31:51` → 实测 `1,660 / 11,879 / 2026-12-07T23:04:58`；并把「修复未上线」与「线上未发布」拆成两句表述。
5. **一条记忆校正**：`fbe99b02-7a9f-4ee8-997a-d9ee98939d05` 结尾「线上未部署」改为「线上已发布 1,660 卡语料，但仍在供那条大写 href，`23f92d4` 未生效」。

## 门禁

| 门 | 命令口径 | 本轮期望/实测值 |
|---|---|---|
| 合同测试 | `.venv/bin/python -m pytest -o addopts='' -q <该文件>` | **4 passed / 2.17 s**（已两次实测）；提交前后都需复测 |
| 全套 CI 等价 | 同 CI 的 `mas/tests paper2skills-services/tests paper2skills-skills/playbook-generator/tests` | **448 passed + 160 subtests**（把 `.venv/bin` 放 PATH 前）；此前 4 个失败已证明是裸 `python3` 环境所致 |
| 内链 | `check_internal_links.py playbook --json-out …` | `html_files=1940 / references_checked=110,566 / missing_count=0 / missing_unique_count=0`，rc=0 |
| token 门 | `lint_design_tokens.py playbook` | **rc=0**（退出码必须在无管道下取），且 `live` 残留作为信息级读数一并上报 |
| 业务轴资产门 | `validate_taxonomy_assets.py` / `--self-test` | PASS / self-test 全绿；基线取名规则是 `sorted(glob("taxonomy-baseline-*.json"))[-1]`，故 `…-2026-12-09.json` 排末位 |
| 发布授权门 | `make live-gate` | 七项按序校验，不符退出码 **2**；本批**不执行部署** |

**验收反例（门禁必须能变红）**：若把 `23f92d4` 那行改回大写并重建，内链门在本地**不会**报错（APFS 大小写不敏感）——所以该缺陷类的验收只能走线上 HTTPS 逐跳，或专用大小写审计。这条已在本批用实测确认，是「为何需要专门审计步骤」的依据。

## 方法约束（继承收敛批全部教训）

- **只读优先**：步骤 1、2 全为只读；不在并行会话正在写的目录里构建（`generated_at` 三次变动是其活跃的硬证据），token 门直接跑现成 `playbook/`。
- **改动隔离**：只 stage 本批明确的文件路径，禁止 `git add -A`；每个提交用 `git show --stat` 核对文件数与增删行数（本批先例：`9f16f6d` = 3 文件、`fb7f0fc` = 2 文件）。
- **不重复施加已有改动**：提交前先 `git diff` 确认目标改动是否已在盘上——本批步骤 3 正是这样发现「已应用未提交」。
- **退出码取在被测命令上**：任何 `rc=$?` 不得跟在管道之后；结论型数字必须独立取一次。
- **计数型结论先直读命中行**：`[A-Z]` 会匹配函数名；「0 处缺陷」需以直读排除假阳性为前置。
- **文档状态需逐次核谱系**：写作前重新取一次 `git log`，且必须核实「已落地项」（`content[:600]` 尺子与棘轮基线均在 `d24fb1a`，是 HEAD 祖先，**不是本批待办**）再描述为待办。
- **约定选取需双重依据 + 逐文件归属**：`module` 取 `paper2skills`，依据是最近类比（round23 spec/ticket、round24 全套、ADR-round23/24 两个运维题材）与最新约定收敛；同时如实记录两种拼法在仓内都成文（17 `paper-to-skills` / 7 `paper2skills`），带连字符那批全是 orgmap 内容系列的书写漂移，**聚合直方图不足以定值**。
- **授权边界**：本批授权覆盖步骤 1–3 与 5 的操作面；**不含部署、推送、合并**，不含改动并行会话任何文件，不含改写 `docs/receipts/`、`docs/ops/RESIDUAL_RISK_REMEDIATION_PLAN_2026-08-22.md`、`logs/`、`artifacts/p0-*` 等时点证据。步骤 4（发布）与 6（遗留裁定）逐项待用户决定。
- **密钥纪律**：`key_20261027.pem` 保持在仓库外、不打印、不提交；任何输出不含凭据。
