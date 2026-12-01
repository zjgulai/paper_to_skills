# P0-8E Git Provenance 恢复预检回执

执行日期：`2026-08-23`  
门禁结果：`PARTIAL_L2_LOCAL_CANONICAL_BASELINE_IDENTIFIED`  
迁移状态：`NO_GO_PENDING_OWNER_MIGRATION_DECISION`  
当前工作区：`/Users/pray/project/paper_to_skills`  
Canonical remote：`https://github.com/zjgulai/paper_to_skills.git`

## 1. 结论

已定位并用远端只读查询确认唯一 canonical baseline：`main@dc4912a065b42eadd36303e9b865de78dba2a47c`。已在独立 sibling 目录创建 shallow、blobless、no-checkout fresh clone，并完成当前无 Git 工作区与 exact canonical HEAD 的路径及 SHA-256 对账。

对账证明当前目录不是“缺少 `.git` 但内容基本等同”的 checkout，而是与 canonical HEAD 大幅分叉的工作快照。直接 `git init`、复制 `.git` 或用 canonical 文件覆盖当前目录都不能恢复真实历史，并可能破坏现有功能。因此本批只建立 provenance 基线和迁移前证据，不执行迁移。

## 2. 稳定复现、单一假设与最小动作

### 修改前复现

- 在当前目录执行 `git status`、`git rev-parse --git-dir`、`--git-common-dir` 和 `--show-toplevel`，均稳定返回 exit `128`：`fatal: not a git repository (or any of the parent directories): .git`。
- 当前目录及已检查祖先目录不存在 Git metadata，无法证明 branch、commit、dirty state、diff 或 Git 回滚点。

### 单一根因假设

Git provenance 缺失的根因不是 remote 不存在，而是当前工作目录已经脱离 canonical checkout；如果能固定 canonical remote 和 exact HEAD，路径及内容对账会显示该快照与 canonical tree 的实际分叉范围。

### 最小动作

1. 只读检查同名可信 clone `/Users/pray/project/Github/repos/paper_to_skills`：`main`、非 shallow、工作区干净、upstream 为 `origin/main`。
2. 用 `git ls-remote` 独立确认 GitHub `main` 与可信 clone HEAD 相同。
3. 因本机仅约 `7.2GiB` 可用、canonical tracked payload 约 `2.317GiB`，没有执行完整复制；改用约 `480K` 的 blobless、no-checkout fresh clone。
4. 用 fresh clone 固定 commit/tree，用同 commit 的干净完整 clone提供 canonical bytes；没有写入或覆盖当前功能树。

### 同路径复验结果

- Fresh clone HEAD：`dc4912a065b42eadd36303e9b865de78dba2a47c`。
- Fresh clone tree：`8e8820a8f3e5b7e1fa91b112e9cfa1035a416247`。
- `git fsck --connectivity-only --no-progress`：PASS。
- 结果分类：provenance 可追溯性得到局部改善，但当前工作区仍不是 Git checkout，迁移门禁仍为 NO-GO。

## 3. Canonical 固定证据

| 项目 | 结果 |
|---|---|
| Remote | `https://github.com/zjgulai/paper_to_skills.git` |
| Branch | `main` |
| Remote / trusted clone / fresh clone HEAD | `dc4912a065b42eadd36303e9b865de78dba2a47c` |
| Tree | `8e8820a8f3e5b7e1fa91b112e9cfa1035a416247` |
| Canonical tracked blobs | `6086` |
| Canonical tracked bytes hashed | `2488044931` |
| Canonical manifest SHA-256 | `83a53afdf1eb96120d385c3cdc180c9e17935d7830a960c4f85e51f57758c82e` |
| Fresh clone | `--depth 1 --filter=blob:none --no-checkout` |
| Fresh clone promisor objects | `5919` missing blobs, expected by `blob:none` |
| Fresh clone connectivity | PASS |

`--no-checkout` 会使普通 `git status` 把未展开的 tracked files显示为删除；这是刻意不下载 2.317GiB payload 的结果，不是远端 tree 删除。Fresh clone 仅用于 commit/tree provenance，不作为可运行工作树。

## 4. 内容对账

| 分类 | 数量 |
|---|---:|
| Canonical tracked blobs | `6086` |
| Byte-identical | `3384` |
| Different SHA-256 | `1181` |
| Canonical-only | `1520` |
| Type mismatch | `0` |
| `.env*` 内容跳过 | `1` |
| Current files seen（含本回执） | `33634` |
| Current-only（含本回执） | `29069` |

确定性摘要：

| 摘要 | SHA-256 |
|---|---|
| Comparison ledger | `ed415484d41dfaf8652477a983d0941c4ec8ba0e4d2b10eac42dfb0f263bcab5` |
| Different path set | `b879405acdb2d07700ad8ee79705a21ea77f672aed7be887dbf6aa386d7fa629` |
| Canonical-only path set | `da764e8f0a77beff2660825f89c1a675e60efd0d7f83ce738472d99be399e90e` |
| Current-only path set（含本回执） | `6cf3c2f211b52d33a423ecc872314f7f2a9140b63b938bf7854534980870bd81` |

主要差异分布：

- `different`：`playbook=812`、`paper2skills-vault=337`、`paper2skills-skills=14`、`paper2skills-services=5`、`mas=5`，以及少量顶层/公共库文件。
- `canonical-only`：以 `.evo=1133`、`.playwright-mcp=193`、`.omo=84` 和历史资源为主。
- `current-only`：以 `venv=21480`、`.preview=4077`、`graphify-out=1426`、`playbook=745`、`artifacts=439` 为主。

对账没有输出任何文件内容；`.env*` 内容未读取。其余文件只做流式 SHA-256，不做语义采集或外传。

## 5. 已执行 TODO

- [x] 稳定复现当前 Git boundary。
- [x] 发现唯一同名可信 clone，并脱敏验证 remote。
- [x] 用远端只读查询固定 exact `main` HEAD。
- [x] 创建独立 blobless fresh clone并验证 commit/tree 连通性。
- [x] 对 canonical tracked paths 做 SHA-256 分类。
- [x] 汇总 current-only、canonical-only 和 differing 路径集合及确定性摘要。
- [ ] 在任何迁移、复制、提交或覆盖前取得 owner 的重大变更裁决。

新鲜验证：

| 验证 | 结果 |
|---|---:|
| Git boundary 原始复现 | exit `128`，稳定复现 |
| Remote/trusted/fresh exact HEAD | `3/3` 一致 |
| Fresh clone connectivity | PASS |
| 最终 SHA-256 对账断言 | PASS；全部数量及 4 个摘要一致 |
| P0-8E-PF 相关契约 | `9 passed in 2.22s` |
| 统一契约套件 | `351 passed, 115 subtests passed in 103.53s` |

本批没有修改 Python 或 JavaScript 源码，静态类型检查不适用。

## 6. 推荐的下一独立门禁

推荐采用“selective forward-port into canonical clone”，不对当前目录注入 `.git`：

1. 保留当前目录和 canonical clone，不互相覆盖。
2. 按 `运行代码 / 测试 / 配置 / 文档 / 生成物 / 环境产物` 六类生成可审阅 migration manifest。
3. 先排除 `venv/`、缓存、preview、graphify 输出、数据库/checkpoint、日志和其他环境产物。
4. 每次只迁移一个子系统到新的 canonical 工作分支；运行该子系统定向测试和全量回归。
5. 每批展示 exact diff，等待 owner 决定保留、改写或放弃。

该路径会影响版本历史和现有功能组织，属于重大修改；本批不自动执行。

## 7. 边界

本批新增 sibling audit clone、本地计划证据与本回执。没有修改运行代码、当前 Host 配置、能力真值、数据库、生产或远端仓库；没有读取 secrets、没有 commit、push、PR、merge、部署、重启、角色变更或外部发送。
