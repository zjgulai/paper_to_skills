# Storage Capacity Read-only Inventory Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在不删除、移动或读取文件内容的前提下，定位 isolated Git target 容量缺口的安全候选、阻断项和下一步精确 owner decisions。

**Architecture:** 以上一门禁固定的 `9320754996` bytes guard 为单一判据，对预先限定的标准缓存和 `/private/tmp` 第一层执行聚合元数据扫描。候选必须分别记录 allocated bytes、owner/device/symlink/tree/lsof guard；用户项目、dirty Git、活动 runtime、Docker、数据库、凭据和 TCC 未覆盖区域全部 fail closed。输出只含 HOME/PRIVATE_TMP 逻辑路径或 basename SHA-256，不写入真实绝对路径和文件内容。

**Tech Stack:** Python 3 标准库、Apple Git `2.50.1`、`du`、`lsof`、Markdown/JSON/CSV；不安装依赖。

**Spec:** `artifacts/p0-8e-isolated-git-target-readiness-2026-08-23/receipt.md`

## Global Constraints

- 本批授权仅为 broader read-only storage inventory 与 worktree location decision preparation。
- 不删除或移动文件，不停止进程，不创建 branch/worktree/ref，不复制或 forward-port 源码。
- 不扫描、统计或修改 Docker；不读取 `.env`、credentials、数据库、用户文档或任何文件内容。
- `/private/tmp` 名称、`cache`、`tmp`、`backup` 和 mtime 均不是删除证明；Git、唯一证据、恢复依赖、owner/device/symlink/process/lsof 任一未知即保持 blocked。
- 当前功能树无 Git；只修改 B4/B5 计划、聚合工件和治理索引，不触碰 B1/B2/B3 四路径或 canonical checkout。
- 同一容量问题两轮未解决后停止第三轮扩大诊断；不得通过降低 `6 GiB` reserve 或改用 partial checkout 制造通过。

---

## 事实、推断与未验证项

### 已确认事实

- Canonical 仍 exact/clean，HEAD `dc4912a065b42eadd36303e9b865de78dba2a47c`、tree `8e8820a8f3e5b7e1fa91b112e9cfa1035a416247`；worktree count `1`，target 不存在。
- Guard 仍为 `9320754996` bytes。free space 从首个本轮样本 `4274810880` bytes 降至稳定样本 `1124495360` bytes，最新 shortfall 为 `8196259636` bytes。
- `.npm/_cacache` 为最大 clean conditional candidate：`5565665280` bytes、`18377` entries、symlink/owner/device/error/open-file 均为 `0`。
- 六个 secondary clean cache roots 合计 `565043200` bytes；primary + secondary 总计 `6130708480` bytes，按最新样本仍短缺 `2065551156` bytes。
- `.npm/_npx` 有 `76` symlink 和 `1` open record；`.cache/opencode` 有 `25` symlink 和 `2` active processes；两者均 blocked。
- `/private/tmp` 为 `7852855296` bytes。最大 `4762939392` bytes 项是 dirty Git workspace，含 `21` tracked modifications、`31` untracked 和 `1` remote，必须保留。
- `/private/tmp` 下 `27` 个 `p2s-*` roots 合计 `2725761024` bytes；其中 `14` 个有 build marker、`2` 个有 venv marker、`0` 个有 Git root，但未证明可再生性和唯一证据依赖。
- `Library/Caches` 总扫描存在 `9` 个 `Operation not permitted` coverage gaps；不得将其余占用记为 0。

### 合理推断

- 当前容量风险不是单一静态 cache shortfall，而是 shortfall 与约 `3.15 GB` 未解释 free-space 波动叠加。
- 只清理已通过元数据 guard 的缓存不能在最新样本上满足 target guard；下一步应先审查 hash-bound `p2s-*` 临时根的来源和恢复依赖。
- Repository-external sibling 仍是最低维护成本的位置方案，因为它不要求修改 canonical `.gitignore`，但 owner decision 与 creation authorization 仍为空。

### 未验证项

- `27` 个 `p2s-*` roots 中哪些是可确定重建的 build output、哪些是唯一 backup/evidence。
- free-space 下降的完整来源；local snapshots 为 `0`、deleted-open unique size 为 `377455840` bytes、5 秒 writable growth 仅 `22208` bytes，均不足以解释全部下降。
- 删除缓存后的实际 APFS reclaim、网络重下载能力及 guard 稳定性。

## 单一假设、复现与止损

### Round 1

**假设：** 一组标准、可重建缓存足以覆盖 target guard。

**相同复现：** 采集 `free_bytes`，固定 guard，扫描预先限定的 cache roots，计算 `free + candidate_bytes - guard`。

**结果：** 初始样本可形成约 `1.01 GiB` margin；相同 guard 复测时 free 降至 `1124495360` bytes，clean candidates 反而仍短缺 `2065551156` bytes，分类为“变差”。没有执行修改。

### Round 2

**假设：** 活动 writer、deleted-open 文件或 local snapshot 可以解释容量波动。

**相同复现：** 三次 `df/shutil` 采样、`lsof +L1` 去重、APFS/Time Machine snapshot count 和 5 秒 writable-file growth 聚合。

**结果：** free 稳定在约 `1.12 GB` 低位；snapshot `0`、deleted-open unique `377455840` bytes、writable growth `22208` bytes，未解释全部波动，分类为“无解决”。没有执行修改。

**止损：** 两轮均未让同一容量 guard 通过，因此停止第三轮扩大扫描；不进入用户数据、Docker、数据库或系统目录。剩余假设限定为：writer 在采样前已结束、APFS/system accounting 在可见 snapshot 外变化、授权范围外数据增长。

## 执行清单

### Task 1: 冻结 scope、上一回执与 Git/capacity baseline

**Files:**
- Read only: `artifacts/p0-8e-isolated-git-target-readiness-2026-08-23/candidate/isolated-git-target-readiness.json`
- Read only: `/Users/pray/project/Github/repos/paper_to_skills`

**Interfaces:**
- Consumes: previous content SHA `214b2b46d9587decb010c62a4a844734453099ed17c16a0a94136f8ee8df6427` and guard `9320754996`.
- Produces: immutable authorization/source bindings and fresh capacity samples.

- [x] **Step 1:** 校验上一 readiness file/content hash、exact canonical HEAD/tree/clean、worktree count 和 target absence。
- [x] **Step 2:** 记录 confirmation SHA `8efd2bd13c9b52b40e98facb0c63c7f1104e5ab0acb52c8fa43015dc841a398b` 与 scope SHA `1264c3611372645c48d6a930891de7742a6b3bde79499d905467fcdbac6a3845`。

### Task 2: 执行 bounded aggregate inventory

**Files:**
- Read only: fixed standard cache roots under HOME
- Read only: `/private/tmp` top-level metadata

**Interfaces:**
- Produces: allocated bytes、existence、owner/device/symlink/tree/error/lsof aggregates；不输出任意文件名或内容。

- [x] **Step 1:** 扫描 npm/pnpm、Python、Go、Rust、Homebrew、Playwright、Xcode、Codex/OpenCode 等固定 cache roots；absent 与 coverage error 分开记录。
- [x] **Step 2:** 对 clean candidate 运行递归类型/owner/device guard 与 bounded `lsof +D`；不把 process-not-running 替代 open-file check。
- [x] **Step 3:** 对 `/private/tmp` 只做第一层脱敏大小清单；未知 basename 仅保留 SHA-256。

### Task 3: 编译候选、阻断项与位置建议

**Files:**
- Create: `artifacts/p0-8e-storage-capacity-readonly-inventory-2026-08-24/candidate/*`
- Create: identical set under `determinism-verify/`

**Interfaces:**
- Produces: `storage-capacity-inventory.json`、`storage-capacity-cleanup-allowlist.csv`、`storage-capacity-summary.md`。

- [x] **Step 1:** Primary 仅保留 `.npm/_cacache`；secondary 仅保留六个 symlink/open/error 全为 0 的 cache roots。
- [x] **Step 2:** 将 npm npx、OpenCode、uv、Hugging Face、pnpm v3、Codex runtime 和 dirty VOC Git workspace分别标记 blocked/deferred/preserve，不用候选总量掩盖阻断条件。
- [x] **Step 3:** 记录 external sibling 为 recommendation，owner decision 保持 null，creation authorization 保持 false。

Evidence: inventory ID `p2s-storage-capacity-2ede0fccfa2307ab`；content SHA `a56296dc777368731fc9be26c18436e84efe027b6822b954405c1e621d80af67`；candidate/verify `3/3` byte-identical 目标；CSV rows `15`；mutation flags `18/18 false`。

### Task 4: 应用两轮止损并路由下一门禁

**Files:**
- Update: this plan
- Update: `docs/ops/RESIDUAL_RISK_REMEDIATION_PLAN_2026-08-22.md`

**Interfaces:**
- Produces: no-cleanup verdict and one bounded next gate.

- [x] **Step 1:** Round 1 记录 static candidate math 因 free-space volatility 由 margin 转为 shortfall。
- [x] **Step 2:** Round 2 排除 visible snapshot/deleted-open/current writer 足量解释后停止扩大扫描。
- [x] **Step 3:** 下一门禁限定为 `27` 个 hash-bound `p2s-*` roots 的 read-only provenance review，并同时取得 external sibling location owner decision；仍不删除。

### Task 5: 最终验证、回执与停止边界

**Files:**
- Create: `artifacts/p0-8e-storage-capacity-readonly-inventory-2026-08-24/receipt.md`
- Update: `AGENTS.md`
- Update: this plan

**Interfaces:**
- Consumes: candidate/verify artifacts and fresh no-mutation probes.
- Produces: final L2 receipt；不得推进 cleanup 或 target creation。

- [x] **Step 1:** 校验 JSON internal digest、candidate/verify `3/3`、CSV `15/15`、forbidden scan 和 `18/18 false`。
- [x] **Step 2:** 重跑 Markdown link contract、canonical/target boundary 和 fresh free-space guard。
- [x] **Step 3:** 只声明 `PASS_L2_LOCAL_STORAGE_CAPACITY_READONLY_INVENTORY_ASSESSED`；整体保持 NO-GO。

Evidence: JSON internal SHA `a56296dc777368731fc9be26c18436e84efe027b6822b954405c1e621d80af67` valid；candidate/verify `3/3`；CSV `15/15`；forbidden `0`；mutation `18/18 false`。Markdown link contract `1 passed in 0.02s`。Final canonical exact/clean、worktree `1`、target absent；B1/B2/B3 `58/73/70`、delta `4/0/0`、tracked SHA `9c5f1c6e14fbda28c5621da13c8405c0010f7564331312ecf4662b17a59b66f4`。Fresh free `4863725568` bytes 仍低于 guard，shortfall `4457029428` bytes。

## 后续可执行 TODO（本批不执行）

1. 对 `PRIVATE_TMP/p2s-*` 的 `27` 个 hash-bound roots 建立逐项 provenance queue：size、markers、owner/device/symlink/lsof、Git、source binding、是否可重建、是否为唯一 backup/evidence。
2. Owner 对每项选择 `preserve / rebuildable_cleanup_candidate / move_to_external_volume / defer`；没有决定不得清理。
3. Owner 明确 worktree location 是否采用 `paper_to_skills-p0-8e-b1-forward-port-91ac6c77` external sibling。
4. 只有 safe candidate 总量在 fresh free 样本上覆盖 `9320754996` guard 并留出波动余量后，才进入独立 cleanup authorization；每个 exact path 在执行前重新跑 owner/device/symlink/process/lsof guard。
5. Cleanup 完成后以实际 `df` delta 和目录候选耗尽复核；只有 guard 稳定通过，才允许另一个独立门禁创建 target。

## 本门禁明确不做

- 不删除、移动、清空或 quarantine 任何 cache、temp、Git workspace、project、用户数据或系统数据。
- 不运行 npm/pnpm/cache prune，不停止 Node/OpenCode/Codex/Docker 等进程。
- 不创建 Git branch/worktree/ref，不修改 canonical、remote、Host、数据库或生产。
- 不把理论 reclaim、mtime、目录名或缓存标签当成实际释放空间。
