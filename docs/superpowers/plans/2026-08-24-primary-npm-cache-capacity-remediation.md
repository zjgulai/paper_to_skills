# Primary NPM Cache Capacity Remediation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 仅清空已验证可重建的 `HOME/.npm/_cacache` 内容，以最小破坏面修复 isolated Git target 的容量 guard，同时保持项目、P2S temp queue、其他缓存、Git 和生产不变。

**Architecture:** 以上一容量 inventory 和本轮 user authorization 为输入，先把 exact target inode、owner/device/tree、process/`lsof`、dry-run count、`.npm` sibling digest、P2S path-set 与 canonical Git 状态冻结为 preflight。执行前在同一进程重新校验全部绑定，仅对 target 子项运行一次 `find -P ... -xdev -depth -mindepth 1 -delete`；随后用完全相同的容量和边界探针分类为改善、无变化或变差。

**Tech Stack:** Python 3 标准库、BSD `find`、`du`、`lsof`、Apple Git `2.50.1`、Markdown/JSON；不安装依赖。

**Spec:** `artifacts/p0-8e-p2s-temp-provenance-review-2026-08-24/receipt.md`

## Global Constraints

- 本批用户授权绑定 SHA-256 为 `8efd2bd13c9b52b40e98facb0c63c7f1104e5ab0acb52c8fa43015dc841a398b`；解释范围仅为执行上一结论推荐的 primary cache-only remediation。
- 唯一允许修改的对象是 `HOME/.npm/_cacache` 的子项；根目录本身保留，不触碰 `.npm/_npx`、secondary caches、27 个 P2S roots、12 个同前缀普通文件或用户项目。
- 清理不可原地回滚；恢复方式仅为未来 npm 按需重新下载。不得为了回滚复制 5.6GB cache。
- 任一 path/inode/owner/device/symlink/stat/process/`lsof`/dry-run/sibling/Git binding 漂移即 fail closed，清理字节为 0。
- 不停止进程、不安装依赖、不访问网络、不扫描 Docker、不读取 secrets、不创建 branch/worktree/ref、不 build/deploy、不访问生产。
- 容量通过要求 postcheck 中连续 5 个 free-space 样本全部不低于 `9320754996` bytes；通过即停止，不执行第二批清理。
- Evidence grade：preflight 只为 L2 local read-only；只有 user authorization 与实际 cleanup/postcheck 同时具备后，才可声明 L4 authorized local side effect。生产仍为 unchanged。

---

## 事实、推断与未验证项

### 已确认事实

- Preflight target allocated bytes `5565665280`，待删除子项 `18377`；tree 为 `9296` directories、`9082` files、`0` symlink、`0` owner/device/stat error。
- `lsof` open records `0`，active npm/npx process count `0`；BSD find dry-run 与 tree reconciliation 为 `18377/18377`。
- 三个 baseline free samples 为 `5199228928 / 5199355904 / 5199323136` bytes，均低于 guard；最小样本 shortfall `4121526068` bytes。
- 理论清理后 margin 为 `1444139212` bytes。
- Exact target binding SHA-256 `0c40a1ffa2bbe581719f8fdeba7dbe7d2fe30027c592a19ae6ee15a41e6920f6`；`.npm` 六个 sibling metadata digest `62e958ba067cb15be328a5fbcb3dca886fbeb7fce7905bd67cfd5eecca1b493d`。
- P2S roots 保持 `27` / `2725761024` bytes，path-set SHA-256 `36d77152b766a18930f18d5478094fca2da0c3bae5d7c8f612f006eaab0113b3`。
- Canonical HEAD/tree exact/clean，proposed target absent。

### 合理推断

- 单一 primary cache 足以覆盖当前 shortfall，并比清理 13 个历史 P2S outputs 更少涉及业务证据和恢复依赖。
- 如果实际 free-space 未上升到 guard，原因更可能是 APFS/concurrent writer accounting，而不是还应立即扩大删除范围。

### 未验证项

- 实际 APFS reclaimed blocks 与 `df` 增量；只能在清理后观测。
- 后续 npm 下载成本和网络可用性；本批不触发下载。
- Repository-external sibling 的 owner location decision 和 Git target creation authorization；本批保持为空。

## 单一假设与稳定复现

**假设：** primary npm content-addressed cache 是当前容量 NO-GO 中足以单独修复 guard 的最小可重建对象。

**预测：** 清空其 `18377` 个子项后，target allocated bytes 降至最小目录开销，连续 5 个 free samples 全部达到 guard，其他 sentinels 与 canonical Git 不变。

**相同复现步骤：** 采集 target allocated bytes/entry count、`df` free bytes、`.npm` sibling digest、P2S root count/path-set/bytes、canonical HEAD/tree/clean 和 target/ref absence。修改前后字段完全相同，仅 target content 与 free-space 允许变化。

**结果分类：** 五个样本全部通过且边界不变为“改善”；target 清空但 guard 仍失败为“无变化/未解决”；free 降低、sentinel 漂移或越界为“变差”。本计划只允许一个修改轮次；失败后不得叠加 secondary 或 P2S cleanup。

## 执行清单

### Task 1: 冻结授权、根因假设和 baseline

**Files:**
- Read only: `artifacts/p0-8e-p2s-temp-provenance-review-2026-08-24/receipt.md`
- Read only: `HOME/.npm/_cacache` metadata
- Read only: `/Users/pray/project/Github/repos/paper_to_skills`

**Interfaces:**
- Produces: exact authorization binding、guard、target/sibling/P2S/Git sentinels 和 baseline capacity samples。

- [x] **Step 1:** 复核上一 NO-GO、用户当前执行指令和 primary-first 推荐。
- [x] **Step 2:** 运行 owner/device/symlink/stat/process/`lsof`/dry-run guards；所有字段通过。
- [x] **Step 3:** 冻结 target binding、`.npm` sibling digest、P2S path-set/bytes 和 canonical Git boundary。

### Task 2: 写入可审计 preflight

**Files:**
- Create: `artifacts/p0-8e-primary-npm-cache-capacity-remediation-2026-08-24/preflight/primary-npm-cache-preflight.json`
- Create: this plan

**Interfaces:**
- Consumes: Task 1 evidence。
- Produces: L2 preflight artifact；所有 mutation flags 为 false。

- [x] **Step 1:** 写入 logical target、authorization hash、capacity prediction、全部 guards 和 scope exclusions。
- [x] **Step 2:** 记录不可回滚边界和唯一允许的 destructive command shape。

### Task 3: Round 1 exact primary cleanup

**Files:**
- Modify outside repository: contents under `HOME/.npm/_cacache`
- Preserve: the `HOME/.npm/_cacache` root directory

**Interfaces:**
- Consumes: exact preflight inode/device/owner/sibling/P2S/Git bindings。
- Produces: one logged local cleanup side effect or a fail-closed no-op。

- [x] **Step 1:** 在执行进程内重跑全部 freshness guards，任何 mismatch 立即退出且不删除。
- [x] **Step 2:** 仅运行 `/usr/bin/find -P /Users/pray/.npm/_cacache -xdev -depth -mindepth 1 -delete` 一次。
- [x] **Step 3:** 确认根目录仍存在、owner/mode/inode 保持绑定且剩余子项为 0。

Evidence: all freshness guards pass；destructive command `1` 次、return code `0`；删除 `18377` 子项，root binding 保持且 immediate child count `0`、allocated bytes `0`。

### Task 4: 同路 postcheck 与止损

**Files:**
- Create: `artifacts/p0-8e-primary-npm-cache-capacity-remediation-2026-08-24/postcheck/primary-npm-cache-postcheck.json`

**Interfaces:**
- Produces: actual released target blocks、five-sample guard verdict、sentinel reconciliation 和 round result。

- [x] **Step 1:** 重跑 target `du`/entry count 和连续 5 个 free samples。
- [x] **Step 2:** 重算 `.npm` sibling digest、P2S path-set/bytes、canonical/target/ref boundary。
- [x] **Step 3:** 若 guard 通过则立即停止；若失败，记录 Round 1 未解决，不运行第二个 destructive command。

Evidence: five samples `5/5` pass，minimum free `10700648448`、minimum margin `1379893452` bytes；npm sibling、P2S、canonical、target/ref sentinels exact；second destructive command `0`。

### Task 5: 回执、治理同步与最终验证

**Files:**
- Create: `artifacts/p0-8e-primary-npm-cache-capacity-remediation-2026-08-24/receipt.md`
- Update: `docs/ops/RESIDUAL_RISK_REMEDIATION_PLAN_2026-08-22.md`
- Update: `AGENTS.md`
- Update: this plan

**Interfaces:**
- Produces: L4 authorized-local cleanup receipt 或 fail-closed receipt；不得宣称生产或 Git target readiness。

- [x] **Step 1:** 校验 pre/post artifact hashes、删除计数、scope sentinels 和 no-secret/no-Docker/no-production flags。
- [x] **Step 2:** 重跑 Markdown link contract、B1/B2/B3 tracked subset、canonical/target boundary。
- [x] **Step 3:** Review 本批文件和实际 side effect，移除任何越界声明或未验证状态。

Evidence: pre/post SHA-256 `5d58be2bb419579c8faab14f5dd2c66d8560eded9b8abaf9e6d9753452d91563` / `d2ebd751259f432a25dd31c69f97cf0213348f686eed0f3ffbd236db01a24b7a`；artifact contract pass；Markdown contract `1 passed in 0.01s`；B1/B2/B3 `58/73/70`、delta `4/0/0`、tracked SHA exact；full pytest `373` collected、exit `0`、`1` skipped；final document contract `14/14` pass。

## 本门禁明确不做

- 不清理 `.npm/_npx`、secondary caches、P2S temp roots、dirty Git workspace、Codex/OpenCode runtimes或用户数据。
- 不执行第二轮删除；Round 1 不足时仅产生下一诊断建议。
- 不选择或创建 sibling worktree，不 forward-port，不 commit/push/PR。
- 不把理论 margin 当成实际 reclaim，也不把本地 cleanup 当成生产证据。
