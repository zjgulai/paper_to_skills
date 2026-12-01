# P2S Temp Provenance Review Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在不读取临时文件内容、不删除或移动任何对象的前提下，把上一门禁的 `27` 个 `PRIVATE_TMP/p2s-*` 目录根分为可审议的纯生成输出、应保留证据和证据不足项，并给出 isolated Git target 的位置建议。

**Architecture:** 以上一容量回执、固定 `9320754996` bytes guard 和当前 27-root path-set SHA-256 为边界。逐根只采集 allocated size、目录类型、owner/device/symlink/stat、`lsof`、Git/venv/build/evidence marker、仓库引用计数和生成输出形态；输出只保留 basename SHA-256。分类采用 fail-closed 规则，任何 unknown、symlink、活动占用、Git、证据 marker 或非纯生成结构均不得进入 cleanup 候选。

**Tech Stack:** Python 3 标准库、Apple Git `2.50.1`、`du`、`lsof`、`rg`、Markdown/JSON/CSV；不安装依赖。

**Spec:** `artifacts/p0-8e-storage-capacity-readonly-inventory-2026-08-24/receipt.md`

## Global Constraints

- 本批仅执行 hash-bound `p2s-*` temp provenance read-only review 与 repository-external sibling owner-decision preparation。
- 不删除、移动、quarantine 或修改 temp/cache；不停止进程；不创建 branch/worktree/ref；不 build、deploy、访问生产或扫描 Docker。
- 不读取临时文件内容、`.env`、credentials、数据库或用户文档；临时根只输出 `sha256:<basename digest>`。
- `p2s-*`、mtime、`build-report.json` 或目录大小均不能单独证明可删除；必须同时满足纯生成结构、明确重建入口、无引用、无 Git/evidence marker 和完整 freshness guards。
- 位置建议不是 owner 决定：`owner_decision=null`、`creation_authorized=false`、`cleanup_authorized=false`。
- 功能目录不是 Git checkout；canonical checkout 不修改。Superpowers 的 isolated-worktree 建议受本门禁禁止创建 target 的更窄授权覆盖。

---

## 事实、推断与未验证项

### 已确认事实

- 上一 inventory ID 为 `p2s-storage-capacity-2ede0fccfa2307ab`，`27` 个目录根当时合计 `2725761024` bytes；本轮初探瞬时增加 `81920` bytes，随后两次正式复验均回到 `2725761024` bytes，最终 drift 为 `0`。
- 当前目录 path-set 以换行分隔的排序 root IDs 计算，SHA-256 为 `36d77152b766a18930f18d5478094fca2da0c3bae5d7c8f612f006eaab0113b3`；早期诊断值使用了字面量 `\\n` 分隔，不作为正式 binding。
- `PRIVATE_TMP` 当前另有 `12` 个同前缀普通文件；它们不是上一门禁的目录 roots，本批不审查、不纳入候选。
- `13` 个根符合纯生成输出形态：`12` 个根只有一个 `playbook/` 子目录且含 `playbook/build-report.json`，另 `1` 个根自身含 `build-report.json` 且顶层 21 项与当前 `playbook/` 顶层集合一致；合计 `1592164352` bytes。
- 纯生成输出绑定的 generator 为 `paper2skills-skills/playbook-generator/scripts/build_playbook.py`，当前 SHA-256 为 `549804f277c3e327c99aa4c5e4b79254694295bc871694111dfd885efefa4b17`。
- Canonical HEAD/tree 保持 `dc4912a065b42eadd36303e9b865de78dba2a47c` / `8e8820a8f3e5b7e1fa91b112e9cfa1035a416247`，clean、worktree count `1`，proposed target 不存在。

### 合理推断

- 13 个纯生成形态 roots 可以作为 `rebuildable_cleanup_candidate` 提交 owner 裁决，因为其范围仅包含 generator-owned 输出形态，并且存在仓库内明确重建入口。
- 其余 roots 含 venv/symlink、candidate/determinism evidence、仓库引用、附加未知对象或非生成结构，不能仅凭名称或 mtime 证明可恢复，必须 preserve 或 defer。
- 推荐把 isolated target 放在 canonical checkout 的 repository-external sibling：`CANONICAL_PARENT/paper_to_skills-p0-8e-b1-forward-port-91ac6c77`。该位置避免污染无 Git 的功能目录，也不要求修改 canonical `.gitignore`；但它仍与 canonical 位于同一卷，不能绕过容量 guard。

### 未验证项

- 13 个历史生成输出是否仍承担 owner 未记录的人工对比用途；因此本批不删除，必须由 owner 对 hash-bound 清单另行裁决。
- 其余证据不足 roots 的创建命令、恢复依赖和唯一性；本批不通过读取内容扩大调查。
- 清理任一候选后的实际 APFS reclaim 和 free-space 稳定性。

## 单一假设、复现与验收

**根因假设：** 27-root 队列中存在可通过元数据和生成结构证明范围纯净的可重建输出，同时证据/运行态/未知 roots 可被 fail-closed 地隔离。

**预测：** 至少一个 root 同时满足 pure generated-output shape、zero Git/venv/evidence marker、zero symlink/owner/device/stat/open finding、zero repository reference；所有不满足项均不会进入候选。

**稳定复现：** 固定目录类型过滤与 path-set SHA，重复运行同一 scanner；要求两轮 JSON/CSV/summary byte-identical，root reconciliation `27/27`，raw basename 泄漏 `0`，mutation flags 全为 false。

**验收：** 产生 27-row owner review queue；候选、preserve、defer 数量和 bytes 完整对账；位置 recommendation 与 owner decision 分离；canonical/B1-B3 基线无漂移；free-space guard 仍按新鲜样本判定。

## 执行清单

### Task 1: 冻结 scope 与基线

**Files:**
- Read only: `artifacts/p0-8e-storage-capacity-readonly-inventory-2026-08-24/receipt.md`
- Read only: `/Users/pray/project/Github/repos/paper_to_skills`
- Create: this plan

**Interfaces:**
- Consumes: previous root count `27`、allocated bytes `2725761024`、guard `9320754996`。
- Produces: current 27-root path-set SHA、scope drift、Git boundary 和 no-mutation constraints。

- [x] **Step 1:** 重读上一计划/回执与 residual Task 18，确认下一门禁和停止边界。
- [x] **Step 2:** 复核功能目录非 Git、canonical exact/clean、worktree count `1`、target absent。
- [x] **Step 3:** 将首次 `39` 条目探针修正为 directory-only；排除 `12` 个普通文件，复现 `27` 个 roots。

### Task 2: 构建 hash-bound provenance queue

**Files:**
- Read only: `PRIVATE_TMP/p2s-*` directory metadata
- Read only: project docs/artifacts/logs reference index
- Create: `artifacts/p0-8e-p2s-temp-provenance-review-2026-08-24/candidate/p2s-temp-provenance-review.json`
- Create: identical JSON under `determinism-verify/`

**Interfaces:**
- Produces: basename digest、allocated bytes、tree guards、markers、reference count、shape evidence 和 disposition。

- [x] **Step 1:** 对 27 个目录采集 `du`、owner/device/symlink/stat、oldest/newest mtime 与 marker counts；不读取内容。
- [x] **Step 2:** 运行 bounded `lsof +D`；timeout、stderr 或非 0/1 exit 统一 defer。
- [x] **Step 3:** 以 `rg -l -F` 只计仓库引用文件数，不输出匹配内容或 raw temp basename。
- [x] **Step 4:** 按固定分类函数生成 27-row queue，并计算 canonical JSON content SHA-256。

Evidence: review ID `p2s-temp-provenance-e62b452cf5c6faa8`；content SHA-256 `c8baa127009bfefa92bde584a223641b54bfb2788d3f7f70157af966aab52bbb`；13 个 candidate / 9 个 preserve evidence / 0 个 active runtime / 5 个 defer。

### Task 3: 编译 owner route 和位置建议

**Files:**
- Create: `artifacts/p0-8e-p2s-temp-provenance-review-2026-08-24/candidate/p2s-temp-owner-review.csv`
- Create: `artifacts/p0-8e-p2s-temp-provenance-review-2026-08-24/candidate/p2s-temp-provenance-summary.md`
- Create: identical files under `determinism-verify/`

**Interfaces:**
- Consumes: Task 2 逐根 classification。
- Produces: owner-review queue、conditional capacity math 和 sibling recommendation；不产生 owner decision。

- [x] **Step 1:** 仅将纯生成输出、zero-guard、zero-reference roots 标为 `rebuildable_cleanup_candidate`；所有 evidence/unknown roots 标为 `preserve_evidence` 或 `defer_insufficient_evidence`。
- [x] **Step 2:** 记录 `owner_decision=null`、`cleanup_authorized=false`；候选 exact path 解析和删除命令不进入工件。
- [x] **Step 3:** 推荐 `CANONICAL_PARENT/paper_to_skills-p0-8e-b1-forward-port-91ac6c77`，同时保持 `location_owner_decision=null`、`target_creation_authorized=false`。

Evidence: candidate bytes `1592164352`；preserve evidence bytes `742760448`；defer bytes `390836224`；combined conditional pool 与上一 clean caches 合计 `7722872832` bytes，reference sample 上仅形成理论 margin `2474492108` bytes。

### Task 4: 确定性复验、治理同步与回执

**Files:**
- Create: `artifacts/p0-8e-p2s-temp-provenance-review-2026-08-24/receipt.md`
- Update: `docs/ops/RESIDUAL_RISK_REMEDIATION_PLAN_2026-08-22.md`
- Update: `AGENTS.md`
- Update: this plan

**Interfaces:**
- Consumes: candidate/verify artifacts、fresh Git/capacity probes。
- Produces: L2 read-only receipt 与唯一下一独立 gate。

- [x] **Step 1:** 校验 candidate/verify `3/3` byte-identical、JSON internal digest、CSV `27/27`、bytes 对账、forbidden scan 与 mutation flags。
- [x] **Step 2:** 重跑 Markdown link contract、canonical/target boundary、B1/B2/B3 counts/delta/SHA 和 fresh free-space guard。
- [x] **Step 3:** Review 本批 diff，确认无 raw basename、无越权动作、无未记录漂移。
- [x] **Step 4:** 仅在新鲜证据通过后声明本门禁完成；下一 gate 仍需 owner 独立批准 exact cleanup allowlist 和 sibling location。

Evidence: same-path metadata replay `27/27` exact，candidate guards `13/13`；Markdown contract `1 passed in 0.01s`；canonical exact/clean、worktree `1`、target/ref absent；B1/B2/B3 `58/73/70`、delta `4/0/0`、tracked SHA `9c5f1c6e14fbda28c5621da13c8405c0010f7564331312ecf4662b17a59b66f4`。Fresh verification set F2 三次 free 均未通过 guard，最后 shortfall `4111732532` bytes。

## 本门禁明确不做

- 不删除、移动、压缩或 quarantine 13 个 conditional candidates，也不触碰其余 14 个 roots 或 12 个同前缀普通文件。
- 不清理 `.npm/_cacache` 或 secondary cache；它们仍属于另一个 owner-authorized cleanup gate。
- 不创建 repository-external sibling、branch、worktree 或 ref，不 forward-port B1/B2。
- 不把理论 reclaim、生成结构、mtime 或 `owner_decision=null` 表述成实际清理、owner 批准或容量通过。
