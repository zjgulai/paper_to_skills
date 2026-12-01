# Capacity Regression Delta Inventory Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use `superpowers:executing-plans` to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 仅通过 bounded、metadata-only 差分，判断此前登记的 15 个 storage surfaces 是否足以解释 isolated Git target 的当前容量回退，并输出下一步可审议 TODO。

**Architecture:** 绑定上一 storage inventory、P2S provenance、primary npm cleanup postcheck 与最新 target preflight；将 `HOME/.npm/_cacache` 的 postcleanup baseline 固定为实际 `0`，其余 surfaces 使用各自最近一次已保存 allocated-byte evidence。用完全相同的 scanner 运行两次，采集逻辑路径级 `du`、root metadata、open-record aggregate、P2S hash-bound path-set、`PRIVATE_TMP` aggregate、local snapshot/deleted-open aggregate 和 5 个 free-space 样本。输出只含逻辑路径、basename SHA-256、聚合数字和布尔边界，不读取文件内容或输出 raw private-tmp basename。

**Tech Stack:** Python 3 标准库、BSD `du`、`lsof`、`tmutil`、Apple Git `2.50.1`、Markdown/JSON/CSV；不安装依赖、不访问网络。

**Specs:**
- `artifacts/p0-8e-storage-capacity-readonly-inventory-2026-08-24/candidate/storage-capacity-inventory.json`
- `artifacts/p0-8e-p2s-temp-provenance-review-2026-08-24/candidate/p2s-temp-provenance-review.json`
- `artifacts/p0-8e-primary-npm-cache-capacity-remediation-2026-08-24/postcheck/primary-npm-cache-postcheck.json`
- `artifacts/p0-8e-worktree-location-target-creation-preflight-2026-08-24/receipt.md`

## Global Constraints

- 当前用户指令只恢复上一 stop-loss 指定的 `bounded_capacity_regression_readonly_delta_inventory`；不授权删除、移动、停止进程、扫描 Docker、读取秘密、创建 branch/worktree/ref、forward-port、build、deploy、数据库或生产操作。
- Evidence grade 最高为 `L2-local-read-only-metadata`。盘点成功不等于 cleanup authorization、target readiness 或生产证据。
- 功能树不是 Git checkout；本批仅写计划、聚合 evidence 和治理记录。`superpowers:executing-plans` 的 isolated-worktree 前置条件受禁止 target creation 的更窄门禁覆盖。
- 固定 capacity guard 为 `9320754996` bytes；不得降低 `6 GiB` reserve、改用 sparse/no-checkout 或单次高点制造通过。
- Exact 15 surfaces：primary npm cache、6 个 secondary cache、5 个 blocked/deferred cache/runtime、1 个 hash-bound dirty Git workspace、1 个 P2S prefix group；`PRIVATE_TMP` total 只作重叠诊断，不加入 15-root 合计。
- `du`/`lsof`/snapshot timeout、permission error、root/path-set drift 或无法解析均标为 unknown/defer，不以 0 代替。
- 两次相同 scanner 后即结束；本批不提出第二根因假设、不执行第三次 scan，也不基于结果自动清理。

## 已确认事实、推断与未验证项

### 已确认事实

- Primary cleanup postcheck 曾达到 `5/5`，minimum free `10700648448` bytes；随后 target preflight 两组 `0/5`，minimum 从 `6627848192` 降至 `4536696832` bytes。
- 本批写入前单点基线 free 为 `5226483712` bytes，相对 guard shortfall `4094271284` bytes；它只是启动读数，不是稳定结论。
- `.npm/_cacache` 上一 preflight allocated bytes 为 `0`；此前 storage inventory 的其余 bounded surfaces 和 P2S group 均有 hash/allocated evidence。
- Canonical 仍为 clean `main`，HEAD `dc4912a065b42eadd36303e9b865de78dba2a47c`、tree `8e8820a8f3e5b7e1fa91b112e9cfa1035a416247`、worktree count `1`；proposed target 未创建。

### 合理推断

- 若当前缺口主要来自已登记 bounded surfaces，current positive allocated-byte deltas 应至少覆盖同一轮 five-sample minimum 对 guard 的 shortfall，并能定位到一个或多个逻辑 root。
- Repository-external sibling 仍是最低维护成本位置，但容量、location owner decision 和 target creation authorization 是三个独立条件。

### 未验证项

- 15 个 bounded surfaces 中是否存在足量净增长，以及该增长是否在两次 scanner 间稳定。
- APFS accounting、deleted-open 或 exact allowlist 之外的 volume allocation 是否贡献主要缺口。
- 任一 candidate 是否仍可重建、可安全清理以及清理后的实际 reclaim；本批不作这些结论。

## 单一假设与稳定复现

**假设：** target capacity regression 的主要来源位于此前登记的 exact 15 bounded surfaces；以 primary postcleanup `0` 和其余最近保存 allocated evidence 为 baseline，当前 positive deltas 足以覆盖本轮 capacity shortfall。

**预测：** 两次 scanner 都能解析相同 15 个 logical items；至少一个 item 为 positive delta，positive delta total 不小于各轮 `guard - minimum_free`，且 root/path-set identity 无漂移。

**相同复现步骤：** 每轮依次采集 5 个 free-space samples、15-item allocated/root guards、P2S root count/path-set、`PRIVATE_TMP` total、local snapshot count、deleted-open aggregate 和 target/canonical boundary；第二轮使用相同排序、逻辑映射和命令 timeout。

**结果分类：** 两轮均覆盖 shortfall 且 identity exact 为“改善：根因范围已定位”；两轮不足覆盖但边界稳定为“无变化：假设被证伪”；free/identity/coverage 明显恶化为“变差”。任何结果都只进入 owner review，不触发修改。

## 执行清单

### Task 1: 冻结授权、source bindings 与 baseline

**Files:**
- Read only: four spec artifacts above
- Read only: canonical Git metadata
- Create: this plan

- [x] **Step 1:** 校验 source file SHA、schema/result/boundary 字段和上一 stop-loss 的 next gate。
- [x] **Step 2:** 记录当前指令 SHA、窄 scope、单一假设、预测和结果分类。
- [x] **Step 3:** 复核 functional non-Git、canonical exact/clean/one-worktree、target/ref absence 和新 evidence path absence。

Evidence: storage/P2S internal digests valid；source file SHA-256 分别为 `642a27812a3d535fc5e70b0d6670eee83848fb3229dc7fe4d12aea979a80092c`、`54190f4621ce26294b0c5d9194261d9db5ddf50609ca35753cc8e8de8ff2f5f5`、`d2ebd751259f432a25dd31c69f97cf0213348f686eed0f3ffbd236db01a24b7a`、`fbf639fec1b8b55269b3f4a5a64b9e39f3961ea562fb950ce454e869dc94a4f4`；instruction/scope SHA-256 为 `8efd2bd13c9b52b40e98facb0c63c7f1104e5ab0acb52c8fa43015dc841a398b` / `b057ffb3bd2f9e07e02d5cfdf80aedec8a324fe67e3e3488e4de8a674a744a98`。Canonical exact/clean/one-worktree，新 plan/evidence path 写入前不存在。

### Task 2: Round 1 exact bounded metadata inventory

**Files:**
- Read only: exact logical roots from the saved 15-row inventory
- Read only: `/private/tmp` first-level metadata and volume aggregates

- [x] **Step 1:** 采集连续 5 个 free-space samples，固定 guard 与 minimum shortfall。
- [x] **Step 2:** 对 13 个固定 HOME roots运行 `du`/root `lstat`/aggregate open-record checks；不输出 open paths。
- [x] **Step 3:** 通过 basename SHA-256 解析 dirty Git root，通过 `p2s-*` directory-only hash set 解析 P2S group；不输出 raw basenames。
- [x] **Step 4:** 采集 `PRIVATE_TMP` total、local snapshot count 和 deleted-open aggregate；coverage error 独立记录。

Evidence: Round 1 free samples minimum `6311116800`、shortfall `3009638196` bytes；15/15 `du`/root guards pass，open records aggregate `2`；dirty hash match `1`、P2S `27/27` identity exact；`PRIVATE_TMP` total `7945338880`、snapshot `0`、deleted-open `139` unique / `622794873` logical bytes，commands 均为 exit `0`。

### Task 3: 差分计算与假设裁决

**Files:**
- Read only: Round 1 frozen result and source baselines

- [x] **Step 1:** 对 15 items 计算 baseline/current/signed delta/positive delta；禁止把 `PRIVATE_TMP` total 与其子项重复相加。
- [x] **Step 2:** 计算 positive delta coverage ratio、current theoretical reclaim 和 preserve/blocked/defer routes。
- [x] **Step 3:** 保持 `cleanup_authorized=false`、`location_owner_decision=null`、`target_creation_authorized=false`。

Evidence: 14/15 items delta 为 `0`，仅 blocked OpenCode cache 为 `+24576` bytes；positive delta coverage 为 `0.00000817`，远低于 shortfall。当前已知 conditional-safe pool 为 secondary `565043200` + P2S generated candidates `1592164352` = `2157207552` bytes，按 Round 1 minimum 仍不足 `852430644` bytes；不授权清理。

### Task 4: Round 2 same-path verification and stop rule

**Files:**
- Read only: same exact roots and commands as Task 2

- [x] **Step 1:** 使用相同 scanner、排序和 timeout 重跑一次。
- [x] **Step 2:** 比较两轮 item identity、sizes、free samples、P2S path-set 和 volume diagnostics。
- [x] **Step 3:** 按预先定义规则记录 improve/no-change/worse；不运行第三次 scan，不引入第二假设。

Evidence: Round 2 minimum `6311661568`、shortfall `3009093428` bytes；15-item sizes、positive delta `24576`、P2S identity、`PRIVATE_TMP` total、deleted-open 和 snapshots 与 Round 1 exact，minimum free 仅 `+544768` bytes。首次分类器把整数 `canonical_worktree_count=1` 用 `value is True` 检查，误报 boundary drift；最小修正仅对冻结数据按“七个 bool 为 true + count==1”重算，未重新扫盘，verdict 从错误的 `worse_identity_or_boundary_drift` 改为 `no_change_hypothesis_rejected`。第三次 scan `0`，第二假设 `0`。

### Task 5: Deterministic evidence, receipt and governance sync

**Files:**
- Create: `artifacts/p0-8e-capacity-regression-delta-inventory-2026-08-24/candidate/capacity-regression-delta-inventory.json`
- Create: `artifacts/p0-8e-capacity-regression-delta-inventory-2026-08-24/candidate/capacity-regression-delta-todo.csv`
- Create: `artifacts/p0-8e-capacity-regression-delta-inventory-2026-08-24/candidate/capacity-regression-delta-summary.md`
- Create: identical set under `determinism-verify/`
- Create: `artifacts/p0-8e-capacity-regression-delta-inventory-2026-08-24/receipt.md`
- Update: `docs/ops/RESIDUAL_RISK_REMEDIATION_PLAN_2026-08-22.md`
- Update: `AGENTS.md`
- Update: this plan

- [x] **Step 1:** 写入事实/推断/未验证项、两轮证据、verdict、下一门禁与全部 false mutation flags。
- [x] **Step 2:** 校验 candidate/verify byte identity、JSON/CSV contract、source hashes、forbidden/raw-basename scan。
- [x] **Step 3:** 运行 focused Markdown contract 与 final Git/target boundary；不重跑 full content-hashing manifest。
- [x] **Step 4:** 自审并停在 cleanup/location/target 三个独立授权门禁前。

Evidence: candidate/verify `3/3` byte-identical；JSON/CSV/summary SHA-256 为 `411993868f2306945b226e1154a539257dc8024d06ed5eff52a1c7921a11f1fa` / `a3dcc10b0b8dff3702dafbca6b4886e61a3c56ad620e8c827ecc5219fdbe4073` / `06bbb36556aff5f4cb803dad178bb75cd9e1852ddff793a65003aba129af07ca`。JSON `2 rounds / 15 items`、CSV `6 rows`、mutation 全 false，absolute-user-path/secret/raw-temp-basename scans 全 pass。Focused Markdown contract `Ran 1 test in 0.016s — OK`；canonical exact/clean/one-worktree，local/remote proposed ref 与 target path 均 absent。未重跑 self-perturbing full manifest；最终停在 broader aggregate attribution、location 与 target creation 的独立 owner gates 前。

## 本门禁明确不做

- 不删除、移动、清空、quarantine 或压缩任何 cache/temp/project/runtime/evidence。
- 不读取 `.env`、credentials、用户文件内容或数据库；不输出 raw private-tmp basename。
- 不运行 Docker/Containers scan，不停止任何进程，不安装依赖。
- 不创建 branch/worktree/ref，不修改 canonical，不复制或 forward-port 源码。
- 不把 allocated-byte correlation 表述成已证明 causal root cause；若假设不成立，明确证伪并停止。
