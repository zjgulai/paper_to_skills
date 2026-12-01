# P0-3 ai_nlp_voc 受保护旧 SSH 引用所有权与合并清单

审计日期：2026-08-03  
目标仓库：`/Users/pray/project/ai_nlp_voc`  
审计基线：`main@6711b9e140685181038d9752e153766e8f6c7784`，相对 `origin/main` ahead 125  
门禁结论：**所有权分类、U0–U4、D0 与 Git 纳入均已完成；受保护旧引用已归零；49 个授权路径形成 9 个本地原子提交，暂存区为空；推送和生产执行均未发生。**

## 1. 授权与边界

本门禁只做以下工作：

1. 对上一门禁遗留的 1 个 tracked-dirty 文档和 16 个 untracked 脚本重新盘点 Git 状态、内容指纹、旧引用和直接调用关系。
2. 将每个 untracked 脚本与其同名 untracked 测试配对，确认当前本地测试基线。
3. 用 Graphify 识别执行流，用 GitNexus 对未来可能修改的 `parse_args`、SSH/SCP 构造函数做 upstream impact。
4. 划分可审阅、可回滚的原子迁移批次，并明确下一门禁。

本门禁没有修改下列 17 个受保护文件，也没有读取或输出私钥正文，没有 SSH、数据库、模型 Provider、通知、Docker、Nginx、systemd 或生产写入。

## 2. 盘点结论

| 证据 | 当前结果 | 结论 |
|---|---:|---|
| 受保护源文件 | 17 | `CLAUDE.md` 为 tracked-dirty；16 个脚本均不在 `HEAD` |
| 配对测试 | 16 | 16 个同名测试也全部 untracked，不能与脚本拆开归属 |
| 既有生命周期指纹 | 32/32 匹配 | 16 个脚本和 16 个测试与 2026-07-27 清单完全同 hash，均为 `domain_consolidation_pending`、`automatic_delete_allowed=false` |
| 当前本地测试 | 118 passed | 只证明纯本地契约仍通过，不证明 SSH/生产/Provider 执行可用 |
| 旧 SSH 暴露面 | 39 处 | `ai_video.pem` 17、`StrictHostKeyChecking=accept-new` 21、`StrictHostKeyChecking=no` 1 |
| GitNexus `parse_args` | 16/16 exact LOW | upstream impacted count 2–5；0 MEDIUM/HIGH/CRITICAL |
| GitNexus SSH/SCP helper | 21/21 exact LOW | upstream impacted count 0–16；0 MEDIUM/HIGH/CRITICAL |
| 暂存区 | 0 | 本门禁没有 stage |

所有权判断：这 32 个 untracked 文件是本门禁之前已经存在、且被既有生命周期清单保护的领域候选资产；当前审计不能把它们冒认为本轮新建文件，也不能自动删除、覆盖或把单个脚本从其测试/功能链中抽离提交。

## 3. 对抗性审计发现

### A1 — 测试全绿掩盖了当前参数链兼容性缺口

`scripts/run_voc_unlabeled_small_shard_provider_error_retry.py` 调用 tracked 的 `scripts/run_voc_unlabeled_small_shard_staging.py::run_remote()`。上一批硬化后，后者的 `ssh_base(args)` 已强制读取 `args.known_hosts_file`；前者的 `parse_args()` 仍只有旧 `PROJECT_ROOT / "ai_video.pem"`，没有 `known_hosts_file`。

因此，现有 10 个 Provider 重试测试虽通过，但没有覆盖 `execute_staging_upsert -> shard.run_remote -> shard.ssh_base` 参数链。实际进入远端 staging upsert 前会有属性缺失风险。该缺口必须在任何 Provider/网络/重试执行之前修复；修复本身不授权执行 Provider 或 staging 写入。

### A2 — RLS 生成器不是独立脚本

`generate_business_voc_tag_v641_rls_scope_governance_packet.py` 直接导入并调用：

- `run_business_voc_tag_v641_production_dashboard_integration_preflight.py`
- `run_business_voc_tag_v641_production_dashboard_integration_write.py`

其只读查询复用后两者的 SSH 路径。若只硬化两个被导入模块而不同时给 RLS 参数增加 `known_hosts_file`，会制造与 A1 相同的运行时不兼容。三者必须作为同一原子门禁处理。

### A3 — “LOW impact”不等于可单文件迁移

GitNexus 对 37 个潜在编辑符号均返回 exact LOW，但部分 `execute_remote_csv_query` 的 upstream count 为 0，而源码中仍可观察到同文件的动态/循环调用。图索引风险等级只能作为辅助证据；直接 import、JSON 产物链、测试配对和执行开关仍决定原子边界。

### A4 — 身份硬化不能扩张业务授权

16 个脚本中包含 staging load、Superset metadata write、dataset refresh、dashboard publish、production dashboard integration、Provider call 和 staging upsert。未来只允许更换 SSH 身份默认值、增加严格 known-hosts 参数与本地测试；不得顺带打开任何 `--execute-*`、`--production-write`、`--allow-provider-call` 或其他业务执行开关。

### A5 — tracked-dirty 文档目标行可手术修改，但不能覆盖整文件

`CLAUDE.md` 的目标命令在 worktree 第 265 行，与 `HEAD` 第 264 行内容完全一致；现有 dirty diff 位于其他区段。未来可做单行补丁，但必须以修改前/后 diff 证明没有覆盖既有 49 行外部修改，且不得整文件重写。

## 4. 文件级所有权与合并归属

| 批次 | 源文件 | Git/边界 | 配对测试（用例） | 依赖或产物链 | GitNexus 预审 | 归属决策 |
|---|---|---|---|---|---|---|
| D0 | `CLAUDE.md` | tracked-dirty；旧命令含宽松校验 | 无 | 文档独立；目标行未被既有 diff 修改 | 非代码 | 已完成单行手术补丁；反向哈希证明既有 diff 未变；仍未暂存 |
| U0 | `scripts/run_voc_unlabeled_small_shard_provider_error_retry.py` | untracked；Provider + staging upsert | 同名 untracked（12） | imports tracked precision gate + 已硬化、当前 dirty 的 small-shard staging runner | `parse_args` LOW/3 | 已完成身份/参数兼容性修复；仍未执行或纳入 Git |
| U1 | `scripts/generate_voc_raw_post_write_report_superset_impact_preflight.py` | untracked；生产只读查询 + 本地产物 | 同名 untracked（由 3 增至 4） | 独立只读审计 | parse LOW/5；helper LOW/0 | 已完成身份硬化与纯本地命令契约回归；仍未执行或纳入 Git |
| U1 | `scripts/run_voc_live_readonly_lineage_audit.py` | untracked；生产只读 lineage | 同名 untracked（由 2 增至 3） | 独立只读审计 | parse LOW/4；helper LOW/0 | 已完成身份硬化与纯本地命令契约回归；仍未执行或纳入 Git |
| U2 | `scripts/run_superset_dictionary_sync_preflight.py` | untracked；只读 preflight | 同名 untracked（由 2 增至 3） | dictionary 链起点 | parse LOW/4；helper LOW/0 | 已完成身份硬化与纯本地命令契约回归；仍未执行或纳入 Git |
| U2 | `scripts/run_superset_dictionary_staging_load.py` | untracked；staging DDL/load | 同名 untracked（由 5 增至 6） | preflight → staging load | parse LOW/2；helpers LOW/10,6 | 已完成 SSH/SCP 硬化；未执行 staging load，仍未纳入 Git |
| U2 | `scripts/run_superset_dictionary_staging_view_smoke.py` | untracked；只读 smoke | 同名 untracked（由 4 增至 5） | consumes staging-load JSON | parse LOW/2；helper LOW/3 | 已完成身份硬化；未执行远端 smoke，仍未纳入 Git |
| U2 | `scripts/run_superset_dictionary_metadata_sync.py` | untracked；Superset metadata write | 同名 untracked（由 6 增至 7） | staging dataset registration | parse LOW/2；helper LOW/12 | 已完成身份硬化；未执行 metadata write，仍未纳入 Git |
| U2 | `scripts/run_superset_dictionary_staging_dataset_readonly_smoke.py` | untracked；GET-only/read-only | 同名 untracked（由 6 增至 7） | consumes metadata-sync JSON | parse LOW/2；helpers LOW/7,8 | 已完成 SSH/SCP 硬化；未执行远端 smoke，仍未纳入 Git |
| U2 | `scripts/run_superset_dictionary_production_refresh.py` | untracked；dataset refresh | 同名 untracked（由 8 增至 9） | dictionary 链终点 | parse LOW/2；helpers LOW/6,7 | 已完成 SSH/SCP 硬化；未执行 refresh，仍未纳入 Git |
| U3 | `scripts/run_business_voc_tag_v641_staging_load.py` | untracked；staging DDL/load | 同名 untracked（由 6 增至 7） | v6.4.1 业务链起点 | parse LOW/2；helpers LOW/10,6 | 已完成 SSH/SCP 硬化；未执行 staging load，仍未纳入 Git |
| U3 | `scripts/run_business_voc_tag_v641_superset_metadata_sync.py` | untracked；Superset metadata write | 同名 untracked（由 9 增至 10） | consumes staging-load JSON | parse LOW/2；helpers LOW/15,8 | 已完成 SSH/SCP 硬化；未执行 metadata write，仍未纳入 Git |
| U3 | `scripts/run_business_voc_tag_v641_superset_dataset_refresh.py` | untracked；dataset refresh | 同名 untracked（由 11 增至 12） | consumes metadata-sync JSON | parse LOW/2；helpers LOW/7,7 | 已完成 SSH/SCP 硬化；未执行 refresh，仍未纳入 Git |
| U3 | `scripts/run_business_voc_tag_v641_superset_dashboard_publish.py` | untracked；staging dashboard publish | 同名 untracked（由 16 增至 17） | consumes metadata-sync + refresh JSON | parse LOW/2；helpers LOW/14,6 | 已完成 SSH/SCP 硬化；未执行 dashboard publish，仍未纳入 Git |
| U4 | `scripts/run_business_voc_tag_v641_production_dashboard_integration_preflight.py` | untracked；生产只读 preflight | 同名 untracked（由 11 增至 12） | consumes staging dashboard | parse LOW/4；helper LOW/12 | 已完成身份硬化；未执行远端 preflight，仍未纳入 Git |
| U4 | `scripts/run_business_voc_tag_v641_production_dashboard_integration_write.py` | untracked；生产 metadata write | 同名 untracked（由 12 增至 13） | imports preflight；produces write receipt | parse LOW/3；helper LOW/16 | 已完成身份硬化；未执行 production write，仍未纳入 Git |
| U4 | `scripts/generate_business_voc_tag_v641_rls_scope_governance_packet.py` | untracked；只读 RLS 治理包 | 同名 untracked（由 7 增至 8） | imports/calls U4 前两脚本 | parse LOW/2 | 已补齐双委托 known-hosts 参数链；未执行远端查询，仍未纳入 Git |

审计基线的 118 个测试按批次分布：U0=10、U1=5、U2=31、U3=42、U4=30。U0 执行后，其同名测试增至 12 个，并在包含依赖 runner 与集中安全契约的 45 个定向测试中通过。

## 5. 原子执行顺序与 TODO

### 已执行编码门禁：U0 参数链兼容性修复

目标文件严格限定为：

1. `scripts/run_voc_unlabeled_small_shard_provider_error_retry.py`
2. `tests/test_run_voc_unlabeled_small_shard_provider_error_retry.py`
3. `tests/test_ssh_identity_hardening.py`

允许的改动仅为：

- 改用 `AI_NLP_VOC_SSH_KEY` / `AI_NLP_VOC_KNOWN_HOSTS`；默认仓库外 `~/.ssh/ai-nlp-voc-production-ed25519` 与 `~/.ssh/known_hosts`。
- 增加 `--known-hosts-file`，保证参数可被已硬化的 `shard.run_remote()` 消费。
- 增加纯本地回归，覆盖 parse-args 默认值、环境覆盖和 `execute_staging_upsert -> shard.ssh_base` 参数兼容性。
- 运行 Provider retry、small-shard staging、集中 SSH 契约测试、compile、`git diff --check`、Graphify update 和 GitNexus detect-changes。

执行结果见第 7 节。该门禁明确禁止且实际未发生：SSH、Provider、数据库、staging upsert、生产、暂存、提交、推送或部署。

### 后续顺序

- [x] U0：Provider retry 身份默认值、known-hosts 参数链与纯本地回归已完成。
- [x] U1：2 个只读审计脚本、2 个配对测试与集中安全契约已完成；定向回归 `19 passed`。
- [x] U2：6 个 dictionary/Superset 链脚本、6 个配对测试与集中安全契约已完成；定向回归 `55 passed`。
- [x] U3：4 个 v6.4.1 staging/Superset 链脚本、4 个配对测试与集中安全契约已完成；定向回归由 `60 passed` 增至 `68 passed`。
- [x] U4：production preflight + production write + RLS 三脚本、三组配对测试与集中安全契约已完成；定向回归由 `52 passed` 增至 `58 passed`。
- [x] D0：`CLAUDE.md` 单行手术补丁与独立 diff 验收已完成。
- [x] 受保护旧引用扫描为 0，反向哈希与 diff 边界通过；本地旧引用门禁关闭。
- [ ] 是否将这些 untracked 功能资产纳入 Git、以何种 commit 组织，仍需独立 staging/commit 授权；本清单不构成该授权。

## 6. 审计时源文件 SHA-256

```text
CLAUDE.md 08048e1be47569878df2a86987758cd13927f7d4ed2d5a6feb647e858f2ce402
scripts/generate_business_voc_tag_v641_rls_scope_governance_packet.py 478e66c2ec354a38d24b6950e3f119fe808ffdb4d3c80f6eb8cec548744616f6
scripts/generate_voc_raw_post_write_report_superset_impact_preflight.py 6d6fa8c88b2bc8ac8d06da9120068081c58a38cba15b31a263fbf4cbbe84f777
scripts/run_business_voc_tag_v641_production_dashboard_integration_preflight.py 554edfc987467d30b590d6f9ed765d9d684c517de244aa8ebb7f936b7495e3c6
scripts/run_business_voc_tag_v641_production_dashboard_integration_write.py 66acd46683dc9d3544909d4e69e0295c3ff616c83e1599759fae0cbb67f5e25a
scripts/run_business_voc_tag_v641_staging_load.py b0d1e9e650bc34db5866290bccce1b7532d18d70a9fe0c90687f74d97687a313
scripts/run_business_voc_tag_v641_superset_dashboard_publish.py ac34981a6a1f21e500a39383136c1989b42721b4a204f06212c94ea82b296389
scripts/run_business_voc_tag_v641_superset_dataset_refresh.py 1040b808c4bf874aecb94bd8176f9f4bbc0d5174db60684001a215d337e493d3
scripts/run_business_voc_tag_v641_superset_metadata_sync.py e1354574db9f146645754f077496644cec2b6215efedb82ea954a31e27badcfe
scripts/run_superset_dictionary_metadata_sync.py ebe93b641556f985777e2d3420406ce9334776cd27e8695cff87a75556c90d7a
scripts/run_superset_dictionary_production_refresh.py aa246c0a66a50efa5a7c679de23b2c5d4acedf77d0518c76ab8069cfd4cc6031
scripts/run_superset_dictionary_staging_dataset_readonly_smoke.py f2309174996f7eebe7d8efcb703785ca7f4cefc2463145b2ed4291e1ee09df55
scripts/run_superset_dictionary_staging_load.py d638f01bc15915319cd87c11c80e2dd481d96d5e8c1762a5900b4e713b9b0e1b
scripts/run_superset_dictionary_staging_view_smoke.py 4dedf06afe750a75f80b2f6b6ed89ade8e6fcaa9f0afce9488a20ba8c59201b7
scripts/run_superset_dictionary_sync_preflight.py 86465956df4281c6f474bfbf31b0b53b69338828d078d8bd0c7ed49a365aa54b
scripts/run_voc_live_readonly_lineage_audit.py 4b3905da7824c660cf4281ce60de569482bbc75e84d5eedc5788f6ea66c89833
scripts/run_voc_unlabeled_small_shard_provider_error_retry.py 622fa1b90d54aef9d77b6f43f77d6f29a045dbababbb2a8f8ed9c85277baf0c7
```

这些指纹是本门禁的只读基线。未来任何编辑开始前都必须重新核对，若有漂移则停止并重新做所有权审计。

## 7. U0 参数链兼容性执行结果（2026-08-02）

### 改动范围

只修改以下 3 个既有 untracked 文件：

1. `scripts/run_voc_unlabeled_small_shard_provider_error_retry.py`
2. `tests/test_run_voc_unlabeled_small_shard_provider_error_retry.py`
3. `tests/test_ssh_identity_hardening.py`

Runner 现在：

- 支持 `AI_NLP_VOC_SSH_KEY` / `AI_NLP_VOC_KNOWN_HOSTS` 环境覆盖。
- 默认使用仓库外 `~/.ssh/ai-nlp-voc-production-ed25519` 与 `~/.ssh/known_hosts`。
- 提供 `--known-hosts-file`，可被已硬化的 `shard.run_remote -> shard.ssh_base` 直接消费。
- 未修改 Provider、授权、预算、SQL、staging upsert 或生产边界逻辑。

新增 3 个定向测试覆盖：仓库外默认值、环境覆盖、委托 staging runner 的严格 SSH 命令参数。外部执行链在 `shard.run_local` 被 stub 截断，没有发起网络调用。

### 验收

- 修改前定向基线：`42 passed`。
- 修改后：Provider retry、small-shard staging、集中 SSH 契约共 `45 passed in 0.27s`。
- `uv run python`（Python 3.12.13）compile 和 CLI `--help` 通过。
- U0 runner 对仓库内 `ai_video.pem`、Downloads `DDDD.pem`、`StrictHostKeyChecking=no|accept-new` 为 0 命中。
- 专属私钥存在且 mode `0600`；known-hosts 中目标主机有 3 条已登记记录。
- Graphify 更新成功：`16,746 nodes / 46,625 edges / 742 communities`。
- GitNexus 编辑前 `parse_args` exact LOW/3；编辑后整仓 detect-changes 为 MEDIUM（24 files / 142 symbols / 1 inherited flow）。因 U0 文件仍 untracked，整仓检测不能隔离本批，定向符号影响、源码扫描与 45 个测试是主证据。
- 当前 `HEAD` 仍为 `6711b9e14068`，暂存区为空。

### 新指纹与剩余旧引用

```text
scripts/run_voc_unlabeled_small_shard_provider_error_retry.py 1cf330b9b5a5483518d7b7a245450c839c687a7fb871cc615385e661b2b50116
tests/test_run_voc_unlabeled_small_shard_provider_error_retry.py e1f572aa764ea2245d24371e53687ae7b50fc5f633e4630af2b75cbbd935b199
tests/test_ssh_identity_hardening.py 09c82d2bf2e6dd3a741a27290706bd0f1d3e4149cdb9ca276275a877bfb19220
```

受保护旧引用由 39 处降至 38 处：`ai_video.pem` 16、`StrictHostKeyChecking=accept-new` 21、`StrictHostKeyChecking=no` 1；分布在剩余 `1 tracked-dirty + 15 untracked` 文件。

### 相邻但未混入 U0 的运行时契约问题

仓库声明 `requires-python >=3.10`，但本 runner 及仓库内共 222 个文件使用 Python 3.11 才提供的 `datetime.UTC`。Python 3.10.19 的 CLI `--help` 因此失败，项目 `uv` Python 3.12.13 通过。该问题不是本次 SSH 参数修复引入，影响面远大于 U0，应单独决定“提高最低 Python 版本”或“兼容 3.10”，不得夹带在后续 SSH 批次中。

下一 SSH 迁移门禁为 U1：仅处理两个独立只读审计脚本及其测试。

## 8. U1 独立只读审计 runner 执行结果（2026-08-02）

### 改动范围

只修改以下 5 个既有 untracked 文件：

1. `scripts/generate_voc_raw_post_write_report_superset_impact_preflight.py`
2. `tests/test_generate_voc_raw_post_write_report_superset_impact_preflight.py`
3. `scripts/run_voc_live_readonly_lineage_audit.py`
4. `tests/test_run_voc_live_readonly_lineage_audit.py`
5. `tests/test_ssh_identity_hardening.py`

两个 runner 现在统一：

- 支持 `AI_NLP_VOC_SSH_KEY` / `AI_NLP_VOC_KNOWN_HOSTS` 环境覆盖。
- 默认使用仓库外 `~/.ssh/ai-nlp-voc-production-ed25519` 与 `~/.ssh/known_hosts`。
- 提供 `--known-hosts-file`，SSH 固定启用 `BatchMode=yes`、`IdentitiesOnly=yes`、`StrictHostKeyChecking=yes` 与显式 `UserKnownHostsFile`。
- 保留原有 `BEGIN READ ONLY ... ROLLBACK` SQL 包装；未修改 SQL、查询范围、本地产物或业务授权逻辑。

新增 4 个参数化/同名回归实例，全部 monkeypatch `subprocess.run` 并截获命令数组；没有发起 SSH、数据库或其他网络调用。

### 验收

- 修改前 U1 两组同名测试与集中安全契约：`15 passed`；修改后：`19 passed in 0.20s`。
- 5 个目标文件 `py_compile`、两个 runner 的 CLI `--help` 和逐文件 whitespace check 通过。
- 两个 runner 对 `ai_video.pem`、`StrictHostKeyChecking=no|accept-new` 为 0 命中；严格 SSH 选项由运行时命令截获测试验证。
- 专属私钥与 known-hosts 均存在且 mode `0600`；未读取或输出私钥正文。
- Graphify 更新成功：`16,749 nodes / 46,634 edges / 745 communities`；查询确认两个 `collect_results -> execute_remote_csv_query` 只读执行链与配对测试节点。
- GitNexus 定向 `parse_args` 为 exact LOW/5 与 LOW/4，两个 helper 均为 exact LOW/0；整仓 detect-changes 仍为 MEDIUM（24 files / 142 symbols / 1 inherited flow），因目标文件 untracked 且工作区含既有变更，不能将整仓等级冒充为 U1 独立风险。
- 生命周期清单复核为 `26 matched / 6 expected changed / 0 missing`：6 个变化仅来自已授权的 U0/U1 三组 runner/测试；集中契约测试不在该 32 文件清单内。
- 当前 `HEAD` 仍为 `6711b9e14068`，`CLAUDE.md` 指纹仍为 `08048e1b...e402`，暂存区为空。

### 新指纹与剩余旧引用

```text
scripts/generate_voc_raw_post_write_report_superset_impact_preflight.py b394334e08bdda27d77982a0f7903a736de4837c889e6ba4a4a420715540f213
tests/test_generate_voc_raw_post_write_report_superset_impact_preflight.py 2ef7194fa879953d033c89f9c3efed3bc0c2d0c0d48a760fff7f8fc4cfa6c03d
scripts/run_voc_live_readonly_lineage_audit.py e7212c5e605d256eb42b861c354bc462994b22bb06a372d3cc87c6cff791f4de
tests/test_run_voc_live_readonly_lineage_audit.py 7b69694c98bafe14c9a745548c9dad15b67702bce056c0232d3d8de03a5d0dd4
tests/test_ssh_identity_hardening.py 4b607dfbdaf08edd551b0839c69c82258aa7126488ba216bc743179e888b953b
```

受保护旧引用由 38 处降至 34 处：`ai_video.pem` 14、`StrictHostKeyChecking=accept-new` 19、`StrictHostKeyChecking=no` 1；分布在剩余 `1 tracked-dirty + 13 untracked` 文件。

下一 SSH 迁移门禁为 U2：6 个 dictionary/Superset 链脚本及其 6 个配对测试。该门禁只允许身份/known-hosts 契约修改和纯本地测试，不授权 staging load、Superset metadata write、dataset refresh、SSH、暂存、提交、推送或部署。

## 9. U2 dictionary/Superset 全链 SSH 硬化结果（2026-08-03）

### 改动范围

只修改以下 13 个既有 untracked 文件：

1. `scripts/run_superset_dictionary_sync_preflight.py`
2. `tests/test_run_superset_dictionary_sync_preflight.py`
3. `scripts/run_superset_dictionary_staging_load.py`
4. `tests/test_run_superset_dictionary_staging_load.py`
5. `scripts/run_superset_dictionary_staging_view_smoke.py`
6. `tests/test_run_superset_dictionary_staging_view_smoke.py`
7. `scripts/run_superset_dictionary_metadata_sync.py`
8. `tests/test_run_superset_dictionary_metadata_sync.py`
9. `scripts/run_superset_dictionary_staging_dataset_readonly_smoke.py`
10. `tests/test_run_superset_dictionary_staging_dataset_readonly_smoke.py`
11. `scripts/run_superset_dictionary_production_refresh.py`
12. `tests/test_run_superset_dictionary_production_refresh.py`
13. `tests/test_ssh_identity_hardening.py`

六个 runner 统一支持 `AI_NLP_VOC_SSH_KEY` / `AI_NLP_VOC_KNOWN_HOSTS`，默认使用仓库外 `~/.ssh/ai-nlp-voc-production-ed25519` / `~/.ssh/known_hosts`，并新增 `--known-hosts-file`。全部 SSH 与三个 SCP 分支固定使用 `BatchMode=yes`、`IdentitiesOnly=yes`、`StrictHostKeyChecking=yes` 和显式 `UserKnownHostsFile`。

业务边界未改变：staging load、metadata sync、dataset refresh 的显式执行开关仍保持原状；三个只读查询分支仍使用 `BEGIN READ ONLY ... ROLLBACK`。所有测试中的 `subprocess.run`、`run_local`、`run_remote` 均由本地 fake/stub 截断。

### 验收

- 修改前：U2 六组同名测试与集中安全契约 `43 passed`；最终复跑 `55 passed in 1.25s`。
- 首轮修改后回归为 `54 passed / 1 failed`，唯一失败是集中测试 Namespace 缺少 `connect_timeout`；补齐测试夹具后整组全绿，runner 无运行时失败。
- 13 个目标文件 `py_compile`、六个 CLI `--help` 与逐文件 whitespace check 通过。
- 六个 runner 对 `ai_video.pem`、`StrictHostKeyChecking=no|accept-new` 为 0 命中；执行开关与只读 SQL 包装复扫仍在。
- 专属私钥与 known-hosts 均存在且 mode `0600`；目标主机 known-hosts 查询成功；未读取或输出私钥正文。
- Graphify 更新成功：`16,756 nodes / 46,649 edges / 742 communities`；更新后查询命中六个 runner、SSH/SCP helper、调用入口与新增测试节点。
- GitNexus 编辑前后 15 个目标符号均为 exact LOW，0 MEDIUM/HIGH/CRITICAL；整仓 detect-changes 仍为 MEDIUM（24 files / 142 symbols / 1 inherited flow），但 U2 文件 untracked 且工作区包含既有混合变更，不能将该整仓结果冒充为 U2 独立风险。
- 生命周期清单复核为 `14 matched / 18 expected changed / 0 missing`：18 个变化精确对应已授权 U0/U1/U2 的 9 组 runner/测试；集中契约测试不在该 32 文件清单内。
- 当前 `HEAD` 仍为 `6711b9e14068`，`CLAUDE.md` 指纹仍为 `08048e1b...e402`，暂存区为空。

### 新指纹与剩余旧引用

```text
scripts/run_superset_dictionary_sync_preflight.py 15cb65ba2ab5cbcc3e24fb93459d50c6ce1690c3ff22bc6c160b13a79c019d03
tests/test_run_superset_dictionary_sync_preflight.py 98d4039e3ac55e7a4b7bb131819c7e79f086e27bb653dcfae0a68f8adbbf2b27
scripts/run_superset_dictionary_staging_load.py d0ed1b496fddd6f9a470242e5052d9173f4cf15b6b96a7a79bb35a051458a41d
tests/test_run_superset_dictionary_staging_load.py b8d55b3710d604752155893945772cb7177332cd5a5d3eac84d67013d445fe01
scripts/run_superset_dictionary_staging_view_smoke.py 8bb70fd4c0620bf50a0b947493842b100df1b81b5583a56bf1ac44a0b1fafc02
tests/test_run_superset_dictionary_staging_view_smoke.py 78c7ee44a2922553b16c06b434d60e6fe2d6b6cdb33e838546b358ff6aae7c84
scripts/run_superset_dictionary_metadata_sync.py 40b8facfa47993ea224be8b659517ecb641a5405834229e29dd2a0b00550adf6
tests/test_run_superset_dictionary_metadata_sync.py 523a4e8b6a15f4ffdf083c6cb53cd22e5afb6c26caaec755463961957ca045d5
scripts/run_superset_dictionary_staging_dataset_readonly_smoke.py 761a0d0725fcf482683e39ef774c37ea89151cf3165f7d0119e202ce04ceab2b
tests/test_run_superset_dictionary_staging_dataset_readonly_smoke.py 22b1bb6715a0349d56183a384d4a6c06970eef7b6ccfc93d4a9be601fc09a9ca
scripts/run_superset_dictionary_production_refresh.py 0b69fa790e0d1fb15fb3fecd21da66cd7c7c123e931cc71914e55fa8016b7361
tests/test_run_superset_dictionary_production_refresh.py 304976a2bd365b15887bae346539652807aed9f2fff6a679d2a3e07751e3b732
tests/test_ssh_identity_hardening.py e6a512d5dd4abff553be774f46d1257317ae8e49b0bd7f6d1d16cb45580a7180
```

受保护旧引用由 34 处降至 19 处：`ai_video.pem` 8、`StrictHostKeyChecking=accept-new` 10、`StrictHostKeyChecking=no` 1；分布在剩余 `1 tracked-dirty + 7 untracked` 文件。

下一 SSH 迁移门禁为 U3：4 个 v6.4.1 staging/Superset 链脚本及其 4 个配对测试。该门禁只允许身份/known-hosts 契约修改和纯本地测试，不授权 staging DDL/load、Superset metadata write、dataset refresh、dashboard publish、SSH、暂存、提交、推送或部署。

## 10. U3 v6.4.1 staging/Superset 全链 SSH 硬化结果（2026-08-03）

### 改动范围

只修改以下 9 个既有 untracked 文件：

1. `scripts/run_business_voc_tag_v641_staging_load.py`
2. `tests/test_run_business_voc_tag_v641_staging_load.py`
3. `scripts/run_business_voc_tag_v641_superset_metadata_sync.py`
4. `tests/test_run_business_voc_tag_v641_superset_metadata_sync.py`
5. `scripts/run_business_voc_tag_v641_superset_dataset_refresh.py`
6. `tests/test_run_business_voc_tag_v641_superset_dataset_refresh.py`
7. `scripts/run_business_voc_tag_v641_superset_dashboard_publish.py`
8. `tests/test_run_business_voc_tag_v641_superset_dashboard_publish.py`
9. `tests/test_ssh_identity_hardening.py`

四个 runner 统一支持 `AI_NLP_VOC_SSH_KEY` / `AI_NLP_VOC_KNOWN_HOSTS`，默认使用仓库外 `~/.ssh/ai-nlp-voc-production-ed25519` / `~/.ssh/known_hosts`，并新增 `--known-hosts-file`。全部 SSH 与 staging upload、metadata app-context smoke、dataset refresh、dashboard app-context 四个 SCP 分支固定使用 `BatchMode=yes`、`IdentitiesOnly=yes`、`StrictHostKeyChecking=yes` 和显式 `UserKnownHostsFile`。

业务边界未改变：四个 `--execute-*` 开关、staging/Superset 目标对象、授权字段和数据产物链保持原状；所有新增测试均用 monkeypatch/stub 截断 `run_local` / `run_remote`，没有外部执行。

### 验收

- 修改前 U3 四组配对测试与集中安全契约：`60 passed`；最终复跑：`68 passed in 0.44s`。
- 9 个目标文件 whitespace check 为 0 问题；四个 runner CLI `--help` 全部通过。
- 四个 runner 对 `ai_video.pem`、`StrictHostKeyChecking=no|accept-new` 为 0 命中；四个显式 `--execute-*` 开关仍在。
- 专属私钥与 known-hosts 当前 mode 均为 `0600`，目标 IP 记录存在；未读取或输出私钥正文。
- Graphify update 完成：`16,760 nodes / 46,661 edges / 731 communities`；更新后查询命中 U3 runner、SSH/SCP helper 与新增测试。更新同时保留了 40 个非代码数据文件零节点和社区标签漂移提示，未在本门禁扩张到 LLM 重标记。
- GitNexus 编辑前后 12 个目标符号均为 exact LOW，0 MEDIUM/HIGH/CRITICAL；整仓 detect-changes 仍为 MEDIUM（24 files / 142 symbols / 1 inherited flow），但 U3 文件 untracked 且工作区包含既有混合变更，不能将整仓结果冒充为 U3 独立风险。
- 生命周期清单复核为 `6 matched / 26 expected changed / 0 missing`：26 个变化精确对应已授权 U0/U1/U2/U3 的 13 组 runner/测试；集中契约测试不在该 32 文件清单内。
- 当前 `HEAD` 仍为 `6711b9e14068`，暂存区为空；未提交、推送或部署。

### 新指纹与剩余旧引用

```text
scripts/run_business_voc_tag_v641_staging_load.py bbcd35af126338f09883bf5886a8c69a1ce83ff46ab20a25b50d2a067c259f78
tests/test_run_business_voc_tag_v641_staging_load.py 1f54e49d9686459bbf34369bbfd184696b0f2ce8208904aa9b96eed2ea545b77
scripts/run_business_voc_tag_v641_superset_metadata_sync.py 1c9ba468b4b20bbd1570be67af3c82e5c1f6bd0c2f66c0c7268ff242506000e3
tests/test_run_business_voc_tag_v641_superset_metadata_sync.py 1935de8149385a38df048d0dbbea470a3a2faa37baa36890f944402fdceb721d
scripts/run_business_voc_tag_v641_superset_dataset_refresh.py 3cfab58556eb305d74f8707560e11c62f89a8a3badaaa092ab3cf8a0f8e69dc9
tests/test_run_business_voc_tag_v641_superset_dataset_refresh.py 4f49ad04f1fec4c06fb28860ec261bd6913b65d42737504501102bff5b95bf2d
scripts/run_business_voc_tag_v641_superset_dashboard_publish.py ec24abba584a5e3ed7198ad9714ba2e0baf6c1708716a5090f4a3fe51d50a53d
tests/test_run_business_voc_tag_v641_superset_dashboard_publish.py d9d30ae484f0df868c3ea4d3c3fb19fc1617a5975abd62a8666068a1ae5d72d0
tests/test_ssh_identity_hardening.py 56bb86b96b64279984601aac8316d071e20a6d8a088a922c4ba73211c13537b9
```

受保护旧引用由 19 处降至 7 处：`ai_video.pem` 4、`StrictHostKeyChecking=accept-new` 2、`StrictHostKeyChecking=no` 1；分布在剩余 `1 tracked-dirty + 3 untracked` 文件。

下一 SSH 迁移门禁为 U4：production dashboard integration preflight、write 与 RLS governance packet 三脚本及其三组配对测试。该门禁只允许身份/known-hosts 参数链与纯本地测试，不授权生产 metadata write、SSH、数据库、Superset、暂存、提交、推送或部署。

## 11. U4 production integration / RLS SSH 参数链硬化结果（2026-08-03）

### 改动范围

只修改以下 7 个既有 untracked 目标文件：

1. `scripts/run_business_voc_tag_v641_production_dashboard_integration_preflight.py`
2. `tests/test_run_business_voc_tag_v641_production_dashboard_integration_preflight.py`
3. `scripts/run_business_voc_tag_v641_production_dashboard_integration_write.py`
4. `tests/test_run_business_voc_tag_v641_production_dashboard_integration_write.py`
5. `scripts/generate_business_voc_tag_v641_rls_scope_governance_packet.py`
6. `tests/test_generate_business_voc_tag_v641_rls_scope_governance_packet.py`
7. `tests/test_ssh_identity_hardening.py`

preflight 与 write runner 统一支持 `AI_NLP_VOC_SSH_KEY` / `AI_NLP_VOC_KNOWN_HOSTS`，默认使用仓库外 `~/.ssh/ai-nlp-voc-production-ed25519` / `~/.ssh/known_hosts`，并将 SSH 固定为 `BatchMode=yes`、`IdentitiesOnly=yes`、`StrictHostKeyChecking=yes` 和显式 `UserKnownHostsFile`。RLS governance runner 同步新增相同默认值和 `--known-hosts-file`，确保其 `preflight`、`prod_write` 双委托路径不会因 Namespace 缺字段而失败。

业务边界未改变：preflight 的 `BEGIN READ ONLY ... ROLLBACK`、write 的只读预检包装、`--execute-preflight`、`--execute-production-integration`、生产写入授权字段、SQL、dashboard/dataset/RLS 目标对象均保持原状。新增测试只构造命令数组，没有调用 `run_local`、`run_remote`、数据库或 Superset。

### 验收

- 修改前 U4 三组配对测试与集中安全契约：`52 passed`；最终复跑：`58 passed in 0.27s`。
- 7 个目标文件 whitespace check 为 0 问题；三个 runner CLI `--help` 全部通过。
- 三个 runner 对 `ai_video.pem`、`StrictHostKeyChecking=no|accept-new` 为 0 命中；preflight/write 显式执行开关与只读 SQL 包装仍在。
- 专属私钥与 known-hosts 当前 mode 均为 `0600`，目标 IP 记录存在；未读取或输出私钥正文。
- Graphify update 完成：`16,764 nodes / 46,675 edges / 751 communities`；更新后查询命中三脚本导入链、SSH helper 与新增测试。40 个非代码数据文件零节点和社区标签漂移提示被如实保留，未执行 LLM 重标记。
- GitNexus 编辑前后 5 个目标符号均为 exact LOW，0 MEDIUM/HIGH/CRITICAL；整仓 detect-changes 仍为 MEDIUM（24 files / 142 symbols / 1 inherited flow），但 U4 文件 untracked 且工作区包含既有混合变更，不能将整仓结果冒充为 U4 独立风险。
- 生命周期清单复核为 `0 matched / 32 expected changed / 0 missing`：32 个变化精确对应已授权 U0–U4 的 16 组 runner/测试；集中契约测试不在该 32 文件清单内。
- 当前 `HEAD` 仍为 `6711b9e14068`，暂存区为空；未提交、推送或部署。

### 新指纹与剩余旧引用

```text
scripts/run_business_voc_tag_v641_production_dashboard_integration_preflight.py 06744b1a1c5da9c5889488d1de68477891c01183da4504cd98cb8d088f82528d
tests/test_run_business_voc_tag_v641_production_dashboard_integration_preflight.py b7c2fe79e43b1368a3a976c2f6357230e5493869f017197bb704665082f09b3b
scripts/run_business_voc_tag_v641_production_dashboard_integration_write.py 27030104b5a501ea4cf01d70a0b28371269d93c1e02ed79c130f10e78b89c154
tests/test_run_business_voc_tag_v641_production_dashboard_integration_write.py 7297805f5c4456fbeaa07febdbbb3ee56deabbfbf3bcdda9741c22ae27d53847
scripts/generate_business_voc_tag_v641_rls_scope_governance_packet.py 3b1119309c12b73dfcaffca8d8c25447657f885b938a3c99a98017794ab202cb
tests/test_generate_business_voc_tag_v641_rls_scope_governance_packet.py 5e28ec7f47cfa251f182293195cee33cd41b704c8e354fa0d202146f881faf2a
tests/test_ssh_identity_hardening.py 9c154f3a326a70d8b81aae8adba6d10b710ebe55f83a74ab2d983b7776e451b9
```

受保护旧引用由 7 处降至 2 处：`ai_video.pem` 1、`StrictHostKeyChecking=accept-new` 0、`StrictHostKeyChecking=no` 1；两处都位于同一 tracked-dirty `CLAUDE.md` 第 265 行。

下一门禁为 D0：只允许对 `CLAUDE.md` 目标行做单行手术补丁并单独验证 diff；本 U4 授权不包含 D0，也不包含暂存、提交、推送或生产执行。

## 12. D0 tracked-dirty CLAUDE.md 单行手术结果（2026-08-03）

### 授权与改动范围

本批只修改 `/Users/pray/project/ai_nlp_voc/CLAUDE.md` 第 265 行的旧 SSH 示例，并更新本地门禁凭据；没有修改该文件原有的 46 行新增 diff，也没有改动脚本、测试或业务逻辑。

旧命令：

```text
ssh -i ~/.ssh/ai_nlp_voc/ai_video.pem -o StrictHostKeyChecking=no ubuntu@101.34.52.232
```

新命令：

```text
ssh -i "$HOME/.ssh/ai-nlp-voc-production-ed25519" -o BatchMode=yes -o IdentitiesOnly=yes -o StrictHostKeyChecking=yes -o "UserKnownHostsFile=$HOME/.ssh/known_hosts" ubuntu@101.34.52.232
```

### 原子性证据

- 基线仍为 `main@6711b9e140685181038d9752e153766e8f6c7784`，暂存区为空。
- 修改前文件 SHA-256 为 `08048e1be47569878df2a86987758cd13927f7d4ed2d5a6feb647e858f2ce402`，既有 diff 为 `46 additions / 0 deletions`，diff SHA-256 为 `ce0569d9b1bf0b552ef0e24e85d47127d4bd7be3a37a342e2132f2915a582a77`。
- 修改前旧命令在工作区仅出现 1 次、新命令为 0 次；旧命令与 `HEAD` 对应行完全相同，证明目标行不属于既有 dirty diff。
- 修改后文件 SHA-256 为 `f39b7809d420996f183d2b711251e10e84a428232f8d2309db5843b3805e3a53`，diff 为 `47 additions / 1 deletion`。
- 对修改后文件仅做内存反向替换，新命令恢复为旧命令后 SHA-256 再次得到 `08048e1be47569878df2a86987758cd13927f7d4ed2d5a6feb647e858f2ce402`，与修改前文件逐字节一致；因此本批只改变目标行。
- `git diff --check -- CLAUDE.md` 无输出；独立零上下文 diff 显示原有 46 行新增内容保持不变，并仅增加目标 SSH 行的一删一增。

### 验收与边界

- `CLAUDE.md` 与 `scripts/` 复扫结果：`ai_video.pem=0`、`StrictHostKeyChecking=accept-new=0`、`StrictHostKeyChecking=no=0`；受保护旧引用由 2 处降至 0。
- 新命令只用 `zsh -n` 做语法解析，结果通过；没有执行 SSH。专属私钥与 known-hosts mode 均为 `0600`，目标主机记录存在；未读取或输出私钥正文。
- D0 后重新运行 U4 纯本地定向回归：`58 passed in 0.38s`。
- `HEAD` 未变化，暂存区仍为空；未提交、推送、部署，也未运行数据库、Superset、Provider、通知、Docker、Nginx、systemd 或任何远端命令。
- 本地旧引用门禁已关闭；16 组 untracked runner/测试是否纳入 Git、如何组织 commit，仍需独立授权。本结论不等于生产或其他项目的共享身份已经退役。

## 13. Git 纳入与原子提交计划（2026-08-03）

用户已明确授权执行剩余 Git 纳入门禁。边界限定为本清单已有回执的 SSH 身份硬化资产及其必要测试依赖；允许本地显式暂存和 commit，不允许 push、PR、merge、部署、SSH、数据库、Superset、Provider、通知或生产执行。

### 候选与排除

- 基线：`main@6711b9e140685181038d9752e153766e8f6c7784`，执行前暂存区为空。
- 候选共 49 个路径：16 个已硬化 tracked 路径、16 组 runner/配对测试共 32 个 untracked 路径，以及 1 个集中 SSH 安全契约测试。
- 33 个 untracked 候选的当前 SHA-256 与第 7–11 节最终指纹逐一匹配，`0 mismatch / 0 missing`；全部为普通文件。
- 其余 9 个 tracked 修改、Graphify 输出和 1,700 余个无关 untracked 路径明确排除，不允许使用 `git add .`、目录级广泛暂存、stash、clean、reset 或 checkout 覆盖。
- 候选全集回归首次为 `259 passed / 1 failed`。根因为既有 `tests/test_run_voc_unlabeled_small_shard_staging.py` 直接覆写共享 gate 函数且未恢复，污染后续 U0 测试；单测隔离时 U0 为 `12 passed`。GitNexus 对目标测试函数的 upstream impact 为 exact LOW、0 调用方、0 流程；改用 `monkeypatch.setattr` 后，污染顺序 `35 passed`、候选全集 `260 passed in 2.42s`。
- Graphify AST 更新后为 `16,765 nodes / 46,676 edges / 748 communities`；40 个非代码文件零节点和社区标签漂移提示保留，未运行 LLM 重标记。
- 秘密扫描：私钥块 0；token 格式唯一命中是 `zendesk-` 参数名的词法误报；旧身份/宽松校验命中只存在于禁止性测试断言。候选 Python 文件尾随空白为 0。

### 原子 commit 顺序

1. 测试隔离：仅修复 provider budget 测试的共享模块污染。
2. tracked SSH 运行时：10 个既有 runner 与 1 个既有配对测试。
3. SSH 运维文档：3 个既有文档，加 `CLAUDE.md` 的 D0 单行补丁；`CLAUDE.md` 原有 46 行新增 diff 不入 index。
4. U0：Provider retry runner + 配对测试。
5. U1：2 个只读审计 runner + 2 个配对测试。
6. U2：6 个 dictionary/Superset runner + 6 个配对测试。
7. U3：4 个 v6.4.1 staging/Superset runner + 4 个配对测试。
8. U4：production preflight/write/RLS 三 runner + 三个配对测试。
9. 集中契约：`tests/test_ssh_identity_hardening.py`。

每组必须使用精确路径暂存，依次检查 cached name-status/stat/check、运行最小相关测试、执行 GitNexus staged detect-changes，再 commit。任一组出现额外路径、测试失败、HIGH/CRITICAL 影响或秘密命中即停止。

### 执行结果

Git 纳入已从 `main@6711b9e140685181038d9752e153766e8f6c7784` 原子推进到 `main@81b2649a9a3b2c3315e69ebc7c782caf164011e3`，共 9 个非 merge 本地提交：

```text
4384390 test(provider): isolate shared gate monkeypatches
c070e52 security(ssh): pin dedicated identity for tracked runners
7aaea11 docs(ssh): replace legacy identity examples
2cc7198 feat(labeling): add guarded provider retry runner
2aeb92b feat(audit): add read-only VOC lineage preflights
0c88f45 feat(superset): add guarded dictionary promotion chain
f950660 feat(superset): add guarded VOC tag v641 staging chain
bbe82b1 feat(superset): add governed production integration gates
81b2649 test(ssh): enforce dedicated identity contracts
```

- 基线到当前 `HEAD` 的路径集合为 `49 expected / 49 actual / 0 missing / 0 unexpected`，merge commit 为 0；没有任何无关 tracked、untracked 或 Graphify 输出进入提交。
- 每组 staged `name-status`、`stat`、`diff --check` 和提交后暂存区检查均通过；最终暂存区为 0。
- `CLAUDE.md` 仅 D0 一删一增进入 `7aaea11`；原有 `46 additions / 0 deletions` 仍完整保留在工作区。
- GitNexus staged 检测：测试隔离、文档、U1、集中契约为 LOW；tracked runtime 为 MEDIUM、仅 1 条既有 SSH/psql 流程；U0/U2/U3/U4 因新增完整可执行链得到 coarse HIGH，均先暂停，再对 1/6/4/3 个 `run` 入口逐一做 exact upstream impact，结果全部 LOW，无未解释 HIGH/CRITICAL。
- 分组回归依次为 `35`、`100`、`12`、`7`、`62`、`71`、`58` passed；最终 27 个相关测试文件为 `260 passed in 2.39s`。
- Graphify 已覆盖全部候选代码：`16,765 nodes / 46,676 edges / 748 communities`；未执行 LLM 重标记。
- `CLAUDE.md` 与 `scripts/` 复扫：`ai_video.pem=0`、`StrictHostKeyChecking=accept-new=0`、`StrictHostKeyChecking=no=0`；49 个授权路径私钥块为 0。
- 当前本地跟踪引用比较为 `origin/main...HEAD = 0 behind / 134 ahead`；本门禁未 fetch、push、创建 PR、merge 或部署，不能把该本地比较冒充为远端当前状态。
- 剩余工作区为 10 个 tracked 修改和 1,724 个 untracked 路径；授权候选中仅 `CLAUDE.md` 因原有 46 行新增内容继续显示 modified，其余候选均已 clean/tracked。没有 stash、clean、reset、checkout 或删除任何用户资产。
- 未执行 SSH、数据库、Superset、Provider、通知、Docker、Nginx、systemd、生产写入或远端凭据变更。

## 14. 远端 Git 发布拓扑与候选闭包审计（2026-08-03）

### 授权范围

本门禁允许刷新 `origin`、修复发布前本地测试阻塞、构造仓库外临时 worktree 并验证候选；不允许 push、PR、merge、部署或任何业务/生产执行。

### 新增本地测试治理提交

- 全量发布前测试首次暴露 4 个 tracked 测试未登记 evidence lane：`2886 passed / 1 failed`。
- 采用 TDD 增加精确 lane 合同后，只修改 `tests/conftest.py` 与 `tests/test_pytest_evidence_lanes.py`；RED 命中 `unclassified`，GREEN 为 lane 合同 `6 passed`、safe-local `1164 passed`、当前工作区全量 `2887 passed`。
- GitNexus staged detect-changes 为 LOW、2 个 changed symbols、0 affected processes；增量索引更新另因 `Invalid UTF-8` 失败，故不把索引结论上调为最新全图。
- 新提交为 `8292de1d1c88cbb8b96f5a817d2331945c16fbe8`，消息 `test(pytest): classify SSH gate evidence lanes`；SSH 候选现为 10 个本地提交。

### 最新远端证据

- `git fetch --prune origin` 前后 tracking SHA 均为 `0f01e191a9341068c1a075d43d00456fa0f7cafd`；`origin/main...HEAD = 0 behind / 135 ahead`。
- ahead 结构为既有 125 提交 + SSH/pytest 候选 10 提交；135 个提交均非 merge。
- GitHub 仓库为 private，当前账号 ADMIN，无 open PR；branch protection/rules 端点因当前计划返回 `403`，不能假设存在服务端主分支保护。
- 全候选差异为 `763 files / 260,864 insertions / 402 deletions`；最大 blob 约 3.57 MB。无可用标准秘密扫描器，脱敏 diff 模式扫描为 0 高置信命中；standalone HTML 内嵌 JPEG base64 的宽松正则命中已确认是误报。

### 候选闭包判定

1. **10 提交原样重放：失败。** 从 `origin/main` 重放第一个 `4384390` 即因远端不存在其目标测试而发生 modify/delete 冲突。
2. **7 个路径引入前置 + 10 提交：失败。** 第 2 个前置提交继续依赖远端不存在的两个 service API 测试，闭包继续扩张。
3. **51 路径内容快照：失败。** 远端缺失的 48 个路径按最终内容新增、3 个既有路径应用局部补丁后，相关测试 `152 passed / 39 failed`；缺失 batch precision gate、project-state snapshot、raw adapter 等前置模块。
4. **完整 135 提交：通过本地干净树验证。** 最新远端基线为 `286 passed`；完整候选 safe-local `1164 passed`、全量 `1959 passed`、`git diff --check` 通过。

因此当前不存在已通过测试的“只发布 10 提交”或“只发布 51 路径”候选。唯一有完整本地证据的远端候选是全部 135 个提交；若选择发布，必须推新分支并创建 Draft PR，禁止直接 push `main`。

### 工作区与动作边界

- 主工作区暂存区为 0；10 个 tracked 修改、1,768 个 untracked 路径以及 `CLAUDE.md` 原有 `46 additions / 0 deletions` 均保留。
- 仓库外临时 worktree 和不可用候选已删除；其内容可由记录的 refs/路径规则重建，主仓库 refs 未改变。
- 未 push、未创建 PR、未 merge、未部署；未执行 SSH、数据库、Superset、Provider、通知、Docker、Nginx、systemd 或生产写入。

### 选项 1 本地集成闭环（2026-08-04）

- 用户选择“Merge back to main locally”。当前候选本来就位于普通主工作树的 `main@8292de1`，且只有 `main` 指向该 HEAD；不存在独立 feature branch，故本门禁不能也不应生成额外 merge commit。
- 重新 fetch 后远端仍为 `origin/main@0f01e19`，拓扑保持 `0 behind / 135 ahead`，远端没有指向 `8292de1` 的 ref，也没有 open PR。
- 仓库外干净 detached worktree 全量 pytest 为 `1959 passed in 24.92s`。
- `git merge --ff-only origin/main` 返回 `Already up to date`；HEAD、tracked diff 指纹、untracked 清单指纹、暂存区计数和 dirty/untracked 计数前后逐项一致。
- 临时验证 worktree 及其 1 个测试生成状态项已按明确 `/tmp/ai-nlp-voc-local-merge.*` 路径删除；不处理任何其他 host-owned worktree。
- 结论：选项 1 已以 no-op 方式完成本地收口；远端仍未发布，完整 135 提交仍只存在于本地 `main`。
