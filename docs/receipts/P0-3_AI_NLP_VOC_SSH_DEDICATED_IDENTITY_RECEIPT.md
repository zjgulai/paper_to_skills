# P0-3 ai_nlp_voc 专属 SSH 身份激活回执

执行日期：2026-08-02  
生产变更时间：2026-08-02 15:30:20 CST  
目标：`ubuntu@101.34.52.232`  
证据等级：`L4-authorized-live`

## 授权与边界

用户明确授权执行紧接上一回执的下一凭据门禁。本次仅执行：

1. 为 `ai_nlp_voc` 在仓库外生成专属 Ed25519 密钥对。
2. 备份并原子追加新公钥到远端 `authorized_keys`。
3. 使用新身份执行独立 SSH 和只读 SFTP 验收。
4. 新建本机 `ai-nlp-voc-production` 别名。
5. 将 `ai_nlp_voc` 仓库内的共享 `DDDD.pem` 移到仓库外隔离目录。

本次不删除远端共享 RSA，不批量修改 `ai_nlp_voc` 的既有 dirty worktree，不部署代码，不修改 Docker/Nginx/systemd 状态。

## 项目前置检查

- 已读取 `/Users/pray/project/ai_nlp_voc/AGENTS.md`。
- 已按项目规则执行 Graphify SSH/部署身份查询。
- Git 基线：`main@707bcdaa2506`。
- worktree 在本次之前已包含大量 tracked/untracked 变更；本次未修改任何 tracked 文件，未提交、未暂存、未重排现有变更。
- 仓库内 `DDDD.pem` 未被 Git 跟踪，权限 `600`，指纹为共享 RSA `SHA256:bSL6VD1I1Off2vGwmUZd+D2OAfnMi705tBD1nkLSOsY`。
- 多个 tracked 运维脚本仍默认仓库根 `ai_video.pem`，一个脚本默认 `/Users/pray/Downloads/DDDD.pem`，部分文档仍包含 `StrictHostKeyChecking=no`。这些是本次之前的 tracked 技术债，需在独立代码硬化门禁中经 Graphify/GitNexus 影响分析后原子修复；本次不改动。

## ai_nlp_voc 新身份

| 项目 | 值 |
|---|---|
| 私钥 | `/Users/pray/.ssh/ai-nlp-voc-production-ed25519` |
| 公钥 | `/Users/pray/.ssh/ai-nlp-voc-production-ed25519.pub` |
| 指纹 | `SHA256:Bqwk2pEd7ZlzmFlXZRh6WrN727BQi2H9Bvuy8EGCmgc` |
| 类型 | Ed25519 |
| 私钥权限 | `600` |
| 公钥权限 | `644` |
| 远端选项 | `restrict` |
| SSH 别名 | `ai-nlp-voc-production` |

私钥无口令，用于无交互运维链。它只保存在仓库外，通过文件权限、项目隔离、远端 `restrict`、`IdentitiesOnly=yes` 和 `StrictHostKeyChecking=yes` 降低风险。

## 远端变更证据

### 变更前

- `authorized_keys` 条目：2。
- 文件 SHA-256：`c0f89a9edf216f85e850e094bd9daceeccb47a3b52131c4ba9dcf2fb4f578aad`。
- 已有指纹：共享 RSA 与 paper2skills Ed25519。
- ai_nlp_voc 公钥注释条目数：0。

### 回滚备份

- 路径：`/home/ubuntu/.ssh/authorized_keys.pre-ai-nlp-voc-20260802T073020Z.bak`。
- 权限：`600`，所有者 `ubuntu:ubuntu`。
- SHA-256：`c0f89a9edf216f85e850e094bd9daceeccb47a3b52131c4ba9dcf2fb4f578aad`，与变更前一致。

### 变更后

- `authorized_keys` 条目：3。
- 文件 SHA-256：`d19b0078685f11a47eda7fdcb3f76be60b1cd55e659d9ce48d85b728a8708ed7`。
- 共享 RSA、paper2skills Ed25519、ai_nlp_voc Ed25519 各出现 1 次。
- ai_nlp_voc 条目解析为 `restrict ssh-ed25519`。

## 验收证据

- 新 ai_nlp_voc Ed25519 独立 SSH 会话成功，返回 `ubuntu@VM-0-16-ubuntu`。
- 新身份只读 SFTP 成功访问 `/opt/voc-superset/docker-compose.yml` 元数据。
- `voc_superset=running/healthy`，`voc_labeling_api_api=running/healthy`。
- paper2skills Ed25519 和共享 RSA 在追加后均仍可建立独立会话。
- `ssh -G ai-nlp-voc-production` 显示仅使用新专属私钥，别名登录通过。

## 仓库内共享私钥处置

- 原路径：`/Users/pray/project/ai_nlp_voc/DDDD.pem`。
- 隔离路径：`/Users/pray/.ssh/quarantine/ai_nlp_voc/DDDD-shared-bootstrap-20260802.pem`。
- 隔离后权限：`600`。
- 指纹保持为 `SHA256:bSL6VD1I1Off2vGwmUZd+D2OAfnMi705tBD1nkLSOsY`。
- `DDDD.pem` 未被 Git 跟踪，移动后该路径的 Git status 条目数为 0。
- 仓库内私钥后缀复扫只剩 `tmp/acquisition/minio-*` 下的上游测试证书/密钥 fixture；未发现 `DDDD.pem`、ai_nlp_voc 新私钥或其他项目部署私钥。

## 共享 RSA 暴露半径

在 `/Users/pray/.ssh` 与 `/Users/pray/project` 深度 7 的私钥指纹扫描中，共发现 25 份与共享 RSA 指纹完全一致的私钥文件，其中包括：

- `~/.ssh/DDDD.pem`、paper2skills bootstrap 副本与 ai_nlp_voc 隔离副本。
- `Reddit_VOC`、`VOA`、`ai_employ_platform`、`ai_pm_library`、`ai_product_select`、`ai_software`。
- `business_insight`、`business_insight_hub`、`cloud_hub`、`ecom_ana_overview`、`hot_article`、`kb`。
- `lute_skills_starlink`、`medical_audit`、`mkt53`、`plugin_hub`、`shopify`、`platform-operations -wiki`。
- `data_achieve` 下的两个子项目、`hermes_evo/AI_vedio`、`ai_software/doccanvas`。

这是“本地文件副本存在”证据，**不证明 25 个路径均在活跃使用该身份**。但在逐项目核对实际消费者和替代身份前，不能安全删除远端共享 RSA。

## 下一独立门禁

下一门禁应改为“共享 RSA 全局消费者审计与分批身份迁移”，而不是直接删除。最小证据要求：

1. 为每个副本解析所属项目、实际服务器、部署命令与最近使用证据。
2. 对仍需访问同一 CVM 的项目创建项目专属身份并独立验证。
3. 对不再使用的副本进行可回滚隔离，保留指纹和处置回执。
4. 只有活跃消费者全部迁移并获得新的生产删除授权后，才可从 `authorized_keys` 删除共享 RSA。

## 后续本地原子硬化门禁（2026-08-02）

用户随后明确授权继续下一批待完成任务。本批仅修改 `ai_nlp_voc` 中已跟踪且未被既有 dirty worktree 占用的本地源码、测试和运维文档；未获得提交、部署、远端删除共享 RSA 或生产写入授权。

### 前置影响门禁

- 代码硬化前基线：`main@64987b75b574`；工作区已有大量他人 tracked/untracked 变更。
- 已先运行 Graphify 查询；修改后运行 `graphify update .`。
- GitNexus 索引比当前 HEAD 落后 7 个提交；`gitnexus analyze . --index-only` 因索引层 `Invalid UTF-8` 中止，未把索引声称为最新。
- 现有索引对 `parse_args` 报 LOW、`remote_command` 报 MEDIUM、`execute_remote` 报 HIGH；本批明确避开 HIGH 的 `execute_remote`。
- 最终 `detect_changes(scope=unstaged)` 报整仓 LOW、无受影响执行流，但因输出含损坏符号 ID，仅作为辅助证据；定向测试和精确 diff 是主证据。

### 原子改动

- `scripts/run_voc_batch_labeling_scope_resolution_readonly.py`
  - 删除 `/Users/pray/Downloads/DDDD.pem` 默认值。
  - 默认使用仓库外 `~/.ssh/ai-nlp-voc-production-ed25519`，允许 `AI_NLP_VOC_SSH_KEY` 覆盖。
  - 支持 `AI_NLP_VOC_KNOWN_HOSTS` / `--known-hosts-file`。
  - SSH 固定为 `IdentitiesOnly=yes`、`StrictHostKeyChecking=yes` 和显式 `UserKnownHostsFile`。
- `tests/test_run_voc_batch_labeling_scope_resolution_readonly.py` 新增 3 个回归测试，覆盖仓库外默认值、环境覆盖和严格 SSH 选项。
- 3 份 tracked-clean 运维文档改用 `AI_NLP_VOC_SSH_KEY`，删除旧 `ai_video.pem`/仓库内 `DDDD.pem` 命令路径及 `StrictHostKeyChecking=no|accept-new`：
  - `docs/workflows/workflow-superset-dashboard50-rollback-stable.md`
  - `docs/workflows/workflow-superset-shared-user-access-stable.md`
  - `docs/superpowers/plans/2026-07-13-voc-labeling-rest-api/10-tencent-lighthouse-deployment-plan.md`

### 验收

- 修改前基线：目标测试 `5 passed`。
- 修改后：目标测试与 evidence-lane 测试合计 `14 passed`。
- `compileall`、`git diff --check` 通过。
- 所改 5 个文件复扫：旧 Downloads/仓库内密钥路径和 `StrictHostKeyChecking=no|accept-new` 为 0 命中。
- 默认专属私钥存在且 mode 为 `0600`；`101.34.52.232` 已存在于 `~/.ssh/known_hosts`。
- 项目未安装/配置 Ruff，因此未把 Ruff 记为通过项，也未擅自安装全局依赖。

### 剩余边界

- 本节记录首批完成时的状态；当时仍有 9 个 tracked-clean 脚本引用仓库根 `ai_video.pem`，已在下方第二批门禁中完成迁移。
- 另有 1 个 tracked-dirty 文档和 16 个 untracked 脚本含旧引用，属于现有工作区所有权边界，需先合并或确认所有权。
- 本批未暂存、未提交、未推送、未发起 SSH 网络连接、未调用业务 API/数据库/模型供应商/通知通道，也未修改 Docker、Nginx、systemd 或远端 `authorized_keys`。

## 第二批 tracked-clean SSH 原子硬化门禁（2026-08-02）

用户再次明确授权继续下一批待完成任务。本批只处理首批回执中列出的 9 个 `tracked-clean` 脚本；不处理 1 个 tracked-dirty 文档、16 个 untracked 旧引用脚本或其他约 1800 个未跟踪资产。

### 前置影响门禁

- 编辑前基线：`main@6711b9e14068`；9 个候选脚本及其既有测试均重新确认 `tracked-clean`。
- 已先运行 Graphify 查询，并按仓库规则执行 `node .gitnexus/run.cjs analyze --index-only`。
- GitNexus 完成强制全量重建并与当前 HEAD 对齐：`56,642 nodes / 86,284 edges / 1,443 clusters / 300 flows`。
- 对 9 个 `parse_args` 和 9 个 `ssh_base` 逐一运行 upstream impact：17 个 LOW、1 个 MEDIUM、0 个 HIGH/CRITICAL。
- 唯一 MEDIUM 为 `run_voc_unlabeled_small_shard_staging.parse_args`：5 个直接依赖、1 条流程；经 UID 精确解析后继续执行。

### 原子改动

以下 9 个脚本统一完成相同契约：

- `AI_NLP_VOC_SSH_KEY` / `AI_NLP_VOC_KNOWN_HOSTS` 环境覆盖。
- 默认仓库外 `~/.ssh/ai-nlp-voc-production-ed25519` 和 `~/.ssh/known_hosts`。
- 新增 `--known-hosts-file`。
- SSH 强制 `IdentitiesOnly=yes`、`StrictHostKeyChecking=yes`、显式 `UserKnownHostsFile`。
- 删除仓库根 `ai_video.pem` 默认值和 `StrictHostKeyChecking=accept-new`。

修改文件：

1. `scripts/generate_voc_raw_staging_promotion_dedup_exclude_map.py`
2. `scripts/run_voc_raw_default_lane_formal_production_row_write.py`
3. `scripts/run_voc_raw_fact_target_contract_ddl_patch.py`
4. `scripts/run_voc_raw_loop24f_p0_row_staging_load.py`
5. `scripts/run_voc_raw_manifest_only_staging_load.py`
6. `scripts/run_voc_raw_staging_promotion_post_ddl_readonly_recheck.py`
7. `scripts/run_voc_raw_staging_promotion_readonly_preflight.py`
8. `scripts/run_voc_raw_staging_promotion_remediation_readonly_recheck.py`
9. `scripts/run_voc_unlabeled_small_shard_staging.py`

新增自有测试：`tests/test_ssh_identity_hardening.py`，参数化覆盖全部 9 个脚本的环境覆盖、仓库外默认值引用和严格 SSH 选项。

### 验收

- 修改前：9 组既有脚本测试 `92 passed`。
- 修改后：既有测试、新安全契约测试和 evidence-lane 测试合计 `107 passed`。
- 新安全契约测试单独运行：`9 passed`。
- 9 个 CLI `--help` 入口、`compileall`、`git diff --check` 全部通过。
- 默认专属私钥存在且 mode 为 `0600`；目标 IP 已存在于 `~/.ssh/known_hosts`。
- 9 个脚本复扫：仓库根 `ai_video.pem`、Downloads `DDDD.pem`、`StrictHostKeyChecking=no|accept-new` 为 0 命中。
- Graphify 修改后更新成功：`16,742 nodes / 46,610 edges / 745 communities`。
- GitNexus `detect_changes(scope=unstaged)` 的整仓结果为 MEDIUM，唯一受影响流程为 `Run → Psql_remote_command`；流程追踪为 `run → remote_health → psql_remote → psql_remote_command`。精确 diff 未修改 SQL、授权或写入逻辑，MEDIUM 来自 SSH 调用链及同文件 hunk 映射。

### 剩余边界

- 旧引用分类已从 `9 tracked-clean + 1 tracked-dirty + 16 untracked` 收敛为 `0 tracked-clean + 1 tracked-dirty + 16 untracked`。
- tracked-dirty/untracked 文件继续保留原状；本批未暂存、未提交、未推送、未发起 SSH 网络连接，也未修改生产、Docker、Nginx、systemd 或远端授权。

## 第三批受保护旧引用所有权审计门禁（2026-08-02）

用户继续授权紧接上一批的下一门禁。本批只审计剩余 `1 tracked-dirty + 16 untracked` 文件的归属、调用链、测试和未来合并批次；没有获得覆盖这些文件、暂存、提交、推送、部署或业务执行授权。

### 当前证据

- 审计基线仍为 `main@6711b9e14068`，暂存区为空。
- 1 个目标文档是 tracked-dirty；16 个目标脚本与 16 个同名测试均不在 `HEAD`。
- 32 个 untracked 脚本/测试与 2026-07-27 evidence-lifecycle 清单逐一比对，`32/32` SHA-256 完全一致；全部为 `domain_consolidation_pending`、`automatic_delete_allowed=false`。
- 当前纯本地回归：16 个同名测试文件共 `118 passed in 1.19s`。
- 目标文件中仍有 39 个遗留命中：`ai_video.pem` 17、`StrictHostKeyChecking=accept-new` 21、`StrictHostKeyChecking=no` 1。
- Graphify 将它们识别为 dictionary/Superset、v6.4.1 business dashboard、VOC lineage/provider retry 三条主要执行链。
- GitNexus 对 16 个 `parse_args` 和 21 个 SSH/SCP helper 执行 upstream impact，37/37 均为 exact LOW，0 MEDIUM/HIGH/CRITICAL；直接 import 与产物链仍以源码人工核对为准。

### 对抗性发现

- `run_voc_unlabeled_small_shard_provider_error_retry.py` 会调用上一批已硬化的 `run_voc_unlabeled_small_shard_staging.py::run_remote()`，但前者尚未提供后者现在必需的 `args.known_hosts_file`。现有 10 个测试未覆盖该外部执行参数链，实际执行前存在兼容性缺口。
- RLS governance 生成器直接导入 production preflight/write 两个脚本并复用其 SSH 查询函数，三者不能拆分迁移。
- `CLAUDE.md` 的目标旧命令与 `HEAD` 内容一致，既有 dirty diff 在其他区段；未来只允许单行手术补丁并精确复核 diff。
- LOW 图影响、测试通过或存在执行开关均不构成 Provider、数据库、Superset、生产或 SSH 执行授权。

### 合并清单与下一门禁

完整清单：`P0-3_AI_NLP_VOC_PROTECTED_REFERENCE_OWNERSHIP_MANIFEST.md`。

已划分：

1. U0：Provider retry 参数链兼容性修复，优先级最高。
2. U1：2 个独立只读 warehouse/lineage 审计脚本。
3. U2：6 个 dictionary/Superset 全链脚本。
4. U3：4 个 v6.4.1 staging/Superset 链脚本。
5. U4：production preflight + production write + RLS 三脚本原子组。
6. D0：tracked-dirty `CLAUDE.md` 单行手术补丁。

下一编码门禁只应处理 U0 的 Provider retry 脚本、同名测试与集中 SSH 契约测试；只修复身份/known-hosts 参数兼容性，不执行 Provider、网络、数据库或 staging upsert。

### 本门禁明确未发生

- 未修改上述 17 个受保护目标文件或其 16 个同名测试。
- 未暂存、提交、推送或部署。
- 未执行 SSH、Provider、数据库、Superset、通知、Docker、Nginx、systemd 或远端授权变更。

## 第四批 U0 Provider retry 参数链兼容性门禁（2026-08-02）

用户明确授权执行所有权清单中的下一门禁 U0。本批只修改 Provider retry runner、其同名测试和集中 SSH 安全契约测试；不运行 Provider、SSH、数据库或 staging upsert，不暂存、不提交、不部署。

### 前置门禁

- 基线：`main@6711b9e14068`；3 个目标文件均为既有 untracked 资产，暂存区为空。
- 修改前 SHA-256：runner `622fa1b9...af0c7`、同名测试 `46e640f8...d9c20`、集中契约测试 `1dbd2480...e916c`。
- Graphify 确认真实链路：`execute_staging_upsert -> shard.run_remote -> shard.ssh_base`。
- GitNexus 索引与 `HEAD` 对齐；`parse_args` 为 exact LOW/3，依赖侧 `ssh_base` 为 exact LOW/11，并命中 Provider retry 与 small-shard staging 两条流程。
- 修改前 Provider retry + staging dependency + SSH contract 定向基线：`42 passed`。

### 原子改动

- Runner 新增 `AI_NLP_VOC_SSH_KEY`、`AI_NLP_VOC_KNOWN_HOSTS` 环境覆盖。
- 默认值迁到仓库外 `~/.ssh/ai-nlp-voc-production-ed25519`、`~/.ssh/known_hosts`。
- 新增 `--known-hosts-file`，修复已硬化 `shard.ssh_base(args)` 所需属性缺失。
- 同名测试新增仓库外默认值和完整委托链测试；`shard.run_local` 被本地 stub 截断，断言严格 SSH 选项后返回伪造的 upsert 计数。
- 集中安全契约增加 delegated runner 覆盖。
- 未改变 Provider 开关、授权范围、预算、SQL、staging upsert 或生产边界。

### 验收

- 修改后定向回归：`45 passed in 0.27s`。
- `uv run python` 使用 Python 3.12.13；compile 与 runner `--help` 均通过。
- U0 runner 旧仓库密钥路径和宽松 host-key 选项为 0 命中。
- 专属私钥存在且 mode `0600`；目标主机在 known-hosts 中有 3 条记录。
- Graphify update 成功：`16,746 nodes / 46,625 edges / 742 communities`。
- GitNexus 整仓 detect-changes 为 MEDIUM（24 files / 142 symbols / 1 inherited flow）；U0 文件仍 untracked，故该整仓结果不能隔离本批，定向 LOW impact、源码扫描与测试为主证据。
- 新 SHA-256：runner `1cf330b9...0116`、同名测试 `e1f572aa...b199`、集中契约测试 `09c82d2b...220`。
- `HEAD` 未变化，暂存区为空；未提交、推送或部署。

### 对抗性运行时发现

- 系统 Python 3.9 低于仓库声明的最低版本，失败不作为项目门禁结果。
- 但 Python 3.10.19 也因 `from datetime import UTC` 无法启动 runner，而 `pyproject.toml` 声明 `requires-python >=3.10`；同类导入覆盖仓库内 222 个文件。
- 项目 `uv` Python 3.12.13 当前可用。版本声明与源码能力的系统性漂移需独立治理，不应夹带进 SSH 修复。

### 剩余边界与下一门禁

- 受保护旧引用从 39 处降到 38 处：`ai_video.pem` 16、`accept-new` 21、`StrictHostKeyChecking=no` 1。
- 剩余载体为 `1 tracked-dirty + 15 untracked`；U0 runner 仍是 untracked，是否纳入 Git 需独立 staging/commit 授权。
- 下一 SSH 门禁为 U1：两个独立只读 warehouse/lineage 审计脚本及其测试。
- 本批未运行 SSH、Provider、数据库、Superset、通知、Docker、Nginx、systemd 或远端授权变更。

## 第五批 U1 独立只读审计 runner SSH 硬化门禁（2026-08-02）

用户明确授权执行所有权清单中的下一门禁 U1。本批只修改两个独立只读 runner、各自同名测试与集中 SSH 安全契约测试；不运行 SSH、数据库、Superset、Provider 或通知，不暂存、不提交、不部署。

### 前置门禁

- 基线仍为 `main@6711b9e14068`；5 个目标文件均为既有 untracked 资产，暂存区为空。
- 修改前 SHA-256：raw preflight runner `6d6fa8c8...f777`、其测试 `54e7b7e0...ec5b`、live lineage runner `4b3905da...9833`、其测试 `26a7904f...78b`、集中契约测试 `09c82d2b...220`。
- Graphify 确认两个 runner 的 `collect_results -> execute_remote_csv_query` 只读执行链。
- GitNexus 编辑前定向影响：两个 `parse_args` 分别 exact LOW/5、LOW/4；两个 `execute_remote_csv_query` 均 exact LOW/0。LOW/0 不覆盖源码可见的动态调用，因此以 Graphify、源码和测试共同补证。
- 修改前 U1 两组同名测试与集中安全契约：`15 passed`。

### 原子改动

- 两个 runner 新增 `AI_NLP_VOC_SSH_KEY`、`AI_NLP_VOC_KNOWN_HOSTS` 环境覆盖。
- 默认值迁到仓库外 `~/.ssh/ai-nlp-voc-production-ed25519`、`~/.ssh/known_hosts`，并新增 `--known-hosts-file`。
- SSH 命令固定 `BatchMode=yes`、`IdentitiesOnly=yes`、`StrictHostKeyChecking=yes` 与显式 `UserKnownHostsFile`，移除 `accept-new`。
- 两个同名测试各新增命令截获回归；集中契约参数化覆盖仓库外默认值、环境覆盖、严格主机校验及 `BEGIN READ ONLY ... ROLLBACK`。
- 所有外部执行均由 monkeypatch 的 `subprocess.run` 截断并返回本地 CSV fixture；未改变 SQL、查询范围、本地产物或授权开关。

### 验收

- 修改后定向回归：`19 passed in 0.20s`。
- 5 个目标文件 `py_compile`、两个 CLI `--help` 和逐文件 whitespace check 通过。
- 两个 runner 复扫：`ai_video.pem`、`StrictHostKeyChecking=no|accept-new` 均为 0 命中。
- 专属私钥和 known-hosts 存在且 mode `0600`；未读取或输出私钥正文。
- Graphify update 成功：`16,749 nodes / 46,634 edges / 745 communities`。
- GitNexus 编辑后定向影响仍为 exact LOW/5、LOW/4、LOW/0、LOW/0；整仓 detect-changes 为 MEDIUM（24 files / 142 symbols / 1 inherited flow），但 U1 文件仍 untracked且工作区有大量既有变更，故整仓等级不能隔离本批。
- 生命周期复核：`26 matched / 6 expected changed / 0 missing`；6 个预期变化只对应已授权 U0/U1 runner 与配对测试。
- 新 SHA-256：raw runner `b394334e...f213`、其测试 `2ef7194f...c03d`、live runner `e7212c5e...f4de`、其测试 `7b69694c...dd4`、集中契约测试 `4b607dfb...53b`。
- `HEAD` 未变化，`CLAUDE.md` 指纹未变化，暂存区为空；未提交、推送或部署。

### 剩余边界与下一门禁

- 受保护旧引用从 38 处降到 34 处：`ai_video.pem` 14、`accept-new` 19、`StrictHostKeyChecking=no` 1。
- 剩余载体为 `1 tracked-dirty + 13 untracked`；U0/U1 runner 仍为 untracked，是否纳入 Git 需独立 staging/commit 授权。
- 下一 SSH 门禁为 U2：6 个 dictionary/Superset 链脚本及其 6 个配对测试；只允许身份与 known-hosts 契约修改和纯本地测试。
- 本批未运行 SSH、数据库、Superset metadata write、dataset refresh、Provider、通知、Docker、Nginx、systemd 或远端授权变更。

## 第六批 U2 dictionary/Superset 全链 SSH 硬化门禁（2026-08-03）

用户明确授权执行所有权清单中的下一门禁 U2。本批只修改 6 个 dictionary/Superset runner、6 个同名测试与集中 SSH 安全契约测试；不运行 SSH、数据库、staging load、Superset metadata write、dataset refresh 或通知，不暂存、不提交、不部署。

### 前置门禁

- 基线仍为 `main@6711b9e14068`；13 个目标文件均为既有 untracked 资产，暂存区为空。
- 6 个 runner 和 6 个配对测试修改前 SHA-256 与 2026-07-27 生命周期清单逐一匹配；集中契约测试为 U1 后指纹 `4b607dfb...53b`。
- Graphify 确认 U2 从只读 preflight、staging load/view smoke、metadata sync、staging dataset smoke 到 production refresh 的完整链路，并识别 3 个独立 SCP 命令分支。
- GitNexus 索引与 HEAD 对齐；6 个 `parse_args`、5 个 SSH/查询 helper 与 4 个 SCP/执行函数共 15 个符号全部 exact LOW，0 MEDIUM/HIGH/CRITICAL。
- 修改前 U2 六组同名测试与集中安全契约：`43 passed`。

### 原子改动

- 六个 runner 统一新增 `AI_NLP_VOC_SSH_KEY`、`AI_NLP_VOC_KNOWN_HOSTS` 环境覆盖，默认仓库外专属 Ed25519 与 `~/.ssh/known_hosts`。
- 六个 CLI 均新增 `--known-hosts-file`。
- 全部 SSH 与 staging-load、app-context-smoke、production-refresh 三个 SCP 分支固定 `BatchMode=yes`、`IdentitiesOnly=yes`、`StrictHostKeyChecking=yes` 和显式 `UserKnownHostsFile`。
- 六个同名测试各新增严格身份回归；涉及 SCP 或只读 SQL 的测试截获真实命令数组，外部执行由 monkeypatch/stub 截断。
- 集中契约新增 6 个 runner，并补强仓库外 fallback 默认值断言。
- 未修改 staging/metadata/refresh 授权字段、显式执行开关、目标表、SQL 或产物链。

### 验收

- 最终定向回归：`55 passed in 1.25s`。首轮唯一失败是测试 Namespace 缺少 `connect_timeout`，修复夹具后整组全绿。
- 13 个目标文件 `py_compile`、六个 CLI `--help` 与逐文件 whitespace check 通过。
- 六个 runner 复扫：`ai_video.pem`、`StrictHostKeyChecking=no|accept-new` 均为 0 命中；执行开关与 `BEGIN READ ONLY ... ROLLBACK` 边界仍在。
- 专属私钥和 known-hosts 均存在且 mode `0600`，目标主机记录查询成功；未读取或输出私钥正文。
- Graphify update 成功：`16,756 nodes / 46,649 edges / 742 communities`，更新后查询命中新 helper、调用入口和测试节点。
- GitNexus 编辑后 15 个定向符号仍全部 exact LOW；整仓 detect-changes 为 MEDIUM（24 files / 142 symbols / 1 inherited flow），但目标文件 untracked且工作区有大量既有变更，故不能隔离归因给 U2。
- 生命周期复核：`14 matched / 18 expected changed / 0 missing`；18 个变化精确对应已授权 U0/U1/U2 的 runner/测试。
- 新 SHA-256 完整记录见所有权清单第 9 节；集中契约测试为 `e6a512d5...7180`。
- `HEAD` 未变化，`CLAUDE.md` 指纹未变化，暂存区为空；未提交、推送或部署。

### 剩余边界与下一门禁

- 受保护旧引用从 34 处降到 19 处：`ai_video.pem` 8、`accept-new` 10、`StrictHostKeyChecking=no` 1。
- 剩余载体为 `1 tracked-dirty + 7 untracked`；U0/U1/U2 runner 仍为 untracked，是否纳入 Git 需独立 staging/commit 授权。
- 下一 SSH 门禁为 U3：4 个 v6.4.1 staging/Superset 链脚本及其 4 个配对测试；只允许身份与 known-hosts 契约修改和纯本地测试。
- 本批未运行 SSH、数据库、staging DDL/load、Superset metadata write、dataset refresh、dashboard publish、Provider、通知、Docker、Nginx、systemd 或远端授权变更。

## 第七批 U3 v6.4.1 staging/Superset 全链 SSH 硬化门禁（2026-08-03）

用户明确授权执行所有权清单中的下一门禁 U3。本批只修改 4 个 v6.4.1 staging/Superset runner、4 个同名测试与集中 SSH 安全契约测试；不运行 SSH、数据库、staging DDL/load、Superset metadata write、dataset refresh、dashboard publish 或通知，不暂存、不提交、不部署。

### 前置门禁

- 基线为 `main@6711b9e14068`；9 个目标文件均为既有 untracked 资产，暂存区为空。
- 8 个 runner/配对测试修改前 SHA-256 与 2026-07-27 生命周期清单逐一匹配；集中契约测试为 U2 后指纹 `e6a512d5...7180`。
- Graphify 确认 staging load → metadata sync → dataset refresh → staging dashboard publish 产物链及 4 个独立 SCP 分支。
- GitNexus 索引与 HEAD 对齐；4 个 `parse_args`、4 个 `ssh_base` 和 4 个 SCP/执行 helper 共 12 个符号全部 exact LOW，0 MEDIUM/HIGH/CRITICAL。
- 修改前 U3 四组同名测试与集中安全契约：`60 passed`。

### 原子改动

- 四个 runner 统一新增 `AI_NLP_VOC_SSH_KEY`、`AI_NLP_VOC_KNOWN_HOSTS` 环境覆盖，默认仓库外专属 Ed25519 与 `~/.ssh/known_hosts`。
- 四个 CLI 均新增 `--known-hosts-file`。
- 全部 SSH 与 staging upload、metadata app-context smoke、dataset refresh、dashboard app-context 四个 SCP 分支固定 `BatchMode=yes`、`IdentitiesOnly=yes`、`StrictHostKeyChecking=yes` 和显式 `UserKnownHostsFile`。
- 四个同名测试各新增严格身份命令回归；集中契约新增 4 个 runner。外部调用全部由 monkeypatch/stub 截断。
- 未修改 staging/metadata/refresh/dashboard 授权字段、显式执行开关、目标对象、SQL 或产物链。

### 验收

- 最终定向回归：`68 passed in 0.44s`。
- 9 个目标文件 whitespace check 通过；四个 CLI `--help` 通过。
- 四个 runner 复扫：`ai_video.pem`、`StrictHostKeyChecking=no|accept-new` 均为 0 命中；四个显式 `--execute-*` 开关仍在。
- 专属私钥和 known-hosts 均存在且 mode `0600`，目标 IP 记录存在；未读取或输出私钥正文。
- Graphify update 后为 `16,760 nodes / 46,661 edges / 731 communities`，查询命中新 helper、入口和测试节点；40 个非代码数据文件零节点及社区标签漂移提示被如实保留，未执行 LLM 重标记。
- GitNexus 编辑后 12 个定向符号仍全部 exact LOW；整仓 detect-changes 为 MEDIUM（24 files / 142 symbols / 1 inherited flow），但目标文件 untracked 且工作区有大量既有变更，故不能隔离归因给 U3。
- 生命周期复核：`6 matched / 26 expected changed / 0 missing`；26 个变化精确对应已授权 U0/U1/U2/U3 的 runner/测试。
- 新 SHA-256 完整记录见所有权清单第 10 节；集中契约测试为 `56bb86b9...37b9`。
- `HEAD` 未变化，暂存区为空；未提交、推送或部署。

### 剩余边界与下一门禁

- 受保护旧引用从 19 处降到 7 处：`ai_video.pem` 4、`accept-new` 2、`StrictHostKeyChecking=no` 1。
- 剩余载体为 `1 tracked-dirty + 3 untracked`；U0–U3 runner 仍为 untracked，是否纳入 Git 需独立 staging/commit 授权。
- 下一 SSH 门禁为 U4：production dashboard integration preflight、write 与 RLS governance packet 三脚本及三组配对测试；只允许身份与 known-hosts 参数链修改和纯本地测试。
- 本批未运行 SSH、数据库、staging DDL/load、Superset metadata write、dataset refresh、dashboard publish、Provider、通知、Docker、Nginx、systemd 或远端授权变更。

## 第八批 U4 production integration / RLS SSH 参数链硬化门禁（2026-08-03）

用户明确授权执行所有权清单中的下一门禁 U4。本批只修改 production preflight、production write、RLS governance 三个 runner、三组同名测试与集中 SSH 安全契约测试；不运行 SSH、数据库、Superset preflight/write、RLS 查询、Provider 或通知，不暂存、不提交、不部署。

### 前置门禁

- 基线为 `main@6711b9e14068`；7 个目标文件均为既有 untracked 资产，暂存区为空。
- 6 个 runner/配对测试修改前 SHA-256 与 2026-07-27 生命周期清单逐一匹配；集中契约测试为 U3 后指纹 `56bb86b9...37b9`。
- Graphify 确认 RLS runner 同时导入 write 与 preflight，write 又导入 preflight，三脚本不可拆分。
- GitNexus 索引与 HEAD 对齐；两个 `ssh_base` 与三个 `parse_args` 共 5 个符号全部 exact LOW，0 MEDIUM/HIGH/CRITICAL。
- 修改前 U4 三组同名测试与集中安全契约：`52 passed`。

### 原子改动

- preflight 与 write runner 新增 `AI_NLP_VOC_SSH_KEY`、`AI_NLP_VOC_KNOWN_HOSTS` 环境覆盖、仓库外默认身份及 `--known-hosts-file`。
- 两条 SSH 路径固定 `BatchMode=yes`、`IdentitiesOnly=yes`、`StrictHostKeyChecking=yes` 和显式 `UserKnownHostsFile`。
- RLS runner 新增相同默认值与 `--known-hosts-file`，并用测试证明同一 Namespace 可供 `preflight.ssh_base` 与 `prod_write.ssh_base` 双路径消费。
- 三组同名测试各新增严格身份回归；集中契约新增两个直接 runner 与一个 RLS 组合委托用例。
- 未修改只读 SQL 包装、生产写入授权、显式执行开关、SQL、dashboard/dataset/RLS 目标对象或产物链。

### 验收

- 最终定向回归：`58 passed in 0.27s`。
- 7 个目标文件 whitespace check 通过；三个 CLI `--help` 通过。
- 三个 runner 复扫：`ai_video.pem`、`StrictHostKeyChecking=no|accept-new` 均为 0 命中；preflight/write 显式执行开关和 `BEGIN READ ONLY ... ROLLBACK` 仍在。
- 专属私钥和 known-hosts 均存在且 mode `0600`，目标 IP 记录存在；未读取或输出私钥正文。
- Graphify update 后为 `16,764 nodes / 46,675 edges / 751 communities`，查询命中三脚本导入链、新 helper 和测试节点；40 个非代码数据文件零节点及社区标签漂移提示被如实保留，未执行 LLM 重标记。
- GitNexus 编辑后 5 个定向符号仍全部 exact LOW；整仓 detect-changes 为 MEDIUM（24 files / 142 symbols / 1 inherited flow），但目标文件 untracked 且工作区有大量既有变更，故不能隔离归因给 U4。
- 生命周期复核：`0 matched / 32 expected changed / 0 missing`；32 个变化精确对应已授权 U0–U4 的 16 组 runner/测试。
- 新 SHA-256 完整记录见所有权清单第 11 节；集中契约测试为 `9c154f3a...51b9`。
- `HEAD` 未变化，暂存区为空；未提交、推送或部署。

### 剩余边界与下一门禁

- 受保护旧引用从 7 处降到 2 处：`ai_video.pem` 1、`accept-new` 0、`StrictHostKeyChecking=no` 1。
- 两处都位于同一 tracked-dirty `CLAUDE.md` 第 265 行；所有 16 个 untracked runner 的旧引用均已清零，但是否纳入 Git 仍需独立 staging/commit 授权。
- 下一门禁为 D0：只允许 `CLAUDE.md` 单行手术补丁与独立 diff 验收，本次 U4 授权不包含 D0。
- 本批未运行 SSH、数据库、Superset preflight/write、RLS 查询、staging/production 写入、Provider、通知、Docker、Nginx、systemd 或远端授权变更。

## 第九批 D0 tracked-dirty CLAUDE.md 单行手术门禁（2026-08-03）

用户明确授权执行所有权清单中的下一门禁 D0。本批仅允许修改 `/Users/pray/project/ai_nlp_voc/CLAUDE.md` 第 265 行的旧 SSH 示例、独立验证 diff 并更新本地凭据；不允许覆盖既有 dirty diff，不运行 SSH 或业务系统，不暂存、不提交、不推送、不部署。

### 前置门禁

- 基线为 `main@6711b9e140685181038d9752e153766e8f6c7784`，暂存区为空，`CLAUDE.md` 状态为 tracked-dirty。
- 修改前文件 SHA-256 为 `08048e1be47569878df2a86987758cd13927f7d4ed2d5a6feb647e858f2ce402`；既有 diff 为 `46 additions / 0 deletions`。
- 第 265 行旧命令在工作区仅出现 1 次、与 `HEAD` 对应行完全相同，且不在修改前 dirty diff 中。

### 原子改动

- 只把旧 `ai_video.pem` 与 `StrictHostKeyChecking=no` 示例替换为仓库外 `$HOME/.ssh/ai-nlp-voc-production-ed25519`、`BatchMode=yes`、`IdentitiesOnly=yes`、`StrictHostKeyChecking=yes` 和显式 `UserKnownHostsFile=$HOME/.ssh/known_hosts`。
- 未触碰原有 46 行新增内容，也未修改任何脚本、测试、运行时开关或业务对象。

### 验收

- 修改后文件 SHA-256 为 `f39b7809d420996f183d2b711251e10e84a428232f8d2309db5843b3805e3a53`，diff 为 `47 additions / 1 deletion`。
- 将新命令在内存中反向替换为旧命令后，文件 SHA-256 恢复为修改前的 `08048e1be47569878df2a86987758cd13927f7d4ed2d5a6feb647e858f2ce402`，证明除目标行外没有其他字节变化。
- `git diff --check -- CLAUDE.md` 通过；独立 diff 只新增目标行的一删一增，原有 46 行新增 diff 保持不变。
- `CLAUDE.md` 与 `scripts/` 的受保护旧引用为 0：`ai_video.pem=0`、`accept-new=0`、`StrictHostKeyChecking=no=0`。
- 新命令的 `zsh -n` 语法解析通过；专属私钥和 known-hosts mode 均为 `0600`，目标主机记录存在；未读取私钥正文，也未执行命令。
- D0 后 U4 纯本地定向回归仍为 `58 passed in 0.38s`。
- `HEAD` 未变化，暂存区为空；未提交、推送、部署，未运行 SSH、数据库、Superset、Provider、通知、Docker、Nginx、systemd 或远端授权变更。

### 关闭范围

本地受保护旧引用门禁已关闭。所有 16 组 runner/配对测试仍处于既有 untracked/dirty 生命周期，是否纳入 Git、怎样组织 commit 仍需单独授权；本门禁也不证明其他项目或生产侧共享凭据已完成退役。

## 第十批 Git 纳入与原子提交门禁（2026-08-03）

用户明确授权执行剩余 Git 纳入门禁。本批允许对已有回执的 SSH 身份硬化资产及必要测试依赖做精确暂存和本地 commit；不允许 push、PR、merge、部署或任何业务/远端执行。

### 前置与修复

- 基线为 `main@6711b9e140685181038d9752e153766e8f6c7784`，暂存区为空；49 个候选路径由 16 个 tracked、32 个 runner/配对测试 untracked 路径和 1 个集中安全契约测试组成。
- 33 个 untracked 文件 SHA-256 与 U0–U4 最终回执全部一致，`0 mismatch / 0 missing`；无符号链接。
- 首次候选全集回归为 `259 passed / 1 failed`。根因是既有 provider budget 测试直接覆写共享 gate 函数导致顺序污染，而非 Provider 解析逻辑回归；U0 隔离运行 `12 passed`。
- 对该测试函数执行 GitNexus impact 为 exact LOW、0 调用方/流程；改用 pytest `monkeypatch.setattr` 后，污染顺序 `35 passed`，全集恢复为 `260 passed`。Graphify 随后更新到 `16,765 nodes / 46,676 edges / 748 communities`。
- 秘密扫描无私钥块、无真实 token；唯一 token 格式命中是 `zendesk-` 参数名的词法误报，旧身份字符串只存在于禁止性测试断言。

### 9 个原子提交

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

每个提交都使用显式文件路径暂存，并完成 cached name-status/stat/check、最小相关测试和 GitNexus staged detect-changes。U0/U2/U3/U4 的完整新执行链触发 coarse HIGH 后均先暂停；逐入口 exact upstream impact 全部为 LOW，授权/只读/production 阻断与回滚测试通过，未运行任何 runner。

### 最终验收与边界

- 当前 `HEAD` 为 `81b2649a9a3b2c3315e69ebc7c782caf164011e3`；基线差异为 `9 commits / 0 merges / 49 expected paths / 49 actual paths / 0 missing / 0 unexpected`。
- 27 个相关测试文件最终为 `260 passed in 2.39s`；提交差异 `git diff --check` 通过。
- 受保护旧引用为 `0/0/0`，授权路径私钥块为 0，暂存区为空。
- `CLAUDE.md` 的 D0 单行已提交，但原有 `46 additions / 0 deletions` 继续留在工作区；其余无关工作区仍为 9 个 tracked 修改和 1,724 个 untracked 路径，未被暂存、删除、stash 或覆盖。
- 本地 tracking ref 显示 `origin/main...HEAD = 0 behind / 134 ahead`；未 fetch 或 push，因此不构成远端时效证明。
- 未执行 SSH、数据库、Superset、Provider、通知、Docker、Nginx、systemd、生产写入、PR、merge、部署或远端凭据变更。

## 第十一批远端 Git 发布前审计与候选构造门禁（2026-08-03）

用户授权执行下一独立门禁。本批只允许刷新远端 tracking ref、审计发布拓扑、修复发布前测试阻塞并在临时隔离 worktree 构造候选；不允许直接 push `main`、创建 PR、merge、部署或执行任何业务/生产动作。

### 发布前测试阻塞与第 10 个本地提交

- 27 个 SSH 相关测试仍为 `260 passed`，但首次全量回归得到 `2886 passed / 1 failed`：4 个刚纳入 Git 的测试没有显式 pytest evidence lane。
- 根因是 evidence-lane 合同只检查 `git ls-files`；这 4 个文件在上一门禁测试时仍为 untracked，提交后才首次进入合同检查。
- 先在 `tests/test_pytest_evidence_lanes.py` 增加 4 个精确 lane 断言并观察 RED，再在 `tests/conftest.py` 做最小登记：2 个 `local_only`、1 个 `read_only`、1 个 `side_effect`。
- 修复后 lane 合同 `6 passed`、CI 等价 safe-local `1164 passed`、当前 dirty 工作区全量 `2887 passed`；Graphify 更新为 `16,765 nodes / 46,676 edges / 749 communities`。
- GitNexus 增量更新因现有语料中的 `Invalid UTF-8` 失败；未把旧索引冒充最新全图。staged detect-changes 仍只识别 2 个测试治理文件，风险 LOW、0 受影响流程。
- 形成第 10 个本地原子提交：`8292de1 test(pytest): classify SSH gate evidence lanes`。提交后暂存区为空。

### 远端事实与发布拓扑

- `git fetch --prune origin` 成功；刷新前后 `origin/main` 均为 `0f01e191a9341068c1a075d43d00456fa0f7cafd`，远端默认分支也是 `main`。
- 当前本地 `main@8292de1d1c88cbb8b96f5a817d2331945c16fbe8` 相对最新远端为 `0 behind / 135 ahead`：前置历史 125 个提交，加本次 SSH 候选 10 个提交。
- GitHub 仓库为 private，当前账号权限 ADMIN，无 open PR；private 仓库的 branch-protection/rules API 返回计划级 `403`，因此不能依赖服务端保护阻止直接推主分支。
- 全部 135 个提交为线性非 merge 历史，合计 `763 files / 260,864 insertions / 402 deletions`；最大新增 blob 约 3.57 MB，没有 GitHub 100 MB 级对象阻塞。
- 本机没有 gitleaks/trufflehog/detect-secrets/git-secrets；对新增 diff 做脱敏高置信模式扫描后为 `0 potential secret hits`。首次宽松 Google-key 正则命中 standalone HTML 内嵌 JPEG base64，收紧长度与边界后证实为词法误报。

### 隔离候选对抗性验证

- 从最新 `origin/main` 建立仓库外临时 detached worktree，基线全量为 `286 passed`。
- 直接重放 10 个候选提交在第 1 个 `4384390` 即出现 modify/delete 冲突：目标测试在远端不存在。
- 51 个候选路径中有 33 个新增、18 个修改；15 个“修改”路径在远端不存在。它们可追溯到 7 个前置提交，但重放第 2 个前置提交又因两个 service API 测试缺失而冲突，依赖闭包继续扩张。
- 进一步构造 51 路径内容快照候选：48 个远端缺失路径按最终内容新增，3 个远端已有路径只应用本批局部补丁。该候选 `51 files / 29,757 insertions / 7 deletions`，关联回归为 `152 passed / 39 failed`，明确缺少 batch precision gate、project-state snapshot、raw adapter 等前置模块，因此不可发布。
- 唯一通过干净提交树验证的候选是完整 `origin/main..8292de1`：safe-local `1164 passed`、全量 `1959 passed`、`git diff --check` 通过。
- 临时 worktree、候选快照、pytest cache 和临时生成物已按明确 `/tmp/ai-nlp-voc-ssh-gate.*` 路径移除；主仓库 refs 与用户工作区未被清理、reset、stash 或覆盖。

### 决策边界

- 直接 push 当前 `main` 会一次性发布全部 135 个提交，不能被表述为“只发布 SSH 的 10 个提交”。
- “只发布 10 提交”与“只发布 51 路径”均已被隔离验证证伪；若继续远端发布，当前唯一有完整本地测试证据的方案是把全部 135 个提交推到新远端分支并创建 Draft PR，等待远端 CI 与人工审阅，禁止直接推 `main`。
- 当前主工作区暂存区为 0，仍保留 10 个 tracked 修改、1,768 个 untracked 路径以及 `CLAUDE.md` 原有 `46 additions / 0 deletions`。
- 本门禁未 push、未创建 PR、未 merge、未部署，也未运行 SSH、数据库、Superset、Provider、通知、Docker、Nginx、systemd 或生产写入。

### 选项 1：本地 main 收口结果（2026-08-04）

- 用户选择三选一中的选项 1“Merge back to main locally”。复核发现候选从始至终已直接位于普通主工作树的 `main@8292de1d1c88cbb8b96f5a817d2331945c16fbe8`，不存在可再合并的独立 feature branch，因此不制造空 merge commit。
- 当日重新执行 `git fetch --prune origin` 成功；`origin/main` 仍为 `0f01e191a9341068c1a075d43d00456fa0f7cafd`，当前仍为 `0 behind / 135 ahead`、merge-base 为同一远端 SHA，无 open PR、无远端 ref 指向本地 HEAD。
- 在仓库外临时 detached worktree 对当前已集成提交树重新运行全量 pytest：`1959 passed in 24.92s`。
- 在主工作树执行 `git merge --ff-only origin/main` 返回 `Already up to date`。前后 HEAD 均为 `8292de1`，tracked diff SHA-256 均为 `dc3eedec...abc8b1`，untracked 清单 SHA-256 均为 `711da05c...8ae58a`；暂存区保持 0，工作区保持 `10 tracked dirty / 1,768 untracked`。
- 本次选项 1 是经验证的本地 no-op 收口：没有新增 commit、没有删除分支、没有改写历史、没有覆盖或隐藏用户工作区。
- 仍未 push、未创建 PR、未 merge 远端、未部署，也未运行 SSH、数据库、Superset、Provider、通知、Docker、Nginx、systemd 或生产写入。

## 身份激活门禁明确未发生

- 未删除共享 RSA 或 paper2skills Ed25519 授权。
- 身份激活门禁当时未修改 ai_nlp_voc 的任何 tracked 代码、文档或现有 staging；后续本地硬化改动见上一节。
- 未调用业务 API、数据库、模型供应商或通知通道。
- 未执行 Docker up/down/restart/prune，未修改 Nginx 或 systemd。
- 未读取、输出或写入任何私钥正文。
