# P0-3 凭据治理执行回执

日期：2026-08-02  
范围：`/Users/pray/project/paper_to_skills`、本次 Codex 审计产物，以及目标服务器 SSH 只读前置检查与已授权的专属身份激活。  
结论：**本地泄露面已清理；paper2skills 专属 Ed25519 身份已安装、独立验证并成为本机默认身份。共享 RSA 仍作为跨项目回滚身份；飞书与模型 API 供应商吊销回执仍未完成。**

## 已完成的本地动作

- 从 `AGENTS.md`、`darwin_evolve.py`、`darwin_evolve_v3.py` 删除硬编码凭据值。
- Darwin v2/v3 仅从 `CLIPROXY_API_KEY` 或 `DEEPSEEK_API_KEY` 读取密钥；缺失时退出码为 2，并拒绝远端模型调用。
- `build_playbook.py::write_file()` 增加统一的静态产物秘密脱敏门禁，覆盖 webhook、API key 和私钥块。
- 所有绕过 `write_file()` 的直接生成写入已改回统一写入路径。
- 新增 `scrub_generated_secrets.py`，用于清理旧版本生成的静态文本产物，且不打印秘密值。
- 已清理 6 个 `playbook/` 文件及 1 个旧 Graphify 审计源码快照中的凭据形态内容。
- 新增 `.gitignore` 与 `.env.example`，默认排除环境文件和私钥格式。
- 部署说明改为 `P2S_SSH_KEY` 指向仓库外绝对路径，并启用 `IdentitiesOnly=yes` 与 `StrictHostKeyChecking=yes`。
- 本轮替换的 `AGENTS.md` 一度重新带入巡检 secret 明文与模型 key 前缀示例；已改为 `P2S_INSPECT_SECRET` / `DEEPSEEK_API_KEY` 服务端环境注入说明并复扫。
- 复扫发现 `paper2skills-services/daily_inspect.sh` 服务镜像脚本仍包含同一巡检 secret；已改为 `P2S_INSPECT_SECRET` 缺失时 fail closed，并通过 JSON 序列化构造请求体。本次未运行真实巡检请求。

## 私钥处置

- 原路径：`/Users/pray/project/paper_to_skills/ai_video.pem`
- 当前路径：`/Users/pray/.ssh/quarantine/paper2skills/ai_video-retired-20260802-EhZlsc69.pem`
- 当前权限：`600`
- 公钥指纹：`SHA256:EhZlsc69fO1DSxVcHTFHk3eWh47Uzg4rhIuTy1yqlk8`
- 只读认证结果：目标服务器返回 `Permission denied (publickey,password)`。
- `~/.ssh/config` 中指向该旧钥匙的 `IdentityFile` 已停用；完全相同的配置副本已删除，隔离副本仍可恢复。

上述结论是首次前置检查的历史状态。随后用户明确授权了专属身份门禁，已建立可回滚的双钥链。隔离的旧 `ai_video.pem` 仍不得视为有效部署凭据。

### 当前可用 SSH 身份

- 用户提供的实际文件名为 `DDDD.pem`（四个 D）。
- 已验证为 2048-bit RSA 私钥，公钥指纹 `SHA256:bSL6VD1I1Off2vGwmUZd+D2OAfnMi705tBD1nkLSOsY`。
- 使用 `StrictHostKeyChecking=yes` 与 `IdentitiesOnly=yes` 登录 `ubuntu@101.34.52.232` 成功。
- 已从项目根目录移到 `/Users/pray/.ssh/paper2skills-production.pem`，权限 `600`，新路径复验成功。
- 该 RSA 现仅作为 bootstrap/回滚身份；`tencent-lighthouse` 已不再默认使用它。
- `/Users/pray/project/ai_nlp_voc/DDDD.pem` 原与该共享 RSA 字节完全相同。在后续已授权门禁中，它已移到 `/Users/pray/.ssh/quarantine/ai_nlp_voc/DDDD-shared-bootstrap-20260802.pem`，权限 `600`。

### paper2skills 专属 SSH 身份

- 私钥：`/Users/pray/.ssh/paper2skills-production-ed25519`，权限 `600`。
- 公钥指纹：`SHA256:aLSjV9WDgQ0jYhWpwYWn6UYuqWHySHMWWaAZ/I8Bqkg` (Ed25519)。
- 远端条目带 `restrict` 选项，在 `authorized_keys` 中恰好出现 1 次。
- 新 SSH 会话、只读 SFTP 批处理与本机别名登录均通过。
- `tencent-lighthouse` 已切换为该专属身份。
- 远端变更和回滚证据见 `P0-3_SSH_DEDICATED_IDENTITY_RECEIPT.md`。

### ai_nlp_voc 专属 SSH 身份

- 私钥：`/Users/pray/.ssh/ai-nlp-voc-production-ed25519`，权限 `600`。
- 公钥指纹：`SHA256:Bqwk2pEd7ZlzmFlXZRh6WrN727BQi2H9Bvuy8EGCmgc` (Ed25519)。
- 远端条目带 `restrict`，新 SSH、只读 SFTP 和本机 `ai-nlp-voc-production` 别名均验证通过。
- 完整证据见 `P0-3_AI_NLP_VOC_SSH_DEDICATED_IDENTITY_RECEIPT.md`。

### 共享 RSA 全局暴露面

- 指纹扫描在 `/Users/pray/.ssh` 与 `/Users/pray/project` 范围内发现 25 份与共享 RSA 字节相同的私钥文件。
- 副本存在只证明暴露半径，不证明每个项目仍在活跃使用。
- 在全局消费者审计和分批身份迁移前，不能安全删除远端共享 RSA。

进一步盘点发现以下三个其他项目路径保存着字节完全相同的旧钥匙：

- `/Users/pray/.ssh/data_scrapy_ai_video.pem`
- `/Users/pray/.ssh/promptforge_ai_video.pem`
- `/Users/pray/.ssh/ai_nlp_voc/ai_video.pem`

这些副本权限均为 `600`，但属于跨项目共享凭据范围。本次未删除它们；需要先确认各项目的新身份与回滚路径，再统一退役。

## 外部吊销标识

以下仅保留不可逆摘要，不保留真实值：

| 类型 | 指纹/识别信息 | 当前状态 |
|---|---|---|
| 飞书 webhook | `sha256_16=403181560675c14e` | 本地已移除；等待飞书管理端吊销并创建新地址 |
| 静态输出中的 API key | `sha256_16=bafdf1f9c0614d2a` | 本地已清除；等待模型 API 提供方吊销 |
| 旧 SSH RSA key | `SHA256:EhZlsc69fO1DSxVcHTFHk3eWh47Uzg4rhIuTy1yqlk8` | 本地已隔离且认证失败；等待服务器管理面确认授权记录 |
| 共享 SSH RSA bootstrap | `SHA256:bSL6VD1I1Off2vGwmUZd+D2OAfnMi705tBD1nkLSOsY` | 仍可登录；本机已发现 25 份跨项目副本，等待全局消费者审计 |
| paper2skills 专属 SSH | `SHA256:aLSjV9WDgQ0jYhWpwYWn6UYuqWHySHMWWaAZ/I8Bqkg` | 已授权写入、独立验证并设为本机默认身份 |
| ai_nlp_voc 专属 SSH | `SHA256:Bqwk2pEd7ZlzmFlXZRh6WrN727BQi2H9Bvuy8EGCmgc` | 已授权写入、独立验证并配置独立别名 |

对两个 Darwin 历史密钥，安全策略是吊销该项目下所有可能关联的旧 key，而不是只依赖当前可见的一条指纹。

## 验证证据

- Python 语法检查：通过；`build_playbook.py` 仍有本次改动前已存在的字符串转义 `SyntaxWarning`。
- Darwin v2/v3 缺密钥 fail-closed：通过，退出码均为 2。
- 静态脱敏单元检查：通过；风险事件文本 `risk-*` 不会被误判为 API key。
- `playbook/` 二次清理：`changed_files=0`。
- 当前项目明文秘密扫描：通过。
- 不可解码 Skill 文件的原始字节秘密模式扫描：通过；这不等同于内容语义可恢复。
- 本次审计产物明文秘密扫描：通过。
- 私钥文件扫描：项目内只剩 venv 的公共 CA 证书，不再存在项目部署私钥。
- 公网匿名检查：`agents.html`、`playbook-data.js`、`playbook-data.json` 均跳转统一登录页，匿名响应未观察到秘密模式；这不能证明登录后的生产静态文件已清理。
- 生产运行拓扑已通过只读 SSH 盘点：paper2skills 静态目录只读挂载到共享 `lighthouse/ai_video_nginx`，API 为宿主机 `p2s-service.service`。详见 `PRODUCTION_RUNTIME_TOPOLOGY.md`。
- 专属 SSH 激活：`L4-authorized-live`；变更前备份哈希、变更后指纹计数、新旧独立会话和 SFTP 均已取证。
- 生产 `/opt/paper2skills/service/daily_inspect.sh` 只读复查：已知旧巡检 secret 字面量不存在，文件权限 `700`，crontab 中恰有 1 条对应任务；本次未执行巡检请求。

## 仍需外部权限完成

1. 在飞书机器人管理端删除旧 webhook，创建新 webhook，并只注入服务器端环境。
2. 在 Cliproxy/DeepSeek 管理端吊销所有曾用于本项目的旧 key，创建最小权限新 key。
3. paper2skills 与 `ai_nlp_voc` 专属身份均已激活。但共享 RSA 在多项目中共有 25 份本地副本；需完成全局消费者审计和分批迁移，再申请新的生产授权删除共享指纹。
4. 为 `data_scrapy`、`promptforge`、`ai_nlp_voc` 分配独立身份后，删除三份共享旧钥匙副本。
5. 对服务器环境、systemd 配置、shell 历史、部署压缩包和提供方审计日志执行同类扫描。

## 明确未发生

- 未向飞书发送消息。
- 未调用模型提供方 API。
- 未部署网站、未重载服务、未修改生产文件。
- 已在两次分别授权的门禁中，向服务器 `authorized_keys` 累计追加 paper2skills 与 ai_nlp_voc 两条专属 Ed25519 公钥；未删除或改写原 RSA 条目。
- 除 `authorized_keys` 及两份分门禁回滚备份外，未改动其他服务器文件。
- 未修改或重启任何 Docker 容器，未 reload Nginx，未重启 `p2s-service`。
- 未删除或改写其他项目的三个共享钥匙副本。
- 未声称旧凭据已经在外部系统吊销。
