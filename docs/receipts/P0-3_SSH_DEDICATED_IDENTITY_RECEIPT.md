# P0-3 paper2skills 专属 SSH 身份激活回执

执行日期：2026-08-02  
生产变更时间：2026-08-02 15:11:22 CST  
目标：`ubuntu@101.34.52.232`  
证据等级：`L4-authorized-live`

## 授权与范围

用户已明确授权执行下一凭据门禁。本次范围仅包含：

1. 在仓库外生成 paper2skills 专属 Ed25519 密钥对。
2. 备份远端 `authorized_keys`。
3. 原子追加新公钥，保留原共享 RSA 条目。
4. 使用新旧身份分别复验，并将本机默认 SSH 别名切换到新身份。

本次授权不包含删除共享 RSA、站点部署、Docker 操作、Nginx reload、systemd restart 或其他供应商凭据吊销。

## 新身份

| 项目 | 值 |
|---|---|
| 私钥路径 | `/Users/pray/.ssh/paper2skills-production-ed25519` |
| 公钥路径 | `/Users/pray/.ssh/paper2skills-production-ed25519.pub` |
| 类型 | Ed25519 |
| 指纹 | `SHA256:aLSjV9WDgQ0jYhWpwYWn6UYuqWHySHMWWaAZ/I8Bqkg` |
| 私钥权限 | `600` |
| 公钥权限 | `644` |
| 远端限制 | `restrict` |
| 本机默认别名 | `tencent-lighthouse` |

私钥无口令，用于现有无交互部署链。风险缓解条件为：仓库外保存、权限 `600`、项目专属、远端 `restrict` 选项以及严格主机指纹校验。

## 远端变更证据

### 变更前

- `authorized_keys` 权限：`600`。
- 授权条目：1。
- 文件 SHA-256：`559d35c8baf9fee37b5fc1d33c905f3203a2be99798d7ab9118612637b55a6f1`。
- 唯一指纹：`SHA256:bSL6VD1I1Off2vGwmUZd+D2OAfnMi705tBD1nkLSOsY` (RSA)。

### 回滚备份

- 路径：`/home/ubuntu/.ssh/authorized_keys.pre-paper2skills-20260802T071122Z.bak`。
- 权限：`600`。
- 所有者：`ubuntu:ubuntu`。
- SHA-256：`559d35c8baf9fee37b5fc1d33c905f3203a2be99798d7ab9118612637b55a6f1`，与变更前完全一致。

### 变更后

- `authorized_keys` 权限：`600`。
- 授权条目：2。
- 文件 SHA-256：`c0f89a9edf216f85e850e094bd9daceeccb47a3b52131c4ba9dcf2fb4f578aad`。
- 共享 RSA 指纹出现 1 次。
- 专属 Ed25519 指纹出现 1 次。
- 新条目解析为 `restrict ssh-ed25519`。

## 验收证据

- 新 Ed25519 通过 `BatchMode=yes`、`IdentitiesOnly=yes`、`StrictHostKeyChecking=yes` 登录。
- 新身份远端会话返回 `ubuntu@VM-0-16-ubuntu`。
- 新身份可执行只读命令，观察到 `p2s-service=active`。
- 新身份 SFTP 批处理认证通过，可读取 `/opt/paper2skills/html/build-report.json` 元数据。
- 旧 RSA bootstrap 在追加后仍可建立独立会话。
- `ssh -G tencent-lighthouse` 显示默认 `IdentityFile` 已切换为新 Ed25519，别名登录通过。
- 变更后 `ai_video_nginx=running/healthy`，`p2s-service=active`。

## 回滚条件

若新身份在删除旧 RSA 之前出现异常：

1. 用 `/Users/pray/.ssh/paper2skills-production.pem` 登录。
2. 核对备份哈希后，用上述备份恢复 `authorized_keys`。
3. 将本机 `tencent-lighthouse` 的 `IdentityFile` 切回 bootstrap 路径。
4. 再次从独立会话验证，不得根据文件存在就声称回滚成功。

## 下一独立门禁

`ai_nlp_voc` 专属 Ed25519 已在后续授权门禁中激活并独立验证。但进一步指纹扫描发现，共享 RSA 在本机多个项目中共有 25 份字节相同副本。副本存在不证明活跃使用，但在完成全局消费者审计和分批身份迁移前，不能安全删除远端共享 RSA。删除仍需新的生产授权。

后续 ai_nlp_voc 身份证据见 `P0-3_AI_NLP_VOC_SSH_DEDICATED_IDENTITY_RECEIPT.md`。

## 本次明确未发生

- 未删除、改写或失效化原 RSA 授权。
- 未部署站点、修改静态文件或修改 Nginx 配置。
- 未 reload/restart Nginx，未重启 `p2s-service`。
- 未执行 Docker up/down/restart/prune 或修改任何 Docker 状态。
- 未读取或输出私钥、公钥正文、`skills-secret-headers.conf` 或容器环境变量。
