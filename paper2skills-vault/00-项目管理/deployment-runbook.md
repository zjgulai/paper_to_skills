---
name: deployment-runbook
description: paper2skills Playbook 生产部署运维手册。包含服务器信息、发布命令、镜像回滚、nginx结构说明、SSL与首跳验证。当执行生产部署或运维操作时使用。
---

# paper2skills Playbook 部署运维手册

> 最后更新：2026-12-08（**用户裁定：唯一发布目标改为 81.68.192.59 / skill.sagegogo.com**）
> 本文原先描述的 `101.34.52.232` / `skills.lute-tlz-dddd.top` 静态替换链路已退役，
> 保留在文末「已退役链路」一节仅作历史参考，**不得再据其执行部署**。

## 服务器信息（唯一发布目标）

| 项目 | 值 |
|---|---|
| 服务器 IP | 81.68.192.59 |
| 用户名 | root |
| SSH 密钥 | `P2S_SSH_KEY` 指向**仓库外**的已授权私钥绝对路径，权限 `600`（不入库、不打印内容） |
| 域名 | skill.sagegogo.com |
| Compose 项目 | `paper2skills-workbench` |
| 工作目录 | /opt/paper2skills-workbench |
| 回滚备份目录 | /opt/paper2skills-workbench-backups |
| 站内文件位置 | **镜像内**（`deploy/Dockerfile.web` 把 `playbook/` COPY 进去），不是 bind mount |

## 快速连接

```bash
: "${P2S_SSH_KEY:?请设置仓库外的 SSH 私钥绝对路径}"
ssh -i "$P2S_SSH_KEY" \
  -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new \
  root@81.68.192.59
```

## 架构概述

```
宿主 nginx（server block 副本在仓库 deploy/skill.sagegogo.com.conf / .http.conf）
  ├── 80  → ACME 挑战 + 跳转 HTTPS
  └── 443 → ssl_certificate /etc/letsencrypt/live/skill.sagegogo.com/
             proxy_pass http://127.0.0.1:8092
                   │
p2s-web（镜像 paper2skills-web:$P2S_TAG，ports 127.0.0.1:8092:8080，read_only + tmpfs）
  ├── /            → 站点（playbook 在镜像里）
  ├── /api/ /auth/ → proxy_pass http://p2s-api:8765
  └── /healthz     → ok
p2s-api（镜像 paper2skills-api:$P2S_TAG，**不对外发布端口**，只在 p2s-net 内）
  └── 卷 ../data:/data/paper2skills（reports.db 在这，不随发布覆盖）
```

### 发布红线

- **回滚点是镜像标签，不是目录备份**：`make deploy` 第 3 步给**在跑容器实际使用的镜像**打
  `pre-<STAMP>`，并实测 `docker run --rm --entrypoint cat … /usr/share/nginx/html/build-report.json`
  能读出旧 build-report 才算建好回滚点；读不出就拒绝部署。
- 不得运行 `docker system prune` / `docker volume prune` / 全局批量操作；只允许
  `docker compose -f deploy/compose.yml` 范围内的定向 `up`。
- `../data`（含 `reports.db`）不在发布包内，**任何发布动作都不得清空或覆盖它**。
- macOS 打包必须 `COPYFILE_DISABLE=1`：默认 `tar` 会把扩展属性打成 `._*` AppleDouble 文件一起烘进镜像。
  `make deploy` 已写死该开关并**断言包内 `._` 条目 = 0**，所以不要绕过它手工打包。
- 本链路 `deploy/nginx.conf` 的兜底是 `location / { try_files $uri $uri/ =404; }`：
  **未知路径首跳 404，不是退役链路那种鉴权 302→登录页**。别把一台的期望套到另一台。

## 标准发布流程

```bash
cd /path/to/paper_to_skills

# 0. 门禁（改过 config/ 或 P1 资产必跑；不在 make deploy 里，必须手工先跑）
python3 paper2skills-skills/playbook-generator/scripts/validate_taxonomy_assets.py
python3 paper2skills-skills/playbook-generator/scripts/validate_taxonomy_assets.py --self-test
python3 paper2skills-skills/playbook-generator/scripts/build_taxonomy_baseline.py

# 1. 只校验发布授权，不做任何动作（先确认门禁本身通得过，再决定要不要烧一次部署）
make live-gate P2S_SSH_KEY=<仓库外私钥绝对路径>

# 2. 一条命令发布：live-gate → check（build + lint + 三套合同测试 + app.py 语法）
#    → 打包 → 上传 → 双端 sha 比对 → 建回滚点 → 落代码 → 发布 → 首跳检查
make deploy P2S_SSH_KEY=<仓库外私钥绝对路径> P2S_LIVE_GATE=DEPLOY-AUTHORIZED
```

`P2S_LIVE_GATE=DEPLOY-AUTHORIZED` 是刻意设计的显式写生产开关：缺它即 `exit 1`，
且 `live-gate` 排在依赖链首位，未授权时不会先跑一次全站构建。
发布标签默认取 `git rev-parse --short HEAD`，可用 `P2S_TAG=<标签>` 覆盖。

服务端动作全部走 `deploy/release_workbench.sh`，由 Makefile 以
`ssh "… bash -s" < deploy/release_workbench.sh` 流式执行（四个子命令：`pre-tag` / `extract` / `up` / `status`）。
不在 Makefile 里内联远端 shell：`$(SSH) "… $$(…)"` 的双层引号会让 make 把 `$$` 收成 `$`，
剩下的 `$( )` 与 `$var` 就被**本地** shell 展开——远端拿到的是本地算出来的值。

## 验证上线

```bash
# 首跳状态码必须用不跟随重定向的方式取
for u in /healthz /build-report.json /index.html /skills/index.html /assets/graph-data.json; do
  printf '%s  %s\n' "$(curl -sS -o /dev/null -w '%{http_code}' "https://skill.sagegogo.com$u")" "$u"
done
# 反向断言：未知路径应为 404
curl -sS -o /dev/null -w 'unknown=%{http_code}\n' https://skill.sagegogo.com/nope-does-not-exist.html
# 三元组须与本地 playbook/build-report.json 全等
curl -s https://skill.sagegogo.com/build-report.json | \
  python3 -c "import sys,json;r=json.load(sys.stdin);print(r['skill_pages'],r['domains'],r['edges'],r.get('generated_at'))"
```

**判断是否真发布成功只看三元组 `(skill_pages, edges, generated_at)` 与本地全等**——
`check_internal_links` 与 build-report 都不看 HTTP 层，也测不到 JS 拼出来的链接。
本地 APFS 大小写不敏感，`Skill-Foo-Bar.html` 与 `Skill-Foo-bar.html` 本地看都像存在，
只有线上（Linux 大小写敏感）才暴露坏链 → 链接验证必须走 HTTPS。

## 回滚

```bash
ssh -i "$P2S_SSH_KEY" -o IdentitiesOnly=yes root@81.68.192.59 \
  'cd /opt/paper2skills-workbench && P2S_TAG=pre-<STAMP> \
   docker compose -f deploy/compose.yml up -d --no-build --force-recreate'
# 若本批同时改了 compose.yml / deploy 下的配置，先把 deploy/ 解回来再 up：
#   ssh … 'tar -xzf /opt/paper2skills-workbench-backups/deploy.pre-<STAMP>.tar.gz -C /opt/paper2skills-workbench'
```

`<STAMP>` 是那次部署的 `NOW`（`date +%Y%m%d-%H%M%S`），`make deploy` 最后一行会直接把整条回滚命令打印出来。

## nginx 与 SSL

- 容器内 nginx 配置在仓库 `deploy/nginx.conf`，随镜像发布：**改路由 = 改仓库文件 → 重新 `make deploy`**，
  没有旧链路那种「单文件 bind mount 钉 inode」的坑。
- 宿主 nginx 的 server block 副本在 `deploy/skill.sagegogo.com.conf`（443）与 `.http.conf`（80/ACME）。
  `release_workbench.sh` **只往 `$WORK_DIR` 落文件，从不改 `/etc/nginx`**——
  要让宿主 server block 生效需单独安装并重载，**这一步不在 `make deploy` 的自动化范围里**。
- 证书路径：`/etc/letsencrypt/live/skill.sagegogo.com/`。续签方式本仓库未留证据，
  动手前先在该机执行 `certbot certificates` 确认签发方式，**不要照抄退役链路里的 `--webroot` 命令**。

---

## 已退役链路（tencent-lighthouse / skills.lute-tlz-dddd.top，仅作历史参考）

> 2026-12-08 起不再作为发布目标。站点仍在跑、可读，回滚点与各批部署回执都记录在这台机器上，
> 所以以下信息保留以便追溯「当时为什么这么发」。

| 项目 | 值 |
|---|---|
| 服务器 | `ubuntu@101.34.52.232`（SSH 别名 `tencent-lighthouse`），Ubuntu 22.04 |
| 域名 | skills.lute-tlz-dddd.top |
| 静态目录 | `/opt/paper2skills/html/`，只读 bind mount 进共享的 `ai_video_nginx` |
| 专属路由 | `/opt/ai-video/deploy/lighthouse/skills.conf` |
| API 后端 | 宿主机 systemd `p2s-service.service`（8765），**不在 Docker 内**——与上面那套 `p2s-api` 是两个独立进程 |
| 回滚点 | `html.pre-deploy-YYYYmmdd-HHMM.tar.gz`（目录备份，与镜像标签机制互不通用） |
| 首跳口径 | 鉴权层把部分不存在路径 **302 → `login.html?next=…`**，跟随重定向后变 200，会误判「页面存在」 |

该机的共享容器清单（当时不得污染）：`ai_video_nginx`（80/443，多站点共用）、`ai_video_frontend`、
`ai_video_backend`、`medical_audit_app`。paper2skills 通过 bind mount 挂到 `ai_video_nginx`，不新建容器。
改路由需编辑 `skills.conf` 后 `docker exec ai_video_nginx nginx -t` 再定向 reload；
**单文件 bind mount 钉的是 inode**，任何改名式写入（`os.replace` / `mv` / vim 默认保存 / rsync 不带 `--inplace`）
会让容器继续读旧 inode，症状是「宿主 grep 看得到新配置、`nginx -t` 绿、reload 成功而线上行为一字不变」。
