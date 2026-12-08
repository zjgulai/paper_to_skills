# paper2skills

> 将顶刊学术论文转化为可落地的母婴跨境电商 AI 决策基础设施

**Live Playbook**: https://skill.sagegogo.com

> 唯一发布目标（2026-12-08 用户裁定）。旧域名 https://skills.lute-tlz-dddd.top 已退役、不再发布，仅保留可读。

---

## 产品概览

| 指标 | 数值 |
|------|------|
| Skill 卡片 | **1357 个**（25 个领域） |
| AI Agent | **26 个结构化定义**（公开 `/api/agent` 在线分析契约仍待完成） |
| 知识图谱 | **10,427 条**有效边 |
| Playbook 场景手册 | **37 个** |
| 业务工作流 | **27 个** |
| ps_override 覆盖 | **1326 条**（当前全量构建仍有 14 条 `dup_ps` 警告待治理） |

---

## 快速开始

```bash
# 构建静态网站
python3 paper2skills-skills/playbook-generator/scripts/build_playbook.py \
  --root . --vault paper2skills-vault --out playbook

# 本地服务后端
cd paper2skills-services
export DEEPSEEK_API_KEY="sk-xxx"
export P2S_FEISHU_APP_ID="cli_xxx"          # 飞书自建应用 ID
export P2S_FEISHU_APP_SECRET="xxx"          # 飞书自建应用 Secret
export FEISHU_WEBHOOK_URL="https://open.feishu.cn/open-apis/bot/v2/hook/xxx"
uvicorn app:app --host 0.0.0.0 --port 8765

# 一键 build + lint + deploy
# 机器相关取值（私钥、解释器）写 Makefile.local —— 已 gitignore，Makefile 首行 -include
make live-gate                                   # 只校验发布授权与溯源，不做任何动作
make deploy P2S_LIVE_GATE=DEPLOY-AUTHORIZED
```

---

## 当前接入方式

| 方式 | 当前能力 | 明确边界 |
|------|---------|---------|
| **公开体验** | 1357 个 Skill、37 个 Playbook、知识图谱与证据型诊断预览 | 不包含已验收的在线 Agent 分析、自助付款或自动开通 |
| **企业诊断试点** | 范围评审后接入获授权的数据，约定报告、复核人与验收方法 | 不是固定套餐；价格、周期、SLA、配额和部署方式以书面方案为准 |

当前边界：https://skill.sagegogo.com/pricing.html  
隐私与数据说明：https://skill.sagegogo.com/privacy.html  
飞书数据接入配置：https://skill.sagegogo.com/settings.html  
能力状态：https://skill.sagegogo.com/capabilities.html  
飞书接入完整指南：[docs/ops/feishu-data-integration-guide.md](docs/ops/feishu-data-integration-guide.md)

---

## API

```bash
# 查询当前角色与能力状态（执行入口必须先以此为准）
curl "https://skill.sagegogo.com/api/capabilities"

# 搜索 Skill（候选接口，需 Bearer API Key）
curl -H "Authorization: Bearer p2s_xxxx" \
  "https://skill.sagegogo.com/api/v1/skills/search?q=uplift&limit=10"

# 查看 Agent 字段模板（公开，无需鉴权）
curl "https://skill.sagegogo.com/api/feishu-data/schema?agent_id=agent-pnl-analyzer"

# 拉取获授权的飞书多维表格字段（候选接口，需 Bearer API Key）
curl -H "Authorization: Bearer p2s_xxxx" \
  "https://skill.sagegogo.com/api/feishu-data?app_token=xxx&table_id=xxx&agent_id=agent-pnl-analyzer"

```

能力是否允许执行以 `GET /api/capabilities` 和生成页 `/capabilities.html` 为准。当前 `/api/chat`、`/api/agent` 与 `/api/mas/*` 均失败关闭；26 个 Agent 仅作为结构化能力目录，不得从历史脚本或路线图推断为在线可用。

---

## 目录结构

```
paper_to_skills/
├── paper2skills-skills/         # AI 工作流（4步流水线）
│   └── playbook-generator/      # 全站构建 build_playbook.py
├── paper2skills-vault/          # 知识库（1357 Skill，25 域）
├── paper2skills-code/           # Python 代码模板（24 英文目录）
├── paper2skills-services/       # FastAPI 后端（诊断、隐私、飞书与工作流候选接口）
├── mas/                         # MAS 多智能体（LangGraph，5 工作流）
├── docs/
│   ├── ops/                     # 运维 SOP（含飞书接入指南）
│   ├── design/                  # Smartisan 设计系统文档
│   └── strategy/                # 商业化审计 + 项目规划
├── logs/                        # 会话摘要（session-summary-*.md）
└── playbook/                    # Build 输出（勿手动修改）
```

---

## Build & Deploy

```bash
# 完整校验（build + lint + 三套合同测试 + app.py 语法检查）
# 解释器取自 Makefile.local 的 PYTHON（默认 python3 无 pytest，本机 contract 测试必红）
make check

# 发布前先确认门禁本身通得过（不烧一次全站构建；实测未授权时 make 退出码 2）
make live-gate

# 一键部署到唯一生产目标 81.68.192.59 / skill.sagegogo.com
# 发布标签默认 = 当前 commit 短哈希；工作树脏会追加 -dirty 并拒绝发布（确认后才 P2S_ALLOW_DIRTY=1）
make deploy P2S_LIVE_GATE=DEPLOY-AUTHORIZED

# 验证上线（回读三元组须与本地 build-report 全等；未知路径首跳应为 404，不是旧链路的 302→登录页）
curl -s https://skill.sagegogo.com/build-report.json | \
  python3 -c "import sys,json;r=json.load(sys.stdin);print(f'✅ {r[\"skill_pages\"]} Skills / {r[\"edges\"]} Edges / built={r[\"generated_at\"]}')"
```

回滚方式是**镜像标签**（不是 html 目录备份）：`make deploy` 最后一行会打印本次的
`P2S_TAG=pre-<STAMP> docker compose -f deploy/compose.yml up -d --no-build --force-recreate`。
`Makefile.local` 只要两行（`PYTHON` 指向本仓库 `.venv/bin/python`、`P2S_SSH_KEY` 指向**仓库外**私钥的绝对路径，
`live-gate` 会拒收仓库内的私钥路径）；命令行 `make deploy VAR=...` 优先级更高，可临时覆盖。
详见 `paper2skills-vault/00-项目管理/deployment-runbook.md` 与 AGENTS.md「Build & Deploy SOP」。

---

## License

MIT
