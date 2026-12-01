# paper2skills

> 将顶刊学术论文转化为可落地的母婴跨境电商 AI 决策基础设施

**Live Playbook**: https://skills.lute-tlz-dddd.top

---

## 产品概览

| 指标 | 数值 |
|------|------|
| Skill 卡片 | **1358 个**（25 个领域） |
| AI Agent | **26 个结构化定义**（公开 `/api/agent` 在线分析契约仍待完成） |
| 知识图谱 | **10,406 条**有效边 |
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

# 一键 build + lint + deploy（需设置 P2S_SSH_KEY）
P2S_SSH_KEY=~/.ssh/your-key make deploy
```

---

## 当前接入方式

| 方式 | 当前能力 | 明确边界 |
|------|---------|---------|
| **公开体验** | 1358 个 Skill、37 个 Playbook、知识图谱与证据型诊断预览 | 不包含已验收的在线 Agent 分析、自助付款或自动开通 |
| **企业诊断试点** | 范围评审后接入获授权的数据，约定报告、复核人与验收方法 | 不是固定套餐；价格、周期、SLA、配额和部署方式以书面方案为准 |

当前边界：https://skills.lute-tlz-dddd.top/pricing.html  
隐私与数据说明：https://skills.lute-tlz-dddd.top/privacy.html  
飞书数据接入配置：https://skills.lute-tlz-dddd.top/settings.html  
飞书接入完整指南：[docs/ops/feishu-data-integration-guide.md](docs/ops/feishu-data-integration-guide.md)

---

## API

```bash
# 查询当前角色与能力状态（执行入口必须先以此为准）
curl "https://skills.lute-tlz-dddd.top/api/capabilities"

# 搜索 Skill（候选接口，需 Bearer API Key）
curl -H "Authorization: Bearer p2s_xxxx" \
  "https://skills.lute-tlz-dddd.top/api/v1/skills/search?q=uplift&limit=10"

# 查看 Agent 字段模板（公开，无需鉴权）
curl "https://skills.lute-tlz-dddd.top/api/feishu-data/schema?agent_id=agent-pnl-analyzer"

# 拉取获授权的飞书多维表格字段（候选接口，需 Bearer API Key）
curl -H "Authorization: Bearer p2s_xxxx" \
  "https://skills.lute-tlz-dddd.top/api/feishu-data?app_token=xxx&table_id=xxx&agent_id=agent-pnl-analyzer"

```

能力是否允许执行以 `GET /api/capabilities` 和生成页 `/capabilities.html` 为准。当前 `/api/chat`、`/api/agent` 与 `/api/mas/*` 均失败关闭；26 个 Agent 仅作为结构化能力目录，不得从历史脚本或路线图推断为在线可用。

---

## 目录结构

```
paper_to_skills/
├── paper2skills-skills/         # AI 工作流（4步流水线）
│   └── playbook-generator/      # 全站构建 build_playbook.py
├── paper2skills-vault/          # 知识库（1358 Skill，25 域）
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
# 完整校验（build + lint + app.py 语法检查）
make check

# 一键部署到生产服务器
P2S_SSH_KEY=~/.ssh/paper2skills-production-ed25519 make deploy

# 验证上线
curl -s https://skills.lute-tlz-dddd.top/build-report.json | \
  python3 -c "import sys,json;r=json.load(sys.stdin);print(f'✅ {r[\"skill_pages\"]} Skills / {r[\"edges\"]} Edges')"
```

---

## License

MIT
