# paper2skills

> 将顶刊学术论文转化为可落地的母婴跨境电商 AI 决策基础设施

**Live Playbook**: https://skill.sagegogo.com

> 唯一发布目标（2026-12-08 用户裁定）。旧域名 https://skills.lute-tlz-dddd.top 已退役、不再发布，仅保留可读。

---

## 产品概览

> 数字为 2026-12-11 本地 `make build` 实测（`playbook/build-report.json`，`generated_at=2026-12-11T13:24:39`）。

| 指标 | 数值 |
|------|------|
| Skill 卡片 / 页面 | **1,660 个**（25 个领域） |
| 知识图谱 | **11,879 条**站点口径边（运行时口径 8,123，两个数不可互换） |
| AI Agent | **26 个结构化只读定义**（`/agents.html`；无在线执行入口，见下） |
| Playbook 场景手册 | **37 个**（`config/playbooks_data.py` 的 `TOB_PLAYBOOKS`） |
| 业务工作流 | **32 个**（`paper2skills-skills/paper-workflow/definitions/*.yaml` 实测计数） |
| ps_override 覆盖 | **1,643 条**（实测：原始 `^Skill-` 键行数 = YAML 解析键数，零重复、零悬挂） |

**本站不再提供商务面**（2026-12-11 起）：`pricing.html`、`privacy.html`、`settings.html`、
`capabilities.html`、`diagnostic.html`、`ai-roadmap.html`、`maturity-report.html`、`agent-report.html`
已随商务层删除，**下列文档不再链接它们**。产品形态回归「自己用得顺手的知识工作台」：
`index.html`（工作台）+ `skills/`（1,660 页）+ `domains/` + `business/` + `roles/` + `value-stream/` +
`graph/` + `playbooks/` + `workflows/` + `topics/` + `solutions/` + `experts/` + `agents.html` + `chat.html`。

---

## 快速开始

```bash
# 构建静态网站（等价于 make build）
python3 paper2skills-skills/playbook-generator/scripts/build_playbook.py \
  --root . --vault paper2skills-vault --out playbook

# 本地起后端（仅需 0 个密钥即可启动）
cd paper2skills-services
pip install -r requirements.txt
uvicorn app:app --host 127.0.0.1 --port 8765
curl -sS http://127.0.0.1:8765/healthz
curl -sS http://127.0.0.1:8765/api/capabilities

# 一键 build + lint + deploy
# 机器相关取值（私钥、解释器）写 Makefile.local —— 已 gitignore，Makefile 首行 -include
make check                                    # build + 设计 token + 内链 + 三套合同测试
make live-gate                                # 只校验发布授权与溯源，不做任何动作
make deploy P2S_LIVE_GATE=DEPLOY-AUTHORIZED
```

---

## 当前接入方式

| 方式 | 当前能力 | 明确边界 |
|------|---------|---------|
| **公开知识站** | 1,660 个 Skill 页、37 个 Playbook、知识图谱、业务价值流与 `/chat.html` 本地图谱检索路由 | 纯静态；不含在线 Agent 分析、付款、开通或账号体系 |
| **MAS 工作流接口** | `/api/mas/*` 五条路由已在代码里实现 | 真值 `mas_execution=unavailable` → 一律 **503 失败关闭**，且需服务器挂载 `MAS_ROOT`；**不得表述为在线可用** |

能力状态以 `GET /api/capabilities` 为唯一真值源（页面侧对应 `assets/capabilities.json` +
`assets/capability-gate.js`；原独立页 `capabilities.html` 已删）。

---

## API

```bash
# 查询当前角色与能力真值（执行入口必须先以此为准）
curl "https://skill.sagegogo.com/api/capabilities"

# 健康探针
curl "https://skill.sagegogo.com/healthz"
```

以上两条是当前**唯一存活**的公网只读接口。原先示例里的
`/api/v1/skills/search`、`/api/feishu-data/schema`、`/api/feishu-data` 已于 2026-12-11 随商务层删除，
不再给出可照做的调用方式（Bearer Key 体系同批下线）。

能力是否允许执行以 `GET /api/capabilities` 为准：`/api/chat`、`/api/agent` 路由已不存在；
`/api/mas/*` 存在但失败关闭。26 个 Agent 仅作为结构化能力目录，不得从历史脚本或路线图推断为在线可用。

> ✅ **线上已与仓库一致**（2026-12-11 21:11 发布，不可变标签 `d8be2d0826d8`）。HTTPS 回读实测：
> `build-report.json` = `1660 页 / 25 域 / 11879 边 / built=2026-12-11T21:11:10`，
> `provenance.commit=d8be2d0826d8…` / `branch=fix/merge-readiness` / `dirty=false`，与本地构建三元组全等。
> 商务面已真下线：8 个商务页与 3 个孤儿资产（`assets/risk-events.json`、`risk-events.js`、`seed_reports.json`）
> 首跳全 **404**；`/api/agent`、`/api/reports`、`/api/diagnosis`、`/auth/login` 全 **404**
> （发布前分别是 200 与 405/422/405——405/422 只证明路由存在，不能当「已下线」读）。
>
> ⚠ **别把「发布成功」当「已删面消失」**：第一次发布（`a50f20a0f51c`）退出码 0、首跳全 200、
> 反向断言 404，但 11 个已删文件因服务端 `playbook/` 目录残留被 `COPY` 进新镜像而仍 200。
> 根因是 `tar -xzf` 覆盖式解包只写不删。现 `deploy/release_workbench.sh` 的 extract 按包内清单剪枝，
> Makefile 第 4 步再用回传的 `PLAYBOOK_COUNT` 与本地计数做硬门禁（不等即禁止构建镜像）。
> 发布后验收必须显式 `curl` 被删路径取 `%{http_code}`，正向首跳与随机未知路径都拦不住这类残留。

---

## 目录结构

```
paper_to_skills/
├── paper2skills-skills/         # AI 工作流（4步流水线）
│   └── playbook-generator/      # 全站构建 build_playbook.py + builders/
├── paper2skills-vault/          # 知识库（实测 1,660 张顶层 Skill 卡，25 域）
├── paper2skills-code/           # Python 代码模板（实测 31 个目录；已降为可选导出，卡片 ③ 为唯一代码真值）
├── paper2skills-services/       # FastAPI 后端（现只剩能力真值 + MAS 执行；商务接口已 2026-12-11 删除）
├── mas/                         # MAS 多智能体（LangGraph，实测 MAS.available_workflows() = 9 条）
├── docs/
│   ├── ops/                     # 运维 SOP 与生产拓扑（飞书接入指南已随商务层删除）
│   ├── design/                  # Smartisan 设计系统文档（与根目录 DESIGN.md 的 Lapis 色阶配套）
│   └── strategy/                # 价值网络重映射 + 组织图谱提案 + 商业对抗审计（历史留档）
├── logs/                        # 会话摘要（session-summary-*.md）
└── playbook/                    # Build 输出（gitignore，勿手动修改——改 builders/ 里的函数）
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
