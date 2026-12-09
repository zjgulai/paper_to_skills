---
name: feishu-data-integration-guide
description: paper2skills 飞书多维表格数据接入设计说明。描述飞书自建应用创建、服务端凭证、多维表格授权及 Agent 前端配置的完整链路。**注意**：按 `paper2skills-services/capabilities.json`，`feishu_data_read` 为 `pilot_only`、`agent_analysis` 与 `feishu_automation` 为 `unavailable`，且当前 `deploy/compose.yml` 未注入飞书凭证，故本文是可核对的接线设计，不是已开通的自助流程。
---

# 飞书多维表格接入指南

> **适用**：paper2skills Team 方案用户  
> **目标（设计态）**：让 P&L 透视镜、供应链哨兵等 5 个核心 Agent 读取你的飞书多维表格真实数据，输出标记 `[✅ 真实数据]`  
> **当前状态**：链路未开通（见下方真值表），逐步执行会停在第二步与第五步

> ⚠ **按当前能力真值表，本文档描述的是「设计意图」，不是可直接照做的已开通流程。**
> 唯一真值源是 `paper2skills-services/capabilities.json`（`updated_at: 2026-08-13`），本次核对（2026-12-08）读到的相关条目是：
>
> | 能力 | 状态 | 含义 |
> |---|---|---|
> | `feishu_data_read` | **`pilot_only`** | 需要运营方签发 Bearer Key 与字段白名单，**不是**自助开通 |
> | `agent_analysis` | **`unavailable`** | `POST /api/agent` 失败关闭；下文「第五步：运行分析」**当前走不通** |
> | `feishu_automation` | **`unavailable`** | 「结果自动推送到飞书群」当前不成立 |
> | `feishu_login` | **`unavailable`** | 生产统一按 visitor 失败关闭 |
>
> 更要紧的是：**当前发布链路没有注入飞书凭证**。`deploy/compose.yml` 给 `p2s-api` 只设了
> 5 个变量（`P2S_IDENTITY_MODE` / `P2S_RETENTION_MUTATION_ENABLED` / `P2S_DB_PATH` / `P2S_SKILL_INDEX` / `SITE_URL`），
> **没有 `env_file`，也没有任何 `P2S_FEISHU_*` / `P2S_API_KEY*`**（`grep -rn "P2S_FEISHU\|env_file" deploy/` 实测 0 命中）。
> 所以第二步在现网是不可执行的，按下文「第二步」的核查命令确认后再动配置。


---

## 概览

```
飞书开放平台（自建应用）
    ↓  App ID + App Secret
p2s-api 容器环境（当前 compose 未注入 → 见第二步）
    ↓  自动获取 tenant_access_token
/api/feishu-data（pilot_only，需服务端签发 Bearer Key）
    ↓  Bearer p2s_xxx API Key 鉴权
settings.html → Agent 前端配置
    ↓  app_token + table_id
Agent 运行 → 真实数据分析 → 推飞书群（agent_analysis 当前 unavailable）
```

---

## 第一步：创建飞书自建应用

1. 打开 [飞书开放平台](https://open.feishu.cn/app) → **创建企业自建应用**
2. 填写应用名称（如 `paper2skills数据接入`）、描述，上传图标
3. 进入应用后，左侧导航 → **凭证与基础信息**，记录：
   - **App ID**（格式：`cli_xxxxxxxxxx`）
   - **App Secret**（点击「查看」复制）

4. 左侧导航 → **权限管理** → 搜索并开启以下权限：
   ```
   bitable:app:readonly        # 多维表格读取
   bitable:record:readonly     # 记录读取
   ```
5. **发布应用**（或申请发布，等管理员审批）

> ⚠️ 应用需发布后权限才正式生效。测试环境可直接使用，生产建议完成发布流程。

---

## 第二步：服务端配置环境变量

**先只读核查，不要照抄任何写入命令。** 当前唯一发布链路是 `81.68.192.59` 上的
`paper2skills-workbench` compose 栈（域名 `skill.sagegogo.com`）；`p2s-api` 是**容器**，
它的凭证只能来自镜像构建期或 `deploy/compose.yml` 的 `environment` / `env_file`，
**不存在**退役链路那个 `/opt/paper2skills/service/.p2s-service.env`。

```bash
# 私钥路径由你自己在仓库外提供，不要写进任何提交文件
: "${P2S_SSH_KEY:?Set an authorized private-key path outside this repository}"

# 1) 看 p2s-api 实际拿到的环境变量名（只读；不打印值，避免把密钥带进日志）
ssh -i "$P2S_SSH_KEY" -o IdentitiesOnly=yes root@81.68.192.59 \
  'docker exec p2s-api sh -c "env | cut -d= -f1 | sort"'

# 2) 对照仓库里的 compose 声明（本地执行）
grep -n "environment\|env_file\|P2S_" deploy/compose.yml
```

`app.py` 读取的键（逐条对应源码，不是推测）：

| 变量 | 读取位置 | 缺省行为 |
|---|---|---|
| `P2S_FEISHU_APP_ID` + `P2S_FEISHU_APP_SECRET` | `app.py:1156-1157` | 二者齐全才会去换 `tenant_access_token` |
| `FEISHU_TENANT_ACCESS_TOKEN` | `app.py:1172` | 上一步失败时的静态兜底 |
| — | — | 两者都没有 → `_get_feishu_tenant_token()` 返回 **空串**，数据拉取失败 |
| `P2S_API_KEY` / `P2S_API_KEYS` | `app.py:1189-1190` | **未配置即全部 401（失败关闭）** |

⚠ 因此「接口返回 401」**不能**当成「Key 已配好」的证据——未配置任何 Key 时同样是 401。
要判断是否已签发，只能看上面第 1 步的变量名清单。

**若要真正开通**，需给 `deploy/compose.yml` 的 `p2s-api` 增加 `env_file`（密钥文件放仓库外）
或补 `environment` 条目，再 `make deploy` 重新发布。**这属于生产配置变更，需单独授权，本文档不代为执行。**

**验证接口可达（只读，公网即可）：**

```bash
curl -s "https://skill.sagegogo.com/api/feishu-data/schema" | python3 -m json.tool | head -5
```

实测（2026-12-08）：该路径在 `skill.sagegogo.com` 返回 **200** 带 JSON；
在已退役的 `skills.lute-tlz-dddd.top` 返回 **502**——**不要拿退役域名做连通性判断**，
那里的 502 不代表接口坏了。

预期输出：
```json
{
    "supported_agents": ["agent-pnl-analyzer", "agent-supply-sentinel", ...]
}
```

---

## 第三步：创建飞书多维表格

为每个要接入的 Agent 创建对应的多维表格。先查询字段模板：

```bash
# 查看 P&L 透视镜所需字段
curl -s "https://skill.sagegogo.com/api/feishu-data/schema?agent_id=agent-pnl-analyzer" \
  | python3 -m json.tool
```

### 各 Agent 必填字段速查

| Agent | 必填字段 | 用途 |
|-------|---------|------|
| **P&L 透视镜** | `sku_id`, `sku_name`, `revenue_usd`, `cogs_usd`, `ad_spend_usd`, `units_sold`, `returns_count`, `fba_fee_usd`, `refund_amount_usd` | SKU 利润归因 |
| **供应链哨兵** | `sku_id`, `sku_name`, `current_stock`, `daily_sales_avg`, `reorder_point`, `lead_time_days`, `warehouse_location`, `last_restock_date` | 库存预警 |
| **广告归因侦探** | `campaign_id`, `campaign_name`, `spend_usd`, `impressions`, `clicks`, `orders`, `revenue_usd`, `acos`, `attribution_model` | 广告 ROI |
| **用户之声解码器** | `review_id`, `asin`, `rating`, `review_text`, `review_date`, `verified_purchase`, `helpful_votes` | 评论分析 |
| **退货根因分析师** | `return_id`, `sku_id`, `return_reason`, `return_date`, `order_date`, `return_amount_usd`, `customer_comment` | 退货溯因 |

### 创建多维表格步骤

1. 飞书工作台 → **多维表格** → 新建
2. 按上表添加字段（字段名需与表格完全一致）
3. 录入或导入你的业务数据（也可下载 CSV 模板：`https://skill.sagegogo.com/assets/templates/pnl-template.csv`）
4. 获取 `app_token` 和 `table_id`：
   - 打开多维表格，URL 格式为：`https://xxx.feishu.cn/base/{app_token}?table={table_id}`
   - 复制 `app_token`（`/base/` 后的字符串）和 `table_id`（`?table=` 后的值）

---

## 第四步：前端配置（settings.html）

> 前置：页面本身可访问（实测 2026-12-08 `/settings.html` 在 `skill.sagegogo.com` 返回 **200**；
> 在已退役的 `skills.lute-tlz-dddd.top` 返回 **302** 跳登录）。但**下面第 2 步要的 Team API Key
> 目前无法自助取得**——`feishu_data_read` 状态是 `pilot_only`，Key 与字段白名单由运营方签发。

1. 打开 [https://skill.sagegogo.com/settings.html](https://skill.sagegogo.com/settings.html)
2. **Team API Key** 区域：输入**运营方签发**的 API Key（格式：`p2s_xxxxxxxxxxxxxxxx`），点击「保存」
3. **飞书多维表格接入** 区域，为每个 Agent 填写：
   - `App Token`：第三步获取的 app_token
   - `Table ID`：第三步获取的 table_id
   - `API Key`：可留空（优先使用全局 Key）
4. 点击「保存」，状态变为 `✅ 已配置`

> ⚠ `✅ 已配置` 只代表**这份配置已在本机浏览器里存下**，不代表服务端已受理、更不代表有数据权限。
> 真正的可用性由第二步的服务端凭证 + 上面的 pilot_only 签发决定。

---

## 第五步：运行 Agent 验证

> ⛔ **当前走不通，不要照做。** `capabilities.json` 里 `agent_analysis = unavailable`
> （`POST /api/agent` 失败关闭）、`feishu_automation = unavailable`。
> 页面上的输入与发送控件默认禁用，第 4–5 步描述的「运行分析」和「自动推送到飞书群」均不成立。
> 以下内容保留为**设计意图**，待该能力验收并改为 `available` 后方可执行。

1. 打开 [https://skill.sagegogo.com/agents.html](https://skill.sagegogo.com/agents.html)
2. 找到已配置的 Agent（如 **P&L 透视镜**）
3. 点击「接入飞书数据」按钮，选择「使用飞书真实数据」
4. 点击「运行分析」，等待约 10-30 秒
5. 分析结果标题会显示 `[✅ 真实数据]`，并自动推送到飞书群

---

## 故障排查

### 问题：运行后显示 `feishu_not_configured`

说明容器里**没有**飞书凭证（见第二步的变量表）。当前链路是 compose 容器栈，
**不存在** `/opt/paper2skills/service/.p2s-service.env`，也**没有** `p2s-service` 这个 systemd 单元
（那是已退役链路的宿主机服务）。只读核查方式：

```bash
: "${P2S_SSH_KEY:?Set an authorized private-key path outside this repository}"

# 只看变量名，不打印值
ssh -i "$P2S_SSH_KEY" -o IdentitiesOnly=yes root@81.68.192.59 \
  'docker exec p2s-api sh -c "env | cut -d= -f1 | sort" | grep -i feishu || echo "no FEISHU vars in container"'

# 容器日志（只读，不重启）
ssh -i "$P2S_SSH_KEY" -o IdentitiesOnly=yes root@81.68.192.59 \
  'cd /opt/paper2skills-workbench && docker compose -f deploy/compose.yml logs --tail 50 p2s-api'
```

补凭证是**生产配置变更**：改 `deploy/compose.yml` 的 `environment` / 加 `env_file` → `make deploy`，
需单独授权；不要在生产机上手工往运行中的容器里塞密钥（重建即失效，且绕过发布链路）。

### 问题：显示 `feishu_auth_failed`（Token 无效）

```bash
# 手动测试 token 获取
curl -X POST "https://open.feishu.cn/open-apis/auth/v3/tenant_access_token/internal" \
  -H "Content-Type: application/json" \
  -d '{"app_id":"你的AppID","app_secret":"你的AppSecret"}'
# 应返回 {"code":0,"tenant_access_token":"...","expire":7200}
```

常见原因：
- 应用未发布 → 完成飞书开放平台的应用发布流程
- App Secret 填写有空格 → 重新确认复制

> 🔒 该命令把 App Secret 明文写在命令行参数里，会进入 shell history 与进程列表。
> 优先在飞书开放平台控制台里测试，或用不受版本管理的临时文件传参；无论如何**不要把真实密钥写进本仓库任何文件**。

### 问题：显示 `unsupported_agent`

检查 `agent_id` 是否在支持列表：
```bash
curl -s "https://skill.sagegogo.com/api/feishu-data/schema" \
  | python3 -c "import sys,json;print(json.load(sys.stdin)['supported_agents'])"
```

### 问题：数据为空（`record_count: 0`）

- 检查多维表格中是否有数据行
- 检查 `app_token` 和 `table_id` 是否正确
- 确认飞书应用已获得该多维表格的访问权限（多维表格 → 分享 → 添加应用）

### 重要：多维表格授权应用访问

飞书多维表格默认不对应用开放。需要手动授权：

1. 打开目标多维表格
2. 右上角 → **分享** → **高级权限**
3. 搜索你的自建应用名称（如 `paper2skills数据接入`）
4. 设置权限为「可查看」

---

## API 接口参考

### GET /api/feishu-data/schema

查询 Agent 所需字段模板（公开，无需鉴权）：

```bash
curl "https://skill.sagegogo.com/api/feishu-data/schema?agent_id=agent-pnl-analyzer"
```

### GET /api/feishu-data

拉取多维表格数据并格式化（需 Team API Key）：

```bash
curl -H "Authorization: Bearer p2s_你的APIKey" \
  "https://skill.sagegogo.com/api/feishu-data?app_token=你的AppToken&table_id=你的TableID&agent_id=agent-pnl-analyzer&limit=100"
```

> 实测（2026-12-08）不带 Key 请求该路径返回 **401**。注意 `_check_api_key()` 是失败关闭实现：
> 服务端**未配置任何 Key** 时同样全部 401，所以这个 401 说明不了「你的 Key 有效」——见第二步。

响应字段说明：

| 字段 | 说明 |
|------|------|
| `agent_id` | 目标 Agent |
| `record_count` | 实际返回记录数 |
| `data` | 过滤后的字段数据（最小权限，只含 Agent 所需字段） |
| `derived_metrics` | 预计算派生指标（如 gross_margin_pct、stock_days） |
| `agent_prompt_with_data` | 已注入真实数据的 Agent Prompt，可直接发给 AI |
| `fetched_at` | 数据拉取时间（UTC） |

---

## 相关链接

- 飞书数据配置页：[settings.html](https://skill.sagegogo.com/settings.html)
- Agent 广场：[agents.html](https://skill.sagegogo.com/agents.html)
- 字段模板下载：[assets/templates/](https://skill.sagegogo.com/assets/templates/)
- 飞书开放平台：[open.feishu.cn](https://open.feishu.cn/app)
