---
name: feishu-data-integration-guide
description: paper2skills 飞书多维表格数据接入操作指南。Team 方案用户通过本文档完成飞书自建应用创建、服务端环境变量配置、多维表格授权及 Agent 前端配置的完整流程，使 5 个核心 Agent 能调用真实业务数据。
---

# 飞书多维表格接入指南

> **适用**：paper2skills Team 方案用户  
> **目标**：让 P&L 透视镜、供应链哨兵等 5 个核心 Agent 读取你的飞书多维表格真实数据，输出标记 `[✅ 真实数据]`

---

## 概览

```
飞书开放平台（自建应用）
    ↓  App ID + App Secret
生产服务器 .p2s-service.env
    ↓  自动获取 tenant_access_token
/api/feishu-data（公网可达）
    ↓  Bearer p2s_xxx API Key 鉴权
settings.html → Agent 前端配置
    ↓  app_token + table_id
Agent 运行 → 真实数据分析 → 推飞书群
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

SSH 登录生产服务器，追加飞书凭证：

```bash
# 登录服务器
ssh -i ~/.ssh/paper2skills-production-ed25519 ubuntu@101.34.52.232

# 追加环境变量（替换为你的真实值）
sudo sh -c 'echo "P2S_FEISHU_APP_ID=cli_xxxxxxxxxx" >> /opt/paper2skills/service/.p2s-service.env'
sudo sh -c 'echo "P2S_FEISHU_APP_SECRET=你的AppSecret" >> /opt/paper2skills/service/.p2s-service.env'

# 重启服务
sudo systemctl restart p2s-service

# 验证服务正常
sudo systemctl status p2s-service --no-pager | head -5
```

**验证配置生效：**

```bash
# 测试 token 自动刷新（应返回 200，不报 feishu_not_configured）
curl -s "http://localhost:8765/api/feishu-data/schema" | python3 -m json.tool | head -5
```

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
curl -s "https://skills.lute-tlz-dddd.top/api/feishu-data/schema?agent_id=agent-pnl-analyzer" \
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
3. 录入或导入你的业务数据（也可下载 CSV 模板：`https://skills.lute-tlz-dddd.top/assets/templates/pnl-template.csv`）
4. 获取 `app_token` 和 `table_id`：
   - 打开多维表格，URL 格式为：`https://xxx.feishu.cn/base/{app_token}?table={table_id}`
   - 复制 `app_token`（`/base/` 后的字符串）和 `table_id`（`?table=` 后的值）

---

## 第四步：前端配置（settings.html）

1. 打开 [https://skills.lute-tlz-dddd.top/settings.html](https://skills.lute-tlz-dddd.top/settings.html)
2. **Team API Key** 区域：输入你的 API Key（格式：`p2s_xxxxxxxxxxxxxxxx`），点击「保存」
3. **飞书多维表格接入** 区域，为每个 Agent 填写：
   - `App Token`：第三步获取的 app_token
   - `Table ID`：第三步获取的 table_id
   - `API Key`：可留空（优先使用全局 Key）
4. 点击「保存」，状态变为 `✅ 已配置`

---

## 第五步：运行 Agent 验证

1. 打开 [https://skills.lute-tlz-dddd.top/agents.html](https://skills.lute-tlz-dddd.top/agents.html)
2. 找到已配置的 Agent（如 **P&L 透视镜**）
3. 点击「接入飞书数据」按钮，选择「使用飞书真实数据」
4. 点击「运行分析」，等待约 10-30 秒
5. 分析结果标题会显示 `[✅ 真实数据]`，并自动推送到飞书群

---

## 故障排查

### 问题：运行后显示 `feishu_not_configured`

```bash
# 检查环境变量是否写入
sudo grep FEISHU /opt/paper2skills/service/.p2s-service.env

# 检查服务是否加载了新 env
sudo systemctl show p2s-service | grep Environment
sudo systemctl restart p2s-service
```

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

### 问题：显示 `unsupported_agent`

检查 `agent_id` 是否在支持列表：
```bash
curl -s "https://skills.lute-tlz-dddd.top/api/feishu-data/schema" \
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
curl "https://skills.lute-tlz-dddd.top/api/feishu-data/schema?agent_id=agent-pnl-analyzer"
```

### GET /api/feishu-data

拉取多维表格数据并格式化（需 Team API Key）：

```bash
curl -H "Authorization: Bearer p2s_你的APIKey" \
  "https://skills.lute-tlz-dddd.top/api/feishu-data?app_token=你的AppToken&table_id=你的TableID&agent_id=agent-pnl-analyzer&limit=100"
```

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

- 飞书数据配置页：[settings.html](https://skills.lute-tlz-dddd.top/settings.html)
- Agent 广场：[agents.html](https://skills.lute-tlz-dddd.top/agents.html)
- 字段模板下载：[assets/templates/](https://skills.lute-tlz-dddd.top/assets/templates/)
- 飞书开放平台：[open.feishu.cn](https://open.feishu.cn/app)
