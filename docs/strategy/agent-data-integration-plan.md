---
name: agent-data-integration-plan
description: TOP 5 Agent 真实数据接入方案设计文档。覆盖飞书多维表格、广告报表、库存数据的接入规范、字段映射、安全边界和实施路线图。
---

# TOP 5 Agent 真实数据接入方案

> **文档目的**：将 Team 方案的核心权益（5 个 Agent 接入真实业务数据）落地成可执行的技术方案。
> **目标读者**：运营接入方 + 技术实施方
> **交付标准**：接入后 Agent 能基于真实数据输出，而非 Demo 演示内容。

---

## 一、接入原则

| 原则 | 说明 |
|------|------|
| **最小权限** | 飞书多维表格只授予「可查看」权限，不要求写入 |
| **不离开飞书环境** | 数据在飞书服务器，Agent 通过 API 读取，不落地到 paper2skills 服务器 |
| **字段预审** | 接入前确认字段清单，不读取非必要字段（如账号密码、银行信息） |
| **沙盒测试** | 正式接入前在测试表（含脱敏数据）跑通全流程 |
| **可关断** | 客户随时可在飞书撤销授权，立即断开数据访问 |

---

## 二、TOP 5 Agent 接入规格

### Agent 1：P&L 透视镜（agent-pnl-analyzer）

**业务价值**：自动拆解 SKU 级利润瀑布，定位亏损根因

**数据源**：飞书多维表格「SKU 利润台账」

| 字段 | 类型 | 说明 |
|------|------|------|
| sku_id | 文本 | SKU 编号 |
| sku_name | 文本 | 商品名称 |
| revenue_usd | 数字 | 销售额（美元） |
| cogs_usd | 数字 | 货品成本 |
| fba_fee_usd | 数字 | FBA 履约费 |
| ad_spend_usd | 数字 | 广告花费 |
| return_cost_usd | 数字 | 退货成本 |
| other_cost_usd | 数字 | 其他费用 |
| period | 日期 | 统计周期（YYYY-MM） |

**接入方式**：
```
GET https://open.feishu.cn/open-apis/bitable/v1/apps/{app_token}/tables/{table_id}/records
Authorization: Bearer {tenant_access_token}
```

**字段模板**（提供给客户）：[下载飞书多维表格模板](https://p2s-template/pnl-table)

**Agent Prompt 升级**（真实数据版）：
```
你是P&L分析师。以下是该SKU近期真实经营数据：
{real_data_json}

基于以上数据：
1. 计算净利润率和绝对利润
2. 拆解利润瀑布（收入→货品成本→FBA费→广告→退货→净利）
3. 识别利润漏斗中最大的3个漏损点，量化金额
4. 对标母婴类目健康指标（净利率>15%、ACOS<25%、退货率<8%）
5. 给出本月必须执行的2个优化行动，附预计改善金额
```

---

### Agent 2：供应链哨兵（agent-supply-sentinel）

**业务价值**：DOS 预警 + 断货概率 + 智能补货建议

**数据源**：飞书多维表格「库存周报」

| 字段 | 类型 | 说明 |
|------|------|------|
| sku_id | 文本 | SKU 编号 |
| asin | 文本 | Amazon ASIN |
| fba_qty | 数字 | FBA 可售库存 |
| local_qty | 数字 | 海外仓库存 |
| in_transit_qty | 数字 | 在途数量 |
| avg_daily_sales_30d | 数字 | 近30天日均销量 |
| lead_time_days | 数字 | 补货提前期（天） |
| reorder_qty | 数字 | 建议补货量 |
| last_updated | 日期 | 数据更新时间 |

**计算逻辑**：
```python
dos = (fba_qty + local_qty + in_transit_qty) / avg_daily_sales_30d
stockout_risk = "高" if dos < lead_time_days * 1.2 else "中" if dos < lead_time_days * 2 else "低"
urgent_reorder = dos < lead_time_days  # 需立即补货
```

**自动化触发**：当 DOS < 30 天时，自动触发飞书推送 + Agent 分析

---

### Agent 3：广告归因侦探（agent-ad-attribution）

**业务价值**：ROAS 拆解 + 预算浪费识别 + 优化路径

**数据源**：飞书多维表格「广告周报」（从 Amazon 广告后台导出后手动上传）

| 字段 | 类型 | 说明 |
|------|------|------|
| campaign_name | 文本 | 广告活动名称 |
| campaign_type | 选项 | SP/SB/SD |
| impressions | 数字 | 曝光量 |
| clicks | 数字 | 点击量 |
| spend_usd | 数字 | 花费（美元） |
| attributed_sales_usd | 数字 | 归因销售额 |
| orders | 数字 | 订单数 |
| period | 日期 | 统计周期 |

**派生指标**（Agent 自动计算）：
```
ACOS = spend / attributed_sales
ROAS = attributed_sales / spend
CTR = clicks / impressions
CVR = orders / clicks
CPC = spend / clicks
```

**Agent Prompt 升级**：
```
你是广告归因分析师。以下是真实广告数据：
{campaigns_json}

1. 计算整体 ROAS、ACOS、CTR、CVR
2. 识别高花费低转化的 Campaign（花费>总花费10% 且 ACOS>目标150%）
3. 计算预算浪费金额（低效 Campaign 的花费）
4. 给出3个优化动作（否词/暂停/预算转移），每个附预计节省金额
5. 预测优化后7天 ROAS 改善区间（P10/P50/P90）
```

---

### Agent 4：用户之声解码器（agent-voc-decoder）

**业务价值**：评论情感分析 + 痛点TOP5 + 改版建议

**数据源**：飞书多维表格「Review 监控表」（从竞品监控工具导出）

| 字段 | 类型 | 说明 |
|------|------|------|
| review_id | 文本 | 评论 ID |
| asin | 文本 | 商品 ASIN |
| rating | 数字 | 评分（1-5） |
| review_text | 文本 | 评论正文（英文） |
| review_date | 日期 | 评论日期 |
| helpful_votes | 数字 | 有用票数 |
| is_vine | 布尔 | 是否 Vine 评论 |

**批量读取限制**：单次最多读取 500 条，按 review_date 倒序

**Agent 处理逻辑**：
```python
# 预处理：过滤最近30天评论
# 分层：1-2星（差评）/ 3星（中性）/ 4-5星（好评）
# VOC 关键词提取：按词频 + TF-IDF 排序
# 输出：情感分布 + 痛点TOP5 + 产品迭代建议
```

---

### Agent 5：退货根因分析师（agent-return-analyzer）

**业务价值**：退货原因拆解 + 质量问题识别 + 整改建议

**数据源**：飞书多维表格「退货记录表」

| 字段 | 类型 | 说明 |
|------|------|------|
| order_id | 文本 | 订单 ID |
| asin | 文本 | 商品 ASIN |
| return_reason_code | 文本 | Amazon 标准退货原因代码 |
| return_reason_text | 文本 | 买家自填退货原因 |
| return_date | 日期 | 退货日期 |
| refund_amount_usd | 数字 | 退款金额 |
| is_resellable | 布尔 | 是否可二次销售 |

**Amazon 退货原因代码映射**（内置）：
```
DEFECTIVE → 商品缺陷（P0级，立即响应）
NOT_AS_DESCRIBED → 描述不符（Listing 问题）
FOUND_BETTER_PRICE → 价格问题（竞争分析）
ORDERED_WRONG_ITEM → 用户误购（listing 清晰度）
NO_LONGER_NEEDED → 冲动消费（可干预）
```

---

## 三、接入技术架构

```
客户飞书账号
    │
    ├─ 授权 paper2skills 应用（只读权限）
    │       获取 tenant_access_token
    │
    ▼
p2s-service:8765
    │
    ├─ GET /api/feishu-data
    │       参数: app_token + table_id + agent_id
    │       功能: 拉取指定表格数据，格式化为 Agent 输入
    │
    ├─ POST /api/agent（已有）
    │       注入真实数据到 system prompt
    │       调用 DeepSeek API
    │       返回分析结果
    │
    └─ POST /api/reports（已有）
            保存分析结果到 SQLite
            推送飞书群
```

---

## 四、飞书应用配置步骤

### 4.1 创建飞书自建应用

```
飞书开发者后台 → 创建应用
应用名称: paper2skills-data-connector
权限申请:
  - bitable:app:readonly（多维表格只读）
  - bitable:record:readonly（记录只读）
发布范围: 仅限企业内部
```

### 4.2 获取 app_token

```bash
# 多维表格链接格式：
# https://xxx.feishu.cn/base/{app_token}?table={table_id}
# app_token 即链接中的 {app_token} 部分
```

### 4.3 p2s-service 新增接口

```python
# 新增到 app.py
@app.get("/api/feishu-data")
async def get_feishu_data(
    app_token: str,
    table_id: str,
    agent_id: str,
    limit: int = 100,
    authorization: str | None = Header(default=None),
):
    """拉取飞书多维表格数据并格式化为指定 Agent 的输入格式"""
    if not _check_api_key(authorization):
        return JSONResponse({"error": "unauthorized"}, status_code=401)

    tenant_token = os.environ.get("FEISHU_TENANT_ACCESS_TOKEN", "")
    url = f"https://open.feishu.cn/open-apis/bitable/v1/apps/{app_token}/tables/{table_id}/records"
    resp = requests.get(url, headers={"Authorization": f"Bearer {tenant_token}"},
                        params={"page_size": limit}, timeout=15)
    if resp.status_code != 200:
        return JSONResponse({"error": "feishu_api_error", "detail": resp.text}, status_code=502)

    records = resp.json().get("data", {}).get("items", [])
    fields_list = [r.get("fields", {}) for r in records]

    return {
        "agent_id": agent_id,
        "record_count": len(fields_list),
        "data": fields_list,
        "fetched_at": datetime.now(timezone.utc).isoformat(),
    }
```

---

## 五、实施路线图

### Phase 1（第 1-2 周）：P&L 透视镜接入

1. 提供飞书多维表格字段模板（客户填入数据）
2. 客户授权飞书应用（只读）
3. 配置 `FEISHU_TENANT_ACCESS_TOKEN` 环境变量
4. 部署 `/api/feishu-data` 接口
5. 验收：使用真实 P&L 数据运行 Agent，输出可复核报告

### Phase 2（第 3-4 周）：供应链哨兵 + 广告归因

1. 提供库存周报 + 广告周报字段模板
2. 接入两个 Agent 的数据源
3. 配置每日自动巡检（DOS < 30 天触发飞书告警）
4. 验收：断货预警准确率 > 80%，广告优化建议可执行

### Phase 3（第 5-6 周）：VOC 解码器 + 退货分析

1. 接入 Review 监控表（历史 90 天数据）
2. 接入退货记录表
3. 设置月度自动 VOC 报告
4. 验收：痛点识别与运营团队判断一致率 > 70%

### Phase 4（持续）：数据质量优化

- 字段完整性监控（SemanticDQ 自动检查）
- 数据刷新频率优化（从手动上传 → 定时自动同步）
- 接入更多数据源（ERP/WMS 直连）

---

## 六、数据安全边界

| 承诺 | 实现方式 |
|------|---------|
| 数据不落地到 paper2skills 服务器 | API 调用后直接传入 LLM，不写入 DB |
| 分析结果可删除 | `/api/reports/{id}` DELETE 接口 |
| 权限随时可撤销 | 客户在飞书后台撤销应用授权即断开 |
| 不读取非必要字段 | 接入前双方确认字段白名单 |
| LLM 不保留业务数据 | DeepSeek stateless API，每次调用独立 |

