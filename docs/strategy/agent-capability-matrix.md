---
name: agent-capability-matrix-archived-roadmap
description: 历史 Agent 工具接入路线图，仅保留为规划素材，不代表当前可用能力；当前真值以 paper2skills-services/capabilities.json 为准。
---

# Agent 工具接入路线图（历史规划，不是当前能力声明）

> **P0-6A 状态更正（2026-08-13）**：本文下方的 L1-L4、Team 阶段和“已实现”描述来自历史规划，不得用于页面承诺、销售材料或权限判断。当前 `AGENT_CATALOG` 有 26 个结构化定义，但 `/api/agent`、`/api/chat`、MAS 公开执行均为 `unavailable`；智能体广场仅作为能力目录。唯一机器可读真值源为 `paper2skills-services/capabilities.json`，角色化展示页为 `/capabilities.html`，详细对账见 `P0-6A_CAPABILITY_AND_COMMERCIAL_PROMISE_MATRIX.md`。

> **核心问题**：当前 26 个前端 Agent 与 8 个后端 MAS 模块存在严重脱节。
> 本文档明确每个 Agent 的实际能力层级，指导产品化优先级决策。

---

## 一、能力层级定义

| 层级 | 名称 | 定义 | 数据来源 |
|------|------|------|---------|
| **L0** | 展示型 | 仅有 Demo 输出，无真实 AI 调用 | 硬编码文本 |
| **L1** | 演示型 | 调用 DeepSeek API，但依赖用户粘贴文字 | 用户输入 |
| **L2** | 数据接入型 | 调用 DeepSeek + 读取真实业务数据 | 飞书多维表格 / API |
| **L3** | 工具执行型 | 有 Tool Use，能读写业务系统 | ERP/WMS/广告 API |
| **L4** | 自治型 | MAS 编排，多步推理+HITL审批 | 多系统联动 |

---

## 二、26 Agent 能力矩阵

### 2.1 供应链 / 库存类（5 个）

| Agent ID | Agent 名称 | 当前层级 | 目标层级 | 接入优先级 | 数据依赖 |
|----------|-----------|---------|---------|-----------|---------|
| agent-supply-sentinel | 供应链哨兵 | L1 | **L2** | 🔴 P0 | 飞书：库存周报表 |
| agent-festival-replenishment | 大促补货决策师 | L1 | L2 | 🟠 P1 | 飞书：大促历史销量 + 计划表 |
| agent-product-radar | 选品雷达 | L1 | L2 | 🟡 P2 | 飞书：市场调研数据 |
| agent-cold-start-advisor | 新品冷启动顾问 | L1 | L2 | 🟡 P2 | 飞书：新品监控表 |
| agent-return-analyzer | 退货根因分析师 | L1 | **L2** | 🔴 P0 | 飞书：退货记录表 |

### 2.2 财务 / P&L 类（3 个）

| Agent ID | Agent 名称 | 当前层级 | 目标层级 | 接入优先级 | 数据依赖 |
|----------|-----------|---------|---------|-----------|---------|
| agent-pnl-analyzer | P&L 透视镜 | L1 | **L2** | 🔴 P0 | 飞书：SKU 利润台账 |
| agent-margin-calculator | SKU 利润归因计算器 | L1 | L2 | 🟠 P1 | 飞书：SKU 成本明细 |
| agent-epr-calculator | EPR 合规费用测算 | L1 | L2 | 🟡 P2 | 飞书：销量 + 产品重量 |

### 2.3 广告 / 营销类（4 个）

| Agent ID | Agent 名称 | 当前层级 | 目标层级 | 接入优先级 | 数据依赖 |
|----------|-----------|---------|---------|-----------|---------|
| agent-ad-attribution | 广告归因侦探 | L1 | **L2** | 🔴 P0 | 飞书：广告周报（从 Amazon 后台导出） |
| agent-pricing-advisor | 动态定价顾问 | L1 | L2 | 🟠 P1 | 飞书：价格监控表 + 竞品价格 |
| agent-dml-counterfactual-pricing | 反事实定价 Agent | L1 | L3 | 🔵 P3 | 历史实验数据 + DML 模型 |
| agent-tiktok-content | TikTok 内容官 | L1 | L2 | 🟡 P2 | 飞书：内容日历 + 历史数据 |

### 2.4 客户声音 / VOC 类（3 个）

| Agent ID | Agent 名称 | 当前层级 | 目标层级 | 接入优先级 | 数据依赖 |
|----------|-----------|---------|---------|-----------|---------|
| agent-voc-decoder | 用户之声解码器 | L1 | **L2** | 🔴 P0 | 飞书：Review 监控表 |
| agent-cs-triage | 客服分诊台 | L1 | L2 | 🟠 P1 | 飞书：工单记录表 |
| agent-listing-doctor | Listing 医生 | L1 | L2 | 🟠 P1 | 飞书：Listing 诊断表 |

### 2.5 竞品 / 情报类（2 个）

| Agent ID | Agent 名称 | 当前层级 | 目标层级 | 接入优先级 | 数据依赖 |
|----------|-----------|---------|---------|-----------|---------|
| agent-competitor-radar | 竞品雷达站 | L1 | L2 | 🟠 P1 | 飞书：竞品监控表（自定义填写） |
| agent-geopolitical-risk | 地缘风险评估仪 | L1 | L1 | 🟢 维持 | 无结构化数据依赖，LLM 知识驱动 |

### 2.6 风控 / 合规类（5 个）

| Agent ID | Agent 名称 | 当前层级 | 目标层级 | 接入优先级 | 数据依赖 |
|----------|-----------|---------|---------|-----------|---------|
| agent-account-guardian | 账号风险卫士 | L1 | L2 | 🟠 P1 | 飞书：账号健康监控表 |
| agent-brand-guardian | 品牌合规卫士 | L1 | L2 | 🟠 P1 | 飞书：Listing 内容表 |
| agent-compliance-matrix | 多市场合规矩阵 | L1 | L1 | 🟢 维持 | LLM 知识驱动，规则库内置 |
| agent-sku-tag-scanner | SKU 标签质量扫描器 | L1 | L2 | 🟡 P2 | 飞书：商品属性表 |
| agent-xai-compliance-auditor | 合规审计 | L1 | L2 | 🟡 P2 | 飞书：合规档案表 |

### 2.7 高级 / MAS 类（4 个，对应后端 MAS 模块）

| Agent ID | Agent 名称 | 当前层级 | 目标层级 | 接入优先级 | MAS 后端对应 |
|----------|-----------|---------|---------|-----------|------------|
| agent-video-content-mas | 视频内容 MAS | L1 | L4 | 🔵 P3 | `mas/agents/marketing_agent.py` |
| agent-causal-pricing-advisor | 因果定价顾问 | L1 | L4 | 🔵 P3 | 需新建 MAS workflow |
| agent-growth-diagnostics | 增长诊断 | L1 | L4 | 🔵 P3 | `mas/agents/orchestrator.py` |
| agent-search-mas-monitor | 搜索监控 MAS | L1 | L4 | 🔵 P3 | 需新建 MAS workflow |

---

## 三、Team 方案优先接入的 5 个 Agent

根据「数据获取难度低 × 用户使用频次高 × ROI 最大」原则：

```
优先级 P0（第一批接入）:
  1. agent-pnl-analyzer     ← 所有客户都有 P&L 数据，痛点明确
  2. agent-supply-sentinel  ← 断货直接影响收入，用户紧迫性高
  3. agent-ad-attribution   ← 广告费是最大可见支出，ROI 可量化
  4. agent-voc-decoder      ← Review 数据客户可自行导出，门槛低
  5. agent-return-analyzer  ← 退货是利润黑洞，痛点尖锐
```

---

## 四、工具接入路线图

### 阶段 1：飞书多维表格接入（4 周，Team 方案核心）

```
Week 1-2: 基础设施
  ├─ 部署 /api/feishu-data 接口（见 agent-data-integration-plan.md）
  ├─ 提供 5 个 Agent 的飞书表格模板
  └─ 完成沙盒测试（脱敏数据验证全流程）

Week 3-4: 客户接入
  ├─ 客户授权飞书应用（step-by-step 文档）
  ├─ P&L 透视镜首个接入验收
  ├─ 供应链哨兵 + 广告归因接入验收
  └─ VOC 解码器 + 退货分析接入验收
```

### 阶段 2：Amazon API 直连（8 周，Enterprise 方案）

```
目标接口：
  ├─ Amazon Selling Partner API (SP-API)
  │   ├─ GET /orders/v0/orders          订单数据
  │   ├─ GET /reports/2021-06-30/reports 广告报表
  │   └─ GET /fba/inventory/v1/summaries FBA 库存
  │
  ├─ Amazon Advertising API
  │   ├─ GET /v2/sp/campaigns            SP 广告活动
  │   ├─ GET /v2/sp/adGroups             广告组
  │   └─ GET /v2/sp/keywords             关键词数据
  │
  └─ Amazon Vendor Central / Brand Analytics API
      └─ 搜索词报告（需 Brand Registry）

实施路径：
  1. 客户在 Amazon Seller Central 授权 p2s-service
  2. 获取 refresh_token 存入 p2s-service 加密存储
  3. 每日自动拉取并更新飞书多维表格（也可直接入 Agent）
  4. Agent 升级为 L3（实时数据驱动）
```

### 阶段 3：MAS 工作流前端联动（12 周，Enterprise 进阶）

```
目标：让前端 4 个 MAS Agent 真正触发后端 LangGraph workflow

接入方式：
  前端 Agent 点击「运行」
      │
      └─ POST /api/mas/run
          {workflow_type: "restock", payload: {...}}
              │
              └─ MAS orchestrator 接管
                  → 多步推理（需求预测→安全库存→补货量）
                  → HITL 审批门禁（飞书卡片确认）
                  → 执行结果写回飞书多维表格

当前状态：
  ✅ /api/mas/run 接口已实现（app.py line 280+）
  ✅ MAS LangGraph workflow 已实现（mas/ 目录）
  ❌ 前端 Agent 未对接 /api/mas/run（仍调用 /api/agent）
  ❌ 前端缺少 workflow 状态轮询 UI
```

---

## 五、Agent × 飞书数据表模板索引

| Agent | 飞书表格模板 | 字段数 | 更新频率 |
|-------|-----------|-------|---------|
| P&L 透视镜 | `pnl-tracker.bitable` | 9 | 月度 |
| 供应链哨兵 | `inventory-weekly.bitable` | 9 | 周度 |
| 广告归因侦探 | `ads-weekly.bitable` | 10 | 周度 |
| 用户之声解码器 | `review-monitor.bitable` | 8 | 日度 |
| 退货根因分析师 | `returns-tracker.bitable` | 8 | 日度 |

> **模板下载**：上线 Team 方案后，在 pricing.html 确认订单后自动发送飞书模板链接。

---

## 六、能力层级升级验收标准

| 层级升级 | 验收标准 |
|---------|---------|
| L1 → L2 | Agent 使用真实飞书数据输出，报告中出现客户真实 SKU 名称和数字 |
| L2 → L3 | Agent 能直接读写 Amazon SP-API / 广告 API，无需用户手动导出 |
| L3 → L4 | Agent 触发 MAS workflow，经 HITL 审批后自动执行补货/调价等操作 |
