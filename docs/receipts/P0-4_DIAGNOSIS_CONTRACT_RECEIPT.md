# P0-4 真实诊断契约本地门禁回执

日期：2026-08-13  
门禁：P0-4 建立真实诊断契约  
结论：**本地门禁通过；未部署、未改生产、未操作 Docker。**

## 1. 本批次边界

本批次只建立“输入 → 来源 → 事实/推断 → 缺口 → 人工边界确认”的可执行契约，并让商业首页使用该契约。它不声称已经接入完整模型分析引擎，也不把“记录边界确认”解释为结论审批或自动执行授权。

明确未执行：

- 未 SSH 登录生产服务器；
- 未修改、重启、重建或检查任何 Docker 容器；
- 未部署 `/opt/paper2skills/service/app.py` 或静态站；
- 未调用 DeepSeek、飞书、Amazon、TikTok 或任何企业数据源；
- 未补齐 `/api/chat`、`/api/agent`，这两个前端历史依赖仍属于 P0-6 契约缺口。

## 2. 已实现契约

### 输入

`POST /api/diagnosis` 使用显式 schema 接收：

- 业务问题；
- 开始/结束时间与时区；
- 平台范围；
- 指标、单位、值和来源 ID；
- SKU 范围；
- 三位 ISO 币种；
- 数据授权模式、授权来源、同意状态和保留天数；
- 来源类型、采集时间、计算版本、适用边界及可选 claim key/value。

企业数据、平台导出或官方 API 来源若未被明确授权，接口返回 `403 data_authorization_required`，且不会进入分析函数。

### 输出

响应按 `contract_version=2026-08-13.v1` 返回：

- `facts`、`external_evidence`、`model_inferences`；
- `sources` 来源登记册；
- `missing_data`；
- `confidence_basis`；
- `human_review`；
- `applicable_boundaries`、`next_actions`、`degradation_reasons`。

每条 statement 都必须包含非空来源 ID、采集时间、计算版本、适用边界和置信状态；测试会验证来源 ID 能在响应登记册中解析。

### 降级与人工确认

- 缺少时间窗、指标、SKU 范围或币种：`needs_data`，摘要包含“无法确认”；
- 同一 claim 出现不同值：`unable_to_confirm + source_conflict`；
- 来源 ID 重复或占用 `request:` 保留 ID：`unable_to_confirm + source_registry_conflict`；
- 分析超时：`unable_to_confirm + analysis_timeout`；
- 模型/分析异常：`unable_to_confirm + model_failure`，不回传内部异常文本；
- 完整结构化输入：最高只到 `review_required`，当前实现不会宣称根因已确认；
- `POST /api/diagnosis/{id}/confirm` 只记录 `boundary_confirmed`，不会产生 `approved` 或执行授权。

诊断运行表只保存诊断 ID、状态、契约版本、时间和边界确认角色；不保存首页自由文本问题、指标或来源内容。

## 3. 首页行为改造

生成器 `render_index()` 已从 650ms 本地计时器模板切换为真实 `fetch('/api/diagnosis')`：

- 初始卡片只显示等待输入，不再预设“广告效率下滑”等方向性根因；
- 提交前明确说明业务问题会发送到本站接口，并提示不要输入个人信息、凭据或未授权 SKU 明细；
- 使用契约响应渲染摘要、置信依据、缺失数据与下一步动作；
- 接口失败时显示“服务异常 / 无法确认”，不会退回本地模板；
- 获得诊断 ID 后才启用边界确认；确认成功文案明确“这不代表结论获批”。

## 4. 验收证据

### 自动化契约测试

命令：

```bash
python3 -m unittest discover -s paper2skills-services/tests -p 'test_*.py' -v
```

结果：`9 tests / OK`。

覆盖：

1. 缺数不伪造根因；
2. statement 来源可解析；
3. 来源冲突降级；
4. 超时失败注入；
5. 模型异常失败注入与错误细节不泄露；
6. 未授权企业/平台数据在分析前被拒绝；
7. 人工边界确认记录；
8. schema 拒绝无效请求；
9. 生成首页真实调用、披露文案和无本地模板回退。

### 浏览器关键路径

本地组合预览：`http://127.0.0.1:8767/`。

- 初始状态：`诊断预览（未提交）`，置信度“未确认”，确认控件禁用；
- 提交后：显示 `诊断预览 · 需补数据`，列出时间窗、指标、SKU 和币种缺口；
- 边界确认：勾选后按钮启用，服务端记录成功，页面显示“这不代表结论获批”；
- 浏览器控制台：`0 error`；
- 桌面：`innerWidth=1280 / scrollWidth=1265`，无横向溢出；
- 移动：`innerWidth=390 / scrollWidth=375`，无横向溢出；
- 临时移动视口已在验收后恢复。

### 构建

命令：

```bash
python3 paper2skills-skills/playbook-generator/scripts/build_playbook.py \
  --root . --vault paper2skills-vault --out playbook
```

结果：退出 `0`；`1373` 个 Skill 页面、`25` 个域、`15337` 条有效边；静态引用契约为 `37 / 1112 / 194`。

当前构建同时出现 4 条既有字符串转义 `SyntaxWarning` 和 14 条 `dup_ps` 警告。它们没有影响本批次契约和浏览器路径，但意味着当前发布候选不能声称“无 WARN”，必须另开内容治理批次。

## 5. Artifact

- `artifacts/p0-4-diagnosis-contract-2026-08-13/sample-needs-data-report.json`
  - SHA-256 `8d6da5c11645176b7721719d134dbebb868ac2a69f76e94b2c9c6d4e8e7c8575`
- `artifacts/p0-4-diagnosis-contract-2026-08-13/home-diagnosis-desktop.png`
  - SHA-256 `4b756955a74285747e33be45d0b7d7313408f999e6237da5eaa3173acb36d07e`
- `artifacts/p0-4-diagnosis-contract-2026-08-13/home-diagnosis-mobile.png`
  - SHA-256 `68e4b4188571f8f715d2e1644920c726d12614c77eb46d9f8757fdaa7f8ea10f`
- `artifacts/p0-4-diagnosis-contract-2026-08-13/build-report.json`
  - SHA-256 `c9f5ee5a48d34daa5afce3fde1d4fea4c7078d8ece6a771e87d7c998e410ab46`

## 6. 后续门禁

P0-4 完成不等于网站可发布。下一独立门禁应优先处理 P0-5/P0-6 的承诺一致性：

1. 发布隐私、保留、删除/导出和第三方处理者说明；
2. 撤下或补齐 `/api/chat`、`/api/agent` 的可见能力承诺；
3. 修复 14 条 `dup_ps` 当前构建警告；
4. 经过新的生产变更授权后，才可部署并做公网 API/页面复验。
