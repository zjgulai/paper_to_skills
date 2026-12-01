# P0-7B 全量声明集合与商业表面证据治理回执

## 1. 门禁结论

- P0-7B：`PASS_L2_LOCAL_SCOPED`
- 完整 P0-7：`IN_PROGRESS`
- 生产、部署、GA 与企业试点：`NO-GO / 未授权`
- VCS：当前目录没有 `.git`，不提供提交、分支、dirty 或 exact-head 声明

本批完成了既定的首页当前诊断、Skill 索引卡、全局搜索预览、37 个 Playbook、19 个 Solution 以及当前生成器/配置声明集合的迁移和全量审计。它不等于所有历史页面已完成证据治理。

## 2. 实现结果

1. 新增 `paper2skills.commercial-claim-audit.v2`：
   - `audit_mode=full_declared_claim_set`；
   - 不使用抽样，也不输出 `sample_size`；
   - 为声明保留唯一 claim ID、类型、状态、来源、适用边界和映射到页面的 statement ID；
   - 生成后校验所有声明 scope，缺失时构建失败关闭。
2. 迁移商业表面：
   - 首页当前诊断契约；
   - Skill 索引卡与全局搜索预览；
   - Playbook 索引和 37 个详情页；
   - Solution 索引和 19 个详情页。
3. Skill 卡由外层嵌套链接改为 `<article>` 加标题链接，证据抽屉不再形成嵌套交互控件。
4. 搜索结果显示“示例 · 待企业数据验证”，并附来源和适用边界。

## 3. TDD 与浏览器发现的回归

### 初始 RED

新增 6 项行为契约后，6/6 失败，精确命中：全量审计器、生成覆盖校验、首页/索引卡/Playbook/Solution scope 和搜索证据属性尚不存在。

### 真实产物回归 RED

首轮浏览器检查发现单元测试通过但实际搜索结果仍是旧模板。根因是 `_post_build_patch()` 在 `build_search_js()` 写入后再次覆盖 `assets/search.js`。

新增产物级测试后得到 1/7 精确失败；移除第二份搜索实现、保留单一生成路径后转为 7/7 GREEN。重新全站构建和浏览器验证确认真实搜索结果包含：

- `data-evidence-contract=paper2skills.statement.v1`；
- `data-evidence-surface=search-preview`；
- `data-evidence-status=awaiting_enterprise_validation`；
- 可见“示例 · 待企业数据验证”；
- 来源与适用边界。

## 4. 全量声明审计

| 指标 | 新鲜结果 |
|---|---:|
| 声明总数 | 6746 |
| 可追溯 | 6746/6746 |
| 商业量化声明 | 4236 |
| 商业元数据完整 | 0/4236 |
| 待企业数据验证 | 4236 |
| 待人工复核 | 2507 |
| 已核验本地契约事实 | 3 |
| 页面 statement scope | 4208 |
| 生成覆盖 | 4208/4208 |
| 重复 claim ID | 0 |
| 绝对来源路径 | 0 |

因此本批只证明声明可追溯与页面边界生效；不证明 ROI、成功率、节省额、时效或客户结果为真。

## 5. 新鲜验证矩阵

| 门禁 | 结果 |
|---|---:|
| P0-7B 聚焦行为契约 | 7/7 PASS |
| 生成器完整发现集 | 20/20 PASS |
| 服务契约发现集 | 90/90 PASS |
| `pyproject` 声明套件 | 109 passed / 1 环境预检 skip / 73 subtests passed |
| Python 语法编译 | PASS |
| Pyright | 0 errors / 0 warnings / 0 informations |
| 固定时间戳隔离构建 | 1374 Skills / 25 域 / 15347 有效边 |
| 生成文件 | 1563 文件 / 1538 HTML / 106267643 bytes |
| 内部链接 | 86726 引用 / 0 缺失 |

`pyproject` 套件已真实执行完成，但 `paper2skills-code` 的环境预检因缺少 `matplotlib` 与 `openai` 跳过重型模板测试；因此不能把这个绿色结果扩写为“所有代码模板依赖矩阵已验证”。

构建摘要：

- generator SHA-256：`b0de4f916612c61411cdd510a76ffe38386353e2c9a60a4c5fdd25cfc24a7a7f`
- evidence audit SHA-256：`184b6e76def0d768bd826771439d1d2dc6d1ef6acff428ff3c5fdba175887756`
- build report SHA-256：`c1584b3fac4f77bb6eeb3669a0509cae29a03826a271f85818ebec0798b26ccc`
- 隔离产物：`/tmp/p2s-p0-7b-rebuild.urOdal/playbook`

## 6. 浏览器验收

真实 Chromium、桌面 1280×900 与移动端 390×844：

- 所验页面横向溢出均为 0；
- Skills 索引共 1374 张卡，嵌套交互控件为 0；
- 搜索“广告归因”得到 6 条结果，首条具备完整搜索证据契约；
- `pb-attribution-unification` Playbook scope 可见且状态为待企业数据验证；
- `sol-ads-organic-synergy` 与 Solution 索引 scope 可见；
- 首页事实契约可见，移动端 consent reserve 为 158px；
- 请求清单仅包含 `127.0.0.1:18771` 静态资源，没有外部 HTTP(S) 请求；
- 唯一控制台噪音为本地 `favicon.ico` 404，不是应用脚本错误。

截图：

- `.playwright-cli/page-2026-08-15T16-42-53-946Z.png`：桌面搜索证据预览；
- `.playwright-cli/page-2026-08-15T16-43-41-551Z.png`：移动搜索与 Skill 卡；
- `.playwright-cli/page-2026-08-15T16-44-54-094Z.png`：移动 Playbook scope；
- `.playwright-cli/page-2026-08-15T16-46-17-302Z.png`：桌面 Solution 索引 scope；
- `.playwright-cli/page-2026-08-15T16-47-00-116Z.png`：桌面首页契约。

## 7. 为什么完整 P0-7 仍为 IN_PROGRESS

对 1538 个生成 HTML 做全量 token 扫描后，发现 38 个“含商业/时效数值且没有任何 evidence scope”的候选页面：

- 32 个 Workflow 页面；
- `ai-roadmap.html`；
- 5 个需人工语义复核的页面：`chat.html`、`domains/index.html`、`playbooks/progress.html`、`pricing.html`、`privacy.html`。

该扫描是候选库存，不把每个命中都自动判成缺陷；但 32 个 Workflow 和 AI 路线图包含大量决策性数字，足以阻止完整 P0-7 关闭。详细路径见 `gate-summary.json`。

下一独立批次应为 P0-7C：先治理 32 个 Workflow 与 AI 路线图，再逐页人工复核另外 5 个候选页面。

## 8. 性能与权限边界

- 隔离站点约 104M；`evidence-audit.json` 约 6.2M，`playbook-data.js` 约 8.5M，Skills 索引约 2.2M。当前功能门禁通过，但体积已登记到既有 P1 性能预算，不能声称性能已验收。
- 本批没有安装或下载依赖，没有 SSH、生产请求、部署、重启、角色修改、数据库写入、飞书发送、GA 激活、凭据读取或客户数据读取。
- 生产状态没有被本批重新验证或改变。
