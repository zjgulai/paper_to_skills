# P0-7D 量化声明可审计处置回执

执行日期：2026-08-16  
门禁结果：`PASS_L2_LOCAL_DISPOSITION_GOVERNANCE`  
父门禁：`IN_PROGRESS_PENDING_REPRODUCIBLE_COMMERCIAL_EVIDENCE`

## 1. 结论

P0-7D 的本地治理目标已完成：`paper2skills.commercial-claim-audit.v4` 对 4478/4478 条量化声明记录显式处置，未处置为 0。受控商业证据注册表当前为空，因此 4478 条全部保持 `retain_pending_validation`，0 条 `verified_with_metadata`，没有把缺证据的内容直接晋级为事实。

这不是商业数字真实性通过。完整 P0-7 仍未关闭；真实性与适用性继续等待内容/业务 owner 提供脱敏、可复现的证据或删除精确数字。

## 2. 实际改动

1. 将商业证据必填字段从 5 项扩展为 6 项：样本、基线、时间窗、币种、计算方法、独立证据来源。
2. 新增 `commercial_claim_evidence.json` 受控注册表；注册表只能提供上述证据字段，不能覆盖 `type` 或 `status`。
3. 全量账本升级为 v4；每条声明包含：
   - `commercial_disposition`；
   - `disposition_reason`；
   - `next_required_evidence`。
4. 新增失败关闭校验：
   - 部分元数据不能晋级；
   - 缺证据但标为 `verified` 会直接失败；
   - 未知 `claim_id` 会直接失败；
   - 非量化声明不得挂商业证据；
   - 完整元数据只改变验证状态，不把 `example` / `inference` 改写为 `fact`。
5. 共享可见声明组件现在明确显示“证据来源”缺口。

## 3. TDD 证据

新增 6 项行为契约后先运行聚焦测试，得到 2 failures + 4 errors：

- v3 尚未升级为 v4；
- builder 不接受 `commercial_evidence`；
- 不存在处置 validator；
- 不存在证据注册表 loader；
- 未知 claim ID 未失败关闭；
- 缺证据的直接晋级未被拒绝。

最小实现后，同一聚焦套件 6/6 GREEN；完整生成器套件 34/34 GREEN。

## 4. 新鲜全量审计

| 指标 | 结果 |
|---|---:|
| 声明总数 | 7725 |
| 可追溯 | 7725/7725 |
| 量化声明 | 4478 |
| 已显式处置 | 4478/4478 |
| 未处置 | 0 |
| `retain_pending_validation` | 4478 |
| `verified_with_metadata` | 0 |
| 元数据完整 | 0 |
| 量化声明类型 | 2858 示例 / 1620 推断 / 0 事实 |
| statement scope | 4248/4248 |
| 量化可见页面 | 1532/1532 有 scope |

按页面来源分布：Agent 31、Playbook 502、Skill 3520、Solution 183、Workflow 242。六个必填商业证据字段各缺失 4478 次；受控注册表条目为 0。

## 5. 新鲜验证矩阵

| 门禁 | 结果 |
|---|---:|
| P0-7D 聚焦行为契约 | 6/6 PASS |
| 生成器完整发现集 | 34/34 PASS |
| 服务契约发现集 | 90/90 PASS |
| `pyproject` 声明套件 | 109 passed / 1 环境预检 skip / 73 subtests passed |
| 变更文件定向 Pyright | 0 errors / 0 warnings / 0 informations |
| 仓库级 Pyright 当前状态 | 2705 errors / 5 warnings / 0 informations |
| Python 语法编译 | PASS |
| 固定时间隔离构建 | 1374 Skills / 25 域 / 15347 有效边 |
| 第二次同时间戳重建 | 与第一次逐文件字节一致 |
| 生成文件 | 1564 文件 / 1538 HTML / 113164 KiB |
| 内部引用 | 86698 / 0 缺失 |

`pyproject` 套件中的 1 个 skip 原文为：`Missing code-template dependencies: matplotlib, numpy, openai, scipy, sklearn. Install paper2skills-code/requirements-lock.txt before running code-template tests.` 这批没有安装重型代码模板依赖，不能声称相关模板已验证。

项目旧 `venv/bin/pytest` 的 shebang 指向不存在的 `/Users/lute/project/paper_to_skills/venv/bin/python`。首次直接执行得到 `/opt/homebrew/opt/python@3.12/bin/python3.12: No module named pytest`；首次离线 `uvx` 运行又因 `ModuleNotFoundError: No module named 'yaml'` 停在收集阶段。最终使用本机缓存且强制 `--offline --with pyyaml` 的临时 runner 通过；没有修改项目依赖清单或 lockfile。

仓库级 Pyright 仍不是绿色。本回执只把变更文件的定向 0 错误作为本批证据，不把它扩写为全仓 0。

## 6. 固定构建与哈希

- `SOURCE_DATE_EPOCH=1786838400`；
- generator SHA-256：`0bfa5a6ac909cce34e4c39f703a070e4097003c31b7d19d3981f896aa28ab9c5`；
- evidence registry SHA-256：`e4049c4c0b74e98c2c8fa7dd43e80e0887f8f6aa2e7f01360b881feac2a38f86`；
- evidence audit SHA-256：`52293f06a7dc581df7e86de055b6849845cf50e4934a081b3f28dd586dcb1399`；
- residual audit SHA-256：`2016955cc7a621a550b582f0196d9d8f43f1bffa1b902361433a77a4863873ef`；
- build report SHA-256：`3bf8eaef2ae15d480770cb16f9d6684a013abd569cda0c4678ed0f91ae3e871f`；
- 隔离产物：`/tmp/p2s-p0-7d.mKbMId/build-a` 与 `build-b`。

## 7. 真实浏览器验收

使用 Playwright CLI 的本地 Chromium 会话访问 `127.0.0.1:8771`，检查 `Skill-3D-Bin-Packing-Optimization.html`：

- 桌面 1440×1000 与移动 390×844 均显示完整缺口文案：`样本、基线、时间窗、币种、计算方法、证据来源`；
- 两个视口横向溢出均为 0px；
- 移动端证据卡宽度 362px；
- console error / warning 为 0；
- 请求历史为 6 个 loopback 静态/数据请求，以及 2 个公共 CDN URL 尝试；后两者被 `https://**` 本地 route 命中。`route-list` 显示配置状态 451，但 CLI 请求历史显示空白 200，因此本回执只确认本地拦截规则存在，不声称具体响应状态码；
- 没有生产或客户系统访问。

首轮尝试用 `page.route()` 跨 CLI 命令保留条件回调，导致导航未到达本地服务器；该会话已关闭。正式验收改用 CLI 原生持久化 route 后通过。项目目录中由首轮产生的单个临时 snapshot 已删除，既有 `.playwright-cli` 文件未触碰；浏览器和本地 HTTP server 均已停止。

截图：

- `/tmp/p2s-p0-7d.mKbMId/screenshots/skill-evidence-desktop.png` — `751325c4986fea12565ce8149341486dbcd59f1c6a9fba0a4fa56cde09e86a09`；
- `/tmp/p2s-p0-7d.mKbMId/screenshots/skill-evidence-mobile.png` — `56bba81e76b7f55e1e68e9cb953ea5387452dd9a76c3cb0c53c457ccbafefa09`。

## 8. 事实、推断与不确定项

### 已证事实

- 当前本地 v4 账本对 4478/4478 条量化声明记录显式处置，未处置为 0。
- 当前证据注册表为空，4478 条全部保持待企业数据验证，0 条商业元数据完整。
- 当前量化声明均为示例或推断，没有量化声明被标成事实。
- 实际生成页面仍保留可见失败关闭文案，并新增独立证据来源缺口。

### 合理推断

- 显式处置和未知 ID/非法晋级门禁降低了未来批量补证时静默漏项或越级的风险。
- 空注册表比自动填充所谓行业均值更可信，但不会提升任何数字的真实性。

### 仍不确定或未通过

- 4478 条数字的真实性、适用范围与商业价值均未验证。
- 没有内容/业务 owner 提供的脱敏样本、基线、时间窗、币种、方法或独立证据来源。
- 仓库级 Pyright 当前仍有 2705 errors / 5 warnings。
- 生产页面、生产路由、真实角色、GA、飞书、客户数据和企业试点均未读取或验证。

## 9. 下一门禁

建议下一独立批次为 P0-7E：由内容/业务 owner 提供明确 `claim_id` 白名单与脱敏可复现证据，对一个有边界的小批次登记六字段并复核；没有证据的条目继续待验证或删除精确数字。P0-7E 需要新的 owner 输入与授权，不能从本批自动推断。

## 10. 权限与副作用边界

本批没有部署、SSH、生产请求、客户数据读取、凭据读取、角色修改、数据库写入、飞书发送、GA 激活、模型/供应商调用或依赖下载。离线 `uvx` 只使用本机缓存创建临时测试环境；项目依赖文件未变。
