# P0-7C Workflow、AI 路线图与残余页面证据治理回执

## 1. 门禁结论

- P0-7C：`PASS_L2_LOCAL_SCOPED`
- 完整 P0-7：`IN_PROGRESS_PENDING_COMMERCIAL_METADATA`
- 生产、部署、GA、飞书与企业试点：`未验证 / 未授权 / 未执行`
- VCS：当前目录没有 `.git`，不提供提交、分支、dirty 或 exact-head 声明

本批完成既定的 32 个 Workflow、`ai-roadmap.html` 和 5 个残余候选页治理；全量构建又发现并补齐 `topics/index.html`、`workflows/index.html` 两个抽样遗漏索引页。页面级 scope 已闭合，但 4478 条量化声明仍缺少商业元数据，因此不能把完整 P0-7 写成完成，更不能把量化内容写成事实或客户结果。

## 2. 实现结果

1. 全量声明账本升级为 `paper2skills.commercial-claim-audit.v3`：
   - 读取 Workflow YAML 时保留精确仓库相对来源路径；
   - 逐项登记 description、outcome、step context、branch condition、branch/direct Skill role；
   - 971 条 Workflow 声明全部有唯一 claim ID、来源、边界和页面 statement ID；
   - 其中 242 条量化声明全部失败关闭为“待企业数据验证”。
2. 32 个 Workflow 详情页统一增加 `workflow:<id>:commercial-scope`，明确阈值、时效、收益与 Skill 角色只是配置候选。
3. `ai-roadmap.html` 切换为证据复核暂停页：
   - 当前公开渲染不再出现“真实 A/B/匿名客户案例”、`GMV +13%`、岗位替代和精确 ROI 话术；
   - 旧渲染器只保留为源码级未验证 archive，不进入当前生成路径；
   - 恢复发布前明确要求样本、基线、时间窗、币种、方法与来源。
4. 5 个逐页语义处置：
   - `chat.html`：ROI 只出现在禁用问题示例中，增加失败关闭能力契约；
   - `domains/index.html`：ROAS 是分类标签，增加受控构建 taxonomy 边界；
   - `playbooks/progress.html`：百分比来自当前浏览器 localStorage，明确不代表服务端执行或业务结果；
   - `pricing.html`：增加当前能力/试点边界，明确不是合同、固定报价或 SLA；
   - `privacy.html`：应用级保留规则绑定源码契约，并明确不覆盖尚无生产回执的基础设施日志。
5. 新增 `paper2skills.residual-metric-audit.v1`：
   - 扫描全部生成 HTML 的可见文本；
   - 排除 script、style、template 与 svg 中的代码 token；
   - 任一含量化可见文本但没有 `paper2skills.statement.v1` 的页面都会让构建失败；
   - 生成机器可读 `assets/evidence-residual-audit.json`。

## 3. TDD 与构建级 RED

### 初始 RED

新增 7 项行为契约，结果为 4 failures + 3 errors，精确命中：

- Workflow 来源路径和页面 scope 缺失；
- 审计器仍只接受四类输入且 schema 为 v2；
- AI 路线图仍公开旧客户/ROI 叙事；
- 5 个语义页缺少可见 scope；
- 残余 metric 扫描器不存在。

最小实现后 7/7 转为 GREEN。

### 固定时间戳全站构建 RED

首轮真实构建因 `topics/index.html`、`workflows/index.html` 没有 page scope 而失败关闭。检查命中 token 后确认它们主要来自相邻索引文本和 ROI 分类，但仍应具备页级解释边界。新增 1 项回归契约先得到 RED，再补两个最窄索引 scope；最终证据契约发现集 22/22 GREEN。

## 4. 新鲜声明与残余审计

| 指标 | 新鲜结果 |
|---|---:|
| 声明总数 | 7725 |
| 可追溯 | 7725/7725 |
| Workflow 声明 | 971 |
| Workflow 量化声明 | 242 |
| 全站量化声明 | 4478 |
| 商业元数据完整 | 0/4478 |
| 待企业数据验证 | 4478 |
| 待人工复核 | 3238 |
| 已核验本地契约事实 | 9 |
| 页面 statement scope | 4248 |
| 生成覆盖 | 4248/4248 |
| 生成 HTML | 1538 |
| 含量化可见文本页面 | 1532 |
| 未加 scope 的量化页面 | 0 |

审计结论为 `pass_with_pending_validation`。它证明声明可追溯、状态失败关闭、页面有解释边界；不证明 4478 个量化数字为真。

## 5. 新鲜验证矩阵

| 门禁 | 结果 |
|---|---:|
| P0-7C 最终证据契约 | 22/22 PASS |
| 生成器完整发现集 | 28/28 PASS |
| 服务契约发现集 | 90/90 PASS |
| `pyproject` 声明套件 | 109 passed / 1 环境预检 skip / 73 subtests passed |
| 本批 3 个变更文件定向 Pyright | 0 errors / 0 warnings / 0 informations |
| 仓库级 Pyright 当前状态 | 2705 errors / 5 warnings，不能写成全仓绿色 |
| Python 语法编译 | PASS |
| 固定时间戳隔离构建 | 1374 Skills / 25 域 / 15347 有效边 |
| 第二次同时间戳重建 | 与第一次逐文件字节一致 |
| 生成文件 | 1564 文件 / 1538 HTML / 110247591 bytes |
| 内部 `href/src` | 74363 引用 / 0 缺失 |

`pyproject` 套件中的 1 个 skip 仍是代码模板环境预检；缺少的重型依赖矩阵不能被本批绿色结果覆盖。仓库级 Pyright 的错误分布在历史 artifacts、缺依赖 MAS、旧工具和损坏脚本等大量非本批文件；本回执不判断其引入时间，也不把定向 0 错误扩写为全仓 0。

构建摘要：

- SOURCE_DATE_EPOCH：`1786838400`；
- generator SHA-256：`3aa5e6df4ab6b26fe3e95c4cc03c748e40ee63d098089ac8419e854d6f93b42a`；
- evidence audit SHA-256：`00b941cdb123009bbc7e918b59caf6b2df3ec24e36bffa0d1a14f11e43bc0e84`；
- residual audit SHA-256：`2016955cc7a621a550b582f0196d9d8f43f1bffa1b902361433a77a4863873ef`；
- build report SHA-256：`2bb81bbdcd51b812fe93ae797e29f2f1112dbb16f9a21ae844486e1b58a257b4`；
- 隔离产物：`/tmp/p2s-p0-7c.WwCRPy/playbook`。

## 6. 真实浏览器验收

使用本地 Playwright Chromium headless shell；所有 HTTP(S) 请求先经过拦截，仅允许 `127.0.0.1:8769`。`chat.html` 所需的同源 `/api/capabilities` 用本次生成的 `assets/capabilities.json` 原样回填；没有调用真实服务。

- 桌面 1440×1000：AI 路线图、一个 Workflow 和 7 个残余/索引页，共 9 项；
- 移动 390×844：AI 路线图与 Workflow，共 2 项；
- 11/11 scope 唯一且可见；
- 最大横向溢出 0px；
- 控制台错误 0、page error 0；
- 外部 HTTP(S) 尝试 0；
- AI 路线图旧硬声明 0 命中；Workflow 显示“待企业数据验证”。

首轮静态服务器检查曾因没有 `/api/capabilities` 产生一个本地 404；这是测试服务器能力缺口，没有外联。正式验收通过生成的能力真值原样回填后重跑为全绿，服务器随后已停止。

截图及 SHA-256：

- `/tmp/p2s-p0-7c.WwCRPy/screenshots/ai-roadmap-desktop.png` — `cfc760ef7dc3404d1bcde3352bb50a47aaacb122c32a5d2b9b7eac9048c8bd05`；
- `/tmp/p2s-p0-7c.WwCRPy/screenshots/ai-roadmap-mobile.png` — `2d63527d780bdf0742a3aab51024dda7fb4f49d0a97a670dc1b7f607cbf82085`；
- `/tmp/p2s-p0-7c.WwCRPy/screenshots/workflow-mobile.png` — `f3c08a951e34bf54ee63c7aa0cc57666ae6223cdaf59fabd6874ff630174751b`。

## 7. 事实、推断与不确定项

### 已证事实

- 当前本地生成器对 1538 个 HTML 全量执行可见文本 metric 扫描，未发现未加 page scope 的量化页面。
- 32/32 Workflow 详情页存在 `workflow:<id>:commercial-scope`。
- 当前 `ai-roadmap.html` 不再渲染旧版精确 ROI、真实客户和岗位替代话术。
- 4248/4248 声明 scope 在实际生成页面中可解析。

### 合理推断

- 页面级 scope 与全量账本显著降低了用户把示例数字误读为已验证结果的风险。
- `topics/index.html` 和 `workflows/index.html` 的部分 token 命中来自相邻可见文本，但补充页级边界比维护隐式豁免更可审计。

### 仍不确定或未通过

- 4478 条量化声明没有样本、基线、时间窗、币种和计算方法，真实性与适用性均未验证。
- 当前审计证明页面级覆盖，不证明每个自然语言句子的语义分类绝对正确。
- 生产页面、生产路由、真实角色、真实 GA/飞书行为和企业数据未在本批读取或验证。
- 仓库级 Pyright 当前不是绿色；本批只证明变更文件定向 0 错误。

## 8. 下一门禁

下一独立批次建议为 P0-7D：对 4478 条量化声明执行可审计处置——有可复现证据的补齐样本、基线、时间窗、币种、方法和来源；没有证据的删除精确数字或继续保持待验证，禁止直接晋级为事实。

P0-7D 未开始，也不授权部署、生产访问、客户数据读取或企业角色变更。

## 9. 权限与副作用边界

本批没有安装或下载依赖，没有 SSH、生产请求、部署、重启、角色修改、数据库写入、飞书发送、GA 激活、模型/供应商调用、凭据读取或客户数据读取。本地 HTTP 服务器和 Chromium 进程均已停止。
