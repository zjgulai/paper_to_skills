# P0-7A 内容声明与证据治理本地候选回执

- 执行时间：`2026-08-15T23:54:09+08:00`
- 决策：`PASS_WITH_L2_LABEL`
- 证据等级：`L2-fixture-or-dry-run`
- 完整 P0-7：`IN_PROGRESS`
- GA / 部署：`NO-GO / NOT AUTHORIZED`
- VCS 边界：当前工作区没有 `.git`，不提供提交、分支、dirty 或 exact-head 声明

## 1. 本批交付

1. 新增共享声明契约 `paper2skills.statement.v1`，统一输出：
   - 声明类型：事实 / 推断 / 假设 / 示例；
   - 验证状态：已核验 / 待复核 / 待企业数据验证；
   - 来源与适用边界；
   - 商业数字缺失样本、基线、时间窗、币种或计算方法时自动失败关闭。
2. Skill 详情、Agent 能力目录及成熟度暂停页均使用同一声明组件。
3. Agent 卡片使用紧凑可展开变体，来源与边界仍可查；Agent 演示输出继续不发布，在线分析继续失败关闭。
4. 每次全站构建生成 `assets/evidence-audit.json`，以确定性分层抽样检查 30 条 Agent/Skill 商业声明。
5. `build-report.json` 增加 `evidence_governance` 摘要，不把“可追溯”误写为“商业结果已验证”。

## 2. TDD 回执

首轮 RED：

- 6 个聚焦测试中，共出现 5 个缺失 API error 与 3 个真实页面契约 failure；
- 精确缺口为 `render_evidence_statement`、`build_commercial_claim_audit`、`write_commercial_claim_audit` 不存在，Skill / Agent / 成熟度页面没有共享契约标记。

首轮 GREEN：`6/6 PASS`。

视觉审查发现 Agent 卡片常显来源与边界导致组件高度为 `216px`。新增紧凑变体测试后得到第二轮 RED：

```text
TypeError: render_evidence_statement() got an unexpected keyword argument 'compact'
```

最小修复后聚焦测试为 `7/7 PASS`；最终生成器发现集为 `13/13 PASS`。

## 3. 机器抽检结果

生成资产：`assets/evidence-audit.json`

- schema：`paper2skills.commercial-claim-audit.v1`
- 抽样：30 条，其中 Agent 10 条、Skill 20 条
- 类型 / 来源 / 状态 / 适用边界可定位：`30/30`
- 商业元数据完整：`0/30`
- 保持“待企业数据验证”：`30/30`
- 结果：`pass_with_pending_validation`
- 隔离构建资产 SHA-256：`b6da946dca6ffe419f8b2dfa99e11d4ae8e0f3fa06a193b03b872f188b0dccd9`

这里通过的是声明追溯契约，不是 ROI、成功率、客户效果或商业价值真实性。

## 4. 新鲜验证

| 门禁 | 结果 |
|---|---:|
| 共享声明聚焦测试 | 7/7 PASS |
| 生成器完整发现集 | 13/13 PASS |
| 服务契约发现集 | 90/90 PASS |
| 完整 `pyproject` 套件 | COLLECTION BLOCKED；兼容 Python 3.12 路径仍缺 Matplotlib，3 项在收集阶段停止 |
| Python 语法编译 | PASS |
| Pyright | 0 errors / 0 warnings / 0 informations |
| 固定时间戳隔离全站构建 | 1374 Skills / 25 域 / 15347 有效边 |
| 生成文件 | 1563 |
| 内部链接 | 1538 HTML / 86726 引用 / 0 缺失 |
| 声明抽检 | 30/30 可追溯；0/30 商业元数据完整 |
| 浏览器视口 | 1280×900、390×844；四页横向溢出均为 0 |
| Agent 紧凑组件 | 26/26；桌面 122px、移动 107px |

隔离构建位于 `/tmp/p2s-p0-7-final-build.wUA9cV/playbook`，没有手工修改仓库 `playbook/`。

### 完成级全仓测试边界

完整 `pyproject` 套件没有获得 PASS，不能并入上面的局部通过结论：

1. 仓库旧虚拟环境的 Python 3.14 解释器路径已经失效；改用本机 Python 3.14 并混合旧环境包时，收集阶段出现 12 项错误，根因包括 macOS 拒绝加载 NumPy C 扩展，以及 Python 3.14/3.12 PyTorch 二进制不匹配。
2. 随后使用现有 Homebrew Python 3.12 与其同版本 NumPy、Pandas、PyTorch、scikit-learn 和 SciPy，仅追加旧环境中的纯 Python `pytest` 运行器；收集错误缩小为 3 项，均因该 3.12 环境没有兼容 Matplotlib。
3. 在 `/tmp` 创建的临时、启用 system-site-packages 的 3.12 环境中尝试 `uv --offline` 解析 `pytest` 与 `matplotlib`，解析器明确返回 Matplotlib 不在可用缓存中。没有联网、下载或修改仓库依赖，也没有通过跳过测试或伪造模块把该门禁改写为通过。

因此，本回执只证明 P0-7A 的聚焦测试、服务回归、受控构建、链接与浏览器契约通过；仓库完整 `pyproject` 套件状态为环境收集阻塞。

## 5. 事实、推断与未完成项

### 已验证事实

- 三类当前页面共享同一声明数据属性和可见标签。
- 缺少商业元数据的声明会显示“待企业数据验证”。
- 30 条确定性样本都能定位类型、来源、状态与适用边界。
- Agent 仍无 `DEMO_DATA`、`/api/agent` 请求或在线执行入口。

### 项目推断

- 共享组件能降低不同页面各自定义可信度口径的风险。
- 紧凑可展开形式在保留追溯信息的同时，更适合能力目录扫描。

### 未完成 / 不支持的声明

- 本批没有证明全站所有历史商业声明均已迁移；首页旧模块、索引卡、搜索预览、Playbook、Solution 与历史静态文案仍需后续分批治理。
- `0/30` 商业声明具备完整样本、基线、时间窗、币种与计算方法，因此不能称为已验证商业结果。
- 纯静态浏览器环境的 `/api/capabilities` 返回 404；生产服务状态未在本批检查。
- Skill 雷达图仍依赖 jsDelivr 的 Chart.js 与 D3；本地验收主动阻断两项外部请求，记录到预期的 `net::ERR_FAILED`，不声称离线图表可用。
- 本批不证明生产发布、用户采用、ROI、SLA、企业试点或 GA 就绪。

## 6. 授权边界

本批没有部署、SSH、生产请求、角色变更、数据库写入、Provider 调用、飞书同步、外部消息或凭据读取。只生成本地源码、测试、文档与 `/tmp` 隔离构建证据。
