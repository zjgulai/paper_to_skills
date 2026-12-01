# P0-7E-G2A 智能补货断货率 L4 证据包骨架回执

执行时间：2026-08-21 00:39 +08:00  
本地门禁：`PASS_L2_LOCAL_TEMPLATE_GATE`  
父门禁：`BLOCKED_SANITIZED_AGGREGATE_AND_FINAL_OWNER_APPROVAL_REQUIRED`  
完整 P0-7：`IN_PROGRESS_PENDING_REPRODUCIBLE_COMMERCIAL_EVIDENCE`

## 1. 结论

首批精确声明已锁定为 `workflow:wf-a:outcomes:2`，安全留空的单一 JSON 模板、方法/数据质量校验器、CLI、准入集成和行为测试已完成。模板当前为 `template_unfilled`，业务结果行数为 0，注册表条目仍为 0，4478 条量化声明仍全部 pending，0 条进入 `verified_with_metadata`。

因此仅 P0-7E-G2A 本地模板门禁完成；P0-7E-G2、P0-7E 和完整 P0-7 均未完成。本回执不证明断货率真的从 8% 降至 3%，不证明因果效果，不证明丢单金额，也不授予 L4。

## 2. 实际改动

1. 新增 `paper2skills.stockout-l4-evidence.v1` 空白模板，只接受 marketplace/arm/period 组级汇总。
2. 固化 business owner 已确认的方法：SKU-day、连续无可售库存 12 小时、8+2+8 周、marketplace 当地时区、匹配对照、主分析 rollout assignment、辅分析采用率 ≥80%。
3. 校验器从分子/分母复算 treatment/control 前后断货率与 DiD；按整数百分点 half-up 规则判断是否复现显示值 8%→3%。
4. 校验器从两组均值和标准差独立复算三项 SMD，要求报告值一致且 `|SMD| ≤ 0.10`；treatment 匹配样本保留率要求 ≥80%。
5. 每个汇总单元小时记录覆盖率要求 ≥99%，两组缺失率差 ≤0.5pp；`eligible_sku_days_before_data_outage` 防止把完整数据中断日先排除后伪造高覆盖率。
6. owner 批准时间必须晚于证据抽取；注册表 owner role、时间、批准引用、脱敏确认和等级必须与哈希绑定的证据文件一致。
7. 结果不匹配、方法常量漂移、窗口错误、覆盖率不足、敏感字段形状或注册表绕过均失败关闭。
8. 更新 owner 输入契约与商业执行 TODO，将 G2 拆为已完成 G2A 和仍阻塞的 G2B。

## 3. TDD 证据

基线生成器测试为 40/40 PASS。

第一轮 RED：

- 新证据契约因 `stockout_l4_evidence.py` 不存在而在 `setUpClass` 报错；
- 现有注册表 loader 对目标 claim 的任意 JSON 只校验路径与哈希，新增绕过测试为 1 FAIL。

第一轮 GREEN：9 项证据契约和 6 项准入契约全部通过。

自审后第二轮 RED：发现上报 SMD 不可独立复算、完整数据中断可被分母排除、owner 元数据未与哈希证据绑定；强化契约得到 7 FAIL / 1 ERROR。

第二轮 GREEN：13/13 证据契约通过；有效目标证据 fixture 可进入注册表结构复核，owner 元数据不一致与方法绕过均被阻断。fixture 只证明代码行为，不是业务证据。

## 4. 新鲜验证

| 验证项 | 结果 |
|---|---:|
| 生成器完整发现集 | 54/54 PASS |
| 服务契约发现集 | 90/90 PASS |
| `pyproject` 收集 | 110 tests |
| `pyproject` 执行 | exit 0；109 passed / 1 环境预检 skip |
| 变更文件定向 Pyright | 0 errors / 0 warnings / 0 informations |
| Python 语法编译 | PASS |
| 空模板 template 模式 | `PASS_TEMPLATE_CONTRACT` / L0 |
| 空模板 evidence 模式 | `BLOCKED_EVIDENCE_GATE` / exit 2 |
| 固定时间双构建 | 1564/1564 文件逐字节一致 |
| 构建摘要 | 1374 Skills / 25 域 / 15347 有效边 |
| 商业审计 | 4478 metric / 4478 pending / 0 verified_with_metadata |
| TODO 本地链接 | PASS |

固定时间双构建位于 `/tmp/p2s-p0-7e-g2a.QNI1Nq/`。临时构建只用于本地验证，没有覆盖 `playbook/`。

## 5. 事实、推断与未验证项

### 已确认事实

- 模板没有 owner 批准时间、outcome 行或业务数值，且不是 symlink。
- 空模板在 template 模式通过，在 evidence 模式失败关闭。
- 精确 claim 的 L4 注册表加载现在强制执行方法和数据质量校验。
- 当前受控注册表 schema 仍为 v2，条目数为 0。
- 新文件未发现 PEM private-key 标记；未读取任何业务原始文件、秘密或客户数据。

### 合理推断

- SMD 复算、完整中断覆盖与 owner 元数据绑定降低了伪造或误登记商业结果的风险。
- 这些校验提高结构与计算可审计性，但不能单独证明上游数据真实、样本代表整体或补货流程造成结果变化。

### 未验证或阻塞

- 未取得真实脱敏组级汇总、精确日期、marketplace 时区映射、匹配统计或 outcome 分子/分母。
- 未取得基于最终证据文件的 business owner 批准时间与批准引用。
- 未计算最终证据 SHA-256，未创建注册表条目，未晋级声明。
- 未做浏览器验收，因为本批没有用户可见页面改动。
- 工作区没有 `.git` 元数据，不能提供 branch、commit、diff 或 merge 回执。

## 6. 下一门禁 P0-7E-G2B

业务侧需在仓库外从真实数据生成脱敏汇总，按照 [`README.md`](README.md) 填写新 JSON。必须先通过 `--mode evidence`，再由 business owner 审阅最终文件并提供批准引用；之后才能计算最终哈希并进行独立注册表准入。任一门槛失败时，原声明继续 pending，不通过改窗口、样本或阈值迎合 8%→3%。

## 7. 权限与副作用

本批只写入本地模板、校验代码、测试和治理文档。没有业务原始数据读取、注册表 claim 写入、商业状态变化、生产访问、SSH、部署、外部发送、网络业务调用、秘密/客户 PII 读取、依赖安装、commit 或 merge。

