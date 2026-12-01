# P0-7E-G2 智能补货断货率证据包填写说明

当前状态：`TEMPLATE_READY_L0_NO_BUSINESS_EVIDENCE`  
目标声明：`workflow:wf-a:outcomes:2`  
目标文本：`断货率从 8% 降至 3%，减少丢单损失`

## 1. 边界

本目录只提供脱敏汇总 JSON 模板与本地校验入口，不包含真实业务数据，也不构成 L4 证据。模板通过只证明结构正确；填充后的文件通过也只证明本地结构、公式和门槛检查完成，不能自动证明数据真实、授予 L4、改写注册表、部署网站或把声明升级为事实。

本批只复核“单一历史批次中断货率约 8% 降至约 3%”。“减少丢单损失”没有金额证据，继续保持未量化推断。通过后声明类型仍是 `example`，不得写成普遍效果或因果事实。

### 合成填写示例

[`stockout-l4-evidence.synthetic-draft.json`](stockout-l4-evidence.synthetic-draft.json) 是由 Codex 按本页方法契约填写的完整**合成演示**，数值来自结构测试用例，不来源于业务系统。它固定标记为 `synthetic_example_not_admissible`，没有数据抽取回执、人工脱敏回执或 business owner 批准；在 evidence 模式下必须返回 `BLOCKED_EVIDENCE_GATE`，不得计算 SHA、写入商业证据注册表或作为 L4/客户证据引用。

禁止写入以下内容：

- SKU、ASIN、订单或客户标识；
- 姓名、邮箱、手机号或其他客户 PII；
- token、密码、私钥、access key、credential 或 `.env` 内容；
- 小时级原始记录、订单明细或未脱敏业务导出。

校验器只能阻断敏感字段形状和不合规结构，不能证明自由文本中绝对不存在敏感信息。因此，`human_sanitization_review_reference` 与 business owner 人工复核仍是强制门禁。

## 2. 已锁定的方法契约

| 项目 | 固定值 |
|---|---|
| owner | `business_owner` |
| 指标 | `stockout_sku_days / active_sku_days` |
| 断货判定 | 当地业务日内可售/ATP 库存连续 `≤ 0` 至少 12 小时 |
| active SKU-day | 计划正常销售且具备销售资格 |
| 排除 | 预售前、计划停售、永久下架、合规封禁、主动暂停、库存数据中断 |
| 主分析 | 按上线前确定的 rollout assignment |
| 辅分析 | 采用率 ≥80% 的 per-protocol 人群 |
| 设计 | 匹配对照 + 前后比较；报告 DiD，但不升级为因果表述 |
| 窗口 | 前 8 周 + 稳定期 2 周 + 后 8 周；稳定期不计效果 |
| 时区 | 各 marketplace 的 IANA 当地时区 |
| 精确分层 | marketplace、channel、category、lifecycle stage |
| 连续匹配变量 | 实施前销量、断货率、补货提前期 |
| 平衡门槛 | 每项复算 `|SMD| ≤ 0.10` |
| 样本保留 | treatment 匹配后保留率 ≥80% |
| 数据完整性 | 每个汇总单元小时记录覆盖率 ≥99%；两组缺失率差 ≤0.5pp |
| 缺失处理 | 不插补；数据中断 SKU-day 不进断货率分母，但必须进入覆盖率期望量 |
| 结果不匹配 | 原声明保持 pending；任何新数字重新取得 owner 批准 |

## 3. 文件与安全填写流程

1. 保留 [`stockout-l4-evidence.template.json`](stockout-l4-evidence.template.json) 不变，用 template 模式验证基线。
2. 在仓库外从真实业务数据计算组级汇总；不要把原始数据复制到本仓库。
3. 复制模板为一个新的、明确标记为 sanitized 的 JSON；只填写本说明列出的汇总值。
4. 完成脱敏人工复核后填写 `privacy.human_sanitization_review_reference`。
5. 数据抽取完成后填写 `provenance.extraction_completed_at`；business owner 审阅完整证据后再填写批准时间和批准引用。批准时间不得早于抽取完成时间。
6. 先运行 evidence 模式。只有输出 `PASS_READY_FOR_OWNER_REVIEW` 才能进入独立注册表准入复核。
7. 不要手工填写 SHA-256。注册登记时对最终、不可再修改的证据文件重新计算哈希；之后文件任何字节变化都会使注册表失败关闭。

模板自检：

```bash
python3 paper2skills-skills/playbook-generator/scripts/validate_stockout_l4_evidence.py \
  artifacts/p0-7e-stockout-l4-evidence-template-2026-08-21/stockout-l4-evidence.template.json \
  --mode template
```

填充文件复核：

```bash
python3 paper2skills-skills/playbook-generator/scripts/validate_stockout_l4_evidence.py \
  <repository-relative-sanitized-evidence.json> \
  --mode evidence
```

空模板在 evidence 模式必须返回退出码 `2` 和 `BLOCKED_EVIDENCE_GATE`；这是正确的失败关闭行为。

## 4. 动态字段填写

### 4.1 claim 与批准

- `owner_approved_at`：带时区的 ISO-8601 时间。
- `owner_approval_reference`：可复核的内部批准引用；不要填个人信息或秘密。
- `sanitized_no_secrets_no_customer_pii`：只有人工确认后才能设为 `true`。
- 不得改动 `claim_id`、`validated_scope`、owner role、目标证据等级或币种边界。

### 4.2 时间窗

填写 `rollout_date` 及三个窗口的精确 ISO 日期。要求：

- `pre_start` 至 `pre_end` 恰好 56 个自然日；
- `stabilization_start` 等于 `rollout_date`，稳定期恰好 14 日；
- `post_start` 至 `post_end` 恰好 56 日；
- 三个窗口连续、无重叠、无缺口；
- `data_as_of_date` 不早于 `post_end`。

`marketplace_timezones` 每个市场组填写一行，只使用脱敏组名和有效 IANA 时区，例如结构为：

```json
{
  "market_group": "<sanitized-market-group>",
  "iana_timezone": "<IANA-timezone>"
}
```

### 4.3 样本与匹配平衡

样本只填数量和组级描述，不填 SKU 清单。`matching.balance` 的每个协变量都必须填写：

- treatment 均值与标准差；
- control 均值与标准差；
- 业务侧报告的绝对 SMD。

校验器使用

`abs(treatment_mean - control_mean) / sqrt((treatment_sd² + control_sd²) / 2)`

独立复算 SMD。报告值与复算值误差超过 `0.000001`，或任一复算 SMD 大于 `0.10`，均失败关闭。

### 4.4 outcomes

`primary_rollout_assignment` 和 `secondary_per_protocol` 分别填写。每个人群必须覆盖：

`每个 market_group × treatment/control × pre/post`

每个汇总单元结构如下；占位符不是有效证据：

```json
{
  "market_group": "<same-sanitized-market-group>",
  "arm": "<treatment-or-control>",
  "period": "<pre-or-post>",
  "stockout_sku_days": "<non-negative-integer>",
  "active_sku_days": "<positive-integer>",
  "eligible_sku_days_before_data_outage": "<positive-integer>",
  "expected_hourly_records": "<positive-integer>",
  "observed_hourly_records": "<non-negative-integer>"
}
```

`eligible_sku_days_before_data_outage` 是发生数据中断排除前的合格 SKU-day。`expected_hourly_records` 必须按该值计算，不能按排除后的 `active_sku_days` 计算，否则完整中断日会被隐藏。

## 5. 校验结果解释

| 结果 | 可以声称 | 不能声称 |
|---|---|---|
| `PASS_TEMPLATE_CONTRACT` | 空模板结构符合本批协议 | 存在业务证据、结果成立或 L4 已通过 |
| `BLOCKED_EVIDENCE_GATE` | 已识别出必须修复的结构/方法/数据质量问题 | 原声明已复现 |
| `PASS_READY_FOR_OWNER_REVIEW` | 脱敏汇总通过本地结构和公式复核，可进入 owner/注册表独立准入 | 自动 L4、因果效果、普遍效果或丢单金额 |

即使填充文件通过，注册表仍需单独校验仓库相对路径、最终 SHA-256、owner 元数据一致性和 `L4-authorized-live` 准入。校验器不会写入 [`commercial_claim_evidence.json`](../../paper2skills-skills/playbook-generator/scripts/config/commercial_claim_evidence.json)。
