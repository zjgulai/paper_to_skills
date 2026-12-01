# P0-7E owner 输入契约（v2）

P0-7E 只接收由内容或业务 owner 明确批准的小批次 `claim_id` 白名单，以及与每条声明一一对应的脱敏、可复现证据。不要在此文件或聊天中提供 secrets、token、密码、私钥、客户 PII 或未脱敏原始数据。

## 最小输入

请提供：

1. owner 角色：`content_owner` 或 `business_owner`；不需要个人敏感信息。
2. 带时区的批准时间与可追溯批准引用。
3. 精确 `claim_id` 白名单；不得用前缀、通配符或“全部”代替。
4. 每个 `claim_id` 的六项证据字段：
   - `sample`
   - `baseline`
   - `time_window`
   - `currency`
   - `method`
   - `evidence_source`
5. 证据等级：`L1-public-or-runtime`、`LO-S-synthetic`、`L2-fixture-or-dry-run`、`L3-production-read-only` 或 `L4-authorized-live`。
6. 明确确认证据已脱敏、不含 secrets 或客户 PII，并授权在本地只读复核。
7. 可定位的仓库相对证据文件；登记时由本地复核计算并绑定 SHA-256。

建议按下列结构提交；占位符不能作为真实证据：

```json
{
  "schema_version": "paper2skills.commercial-claim-evidence.v2",
  "claims": {
    "<exact-claim-id>": {
      "sample": "<sample definition and size>",
      "baseline": "<comparison baseline>",
      "time_window": "<start/end or observation window>",
      "currency": "<ISO 4217 code or not_applicable with reason>",
      "method": "<reproducible calculation method>",
      "evidence_source": "<repository-relative sanitized artifact#locator>",
      "owner_role": "content_owner",
      "owner_approved_at": "YYYY-MM-DDTHH:MM:SS+08:00",
      "owner_approval_reference": "<inspectable approval reference>",
      "sanitized_no_secrets_no_customer_pii": true,
      "evidence_grade": "<evidence grade>",
      "evidence_sha256": "<computed from the exact sanitized artifact>"
    }
  }
}
```

## 准入规则

- 缺任一 `claim_id`、owner 批准、六项证据字段、证据等级或哈希：拒绝进入受控注册表并保持 `retain_pending_validation`。
- `L1`、`LO-S`、`L2`、`L3` 可以记录但不能晋级商业 verified；只有满足全部准入条件的 `L4-authorized-live` 可以进入 `verified_with_metadata`，且不会把声明类型改成事实。
- 证据来源必须位于仓库根内，且可读取、可定位、SHA-256 一致；路径逃逸、哈希不一致、声明不一致或含敏感数据均失败关闭。
- 本地复核通过也不自动授权部署、客户数据访问、GA、飞书发送、角色修改或生产写入。

## 已锁定的首批 claim

- 精确 `claim_id`：`workflow:wf-a:outcomes:2`。
- owner role：`business_owner`。
- 范围：只复核单一历史批次中的断货率，不验证丢单金额，不升级为普遍或因果事实。
- 方法：SKU-day、连续断货 12 小时、匹配对照、8+2+8 周、marketplace 当地时区、主分析 rollout assignment、辅分析采用率 ≥80%。
- 当前证据状态：只有空白模板与本地方法校验器，真实脱敏汇总、owner 最终批准与注册表条目仍为 0。

填写入口与完整字段说明见 [`P0-7E-G2 智能补货断货率证据包`](../p0-7e-stockout-l4-evidence-template-2026-08-21/README.md)。
