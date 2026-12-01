# P0-7E-G1 商业证据准入保护回执

执行日期：2026-08-16  
门禁结果：`PASS_L2_LOCAL_ADMISSION_GUARD`  
父门禁：`BLOCKED_OWNER_WHITELIST_AND_REPRODUCIBLE_EVIDENCE_REQUIRED`  
完整 P0-7：`IN_PROGRESS_PENDING_REPRODUCIBLE_COMMERCIAL_EVIDENCE`

## 1. 结论

P0-7E 的本地准入保护已完成，但真实 owner 证据登记仍未完成。注册表已升级为 `paper2skills.commercial-claim-evidence.v2`，全量审计升级为 `paper2skills.commercial-claim-audit.v5`：只有 owner 批准、脱敏确认、仓库内证据来源、SHA-256 完整性和 `L4-authorized-live` 等级全部通过的条目，才可进入 `verified_with_metadata`。

当前注册表仍为空，4478/4478 条量化声明继续 `retain_pending_validation`，0 条 `verified_with_metadata`。这不是商业数字真实性通过，也不关闭 P0-7E 或完整 P0-7。

## 2. 实际改动

1. 注册表 v2 新增失败关闭字段：
   - `owner_role`；
   - `owner_approved_at`；
   - `owner_approval_reference`；
   - `sanitized_no_secrets_no_customer_pii`；
   - `evidence_grade`；
   - `evidence_sha256`。
2. 证据来源必须使用仓库相对路径，解析后仍位于仓库根内，并与声明 SHA-256 一致。
3. audit v5 显式记录 owner 批准、证据等级、来源完整性、缺失准入字段与下一份所需证据。
4. `L1`、`LO-S`、`L2`、`L3` 证据可以被记录，但继续 pending；只有完整 `L4-authorized-live` 可晋级，声明类型仍保持 `example` / `inference`，不会自动改成 `fact`。
5. 新增 5 项 P0-7E owner/等级/哈希/路径行为测试，并把原“六字段即可晋级”契约改为失败关闭。
6. 新增商业 TODO 本地链接完整性测试，修复 6 个指向 `docs/receipts/` 的旧相对链接。
7. owner 输入契约已同步到 v2：[`owner-input-contract.md`](../p0-7e-commercial-evidence-admission-2026-08-16/owner-input-contract.md)。

## 3. TDD 回执

基线：生成器 34/34 PASS。

RED：新增契约后共 40 项，结果为 3 FAIL / 5 ERROR：

- 完整六字段仍被直接标为 `verified`；
- loader 不支持 v2、`evidence_root`、owner 准入或来源哈希；
- TODO 仍有 6 个本地链接缺失。

GREEN：最小实现后，owner/证据等级/来源完整性与旧 disposition 聚焦测试 11/11 PASS；TODO 链接契约 1/1 PASS；生成器完整发现集 40/40 PASS。

## 4. 新鲜验证矩阵

| 门禁 | 结果 |
|---|---:|
| 生成器完整发现集 | 40/40 PASS |
| 服务契约发现集 | 90/90 PASS |
| `pyproject` 声明套件 | 109 passed / 1 环境预检 skip / 73 subtests passed |
| 变更文件定向 Pyright | 0 errors / 0 warnings / 0 informations |
| 仓库级 Pyright 当前状态 | 2705 errors / 5 warnings / 0 informations |
| Python 语法编译 | PASS |
| 固定时间双构建 | 1564 文件逐字节一致 |
| 全量商业声明 | 7725 total / 4478 metric / 4478 pending / 0 verified |
| 内部引用 | 86698 checked / 0 missing |
| 商业 TODO 本地链接 | 0 missing |

`pyproject` 套件中的 1 个 skip 仍为代码模板依赖环境预检；本批没有安装依赖。仓库级 Pyright 仍不是绿色，本回执只把变更文件定向 0 错误作为本批证据。

## 5. 事实、推断与未验证项

### 已确认事实

- 空 v2 注册表可以失败关闭加载，条目数为 0。
- synthetic fixture 即使具有完整 owner 字段、可定位来源和正确哈希，仍保持 pending。
- 受控测试中的完整 L4 fixture 可以晋级验证状态，但声明类型仍为示例；该 fixture 仅证明门禁逻辑，不是客户证据。
- 路径逃逸、哈希不一致、owner 字段缺失均会拒绝注册表加载。
- 固定时间双构建均产生 1374 Skills、25 域、15347 有效边，逐文件字节一致。

### 合理推断

- v2/v5 降低了未来把 synthetic、dry-run 或不可定位来源误写成商业真实性证据的风险。
- 该门禁只能验证准入条件和证据完整性，不能自动判断业务方法是否正确、样本是否代表整体或 ROI 是否可外推。

### 未验证或阻塞

- 没有 owner 提供的精确 `claim_id` 白名单。
- 没有对应的脱敏真实证据文件。
- 0 条商业声明完成真实性与适用性复核。
- 未执行浏览器验收，因为本批未改变用户可见页面；未执行生产、客户系统或外部来源检查。

## 6. 下一步

P0-7E-G2 仍需 owner 按 v2 输入契约提供一个有边界的小批次。收到后先本地只读复核来源、哈希、样本、基线、时间窗、币种和计算方法；只有满足完整 L4 条件的精确 `claim_id` 才能登记，其他条目继续 pending。

## 7. 权限与副作用边界

本批仅修改本地生成器、空注册表 schema、测试、TODO 链接和治理文档。没有部署、SSH、生产访问、客户数据读取、凭据读取、数据库写入、角色修改、GA 激活、飞书发送、供应商调用、网络请求、依赖安装、commit 或 merge。
