# P0-8E B1 governance/tests Owner Decisions 本地回执

执行日期：`2026-08-23`  
决策记录门禁：`PASS_L2_LOCAL_B1_OWNER_DECISIONS_RECORDED`  
完整迁移状态：`NO_GO_PENDING_B1_FORWARD_PORT_GATE`  
记录时间：`2026-08-23T21:05:35+08:00`  
Decision set：`p2s-git-b1-decisions-a842b2621efa5e5c`

## 1. 结论

项目 owner 已明确授权将冻结 B1 review queue 的全部 `56` 项按现有 recommendation 记录为 owner decisions，并将 `owner_route` 统一记为 `project_owner`。独立 JSON/CSV 已记录 `44 retain_current_candidate / 11 rewrite_against_canonical / 1 drop_current_candidate`，pending owner decisions 为 `0`。

本门禁只记录决定，没有执行决定。原 review queue 继续保持不可变；没有 retain copy、forward-port、rewrite 或 drop 文件，没有进入 B2，没有创建或注入 Git metadata，没有安装依赖、运行 deploy、修改 Host、访问生产或产生外部副作用。

## 2. 授权与输入绑定

| Evidence | SHA-256 / Value |
|---|---|
| Source review path | `artifacts/p0-8e-b1-governance-tests-review-2026-08-23/candidate/b1-review-queue.json` |
| Source review rendered SHA-256 | `beaff077560cba6672bdbaa163e5aa567b96561e20dcd2d25330c6ad19f4a0d5` |
| Source review content SHA-256 | `3882afb99260c9eceaaee4d0537bfc76f07fab616e54b93d2eb30fbd7e339efb` |
| Confirmation text SHA-256 | `bfabe4e46da6c40f7e4e519a3c907b3aaba2f3562e7e0e69618c1e0315daba5e` |
| Authorized scope SHA-256 | `e94581ae64a53cc0c5aee330dc2fa1feef27e0662e64c600d2919537e81f121c` |
| Owner route | `project_owner` |
| Personal identity recorded | `false` |

授权 scope 明确为：每项 decision 等于其 recommendation；输出仅限 decision JSON、CSV 与本回执；forward-port、migration 与 next batch 均未授权。

## 3. 决策账目

| Decision | Count | 执行状态 |
|---|---:|---|
| `retain_current_candidate` | `44` | 仅记录，未复制 |
| `rewrite_against_canonical` | `11` | 仅记录，未重写 |
| `drop_current_candidate` | `1` | 仅记录，未删除 |
| **Owner decisions recorded** | **`56`** | `owner_decision_recorded` |
| **Pending** | **`0`** | 本门禁已关闭 |

所有 `56` 项均满足：review ID/path 与 source queue 一一对应、decision 等于 recommendation、decision 属于原 `allowed_decisions`、owner route 为 `project_owner`、`execution_authorized=false`。

## 4. 输出与确定性证据

| Evidence | Result |
|---|---|
| Decision content SHA-256 | `6d31c714e69deb191412ce92678de7be91b090e087327299fdc9b3a7f5294903` |
| Candidate JSON rendered SHA-256 | `07db5315e78100feaeba9ca170c8d24819bdc3ee06b3bb97f5f3f79b11df67d7` |
| Candidate CSV rendered SHA-256 | `bfaa914acb124d31be2e0c1f0cefe3578d22057a79a5e373d46950f064299c69` |
| Candidate / determinism outputs | `2/2` byte-identical |
| Internal digest | valid |
| JSON / CSV reconciliation | `56/56` |
| Unique review IDs / paths | `56/56` |
| Source review rendered SHA after write | unchanged at `beaff077560cba6672bdbaa163e5aa567b96561e20dcd2d25330c6ad19f4a0d5` |
| Source review pending fields | still `56/56` null; original queue not back-written |
| Absolute local path / raw-content scan | 0 matches |
| Mutation policy | `14/14 false` |

## 5. 稳定复现与最小实现

- 单一根因假设：独立、不可变的 owner-decision overlay 能关闭 pending checkpoint，同时通过显式 false flags 区分“决定已记录”和“迁移已执行”。
- RED：新增 4 个行为合同后，同一测试文件得到 `4 failed`；共同错误为缺少 `paper2skills_common.git_provenance_b1_owner_decisions`。
- 最小实现：新增标准库 decision compiler/CLI，只复制 content-free ID、path、hash、review tier、recommendation 与 reason codes；用户确认只保存 SHA-256。
- 同路径复验：第一轮实现后为 `4 passed in 0.03s`，结果为改善；未发生第二轮代码修改或第三轮止损。

## 6. 验证结果

| Check | Result |
|---|---|
| Owner-decision focused contracts | `4 passed in 0.03s` |
| Pyright（新增模块和测试） | `0 errors, 0 warnings, 0 informations` |
| Manifest/review/decision provenance contracts | `13 passed in 1.66s` |
| Unified MAS/service/generator contracts | `364 passed, 115 subtests passed in 101.47s` |

## 7. 事实、推断与未完成项

### 已确认事实

- `56/56` owner decisions 已写入独立机器真值和 CSV 镜像，pending 为 `0`。
- 原 review queue 的文件 SHA、内部摘要和空 decision 字段均保持不变。
- `44/11/1` 是已记录的治理决定；对应文件动作均未执行。

### 合理推断

- 分离 review input 与 owner-decision overlay 保留了审阅前后两层证据，避免以回写方式覆盖历史输入。
- 下一步若执行 B1，必须根据 decision 类型分别设计 retain、rewrite、drop 的可回滚 forward-port 计划，不能把三类动作合并成无审查的批量复制。

### 未完成与剩余风险

- `44 retain` 尚未复制，`11 rewrite` 尚未与 canonical 协调，`uv.lock` 尚未在获批环境中重建或删除。
- 当前功能树仍不是 Git checkout，不能提供 commit provenance、原生 Git rollback 或 migration branch。
- B1 selective forward-port、B2-B6、Playbook 重建、部署、Host 与生产动作均未执行且未授权。

## 8. 下一独立门禁

下一门禁建议为 **B1-governance-tests selective forward-port planning**：只为 `44 retain / 11 rewrite / 1 drop` 生成逐项执行顺序、冲突策略、回滚点和测试映射。该计划门禁仍不应直接复制、重写或删除文件；实际 forward-port 需再次独立授权。
