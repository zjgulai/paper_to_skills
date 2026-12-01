# P0-8E B1 Selective Forward-Port Readiness Receipt

## 1. 结论

- 本地规划门禁结果：`PASS_L2_LOCAL_B1_FORWARD_PORT_PLAN_COMPILED`。
- 整体迁移状态：`NO_GO_PENDING_B1_B2_DELTA_PROVENANCE_GATE`。
- `56/56` 冻结 B1 decisions 已获得逐项 execution wave、dependency batch、primary dependency path、conflict strategy、rollback unit 与 verification command。
- 当前可执行项：`0/56`。本回执不构成 forward-port、Git 写入、B2/B3 执行或部署授权。

## 2. 根因与稳定复现

单一根因假设：冻结 decision set 之后，B1/B2 source universe 发生漂移，同时 B1 tests 对 B2/B3 存在跨批依赖；如果不同时校验当前 manifest 与依赖波次，旧的 `56/56` 决策会被误解为当前全集覆盖。

相同只读 manifest 复现得到：

| Batch | Frozen | Current | Added | Removed | Changed |
|---|---:|---:|---:|---:|---:|
| B1-governance-tests | 56 | 58 | 2 | 0 | 0 |
| B2-runtime-foundation | 71 | 73 | 2 | 0 | 0 |
| B3-skill-pipeline | 70 | 70 | 0 | 0 | 0 |

四个未被 frozen decision set 覆盖的路径：

- `mas/tests/test_git_provenance_b1_owner_decisions.py`
- `mas/tests/test_git_provenance_b1_review.py`
- `paper2skills_common/git_provenance_b1_owner_decisions.py`
- `paper2skills_common/git_provenance_b1_review.py`

## 3. 两轮最小修改记录

### Round 1 — 逐项计划编译

- RED：相同 focused test 文件为 `4 failed, 4 passed`；四个失败均为缺少 forward-port planning interfaces。
- 最小修改：在现有 owner-decision 模块与测试路径内增加 metadata-only plan compiler、三类 operation、依赖波次、回滚与验证映射；未新增新的 B1/B2 路径。
- 同路径复验：`8 passed in 0.03s`，结果为“改善”。

### Round 2 — 排除 B5 自扰动

- 自审复现：第一轮工件生成后，全量 migration queue SHA 从 `57433c48ef151934b5bc62628623b2c1e957ca85762017caa2b2b821f9838ccb` 变化为 `3069e168b8db2c541ccb1c52c88aa33c2fbb64f771e506a10b500a9a62c93183`，但 B1-B3 条目完全不变。根因是本 gate 的 B5 工件被包含在全量 queue digest 中。
- RED：新增无关 B5 evidence 稳定性合同后为 `1 failed, 8 passed`。
- 最小修改：计划只绑定经过校验的 B1-B3 tracked-subset SHA；全量 current queue 仍作为输入完整校验，但不进入确定性工件。
- 同路径复验：`9 passed in 0.04s`，结果为“改善”。最终工件生成前后 full queue SHA 不同，但计划逐字节模型相同；tracked-subset SHA 为 `de4d9d8edbf2b66171fcd0af7b8f932edeec737893c8782e4e87361ea64bba2e`。

两轮均解决各自稳定复现问题，未触发“连续两轮无解”止损；没有第三次代码修改。

## 4. 计划结果

### Decisions

- `44 retain_current_candidate`
- `11 rewrite_against_canonical`
- `1 drop_current_candidate`

### Execution waves

| Wave | Items | Purpose |
|---|---:|---|
| W1-independent-governance | 2 | 独立 ignore/governance 路径 |
| W2-dependency-manifests | 5 | requirements、pyproject、lock 顺序协调 |
| W3-runtime-contracts | 17 | B2 runtime 完成后的 MAS/service contracts |
| W4-skill-pipeline-contracts | 27 | B3 pipeline 完成后的配置、fixture 与 contracts |
| W5-release-governance | 5 | CI、Host 与 release-adjacent 配置 |

依赖统计按 item 计数，可重叠：`39` 项依赖 B2，`33` 项依赖 B3。`42/56` 项记录了具体 primary dependency paths；其余项由 dependency batch、prerequisite gate 和波次约束。`56/56` 项均有 verification command 和 rollback unit。

### Global blockers

- `CURRENT_B1_B2_B3_SOURCE_UNIVERSE_DRIFT`
- `TARGET_GIT_CONTEXT_NOT_ESTABLISHED`
- `SELECTIVE_FORWARD_PORT_NOT_AUTHORIZED`

## 5. 工件与确定性证据

| Artifact | Candidate SHA-256 | Candidate / verify |
|---|---|---|
| `b1-forward-port-plan.json` | `24364b765d568ff7dcc6b0f06425ae1a4ac1e8efcf03cef07087703eb4310243` | byte-identical |
| `b1-forward-port-todo.csv` | `65f4ae0111b55ebc712e59404eb55661b011df118a8cf65d3272e8288950edfb` | byte-identical |
| `b1-forward-port-summary.md` | `02a331d9cb4e4a4926fdcb65580a04d9a4af0eec3e54db0864ce9ee93b13365a` | byte-identical |

- Plan internal content SHA-256：`3512a23d54fd17a3e2fc5cbbaea4af5b8d5fad1ac308f4e76e9595d2a3b04c3c`。
- Candidate / determinism：`3/3` 文件逐字节一致。
- Item reconciliation：`56/56`，唯一 path 和连续 plan rank 均通过。
- Forbidden scan：绝对本机路径、secret/raw-content/diff-hunk 字段 `0` matches。
- 原 owner decisions rendered SHA 保持 `07db5315e78100feaeba9ca170c8d24819bdc3ee06b3bb97f5f3f79b11df67d7`。
- 原 migration queue rendered SHA 保持 `ff57a758ec431b30fb36bcd1755b1a11b373b10fd863db70c6fb501106599df8`。
- Mutation policy：`14/14 false`。

## 6. 验证结果

| Check | Result |
|---|---|
| Focused planning contracts | `9 passed in 0.04s` |
| Manifest/review/decision/planning provenance contracts | `18 passed in 2.20s` |
| Pyright（修改模块与测试） | `0 errors, 0 warnings, 0 informations` |
| Current B1 Python path matrix | `40 paths`; `305 passed, 115 subtests passed in 109.04s` |
| 非 pytest fixture | `paper2skills-skills/paper-萃取/test_prompt_input.md`，不收集 |
| Artifact structural/determinism scan | `56/56`; `3/3` byte-identical; forbidden matches `0` |

系统 `python3 -m pytest` 初始返回 `No module named pytest`；未安装依赖。测试复用了已存在的仓库外 pytest runtime，并使用系统 Python 的既有项目依赖。一次 Pyright 未指定该 runtime 时仅报告 `pytest` import 无法解析；指定现有 interpreter 后为 0 error。

## 7. 边界与剩余风险

- 未复制、rewrite、drop 或 forward-port 任一 B1/B2/B3 源文件；`uv.lock` 未删除、未重建。
- `AGENTS.md` 已登记本轮总计划与 readiness plan 为后续 B1/B2 gate 的必读开发记录。
- 未创建或注入 Git metadata，未创建 branch/commit/push/PR。
- 未安装依赖、未 build/deploy、未修改 Host、未访问生产、未产生外部副作用。
- 当前功能树仍不是 Git checkout；实际执行缺少 native Git rollback/provenance。
- 四个增量路径尚无独立 review/owner decision；因此 `56/56` 仅对冻结集合成立。
- B2/B3 尚未获本批执行授权，所有依赖这些批次的 B1 items 保持 blocked。
- 数据盘当前约 `99%` 使用、剩余约 `7.2 GiB`；本门禁工件约 `296 KiB`，未执行清理。
- 第一轮无效工件已移动到仓库外临时备份 `/private/tmp/p2s-b1-forward-port-round1.VDgJaL/p0-8e-b1-forward-port-readiness-2026-08-23`，最终仓库路径只保留第二轮稳定工件。

## 8. 下一独立门禁

下一门禁只能是 **B1-B2 delta provenance review and owner decisions**：对上述四个路径生成独立、content-free diff review 和 owner-decision overlay，并再次确认 current B1-B3 tracked subset 无新增/删除/变化。该门禁仍不应建立 Git 分支或执行 forward-port；完成后再单独申请 isolated Git target gate。
