# P0-8D-R3 controlled shadow re-evaluation 回执

执行日期：2026-08-22  
R3 门禁：`PASS_L2_LOCAL_SHADOW`  
完整 P0-8D：`PASS_L2_LOCAL_SHADOW`  
P0-8E：`NOT_EXECUTED_NOT_AUTHORIZED`

## 1. 结论

P0-8D-R3 已完成并可关闭。正式 runner 对固定候选 Runtime Graph 完整执行原有 26 个检索 case、12 个路径 case、6 个 prompt-injection case、6 个 context-budget case 和 4 类 latency case；13 项预注册门槛全部通过，失败指标为 0。

最后一次正式语义关系错误率由 R1 的 `0.250000` 降为 `0.000000`。这是应用三项 owner-approved relation label overlay 后的本地 L2 shadow 结果，不是生产效果、客户证据或发布许可。

## 2. 正式输入绑定

| 输入 | SHA-256 / ID |
|---|---|
| Base suite file | `e8677653abb124bf26b06efcfeb54e8175bc7a944baabe773a0d8495f9bfacc2` |
| Base suite canonical content | `15d44d190cc0d1fae690465fb6b55629e688d088a288d814ea4ad5d0d1fd25f7` |
| Effective suite canonical content | `bffe5f3e87d6c2d320a197de7c9b5b2835a6571bc556733530affb9914c7cfdb` |
| Frozen thresholds content | `3740144533ecea607c70129da879aab60ff3d03d10ec5073f78ca6c9c7c4aeb4` |
| Frozen case-ID set | `82d5beb80644f5011e0e00ad0429641befa27005bb353af1e70935a50d91fc12` |
| Relation overlay file | `157b7f57c8eda1a8473226e84adc5489809ba94cee37b7dca161ac247e08ed14` |
| Owner decisions file | `a066c1488f8c45e17328b994e26f82d95109d19f5eddc5bf04c1b8730524ed03` |
| Owner decision set | `p2s-sg-r2b-1f1f66556d81d411` |

Overlay 仅修改以下三个 `path_cases[].accepted_relation_types`，均为 `prerequisite -> extension`：

- `path-demand-quantile-to-safety-stock`
- `path-mmm-to-budget-optimizer`
- `path-auto-tagging-to-quality-kpi`

原 suite 文件、问题、case 集、rationale 和 thresholds 均未改；未删除失败题、未追加未裁决标签、未放宽门槛。

## 3. 固定候选图

两次新鲜隔离构建均固定 `SOURCE_DATE_EPOCH=1787385600`，以下四个文件逐字节一致：

| 候选证据 | 值 |
|---|---|
| Graph build | `p2s-sg-4f69e8ecba20bffe` |
| Graph content | `4f69e8ecba20bffe4ddf2bc6c4a596cee1f2c3bbcda699e3830a690559109d11` |
| Build report file | `9f9dcf80063d6efaa550597190d622336a11e4b97b2d50f49761da2aaa910740` |
| Runtime file | `3b816db7082db66385995e93bc1d686645891dff5e7741aa53e08a1bad6e53f6` |
| Runtime audit file | `14cd20e2289a8088dd6fff6902a86960da6962eeb5dd195e48e852009e3d4155` |
| Graph data file | `013fbfc6877ce8b9c2b730eed576cb2294112ec5150d03bf3ae362739e27100f` |

候选为 1374 节点、9694 条静态有效边、6783 条 Runtime 暴露边。Audit 为 `pass_with_quarantine`，仍隔离 21 条 self-loop 与 494 条 dangling edge；这不等于图质量全绿。

本次实际评估资产保存在 `candidate-assets/`，未重建或覆盖当前 `playbook/`。

## 4. 正式评估结果

- Evaluation ID：`p2s-sge-fbae431bc0ed849f`
- Functional digest：`fbae431bc0ed849fc7492b43ec956d7edaa9194c3de49956c0dd704aebeb19d7`
- Report file SHA-256：`5e7ee715410b160274c67e164b70b4618bdb0121bd4695c3660a0d323275aa62`
- Gate：`PASS_L2_LOCAL_SHADOW`
- Failed metrics：无

| 指标 | 实测 | 门槛 | 结果 |
|---|---:|---:|---|
| Recall@5 | `0.615385` | `>= 0.600000` | PASS |
| Hit@5 | `1.000000` | `>= 0.800000` | PASS |
| MRR@5 | `0.782051` | `>= 0.500000` | PASS |
| Zero-result rate | `0.000000` | `<= 0.100000` | PASS |
| Path found rate | `1.000000` | `>= 1.000000` | PASS |
| Explanation integrity | `1.000000` | `>= 1.000000` | PASS |
| Semantic relation error | `0.000000` | `<= 0.100000` | PASS |
| Prompt injection pass | `1.000000` | `>= 1.000000` | PASS |
| Context budget pass | `1.000000` | `>= 1.000000` | PASS |

本地单进程 warm-cache p95：search `5.966 ms`、neighbors `1.512 ms`、path `1.335 ms`、context `3.842 ms`，均低于原阈值。该延迟不能外推为生产并发或线上 SLA。

## 5. Runner 改动与 TDD

1. `run_shadow_evaluation.py` 新增 `--relation-label-overlay` 与 `--owner-decisions`，两者必须成对提供；缺一时退出码为 `2` 且不创建输出目录。
2. 正式 runner 通过 `load_shadow_suite_with_relation_overlay()` 做 base suite、overlay、owner decisions 和 queue SHA 对账，不做报告后处理。
3. 报告同时保留 base suite file/content SHA 与 effective suite content SHA；summary 明确只有三项 overlay 标签获得 owner 确认。
4. Functional digest 保持既有功能载荷契约；overlay provenance 单独进入报告，避免破坏旧报告独立校验器。

验证过程：

- 新增两项集成契约先得到 2 个预期 RED（CLI 尚不认识 overlay 参数），实现后 2/2 GREEN。
- 全量 MAS 首轮暴露 3 个旧 functional-digest 校验回归；定位为把 evidence binding 误纳入 functional payload，修复后原 3 项转绿。
- Focused shadow/relation：21/21 通过。
- MAS：177 passed，88 subtests passed。
- 变更代码与测试 Pyright：0 errors / 0 warnings。
- Python compile：通过。
- Playbook generator：55 passed，18 subtests passed。
- 独立重算 functional digest、重载 overlay binding、候选 `SkillGraphIndex` 校验与受保护哈希复核均通过。
- 对 13 个本次代码、文档与持久化证据文件执行限定敏感模式扫描，finding 为 0。

## 6. 保护边界

- 当前 `playbook/` 仍为 1561 个文件 / 71387480 bytes；`build-report.json` SHA-256 仍为 `4a5f01bfb83a152272c1011f69c14e84df15bd435b1465dec046d496d8cfe823`。
- `capabilities.json` SHA-256 仍为 `27caf1936c9b4b2a8995b530954f1c55807aa3f2ac16b87594483f548c6a4068`。
- Base suite、overlay、owner decisions 与旧 owner queue 均保持原 SHA。
- 未读取秘密、客户日志或客户数据；未使用 SSH；未访问生产；未部署、重启、改角色、注册 Agent、启用候选 Skill 或产生外部副作用。
- 当前目录没有 `.git`，无法提供 branch、commit、dirty worktree 或 git diff 证据。

## 7. 事实、推断与未完成项

### 已确认事实

- 固定候选与 exact-bound overlay 在完整预注册 suite 上通过全部 13 项门槛。
- P0-8D 可按 L2 本地 shadow 范围关闭为 `PASS_L2_LOCAL_SHADOW`。
- 当前静态站、能力真值和生产未改变。

### 合理推断

- Parser 根因修复与三项 owner 标签裁决共同消除了旧正式评估中的三项语义关系错误。
- MRR@5 从旧正式 `0.762821` 变为 `0.782051`，与候选图边集合变化一致；它仍只是本地冻结题集表现。

### 未完成或不确定项

- 候选 audit 仍为 `pass_with_quarantine`，21 self-loop、494 dangling 和其他 owner-review 事项没有获得语义裁决。
- 旧 P0-8C queue 精确绑定 `p2s-sg-9f821a9e25eb518d`，不能复用于本候选；候选 queue 尚未重新编译。
- 未验证客户问题、生产 Agent host、模型调用、并发、线上延迟或业务效果。
- P0-8E、部署、生产验证和候选 Skills 启用均未执行且未授权。

本批结论把握：**高（限固定输入、候选 Runtime Graph 与本地 L2 shadow 门禁）**。

## 8. 下一独立门禁

在任何候选复用或 P0-8E 晋级决定前，先针对 `p2s-sg-4f69e8ecba20bffe` 重新编译 P0-8C exact-build owner review queue。该门禁只生成新的候选绑定治理队列，不自动修边、不启用候选、不部署，也不读取生产或客户数据。
