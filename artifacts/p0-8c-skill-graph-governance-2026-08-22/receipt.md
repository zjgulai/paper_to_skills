# P0-8C Skill Graph Owner Review Queue 本地回执

执行日期：2026-08-22  
门禁结果：`PASS_L2_OWNER_REVIEW_QUEUE_ONLY`  
完整 P0-8：`IN_PROGRESS_PENDING_OWNER_DECISIONS_SHADOW_EVALUATION_AND_RELEASE_GATE`  
P0-7E：`DEFERRED_UNCHANGED`

## 1. 结论

P0-8C 已把 Runtime Graph 的四类已知源质量问题编译为可分派、可填写、可追溯的 owner 审阅队列：3214 条重复边、24 条 self-loop、665 条 dangling edge 与 18 份 nested legacy 内容冲突被分组为 3588 个审阅项。

本门禁只证明队列生成、exact-build 绑定、分派优先级和只读边界达到 L2。所有条目仍为 `pending_owner_review`，实际删除、修正、合并、归档和 Skill 改写均为 0；不能把“已生成治理队列”表述为“图质量已修复”。

## 2. 实际改动

1. 新增 `paper2skills_common/skill_graph_governance.py`：
   - 固定 `paper2skills.skill-graph-owner-review-queue.v1` 契约；
   - Runtime snapshot、audit 与 canonical 原始边必须属于同一 `graph_build_id`，quality、暴露边集合、`declared_by` 或 ignored legacy path/count 漂移时失败关闭；
   - unknown relation 不静默丢弃；duplicate、self-loop、dangling 和 legacy conflict 分别分组并生成稳定 `review_id`；
   - owner 首选声明关系的 canonical Skill domain；跨域声明保留跨域路由，无可用 canonical owner 时路由 `graph-governance`；
   - 优先级先看当前 26 个 Agent 定义的 `linked_skills`，再看有效 Runtime Graph 的无向 degree；固定声明这些指标只用于分派，不证明关系正确；
   - legacy 只读取 canonical/legacy 文件的 SHA-256，不把文件正文写入队列；路径必须仓库相对、位于 vault 内且不得为 symlink；
   - 输出完整 JSON、可填写 CSV 和 bounded Markdown 摘要；所有项固定 `auto_mutation_allowed=false`。
2. 新增 `paper2skills-skills/paper-skills-graph/scripts/build_owner_review_queue.py`：
   - 必须显式提交 isolated snapshot、audit、仓库内 output 与带时区 `generated_at`；
   - 输出目录必须留在仓库内且禁止落入生成目录 `playbook/`；
   - CLI 只扫描 canonical graph、计算哈希并写治理 artifact，不提供 Skill/配置/生产写入口。
3. 新增 8 项治理契约测试，覆盖四类队列、Agent-first 排序、degree 解释、duplicate 声明方、dangling missing endpoint、legacy 哈希、snapshot/audit/`declared_by`/legacy diagnostics drift、unknown relation、确定性、输入不变、路径穿越/vault containment、CSV 与 `playbook/` 输出阻断。
4. `paper-skills-graph` 升级到 0.2.0，补充治理 CLI、三种输出和证据边界；执行 TODO 标记 P0-8C 队列门禁完成，但明确实际修复尚未执行。

## 3. TDD 回执

首次新增 8 项契约后，8/8 按预期因 `paper2skills_common.skill_graph_governance` 不存在而失败，错误为 `ModuleNotFoundError`；最小实现后 8/8 转绿。

随后追加两个窄契约并分别取得 RED：

- owner 人工填写面首次要求 CSV 时，测试因缺少 `owner_review_csv` 失败；增加 spreadsheet-safe CSV 后转绿。
- legacy canonical path 必须位于 vault 时，测试先证明 vault 外路径未被阻断；增加 resolved-path containment 后转绿。
- exact source 绑定扩展到 `declared_by` 时，测试先证明只比较 edge key 无法阻断声明方漂移；增加 snapshot/raw declarations 对账，并同时把 audit 中 ignored legacy path/count 纳入失败关闭。

没有删除、跳过或放宽既有测试。

## 4. 真实队列结果

队列绑定 Runtime Graph `p2s-sg-e9c4fff8a70e14b3`：

| 问题 | 原始行/文件 | owner 审阅项 |
|---|---:|---:|
| duplicate edge | 3214 | 3030 |
| self-loop | 24 | 15 |
| dangling endpoint | 665 | 525 |
| legacy content conflict | 18 | 18 |
| 合计 | — | 3588 |

优先级分布：

| Priority | 数量 | 含义 |
|---|---:|---|
| P0 | 1726 | 至少一个相关 Skill 被当前 Agent 定义引用 |
| P1 | 1862 | 未被 Agent 引用，但至少一个相关 Skill 在有效图中 degree > 0 |
| P2 | 0 | 当前没有同时缺少 Agent 引用和 Runtime degree 的审阅项 |

Agent triage provenance 覆盖 26 个 Agent、380 个当前队列涉及的 Agent-referenced Skill，规范化引用 SHA-256 为 `963f32a31e449a56fa30ada78822a067bdf7a89b50d6784872edd2c616ba4213`。P0 全部连续排在 P1 前；排序信号不代表边应保留、删除或改写。

## 5. 新鲜验证矩阵

| 门禁 | 结果 |
|---|---:|
| P0-8C 新契约 | 8/8 PASS |
| 完整 MAS 测试 | 146/146 PASS |
| Playbook 生成器完整发现集 | 55/55 PASS |
| 变更 Python 文件 `py_compile` | PASS |
| 生产代码、CLI 与新测试定向 Pyright | 0 errors / 0 warnings / 0 informations |
| P0-8C 变更与输出 strict UTF-8 | 9/9 PASS |
| P0-8C 变更范围高风险 secret/绝对用户路径模式 | 0 |
| 固定时间隔离全量构建 | 2/2 退出 0 |
| 双构建完整候选树 | SHA-256 `3b2c61225b46f569d853d7b04b039140cd1abfe5407bca0e04473e8eaa6a83b2`，逐字节一致 |
| 双构建 Runtime snapshot | SHA-256 `52ed30730ef7e2aae7ca5c817feddea3617e309041e5c4a38ad243455a337a0c`，一致 |
| 双构建 Runtime audit | SHA-256 `0c1a66d1e49f2b2018cd25409cee1d843b66de067566c2a44c0a904294881f19`，一致 |
| 双队列内部内容哈希 | `bedd5ec4cafbe0f60964dabfb7d958c8463785eedbfcf0ca1cc06a791d969c76`，一致 |
| 双队列 JSON 文件 | SHA-256 `622b7ccab7a9e512205fe599885549d3a9314bb7e7facf812373f36088c86067`，逐字节一致 |
| 双队列 CSV 文件 | SHA-256 `802698695563afe25a2756c11f03905b75f57cf5ad984ddbe3568d826628c344`，逐字节一致 |
| 双队列 Markdown | SHA-256 `dce719bc56760a8a66d3c88aa33bbb7f80bb102420581d03eec3fa5f703c6b0d`，逐字节一致 |
| 队列状态/自动变更/rank/review ID/path 检查 | 0 异常 |
| 当前 `capabilities.json` | SHA-256 `27caf1936c9b4b2a8995b530954f1c55807aa3f2ac16b87594483f548c6a4068`，不变 |
| 当前 `playbook/` 完整树 | SHA-256 `4736fe919f345e39426b60765c009f5b473f522f0a55a11125a0af8b5a7b95aa`，不变 |

Playbook 生成器第一次回归有 1 项失败：TODO 已先写入本回执链接，但当时 `receipt.md` 尚未创建，`test_ops_markdown_links_contract` 正确阻断 dangling 文档链接。创建本回执后，同一完整发现集 55/55 通过；这是文档落盘顺序问题，不是生成器或图谱逻辑失败。

系统 Python 3.12 未安装 `pytest`，仓库 `venv/bin/pytest` 仍指向失效旧路径。本批沿用既有方法：只在 pytest 自举阶段临时加载仓库内纯 Python pytest 包，随即移除该 site-packages 路径，再由系统 Python 加载项目依赖；没有安装、升级或跨 ABI 注入运行时依赖。

## 6. 事实、推断与未验证项

### 已确认事实

- 完整 JSON 含 3588 个唯一 `review_id`；CSV 有 3588 个数据行并预留空白 `decision` / `owner_note`；Markdown 只展示汇总、owner 分布和前 50 项。
- 所有条目均为 `pending_owner_review`、`auto_mutation_allowed=false`；队列级 `mutation_performed=false`。
- snapshot/audit/raw edge 只要出现 build、quality、exposed edge、`declared_by` 或 ignored legacy path/count drift，CLI 就不会生成队列。
- legacy 18/18 均为 byte-level content conflict，没有 byte-identical nested copy。
- 两次队列生成之间的完整隔离候选树逐字节一致；当前 `playbook/` 与能力真值哈希保持不变。
- 当前仓库没有 `.git` 目录，无法提供 branch、dirty worktree、commit 或 git diff 证据。

### 合理推断

- 先分派 Agent-referenced 问题可以降低后续 shadow evaluation 受高影响图谱缺陷干扰的概率。
- domain owner route、稳定 review ID 和空白人工决策列可以支持后续分批审阅与回执对账。

### 未验证或未完成

- 还没有任何 owner 对 3588 项做出保留、纠正、删除、合并、归档或延期决定。
- 没有改写任何 Skill 卡，也没有证明 3214/24/665/18 个原始问题已消失；Runtime audit 继续是 `pass_with_quarantine`。
- P0/P1 是排队信号，不是关系正确性、商业价值或执行安全性证据。
- 尚未执行 P0-8D 真实业务问题集 shadow evaluation；Recall@K、路径解释、错误关系率、prompt injection、上下文预算和延迟仍无新证据。
- 未执行 P0-8E 注册、正式资产重建、能力真值修改、服务路由或生产发布；候选 Skills 的正式启用仍需用户确认。

本批结论把握：**高**。依据是 exact-build 对账、两次全量候选与三类队列文件逐字节一致、完整回归通过；把握范围仅限“owner 队列已正确生成且没有授权自动修复”。

## 7. 输出

- `skill-graph-owner-review-queue.json`：完整机器可读队列，含证据、路由、允许决策与稳定 ID。
- `skill-graph-owner-review.csv`：3588 行 owner 填写面，`decision` / `owner_note` 当前均为空。
- `skill-graph-owner-review-summary.md`：聚合、优先级、owner 分布与前 50 项。

## 8. 下一门禁

下一批建议进入 **P0-8D Shadow Evaluation**，先固化真实业务问题集、标注规范与失败标准，再对只读 MCP/Agent adapter 评估 Recall@K、路径解释、错误关系率、prompt injection、上下文预算和延迟。

P0-8D 不应自动消费 owner 队列中的建议进行修复；如要实际修改 duplicate/self-loop/dangling/legacy，必须先取得逐项或明确批次的 owner 决定，再开独立、可回滚的 remediation 门禁。P0-8E 注册或发布仍需再次授权。

## 9. 权限与副作用边界

本批只修改本地治理源码、CLI、测试、项目 Skill 文档、执行 TODO 与 L2 artifacts；全量 Playbook 构建只写系统隔离目录。没有修改当前 `playbook/`、Skill 卡、`capabilities.json`、Web/MAS 能力或生产；没有 SSH、网络搜索、模型调用、飞书发送、客户数据读取、秘密读取、依赖安装、deploy、restart、角色修改、commit、merge 或 GA 激活。
