# P0-8A Agent 可调用 Skills Graph 本地基础回执

执行日期：2026-08-21  
门禁结果：`PASS_L2_LOCAL_RUNTIME_GRAPH_FOUNDATION`  
完整 P0-8：`IN_PROGRESS_PENDING_AGENT_ADAPTER_QUALITY_REMEDIATION_AND_RELEASE_GATE`  
P0-7E：`DEFERRED_UNCHANGED`

## 1. 结论

P0-8A 的本地只读基础已完成：全站生成器现在可生成版本化的 Agent 安全图谱快照与独立质量审计；`SkillGraphIndex` 可执行确定性 Skill 搜索、邻居遍历、最短关联路径和字符预算受限的上下文装配。

该结果只证明本地源码、隔离构建产物与 Python 调用契约通过。当前 Agent/MAS 在线执行仍失败关闭；没有 MCP/HTTP 工具适配器、生产权限、调用配额或在线审计链路，因此不能声称“Agent 已在生产调用图谱”。

## 2. 实际改动

1. 图谱 canonical source 改为仅扫描领域根目录的 `Skill-*.md`：
   - 领域根目录中的重复 Skill ID 直接失败关闭，并只报告仓库相对路径；
   - 18 份嵌套 legacy 副本不再覆盖 canonical 卡片，只进入审计；
   - 重复调用 `build_graph()` 会清空旧状态，不再叠加边。
2. 图关系增加 `declared_by`：合成的 combinable 反向边保留真实声明卡片，不伪造来源。
3. 新增 `paper2skills.skill-graph-runtime.v1`：
   - 节点严格 allowlist，只包含 ID、标题、领域、仓库相对来源、算法摘要、输入/输出、论文引用、代码状态和商业证据边界；
   - `problem_solved`、`roi`、`roi_figure`、`biz_outcome`、`code_preview` 不进入节点 schema；
   - 商业量化结论只有完整 `L4-authorized-live` 元数据才可标记为 verified，其他等级继续 pending；
   - HTML/script、代码围栏、控制字符和超长文本在投影阶段清理或截断；
   - provenance 固定 allowlist，source path 必须为无 `..` 的仓库相对路径。
4. 图边编译为 advisory 关联：
   - combinable 关系规范为单条无向边；
   - 重复行折叠，声明方合并；
   - self-loop、dangling endpoint 与未知关系不进入 Agent 快照，而进入独立审计。
5. 新增只读 `SkillGraphIndex`：
   - `search_skills()`：确定性词法检索、领域过滤、1–50 条上限；
   - `get_neighbors()`：方向/关系过滤、最大 3 层、循环安全；
   - `find_path()`：限定深度的确定性 BFS，明确 `execution_plan=false`；
   - `build_context()`：1–20 张卡片、500–12000 字符预算、检索回执、prompt injection 与商业声明边界；
   - 加载时复核 schema、内容哈希、build ID、节点字段集、边语义和端点；返回防御性副本，调用方不能污染索引内部状态。
6. 生成器新增：
   - `assets/skill-graph-runtime.json`；
   - `assets/skill-graph-runtime-audit.json`；
   - `build-report.json.skill_graph_runtime` 摘要。

## 3. TDD 回执

本批先后取得可观察 RED：嵌套副本覆盖 canonical、重复构建叠加边、canonical 重复 ID 未拒绝、运行时模块/边编译/商业边界不存在、搜索/邻居/路径/上下文接口不存在、`graph_build_id` 可被替换、合成反向边丢失声明方、生成器不写运行时产物、provenance 可注入任意字段、索引接受扩展商业字段、调用方可修改内部列表、最小预算丢失指定 seed。

每个 RED 均以最小实现转绿；未删除、跳过或放宽既有测试。

## 4. 新鲜验证矩阵

| 门禁 | 结果 |
|---|---:|
| Playbook 生成器完整发现集 | 55/55 PASS |
| Runtime Graph 契约 | 15/15 PASS |
| Skill UTF-8 失败路径回归 | 1/1 PASS |
| 运行时核心与新增测试定向 Pyright | 0 errors / 0 warnings / 0 informations |
| 固定时间隔离全量构建 | 2/2 退出 0 |
| 双构建 Runtime snapshot SHA-256 | `d7647746c06dadb2b21bf27e6e36be96e332f77ee8dd2099ed984a587d10236b`，一致 |
| 双构建 Runtime audit SHA-256 | `3a9a455aa5f006069df6b02d508f97db434ee7031c081ed75d658aefe571feb8`，一致 |
| 双构建 build report SHA-256 | `c2e3efca28b84346b3125563bdf4398dcc2c370550a336156f6db3116bd81257`，一致 |
| Runtime snapshot 加载/哈希 | PASS / `p2s-sg-7c5390242066f9b8` |
| 真实全库 search/neighbors/path/context 探针 | PASS |
| 禁止节点字段 | 0 |
| 绝对用户路径 | 0 |
| 变更范围高风险 secret pattern | 0 |

两次隔离构建均得到 1374 Skills、25 域、15498 条静态有效边。Runtime v1 在规范化和隔离后包含 1374 节点、12260 条 advisory 边；真实查询 `demand forecasting` 返回确定性 Top 3，邻居遍历、1-hop 路径与 2000 字符上下文均成功。

系统 Python 3.12 未安装 `pytest`，且仓库 `venv/bin/pytest` shebang 指向失效旧路径；唯一 pytest 回归通过仓库内纯 Python pytest 包路径运行，未安装或升级依赖。

`skills_graph_analyzer.py` 全文件 Pyright 仍报告 6 个既有动态 `Dict` 类型问题，位置为旧 gap 分析分支第 485、503、523 行，不在本批 canonical scanner 或 `declared_by` 改动内；未以无关重构掩盖。本批新增运行时核心及其测试定向 Pyright 为 0。

## 5. 图质量审计

| 项目 | 数量 | 处理 |
|---|---:|---|
| canonical Skill 文件 | 1374 | 进入 Runtime v1 |
| ignored nested legacy copies | 18 | 不删除；只记审计 |
| 输入边行 | 16163 | 编译输入 |
| 暴露 advisory 边 | 12260 | Agent 可读 |
| 重复边行 | 3214 | 折叠并合并声明方 |
| self-loop | 24 | 隔离，不暴露 |
| dangling endpoint | 665 | 隔离，不暴露 |
| 未知关系 | 0 | 无命中 |

审计结果是 `pass_with_quarantine`，不是图质量全绿。18 份 legacy 副本内容与 canonical 卡片存在差异，未获授权前不得自动删除或合并；24 条自环和 665 条悬挂边也需要内容 owner 逐条修复或确认。

## 6. 事实、推断与未验证项

### 已确认事实

- `SkillGraphIndex` 可以从隔离构建的真实快照加载，并完成四类只读调用。
- 1374 个节点全部严格匹配 v1 allowlist；商业状态全部为 `pending_validation`，没有把 L3 或无证据结论晋级为 verified。
- Runtime snapshot 不含禁止节点字段和 `/Users/` 绝对路径。
- 固定时间两次隔离构建的 snapshot、audit 和 build report 分别逐字节一致。
- 当前仓库没有 `.git` 目录，无法提供 branch、dirty worktree 或 diff 证据；构建 provenance 如实为 `vcs_state=unavailable`。

### 合理推断

- 版本化 schema、哈希校验、查询上限、循环终止和防御性副本降低了 Agent 读取损坏图谱、提示注入内容或无界遍历的风险。
- 该基础层适合作为 MCP/内部 Agent tool 的数据与查询内核，但不能替代后续鉴权、配额、调用审计、可用性和效果评估。

### 未验证或未完成

- 未建立 MCP、HTTP 或当前 MAS tool adapter；尚无 Agent runtime 真正调用该模块的端到端证据。
- 未做并发、负载、延迟、缓存失效或大规模 Agent shadow evaluation。
- 未修复 3214 条重复边行、24 条自环、665 条悬挂边和 18 份 legacy 内容冲突。
- 未改变 `paper2skills-services/capabilities.json`；Agent/MAS 在线执行继续失败关闭。
- 未做浏览器验收，因为本批没有更新当前 `playbook/` 或用户可见页面。

## 7. 下一批建议

1. **P0-8B Agent Tool Adapter**：把四个只读方法封装为本地 MCP/内部 tool contract；固定加载 `graph_build_id`，加入请求 schema、超时、配额、审计回执和 capability fail-closed，不接模型副作用。
2. **P0-8C Graph Quality Remediation**：按 dangling/self-loop/duplicate/legacy conflict 四队列生成 owner 可审阅清单；先修高中心度与 26 个 Agent 已引用 Skill，不自动删除文件。
3. **P0-8D Shadow Evaluation**：构建真实问题集，评估 Recall@K、路径可解释性、错误关系率、prompt injection、上下文预算与延迟；结果通过后再申请 Agent 启用。
4. **P0-8E Release Gate**：独立决定是否生成当前 `playbook/`、部署静态资产、开放服务路由或修改能力真值；必须另行授权并做生产后只读复核。

## 8. 权限与副作用边界

本批只修改本地源码、测试、TODO 和 L2 回执；全量构建仅写入两个明确的 `/tmp/p2s-p0-8a-*` 隔离目录。没有修改当前 `playbook/`，没有网络请求、SSH、生产读取、部署、重启、角色/能力修改、模型调用、飞书发送、客户数据读取、凭据读取、依赖安装、commit、merge 或 GA 激活。
