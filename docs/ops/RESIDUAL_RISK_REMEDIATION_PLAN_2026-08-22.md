# Residual Risk Remediation Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use `superpowers:executing-plans` to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在不触碰生产、数据库、外部真实调用与重要依赖安装的前提下，按稳定复现 → 单一根因 → 最小修改 → 同路径复测的门禁，消减 2026-08-22 项目审计遗留的 Medium/Low 风险。

**Architecture:** 将风险拆成四个独立可审查批次：诊断时区正确性、测试与类型门禁、只读 Skills Graph 召回/性能、文本与依赖卫生。每个任务单独完成 RED/GREEN；同一问题连续两轮无效即停止，不叠加第三个补丁。

**Tech Stack:** Python 3.12/3.14、FastAPI/Pydantic、pytest/unittest、Pyright、GitHub Actions、标准库 `zoneinfo`、paper2skills Runtime Graph v1。

**Spec:** `AGENTS.md`、本文件“Global Constraints”，以及用户 2026-08-22 对上一轮剩余风险的继续执行指令。

## Global Constraints

- 事实、推断和未验证项分开记录；完成结论必须附本轮新鲜命令回执。
- 每轮只允许一个根因假设、一个最小修改、同一复现步骤复测，并记录“改善 / 无变化 / 变差”。
- 同一问题连续两轮未解决时立即止损，列出两轮修改、日志、已排除原因、最多三个剩余假设和下一步最小诊断动作，等待用户确认。
- 不删除重要文件，不修改数据库，不安装重要依赖，不执行生产、部署、远端写入或外部真实调用。
- 当前目录没有 `.git`；遵循项目规则在当前工作区窄范围修改，不初始化 Git、不 commit、不创建 worktree。
- `playbook/` 是生成目录，不直接修改；构建验证写入 `/private/tmp` 隔离目录。

---

### Task 1: Diagnosis timezone semantics

**Files:**
- Modify: `paper2skills-services/app.py`
- Test: `paper2skills-services/tests/test_diagnosis_contract.py`

**Interfaces:**
- Consumes: `DiagnosisTimeWindow.start_at`, `end_at`, `timezone`。
- Produces: 将无 offset 的时间按请求 IANA timezone 转换为 UTC 排序键；带 offset 的时间保持其绝对时刻语义。

- [x] **Step 1: Record stable failure**
  - 使用 `timezone=Asia/Shanghai`、naive start `2026-07-01T00:00:00`、aware end `2026-06-30T17:00:00Z`。
  - 手工期望：start 为 `2026-06-30T16:00:00Z`，应早于 end；当前实现把 start 当 UTC，错误标记 `time_window`。
- [x] **Step 2: Add one RED contract test**
  - 断言 HTTP 200、状态为 `review_required`，且 `missing_data` 不含 `time_window`。
- [x] **Step 3: Run the exact test and confirm the expected failure**
  - `pytest paper2skills-services/tests/test_diagnosis_contract.py::DiagnosisContractTests::test_naive_time_uses_declared_timezone_for_ordering -q`
- [x] **Step 4: Apply the minimum implementation**
  - 使用标准库 `ZoneInfo`；仅在 datetime 无 offset 时绑定 `DiagnosisTimeWindow.timezone`，再转换 UTC。
  - 不改变带 offset datetime 的排序语义。
- [x] **Step 5: Re-run the same test and related diagnosis suite**

**Evidence:** 初始复现为 `status=needs_data / missing_fields=['time_window']`；RED 为 `needs_data != review_required`。第 1 轮因 helper 必需参数破坏 `max(..., key=...)` 单参回调，结果变差；第 2 轮仅恢复 `assumed_timezone='UTC'` 默认值后，同路径 3/3 通过。独立 DST 轮次复现 overlap/gap 均错误返回 200；增加 unique round-trip validator 后为 `1 passed, 2 subtests passed`。最终 diagnosis suite 为 12/12，结果改善。

### Task 2: Test collection and static-type gates

**Files:**
- Modify: `pyproject.toml`
- Modify: `Makefile`
- Modify: `.github/workflows/build-check.yml`
- Modify: `mas/tests/test_governance_regressions.py`
- Modify: `paper2skills-services/tests/test_capability_truth.py`
- Modify: `paper2skills-services/tests/test_diagnosis_contract.py`

**Interfaces:**
- Produces: 默认 pytest 收集 MAS、service、generator、code tests；CI 显式运行已审计的三组合同测试；生产源码与测试脚手架 Pyright 为 0 error。

- [x] **Step 1: Record current collection and Pyright failures**
  - `pytest --collect-only -q` 证明 service/generator 不在默认 `testpaths`。
  - `pyright ...changed test files...` 记录当前 5 个错误。
- [x] **Step 2: Make minimum configuration changes**
  - 将 service/generator tests 加入 `testpaths`。
  - 新增 `contract-tests` Make target；`check` 在 build/link 后执行 service、generator、MAS 合同测试。
  - GitHub Actions 安装 pytest 并显式执行相同三组 suite。
- [x] **Step 3: Fix only the five observed test typing errors**
  - 将 `ModuleSpec` 断言移到 `module_from_spec` 前；对动态 `config.agents_data` import 添加精确 Pyright 抑制；对 optional TypedDict/Optional 值先断言后访问。
- [x] **Step 4: Re-run collection, Pyright and the three suites**

**Evidence:** 默认 collection 中 service/generator 从 `0/0` 变为 `13/9` 个测试模块；`make -n check` 与 CI 均包含三组合同测试。Pyright 从 5 errors 降为 `0 errors, 0 warnings`；相关回归 `37 passed, 4 subtests passed`，结果改善。

### Task 2A: Hermetic CI dependency closure

**Files:**
- Add: `paper2skills-services/requirements-test.txt`
- Modify: `.github/workflows/build-check.yml`
- Modify: `.github/workflows/deploy.yml`
- Test: `paper2skills-services/tests/test_release_guard_contract.py`

**Interfaces:**
- Produces: 两个 candidate/contract workflow 都从单一 test manifest 安装 service runtime、已锁定 `httpx` 与 pytest，不依赖 runner 预装包。

- [x] **Step 1: Record the missing dependency closure**
  - service tests 直接使用 `fastapi.testclient.TestClient`，但两个 workflow 都未安装已在 lock 中的 `httpx==0.28.1`；`deploy.yml` 甚至未安装 service manifest。
- [x] **Step 2: Add one RED workflow contract**
  - 断言 test manifest 含 base service requirements、锁定 httpx/pytest，且两个 workflow 均安装该 manifest。
- [x] **Step 3: Add the minimum test manifest and route both workflows through it**
- [x] **Step 4: Re-run the exact test, release guard suite and YAML parsing**

**Evidence:** RED 稳定失败于缺失 `paper2skills-services/requirements-test.txt`。新增仅引用现有 service manifest、lock 中 `httpx==0.28.1`/`pytest==9.0.3` 的 test manifest，并让两个 workflow 使用后，同测试 1/1、release guard 5/5 通过；两份 workflow YAML 均可解析，结果改善。未在本机安装任何依赖。

### Task 3: Runtime Graph single-character Chinese recall

**Files:**
- Modify: `paper2skills_common/skill_graph.py`
- Test: `mas/tests/test_skill_graph_runtime.py`

**Interfaces:**
- Produces: 合法的单个 CJK 查询可通过字段字面匹配召回；多字 token/phrase 排序保持不变。

- [x] **Step 1: Record stable failure**
  - 固定 snapshot 含“价格弹性”和无关节点，`search_skills("价")` 当前返回 0。
- [x] **Step 2: Add one RED behavioral test**
  - 断言只召回确实包含“价”的节点，不把图谱邻居当直接命中。
- [x] **Step 3: Apply minimum literal-match fallback**
  - 仅当 query 是单个 CJK 字符且 token 集为空时允许字段 phrase match；不为所有文档建立单字倒排词元。
- [x] **Step 4: Re-run the exact test and complete Runtime Graph suite**

**Evidence:** 固定 fixture 中 `search_skills('税')=[]`、`search_skills('A')=[]`；RED 精确失败于中文召回。仅放开单个 CJK literal phrase 后，定向 1/1、Runtime Graph `22 passed, 15 subtests passed`；单 Latin 仍为空，结果改善。

### Task 4: Runtime Graph adjacency indexing

**Files:**
- Modify: `paper2skills_common/skill_graph.py`
- Test: `mas/tests/test_skill_graph_runtime.py`

**Interfaces:**
- Produces: `_adjacent()` 从构造期按节点建立的有向/无向边索引读取，返回顺序和关系过滤契约保持不变。

- [x] **Step 1: Record baseline complexity**
  - 固定当前 snapshot，记录 path miss 的 `_adjacent` 调用次数、边检查次数和耗时。
- [x] **Step 2: Add one RED performance-contract test**
  - 构造后替换全量边容器为禁止迭代的 sentinel；路径查询必须仍按相同结果完成，以证明查询期不再扫描全边。
- [x] **Step 3: Build the minimum per-node adjacency indexes**
  - 构造时分别登记 directed outbound/inbound 和 undirected incident edges；查询时按 direction 合并并沿用现有排序键。
- [x] **Step 4: Re-run behavior suite and baseline probe**

**Evidence:** 102-edge fixed fixture 在修复前查询 A→C 扫描全量边 204 次；RED 为 `204 > 4`。构造期新增 endpoint incident-edge tuple 索引后，相同查询路径不变且全量边扫描降为 0。完整 Runtime Graph suite 为 `23 passed, 15 subtests passed`。在 1374-node/6783-edge 固定 candidate 上，所测 depth-3 miss 最多访问 203 个节点、3089 条 incident edge，单次 4.839 ms；结果改善。

### Task 5: Tool timeout isolation decision gate

**Files:**
- Candidate modify: `mas/skills/mcp_servers/skill_graph_adapter.py`
- Candidate test: `mas/tests/test_skill_graph_tool_adapter.py`

**Interfaces:**
- Goal: 一个不可取消的超时调用不消耗后续调用的 deadline，同时保持线程数量有界、close 语义明确。

- [x] **Step 1: Reproduce the three-call cascade with a fixed slow fixture**
- [x] **Step 2: Compare bounded options**
  - executor generation rotation、有限 worker pool、首次超时后 fail-closed；记录线程泄漏、可用性和兼容性取舍。
- [x] **Step 3: Stop for confirmation if every correct option changes lifecycle semantics materially**
  - 未确认前不采用“每次调用新建 executor”等无界线程方案。
  - 2026-08-23 owner 明确批准：首次 `tool_timeout` 后关闭当前 adapter；后续调用返回 `adapter_closed`；由 MCP host 重启恢复。

**Evidence:** 固定 `DelayedOnceIndex` 与 10 ms deadline：第一次调用 `tool_timeout`（15.32 ms），第二次立即调用在底层尚未获得执行机会时仍 `tool_timeout`（15.08 ms），worker 释放后第三次成功（0.20 ms），稳定证明单 worker 队头阻塞。executor rotation 会遗留不可取消线程；扩大有限 worker 只把级联推迟到池耗尽；进程隔离属于重大架构改动。最小可靠方案是首次 timeout 后关闭 adapter，使后续调用立即 `adapter_closed`，但这会把会话恢复方式改为“重启 host”，须用户确认后方可修改。

**2026-08-23 execution receipt:** 修改前同一三次调用复现为 `tool_timeout -> tool_timeout -> success`，底层查询 2 次。RED 回归测试精确失败于第二次返回 `tool_timeout` 而非 `adapter_closed`。生产代码仅在 `FutureTimeoutError` 分支复用现有 `close()`；修改后同一路径为 `tool_timeout -> adapter_closed -> adapter_closed`，后两次 `elapsed_ms=0`，底层查询 1 次，结果改善。adapter source 的精确 preflight pin 同步更新为当前 SHA-256；历史 preflight artifacts 保持不变。验证：定向 TDD `1 passed`，Runtime Graph 相关回归 `38 passed, 15 subtests passed`，preflight `9 passed`，完整契约套件 `351 passed, 115 subtests passed`，Pyright `0 errors, 0 warnings`。固定 candidate `p2s-sg-92bd6f7876449d6c` 的真实 stdio smoke 中 4/4 工具成功、均为 `read_only` 且 `external_side_effects=false`。本轮未 build、deploy、访问生产、修改数据库或触发外部调用。

### Task 6: UTF-8 and dependency hygiene

**Files:**
- Restore candidate: `docs/reports/skills_graph_report.md`
- Restore candidate: `docs/strategy/paper2skills-strategic-value-analysis-2026-06-30.md`
- Restore candidate: `paper2skills-vault/papers/mcpagentbench.txt`
- Restore candidate: `paper2skills-vault/papers/slm_tool_calling.txt`
- Restore candidate: `paper2skills-vault/papers/mcp_smelly.txt`
- Modify: `paper2skills-code/requirements.txt`
- Test: `mas/tests/test_governance_regressions.py`

**Interfaces:**
- Produces: 已知文本资产均可 UTF-8 解码；requirements 不重复声明 `scipy`；核心入口测试验证可执行/可解析行为，而非只验证“非空”。

- [x] **Step 1: Compare all five corrupt files with the clean canonical checkout**
  - 三个 paper 文件要求 canonical 同路径；两个迁移文档要求项目迁移记录、唯一同名来源及损坏尺寸指纹一致；原始字节备份到受限 `/private/tmp` 目录。
- [x] **Step 2: Extend RED text-health regression to the five files**
- [x] **Step 3: Restore exact canonical bytes with atomic replacement**
  - `apply_patch` 无法读取二进制时，记录失败后仅对精确五路径使用同目录临时文件 + `cmp` + 原子 rename。
- [x] **Step 4: Remove only the duplicate `scipy>=1.7.0` declaration**
- [x] **Step 5: Strengthen behavior checks**
  - AST 解析搜索入口、CLI `--help` exit 0、requirements 声明可解析。
- [x] **Step 6: Re-run governance tests and doctor**

**Evidence:** 五个文件均从 byte 0 UTF-8 解码失败、带百度网盘 quarantine，且各比 clean canonical 候选多 4096 bytes；RED 精确失败于 `UnicodeDecodeError`。三个 paper 同路径匹配；两个 docs 由 `logs/session-summary-2026-08-08.md` 的根文档迁移记录、唯一同名根文件和尺寸指纹共同确认。原字节备份至 `/private/tmp/p2s-text-restore-backup.y3FabO`，五个来源 SHA-256/UTF-8 校验后原子恢复；同测试 1/1 转绿。requirements 唯一性测试先稳定报 `['scipy']`，仅删除第二个声明后 1/1 转绿。独立 Review 发现两个恢复文档仍含旧指标；历史真值标识测试先失败，增加“历史快照/当前真值源”横幅后 governance 11/11。doctor 的 markdown/AST/domain 三类问题均为空，结果改善。

### Task 7: Final verification and deferred authority gates

**Files:**
- Update: this plan checkboxes and evidence notes only when each gate completes。

- [x] **Step 1: Run service, generator and MAS suites with the isolated existing test runtime**
- [x] **Step 2: Run Pyright on all touched production and test files**
- [x] **Step 3: Build into `/private/tmp`, run internal-link check and compare fixed-source build determinism**
- [x] **Step 4: Independent read-only final review**
- [x] **Step 5: Leave these as explicit deferred gates**
  - 重建 `.venv` / 安装锁定依赖：需要用户确认重要依赖安装。
  - 初始化或恢复 `.git`：属于重大工作区元数据变更，需要用户确认。
  - 生产部署或生产只读验收：需要独立生产授权；本批不执行。

**Evidence:** 最终统一合同集为 `351 passed, 115 subtests passed`；全部触及的生产与测试文件 Pyright 为 `0 errors, 0 warnings`。首次未固定构建时间的比较因 `generated_at` 不同而失败；确认已有 `SOURCE_DATE_EPOCH` 后，同 epoch 构建可复现。进一步 RED 证明 monthly digest 仍读取墙上月份，仅改为从受控 `build_ts` 解析后，generator `56 passed, 18 subtests passed`。最终两次隔离构建各 1566 文件、差异 0；1374 Skill / 25 domains / 9694 valid site edges，Runtime Graph 为 1374 nodes / 6783 exposed edges；内部链接检查 81,255 references、missing 0。exact final graph `p2s-sg-92bd6f7876449d6c` 的 stdio initialize/list/4 calls 全部成功、`read_only`、`external_side_effects=false`。独立 Review 结论无 High，状态 `PASS_WITH_RESIDUALS`。

---

## 2026-08-23 follow-up batch: post-timeout residual risk closure

### Risk triage

| ID | Fresh fact | Severity | Current disposition |
|---|---|---|---|
| RR-1 | 已激活候选 `p2s-sg-local-f59d2a4db1734c8d` 的 15 个 bound inputs 中，14 个仍匹配；仅 `adapter_source` 从 `8a80dd55...c5673` 漂移到 `e62a6d95...62216` | High evidence-integrity risk | 本批执行 append-only inactive preflight refresh；不覆盖历史 artifacts、不修改 Host config |
| RR-2 | 项目根、父目录及 `/Users/pray` 均无 `.git`，无法证明 branch、dirty state、diff、来源或 Git 回滚 | High change-governance blocker | 本批只记录 `vcs_state=unavailable`；禁止 `git init`。后续须 owner 提供 canonical clone/remote 并授权 fresh clone 对账 |
| RR-3 | 系统 Python 3.12 与本机 Python 3.14 均无 pytest；旧 `venv/bin/pytest` 为 `0600` 且 shebang 指向不存在的 `/Users/lute/.../venv/bin/python`；`.python-version` 不存在 | Medium local-maintainability risk | 不安装依赖、不修补旧 venv。后续须 owner 批准创建 `.venv`、安装锁定依赖并裁决 contract runtime 3.12 / model runtime 3.14 双环境真值 |
| RR-4 | timeout 后当前 stdio 进程不会自动退出：同 Host 返回 `adapter_closed` 且 `tools/list=[]`；fresh Host 可恢复成功 | Medium availability risk | 保留已批准的 fail-closed 语义；自动 exit 必须先经 `P0-8E-A-T1` supervisor restart/backoff 独立门禁 |
| RR-5 | `ThreadPoolExecutor.shutdown(wait=False)` 不能终止已运行 worker；adapter 会阻止新调用，但旧 worker 只能自然结束或由 Host 杀进程 | Medium bounded-resource risk | 不用 executor rotation 或 `SystemExit` 小补丁；cooperative cancellation / killable subprocess 需独立架构门禁 |

### Task 8: RR-1 exact local-only preflight refresh

**Files:**
- Create: `artifacts/p0-8e-pf-local-only-adapter-refresh-2026-08-23/candidate/*.json`
- Create: `artifacts/p0-8e-pf-local-only-adapter-refresh-2026-08-23/determinism-verify/*.json`
- Create: `artifacts/p0-8e-pf-local-only-adapter-refresh-2026-08-23/receipt.md`
- Update: this plan evidence only after verification

**Interfaces:**
- Consumes: previous activated candidate bound-input paths, current repository bytes, graph build `p2s-sg-4f69e8ecba20bffe`, graph content SHA-256 `4f69e8ecba20bffe4ddf2bc6c4a596cee1f2c3bbcda699e3830a690559109d11`.
- Produces: append-only inactive candidate with `activation_allowed=false`, `registration_performed=false`, exact current adapter pin, 15/15 current bound-input matches and deterministic 5/5 JSON outputs.

- [x] **Step 1: Reproduce exact evidence drift**
  - Compare every previous bound-input SHA with current bytes; accept only `drift_labels == ["adapter_source"]` and `14/15` unchanged.
- [x] **Step 2: Run the existing preflight contract before generation**
  - Run `python -m pytest -o addopts='' -q mas/tests/test_skill_graph_release_preflight.py` in the existing isolated audit runtime; expected `9 passed`.
- [x] **Step 3: Generate two candidates with one fixed current timestamp**
  - Invoke `paper2skills-skills/paper-skills-graph/scripts/build_local_release_preflight.py` twice with the same 15 explicit `LABEL=PATH@SHA256` bindings, once into `candidate/` and once into `determinism-verify/`.
- [x] **Step 4: Verify the same risk path improved**
  - Require new candidate 15/15 observed SHA matches, adapter pin `e62a6d95a0bacdaceb57aa46cef5be4b35f9f094a643c2deb685f32473162216`, deterministic files 5/5 identical, internal content digests 5/5 valid, `operations=[]`, inactive registration, and no production/Host mutation.
- [x] **Step 5: Record append-only receipt and re-run related/full contracts**
  - Record old/new candidate IDs, exact drift, boundaries, tests and deferred gates; run preflight, adapter, stdio and final unified contract suites.
  - Evidence: candidate `p2s-sg-local-b17224294e491f41`; related regression `24 passed`; Pyright `0 errors`; unified suite `351 passed, 115 subtests passed`; receipt at `artifacts/p0-8e-pf-local-only-adapter-refresh-2026-08-23/receipt.md`.

### Task 9: RR-2 canonical Git provenance recovery gate

**Files:**
- Candidate create outside this workspace: owner-approved sibling fresh clone.
- Candidate write after comparison only: provenance receipt; no `.git` injection into the current directory.

- [x] **Step 1: Prove the current Git boundary read-only**
  - `git status`, `git rev-parse --git-dir`, `--git-common-dir` and `--show-toplevel` all exit 128; no ancestor `.git` through `/Users/pray`.
- [x] **Step 2: Obtain exact canonical source input and clone authorization**
  - User approved execution on 2026-08-23. Trusted clean clone `/Users/pray/project/Github/repos/paper_to_skills` uniquely resolved `https://github.com/zjgulai/paper_to_skills.git`; remote `main`, trusted clone and fresh blobless clone all fixed HEAD `dc4912a065b42eadd36303e9b865de78dba2a47c`.
  - Fresh sibling clone: `/Users/pray/project/paper_to_skills-provenance-audit-20260823`; `--depth 1 --filter=blob:none --no-checkout`, tree `8e8820a8f3e5b7e1fa91b112e9cfa1035a416247`, connectivity check PASS, about `480K` on disk.
- [x] **Step 3: Compare content without overwriting either workspace**
  - SHA-256 comparison at the exact canonical HEAD: `3384` identical, `1181` differing, `1520` canonical-only, `0` type mismatch and `1` `.env*` content intentionally skipped; after adding the receipt the current tree has `29069` current-only paths.
  - Comparison ledger SHA-256: `ed415484d41dfaf8652477a983d0941c4ec8ba0e4d2b10eac42dfb0f263bcab5`; no file content was emitted.
- [x] **Step 4: Stop for owner choice before migration**
  - Current snapshot is materially divergent; attaching `.git`, copying canonical files over it, or migrating it would affect existing functionality. No copy, commit, branch creation, deletion or replacement is allowed under this batch.
  - Recommended next gate: preserve both trees, build a reviewed migration manifest by subsystem, then choose selective forward-port into the canonical clone. In-place `.git` injection and bulk overwrite remain rejected.
  - Owner selected the manifest-only gate on 2026-08-23. Task 12 records the review queue; this gate stops before any forward-port or migration action.

### Task 10: RR-3 reproducible Python environment gate

**Files:**
- Candidate create after authorization: `.venv/`
- Candidate modify after runtime decision: `.python-version`, `CLAUDE.md`, and Makefile environment preflight.

- [x] **Step 1: Record stable local failures**
  - `python3 -m pytest --version` and `python3.14 -m pytest --version` both fail with `No module named pytest`; old venv is non-executable and points to a missing interpreter.
- [ ] **Step 2: Obtain dependency-install and runtime-truth authorization**
  - Recommended decision: Python 3.12 for contract/build/MCP parity with CI and project Host; Python 3.14 remains the separate model-template runtime.
- [ ] **Step 3: Rebuild from manifests, never repair the broken venv in place**
  - Create `.venv` with the approved interpreter; install `paper2skills-services/requirements-test.txt` plus `paper2skills-skills/playbook-generator/requirements.txt`; run import/version receipts before tests.
- [ ] **Step 4: Make `make check` fail before build when the environment is invalid**
  - Requires a separate RED/GREEN change because current `check` runs build before contract tests.

### Task 11: RR-4/RR-5 timeout host lifecycle characterization gate

**Files:**
- Candidate create after separate approval: isolated fake-MCP fixtures and L2 receipt only.
- Must not modify: `.codex/config.toml`, production, public capabilities or current Host registration.

- [x] **Step 1: Characterize current behavior**
  - Fixed local probe: `tool_timeout -> adapter_closed`, same Host advertises 0 tools; a fresh Host returns success; all receipts report `external_side_effects=false`.
- [ ] **Step 2: Verify real supervisor behavior before any auto-exit implementation**
  - In an isolated Host config, flush one timeout receipt before exit; observe restart count, backoff, `required=true` behavior and absence of idle restart loops during a fixed window.
- [ ] **Step 3: Stop for lifecycle decision**
  - Only after supervisor evidence may owner choose between manual new-session recovery, cooperative cancellation, or killable worker subprocess. No auto-exit patch is authorized here.

---

## 2026-08-23 follow-up batch: selective migration manifest only

### Gate boundary

User approval in this batch authorizes only a deterministic, repository-local migration manifest and review queue. It does not authorize copying files, checking out the 2.317 GiB canonical payload, injecting `.git`, creating a migration branch, committing, pushing, deleting, replacing the current tree, installing dependencies, changing Host configuration, or accessing production.

### Root-cause hypothesis

The stable baseline is `3384 same / 1181 different / 1520 canonical-only / 29069 current-only / 1 sensitive skipped`. The single hypothesis is that environment and generated outputs dominate the apparent divergence; a fail-closed six-category classifier should reduce owner review to bounded subsystem batches while accounting for every divergent relative path in a deterministic classification ledger.

### Task 12: Build deterministic migration manifest compiler

**Files:**
- Create: `paper2skills_common/git_provenance_manifest.py`
- Create: `mas/tests/test_git_provenance_manifest.py`
- Create: `artifacts/p0-8e-git-migration-manifest-2026-08-23/candidate/migration-manifest.json`
- Create: `artifacts/p0-8e-git-migration-manifest-2026-08-23/candidate/migration-review-queue.json`
- Create: `artifacts/p0-8e-git-migration-manifest-2026-08-23/determinism-verify/migration-manifest.json`
- Create: `artifacts/p0-8e-git-migration-manifest-2026-08-23/determinism-verify/migration-review-queue.json`
- Create after verification: `artifacts/p0-8e-git-migration-manifest-2026-08-23/receipt.md`
- Update after verification: this plan only

**Interfaces:**
- `build_git_provenance_manifest(*, current_root: Path, canonical_root: Path, expected_head: str, generated_at: str) -> dict[str, dict[str, Any]]`
- `write_git_provenance_manifest(*, current_root: Path, output_dirs: Sequence[Path], documents: Mapping[str, Mapping[str, Any]]) -> None`
- CLI: `python -m paper2skills_common.git_provenance_manifest --current-root ... --canonical-root ... --expected-head ... --generated-at ... --output-dir candidate --output-dir determinism-verify`
- Produces exactly `migration-manifest.json` and `migration-review-queue.json` in each empty repository-local output directory. Both builds occur in memory before any output directory is created.

**Six exhaustive categories:**

| Category | Examples | Default action for current-only/different |
|---|---|---|
| `runtime_code` | `mas/`, `paper2skills_common/`, services, Skill/code Python/JS/shell | `forward_port_candidate` |
| `tests` | `tests/`, `test_*.py`, `*_test.py` | `forward_port_candidate` |
| `configuration` | `.github/`, `.gitignore`, `pyproject.toml`, requirements, config dirs | `owner_review` |
| `documentation_content` | `docs/`, README/AGENTS/CLAUDE, vault, sample data | `forward_port_candidate` |
| `generated_artifact` | `playbook/`, `artifacts/`, `archive/`, `.evo/`, screenshots | `regenerate_from_source` or `preserve_evidence` |
| `environment_ephemeral` | `venv/`, caches, preview, graphify, checkpoints, logs, `.env*` | `exclude_environment` |

Status overrides are fail-closed: `same -> no_action`; `canonical_only -> retain_canonical`; type mismatch or unclassified paths -> `owner_review`; `.env*`, key/certificate filenames and environment paths are never content-read. Every record contributes to `classification_ledger_sha256`, even when omitted from the bounded review queue.

**Ordered review batches:**

1. `B1-governance-tests`
2. `B2-runtime-foundation`
3. `B3-skill-pipeline`
4. `B4-knowledge-content`
5. `B5-evidence-review`
6. `B6-regenerate-after-source`

- [x] **Step 1: Write RED behavior contracts**
  - A real temporary Git repository must classify changed runtime code, tests, config, generated output, evidence, environment files, canonical-only files and same files into the literal categories/actions above.
  - Removing the environment exclusion, canonical-only retain rule, deterministic digest, dirty-canonical refusal or no-copy boundary must make at least one test fail.
- [x] **Step 2: Run RED and confirm the feature is missing**
  - Run `python -m pytest -o addopts='' -q mas/tests/test_git_provenance_manifest.py`; expected initial failure is `ModuleNotFoundError: No module named 'paper2skills_common.git_provenance_manifest'`.
  - Observed RED: `4 failed`; all four failed at import with the expected `ModuleNotFoundError` before implementation existed.
- [x] **Step 3: Implement the minimal compiler and CLI**
  - Use Python standard library only; require exact clean canonical HEAD; use Git tree entries plus streaming SHA-256; never follow symlinks; emit repository-relative paths only; never read sensitive contents.
  - Validate timezone-aware `generated_at`, two distinct empty output directories inside current root and outside `playbook/`; fail before writing on any contract violation.
- [x] **Step 4: Run GREEN and related regression**
  - Run the new test file, Pyright for the new module/test, then the full unified contract suite.
  - Evidence: original GREEN `4 passed`; final security regression GREEN `4 passed in 0.61s`; Pyright `0 errors, 0 warnings`; final unified suite `355 passed, 115 subtests passed in 105.28s`.
- [x] **Step 5: Generate and validate real artifacts twice**
  - Pin canonical `main@dc4912a065b42eadd36303e9b865de78dba2a47c`, fixed generated time, current tree bytes and six-category rules.
  - Require `2/2` byte-identical files, `2/2` valid internal content digests, complete status/category/action accounting, no absolute paths, `secrets_read=false`, `copy_performed=false`, `branch_created=false`, `commit_performed=false`, `remote_mutated=false`, `production_accessed=false`.
  - Evidence: `35157` union paths fully classified; `2848` queue entries across B1-B6; duplicate candidate/verification outputs are byte-identical `2/2`, internal digests valid `2/2`, nine side-effect boundaries false and sensitive content reads `0`.
- [x] **Step 6: Record owner-review receipt and stop before migration**
  - Report exact actionable queue counts by batch/subsystem, rejected environment/generated counts, disk boundary and recommended first batch. No path is copied by this gate.
  - Evidence: `artifacts/p0-8e-git-migration-manifest-2026-08-23/receipt.md`; state remains `NO_GO_PENDING_BATCH_OWNER_REVIEW` and the next independent gate is B1 read-only diff/decision only.

---

## 2026-08-23 follow-up batch: B1 governance/tests read-only review

### Gate boundary

User approval in this batch authorizes only deterministic analysis of the exact `B1-governance-tests` queue and repository-local review artifacts. It does not authorize filling owner decisions, copying or forward-porting files, creating a Git branch, injecting `.git`, editing B1 configuration or tests except a separately reproduced confirmed High defect, installing dependencies, running deploy targets, changing Host registration, accessing production, or entering B2-B6.

The current functional tree is not a Git checkout, so the executing-plans worktree precondition cannot be satisfied without crossing the rejected `.git`/migration boundary. This task therefore remains in the existing detached snapshot and binds every input by SHA-256 before analysis.

### Stable baseline and single hypothesis

- Source queue rendered SHA-256: `ff57a758ec431b30fb36bcd1755b1a11b373b10fd863db70c6fb501106599df8`.
- Source queue content SHA-256: `f4cf22a489c3ea6eb6f8ca2a5d11d0834e70b31af2eaf8e3d6cc400879dc9edb`.
- B1 path-set SHA-256: `46e192f5531cc2d2627a68c1602fe59270f09d2329a5f8708a61bf3d94bc0d21`.
- B1 ledger SHA-256: `7016aa25a5639a331fda7e64273f289b070002bb7a2684a64272a7d43eaa723f`.
- Exact inventory: `56` items = `39 tests + 17 configuration`; `46 current_only + 10 different`.

Single hypothesis: confirmed High risk, if present, is concentrated in a small set of governance configurations and their adjacent contracts. Exact hash verification, content-free diff metrics, path/content risk signals and fresh test evidence should isolate that set without copying files or exposing source content.

### Decision semantics

| Field | Allowed values | Meaning |
|---|---|---|
| `review_tier` | `high_review`, `medium_review`, `low_review` | Review priority only; never a confirmed defect severity |
| `recommendation` | `retain_current_candidate`, `rewrite_against_canonical`, `drop_current_candidate`, `defer_for_evidence` | Deterministic analyst recommendation |
| `owner_decision.decision` | same four values or `null` | Must remain `null` in this gate |
| `confirmed_issue_severity` | `high`, `medium`, `low`, `none` | Only set from stable reproduction evidence; default `none` |

Recommendation policy is fail-closed: tests are retained only as candidates; CI/deploy/Host/identity/production-path surfaces are `rewrite_against_canonical`; generated lockfiles are `drop_current_candidate` pending authorized regeneration; ambiguous inputs are `defer_for_evidence`. No recommendation authorizes mutation.

### Task 13: Compile exact B1 review evidence

**Files:**
- Create: `paper2skills_common/git_provenance_b1_review.py`
- Create: `mas/tests/test_git_provenance_b1_review.py`
- Create: `artifacts/p0-8e-b1-governance-tests-review-2026-08-23/candidate/b1-review-queue.json`
- Create: `artifacts/p0-8e-b1-governance-tests-review-2026-08-23/candidate/b1-owner-review.csv`
- Create: `artifacts/p0-8e-b1-governance-tests-review-2026-08-23/candidate/b1-review-summary.md`
- Create: identical three-file set under `determinism-verify/`
- Create after verification: `artifacts/p0-8e-b1-governance-tests-review-2026-08-23/receipt.md`
- Update after verification: this plan only

**Interfaces:**
- `build_b1_review_queue(*, current_root: Path, canonical_root: Path, migration_queue: Mapping[str, Any], expected_head: str, expected_queue_content_sha256: str, expected_b1_pathset_sha256: str, expected_b1_count: int, generated_at: str) -> dict[str, Any]`
- `verify_b1_review_queue_hash(queue: Mapping[str, Any]) -> bool`
- `write_b1_review_artifacts(*, queue: Mapping[str, Any], output_dir: Path, repository_root: Path) -> dict[str, Path]`
- CLI: `python -m paper2skills_common.git_provenance_b1_review --current-root ... --canonical-root ... --migration-queue ... --expected-head ... --expected-queue-file-sha256 ... --expected-queue-content-sha256 ... --expected-b1-pathset-sha256 ... --expected-b1-count 56 --generated-at ... --output-dir candidate --output-dir determinism-verify`

Each review item must contain repository-relative path, source queue hashes, current/canonical SHA-256, UTF-8 byte/line counts, additions/deletions/replacement-block counts, named risk signals, review tier, allowed decisions, recommendation reason codes, empty owner decision fields and `auto_mutation_allowed=false`. Raw file contents and diff hunks are prohibited from all artifacts.

- [x] **Step 1: Write RED behavior contracts**
  - Build a temporary clean canonical Git repository and detached current tree with current-only/different test, CI, Host, dependency and ordinary config fixtures.
  - Assert exact B1 selection, hash drift refusal, dirty/wrong canonical refusal, no raw content leakage, deterministic recommendations, empty owner decisions, spreadsheet-safe CSV and repository-local atomic output.
- [x] **Step 2: Run RED and record the stable missing-feature error**
  - Run the new test file with the isolated audit runtime; expected initial failure is `ModuleNotFoundError: No module named 'paper2skills_common.git_provenance_b1_review'`.
- [x] **Step 3: Implement the minimum review compiler**
  - Use Python standard library only; verify the source queue self-digest and every B1 current/canonical hash before analysis.
  - Use `difflib.SequenceMatcher` for counts only; never render hunks or matched text. Use atomic file replacement and reject outputs outside the repository or under `playbook/`.
- [x] **Step 4: Run GREEN, Pyright and the exact B1 test inventory**
  - Run the same test file, Pyright for the new module/test, then all B1 `.py` test paths from the frozen queue in one command.
  - Record collection gaps separately; `test_prompt_input.md` is a fixture, not a pytest module.
  - Evidence: RED was `4 failed`, each at the expected missing-module import. After the single minimum implementation, the identical focused command was GREEN at `4 passed in 0.84s`; Pyright reported `0 errors, 0 warnings`; the 38 frozen B1 Python test paths passed at `291 passed, 115 subtests passed in 101.72s`. The remaining B1 test item is the non-pytest fixture `paper2skills-skills/paper-萃取/test_prompt_input.md`.
- [x] **Step 5: Generate and verify real B1 artifacts twice**
  - Use one fixed timezone-aware timestamp and exact pinned inputs; require `3/3` byte-identical files, valid internal digest, `56/56` hash matches, no absolute local paths, no raw-content fields and all side-effect flags false.
  - Evidence: fixed snapshot `2026-08-23T20:03:06+08:00`; candidate and determinism outputs are `3/3` byte-identical, internal digest valid, item hashes `56/56` verified before output, forbidden path/content scan 0 matches, and side-effect boundaries `9/9 false`.
- [x] **Step 6: Review High candidates under the two-round stop rule**
  - For each suspected High, record one root-cause hypothesis and stable reproduction. Modify only the smallest affected source if the High is confirmed and the change is not a major behavior/runtime/dependency/Host decision.
  - If the same issue remains after two modification rounds, stop before a third and record both attempts, logs, excluded causes, up to three remaining hypotheses and the next minimum diagnostic action.
  - Medium/Low findings and configuration migration choices are receipt-only; do not edit them.
  - Evidence: six frozen `high_review` candidates passed eight static invariants and `47` related contracts, so the 56 queued B1 source/config/test files were not modified. A temporary regex probe false negative was fixed only in the diagnostic command and passed on the identical eight checks. Final code review then reproduced one confirmed High in the new compiler: an internal symlink was accepted because `_safe_file()` resolved it before checking its type. RED was `1 failed, 4 passed`; one minimum path-component check made the identical suite `5 passed in 1.03s`, Pyright remained clean, and a fresh 56-item in-memory rebuild stayed byte-model identical to the recorded queue.
- [x] **Step 7: Record receipt, run final unified contracts and stop before decisions**
  - Report recommendation counts, review tiers, confirmed severities, targeted/full test results and remaining owner decisions. Keep all `owner_decision` values null and state `NO_GO_PENDING_B1_OWNER_DECISIONS`.
  - Evidence: `artifacts/p0-8e-b1-governance-tests-review-2026-08-23/receipt.md`; recommendations are `44 retain / 11 rewrite / 1 drop`, tiers are `6 high-review / 13 medium-review / 37 low-review`, queued-item confirmed High is `0`, and owner decisions are `0 recorded / 56 pending`. The separate compiler High was fixed in Step 6. Post-fix unified suite: `360 passed, 115 subtests passed in 105.44s`.

---

## 2026-08-23 follow-up batch: B1 owner decisions record-only

### Gate boundary and authorization binding

The user explicitly confirmed the immediately preceding proposal. The confirmation is retained only by the SHA-256 binding below. This gate records all `56` decisions equal to their frozen recommendations, with `owner_route=project_owner`, and produces only independent decision JSON/CSV plus a receipt. It does not mutate the source review queue, copy or forward-port files, rewrite configuration, drop `uv.lock`, create or inject Git metadata, install dependencies, run deploy, change Host registration, access production, or enter B2-B6.

- Source review file SHA-256: `beaff077560cba6672bdbaa163e5aa567b96561e20dcd2d25330c6ad19f4a0d5`.
- Source review content SHA-256: `3882afb99260c9eceaaee4d0537bfc76f07fab616e54b93d2eb30fbd7e339efb`.
- Confirmation text SHA-256: `bfabe4e46da6c40f7e4e519a3c907b3aaba2f3562e7e0e69618c1e0315daba5e`.
- Authorized scope SHA-256: `e94581ae64a53cc0c5aee330dc2fa1feef27e0662e64c600d2919537e81f121c`.
- Exact decisions: `44 retain_current_candidate / 11 rewrite_against_canonical / 1 drop_current_candidate`; pending after recording must be `0`.

Single hypothesis: an immutable owner-decision overlay bound to the exact review queue and authorization hashes can close the decision checkpoint without changing either the review evidence or any migration source. A 56/56 reconciliation, deterministic duplicate output and explicit false mutation flags will distinguish “decision recorded” from “forward-port performed.”

### Task 14: Record exact B1 owner decisions

**Files:**
- Create: `paper2skills_common/git_provenance_b1_owner_decisions.py`
- Create: `mas/tests/test_git_provenance_b1_owner_decisions.py`
- Create: `artifacts/p0-8e-b1-governance-tests-owner-decisions-2026-08-23/candidate/b1-owner-decisions.json`
- Create: `artifacts/p0-8e-b1-governance-tests-owner-decisions-2026-08-23/candidate/b1-owner-decisions.csv`
- Create: identical JSON/CSV under `determinism-verify/`
- Create after verification: `artifacts/p0-8e-b1-governance-tests-owner-decisions-2026-08-23/owner-decision-receipt.md`
- Update after verification: this plan only

**Interfaces:**
- `build_b1_owner_decisions(*, review_queue: Mapping[str, Any], review_queue_path: str, review_queue_file_sha256: str, expected_review_content_sha256: str, expected_item_count: int, recorded_at: str, confirmation_text_sha256: str, authorized_scope_sha256: str, owner_route: str) -> dict[str, Any]`
- `verify_b1_owner_decisions_hash(decisions: Mapping[str, Any]) -> bool`
- `write_b1_owner_decision_artifacts(*, decisions: Mapping[str, Any], output_dir: Path, repository_root: Path) -> dict[str, Path]`
- CLI requires the exact source file/content hashes, confirmation/scope hashes, `owner_route=project_owner`, one fixed timezone-aware timestamp and exactly two empty repository-local output directories.

- [x] **Step 1: Write RED behavior contracts**
  - Assert `56/56` review IDs and paths reconcile; every decision equals its recommendation and belongs to `allowed_decisions`; counts are exactly `44/11/1`; owner route is exactly `project_owner`; pending is `0`.
  - Assert tampered/pre-decided queues, wrong confirmation or scope hashes, unexpected counts, source symlinks, output paths outside the repository and spreadsheet formulas fail closed.
- [x] **Step 2: Run RED and record the missing-feature failure**
  - Run the new focused test file in the isolated audit runtime; expected initial failure is missing `paper2skills_common.git_provenance_b1_owner_decisions`.
  - Evidence: focused RED was `4 failed`; all four failures were the expected `ModuleNotFoundError` before the implementation existed.
- [x] **Step 3: Implement the minimum decision compiler**
  - Reuse the verified B1 review digest; copy only content-free review identifiers/hashes/reason codes into a separate decision overlay.
  - Store the user confirmation only as SHA-256; personal identity remains unrecorded. Keep every forward-port/migration/Host/remote/production flag false.
- [x] **Step 4: Run GREEN and static verification**
  - Re-run the identical focused command, then Pyright for the new module/test and the existing review/manifest governance tests.
  - Evidence: the first minimum implementation made the identical focused command `4 passed in 0.03s`; Pyright reported `0 errors, 0 warnings`; manifest/review/decision provenance tests passed `13 passed in 1.66s`.
- [x] **Step 5: Generate and reconcile real outputs twice**
  - Require `2/2` byte-identical JSON/CSV outputs, valid internal digest, `56/56` exact reconciliation, `0` pending, source review file SHA unchanged and no raw contents or absolute local paths.
  - Evidence: decision set `p2s-git-b1-decisions-a842b2621efa5e5c`; duplicate JSON/CSV are `2/2` byte-identical; internal digest and CSV reconciliation are valid `56/56`; decision counts are `44/11/1`; pending is `0`; source review SHA remains `beaff077560cba6672bdbaa163e5aa567b96561e20dcd2d25330c6ad19f4a0d5`; forbidden-content/path scan has 0 matches; all 14 mutation flags are false.
- [x] **Step 6: Record receipt, run final unified contracts and stop before execution**
  - State `PASS_L2_LOCAL_B1_OWNER_DECISIONS_RECORDED` for this checkpoint while the wider migration remains `NO_GO_PENDING_B1_FORWARD_PORT_GATE`.
  - Do not execute retain/rewrite/drop, do not enter B2 and do not present decision recording as migration completion.
  - Evidence: `artifacts/p0-8e-b1-governance-tests-owner-decisions-2026-08-23/owner-decision-receipt.md`; `56/56` decisions recorded, `0` pending, `2/2` duplicate outputs byte-identical, original review queue unchanged, and unified contracts passed `364 passed, 115 subtests passed in 101.47s`.

---

## 2026-08-23 follow-up batch: B1 selective forward-port readiness only

### Gate boundary

This gate converts the exact `44 retain / 11 rewrite / 1 drop` owner-decision set into a deterministic per-item execution plan. It does not execute those decisions. Source copy, configuration rewrite, `uv.lock` removal/regeneration, Git metadata/branch/commit, dependency installation, B2-B6 execution, build/deploy, Host mutation and production access remain outside scope.

Fresh read-only manifest comparison found source-universe drift after the frozen decision set: B1 is `58` versus frozen `56`, B2 is `73` versus frozen `71`, and B3 remains `70`. The four added B1/B2 review/decision module and test paths have no independent owner decision. Therefore this gate must fail closed even when all original 56 items have plans.

Single hypothesis: binding the frozen decisions to a fresh B1-B3 tracked subset and explicit dependency waves will prevent stale `56/56` coverage from being interpreted as execution readiness.

### Task 15: Compile B1 forward-port readiness and stop at delta gate

**Files:**
- Modify: `paper2skills_common/git_provenance_b1_owner_decisions.py`
- Modify: `mas/tests/test_git_provenance_b1_owner_decisions.py`
- Create: `docs/superpowers/plans/2026-08-23-b1-forward-port-readiness.md`
- Create: `artifacts/p0-8e-b1-forward-port-readiness-2026-08-23/candidate/{b1-forward-port-plan.json,b1-forward-port-todo.csv,b1-forward-port-summary.md}`
- Create: identical set under `determinism-verify/`
- Create: `artifacts/p0-8e-b1-forward-port-readiness-2026-08-23/receipt.md`

- [x] **Step 1: Reproduce frozen/current source-universe drift**
  - Evidence: B1 `56→58`, B2 `71→73`, B3 `70→70`; added 4, removed 0, changed 0.
- [x] **Step 2: Compile per-item operation, dependency, wave, rollback and verification maps**
  - Evidence: `56/56` items planned; W1/W2/W3/W4/W5 counts are `2/5/17/27/5`; `39` items depend on B2 and `33` on B3; current execution-ready is `0`.
- [x] **Step 3: Apply the two-round minimum-debug discipline**
  - Evidence: Round 1 RED `4 failed, 4 passed` → GREEN `8 passed`; Round 2 B5 self-perturbation RED `1 failed, 8 passed` → GREEN `9 passed in 0.04s`. The second fix binds the B1-B3 tracked-subset digest, so unrelated B5 evidence does not change the plan.
- [x] **Step 4: Generate deterministic content-free artifacts**
  - Evidence: plan content SHA `3512a23d54fd17a3e2fc5cbbaea4af5b8d5fad1ac308f4e76e9595d2a3b04c3c`; candidate/verify `3/3` byte-identical; `56/56` CSV/JSON reconciliation; forbidden path/content scan 0 matches; mutation flags `14/14 false`.
- [x] **Step 5: Verify and stop before execution**
  - Evidence: provenance contracts `18 passed`; Pyright 0 errors; current B1 matrix `40` Python paths, `305 passed, 115 subtests passed in 109.04s`; receipt recorded. Overall status remains `NO_GO_PENDING_B1_B2_DELTA_PROVENANCE_GATE`.

The next independent gate is `B1-B2 delta provenance review and owner decisions` for the four added paths. It still must not establish the target branch or execute forward-port; those require later separate authorization.

---

## 2026-08-23 follow-up batch: B1-B2 exact delta provenance and owner decisions

### Gate boundary

This gate reviews and records owner decisions for exactly four current-only governance paths. It does not establish a Git target or execute any decision. Branch/worktree creation, source copy/rewrite/drop, forward-port, lockfile regeneration, dependency installation, B2/B3 execution, build/deploy, Host mutation and production access remain outside scope.

Single hypothesis: the direct delta blocker is the lack of provenance and owner-decision coverage for the two compiler + contract-test pairs added after the frozen 56-item B1 decision set. Exact four-path reconciliation should close only that blocker and leave the project at an isolated Git target gate.

### Task 16: Reconcile exact four-path B1/B2 delta and stop before Git target

**Files:**
- Modify: `paper2skills_common/git_provenance_b1_owner_decisions.py`
- Modify: `mas/tests/test_git_provenance_b1_owner_decisions.py`
- Create: `docs/superpowers/plans/2026-08-23-b1-b2-delta-provenance-decisions.md`
- Create: `artifacts/p0-8e-b1-b2-delta-provenance-decisions-2026-08-23/candidate/{b1-b2-delta-owner-decisions.json,b1-b2-delta-owner-decisions.csv,b1-b2-delta-review-summary.md}`
- Create: identical set under `determinism-verify/`
- Create: `artifacts/p0-8e-b1-b2-delta-provenance-decisions-2026-08-23/receipt.md`

- [x] **Step 1: Reproduce and review the exact delta**
  - Evidence: B1 `56→58`, B2 `71→73`, B3 `70→70`; added four exact paths, removed `0`, changed `0`; focused baseline and Pyright passed; confirmed High `0`.
- [x] **Step 2: Add fail-closed TDD contracts and the minimum compiler extension**
  - Evidence: RED `3 failed, 9 passed` at missing interfaces; implementation improved to `1 failed, 11 passed`; exact test-fixture correction produced `12 passed in 0.07s`. Fifth path, hash drift, symlink, plan tampering, content leakage and self-perturbation are covered.
- [x] **Step 3: Record all four owner decisions without execution**
  - Evidence: decision set `p2s-git-b1-b2-delta-decisions-91ac6c777d8295d5`; `4 retain / 0 rewrite / 0 drop / 0 defer`; pending `0`; confirmed High `0`; two compiler/test dependency units recorded; mutation flags `16/16 false`.
- [x] **Step 4: Generate deterministic content-free artifacts**
  - Evidence: internal content SHA `515327714b868ac58b61f71395890cdd59376b9474cd63397888aebced8c51e0`; candidate/verify `3/3` byte-identical; CSV `4/4`; forbidden content/path scan `0` matches; post-artifact rescan remains self-stable. Final self-review corrected the subprocess risk signal to the review compiler and added an exact regression assertion before regenerating all artifacts.
- [x] **Step 5: Verify and stop before Git target**
  - Evidence: final focused `12 passed in 0.08s`; provenance + post-document Markdown link contracts `22 passed in 1.72s`; Pyright `0 errors`; final current B1 `40` Python test paths `308 passed, 115 subtests passed in 104.50s`; exact delta remains added `4`, removed `0`, changed `0`. Gate result is `PASS_L2_LOCAL_B1_B2_DELTA_OWNER_DECISIONS_RECORDED`; wider state is `NO_GO_PENDING_ISOLATED_GIT_TARGET_GATE`.

The next independent gate is `isolated Git target planning/readiness`. It requires separate authorization and must still stop before copying or forward-porting any source.

---

## 2026-08-23 follow-up batch: isolated Git target planning/readiness only

### Gate boundary

This gate evaluates canonical Git hygiene, worktree/ref/path collisions, target placement, capacity and rollback planning. It does not create a branch, worktree, directory or ref and does not copy or forward-port any source. It also avoids modifying the four B1/B2 paths whose final owner decisions were just recorded.

Single hypothesis: canonical Git hygiene is ready, but safe target establishment is blocked by insufficient free space and missing owner authorization for a repository-external worktree location.

### Task 17: Assess isolated Git target and fail closed before creation

**Files:**
- Create: `docs/superpowers/plans/2026-08-23-isolated-git-target-readiness.md`
- Create: `artifacts/p0-8e-isolated-git-target-readiness-2026-08-23/candidate/{isolated-git-target-readiness.json,isolated-git-target-todo.csv,isolated-git-target-summary.md}`
- Create: identical set under `determinism-verify/`
- Create: `artifacts/p0-8e-isolated-git-target-readiness-2026-08-23/receipt.md`
- Update: `AGENTS.md`

- [x] **Step 1: Verify immutable source and canonical hygiene**
  - Evidence: prior decision set `p2s-git-b1-b2-delta-decisions-91ac6c777d8295d5` remains valid; canonical `main` is clean at exact HEAD/tree; one normal worktree, no detached/locked/prunable/stale findings.
- [x] **Step 2: Verify branch/path/location conditions read-only**
  - Evidence: branch `codex/p0-8e-b1-forward-port-91ac6c77`, local/remote tracking refs and repository-external sibling target are absent; target parent exists. Project-local `.worktrees` is absent/unignored, so the recommended external sibling avoids changing exact canonical `.gitignore`.
- [x] **Step 3: Calculate a capacity guard and stop on shortfall**
  - Evidence: tracked tree `2.317 GiB`, actual canonical worktree `2.331 GiB`, estimated checkout with overhead `2.681 GiB`, reserve `6 GiB`, required free `8.681 GiB`. Artifact snapshot free is `3.718 GiB`, shortfall `4.963 GiB`; no eligible mounted volume with free ≥ `10 GiB`.
- [x] **Step 4: Generate deterministic readiness evidence**
  - Evidence: readiness ID `p2s-git-target-readiness-7eb2e215687e9e56`; content SHA `214b2b46d9587decb010c62a4a844734453099ed17c16a0a94136f8ee8df6427`; `3 pass / 3 blocked`; candidate/verify `3/3` byte-identical; CSV `6/6`; forbidden matches `0`; mutation flags `17/17 false`.
- [x] **Step 5: Re-probe, verify documentation and record final receipt**
  - Evidence: exact-delta remains B1/B2/B3 `58/73/70`, added `4`, removed `0`, changed `0`, tracked-subset SHA-256 `9c5f1c6e14fbda28c5621da13c8405c0010f7564331312ecf4662b17a59b66f4`; canonical remains exact/clean with one normal worktree and zero ref/path collision. Readiness digest is valid, candidate/verify `3/3`, CSV `6/6`, blocked `3`, forbidden `0`, mutation `17/17 false`; Markdown link contract is `1 passed in 0.01s`. Fresh free space is `5148069888` bytes against guard `9320754996`, so shortfall remains `4172685108` bytes and no target was created.

Current gate result is expected to be `PASS_L2_LOCAL_ISOLATED_GIT_TARGET_READINESS_ASSESSED`; wider status remains `NO_GO_PENDING_DISK_CAPACITY_AND_WORKTREE_LOCATION_AUTHORIZATION`. The next independent gate must address capacity with an exact allowlist and obtain an owner location decision before target creation.

---

## 2026-08-24 follow-up batch: broader storage capacity read-only inventory

### Gate boundary

This gate is read-only and aggregate-only. It may inspect allocated size, ownership, device, symlink/type counts, process counts, open-file counts, Git status counts and marker existence for fixed cache and temp roots. It does not read file contents, scan/count Docker, delete or move anything, stop processes, create a branch/worktree/ref, install dependencies, access production or execute forward-port.

Single hypothesis in Round 1: standard rebuildable caches can cover the exact `9320754996` byte guard. The hypothesis was initially supported at `4274810880` free bytes, then refuted when the identical guard at `1124495360` free bytes left a `2065551156` byte shortfall after every clean cache candidate. Round 2 tested visible snapshots, deleted-open files and current writable growth; none explained the full `3150315520` byte loss, so the third diagnostic expansion was stopped.

### Task 18: Compile capacity inventory and stop before cleanup

**Files:**
- Create: `docs/superpowers/plans/2026-08-24-storage-capacity-readonly-inventory.md`
- Create: `artifacts/p0-8e-storage-capacity-readonly-inventory-2026-08-24/candidate/{storage-capacity-inventory.json,storage-capacity-cleanup-allowlist.csv,storage-capacity-summary.md}`
- Create: identical set under `determinism-verify/`
- Create: `artifacts/p0-8e-storage-capacity-readonly-inventory-2026-08-24/receipt.md`
- Update: `AGENTS.md`

- [x] **Step 1: Revalidate exact target guard and Git boundary**
  - Evidence: canonical HEAD/tree remain exact and clean, worktree count is `1`, target absent; required free remains `9320754996` bytes.
- [x] **Step 2: Scan bounded standard caches and exact guards**
  - Evidence: primary `.npm/_cacache` is `5565665280` bytes with `18377` entries and zero symlink/owner/device/error/open-file findings. Six clean secondary roots total `565043200` bytes. npm npx, OpenCode, uv and Hugging Face are blocked by symlink/open/process findings; Docker is excluded.
- [x] **Step 3: Characterize `/private/tmp` without treating names as deletion proof**
  - Evidence: total `7852855296` bytes. The largest `4762939392` byte item is a dirty Git workspace with `21` tracked modifications and `31` untracked items, so it is preserved. The `27` hash-bound `p2s-*` roots total `2725761024` bytes, with `14` build markers and `2` venv markers, but source/uniqueness evidence is pending.
- [x] **Step 4: Apply two-round stop-loss discipline**
  - Evidence: Round 1 changed from theoretical pass to a latest `2065551156` byte shortfall; Round 2 found snapshots `0`, deleted-open unique `377455840` bytes and five-second writable growth `22208` bytes, insufficient to explain the loss. Modification rounds are `0`; no third diagnostic expansion occurred.
- [x] **Step 5: Generate deterministic inventory artifacts**
  - Evidence: inventory `p2s-storage-capacity-2ede0fccfa2307ab`; content SHA `a56296dc777368731fc9be26c18436e84efe027b6822b954405c1e621d80af67`; candidate/verify target is `3/3` byte-identical; CSV target is `15/15`; mutation target is `18/18 false`.
- [x] **Step 6: Final verification, receipt and stop before cleanup**
  - Evidence: internal SHA `a56296dc777368731fc9be26c18436e84efe027b6822b954405c1e621d80af67` valid; candidate/verify `3/3`, CSV `15/15`, forbidden scan `0`, mutation flags `18/18 false`; Markdown contract `1 passed in 0.02s`. Canonical remains exact/clean, worktree count `1`, target absent; B1/B2/B3 remains `58/73/70` with delta `4/0/0`. Final free `4863725568` bytes is still below guard by `4457029428` bytes; cleanup and target creation remain false.

The next independent gate is a hash-bound, read-only provenance review of the `27` `p2s-*` temp roots plus an owner decision on the recommended repository-external sibling location. Cleanup and target creation remain separate, unauthorized gates.

---

## 2026-08-24 follow-up batch: hash-bound P2S temp provenance review

### Gate boundary

This gate is directory-only, metadata-only and read-only. It may bind each prior `p2s-*` directory root to a basename SHA-256, allocated bytes, tree guards, marker counts, repository-reference count, generated-output shape and owner-review disposition. It does not read temp file contents, emit raw temp basenames, delete/move/modify data, stop processes, create Git refs/worktrees, build/deploy, access production or scan Docker.

Single hypothesis: the 27-root queue contains pure generator-owned outputs that can be isolated from evidence/runtime/unknown roots by a deterministic fail-closed classifier. The prediction was met without mutation: `13` roots satisfy every candidate condition, while `9` evidence roots and `5` insufficient-evidence roots remain protected.

### Task 19: Compile provenance queue and stop before owner decisions

**Files:**
- Create: `docs/superpowers/plans/2026-08-24-p2s-temp-provenance-review.md`
- Create: `artifacts/p0-8e-p2s-temp-provenance-review-2026-08-24/candidate/{p2s-temp-provenance-review.json,p2s-temp-owner-review.csv,p2s-temp-provenance-summary.md}`
- Create: identical set under `determinism-verify/`
- Create: `artifacts/p0-8e-p2s-temp-provenance-review-2026-08-24/receipt.md`
- Update: `AGENTS.md`

- [x] **Step 1: Freeze the directory-root scope**
  - Evidence: first probe observed 39 same-prefix top-level entries; the minimum directory-only correction excluded 12 regular files and reproduced the prior 27 roots. Final path-set SHA-256 is `36d77152b766a18930f18d5478094fca2da0c3bae5d7c8f612f006eaab0113b3`.
- [x] **Step 2: Gather content-free provenance guards**
  - Evidence: all roots received allocated-size, owner/device/symlink/stat, lsof, Git/venv/build/evidence marker, repository-reference and generated-output-shape fields. Raw basenames and temp file contents were not emitted/read.
- [x] **Step 3: Apply fail-closed classification**
  - Evidence: `13` rebuildable candidates / `1592164352` bytes; `9` preserve-evidence / `742760448` bytes; `0` active-runtime; `5` defer / `390836224` bytes. All 27 roots and `2725761024` bytes reconcile.
- [x] **Step 4: Record owner route without granting authority**
  - Evidence: external sibling is recommended and its parent/path/ref read-only guards pass, but `location_owner_decision=null`, `target_creation_authorized=false`, per-root `owner_decision=null` and `cleanup_authorized=false`.
- [x] **Step 5: Generate deterministic artifacts and verify boundaries**
  - Evidence: review `p2s-temp-provenance-e62b452cf5c6faa8`; internal SHA `c8baa127009bfefa92bde584a223641b54bfb2788d3f7f70157af966aab52bbb`; candidate/verify `3/3`; CSV `27/27`; candidate guards `13/13`; forbidden/raw-basename matches `0`; mutation `18/18 false`.
- [x] **Step 6: Revalidate Git, capacity and documentation**
  - Evidence: Markdown contract `1 passed in 0.01s`; same-path metadata replay is `27/27` exact with candidate guards `13/13`. Canonical remains exact/clean with one worktree and absent target/ref. B1/B2/B3 remains `58/73/70`, delta `4/0/0`, tracked SHA `9c5f1c6e14fbda28c5621da13c8405c0010f7564331312ecf4662b17a59b66f4`. Fresh verification set F2 has three free samples below the guard; its last shortfall is `4111732532` bytes.

Current result is `PASS_L2_LOCAL_P2S_TEMP_PROVENANCE_REVIEW_ASSESSED`; wider status remains `NO_GO_PENDING_OWNER_CLEANUP_AND_LOCATION_DECISIONS`. The next independent gate requires explicit owner decisions on the exact 13-root cleanup allowlist and the recommended sibling location; neither cleanup nor target creation is implied by this receipt.

---

## 2026-08-24 follow-up batch: primary npm cache capacity remediation

### Gate boundary

This gate is an explicitly authorized local side effect limited to children of `HOME/.npm/_cacache`; the target root is preserved. It does not touch secondary caches, P2S temp roots/files, processes, dependencies, Git, Docker, secrets or production, and it does not create a branch/worktree/ref or execute forward-port.

Single hypothesis: primary npm content-addressed cache alone can clear the exact `9320754996` byte capacity guard. The prediction was met in one modification round; the same-path five-sample postcheck passed and all scope sentinels remained exact.

### Task 20: Execute one exact primary-cache cleanup and stop

**Files:**
- Create: `docs/superpowers/plans/2026-08-24-primary-npm-cache-capacity-remediation.md`
- Create: `artifacts/p0-8e-primary-npm-cache-capacity-remediation-2026-08-24/preflight/primary-npm-cache-preflight.json`
- Create: `artifacts/p0-8e-primary-npm-cache-capacity-remediation-2026-08-24/postcheck/primary-npm-cache-postcheck.json`
- Create: `artifacts/p0-8e-primary-npm-cache-capacity-remediation-2026-08-24/receipt.md`
- Update: `AGENTS.md`

- [x] **Step 1: Freeze authorization, hypothesis and exact target**
  - Evidence: authorization binding `8efd2bd13c9b52b40e98facb0c63c7f1104e5ab0acb52c8fa43015dc841a398b`; only target children authorized; one destructive round maximum.
- [x] **Step 2: Replay all freshness guards before mutation**
  - Evidence: exact path/inode/owner/device/mode/tree/du, zero symlink/stat/open/process findings, dry-run `18377/18377`, npm sibling/P2S/Git sentinels exact, current capacity still below guard and predicted margin positive.
- [x] **Step 3: Apply the smallest modification once**
  - Evidence: exact `find -P ... -xdev -depth -mindepth 1 -delete` invocation count `1`, return code `0`, deleted entries `18377`; root preserved with exact binding and zero children.
- [x] **Step 4: Run the identical stable reproduction**
  - Evidence: target allocated bytes `5565665280 -> 0`; five free-space samples all pass, minimum free `10700648448` and minimum guard margin `1379893452` bytes. Result is `improved_resolved`; no second destructive command ran.
- [x] **Step 5: Reconcile scope and existing migration evidence**
  - Evidence: six npm siblings exact; P2S remains `27` roots / `12` regular files / `2725761024` bytes with the same path-set; canonical remains exact/clean with one worktree and absent target/ref; B1/B2/B3 remains `58/73/70`, delta `4/0/0`, tracked SHA exact.
- [x] **Step 6: Validate artifacts, documentation and evidence grade**
  - Evidence: pre/post SHA-256 `5d58be2bb419579c8faab14f5dd2c66d8560eded9b8abaf9e6d9753452d91563` / `d2ebd751259f432a25dd31c69f97cf0213348f686eed0f3ffbd236db01a24b7a`; artifact contract pass; Markdown contract `1 passed in 0.01s`; B1/B2/B3 replay exact; full pytest `373` collected with exit `0` and `1` skipped; final document contract `14/14` pass; production unchanged.

Current gate result is `PASS_L4_LOCAL_PRIMARY_NPM_CACHE_CAPACITY_REMEDIATED`; wider status is now `NO_GO_PENDING_WORKTREE_LOCATION_AND_TARGET_CREATION_AUTHORIZATION`. The 13 P2S generated-output candidates remain unauthorized and preserved, but are no longer a capacity prerequisite. Target creation still requires a fresh capacity replay, an explicit location decision and separate authorization.

---

## 2026-08-24 follow-up batch: worktree location and target creation final preflight

### Gate boundary

This gate is read-only for Git, filesystem capacity, target path/ref and B1/B2/B3 source bindings. It writes only local governance plans and content-free evidence. It does not create a branch/worktree/ref, copy or forward-port source, clean storage, install dependencies, build/deploy, access production, modify a database or read secrets.

Single hypothesis: after the authorized primary npm cache remediation, all technical prerequisites for isolated target establishment remain green and only the worktree location owner decision plus target creation authorization are missing. The identical five-sample reproduction rejected that hypothesis: Git/source/path guards remain exact, but capacity regressed below the fixed guard.

### Task 21: Revalidate target readiness and fail closed on capacity regression

**Files:**
- Create: `docs/superpowers/plans/2026-08-24-worktree-location-target-creation-preflight.md`
- Create: `artifacts/p0-8e-worktree-location-target-creation-preflight-2026-08-24/candidate/{worktree-location-target-creation-preflight.json,worktree-location-target-creation-todo.csv,worktree-location-target-creation-summary.md}`
- Create: identical set under `determinism-verify/`
- Create: `artifacts/p0-8e-worktree-location-target-creation-preflight-2026-08-24/receipt.md`
- Update: `AGENTS.md`

- [x] **Step 1: Freeze authorization and the same reproduction**
  - Evidence: current instruction is interpreted only as read-only preflight plus repository evidence; `location_owner_decision=null` and `target_creation_authorized=false`. One hypothesis and the improve/no-change/worse classification are recorded before any target mutation.
- [x] **Step 2: Revalidate canonical, path/ref and source universe**
  - Evidence: functional tree remains non-Git; canonical is clean `main` at exact HEAD/tree with one worktree; proposed local/remote ref and target are absent; external parent guards pass. B1/B2/B3 remains `58/73/70`, added `4`, removed `0`, changed `0`, tracked SHA exact.
- [x] **Step 3: Run the identical capacity reproduction**
  - Evidence: first five samples are `0/5` against guard `9320754996`; minimum free `6627848192`, shortfall `2692906804` bytes. The verification replay is also `0/5` and declines to `4536696832`, shortfall `4784058164` bytes. The two minima differ by `2091151360` bytes; compared with the saved postcheck minimum, latest free space has regressed `6163951616` bytes. Primary npm cache remains `0` allocated bytes, so cache regrowth is excluded.
- [x] **Step 4: Compile deterministic recommendation and TODO evidence**
  - Evidence: repository-external sibling remains conditionally recommended, canonical direct and project-local `.worktrees` remain not recommended. Candidate/verify target is `3/3` byte-identical; CSV is `7/7`; mutation flags are all false; secret-pattern scan is zero.
- [x] **Step 5: Stop before target creation**
  - Evidence: hypothesis result is `rejected_by_capacity_regression`, classification `worse_stop_loss_after_two_readonly_reproductions`; both rounds performed zero capacity/Git modification. Branch/worktree/ref/forward-port/build/deploy/database/production/secrets boundaries remain false. No third probe or cleanup is allowed before owner confirms a bounded, metadata-only capacity regression delta inventory with no deletion and no Docker scan.

Current gate result is `PASS_L2_LOCAL_WORKTREE_TARGET_PREFLIGHT_ASSESSED`; wider status is `NO_GO_CAPACITY_REGRESSION_AND_PENDING_WORKTREE_LOCATION_TARGET_CREATION_AUTHORIZATION`. The saved primary-cache remediation receipt remains valid for its observation time, but it is no longer current capacity evidence. Stop-loss is active after two worsening read-only reproductions; no target may be created until a newly authorized diagnostic gate explains/remediates the regression, a fresh five-sample guard passes and both location and target-creation authority are explicit.

---

## 2026-08-24 follow-up batch: bounded capacity regression delta inventory

### Gate boundary

This gate is local, read-only and metadata-only. It compares the exact 15 previously inventoried logical surfaces against their saved allocated-byte baselines, repeats the same scanner twice and stops after the single predeclared hypothesis is assessed. It does not delete or move data, stop processes, inspect Docker, read file contents or secrets, create a branch/worktree/ref, forward-port code, build/deploy, access production or modify a database.

Single hypothesis: positive allocated-byte deltas in the exact 15 bounded surfaces are sufficient to cover the current capacity shortfall. Both identical rounds rejected the prediction while preserving exact item, P2S and Git/target identities.

### Task 22: Attribute bounded deltas and stop before any cleanup or target action

**Files:**
- Create: `docs/superpowers/plans/2026-08-24-capacity-regression-delta-inventory.md`
- Create: `artifacts/p0-8e-capacity-regression-delta-inventory-2026-08-24/candidate/{capacity-regression-delta-inventory.json,capacity-regression-delta-todo.csv,capacity-regression-delta-summary.md}`
- Create: identical set under `determinism-verify/`
- Create: `artifacts/p0-8e-capacity-regression-delta-inventory-2026-08-24/receipt.md`
- Update: `AGENTS.md`

- [x] **Step 1: Freeze source bindings, scope and one hypothesis**
  - Evidence: four source artifacts bind to SHA-256 `642a27812a3d535fc5e70b0d6670eee83848fb3229dc7fe4d12aea979a80092c`, `54190f4621ce26294b0c5d9194261d9db5ddf50609ca35753cc8e8de8ff2f5f5`, `d2ebd751259f432a25dd31c69f97cf0213348f686eed0f3ffbd236db01a24b7a` and `fbf639fec1b8b55269b3f4a5a64b9e39f3961ea562fb950ce454e869dc94a4f4`; cleanup/location/target authority remains false/null/false.
- [x] **Step 2: Run the exact metadata-only scanner twice**
  - Evidence: Round 1 minimum free `6311116800`, shortfall `3009638196`; Round 2 minimum free `6311661568`, shortfall `3009093428`. Both rounds resolve 15/15 roots, P2S 27/27 hash identity, dirty-root match 1, snapshots 0 and exact Git/target boundaries.
- [x] **Step 3: Assess the hypothesis and apply the two-round stop rule**
  - Evidence: 14/15 deltas are zero; the sole positive delta is blocked OpenCode cache `24576` bytes. Coverage is about `0.00000817`, so result is `no_change_hypothesis_rejected`. No second hypothesis or third disk scan ran. A classifier-only bug around integer worktree count was corrected against frozen evidence without rescanning.
- [x] **Step 4: Reconcile known safe capacity without executing cleanup**
  - Evidence: six conditional secondary caches `565043200` plus 13 P2S generated candidates `1592164352` total `2157207552` bytes, still below Round 2 shortfall by `851885876` bytes. Cleanup is therefore neither authorized nor recommended now.
- [x] **Step 5: Generate deterministic evidence and stop at the next owner gate**
  - Evidence: candidate/verify is `3/3` byte-identical; JSON has `2` rounds and `15` items, CSV has `6` TODO rows, forbidden/raw-basename scans pass and all mutation flags are false. Final receipt records focused documentation and Git/target boundary checks.

Current gate result is `PASS_L2_LOCAL_CAPACITY_REGRESSION_DELTA_INVENTORY_ASSESSED`; wider status remains `NO_GO_CAPACITY_SOURCE_UNEXPLAINED_AND_PENDING_LOCATION_TARGET_AUTHORIZATION`. The exact 15-surface hypothesis is rejected, while about `3.01 GB` remains unattributed. The next independent gate needs owner authorization for a broader but still aggregate-only volume attribution allowlist, or an owner-supplied eligible external volume. Neither route authorizes cleanup, Git target creation or forward-port.
