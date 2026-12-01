# paper2skills-code 取证报告（2026-12-01）

目的：判断 `paper2skills-code`（1,063 个模块目录 / 1,353 个 py / 约 17 万行，占图谱 65% 节点）是否为可归档的孤岛。明细：[code-modules-forensics-2026-12-01.csv](code-modules-forensics-2026-12-01.csv)。

## 结论（先更正上轮判断）
上轮「80% 模块无引用」是**按目录名子串匹配**得出的，口径错误。正确的卡↔模块映射是流水线契约 `module_name_for_skill()`（`paper2skills_common/assets.py`），按它重算后：**它不是无主孤岛，但也不是卡片 ③ 的副本；是一层几乎无人维护、无运行时消费者的薄脚手架。**

## 证据
| 维度 | 实测 |
|---|---|
| 流水线契约 | 萃取步 `extraction.py` 把 `code_path` 写成 `paper2skills-code/<domain>/<module>`，并期望 `__init__/model/example/test_model` 四件；`assets.py` 的资产清单、`paper-同步/sync.py` 都读写该目录 |
| 契约履约 | 1,360 张卡中：有对应模块 835（61%）、仅 vault 525；有模块的卡里仅 **6** 个带测试；全部 1,063 个模块中 `example.py` 仅 5 个、`test_*.py` 仅 22 个；14 个无 `model.py` |
| 运行时消费者 | `paper2skills-services` / `mas` / `paper2skills_common` / `build_playbook.py` **均不 import、不引用**这些模块；站点不展示模块代码 |
| 与卡片 ③ 的关系 | 835 对逐行比较：中位 Jaccard **0.02**；37 对 ≥0.6（近似副本）、2 对中等、**782 对 <0.25（独立实现）**。卡片 ③ 代码中位 159 行且 99.9% 可运行打印 `[✓]`；模块中位仅 57 行 |
| 新鲜度 | 1,020/1,024 个 `model.py` 的 mtime 在 2026-08（批量生成/恢复），之后仅 4 个被改；卡片在 10 月后多轮重建，模块未跟进 |
| 语法/占位 | 无语法错误；13 个含 `TODO/NotImplementedError/pass` 占位。pytest 在默认解释器中未装，**模块测试本轮未执行** |
| 孤立模块 | 228 个模块在契约下**没有任何卡片**：其中 118 个与某张现存卡片名字相近（疑为合并/改名后遗留，如 `agent_ab_testing_2025`↔`Skill-Agentic-AB-Testing`），110 个无近似卡片 |

## 分类与建议（均未执行，等你裁定）
| 类别 | 数量 | 建议 |
|---|---|---|
| `thin_independent_scaffold` | 782 | 价值最低（比 ③ 薄、不运行、无消费者）。不要直接删：先决定**流水线契约**是否仍要求模块层 |
| `dup_of_card_code3` | 37 | 与 ③ 近似重复，可在契约调整后合并/归档 |
| `orphan_renamed_candidate` | 118 | 改名/合并遗留，建议逐个并入对应卡或归档 |
| `orphan_no_card` | 110 | 无卡片、无名近似卡，最先可归档（走 `archive/` + MANIFEST，git 可回滚） |
| 其余（无 model.py 等） | 约 16 | 随上述处理 |

## 核心决策（需要你拍板）
流水线现在有两套「代码真值」：卡片 ③（站点展示、已被 10 月多轮治理，可运行率 99.9%）与 `paper2skills-code` 模块（未治理）。建议**把卡片 ③ 定为唯一代码真值**，模块层降级为可选导出；这需要同时改 `extraction.py` 的 `expected_code_files`、`assets.py` 的 `has_tests` 口径与 `sync.py`，并用 `mas/tests` 的合同测试验收。若你想保留模块层，则应补测试与 CI，而不是归档。

## 执行记录（2026-12-01，用户确认后）
- 以「卡片 ③ 为唯一代码真值」为方向；本轮只做低风险一步：归档 `orphan_no_card` 中**按路径无任何引用**的模块。
- 复核过程中发现首轮按目录名子串匹配会把 `did/iv/mediation` 等短名误判为被引用，改用 `<domain>/<module>` 路径匹配：110 个 `orphan_no_card` 中 **68 个**无任何非归档引用（包括 `paper2skills-code` 内部 import），已用 `git mv` 移入 `archive/code-orphans-2026-12-01/`（136 个文件，`MANIFEST.json` 含 sha256，`RESTORE.sh` 一键还原）。
- 其余 **42 个**仍被引用——大多是自动生成的 `skill_asset_inventory.json` / `sync_status.json`（共 20 个，重新生成即可消除）以及个别 vault 卡片文字，未动。
- 验证：资产清单仍 1360 卡 / 835 有模块（孤立模块不在其映射内，数字不变）；`mas/tests` + `playbook-generator/tests` 294 passed；`validate_taxonomy_assets.py` PASS。`paper2skills-services/tests` 因本机缺依赖在收集阶段报错（与本次变更无关，未处理）。
- 待办：①改 `extraction.py` 的 `expected_code_files` / `assets.py` 的 `has_tests` / `sync.py` 以降级模块层；②118 个 `orphan_renamed_candidate` 逐个并入卡片或归档；③剩余 42 个 `orphan_no_card` 先重生成 inventory/sync_status 再复判。

## 契约降级执行记录（2026-12-01，第二步）
「卡片 ③ 为唯一代码真值，`paper2skills-code` 模块层为可选导出」已落到契约，全部为**加字段、不改既有字段语义**：
- `paper2skills_common/assets.py`：新增 `card_has_code3()`；资产清单每条新增 `card_code3`（③ 段有围栏代码块）与 `code_layer`（`module` / `card_only` / `none`）。实测 1,360 张卡全部 `card_code3=true`；`module` 835、`card_only` 525。既有 `code_path` / `has_tests` / `verification_status`（含 `vault_only`）不变，下游图谱/MCP 工具的输出不受影响。
- `paper2skills_common/extraction.py`：manifest 中 `expected_code_files` 改为 `required_code_files: []` + `optional_code_files: [...]`，并新增 `canonical_code: skill_card_section_3`、`code_layer: optional`（全仓无其他读取 `expected_code_files` 的代码）。
- `paper-同步/scripts/sync.py`：`sync_code` 在无模块目录但卡片 ③ 有代码时记为「跳过·成功」，不再报 `source directory not found`。
- `paper-同步/scripts/build_fitness_snapshot.py`：卡片 ③ 有代码与有模块同样计入 0.30 代码分（**仅在重新生成 `fitness-snapshot.json` 时生效，本轮未重生成**）。
- `workflow.py` / `doctor.py`：统计新增 `with_card_code`。
- 测试：`mas/tests/test_incremental_workflow.py` 新增 manifest 断言与 `card_has_code3` / `code_layer` 不变式测试；`mas/tests` + `playbook-generator/tests` 共 295 passed，`validate_taxonomy_assets.py` PASS。
- 注意：`vault_only` 这个状态名现在对 525 张卡有误导（它们有 ③ 代码，只是没有模块）；改名会牵动图谱/MCP 输出，留待后续单独裁定。

## 第 1、2 项执行记录（2026-12-01，第三步）
**发现并修复一个真 bug**：`module_name_for_skill()` 与 `sync.py` 用 `str.replace("skill-", "")` 去前缀，会把名字**中间**的 `skill-` 也删掉（`Skill-Auto-Skill-Synthesis` → `auto_synthesis`，`Skill-XSkill-…` → `xmultimodal_…`）。12 张卡因此永远找不到自己已存在的模块目录。改为只去前缀（`re.sub(r"^skill-", "", …)`），`sync.py` 改用同一函数，并加单测。结果：有模块的卡 835 → **847**，模块端孤立数相应减少 12；所有 12 个原先被判为「改名遗留」的模块实为正确模块。

**第 2 项**：重新生成 `skill_asset_inventory.json` 与 `sync_status.json`（派生快照，含 `with_card_code` 汇总）。第一轮留下的 42 个「被引用」孤立模块里，绝大多数是这两份旧快照里的过期条目，重生成后不再被引用。

**第 1 项**：对剩余 148 个孤立模块用「边界敏感路径引用」重新核对（首轮子串匹配会把 `switchback_experiment` 误判为被 `switchback_experiment_design` 引用）。归档第二批 **67 个**（123 个文件）：无任何卡片 / 代码 / 配置引用（仅被历史报告或旧快照提及）、无测试；`MANIFEST.json` 现共 135 条，`RESTORE.sh` 可一键还原。

**刻意保留的 81 个孤立模块**
| 类别 | 数量 | 原因 |
|---|---|---|
| 被卡片正文引用（卡片里写的是旧模块路径） | 约 60 | 归档会让卡片里的路径悬空；应先改卡片指针，再决定留哪个模块 |
| 带测试的孤立模块 | 10 | 常常是对应卡片「契约名模块」的有测试版本（如 `switchback_experiment` vs `switchback_experiment_design`），建议用有测试版替换无测试版，而不是归档 |
| 被 `CLAUDE.md` / 代码引用 | 1 | `causal_inference/uplift_model` |
| 弱匹配的「free」 | 6 | 名字相似度 0.62–0.82 且代码重合度低（如 `mediation`↔`Skill-Model-Calibration`），不是改名，按无主处理待裁定 |

**验证**：`mas/tests` + `playbook-generator/tests` 296 passed；`validate_taxonomy_assets.py` PASS；资产清单 1,360 卡 / 847 有模块 / 6 有测试。`paper2skills-code` 模块目录 1,063 → 928。

## 薄脚手架整体归档（2026-12-01，第四步）
按用户裁定归档「与卡片 ③ 低相似的薄脚手架」。重算后该类为 794 个（原 782 + 修 bug 新映射的 12 个），**归档 766 个（770 个文件）**至 `archive/code-thin-scaffolds-2026-12-01/`（`MANIFEST.json` 含 sha256 / 对应 skill，`RESTORE.sh` 一键还原）。

保护性例外（共 28 个，未归档）：
| 例外 | 数量 | 原因 |
|---|---|---|
| 带测试 | 6 | 模块层里仅有的有测试资产 |
| 被所属卡片正文当作「完整实现/代码路径」引用 | 8 | 归档会让卡片指针悬空；其中如 `gplr_persona_generation` 达 568 行，不是脚手架 |
| 体量 ≥ 200 行 | 14 | 「薄」的判据是与 ③ 低重合，不是行数；这些是实质实现 |
另有 39 个与 ③ 近似的副本、14 个无 `model.py` 的模块不在「薄脚手架」类内，同样保留。

影响与验证：
- `paper2skills-code`：928 → 约 162 个模块目录；资产清单 1,360 卡 / **81 有模块** / 6 有测试，其余 1,279 张 `code_layer=card_only`（卡片 ③ 即代码）。
- 站点重建：1,360 页 / 10,443 边不变；Skill 页「代码块数量 · 路径」里那 766 页不再显示指向 `paper2skills-code` 的路径提示；内链检查通过。图谱/MCP 的 `code_status` 对这些卡变为 `vault_only`（语义上应读作「无模块导出」）。
- `mas/tests` + `playbook-generator/tests` 296 passed；`validate_taxonomy_assets.py` PASS。

## 收尾（2026-12-01，第五步）
- **`vault_only` → `no_module_export`**：资产清单的 `verification_status`、技能图谱的 `code_status`、`build_fitness_snapshot.py` 及 2 处测试同步改名（全仓仅这 5 处使用）。语义不变：表示「没有 `paper2skills-code` 模块导出」，卡片 ③ 照常是代码。站点重建后 `skill-graph-runtime.json` 中有 1,279 条为新值；`mas/tests` + `playbook-generator/tests` 296 passed，校验器 PASS，内链 OK。**⚠ 对外契约变更**：若有外部 MCP / 图谱客户端读取旧值 `vault_only`，需同步。
- **`Makefile` `make build` 汇总行**：原先的 shell 引号 bug 已改为一行 Python，现在正常输出 `>>> Build complete: 1360 Skills / 25 Domains / 10443 Edges`。

## 后续治理收尾（2026-12-01，Item 3a/3b/3c）
- **3a（带测试与动态引用模块晋升）**：12 个历史别名模块（含 9 个实测通过 pytest 的模块、2 个需 torch 的匹配模块、`time_cma_llm_2025` 动态加载模块）已 `git mv` 晋升至规范目录名（`module_name_for_skill(skill_id)`），同步更新卡片与 `CLAUDE.md` 引用。`skill_asset_inventory.json` 有模块卡 81 → **93**，有测试卡 6 → **17**。
- **3b（卡片旧模块路径清理与残余孤立归档）**：`proxy_nps_aipl_workflow`（4,109 行，架构设计文档显式 import）保留为唯一有理孤立例外；其余 61 份文档/卡片中的旧 `paper2skills-code/...` 文本指针统一更新为指向 `本卡 ③「核心算法实现」（历史模块已归档）`，随后将 68 个不再被引用的孤立模块（122 个文件）`git mv` 至 `archive/code-orphans-2026-12-01/`（含 `MANIFEST.json` 与 `RESTORE.sh`）。验证 `Skill-TimeCMA-LLM-Forecasting.md` ③ 运行 rc=0 且打印 `[✓]`，Skill 卡片内 `paper2skills-code/...` 悬空指针为 **0**。
- **3c（`build_playbook.py` 拆分）**：从 10,673 行拆分为编排入口（1,254 行，保留全部 re-export 与 monkeypatch 转发）+ 8 个职责清晰的 `builders/` 模块（`site_config`、`evidence_audit`、`skill_parser`、`page_shell`、`agents_pages`、`catalog_pages`、`commercial_pages`、`interactive_pages`）。固定 `SOURCE_DATE_EPOCH` 对比全站 1,667 个生成文件：除嵌入 `generator_sha256` / `graph_build_id` 的 4 个衍生字段外，其余文件 **SHA-256 逐字节一致**。
- **全量验证**：`mas/tests` + `paper2skills-services/tests` + `playbook-generator/tests` + 9 个晋升模块测试共 **416 passed, 135 subtests passed**；`make lint`（1,360 Skills / 25 Domains / 10,443 Edges）通过；`validate_taxonomy_assets.py` PASS。
