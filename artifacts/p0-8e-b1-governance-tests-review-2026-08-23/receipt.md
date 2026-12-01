# P0-8E B1 governance/tests 只读审查回执

执行日期：`2026-08-23`  
门禁结果：`PASS_L2_LOCAL_B1_REVIEW_ONLY`  
迁移状态：`NO_GO_PENDING_B1_OWNER_DECISIONS`  
证据快照：`2026-08-23T20:03:06+08:00`  
Canonical：`main@dc4912a065b42eadd36303e9b865de78dba2a47c`

## 1. 结论

已对冻结迁移队列中的全部 `56` 个 `B1-governance-tests` 条目完成确定性、内容不外泄的本地只读审查：`39 tests + 17 configuration`，其中 `46 current_only + 10 different`。输出给出审查优先级与分析建议，但 `56/56` owner decision 均保持空值。

冻结队列的六个 high-review 候选没有稳定复现出 confirmed High，因此 `56` 个 B1 原始配置/测试均未修改。最终代码自审另发现并修复了审查编译器自身的一个 confirmed High：内部 symlink 会在类型检查前被解析。没有复制或 forward-port 文件、注入 `.git`、创建分支、提交、推送、安装依赖、执行 deploy、修改 Host、读取秘密、访问生产或进入 B2-B6。

## 2. 稳定复现与最小实现

### 缺少 B1 逐项审查编译器

- 单一根因假设：真正可能达到 High 的风险集中在少量治理配置及相邻合同；精确 hash、无原文 diff 指标和风险信号可在不复制文件的前提下隔离这些条目。
- RED：新增 4 个行为合同后，同一测试文件稳定得到 `4 failed`；共同错误为 `ModuleNotFoundError: No module named 'paper2skills_common.git_provenance_b1_review'`。
- 最小实现：新增一个仅使用 Python 标准库的审查编译器/CLI；逐项校验 source queue、canonical HEAD/cleanliness、current/canonical SHA-256，输出无原文 diff 指标、建议、空 owner decision 与副作用边界。
- 同路径复验：第一轮实现后为 `4 passed in 0.84s`，结果为改善；未发生第二轮代码修改。

### High-review 静态探针误报

- 首次八项静态探针仅 `ci_actions_float_on_major_tags=false`，但工作流原文已确认存在三类 major-tag 引用。
- 单一根因假设：临时诊断命令中的 regex 被多转义，未匹配实际 `actions/*@vN`。
- 最小调整：只修正临时探针 regex，不修改仓库源文件。
- 同路径复验：八项全部为 `true`，结果为改善；未触发第二轮或第三轮止损。

### 最终自审发现的 confirmed High：内部 symlink 被跟随

- 稳定复现：将冻结 fixture 中的 `requirements.txt` 替换为指向仓库内同字节文件的 symlink；新增行为合同得到 `1 failed, 4 passed`，错误为 `DID NOT RAISE`。
- 单一根因假设：`_safe_file()` 先调用 `resolve()`，再对解析后的 target 调用 `is_symlink()`，已经丢失原路径及父组件的 symlink 身份。
- 最小修复：只在 `resolve()`/读取之前逐个检查 repository-relative path 组件并拒绝 symlink；没有改变分类、建议、diff 指标或输出格式。
- 同路径复验：第一轮修复后 `5 passed in 1.03s`，结果为改善；Pyright 仍为 `0 errors, 0 warnings`。
- 既有证据复核：修复后重新在内存中构建全部 `56` 项，逐项 hash 校验通过，结果与已落盘 queue 完全一致，内部 digest 仍有效。

## 3. 审查账目

### 建议

| Recommendation | Count | 含义 |
|---|---:|---|
| `retain_current_candidate` | `44` | 保留为候选，仍需 owner 裁决 |
| `rewrite_against_canonical` | `11` | 与 canonical 重新协调，不能直接复制 |
| `drop_current_candidate` | `1` | `uv.lock` 需在获批环境中重新生成 |
| `defer_for_evidence` | `0` | 本轮没有无法分类的条目 |

### 审查优先级

| Review tier | Count |
|---|---:|
| `high_review` | `6` |
| `medium_review` | `13` |
| `low_review` | `37` |

`review_tier` 只是 owner 审查优先级，不是缺陷严重度。冻结 B1 条目的 `confirmed_issue_severity=none` 为 `56/56`、confirmed High 为 `0`；上文编译器 symlink 缺陷属于审查基础设施并已修复，不回写为任一 owner 条目的严重度。

### 六个 high-review 候选

| Path | 只读复核结果 |
|---|---|
| `.codex/config.toml` | 明确限定 project-local、`local_readonly`、exact graph build ID 和四个只读工具；绝对路径使其不可移植，但未复现现有功能 High 缺陷 |
| `.github/workflows/build-check.yml` | CI 执行面存在且 Actions 使用浮动 major tags；属于供应链/迁移审查项，未复现 High 故障 |
| `.github/workflows/deploy.yml` | 名称含 deploy，但合同与静态探针均确认只构建/打包 offline candidate，不含生产 transport |
| `Makefile` | `deploy` 是显式、需仓库外 key 的独立 target；`check` 不依赖 `deploy`。生产命令面需 owner 裁决，但本轮未执行 |
| `paper2skills-services/config/role_directory.candidate.json` | 明确标记 `L2-local-candidate-only`，audit actor 均为 local candidate fixture |
| `paper2skills-services/deploy/p0_6i_b5_live/portal-compose.override.yml` | 使用 `_FILE` 路径和只读 secret volume；属于 host-specific candidate 配置，未执行 compose |

## 4. 确定性与边界证据

| Evidence | Result |
|---|---|
| Source queue rendered SHA-256 | `ff57a758ec431b30fb36bcd1755b1a11b373b10fd863db70c6fb501106599df8` |
| Source queue content SHA-256 | `f4cf22a489c3ea6eb6f8ca2a5d11d0834e70b31af2eaf8e3d6cc400879dc9edb` |
| B1 path-set SHA-256 | `46e192f5531cc2d2627a68c1602fe59270f09d2329a5f8708a61bf3d94bc0d21` |
| B1 source ledger SHA-256 | `7016aa25a5639a331fda7e64273f289b070002bb7a2684a64272a7d43eaa723f` |
| Review content SHA-256 | `3882afb99260c9eceaaee4d0537bfc76f07fab616e54b93d2eb30fbd7e339efb` |
| Candidate / determinism files | `3/3` byte-identical |
| Rendered queue SHA-256 | `beaff077560cba6672bdbaa163e5aa567b96561e20dcd2d25330c6ad19f4a0d5` |
| Rendered CSV SHA-256 | `6b9197a0c37bda901c02ea345c95fd2db6d5491f2872192c9742c56dc4ae8753` |
| Rendered summary SHA-256 | `dc2d971d2e2ffb6bf9df470af08ce5ac177cd8bccf8110338729a2557f7fe855` |
| Internal review digest | valid |
| Current/canonical item hashes | `56/56` verified before output |
| Owner decisions | `0 recorded / 56 pending` |
| Raw contents / diff hunks | prohibited；扫描 0 matches |
| Absolute local paths in artifacts | 扫描 0 matches |
| Side-effect boundaries | `9/9 false` |

## 5. 验证结果

| Check | Result |
|---|---|
| 初始新增行为合同 | `4 passed in 0.84s` |
| symlink High 回归合同 | RED `1 failed, 4 passed` → GREEN `5 passed in 1.03s` |
| Pyright（新增模块和测试） | `0 errors, 0 warnings, 0 informations` |
| 冻结 B1 Python 测试清单 | `291 passed, 115 subtests passed in 101.72s` |
| 非 pytest B1 测试输入 | `paper2skills-skills/paper-萃取/test_prompt_input.md`，按 fixture 记录，不收集 |
| High-review 相关合同 | `47 passed in 0.63s` |
| High 修复后统一契约套件 | `360 passed, 115 subtests passed in 105.44s` |

## 6. 事实、推断与未验证项

### 已确认事实

- `56/56` 条目绑定到冻结 queue、exact canonical HEAD 和逐文件 SHA-256；两套输出完全一致。
- 六个 high-review 候选均通过现有合同与本轮静态不变量；冻结的 `56` 个 B1 原始文件修改数为 `0`。
- 审查编译器的 symlink fail-open 已稳定复现并在第一轮最小修改中修复；新增合同防止回归。
- Actions 使用浮动 major tags、Makefile 暴露显式生产 target、Host/compose 含机器路径；这些事实已保留在风险信号中，没有被“测试通过”掩盖。

### 合理推断

- 本轮单一假设只得到“成功隔离高优先级审查面”的支持，没有得到“存在 confirmed High 缺陷”的支持。
- `11 rewrite + 1 drop` 是迁移治理建议，不是 owner 批准，也不授权任何写入或 forward-port。

### 未验证项与剩余风险

- `56` 项仍缺 owner retain/rewrite/drop 裁决；当前状态必须保持 `NO_GO_PENDING_B1_OWNER_DECISIONS`。
- 浮动 GitHub Actions major tags仍有供应链漂移风险；按本轮约束作为 Medium 记录，未修改。
- `.gitignore` 需要与 canonical 做 union 语义裁决；`skill_ps_override.yaml` 等大体量商业语句需要人工语义抽查；均未修改。
- `uv.lock` 不是可用的完整 lock，且声明 Python `>=3.14`；需在另行批准的解释器/依赖环境中由包管理器重建，不能手改。
- 当前功能树仍不是 Git checkout；本回执不提供 commit provenance、原生 Git rollback 或迁移分支证据。

## 7. 下一独立门禁

下一步只能由 owner 对 `b1-owner-review.csv` 的 `56` 项逐条裁决，并生成独立 decision receipt。未取得该裁决前，不复制、不 forward-port、不创建分支、不提交、不推送，也不进入 B2-B6。
