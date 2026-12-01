# P0-8E Git 选择性迁移清单回执

执行日期：`2026-08-23`  
门禁结果：`PASS_L2_LOCAL_MANIFEST_ONLY`  
迁移状态：`NO_GO_PENDING_BATCH_OWNER_REVIEW`  
快照时间：`2026-08-23T15:05:54+08:00`  
Canonical：`main@dc4912a065b42eadd36303e9b865de78dba2a47c`

## 1. 结论

已完成只读、确定性的 Git provenance 迁移清单编译器，并在当前无 Git 工作快照与干净 canonical clone 之间生成六类、六批审阅队列。`35157` 个 union paths 全部进入状态、类别、动作和子系统账目；`2848` 条进入后续人工审阅队列。

本门禁没有迁移任何业务文件。没有注入 `.git`、创建分支、提交、推送、删除或覆盖现有树，也没有安装依赖、修改 Host、访问生产或读取敏感文件内容。状态保持 `NO_GO_PENDING_BATCH_OWNER_REVIEW`。

## 2. 稳定复现与最小修复记录

### 第一问题：缺少可审计的选择性迁移清单

- 修改前稳定基线：`3384 same / 1181 different / 1520 canonical-only / 29069 current-only / 1 sensitive skipped`；当前目录执行 `git status` 稳定 exit `128`。
- 单一根因假设：环境和生成输出主导表观差异；六类 fail-closed 规则能把真正需要审阅的源文件与配置收敛为有限批次，同时对所有路径闭账。
- RED：新增 4 个行为合同，首次运行 `4 failed`，共同失败为 `ModuleNotFoundError: No module named 'paper2skills_common.git_provenance_manifest'`。
- 最小实现：仅新增标准库编译器、CLI 和对应测试，不引入依赖，不复制文件。
- 同路径复验：`4 passed in 0.63s`，结果为改善。

### 最终 Review 发现的 High：密码标记证据文件仍会被哈希读取

- 稳定复现：将不可读的 `REAL_PASSWORD_LOGIN_UAT.json` 加入 fixture；同一测试文件得到 `3 failed, 1 passed`，错误为 `file could not be hashed: REAL_PASSWORD_LOGIN_UAT.json`。
- 单一根因假设：敏感路径匹配只覆盖 `.env`、少量固定名称和密钥后缀，未覆盖 password/credential/secret 标记的结构化文件名。
- 最小修复：只扩展敏感结构化文件名和 `.netrc`/`.npmrc`/`.pypirc` 判定；未修改六类架构、批次、文件复制或迁移逻辑。
- 同路径复验：`4 passed in 0.61s`，结果为改善；真实清单确认密码标记 JSON 为 `content_read=false` 且不进入 review queue。

没有发生同一问题连续两轮未解决，因此未触发第三次修改止损。

## 3. 清单账目

### 状态

| Status | Count |
|---|---:|
| `same` | `3367` |
| `different` | `1181` |
| `canonical_only` | `1521` |
| `current_only` | `29071` |
| `content_skipped` | `17` |
| **Union / classified** | **`35157 / 35157`** |

### 动作

| Action | Count | 本门禁含义 |
|---|---:|---|
| `no_action` | `3367` | 与 canonical bytes 相同 |
| `retain_canonical` | `1521` | 清单不把 canonical-only 解释为删除 |
| `exclude_environment` | `27421` | 环境或敏感项不迁移、不读内容 |
| `forward_port_candidate` | `752` | 仅进入后续 diff 审阅 |
| `owner_review` | `27` | 配置、未知或 fail-closed 项 |
| `preserve_evidence` | `512` | 证据是否保留需独立裁决 |
| `regenerate_from_source` | `1557` | Playbook 只允许源文件确定后重建 |

### 有序审阅批次

| Batch | Count |
|---|---:|
| `B1-governance-tests` | `56` |
| `B2-runtime-foundation` | `71` |
| `B3-skill-pipeline` | `70` |
| `B4-knowledge-content` | `572` |
| `B5-evidence-review` | `522` |
| `B6-regenerate-after-source` | `1557` |
| **Review queue** | **`2848`** |

Queue 类别为：`configuration=17`、`tests=39`、`runtime_code=141`、`documentation_content=582`、`generated_artifact=2069`。

Queue 子系统为：`archive=86`、`audit_evidence=426`、`ci_governance=2`、`code_templates=55`、`common_runtime=9`、`documentation=50`、`generated_playbook=1557`、`knowledge_vault=509`、`local_host_configuration=1`、`mas_runtime=20`、`root_governance=7`、`sample_data=2`、`services=86`、`skill_pipeline=38`。

## 4. 确定性与边界证据

| Evidence | Result |
|---|---|
| Canonical HEAD | `dc4912a065b42eadd36303e9b865de78dba2a47c` |
| Canonical tree | `8e8820a8f3e5b7e1fa91b112e9cfa1035a416247` |
| Remote `refs/heads/main` | 与 exact HEAD 一致 |
| Manifest content digest | `fee19ee88bae6b0cb4465bedd531afe65184789a78dfe634cf551714c7c37c5f` |
| Queue content digest | `f4cf22a489c3ea6eb6f8ca2a5d11d0834e70b31af2eaf8e3d6cc400879dc9edb` |
| Rendered manifest file SHA-256 | `e50577ce29917c8cabebab4cf2a9ab81925306e68c7983ed8080ddd41f1c427e` |
| Rendered queue file SHA-256 | `ff57a758ec431b30fb36bcd1755b1a11b373b10fd863db70c6fb501106599df8` |
| Candidate / determinism files | `2/2` byte-identical |
| Internal content digests | `2/2` valid |
| Accounting assertions | PASS；四种计数均独立合计为 `35157` |
| Absolute local path scan | 0 matches |
| Sensitive paths | `5`；全部 `content_read=false`、hash `null` |
| Side-effect boundaries | `9/9 false` |
| Current Git boundary | exit `128`，仍不是 Git checkout |
| Canonical clone | `main...origin/main`，工作树干净 |
| Local free disk | 约 `5.1 GiB` |

清单是在输出目录与本回执写入前构建的固定快照；因此这四个输出 JSON 和本回执不会递归列入自己的 review queue。

## 5. 验证结果

| Check | Result |
|---|---|
| 新增行为合同 | `4 passed in 0.61s` |
| Pyright（新增模块和测试） | `0 errors, 0 warnings, 0 informations` |
| 最终统一契约套件 | `355 passed, 115 subtests passed in 105.28s` |
| 双份真实清单独立验证 | PASS |

## 6. 事实、推断与未验证项

### 已确认事实

- `35157` 条路径全部闭账；没有 unclassified omission。
- `27421` 条环境项直接排除，`2069` 条生成物进入证据保留或源后重建，不作为直接复制候选。
- 真正的 source/config review 范围为 `752 forward_port_candidate + 27 owner_review = 779` 条。
- 所有输出路径均为 repository-relative；没有敏感内容、绝对本机路径或外部副作用。

### 合理推断

- 根因假设得到支持：`31790` 条非 `same` 路径中，`29490` 条由环境排除或生成物策略解释；表观差异主要不是应直接迁移的源代码。
- 第一独立审阅门禁应从 `B1-governance-tests` 的 `56` 条开始，并继续保持只读 diff 审阅；不能跳到 B6 重建或批量复制。

### 未验证项

- `2848` 条 queue 尚未逐条完成人工语义裁决；本回执不声称它们都应保留或迁移。
- 未创建 canonical migration branch，未复制任何候选，未运行迁移后子系统测试，也未重建 Playbook。
- 当前目录仍无 Git metadata，无法提供原生 `git diff`、commit provenance 或 Git rollback。
- 完整 canonical payload 约 `2.317 GiB`，当前仅约 `5.1 GiB` 可用；实际迁移前仍需重新核验空间。

## 7. 下一独立门禁

下一门禁仅建议执行 `B1-governance-tests` 的只读 diff 与 owner retain/rewrite/drop 裁决，输出逐条 decision receipt。未取得该独立授权前，不创建分支、不复制文件、不提交、不推送，也不进入 B2-B6。
