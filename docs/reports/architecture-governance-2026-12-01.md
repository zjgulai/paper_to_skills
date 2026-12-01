# 架构治理报告（2026-12-01）

范围口径（用户裁定）：低风险治理优先；不拆分 `build_playbook.py`、不改业务代码；清理一律「隔离不删除」，仅可再生物直接删除；价值度量=引用度+新鲜度+可再生性+体积。

## 1. graphify 图谱（代码 AST，免 LLM）
- 旧图 2026-08-04（13,598 节点，备份在会话 scratch）。重建后 20,121 节点 / 38,520 边 / 1,556 社区；孤立节点 83。
- `.graphifyignore` 漏排 `artifacts/`、`/tmp*.py`、`/_*.py`、`.preview/`，曾污染约 1,700 节点 → 已补（均用 `/` 锚定，避免 `_*.py` 误伤 `__init__.py`）。

### 结构发现
| # | 发现 | 证据 | 建议（本轮未动） |
|---|------|------|------|
| A1 | `paper2skills-code` 是**孤岛**：占图谱 65% 节点（12,983/20,121），对 skills 层仅 5 条跨目录边 | 1,063 个模块目录，851 个（80%）在卡片/skills/docs/AGENTS 中**无任何名称引用**；仅 22 个带测试 | 先定位：与卡片 ③ 内嵌代码是否重复；决定「保留作代码库 / 归档」 |
| A2 | `build_playbook.py` 10,671 行单体，度 159，是全站构建唯一入口 | 图谱 god node #2 | 后续按页面域拆分，以产物逐字节一致验收（需单独立项） |
| A3 | 核心耦合轴 `mas`↔`paper2skills_common`（217 边）、`skills`↔`common`（126 边） | 跨顶层目录边统计 | `paper2skills_common` 是实际共享内核，应作为稳定层加测试门禁 |
| A4 | 配置 YAML 成为最大「文件级」枢纽（`skill_biz_map.yaml` 501 节点） | 图谱 | 属数据真值源，非垃圾；保持现有门禁 |
| A5 | `portal_identity_*.py` 在 `artifacts/p0-6i-b4/b5` 各有一份与 `paper2skills-services/` 逐字节相同的副本 | md5 去重 | 属生产发布证据，只报告不动 |
| A6 | 重复证据：71 组重复内容共 156 文件（如 p19-code3-sweep 系列 5 份相同、CLAUDE.md 在 drafts 下 3 份） | md5 | 下一轮证据合并 |

## 2. 产出价值度量
完整逐项评分：[output-value-scores-2026-12-01.csv](output-value-scores-2026-12-01.csv)（`score`=50%引用度+25%新鲜度+15%不可再生+10%低体积成本；`tier`=keep/archive/quarantine）。

| 类别 | 项数 | 体积 | 结论 |
|------|-----|------|------|
| artifacts keep（被代码/门禁/AGENTS/docs 引用） | 106 | 103.9 MB | 不动 |
| artifacts 零引用候选 | 89 | 2.9 MB | **未动**：含 glob 族（`taxonomy-baseline-*`、`hr7-declared-step-gaps-*`、`p4-quota-*`）被门禁按通配读取，按名引用统计会漏判；需逐族确认后再合并 |
| archive/snapshots | 1 | 157 MB | keep（被引用），体积最大的存量，需单独裁定 |
| logs 2026-03~08 会话摘要 | 15 | 0.1 MB | 零引用但体量可忽略，保留 |

## 3. 清理执行
- 隔离到 `archive/cleanup-2026-12-01/`（`MANIFEST.json` 含原路径/sha256/大小；一键恢复 `RESTORE.sh`）：
  - 根目录一次性脚本 11 个（8×`tmp*.py`、`_hr7_sheet.py`、`_p2_sample.py`、`_p5_ps_fill.py`，均全仓无引用）
  - `tmp-ui-audit-*.png` 5 张
  - `artifacts/_c1_probe`（含语法错误文件）+ 4 个一次性脚本（`check_gap/classify_dangling/fix_dangling/scan_dangling`）
  - `.preview/` 4 个零引用目录
- 压缩归档（逐文件数校验 + sha256）：`.preview/full-build-p0-{1,2a,2b}` 3×59MB → 3×10MB，原目录删除；3 份 8 月回执文档已加新位置备注。
- 直接删除（可再生）：`__pycache__`/`.pytest_cache`/`.DS_Store` 共 30 处。
- 净效果：`.preview` 186MB → 0.2MB；`archive` 218MB → 255MB（含 36MB 隔离）；全仓约 3.0G → 2.9G（大头 `paper2skills-vault/papers` 2.2G 为论文原件，未动）。

## 4. 验证与遗留
- 未触及 vault、build 输入、`paper2skills-*`、`mas` 任何文件。
- 复跑 `validate_taxonomy_assets.py` 为红（**与本次清理无关**，属 10 月后内容漂移）：站点投影 `cards_effective` 1307 ≠ 真值表 1311、`stubs_in_map` 41 ≠ 37（须重建站点）；另有 `MAP-INTEG`、`MAP-EVID-PS-ONLY` 2 类新增。→ 建议单独一批：重建站点并更新 AGENTS.md 实测基线。
- 其他零散：根目录 `SHA256SUMS` 为 0 字节空文件；`eu_ai_act_compliance_report.json` 仅被一张卡片提及，未动。
- 目前**不是 git 仓库**：建议 `git init` 或至少定期做 MANIFEST 式快照，否则任何治理都不可回滚。

## 密钥处置（2026-12-01，治理批收尾）
- 全仓扫描（含 `archive/`、`drafts/`，不含 `papers/`）发现同一枚 DeepSeek `api_key`（前缀 `sk-aae11f…`，`base_url=https://api.deepseek.com`）硬编码在 5 个文件：vault 卡片 `Skill-FActScore-Claim-Verification-Pipeline`、`Skill-iText2KG-Schema-Free-KG-Induction`（卡片 ③ 示例代码），以及 `archive/` 下 3 份历史副本。其余密钥模式（AWS/GitHub/Slack/Google/阿里云/Bearer）无真实命中。
- 已处置：两张卡改为 `os.environ.get("DEEPSEEK_API_KEY", "")` 并补 `import os`，③ 实测仍 rc=0 且打印 `[✓]`；3 份归档副本替换为 `<REDACTED-DEEPSEEK-API-KEY>`；站点已重建，`playbook/` 中不再含该密钥；校验器 PASS、内链 OK。
- **未处置、需要人工**：①该密钥**已发布在线上站点**（卡片 ③ 会渲染成页面），且已在 git 历史（基线提交 `f1a8301`）里——**必须到 DeepSeek 控制台轮换/吊销**，仅脱敏文件不能让它失效；②线上站点需重新部署才会撤下旧页面（本轮未部署）；③git 历史未改写（仓库无远端、仅本地；改写会使 AGENTS.md 引用的 `f1a8301` 失效），轮换后风险即消除。我未使用也未验证该密钥。
