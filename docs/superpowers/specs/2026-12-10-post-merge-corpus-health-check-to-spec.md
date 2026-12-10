---
title: 合并后语料体检批 spec——扫描补跑、地图自述门与退役链路登记的输入、交付物与门禁
doc_type: architecture
module: paper2skills
topic: post-merge-corpus-health-check-spec
status: stable
created: 2026-12-10
updated: 2026-12-10
owner: self
source: ai
---

# 合并后语料体检批 Spec

## 输入

| 输入 | 取值（本批实测） |
|---|---|
| 语料规模 | 1,660 张卡（`card_integrity.scan()` 与 sweep 名称集合双向差为 0） |
| 完整度分布 | `{'ok': 1590, 'thin': 22, 'stub_prod_sync': 48}`；有效卡 1,612 |
| 前序同尺读数 | `artifacts/p26-code3-sweep-2026-10-30-merged.json`（受跟踪，`a68b0d4`）：1,357 张 / `ok_rate_pct 100.0` / `thin_analysis{threshold 300, thin 48, solid 1,309, real_runnable_rate_pct 96.5}` |
| ③ 尺子 | `build_playbook.section_map()` → `_extract_first_code_block()`；cwd/PYTHONPATH=仓库根；`ok` = rc0 + `[✓]` 在执行块内 + 3 个 `PYTHONHASHSEED` stdout 逐字节一致 |
| 地图装载口径 | `yaml.safe_load(...)['skills']`（同 `apply_adjudication.load_map():57`），**不按行正则** |
| 地图头部现值 | `adjudicated_total 1478 / lane_bvs 1133 / lane_capability 345` |
| 地图实算值 | `len(skills)=1648`；`{'bvs':1140,'cvs':430,'cross_cutting':78}`；capability=cvs+cross_cutting=**508** |
| self-test 基线 | **29/29 类，rc=0**（`.venv/bin/python … --self-test`，退出码取在命令本身，无 `timeout` 包裹） |
| 主检查基线 | PASS，rc=0；WARN：`[PS-LOADER] 12`、`[CARD-ANCHORS] 5 张/13 个数字`、`[CARD-GAP-DECLARED] 1 张/1 处`、`[CARD-ROADMAP-DECLARED] 66 张` |
| path-A 存活副本 | `deploy/rollback_static.sh` 958 B `cfda6033…`；p0-6G 两份 2330 B `e2b61574…` / 4432 B `3f564221…` |

## 交付物

1. **③ 全库重跑产物**：`artifacts/p26-code3-sweep-2026-12-10.json`（283,116 B）。`total_cards=1660 / kinds={'ok':1660} / ok_rate_pct=100.0 / failures=[]`，逐条含 `card / rel / code_chars / kind`。
2. **交叉核对四探针记录**（已折进本批 JSON 的新 `thin_analysis` 段，与 2026-10-30 那份同结构）：空壳 48 张全在 sweep 且全 ok、`code_chars` 144/164/190、`code_chars<300` 集合与空壳集合完全重合、**190–461 区间零张卡**（阈值非任意切点）→ 可运行率必须成对表述 **1,660/1,660 = 100%（同尺）与 `real_runnable_rate_pct` 1,612/1,660 = 97.1%**（沿用仓内既有定义，与 2026-10-30 的 96.5% 可比；**不得**新造 1,612/1,612 这类恒等 100% 的比率）。
3. **`[MAP-HEADER]` 门禁**：`validate_taxonomy_assets.py::validate_biz_map` 内新增，比对 `doc[k]` 与由 `skills` 实算的 `len(skills)` / `n_bvs` / `len(skills)-n_bvs` 三个值，任一不符 → **FAIL**。`n_bvs` 上提复用，不在函数里出现第二份 lane 判据。消息体自带需同步的键名与两条合法修复路径。
4. **第 30 个 self-test 类**：地图夹具新增整篇级变体 `mkh()`（既有 `mk()` 只改 `skills`，够不到头部），仅 corrupt `adjudicated_total`，断言 `[MAP-HEADER]` 出现。同步修掉第 6 行 docstring 陈旧的「24 类」。**实施中暴露并修掉一处遮蔽**：五个 `tag="*"` 的地图类在头部陈旧期间全部红在 `[MAP-HEADER]` 上，即其自身判据从未被证明；校正后仍剩 `ghost` 被遮蔽，已把它的 tag 钉成 `[MAP-NOSKILL]`。
5. **头部校正**：`skill_biz_map.yaml` 顶部改为 `adjudicated_total: 1648 / lane_bvs: 1140 / lane_capability: 508`；`skills` 段**逐字节不动**。`apply_adjudication.py` 不改。
6. **AGENTS.md 两处刷新**：③ 行改为全库重跑读数并撤销「不得引用」告警；业务轴行把头部自述从「过期、列为待裁定」改为「已校正 + 已有门禁读它」。
7. **path-A 取证记录**：写进本批 ADR 的记录条款（存活副本 + 哈希锚点 + W0 `rollback_unit` 绑定 + 唯一缺陷 `deploy/release_workbench.sh:7` 幻影注释 + 两条遗留登记）。**无删除动作**。

## 门禁

| 门 | 命令口径 | 本批期望 / 实测 |
|---|---|---|
| ③ 可运行率 | sweep 脚本（同尺） | 实测 1,660/1,660 ok；复述时必须带既有的 `real_runnable_rate_pct` **1,612/1,660 = 97.1%** 限定，不得新造分母 |
| 地图自述 | `.venv/bin/python …/validate_taxonomy_assets.py` | **实测**：头部校正前 rc=**1** 且 FAIL **恰好 1 项**、红在 `[MAP-HEADER]`（一次列出三处差值）；校正后 rc=**0**、`✓ PASS 业务分类轴资产自洽（59 节点 / 59 词表 / 27 金标准）` |
| 变异有效性 | 同上 `--self-test` | **实测 30/30、rc=0**（校正前后各跑一次）。新类打印 `✓ 变红 地图·头部自述陈旧: [MAP-HEADER] … adjudicated_total 头部 1647 vs 实算 1648`；收紧后的 ghost 类打印 `[MAP-NOSKILL] Skill-Does-Not-Exist 不在 vault 顶层卡片中` |
| 扫描面守恒 | sweep 名称集 ↔ `card_integrity` 名称集 | **实测重合 1,660、任一侧独有 0** |
| 配置改动面 | `git diff --numstat` | **实测 `skill_biz_map.yaml` = 3 / 3**，`skills` 段零 diff；`validate_taxonomy_assets.py` = 36 / 3；`AGENTS.md` = 8 / 2 |
| 全套 CI 等价 | `.venv/bin` 置于 PATH 首位后 `make check` | 本批不改站点产物，期望与基线一致；并行 UI 会话在飞的 13 个 ` M` 不计入本批结论 |

**验收反例（门禁必须能变红）**：若只改脚本、忘记校头部，主检查应红在 `[MAP-HEADER]` 三行差值上；若校了头部但门没生效，`--self-test` 应从 30/30 掉到 29/30 且打印「✗ 未按预期变红（[MAP-HEADER] 未出现）」并 rc=1。两种漏做都能被现有两条命令抓住，不需要额外脚手架。

## 方法约束（继承前批全部教训）

- **退出码取在被测命令上**：本批实测 macOS/zsh 无 GNU `timeout`，`timeout …; echo $?` 量的是 `echo` → 曾产生 false green。一律 `cmd > /tmp/x.txt 2>&1; echo rc=$?`。
- **装载器口径优先于正则**：地图三个数必须用 `yaml.safe_load` 算，行级正则会把「同一键在不同记录里出现」算进头部读数。
- **计数型结论先直读命中行**：报 48 张空壳全部 ok 之前，先打印它们的 `code_chars` 与集合重合证据，否则「100%」是探针假阳性。
- **改动隔离**：禁 `git add -A`；`git status --porcelain` 逐文件核。本批只允许触碰 `validate_taxonomy_assets.py`、`skill_biz_map.yaml`、AGENTS.md、四份文档、`artifacts/` 新产物。
- **不重复施加已有改动**：`serialize()` 逻辑本就正确，头部校正按最小面手改三行，不整篇重写以免格式抖动污染 diff。
- **派生不变量优于冻结魔数**：`[MAP-HEADER]` 两边都由门自己算，绝不把 1648/1140/508 写进脚本当常量——否则地图再增长就会假红。
- **「未验证」不是「已完成」**：path-A 只登记证据，不替用户裁定去留；`FEISHU_OAUTH_SETUP.md` 的退役域名回调同样只登记。
- **授权边界**：不部署、不推送、不合并；不动 `docs/receipts/`、`docs/ops/RESIDUAL_RISK_REMEDIATION_PLAN_2026-08-22.md`、`logs/`、`artifacts/p0-*`；不在 `playbook/` 上构建。
- **密钥纪律**：不打印、不提交任何密钥，`key_20261027.pem` 保持仓库外。
