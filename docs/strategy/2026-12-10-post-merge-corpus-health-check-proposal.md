---
title: 合并后语料体检批 提案——扫描补跑、地图自述门与退役链路处置登记
doc_type: analysis
module: paper2skills
topic: post-merge-corpus-health-check-proposal
status: stable
created: 2026-12-10
updated: 2026-12-10
owner: self
source: ai
---

# 合并后语料体检批 提案

## 背景

上一批（合并就绪批）把发布前置条件量清、把已落盘事实校正进 AGENTS.md，并把「要不要发布」交到用户手上。它留下三处**只有本仓能做、且不留痕就会长期撒谎**的缺口：

1. **③ 代码可运行率的现行读数是空的。** AGENTS.md 那一格仍写「批 25 后读数 ok 1,357 / 1,358 = 99.9%」，并明令「+303 卡至今未重跑全库扫描…此数不得当作现行可运行率引用」。语料现为 1,660 张，这条**唯一的可运行率结论覆盖不到 303 张**，等于该维度已无有效读数。（取证时发现比这更难堪：受跟踪的 `artifacts/p26-code3-sweep-2026-10-30-merged.json` 早已对 1,357 张跑过同尺全库扫描并给出 100%，文档却还在引批 25 的 99.9%——**该格连合并前的数都是陈旧的**，所以真正的缺口是「文档没跟上已有产物」，不只是「没重跑」。）
2. **`skill_biz_map.yaml` 的头部自述与内容不符，且没有门读它。** 顶部三个键 `adjudicated_total: 1478 / lane_bvs: 1133 / lane_capability: 345` 是合并前的旧值；AGENTS.md 已把「列为待裁定，本轮不擅自改配置」写进正文，说明上一批只登记、未治理。任何按行改地图的批次都会继续留下静默陈旧的自述。
3. **上一批步骤 6 的用户裁定项里，path-A 退役工具的处置仍是开放项。** 本批不删除、不动线上，只做**取证与记录**，把「删不删」这个决定从推测变成有锚点的判断。

三项共同点：**都不改语料、不改站点、不碰并行会话的文件**，属于体检性质，可在不发布的前提下完成。

## 选题

| # | 步骤 | 性质 | 本批动作 |
|---|---|---|---|
| 1 | ③ 可运行率按站点同尺重跑合并后全库 1,660 张 | 只读扫描 + 文档刷新 | 跑扫描、交叉核对、改 AGENTS.md 该行 |
| 2 | `[MAP-HEADER]` 门禁 + self-test 类，随后校正头部 | 本地改门禁脚本 + 改配置 | 加 FAIL 判据、加变异类、把头部改成实算值 |
| 3 | 退役 path-A（tencent-lighthouse）部署工具的取证与登记 | 只读取证 + 记录 | 逐路径核存活/哈希/引用面，落 ADR 记录；**不删除** |

## 现状取证

### 一、③ 扫描（步骤 1，已完成）

尺子与站点完全同源：`build_playbook.section_map()` → `_extract_first_code_block()`，cwd=仓库根 + `PYTHONPATH=仓库根`，`ok` 需 rc0 + `[✓]` 落在被执行块内 + 3 个 `PYTHONHASHSEED` 下 stdout 逐字节一致。产物 `artifacts/p26-code3-sweep-2026-12-10.json`：

```
total_cards=1660  kinds={'ok': 1660}  ok_rate_pct=100.0  failures=[]
ruler="build_playbook.section_map + _extract_first_code_block (site-identical)"
```

**100% 这个数字如果不加限定就是谎言**，所以做了四路交叉核对：

| 探针 | 实测 |
|---|---|
| 全库口径 | `card_integrity.scan()` 1,660 张 vs sweep 1,660 张；**名称重合 1,660，任一侧独有为 0** → 同一批对象 |
| 完整度分布 | `{'ok': 1590, 'thin': 22, 'stub_prod_sync': 48}` |
| 48 张空壳 | **全部在 sweep 内且全部 `kind=='ok'`**，`code_chars` 最小/中位/最大 = **144 / 164 / 190** |
| 短块集合 | `code_chars<300` 共 **48** 条，**与 48 张空壳完全重合** |

即：48 张 prod-sync 空壳各自贡献一个约 144–190 字符的假打印块（`[✓] …已从生产站点同步`），它们「可运行」是因为**根本没有内容可失败**。而本仓**已有**第二条尺：`artifacts/p26-code3-sweep-2026-10-30-merged.json` 里的 `thin_analysis`（`threshold_chars 300 / thin_count 48 / solid_count 1,309 / real_runnable_rate_pct 96.5%`）。沿用它，本批读数为 **实质代码卡 1,612 / 全库 1,660 = 97.1%**，与 96.5% 同尺可比。**不另造「1,612/1,612」这种恒等于 100% 的比率**——那会把一条治理结论换成一句同义反复。分桶还印证阈值不是任意切点：薄卡最大 **190** 字符、实质卡最小 **461** 字符，**190–461 之间一张都没有**。

顺带一条自我纠正：本提案开头说「批 25 后那个数覆盖不到合并后的 303 张」，但取证后发现 AGENTS.md 那一格**连合并前的数都是陈旧的**——2026-10-30 已有一次 1,357 张的同尺全库扫描（100% ok）躺在受跟踪的 `artifacts/` 里，只是没被同步进文档。准确表述是「合并后的语料未重跑」，不是「从未重跑」。另注：那轮的失败方向是**假阴性**（16 并发首轮产 39 个假超时，串行重跑全过），所以本轮 0 个 timeout 不会是把失败读成了通过。

### 二、地图头部漂移（步骤 2，已完成测量）

用与 `apply_adjudication.load_map()` 同款的 `yaml.safe_load` 口径（**不按行正则**）实测：

| 键 | 头部自述 | 由 `skills` 实算 | 差 |
|---|---|---|---|
| `adjudicated_total` | 1478 | **1648** | **+170** |
| `lane_bvs` | 1133 | **1140** | +7 |
| `lane_capability` | 345 | **508** | +163 |

真实 lane 分布 `{'bvs': 1140, 'cvs': 430, 'cross_cutting': 78}`，和为 1648；`lane_capability` 的语义是 **cvs + cross_cutting = 508**，不是 cvs 单独。AGENTS.md 记的 170/7/163 三个差值与本批复测**逐字相符**。

根因已定位，不是写入器有 bug：`apply_adjudication.serialize()`（:63–97）算的就是 `len(merged) / n_bvs / n_cvs(=lane≠bvs)`，逻辑正确——但它**只在整篇写入时生效**。合并批为免格式抖动采用**按行 YAML 替换**（与 P2 IO-08 批同一手法，备份在 `archive/p2-io8-recheck-2026-10-04/`），这条路**绕过 serialize()**，头部于是停在旧值。`Makefile` 与门禁里没有任何一处读这三个键。

self-test 侧的两个实施要点：① 现行基线实测 **29/29 类、rc=0**，脚本第 6 行 docstring 还写「故意注入 24 类违规」——**已陈旧**，本批一并修；② 地图变异夹具 `mk()` 只对 `d["skills"]` 施加改动、**从不碰头部**，所以新类需要一个整篇级变体，且必须沿用既有纪律：按属性挑目标、夹具按 PID 隔离、跳过时打印「这不是通过」并强制 rc=1。

### 三、path-A 退役工具（步骤 3，已完成取证）

**上一批的推测「工具可能已悬空」不成立。** 那套 tencent-lighthouse 静态目录替换链路的回滚工具**没有丢**，它以两份哈希相符的受跟踪副本存活：

| 位置 | 大小 | sha256 前 16 | 哈希锚点 |
|---|---|---|---|
| `paper2skills-services/deploy/rollback_static.sh` | 958 B | `cfda60337cbfcf51` | `artifacts/p0-6c-local-release-candidate-2026-08-13/packages/release-manifest.json:27` |
| `artifacts/p0-6g-static-activation-2026-08-14/rollback_static.sh` | 2330 B | `e2b615749c22be57` | 同目录 `P0-6G-GATE-MANIFEST.json:66` |
| `artifacts/p0-6g-static-activation-2026-08-14/activate_static.sh` | 4432 B | `3f564221991bd353` | 同上（manifest 内） |

W0 的 owner-decisions 已把第一份钉为 `role=rollback_unit`，处置 `retain_current_candidate` / `current_candidate_requires_hash_rebind_and_owner_confirmation`，且 `copy_only_after_future_exact_authorization`——**这份记录本身就反对删除**。唯一真实缺陷是一处注释：`deploy/release_workbench.sh:7` 提到 `deploy/rollback_static.sh`，而 `git log --oneline --all -- deploy/rollback_static.sh` **为空**，即该路径在 git 历史里从未存在过，注释指向了一个幻影位置。`git ls-files deploy/` 实测 7 个文件，不含它。`Makefile:21-22` 与 `:135` 对已退役链路的表述是正确的（含未知路径 404 断言）。path-A 域名的**存活引用面**集中在 `paper2skills-services/deploy/p0_6i_b{3,4}_stage/` 与 `p0_6i_b{5,6}_live/` 的取证脚本、`tests/` 的合同测试、以及 `README.md:22,27`（已正确标注「已退役链路」）。

## 方案

1. **步骤 1**：AGENTS.md ③ 行改为「2026-12-10 合并后全库重跑：ok 1,660 / 1,660 = 100%（与站点同尺），真实可运行率 1,612/1,660 = **97.1%**（沿用既有 `thin_analysis` 定义，与 2026-10-30 的 96.5% 可比）」，删除「不得当作现行可运行率引用」告警，顺带纠正该格连合并前都陈旧的事实（2026-10-30 那份 1,357 张的同尺扫描从未同步进文档），保留空壳与「改卡不装包」两段解释，并引用本批产物。
2. **步骤 2**：`validate_taxonomy_assets.py::validate_biz_map` 加 `[MAP-HEADER]`，**判 FAIL 而非棘轮 WARN**——一个与自己数据不符的自述没有「存量合法」可言。门自己算两边（沿用 `check_projection` 的「不手抄任何常量」与上一批 ADR「用派生不变量，不用冻结魔数」）。self-test 新增整篇级头部变异类（29 → **30**）；随后把头部校正为 `1648 / 1140 / 508`，此时主检查该由红转绿。`apply_adjudication.py` **不改**（它没错）。
3. **步骤 3**：把上述取证写进本批 ADR 的记录条款，登记两条遗留：`deploy/release_workbench.sh:7` 的幻影路径注释、`paper2skills-services/FEISHU_OAUTH_SETUP.md:14,20,40` 仍把 `https://skills.lute-tlz-dddd.top` 列为 OAuth 回调地址（属已退役域名，**本批不改，只登记**）。不删除任何文件。

## 风险与取舍

- **`[MAP-HEADER]` 变 FAIL 会给并行会话加约束。** 正在按行改地图的 UI 会话此后会因此变红，直到它们同步头部或改走 `apply_adjudication.py`。本批接受这个后果：让陈旧自述「不可见地」继续增长，比让编辑者多改一行更贵。缓解：判据消息里直接写出该同步哪三个键与两条合法路径。
- **100% 可运行率容易被误读为治理完成，而「换个分母」是它最常见的伪装。** 100% 只说明「抽出来的第一块能跑并打印」，不说明代码有业务价值——48 张空壳正是反例。所以两条数字必须同行出现，且第二条必须用**仓内已有的** `real_runnable_rate_pct`（实质卡/全库 = 1,612/1,660 = 97.1%），**不是**新造的「1,612/1,612」——后者恒等于 100%，是同义反复，会把治理结论稀释成修辞。
- **新门会遮蔽旧门，这条是本批实测出来的。** 头部还是陈旧值时跑 `--self-test`，五个用 `tag="*"` 的地图变异类**全部红在 `[MAP-HEADER]` 上**——通配 tag 把「任意错误」当成「本类变红」，于是那五条判据的有效性一次都没被证明。校正头部后仍剩 `ghost` 被遮蔽，已钉成 `[MAP-NOSKILL]`；其余四个留作后续加固。推论：**每加一道 FAIL 级检查，都要回扫既有变异类的首条错误来源。**
- **本批不建立「path-A 该删」的依据，也不建立「该留」的依据。** 只做可核查的存活/哈希/引用面记录，把裁定继续留给用户；这与上一批 ADR 第 7 条「『未验证』不是『已完成』的反面」一致。

## 明确不做

不部署、不推送、不合并；不改并行 UI 会话文件（实测 13 个 ` M` 属之，禁 `git add -A`）、不在 `playbook/` 上构建；不改写 `docs/receipts/`、`docs/ops/RESIDUAL_RISK_REMEDIATION_PLAN_2026-08-22.md`、`logs/`、`artifacts/p0-*`；不动 48 张空壳卡；P4 冻结不再加 A 池启发式；不打印不提交密钥，`key_20261027.pem` 保持仓库外。
