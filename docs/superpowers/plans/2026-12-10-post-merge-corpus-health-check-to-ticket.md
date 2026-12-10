---
title: 合并后语料体检批 ticket——执行清单与实测证据
doc_type: workflow
module: paper2skills
topic: post-merge-corpus-health-check-ticket
status: stable
created: 2026-12-10
updated: 2026-12-10
owner: self
source: ai
---

# 合并后语料体检批 Ticket

- [x] 步骤 0 预检：确认本批三个目标文件是否干净。实测 `git status --porcelain` 18 条，其中 13 个 ` M` 为并行 UI 会话的 `Makefile` + 九个 `builders/*.py` + `build_playbook.py` + `config/playbooks_data.py` + `diagnostic_generator.py`；**`validate_taxonomy_assets.py`、`config/skill_biz_map.yaml`、AGENTS.md 均不在改动面内** → 本批可安全施加。HEAD `e4a751c`，分支 `fix/merge-readiness`。
- [x] 步骤 0b 自测基线锚定：`.venv/bin/python …/validate_taxonomy_assets.py --self-test > /tmp/st_baseline.txt 2>&1; echo rc=$?` → **rc=0，`self-test 29/29 类违规被捕获`**。同时纠正一次探针自身错误：前一轮把命令包在 `timeout 300` 里，macOS/zsh **无 GNU timeout**，`echo $?` 量的是 `echo` 的退出码 → 该门当时**从未真正执行**（false green）。脚本第 6 行 docstring「故意注入 24 类违规」已陈旧（实算 29），列入步骤 2 一并修。
- [x] 步骤 1 ③ 全库重跑（合并后 1,660 张）：产物 `artifacts/p26-code3-sweep-2026-12-10.json`（283,116 B）实测 `total_cards=1660 / kinds={'ok':1660} / ok_rate_pct=100.0 / failures=[]`。
- [x] 步骤 1b 拆穿「100% 即治理完成」：四路交叉核对 → `card_integrity` 分布 `{'ok':1590,'thin':22,'stub_prod_sync':48}`；sweep ↔ scan 名称重合 **1660，任一侧独有 0**；**48 张空壳全在 sweep 且全 ok**，`code_chars` 144/164/190；`code_chars<300` 共 48 条且**与空壳集合完全重合**；**190–461 区间零张卡**（薄卡与实质卡是两个干净分离的群体，300 阈值不是任意切点）→ 结论成对写：**1,660/1,660 = 100%（同尺）与 `real_runnable_rate_pct` 1,612/1,660 = 97.1%**。
- [x] 步骤 1c **本批最重要的自我纠正**：核对既有产物时发现受跟踪的 `artifacts/p26-code3-sweep-2026-10-30-merged.json`（随 `a68b0d4` 入库）早已对 1,357 张跑过同尺全库扫描，给出 `ok_rate_pct=100.0` 与 `thin_analysis{thin 48, solid 1,309, real_runnable_rate_pct 96.5}`。两件事同时成立：① AGENTS.md 那一格引的「批 25 后 99.9%」**连合并前都是陈旧的**，缺口准确表述应是「文档没跟上已有产物」而非「从未重跑」；② 我起初写的「有代码可谈 1,612/1,612 = 100%」**是新造的第三把尺**，分子分母同集合、恒等于 100%，属同义反复——已改为沿用仓内既有定义。**本批 JSON 因此补齐 `thin_analysis` 与 `generated_at` 两段**，与 2026-10-30 那份同结构、可直接对比（96.5% → 97.1%）。另记：那轮的失败方向是假阴性（16 并发首轮 39 个假超时，串行重跑全过），故本轮 0 timeout 不等于把失败读成通过。
- [x] 步骤 2 取证头部漂移：`yaml.safe_load` 口径实测 `len(skills)=1648`、`{'bvs':1140,'cvs':430,'cross_cutting':78}`、capability=**508** → 与头部 1478/1133/345 差 **170 / 7 / 163**，与 AGENTS.md 记载逐字相符。根因：`apply_adjudication.serialize():63-97` 逻辑正确但只服务整篇写入，合并批按行替换绕过它；全仓**无任何门禁读**这三个键。
- [x] 步骤 2b 落 `[MAP-HEADER]`：`validate_biz_map` 内 `n_bvs` 上提 + 新增三项比对（FAIL 级），消息自带待同步键名与两条合法修复路径；地图夹具新增 `mkh()` 整篇级变异类（既有 `mk()` 只改 `skills`，够不到头部）。实测改动面 `git diff --numstat` = **36 insertions / 3 deletions**（含 docstring 修掉陈旧的「24 类」）。
- [x] 步骤 2c 验收反例：脚本改完、头部**尚未**校正时跑主检查 → 实测 **rc=1 且 FAIL 恰好 1 项**，红在 `[MAP-HEADER]`，消息体一次列出三处差值 `adjudicated_total 1478 vs 1648; lane_bvs 1133 vs 1140; lane_capability 345 vs 508`。
- [x] 步骤 2d 校正头部为 `1648 / 1140 / 508`（只改三行），复跑：主检查 **PASS rc=0**、`--self-test` **30/30 rc=0**；`git diff --stat` 实测 `skill_biz_map.yaml` 恰好 **3 insertions / 3 deletions**，`skills` 段零 diff。
- [x] 步骤 2e **本批自造的一处遮蔽，已当场修掉**：头部校正**前**跑 self-test，`ghost / noprim / derive / evid / sec` 五个 `tag="*"` 的地图类**全部红在 `[MAP-HEADER]` 上**——即它们各自的判据是否有效，当时一次都没被证明（wildcard tag 把「任意错误」当成「本类变红」）。校正头部后只剩 `ghost` 仍被遮蔽（它新增一条记录，头部随即不符）。处置：把 `ghost` 的 tag 从 `*` 钉成 `"[MAP-NOSKILL]"`，复跑打印 `✓ 变红 地图·幽灵卡片: [MAP-NOSKILL] Skill-Does-Not-Exist 不在 vault 顶层卡片中`。**遗留**：另外四个 wildcard 类当前未被遮蔽（已逐个看到它们打印自己的标签），但同样脆弱，留待后续批次统一收紧——本批不扩大改动面。
- [x] 步骤 3 刷新 AGENTS.md（实测 `git diff --numstat` = **8 insertions / 2 deletions**，六处编辑但多为行内改写）：③ 行改为 2026-12-10 合并后重跑读数 + **强制成对表述 1,660/1,660 与 `real_runnable_rate_pct` 1,612/1,660 = 97.1%** + 撤销「+303 未重扫、不得引用」告警 + 承认该格连合并前都陈旧（2026-10-30 同尺扫描未被同步）+ 引用本批产物；「即线上那 1,357 页 100%」改为「全库 1,660 张（含 48 空壳）」；产物列表前置新 JSON 并把 batch25 两份降为前序；业务轴行把头部自述从「⚠ 已过期、列为待裁定」改为「✔ 已校正为 1648/1140/508 且 `[MAP-HEADER]` 门禁读它」，并写明 `lane_capability` = cvs + cross_cutting；已退役链路一节增取证块（步骤 5 的记录落点）。
- [x] 步骤 5 复核 path-A 取证数字仍然成立：`shasum -a 256` 实算 `cfda60337cbfcf51…`（958 B）/ `e2b615749c22be57…`（2330 B）/ `3f564221991bd353…`（4432 B），与写文档前所记**逐字相符**，三份大小亦相符。
- [x] 步骤 4 本地提交（**不推送、不合并**）：`a26a443`，`git show --stat` 实测 **8 files changed, 10,270 insertions(+), 8 deletions(-)** = AGENTS.md 10 / 新 JSON 9,988 / ADR 33 / 提案 100 / ticket 39 / spec 63 / 地图 6 / 门禁脚本 39。暂存前用 `git status --porcelain | grep "^M\|^A"` 逐条核对，**并行 UI 会话的 13 个 ` M` 一个未入**（禁 `git add -A` 已遵守）。未跟踪的 `DESIGN.md`、两份 `taxonomy-baseline-2026-12-09*.json`、`lint_design_tokens.py` 按步骤 6 留待裁定，未入库。
- [x] 步骤 4b 全套 CI 等价（绕开并行会话在改的 Makefile，直接按 `CONTRACT_TESTS` 同一目标列表跑）：`mas/tests paper2skills-services/tests paper2skills-skills/playbook-generator/tests` → **449 passed + 160 subtests passed in 153.07s，rc=0**（上一批记 448，多出的 1 个来自并行会话新增测试；本批未加测试文件）。⚠ 该结论是在**含并行会话在飞改动**的工作树上取得的，不能单独归因本批。
- [x] 步骤 5 path-A 取证（本批只做「验证并记录」，即上一批步骤 6 裁定项的一种处置形式）：`git log --oneline --all -- deploy/rollback_static.sh` **为空**，`git ls-files deploy/` 7 个文件不含它 → `deploy/release_workbench.sh:7` 的注释指向一个 git 历史里从未存在的路径，是本批发现的**唯一真实缺陷**。工具本体未丢：`paper2skills-services/deploy/rollback_static.sh`（958 B，`cfda60337cbfcf51`，**受跟踪**）与 `artifacts/p0-6g-static-activation-2026-08-14/rollback_static.sh`（2330 B，`e2b615749c22be57`）分别命中 `p0-6c…/release-manifest.json:27` 与 `P0-6G-GATE-MANIFEST.json:66` 的登记哈希；同目录 `activate_static.sh`（4432 B，`3f564221991bd353`）。W0 owner-decisions 已把第一份钉为 `rollback_unit` / `retain_current_candidate` / `copy_only_after_future_exact_authorization`。
- [x] 步骤 5b path-A 存活引用面清点：`deploy/p0_6i_b3_stage/`、`p0_6i_b4_stage/`、`p0_6i_b5_live/`、`p0_6i_b6_live/` 的取证与矩阵脚本、`tests/` 四份合同测试、`README.md:22,27`（已正确标注「已退役链路」）。`docs/receipts/P0-6G_STATIC_ACTIVATION_RECEIPT.md:103-104` 属**不改写清单**，只登记不修改。
- [x] 步骤 5c 登记两条遗留（不改代码）：① `deploy/release_workbench.sh:7` 幻影路径注释；② `paper2skills-services/FEISHU_OAUTH_SETUP.md:14,20,40` 仍把退役域名 `https://skills.lute-tlz-dddd.top` 列为 OAuth 回调地址。落点为 **AGENTS.md「已退役链路」节的取证块**（写进行为准则处才会被后续会话读到）+ 本批 ADR 后果段复述；均标注「改它属代码/线上配置，需授权」。
- [ ] 步骤 6 用户裁定项（本批不做，交回用户）：path-A 工具（6 个 candidate 脚本、2 个 conf、4 个 stage 目录、3 个 rollback 脚本）的**最终去留**；是否发布本批三个改动到线上；`artifacts/taxonomy-baseline-2026-12-09*.json` 两份未跟踪基线与 `lint_design_tokens.py` 的归属。

## 本批明确不做

- 不部署、不推送、不合并；`make live-gate` 的发布授权仍属用户逐步裁定。
- 不改并行 UI 会话的 13 个在飞文件，禁止 `git add -A`；不在 `playbook/` 上构建（其 `generated_at` 仍被对方活跃改动）。
- 不改写 `docs/receipts/`、`docs/ops/RESIDUAL_RISK_REMEDIATION_PLAN_2026-08-22.md`、`logs/`、`artifacts/p0-*` 这些时点证据；不动 48 张空壳卡。
- 不删除 path-A 任何文件——本批对它的处置形式是「验证并记录」，去留留给用户裁定。
- P4 冻结不再加 A 池启发式；不打印不提交密钥，`key_20261027.pem` 保持仓库外。
