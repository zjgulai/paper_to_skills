# 当前生产基线 · 2026-12-08

> 本文只记录**实测到的**状态，每条都给出可复现命令。目的：把「哪个站点承载了什么内容、
> 哪两条发布链路口径不同、文档里哪些数字已经过期」钉在一处，避免下一次会话从 AGENTS.md
> 的陈旧表格推出错误前提（本轮我自己就中招一次，见文末「本次被推翻的读数」）。

测量时间：2026-12-08（本地时区）。测量时的仓库状态：`main` = `origin/main` = `47dcd19`。

---

## 1. 摘要（三条结论）

1. **有两个公网站点，内容不同，不是「线上 vs 本地」的差，而是「线上 A vs 线上 B」的差。**
   `skill.sagegogo.com` 承载 **1,660 页 / 11,879 边**（与 `main@47dcd19` 的构建**逐字段相同**，
   含 `generated_at`）；`skills.lute-tlz-dddd.top` 承载 **1,360 页 / 10,443 边**。差 **300 页**。
2. **AGENTS.md 里有两处互相矛盾的「当前口径」，且它引用的快照与它自己的文字也不一致。**
   表体写「线上当前口径 `built=2026-10-08T00:31:51`，cards 1,357 / 边 10,406」——**两个站点都对不上**。
   同节顶部的「2026-12-01 基线校正」写 1,360 / 10,443 / 已裁决 1,348，**页数与边数与 lute 当前站点吻合**
   （lute 实际是 2026-11-11 构建，不是 12-01），但同一行宣称「以 `taxonomy-baseline-2026-12-01.json` 为准」，
   而**那份快照实测是 1,420 卡 / 10,482 边 / `generated_at=2026-12-01T22:55:01`**（见 §5.3）。
   本地与 sagegogo 现值均为 1,660 / 11,879。
3. **`make deploy` 走的是 sagegogo 这条链路**（81.68.192.59 / Docker Compose），
   而 AGENTS.md「Build & Deploy SOP」整节写的是 lute 那条（tencent-lighthouse / 静态目录替换）。
   两条链路的**回滚点形态**和**未知路径反向断言**都不同，混用会得出假结论。

---

## 2. 三个真值源实测

```bash
for h in skill.sagegogo.com skills.lute-tlz-dddd.top; do
  curl -sS "https://$h/build-report.json" | python3 -m json.tool | head -12
done
python3 -m json.tool < playbook/build-report.json | head -12
```

| 字段 | `playbook/build-report.json`（本地） | `skill.sagegogo.com` | `skills.lute-tlz-dddd.top` |
|---|---|---|---|
| `generated_at` | 2026-12-07T23:04:58 | **2026-12-07T23:04:58** | 2026-11-11T00:40:14 |
| `skill_pages` | 1,660 | **1,660** | 1,360 |
| `edges`（站点口径） | 11,879 | **11,879** | 10,443 |
| `skill_graph_runtime.edges` | 8,123 | **8,123** | 7,300 |
| `domains` | 25 | 25 | 25 |
| `business_axis.adjudicated` | 1,648 | 1,648 | 1,348 |
| `business_axis.cards_effective` | 1,611 | 1,611 | 1,307 |
| `business_axis.stubs_in_map` | 37 | 37 | 41 |
| `business_axis.unadjudicated_cards` | 12 | 12 | 12 |
| `business_axis.nodes_with_primary` | 57 | 57 | 51 |
| `provenance.vcs_state` | `git` | **同左** | **`unavailable`**（字段存在，值不可解析） |
| `provenance.commit` / `branch` / `dirty` | `47dcd19b6ef1a8d0…` / `main` / `false` | **同左** | `null` / `null` / `null` |
| `provenance.generator_sha256` | `40217c9c76b9987e…` | **同左** | `f737a0d520044af5…`（**与 B 不是同一版生成器**） |

要点：

- **sagegogo 就是 `main`（`47dcd19`）的构建**——依据是它自己的 `provenance` 块：
  `commit=47dcd19b6ef1a8d00ec7c8abbd45c8cfa908b966` / `branch=main` / `dirty=false`，
  与 `git rev-parse main` 逐字相等。所以「HEAD 落后生产」这个前提**不成立**；真正落后的是 lute。
- **lute 也有 `provenance` 块**，只是 `vcs_state: "unavailable"`、commit/branch/dirty 全为 `null`
  ——**「字段存在但值不可解析」和「字段不存在」是两件事**，本文件上一版把前者写成了后者（见 §7 第 5 条）。
  正确的结论是：**无法从 lute 站点自身判断它是哪个 commit 构建的**，跨链路核对不能假设该字段总能解析出值。
- **两站的 `generator_sha256` 不同**（`40217c9c…` vs `f737a0d5…`）。即 1,660 与 1,360 的差值
  同时叠加了「卡片/配置不同」与「生成器不同」两个变量——**不能把整段差异归因给内容**。
- ⚠ **本节「本地」列的取值时点已过**（2026-12-08 6c 复测）：`playbook/build-report.json` 现为
  `generated_at=2026-12-08T16:52:27` / `provenance.commit=dc8e80a14030…` / `branch=fix/merge-readiness`
  / `dirty=true` / 生成器 `40217c9c…` 不变；`skill_pages` 1,660、`edges` 11,879、runtime 8,123、`domains` 25、
  `adjudicated` 1,648、`cards_effective` 1,611、`stubs_in_map` 37、`unadjudicated_cards` 12、
  `nodes_with_primary` 57 **九项全等**。也就是说本地磁盘上是**为 `dc8e80a` 且当时有未提交改动**构建的那一份，
  不是当前 HEAD 的产物；`make check` 重建会改这两个字段，不会改那九项。

---

## 3. 两条发布链路（引用时必须写明是哪一条）

| 维度 | 链路 A · `skills.lute-tlz-dddd.top` | 链路 B · `skill.sagegogo.com` |
|---|---|---|
| 入口文档 | AGENTS.md「Build & Deploy SOP」 | 仓库根 `Makefile` 的 `deploy` 目标 |
| 主机 | `tencent-lighthouse`（SSH 别名） | `root@81.68.192.59` |
| 落地位置 | `/opt/paper2skills/html/`（nginx 静态根，容器外 bind mount） | `/opt/paper2skills-workbench/`（Docker Compose 项目） |
| 站点如何进容器 | **不进**——`docker-compose.prod.yml` 把宿主目录 `:ro` 挂进去 | `deploy/Dockerfile.web` 里 `COPY playbook /usr/share/nginx/html` |
| 回滚点形态 | `html.pre-deploy-YYYYmmdd-HHMM.tar.gz`（目录 tar） | **镜像标签** `paper2skills-{api,web}:pre-<STAMP>`（目录 tar 无效，内容已烘进镜像） |
| 发布命令 | `tar` → `rsync` → 服务端 `rm -rf html/*` + 解包 | `P2S_TAG=<不可变标签> docker compose -f deploy/compose.yml up -d --build --force-recreate` |
| 未知路径首跳 | **302** → `https://lute-tlz-dddd.top/login.html?next=…`（鉴权兜底） | **404**（`deploy/nginx.conf`: `try_files $uri $uri/ =404`） |
| nginx 改动风险 | ⚠ 单文件 bind mount 钉 **inode**：`os.replace`/`mv` 式写入后 `nginx -s reload` 成功但行为不变；新增一级目录必须进 `skills.conf` 的公开前缀清单 | 无此陷阱（配置随镜像走）；`--force-recreate` 只动本项目容器，**不触碰共享反代** |
| 反向断言该写哪个码 | `302` | `404` |

```bash
# 反向断言实测（2026-12-08，不跟随 3xx）
for h in skill.sagegogo.com skills.lute-tlz-dddd.top; do
  printf '%s -> ' "$h"
  curl -sS -o /dev/null -w '%{http_code}\n' "https://$h/nope-does-not-exist-20261208.html"
done
#   skill.sagegogo.com       -> 404
#   skills.lute-tlz-dddd.top -> 302
```

链路 B 的历史缺陷（已由 `a770cf8` 修掉）：`deploy/compose.yml` 写
`image: paper2skills-{api,web}:${P2S_TAG:-latest}`，而旧 `make deploy` **从不设置 `P2S_TAG`**
就执行 `up -d --build --force-recreate` —— 每次发布让在跑镜像丢掉标签，**没有回滚点**。

---

## 4. 可见面差异（同一批路由，两个站点表现不同）

```bash
for h in skill.sagegogo.com skills.lute-tlz-dddd.top; do
  for u in / /experts/ /business/index.html /roles/C-038.html /api/agent; do
    printf '%s %-24s ' "$h" "$u"
    curl -sS -o /dev/null -w '%{http_code}\n' "https://$h$u"
  done
done
```

| 路径 | sagegogo | lute | 含义 |
|---|---|---|---|
| `/experts/`、`/experts/index.html` | **200** | **302 → 登录页** | 53 专家席位那套新页面**只在链路 B 公开**；lute 侧未落进 `skills.conf` 的放行前缀清单 |
| `/business/`、`/roles/`、`/value-stream/` | 200 | 200 | 两条链路都已放行（lute 是 2026-10-01 那次踩坑后补的） |
| `/api/agent`（**GET** 探测） | **405** | **502** | 与 AGENTS.md「固定返回 503 `capability_unavailable`」**不一致**：B 侧路由存在但拒绝 GET，A 侧上游不可达或未代理。**本表只有 GET 证据，未探测 POST，不得据此断言 POST 行为** |

---

## 5. 仓库侧真值（脚本口径，勿手改）

权威快照：`artifacts/taxonomy-baseline-2026-12-08.json`

| 指标 | 值 |
|---|---|
| `vault.unique_cards` | **1,660** |
| `integrity.cards_effective` | 1,612 |
| `integrity.cards_thin` | 22 |
| `integrity.stub_prod_sync` | 48（空壳率 2.89%） |
| `graph.edges` | 11,879 |
| `indices.ps_override_entries` | 1,643 |
| `vault.skill_bearing_domains` | 25 |

⚠ **`integrity.stub_prod_sync` = 48 与站点 `business_axis.stubs_in_map` = 37 不是矛盾**，
是两个定义：后者**只统计真值表已裁决的空壳**，其余 11 张从未裁决的空壳不在其中；
第 12 张未裁决卡不是空壳（见 §5.1）。引用时别把它们当同一个数。

⚠ **该快照内嵌的 `graph.build_report` 不是当前 `playbook/` 那一次构建**：
快照取的是 `generated_at=2026-12-07T22:51:45` / commit `17dc327e`，
而本文 §2 的本地与线上读数是 `2026-12-07T23:04:58` / commit `47dcd19b`。
**两次构建的 `skill_pages` 与 `edges` 相同（1,660 / 11,879）**，所以表格里的对比成立；
但拿快照的 `provenance` 去对站点会得出不一致的 commit——那不是缺陷，是快照时点。

⚠ AGENTS.md 表里的 **Risk Ontology「21 events / 215 mappings / 187 去重 Skill」** 与基线不符：
实测 `risk_events: 20 / risk_mappings: 208 / risk_distinct_skills: 183`，
`risk_dangling_skill_ids: []`、`agent_linked_skills_unresolved: []`（悬挂为 0 是好消息）。

### 5.1 真值表元数据漂移（本轮新测，未修）

`config/skill_biz_map.yaml` 顶部由 `apply_adjudication.py:78-79` 写入三个汇总字段，
**实测与它自己下面的 `skills` 字典不一致**：

| 字段 | 文件里写的 | 按 `skills` 逐条实算 | 差 |
|---|---|---|---|
| `adjudicated_total` | **1,478** | **1,648** | 少 170 |
| `lane_bvs` | 1,133 | 1,140 | 少 7 |
| `lane_capability` | 345 | 508（cvs 430 + cross_cutting 78） | 少 163 |

全仓库检索确认**除写入方（`apply_adjudication.py`）与 `archive/` 历史副本外没有读取方**
（门禁、投影、基线都只读 `skills`），所以站点数字是对的。风险在于**人把头部字段当真值抄进文档**。

**170 的差额已按提交逐轮取证**（`git log -- skill_biz_map.yaml`，每轮比 `^adjudicated_total:` 头部值
与 `^  Skill-` 实算条数）：

| 提交 | 时点 | 头部 | 实算 | 差 | 说明 |
|---|---|---|---|---|---|
| `a68b0d4` | 12-01 16:48 | 1,348 | 1,348 | 0 | 对齐基线 |
| `eee2a9a`…`01182ff` | 12-01 19:49–22:55 | 1,348 | →1,408 | **60** | Round 1–6：每轮 +10 条，**头部一次没动** |
| `c4bf597`…`70f95a1` | 12-02 00:15–10:28 | =实算 | →1,448 | **0** | Round 7–10：**四次都对齐**（1418/1428/1438/1448）——说明机制本身有效 |
| `6dde811` | 12-06 15:10 | 1,458 | 1,538 | 80 | Round 11–19：+90 条，头部只 +10 → **该提交里只有 10 条走了写入方** |
| `a5bac08` | 12-06 20:14 | 1,458 | 1,588 | 130 | Round 20–24：+50 条，头部未动 |
| `1e14b62` | 12-06 21:40 | 1,478 | 1,608 | 130 | Round 25–26：+20 条、头部 +20 → **对齐**，差额不再增长 |
| `558cd0b` | 12-06 22:13 | 1,478 | 1,618 | 140 | Round 27：+10 条，头部未动 |
| `2b2c7de`/`ea43f7c` | 12-07 05:19/18:53 | 1,478 | 1,638 | 160 | Round 28–30 |
| `47dcd19` | 12-07 23:04 | 1,478 | 1,648 | **170** | Round 31：+10 条，头部未动 |

三点结论：

1. **当前的 170 全部来自 12-06/12-07 的批量萃取**（Round 11–19 的 80 + Round 20–24 的 50 +
   Round 27/28–29/31 的 40 = 170）。Round 1–6 造成的 60 的漂移**在 12-02 00:15 被对齐写入吸收掉了**，
   不是存量。
2. **成因是「按行写入绕过 `apply_adjudication`」，不是工具失效**——同一份工具在 Round 7–10 连续四次都算对。
   这与本仓库既有的「改配置按行替换而非整篇 re-dump」纪律一致：按行改能保住注释与顺序，代价就是头部汇总不刷新。
3. **交叉印证 §5.3**：`eee2a9a…01182ff` 这六轮使 `skills` 记录 1,348→1,408（+60），
   与卡片数 1,360→1,420（+60）**逐轮同步**（每轮 +10 卡 +10 条裁决）。
   同一段历史同时解释了两处差额，属独立复核通过。

**处置建议（本轮未做）**：这三个字段应视为**已失效元数据**，引用一律以 `skills` 实算为准。
最小修法是把头部汇总改进门禁的棘轮（`validate_taxonomy_assets.py` 已经在读 `skills`，
顺手比头部三个数即可），而不是补一次写盘——补写只治当下，不阻止下一批按行写入再次漂移。

同时实测**干净的部分**（棘轮仍在起作用）：
`skills` 里 1,648 条记录的缓存字段 `card_integrity` 与磁盘重算**逐条一致（漂移 0）**，
`in map but no card = 0`（无幽灵记录）。

### 5.2 1,612 vs 1,611 的差额有一张具体卡

- 基线 `integrity.cards_effective` = 1,612 = 1,660 张 − 48 张空壳（**按磁盘状态**算）。
- 站点 `business_axis.cards_effective` = 1,611 = 1,648 条裁决 − 37 条空壳（**按真值表**算）。
- 差额 = 1，逐条定位到 **`paper2skills-vault/08-知识图谱/Skill-Query-Intent-Classification-Routing.md`**：
  磁盘 23,927 字节、`status: stable`、`source: human+ai`、`updated: 2026-10-28`、9 条 `[[链接]]`，
  **内容完整（判为 ok）却没有业务轴记录**，因此不进任何 `/business/XX-NN` 节点页、
  不进 `/roles/` 岗位页、不进 `/value-stream/` 流/链页（实测三处命中数 0），
  只出现在 `/business/index.html` 的「待归属校准」分区里。

这是**待裁决**而不是待重建：其余 11 张未裁决卡都是空壳（无原文可承接，AGENTS.md 已登记），
只有这一张有实质内容。

**站点上的实际表现（本地构建 + 线上 B 侧回读一致）**：该卡页面**不隐身**，业务条带渲染的是
占位语「业务归属 · 正在补充业务节点映射锚点。」，节点芯片数 **0**；同一份站点里已裁决的卡渲染
`主节点 XX-NN …` + 辅标签芯片。另外 `/business/index.html` 有独立分区
**「待归属校准 · 12 项」**（说明文案：以下条目正在补充可验证的业务原文锚点，完成校准后将并入对应业务节点），
这 12 张**按名字列出**且可点回各自卡页。

交叉验证投影口径：全站 **1,140 / 1,660** 张 Skill 页含至少一个具体 `business/XX-NN.html` 链接，
与 `build-report.business_axis.listed_primary_on_nodes = 1140` **独立吻合**。

⚠ **AGENTS.md 里这一条的措辞与计数已过期**：P3 第一刀写的是
「1,374 页全出，其中 **22 张**未裁决卡显式显示**「未裁决业务归属」**而不是留白」。
实测现在是 **12 项**、字样是**「正在补充业务节点映射锚点」**，
且**没有任何一页（0 / 1,660）出现「未裁决」三字**——机制仍在（不是留白），字面不成立。
本轮**不改 AGENTS.md**，只登记差异。

⚠ 基线选择规则仍是「按文件名取最后一个」：
`validate_taxonomy_assets.py:300` 用 `sorted(glob("taxonomy-baseline-*.json"))[-1]`。
今天它取到 `…-2026-12-08.json` 是**因为 `-`(0x2D) < `.`(0x2E)**，
而 `…-2026-12-08-r20.json`（内容是 round-20 的 1,560 卡 / 10,615 边，比当天主快照更旧）
恰好排在它前面。**`ls -t` 的顺序和这个规则不一致**——不要用 mtime 推断门禁取的是哪份。

### 5.3 AGENTS.md 的「12-01 基线校正」与它点名的快照不一致（本轮新测，未修）

`AGENTS.md:18` 写「以本条与 `artifacts/taxonomy-baseline-2026-12-01.json` 为准」，逐项对账：

| 指标 | `AGENTS.md:18` 文字 | `taxonomy-baseline-2026-12-01.json` 实测 | lute 现站 | 本地 / sagegogo 现值 |
|---|---|---|---|---|
| Skill 卡 | 1,360 | **1,420** | 1,360 | 1,660 |
| `integrity.cards_effective` | 1,312 | **1,372** | 1,307 | 1,612 |
| `integrity.stub_prod_sync` | 48 | 48 ✓ | — | 48 |
| 站点边 | 10,443 | **10,482** | 10,443 | 11,879 |
| `build_report_generated_at` | 2026-12-01T12:22 | **2026-12-01T22:55:01** | 2026-11-11T00:40:14 | 2026-12-07T23:04:58 |
| 业务轴 `adjudicated` | 1,348 | 快照无此字段 | 1,348 | 1,648 |

读数方式（可复现）：

```bash
.venv/bin/python -c "
import json;d=json.load(open('artifacts/taxonomy-baseline-2026-12-01.json'))
print(d['vault']['unique_cards'], d['integrity']['cards_effective'], d['integrity']['stub_prod_sync'],
      d['graph']['edges'], d['graph']['build_report_generated_at'])"
```

- **差额已归因（本轮取证完成）**：那 60 张就是 12-01 当晚的 Round 1–6。逐提交数卡（同一把尺）：

  ```bash
  for c in f1a8301 eee2a9a db82a52 5183d60 9f2167d 01182ff 47dcd19; do
    n=$(git -c core.quotePath=false ls-tree -r --name-only $c -- paper2skills-vault \
        | grep -cE '^paper2skills-vault/[^/]+/Skill-[^/]+\.md$'); echo "$c $n"; done
  # f1a8301 1360 · eee2a9a 1370 · db82a52 1390 · 5183d60 1400 · 9f2167d 1410 · 01182ff 1420 · 47dcd19 1660
  ```

  `AGENTS.md:18` 的 1,360 = **`f1a8301`（12-01 12:06:16「baseline snapshot before architecture governance」）**
  的状态；它点名的快照是 **`01182ff`（12-01 22:55:52「complete Round 6 (1,420 Skills …)」）** 的状态，
  快照内 `generated_at=2026-12-01T22:55:01` 比那次提交早 51 秒，对得上。
  **即：文字描述的是当天中午，快照描述的是当天深夜——文字没有在晚间盘点后被刷新。**
- `adjudicated` 一侧对不上是**定义差异**而非笔误：基线快照的 `taxonomy_p1` 只有五个文件路径
  （`gate / gold_labels / lexicon / node_catalog / schema`），**不含裁决计数字段**，所以 1,348
  不可能由这份快照复核。它的来源已在 §5.1 定位到：`skill_biz_map.yaml` 头部
  `adjudicated_total` 在 **`a68b0d4`（12-01 16:48）时值 1,348，且当时与实算一致**——
  即这个数字**当时是对的**，只是同一天晚上就被 Round 1–6 甩开了 60 条。
  这也说明 AGENTS.md 该行的四组数字分别取自**两个时刻**（16:48 的真值表头部 + 12:22 的 build-report），
  拼在一起看会以为同一时点。
- 另注：`AGENTS.md:18` 同一行还把 1,360/10,443 说成 `make build` 实测——
  它与 lute **当前**站点的这两个数完全相同，但 lute 的构建时点是 2026-11-11，
  早于本仓库首次提交（`f1a8301`，12-01 12:06），**因此无法用 git 判断 lute 是从哪个状态构建的**
  （lute 的 `build-report.json` 也没有 `provenance` 字段）。这是巧合还是当时部署过，本轮不可判定。

### 5.4 `nodes_with_primary` 51 → 57 的差额：6 个原硬缺口已被填，剩 2 个是范围外（本轮新测）

§2 表里 lute = **51**、本地/sagegogo = **57**。逐节点实算（`skill_biz_map.yaml` 的 `biz_primary` 计数
配 `biz_nodes_catalog.yaml` 的 59 个 id）：

```
catalog nodes: 59 | nodes_with_primary: 57 | zero: 2 → ['IO-05', 'OL-07']
```

对照 AGENTS.md「P3 第一刀」登记的 **8 个无主节点**（CO-01/CO-08/CO-10/IO-05/OL-07/SP-02/SP-03/TP-07），
现在的主归属条数与目录判定：

| 节点 | 现主归属 | 目录 `scope_status` / `gap` | 状态 |
|---|---|---|---|
| CO-01 渠道接入 | 4 | `in_scope` / `thin` | 已填 |
| CO-08 B2B 报价 | 5 | `in_scope` / `content_gap` | 已填 |
| CO-10 | 4 | `in_scope` / `thin` | 已填 |
| SP-02 组合设计 | 4 | `in_scope` / `label_only` | 已填 |
| SP-03 | 6 | `in_scope` / `content_gap` | 已填 |
| TP-07 业务内控 | 3 | `in_scope` / `content_gap` | 已填 |
| **IO-05 样品验证** | **0** | `retrieval_out_of_scope` / `out_of_scope` | **按设计不填** |
| **OL-07** | **0** | `retrieval_out_of_scope` / `out_of_scope` | **按设计不填** |

读数：**51 + 6 = 57 完全对得上**，且剩下 2 个零主归属**不是缺口**——目录里它们标的是
`retrieval_out_of_scope`（HR-5 排除项，P4 也不给它们配额）。所以这一列不能当「还差 2 个节点」读。

⚠ 同时给 AGENTS.md 的两条已登记事实**更新状态**（本文只登记，不改那份文件）：
「真实内容缺口集中在 OL-09 / OL-05 / TP-07 / CO-08」与「候选覆盖最低节点给出真实缺口排序」里
**CO-01 / CO-08 / CO-10 / SP-02 / SP-03 / TP-07 六项已不再为 0**——那是 2026-10 的口径。

---

## 6. Git / CI / 远端状态

```bash
git log --oneline -1 main
git ls-remote --heads origin          # ← 用这个，不要只信 git branch -r
gh api repos/zjgulai/paper_to_skills/branches/main/protection
```

- 仓库：`/Users/pray/project/paper_to_skills` → `git@github.com:zjgulai/paper_to_skills.git`
- `main` = `origin/main` = `47dcd19`（PR #4 已于 2026-12-01 MERGED）。
- **`main` 未启用分支保护**（API 返回 `Branch not protected`）。CI 契约测试转绿前不应启用。
- 本地工作分支 `fix/merge-readiness` 领先 `main` **7 个提交（`git rev-list --left-right --count main...HEAD`
  = `0 7`），均未推送**（2026-12-08 6c 复核；本文件上一版此处写的是 3 个，落后于实际）：
  - `bb04e51` fix(ci) — 契约测试前先构建站点 + 论文文本夹具纳入版本控制
  - `f2cc9c7` fix(sync) — 恢复同步前的审核失败关闭门
  - `a770cf8` fix(release) — 发布改为流式远端脚本 + 不可变标签回滚点 + 显式写生产门禁
  - `4c8a37c` docs(baseline) — 本文件
  - `d24fb1a` fix(radar) — `roadmap_phase` 按 frontmatter 段判存在性 + 40 张实卡补字段（见 §9）
  - `dc8e80a` fix(release) — 收敛为单一发布链路 `skill.sagegogo.com`（见 §9）
  - `828a5d8` chore(release) — live-gate 补溯源守卫，发布取值改走 `Makefile.local`
- origin 实际有 **4 个 head**：`main`、`gh-pages`、`feat/voc-deep-analysis-mvp`、
  `legacy/main-20260715`。**本地 `git branch -r` 只列得出 `origin/main`**（从未 fetch 过其余），
  所以「某分支不存在」的结论必须由 `git ls-remote` 得出，不能由本地视图得出。
  本轮计划**不整体合并** `gh-pages`、`legacy/main-20260715`、`backup/local-governance-2026-12-01`。
- 知识库在仓库里：`paper2skills-vault/` 下 1,660 张卡**全部被 git 跟踪**，
  未跟踪未忽略 = 0，被忽略 = 0（`.gitignore:34` 只排除 `paper2skills-vault/papers/`）。

---

## 7. 本次被推翻的读数（我自己造成的，留作取证纪律）

前四条都属同一类病：**尺子的判据和被测对象的真实规则不一致**，而不是数据有问题。
第 5–7 条是 6c 复测本文件时新抓到的，同样是我的探针/表述问题（不是站点变了）。

1. **「git 只跟踪 185 张卡，1,475 张不在仓库里」——错的。**
   `git ls-files | grep 'Skill-.*\.md$'` 在 `core.quotePath` 默认开启时把中文路径输出成
   八进制转义并**外加双引号**，行尾不再是 `.md`，于是只有纯 ASCII 域名目录（`10-MAS/`）匹配得上。
   加 `-c core.quotePath=false` 后是 **1,661**（其中 1 张是
   `16-智能体工程/MIGRATED-Skill-Self-Improving-LLM-Agent-Pipeline.md`，
   basename 不以 `Skill-` 开头，故与 `find -name 'Skill-*.md'` 的 1,660 差 1）。
2. **「线上比 HEAD 落后约 300 张卡」——错的。** 那是拿 AGENTS.md 的 1,357 去比本地 1,660。
   实测 sagegogo 就是 1,660。300 页的差在**两个站点之间**。
3. **「origin 上没有 legacy/gh-pages」——错的。** 只看了本地 remote-tracking 分支；
   `git ls-remote --heads` 显示四个 head 都在。
4. **「未裁决卡在站点上整体隐身、`/business/index.html` 不列它」——错的**（这是我自己上一版草稿写下的话）。
   两个探针错因值得记：① 我用 `href="([^"]*business/…)"` 抽链接，而条带模板输出的是**单引号**
   `href='…'`，于是连已裁决卡都被数成「只有 1 个 business 链接」，看起来像「条带没渲染」；
   ② 我拿「未裁决」三字当检索针，站点的实际字样是「待归属校准」与「正在补充业务节点映射锚点」。
   **结论：判断可见面要按渲染后的实际字样与属性引号形态取针**——这与本仓库已登记的
   「`&gt;` 转义」「卡片侧标题 ≠ 站点显示标签」是同一族错的第 N 次。
5. **「lute 的 `build-report.json` 里没有 `provenance` 字段」——错的**（本文件 §2 上一版写下的原话）。
   6c 按**原始字节**与**解析后键**双口径复测：`b"provenance" in raw` 与 `"provenance" in json.loads(raw)`
   在两站上**都为 True**。lute 的真实值是 `{"vcs_state": "unavailable", "commit": null, "branch": null,
   "dirty": null, "generator_sha256": "f737a0d5…"}`。
   错因是把「值为 null / 不可解析」当成了「字段缺失」。**如实说明边界**：产出该结论的那次探针脚本
   我没有留档，所以无法断定当时是取值方式错还是输出被截断——只能确定**结论本身站不住**。
   教训：`d.get("x")` 返回 `None` 有两种成因，`"x" in d` 才能分开它们。
6. **用 `curl -sSI`（HEAD）探 `/api/` 路由得到的一串 405，不能读成「接口未开放」。**
   HEAD-vs-GET 对照实测（sagegogo）：`/api/capabilities` HEAD **405** / GET **200**；
   `/api/v1/skills/search` HEAD **405** / GET **401**；`/api/agent` HEAD **405**；
   只有静态兜底的 `/healthz` HEAD **200**。这些路由只注册了 GET，**405 是方法不匹配，不是可用性结论**。
   本仓库对状态码的既有纪律是「用不跟随重定向的方式取」，但**「不跟随」不等于「可以换方法」**——
   链路 A 的 302 陷阱把这条经验错误地推广到了 API 面。
7. **「B 站 `/api/feishu-data` 无鉴权直接 401」——不完整，因此会误导。**
   6c 复现裸 GET 得到的是 **422**：`app.py:1670+` 把 `app_token` / `table_id` / `agent_id` 声明为
   `Query(...)` 必填，FastAPI **在进入函数体之前**就做参数校验，所以 `_check_api_key`（`app.py:1698`）
   根本没被执行——**422 对鉴权行为不提供任何证据**。补齐参数后才拿到真正的 **401**
   `{"error":"unauthorized","message":"需要运营方签发的企业试点 API Key。"}`。
   结论要写成「缺参 422 / 齐参 401」两步行为，而不是一个状态码。

---

## 8. 未做 / 需单独授权

- **未推送、未开 PR、未合并、未部署**——本轮全部改动只落在这台机器的本地提交里。
- 未启用 `main` 分支保护（等 CI 转绿）。
- 未修 §5.1 的头部汇总字段（属 `apply_adjudication.py` 写入逻辑，改动影响后续每次落盘），
  未裁决 §5.2 那张卡（业务归属是人的裁定，不由脚本代劳）。
- 未改动 AGENTS.md 的 Current State 数字（该表由 `build_taxonomy_baseline.py` 生成，手改即失效）。**本条的「建议加一行日期化纠正」已落地并需更正时点**：`dc8e80a` + `828a5d8`
  已在 AGENTS.md 写入「唯一发布目标 = `skill.sagegogo.com`」并把旧链路标注为**已退役/不可再执行**
  （`git diff main..HEAD -- AGENTS.md` 为 127 增 / 13 删；`grep` 该 diff 中的 1,3xx/1,6xx/10,4xx/11,8xx
  计数为空，证实**只动口径、未动数字**）。**仍待裁定的是数字本身**：AGENTS.md 的 Current State 表
  现在写的是 1,357 页 / 10,406 边 / 第三十一批（2026-10-08），与线上 1,660 / 11,879（2026-12-07）差约两个月。
- 未探测 `POST /api/agent`，因此不对其行为作任何断言。
- 泄露的 DeepSeek 密钥（前缀已在 `docs/reports/architecture-governance-2026-12-01.md:47-48`
  登记，此处不复述）轮换仍是人工 TODO；
  根目录 `key_20261027.pem` 未读取、未打印、未提交（`.gitignore:7` 已排除 `*.pem`）。

---

## 9. 单一发布目标裁定（2026-12-08）

**一句话**：今后只发布到 `root@81.68.192.59` / `https://skill.sagegogo.com`（下称 **B**），
`skills.lute-tlz-dddd.top`（下称 **A**）退役、不再是发布目标。本节把裁定落地时**两边的实测差值**钉住——
一旦 A 退役，这张对照表就再无重取的机会。

### 9.1 裁定原文与盘上更正

用户裁定（逐字）：

> 我们今后只推送到已下服务器：我的腾讯云级服务器上相关信息如下：服务器: 81.68.192.59 / 域名: skill.sagegogo.com /
> 用户名：root / ssh 公网密钥是 /Users/pray/project/Sagehub/developID/ 目录下的 key20261027.pem 文件。

两处取值与盘上不符，已按实测更正后写入 `AGENTS.md` / `Makefile`（`dc8e80a`、`828a5d8`）。
**只查存在与可读，未读取内容**：

| 项 | 裁定原文 | 盘上实测 | 取证 |
|---|---|---|---|
| 目录 | `/Users/pray/project/Sagehub/developID/` | `/Users/pray/project/Sage_hub/developID/` | `ls -d /Users/pray/project/Sagehub` → `No such file or directory` |
| 文件 | `key20261027.pem` | `key_20261027.pem` | 多一个下划线；`test -r` 通过 |

发布取值落在**仓库外**的 `Makefile.local`（`.gitignore:6` 排除，机器相关取值不提交），实测：

```
✓ 发布门禁通过：来源 828a5d8db62c 标签 828a5d8db62c → root@81.68.192.59 / https://skill.sagegogo.com
```

`828a5d8db62c` 无 `-dirty` 后缀 = 工作树干净，标签能回指一份确定的代码。

⚠ 仓库根仍留有一份同内容副本 `./key_20261027.pem`：**未被 git 跟踪**
（`git ls-files --error-unmatch key_20261027.pem` 报 pathspec 不匹配），靠 `.gitignore:7` 的 `*.pem` 挡住；
与仓库外那份 **sha256 全等**（均 `bc25f348ca00…`）、**inode 不同**（602905371 vs 636676553），即两份独立文件。
`Makefile:78` 会拒绝把私钥放在仓库目录内，所以这份副本对发布流程毫无用处、只扩大误提交面。
**删除属用户侧动作，本轮未动。**

### 9.2 退役时点上两边的实际差值

`build-report.json` 逐字段（本轮重新 GET，非 §2 的旧值；缓存 `/tmp/br_*.json`，取于 18:44:29 / 18:44:31）：

| 字段 | B `skill.sagegogo.com` | A `skills.lute-tlz-dddd.top` |
|---|---|---|
| `skill_pages` | **1,660** | **1,360** |
| `edges`（站点口径） | **11,879** | **10,443** |
| `skill_graph_runtime.edges`（运行时口径） | 8,123 | 7,300 |
| `business_axis.adjudicated` | 1,648 | 1,348 |
| `business_axis.cards_effective` | 1,611 | 1,307 |
| `business_axis.stubs_in_map` | 37 | 41 |
| `business_axis.unadjudicated_cards` | 12 | 12 |
| `business_axis.nodes_with_primary` | 57 | 51 |
| `generated_at` | 2026-12-07T23:04:58 | 2026-11-11T00:40:14 |
| `provenance.vcs_state` | `git` | **`unavailable`** |
| `provenance.commit` / `branch` / `dirty` | `47dcd19b6ef1a8d00ec7…` / `main` / `false` | **`null` / `null` / `null`** |
| `provenance.generator_sha256` | `40217c9c76b9987e9cbe…` | `f737a0d520044af55c94…` |

三条结论，**其中第二条对本节自己的推论设了边界**：

1. 两边差 300 页 / 1,436 边 / 300 条裁决 / 6 个有主归属节点，差约 **26 天**的构建。
2. **不能把这 300 页断言为纯内容增长**：`generator_sha256` 两边不同（`40217c9c…` vs `f737a0d5…`），
   即产出这两个站点的**生成器代码本身就不是同一版**。页面数与边数的口径会随生成器变，
   差值里混着「代码差」，没有做变量隔离之前不能归因为「内容差」。
3. A 的 provenance 整块是 `vcs_state: unavailable` + 三个 null —— 这是 §7 第 5 条那次误读的正确版本：
   **字段两边都在，值不同**。退役 A 之后，「这个站点由哪个 commit 生成」这条可追溯性只在 B 侧成立。

### 9.3 待发面（本地 8 个提交里）的唯一可见变化，实测是看得见的

本轮待发的内容改动集中在 `d24fb1a`：**40 张 `ok` 实卡补 `roadmap_phase`**（`git show --diff-filter=M`
在 `paper2skills-vault` 下正好 40 个文件；41 个新增文件里 40 个是改前快照 `archive/p6-roadmap-phase-fill-2026-12-08/`、
1 个是 `artifacts/p6-roadmap-phase-fill-2026-12-08.json`）+ **5 张卡因尺子修正而变**（尺子：
存在性从 `content[:600]` 窗口改成按 frontmatter 段判）。四把尺子交叉读数（`/tmp/6c-rulers/m.py`）：

| 组合 | D2=3.0 | D2=5.0 |
|---|---|---|
| 线上卡片 × 旧尺（= 线上现状） | 111 | 1,549 |
| 线上卡片 × 新尺（只换尺） | 106 | 1,554 |
| HEAD 卡片 × 旧尺（只改卡） | 71 | 1,589 |
| HEAD 卡片 × 新尺（= 待发面） | **66** | **1,594** |

**净变化：45 张上调（3.0→5.0），0 张下调**；换尺带来 5 张、补字段带来 40 张，重叠 **0**。
换尺那 5 张全部在 `04-供应链`（frontmatter 结束于第 604/617/629/633/641 字符，正好被旧的 600 窗口切掉）：
`Skill-Dynamic-Lot-Sizing-MOQ`、`Skill-Inventory-Health-Aging-Attribution`、
`Skill-New-Product-Inventory-Coldstart`、`Skill-Promotion-Demand-Decomposition`、`Skill-Supplier-Capacity-Planning`。
残存 66 张 @3.0 的构成实测为 **48 张 `stub_prod_sync` + 18 张 `ok` + 0 张 `thin`**——
即本轮之后仍有 18 张 `ok` 卡没有 `roadmap_phase`（`card_structure.py` 的 `[CARD-ROADMAP-DECLARED]` 棘轮已登记这 66 张，新增即 FAIL）。

**这 45 张卡会不会改变用户看到的东西？会，且只有一处。** 实测两件事：

- `roadmap_phase` 这个字段**本身从不出现在渲染后的 HTML 里**（`grep -c` 在 `playbook/` 的 15 处命中全是代码正文里的巧合字样），
  它唯一的下游是 Skill 页雷达的 **D2 维度**（`builders/page_shell.py:548`）。
- 拿同一张卡比线上与本地构建的雷达数组（本地 = `playbook/`，`built=2026-12-08T16:52:27`，
  provenance `commit=dc8e80a…` + `dirty=true`；`828a5d8` 只改 Makefile/AGENTS/文档、**未改任何生成脚本**，
  已由 `git show --name-only 828a5d8` 复核，所以这份页面的渲染逻辑与 HEAD 相同）：

| 卡 | 线上（A/B 同源内容） | 本地待发 |
|---|---|---|
| `Skill-Dynamic-Lot-Sizing-MOQ` | D2 **3.0**，`待改进 · 63分` | D2 **5.0**，`待改进 · 65分` |
| `Skill-Inventory-Health-Aging-Attribution` | D2 **3.0**，`中等 · 71分` | D2 **5.0**，`中等 · 73分` |
| `Skill-Query-Intent-Classification-Routing`（残存 @3.0 的那 66 张之一） | D2 **3.0**，`待改进 · 61分` | **不变** 3.0 / `待改进 · 61分` |

**顺带查出的一条可见面自相矛盾（本轮登记、未修）**：第一行本地徽章写「65分」却仍标「待改进」。
根因是 `page_shell.py:582` 用**未取整**的总分比阈值（`>= 65` 才判「中等」），而 `:609` 的徽章用
`{total:.0f}` **取整**显示——该卡各轴实测相加为 **64.9**，显示 65、判定按 64.9。属产品可见面缺陷，
不是本批引入（本批只是把它推到 64.9 这个恰好跨进取整区的位置）。

### 9.4 退役 A 会一次性失去的接口面与页面面（本轮全部实测）

A 侧 nginx 用逐个前缀的放行清单，未列中的路径落进 `location /` 兜底 = **302 → 登录页**。
所以 **A 上的 302 不证明文件存在或不存在**，只证明该前缀未放行。B 侧 `deploy/nginx.conf` 是
`try_files $uri $uri/ =404`，未知路径直接 **404**。注册方法取自 `paper2skills-services/app.py`：
`/api/capabilities` = GET（:759）、`/api/agent` = POST（:813）、`/api/daily-inspect` = POST（:1088）、
`/api/feishu-data` = GET（:1670）、`/api/feishu-data/schema` = GET（:1768）。

下表全部用 **GET、不跟随重定向、不用 `-I`** 取（`curl -sS -o /dev/null -w '%{http_code} %{size_download} %{time_total}'`），
逐格存盘在 `/tmp/6c-curl-probe.json`（取于 `2026-12-08T19:12:51`）。状态码后面的 **B 是响应体字节数**：

同一张表在 19 分钟后复跑了一次，落盘 `/tmp/6c-rerun.json`（`probed_at=2026-12-08T19:31:29`）。复跑覆盖本表 11 行中的 9 行
（没带 `/api/agent`、`/api/daily-inspect` 两行），**重叠的 18 格状态码与响应体字节数逐格全等、差异 0 格**，只有耗时不同。
下表里的耗时取自 19:12 那一轮。

| 路径（GET） | B `skill.sagegogo.com` | A `skills.lute-tlz-dddd.top` |
|---|---|---|
| `/build-report.json` | 200（2,390 B / 2.78 s） | 200（2,447 B / 3.76 s） |
| `/healthz` | 200 `ok`（3 B / 1.64 s） | **302 → `login.html?next=…%2Fhealthz`**（145 B / 2.65 s）——健康端点在公网不可观测 |
| `/api/capabilities` | 200（7,230 B / 3.90 s） | **502**（157 B / 3.75 s） |
| `/api/feishu-data/schema` | 200（879 B / 2.52 s） | **502**（157 B / 3.29 s） |
| `/api/feishu-data`（不给参数） | **422**（259 B / 2.80 s）——`app_token`/`table_id`/`agent_id` 是必填 `Query(...)`，**参数校验先于鉴权** | 502（157 B / 4.58 s） |
| `/api/feishu-data?app_token=probe&table_id=probe&agent_id=probe` | **401**（84 B / 2.27 s，走到 `app.py:1698` 的 `_check_api_key`） | 502（157 B / 4.30 s） |
| `/api/agent` | 405（31 B / 1.88 s，该路由只注册 POST） | 502（157 B / 1.95 s） |
| `/api/daily-inspect` | 405（31 B / 3.05 s，该路由只注册 POST） | 502（157 B / 2.79 s） |
| `/experts/index.html` | **200（208,189 B / 3.84 s）** | 302（145 B / 5.13 s） |
| `/settings.html` | 200（27,632 B / 2.06 s） | 302（145 B / 4.63 s） |
| 未知路径 `/nope-does-not-exist-20261208.html` | **404**（146 B / 5.03 s） | **302**（145 B / 7.85 s） |

A 侧 6 个 `/api/*` GET 变体的响应体**全部是同一个 157 B**，即那份 502 是 **nginx 的默认错误页、不是应用产出的**——
上游 `p2s-service` 此刻就不通。A 侧所有 302 的响应体同样恒为 145 B（跳转页）。这两条 constancy 本身就是证据：
它们说明这些读数来自边缘层，而不是后端逻辑。

所以「退役 A」不只是少一个静态站：`p2s-service` 的后端接口与**独立一套可观测面**只在 A 上跑着。
本轮 A 的 `/api/*` 全 502，意味着**这套观测面现在就是坏的**；但 **502 与 B 的 200/401/405/422 是两种不同的信息**，
退役 A 之后「同一份代码在两套部署下的差异」这一层对照机会就没了。
**未探测任何 `POST`**：`/api/daily-inspect` 的 POST 会真的推飞书告警，属生产写操作。

另记一条文档缺口：`/experts/index.html`（3+50 数字专家视图）由 `build_playbook.py:704-709` 从
`config/orgmap_experts_3plus50.json` + `biz_nodes_catalog` + 真值表主归属 + 卡片 `expert_seats` 派生，
**而 `grep -c experts AGENTS.md` = 0**——一个已上线的整页族没进 AGENTS.md 的页面表。本轮只登记，未补文档。

### 9.5 探针纪律（本轮新增的三条，每条都有盘上凭据）

- **本机走的是代理，所有耗时都不是直达源站的**：`HTTP_PROXY` / `HTTPS_PROXY` / `ALL_PROXY` / `NO_PROXY` 在本 shell 里**都是 SET**
  （只查存在、未打印值，代理 URL 可能含凭据）。这解释了本轮那次误读：`curl -sSI … | head -1` 打印的是
  `HTTP/1.1 200 Connection established`——**代理对 CONNECT 的应答，不是源站对路径的应答**，我一度据此判定「HEAD 到处都 200」。
  推论：**§9.4 表里的秒数只能用于横向比较，不能当作源站延迟**；判状态码一律取 `-w '%{http_code}'`，不要读响应首行。
- **状态码 000 = 探针没取到，不是路径不可用**：`/tmp/6c-head-probe.json`（19:19:37）里 A `/experts/index.html` 的
  HEAD 返回 **000**、stderr `curl: (35) Recv failure: Connection reset by peer`（5.79 s），而**同一次运行**里同一路径 GET = 302（12.91 s）；
  19:12 那轮同路径 GET 只用了 5.13 s。**服务器抖动是事实不是噪声**：`/tmp/6c-probe3.json`（urllib，`probed_at = 2026-12-08T19:01:56`）里有三格超时——
  B `/api/capabilities` **一次** 21.282 s `TimeoutError`、A `/healthz` 22.416 s、A `/experts/index.html` 22.582 s（该脚本每个路径只请求一次，
  所以这份 artifact 里每格最多一条超时。**本节初稿此处写过「urllib 在 18:53 连续两次 21 s 超时」，两处都不成立**：次数是 1，
  而 18:53 在盘上对应不到任何一次探测（本轮四个 artifact 的 `probed_at` 依次是 19:01:56 / 19:12:51 / 19:19:37 / 19:21:22，
  最早的脚本 mtime 是 18:56:12 的 `/tmp/6c-probe.sh`）——那是我从记忆里敲的时间，与 §7 第 5–7 条同属「先写数再找凭据」这一类错。
  而 curl 在 19:12 / 19:19 分别 3.90 s / 3.12 s 取到 200 + 7,230 B；A `/healthz` 同一轮（19:12）2.65 s 就取到了 302。
  **同一格在一轮会话里三种结局**：A `/healthz` 在 19:12 = 302、在 19:21~19:30 之间那次**未落盘**的手工循环里 = `000` + 连接重置、
  在 19:31 的落盘复跑 `/tmp/6c-rerun.json` 里 = 302 / 145 B / 4.553 s。那次 `000` 没有 artifact，所以我没有把它写成任何结论，
  只把它当作「为什么每格必须带取数时间」的例子——**这正是 §9 复现脚本一节补记它的用途**。
  每个格子必须标「取到 / 未取到」，**不许把"这次取到了"外推成"稳定 200"**，也不许把"这次没取到"外推成"该端点坏了"。
- **「不跟随重定向」不等于「可以换方法」**：B 侧对**注册为 GET 的 `/api/*` 路由** HEAD 返回 **405**、对**静态文件与 `/healthz`** HEAD 返回 **200**
  （实测 5 条：`/api/capabilities` 405 / `/api/feishu-data/schema` 405 / `/healthz` 200 / `/build-report.json` 200 / `/experts/index.html` 200；
  对应 GET 全部 200）。A 侧 4 条能答的 HEAD 与 GET 同值（302 / 200 / 502 / 502）。
  所以**探 `/api/` 必须用 GET**：用 HEAD 会把「活着」读成「报错」，反过来拿 HEAD 的 200 推断「该 API 可用」也不成立。
  ⚠ 另记一条工具级坑：**`curl -X HEAD` 不可用**——它保留 GET 的语义却按 HEAD 处理响应，对有 body 的路由直接
  `curl: (18) transfer closed with N bytes remaining to read`，本轮四次尝试**全部**如此。要 HEAD 就用 `curl -I`。

### 9.6 能力可用性仍以 `capabilities.json` 为唯一真值源

`paper2skills-services/capabilities.json`（`schema_version: 2026-08-13.v2`）：
available **5**（`agent_catalog` / `diagnosis_preview` / `privacy_controls` / `public_knowledge` / `server_report_sync`）、
unavailable **6**（`agent_analysis` / `chat_analysis` / `feishu_automation` / `feishu_event_ingest` / `feishu_login` / `mas_execution`）、
pilot_only **2**（`feishu_data_read` / `skill_api`）。
**状态码不是能力证明**：上表的 200/401/405/422/502 只描述 HTTP 层，某接口通了不等于该能力对用户开放。
一处需说明的表面矛盾：`/api/feishu-data/schema` 在 B 上无鉴权即 200——
这是代码里刻意写明的（`app.py:1772` 注释「无需鉴权，方便客户建表」），与 AGENTS.md 的
「飞书数据接入 = `pilot_only`」不冲突（受 pilot 约束的是**数据行**，不是字段模板；数据行那条路径实测要 Bearer key：401）。

但「刻意公开」的实际覆盖面本轮量出来比注释说的宽（`/tmp/6c-schema-probe.json`，19:21）：

| `agent_id` 取值 | 响应体 | 返回的顶层字段 |
|---|---|---|
| 不给参数 | 879 B，`sha256[0:16] = 3cc4d458ed93ff8a` | `all_schemas` / `supported_agents` / `usage` |
| 给一个**不存在**的 id（`probe`） | 879 B，**与上一行逐字节相同** | 同上 |
| 给一个**存在**的 id（`agent-pnl-analyzer`） | 326 B | `agent_id` / `required_fields` / `table_template_hint` |

即：**未知 id 不会 404，而是回落到全量目录**，任何人无凭据即可拿到全部 Agent 的字段模板清单。
本轮只登记这一事实，未改代码——要不要收紧（无效 id 明确报错、`all_schemas` 收进鉴权后）属产品决定，
且它决定的是「公开目录里露多少业务字段结构」，不在本次合并范围内。

### 9.7 下一步（每一件都需单独授权）

1. 推送 8 个本地提交（`main..HEAD` 现有 7 个 + 本节这个）到 `git@github.com:zjgulai/paper_to_skills.git`。
2. `make live-gate` → `make deploy P2S_LIVE_GATE=DEPLOY-AUTHORIZED`，把 §9.3 的 45 张卡发到 B。
3. 发布后对 B 回读那 45 张卡页面，确认 D2=5.0 与徽章 +2 分真的到了线上（不能只看 build-report 的页数/边数）。
4. 裁定是否把 AGENTS.md 的 Current State 数字（1,357 / 10,406 / 第三十一批）对齐到 §9.2 的 B 实测（1,660 / 11,879 / 2026-12-07）。
5. 是否给 `/experts/` 补 AGENTS.md 页面表条目（§9.4 末）。
6. §9.3 的取整 vs 阈值矛盾要不要修（改一行，但会移动全站徽章文案，属可见面变更）。
7. §9.6 那条公开面要不要收紧：无效 `agent_id` 明确报错、`all_schemas` 收进鉴权后。这是**改 `app.py` 的行为**，
   会影响已在用该接口建表的客户，需单独裁定，不在本次合并范围内。

### 9 的复现脚本

```bash
# §9.2 两边 build-report 逐字段（只读 HTTPS）
for h in skill.sagegogo.com skills.lute-tlz-dddd.top; do
  curl -sS --max-time 25 "https://$h/build-report.json" -o "/tmp/br_$h.json"
done
python3 -c "
import json
for h in ('skill.sagegogo.com','skills.lute-tlz-dddd.top'):
    d=json.load(open('/tmp/br_%s.json'%h)); b=d.get('business_axis',{})
    print(h, d['skill_pages'], d['edges'], d['generated_at'], d.get('provenance'), {k:b.get(k) for k in ('adjudicated','cards_effective','stubs_in_map','unadjudicated_cards','nodes_with_primary')})
"

# §9.3 待发面：两边 vault 各导出一份，四把尺子交叉（脚本见 /tmp/6c-rulers/m.py）
git -C . archive 47dcd19b6ef1a8d00ec7c8abbd45c8cfa908b966 | tar -x -C /tmp/6c-live
git -C . archive HEAD | tar -x -C /tmp/6c-head

# §9.4 只读状态码探测（GET、不跟随重定向、绝不 POST）
# 本轮实际留下五份 artifact，按 probed_at 排列。全部在 /tmp，未入库（6c 的批准范围只有这一份文档）。
python3 /tmp/6c-probe3.py       # → /tmp/6c-probe3.json        probed_at=2026-12-08T19:01:56，urllib，每路径恰好 1 次请求，timeout=20
python3 /tmp/6c-curl-probe.py   # → /tmp/6c-curl-probe.json    probed_at=2026-12-08T19:12:51（mtime 19:14:28），12 路径 GET
python3 /tmp/6c-head-probe.py   # → /tmp/6c-head-probe.json    probed_at=2026-12-08T19:19:37（mtime 19:20:49），HEAD 与 GET 同轮对照
python3 /tmp/6c-schema-probe.py # → /tmp/6c-schema-probe.json  probed_at=2026-12-08T19:21:22，/api/feishu-data/schema 三种入参
python3 /tmp/6c-rerun.py        # → /tmp/6c-rerun.json         probed_at=2026-12-08T19:31:29，§9.4 表格复跑（9 路径 × 2 主机）
# 早期两份 /tmp/6c-probe.sh（mtime 18:56:12）与 /tmp/6c-probe2.sh（18:56:49）是**有缺陷的版本**，
# 它们用 `curl -sSI | head -1` 取状态码，会把代理的 `HTTP/1.1 200 Connection established` 当成真 200
# ——§9.5 第 1 条登记的就是这个。不要照它们复现。

# §9.5 第 2 条的抖动证据：在 19:21:32（schema 探测落盘）与 19:30:56（写下这个复跑脚本）之间我手工跑过一次同表循环，
# **那一次没有落盘**——A `/healthz` 取到 `000` + `curl: (35) Recv failure: Connection reset by peer`，其余 17 格与 §9.4 相同。
# 补 /tmp/6c-rerun.py 正是为了让这个现象有可查的对照：**19:31:29 的落盘复跑里 A `/healthz` = 302 / 145 B / 4.553 s**。
# 也就是说同一格在一次会话里既取到过 302、也取到过连接重置——所以只有「取到 / 未取到」，没有「稳定 200」。

# 环境里确有代理，但**只看存在性、不打印值**（值可能含凭据）。这条是实测通过的写法：
env | sed -n 's/^\([A-Za-z_]*[Pp][Rr][Oo][Xx][Yy][A-Za-z_]*\)=.*/\1=SET/p' | sort
# 实测输出：ALL_PROXY=SET / HTTPS_PROXY=SET / HTTP_PROXY=SET / NO_PROXY=SET / no_proxy=SET
# （http_proxy / https_proxy / all_proxy 小写未设置）→ 所有耗时都是经代理测得的，只能横向比，不能当源站延迟。
```

---

## 附：§5.1 / §5.2 的复现脚本

```bash
.venv/bin/python - <<'PY'
import sys, yaml, pathlib, collections
sys.path.insert(0,"."); sys.path.insert(0,"paper2skills-skills/playbook-generator/scripts")
import card_integrity
from paper2skills_common.assets import iter_skill_files
mp = yaml.safe_load(open("paper2skills-skills/playbook-generator/scripts/config/skill_biz_map.yaml"))
recs = mp["skills"]
print("header:", mp["adjudicated_total"], mp["lane_bvs"], mp["lane_capability"],
      "actual:", len(recs), dict(collections.Counter(r["lane"] for r in recs.values())))
cards = {p.stem: p for p in map(pathlib.Path, iter_skill_files("."))}
live  = {s: card_integrity.classify(p.read_text(encoding="utf-8", errors="ignore")) for s, p in cards.items()}
live  = {s: (v[0] if isinstance(v, tuple) else v) for s, v in live.items()}
print("stubs:", sum(v=="stub_prod_sync" for v in live.values()), "ok:", sum(v=="ok" for v in live.values()))
un = [s for s in live if s not in recs]
print("unadjudicated:", len(un), [ (s, live[s]) for s in un if live[s]!="stub_prod_sync" ])
print("cached-integrity drift:", sum(1 for s in recs if s in live and recs[s].get("card_integrity")!=live[s]))
print("ghost records:", [s for s in recs if s not in live])
PY
```

可见面（§5.2 后半）的复现——**注意属性用单引号匹配、字样用站点自己的措辞**：

```bash
.venv/bin/python - <<'PY'
import pathlib, re
d = pathlib.Path("playbook/skills")
node = re.compile(r"business/([A-Z]{2}-\d{2})\.html")
pages = list(d.glob("Skill-*.html"))
with_node = [p for p in pages if node.search(p.read_text(encoding="utf-8", errors="ignore"))]
print("pages:", len(pages), "| 含具体节点链接:", len(with_node),
      "| 含「未裁决」:", sum("未裁决" in p.read_text(encoding="utf-8", errors="ignore") for p in pages))
for n in ["Skill-Query-Intent-Classification-Routing", "Skill-3D-Bin-Packing-Optimization"]:
    h = (d / f"{n}.html").read_text(encoding="utf-8", errors="ignore")
    print(n, "| 节点芯片:", len(set(node.findall(h))), "| 占位语:", "正在补充业务节点映射锚点" in h)
bi = pathlib.Path("playbook/business/index.html").read_text(encoding="utf-8", errors="ignore")
print("business/index 待归属校准分区:", "待归属校准" in bi,
      "| 列出该卡:", "Skill-Query-Intent-Classification-Routing" in bi)
PY
```

实测输出：`pages: 1660 | 含具体节点链接: 1140 | 含「未裁决」: 0`；
未裁决卡 `节点芯片: 0 | 占位语: True`，已裁决卡 `节点芯片: 3 | 占位语: False`；
`待归属校准分区: True | 列出该卡: True`。线上 B 侧（`skill.sagegogo.com`）同三项判定一致。

