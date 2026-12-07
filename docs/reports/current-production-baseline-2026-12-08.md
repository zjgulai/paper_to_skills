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
| `provenance` | commit `47dcd19b` / branch `main` / dirty `false` | **同左** | **无 provenance 字段** |

要点：

- **sagegogo 就是 `main` 的那次构建**（五个字段全等，含 `provenance` 块）。所以「HEAD 落后生产」
  这个前提**不成立**；真正落后的是 lute。
- **lute 的 `build-report.json` 里没有 `provenance`**——它是 `47dcd19` 之前的生成器产物，
  因此**无法从站点自身判断它是哪个 commit 构建的**。跨链路核对时不能假设两边都有该字段。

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
- 本地工作分支 `fix/merge-readiness` 领先 `main` **3 个提交，均未推送**：
  - `bb04e51` fix(ci) — 契约测试前先构建站点 + 论文文本夹具纳入版本控制
  - `f2cc9c7` fix(sync) — 恢复同步前的审核失败关闭门
  - `a770cf8` fix(release) — 发布改为流式远端脚本 + 不可变标签回滚点 + 显式写生产门禁
- origin 实际有 **4 个 head**：`main`、`gh-pages`、`feat/voc-deep-analysis-mvp`、
  `legacy/main-20260715`。**本地 `git branch -r` 只列得出 `origin/main`**（从未 fetch 过其余），
  所以「某分支不存在」的结论必须由 `git ls-remote` 得出，不能由本地视图得出。
  本轮计划**不整体合并** `gh-pages`、`legacy/main-20260715`、`backup/local-governance-2026-12-01`。
- 知识库在仓库里：`paper2skills-vault/` 下 1,660 张卡**全部被 git 跟踪**，
  未跟踪未忽略 = 0，被忽略 = 0（`.gitignore:34` 只排除 `paper2skills-vault/papers/`）。

---

## 7. 本次被推翻的读数（我自己造成的，留作取证纪律）

四条都属同一类病：**尺子的判据和被测对象的真实规则不一致**，而不是数据有问题。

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

---

## 8. 未做 / 需单独授权

- **未推送、未开 PR、未合并、未部署**——本轮全部改动只落在这台机器的本地提交里。
- 未启用 `main` 分支保护（等 CI 转绿）。
- 未修 §5.1 的头部汇总字段（属 `apply_adjudication.py` 写入逻辑，改动影响后续每次落盘），
  未裁决 §5.2 那张卡（业务归属是人的裁定，不由脚本代劳）。
- 未改动 AGENTS.md 的数字（其 Current State 由 `build_taxonomy_baseline.py` 生成，
  手改即失效）；**建议**在 AGENTS.md 顶部加一行指向本文档的日期化纠正，待裁定。
- 未探测 `POST /api/agent`，因此不对其行为作任何断言。
- 泄露的 DeepSeek 密钥（前缀已在 `docs/reports/architecture-governance-2026-12-01.md:47-48`
  登记，此处不复述）轮换仍是人工 TODO；
  根目录 `key_20261027.pem` 未读取、未打印、未提交（`.gitignore:5` 已排除 `*.pem`）。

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

