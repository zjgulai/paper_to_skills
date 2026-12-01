---
title: A-MEM — 动态结构化Agent记忆系统
doc_type: knowledge
module: 16-智能体工程
topic: a-mem-agentic-memory-system
status: stable
created: 2026-07-17
updated: 2026-10-05
owner: self
source: human+ai
roadmap_phase: phase3
---

# Skill-A-MEM-Agentic-Memory-System

> **依据**：本卡是工程规则（非论文萃取）。核心思想承接 A-MEM（Zettelkasten 式 Agentic Memory）的「记忆节点 + 显式链接 + 记忆演化」范式，但下列全部结论由本卡 ③ 的模拟器实测得出，未引用任何论文数值。
> **桥梁**: 16-智能体工程 ↔ CVS-03 Tool/MCP与API连接（能力供给件）| **类型**: 业务规则型（非论文萃取）
> **反直觉来源**：Zettelkasten 的直觉是「链接越多、记忆越可靠」，但在 Agent 记忆里度数与正确性无关——过时条目往往因为被反复引用而链接最多。③ 实测：过时枢纽度数 5、新鲜条目度数 2，只按链接数扩展把过时值 `S` 顶到第一位，带时效与冲突检查的扩展才召回新鲜值 `L`。另一处反直觉是「矛盾不该被覆盖」：同一事实两条异值时，正确动作是判 `CONFLICT` 并保留双来源，而不是让后写入者静默胜出。
> **③ 实测**：9 个记忆节点 / 13 条显式链接；`diaper_size` 候选度数 5 : 2，只按链接数扩展 top1 是过时值 `S`，时效检查后只留新鲜值 `L`；`formula_brand` 判 `CONFLICT`，值 `('HuggiesBrand', 'PampersBrand')`、来源 `('SUP-1', 'SUP-2')` 两条都在；`teething_gel` 因无来源判 `NO_PROVENANCE` 降级为线索；两遍运行结果逐字节一致，跨 `PYTHONHASHSEED=1/7/42` 输出相同。

## ① 算法原理

核心思想：Agent 自主管理一张结构化记忆网络，而不是把历史对话当作无差别文本塞进上下文。每条记忆是一个「节点」，节点由三部分构成——上下文（这条记忆在哪件事里产生、属于哪个对象）、关键词（可被检索的语义锚点）、显式链接（指向其他记忆节点）。Agent 写入新记忆时先遍历已有记忆寻找关联，建立链接；再让新节点参与「记忆演化」，回写并调整相关旧节点的上下文与标签。记忆因此不是一堆孤立条目，而是一个随任务推进而生长、可被遍历的网络，用来维持长期任务的一致性。

本卡把它落成三条可检验的工程规则，全部由 ③ 实测得出：

（1）**「连得多」不等于「记得对」**。链接数只是被引用次数，不等于时效与正确性。③ 中过时节点度数 5、新鲜节点度数 2：只按度数排序扩展，top1 就是过时值 `S`；加一道时效闸门（距上次更新超过 30 日即判过时）后，过时枢纽被过滤，召回的是新鲜值 `L`。所以扩展路径必须带「时效 + 来源」检查，不能只按链接数。

（2）**矛盾条目不静默覆盖**。同一事实出现两条不同值时，正确动作是判 `CONFLICT` 并把两条值与两条来源都保留下来（`('HuggiesBrand', 'PampersBrand')` / `('SUP-1', 'SUP-2')`），交给上层按用途裁决或向用户确认；若让后写入者直接覆盖，就会用一个来源不可核的新值抹掉可核的旧值。③ 断言冲突后两条原始节点仍在图中。

（3）**没有来源的记忆不许当事实使用**。③ 中 `teething_gel` 虽新鲜却无任何来源凭据，判定为 `NO_PROVENANCE`，只作为「线索」保留其节点 id，不进入可用事实集合。这条规则把「Agent 自己编出来的内容」与「有据可查的记忆」分开。

最后一条是确定性：所有排序都带稳定 tie-break（同度按节点 id 字典序），集合输出前先 `sorted()`，随机源固定为 `np.random.default_rng(42)`，且**不使用 `hash(str)`**——字符串 hash 逐进程加盐，会让「哪条记忆被召回」随进程漂移。③ 在 `PYTHONHASHSEED=1/7/42` 下输出逐字节相同。

## ② 母婴出海应用案例

**场景 A：跨境母婴客服 Agent 的跨会话记忆图谱**。母婴客服 Agent 一天接上千条工单，同一买家可能在数月后因同一 SKU 的同一问题再次进线。把「买家 + SKU + 根因 + 处理结论」写成记忆节点、用显式链接把「同一买家的历史」与「同一根因的其他工单」连起来，Agent 检索时既能看到本买家历史，也能顺着链接看到同类根因的处置。风险点正是本卡规则（1）：被引用最多的那条记忆可能是过时结论（例如某批次判定「奶嘴漏奶=装配问题」，后来查明是硅胶批次问题）——若只按链接数召回，Agent 会继续沿用被推翻的旧结论。数据要求：工单 ID、买家 ID、SKU、根因码、处理结论、结论生效日、结论来源（人工判定 / 质检报告）。本卡 ③ 同口径的观察是：过时结论的度数 5、新结论度数 2，不设时效闸门时召回的第一条就是旧结论。

**场景 B：投放与合规策略记忆**。运营在投放 / 商品资料 Agent 上长期交代「这个品牌在德国站不许用极限词」「这类玩具对 3 岁以下必须标注窒息风险」「去年爆款是这款恒温调奶器」。这些是跨会话长期约束，正适合用记忆节点承载。规则（2）在这里最关键：同一个「德国站某品牌极限词」事实，运营口述与法务清单可能给出不同值，必须判 `CONFLICT` 并保留双来源等人工裁决，绝不能静默采用后写入的一条；规则（3）则要求「Agent 从评论里猜出来的合规结论」不能因新鲜就顶替有正式来源的清单条目。数据要求：策略条目、适用范围（市场 / 类目）、生效时间、来源类型（运营口述 / 法务清单 / 官方公告）。

## ③ 代码模板

```python
# A-MEM 结构化记忆网络模拟器（业务规则型自建，非论文萃取）
# 只用标准库 + numpy；确定性：default_rng(42)、不使用 hash(str)、集合输出先排序
from dataclasses import dataclass

import numpy as np

NOW = 100              # 当前时刻（相对日）
FRESH_HORIZON = 30     # 距上次更新超过 30 日即判过时
TOP_K = 3


@dataclass(frozen=True)
class MemNode:
    nid: str
    fact: str
    value: str
    updated_at: int
    provenance: tuple = ()   # 来源凭据；空元组 = 无来源
    links: tuple = ()        # Zettelkasten 式显式链接，存 nid

    def is_fresh(self, now=NOW, horizon=FRESH_HORIZON):
        return (now - self.updated_at) <= horizon

    def has_provenance(self):
        return len(self.provenance) > 0


@dataclass(frozen=True)
class Resolution:
    fact: str
    status: str          # OK / CONFLICT / NO_PROVENANCE / STALE
    values: tuple
    sources: tuple
    node_ids: tuple


def build_graph():
    return [
        # 过时但「连得多」的枢纽：度数 5
        MemNode('N-size-old', 'diaper_size', 'S', 10, ('ORDER-1001',),
                ('N-size-new', 'N-x1', 'N-x2', 'N-x3', 'N-x4')),
        # 新鲜但「连得少」：度数 2
        MemNode('N-size-new', 'diaper_size', 'L', 90, ('ORDER-8801',),
                ('N-size-old', 'N-brand-a')),
        # 干扰节点：只为抬高枢纽的链接数
        MemNode('N-x1', 'noise', 'v1', 95, ('S-1',), ('N-size-old',)),
        MemNode('N-x2', 'noise', 'v2', 96, ('S-2',), ('N-size-old',)),
        MemNode('N-x3', 'noise', 'v3', 97, ('S-3',), ('N-size-old',)),
        MemNode('N-x4', 'noise', 'v4', 98, ('S-4',), ('N-size-old',)),
        # 同一事实两条不同值：冲突不得静默覆盖
        MemNode('N-brand-a', 'formula_brand', 'PampersBrand', 88, ('SUP-1',),
                ('N-size-new',)),
        MemNode('N-brand-b', 'formula_brand', 'HuggiesBrand', 91, ('SUP-2',), ()),
        # 无来源条目：不得当事实使用，只降级为线索
        MemNode('N-gel', 'teething_gel', 'lidocaine_2pct', 95, (), ('N-x1',)),
    ]


def degree_map(nodes):
    return {n.nid: len(n.links) for n in nodes}


def link_count_expand(nodes, fact, k=TOP_K):
    # 只按「连得多」排序：度数降序，同度按 nid 字典序（稳定，不依赖 hash）
    deg = degree_map(nodes)
    cand = [n for n in nodes if n.fact == fact]
    return sorted(cand, key=lambda n: (-deg[n.nid], n.nid))[:k]


def valid_expand(nodes, fact, now=NOW, horizon=FRESH_HORIZON):
    # 时效 + 来源检查（冲突在 resolve 里单列）
    cand = [n for n in nodes
            if n.fact == fact and n.is_fresh(now, horizon) and n.has_provenance()]
    return sorted(cand, key=lambda n: (-n.updated_at, n.nid))


def resolve(nodes, fact, now=NOW, horizon=FRESH_HORIZON):
    cand = [n for n in nodes if n.fact == fact]
    fresh = [n for n in cand if n.is_fresh(now, horizon)]
    usable = [n for n in fresh if n.has_provenance()]
    if not fresh:
        return Resolution(fact, 'STALE', (), (), ())
    if not usable:
        # 无来源：降级为线索，不作为事实使用
        return Resolution(fact, 'NO_PROVENANCE', (), (),
                          tuple(sorted(n.nid for n in fresh)))
    values = sorted({n.value for n in usable})
    sources = sorted({s for n in usable for s in n.provenance})
    node_ids = tuple(sorted(n.nid for n in usable))
    status = 'CONFLICT' if len(values) > 1 else 'OK'
    return Resolution(fact, status, tuple(values), tuple(sources), node_ids)


def run():
    nodes = build_graph()
    deg = degree_map(nodes)
    lc = link_count_expand(nodes, 'diaper_size')
    va = valid_expand(nodes, 'diaper_size')
    brand = resolve(nodes, 'formula_brand')
    gel = resolve(nodes, 'teething_gel')
    # 造 6 条干扰记忆的访问日，仅用于验证输出可复现
    rng = np.random.default_rng(42)
    visit_days = sorted(rng.integers(0, 120, size=6).tolist())
    return nodes, deg, lc, va, brand, gel, visit_days


nodes, deg, lc, va, brand, gel, visit_days = run()

# 断言 1：夹具本身有效——过时条目的链接数确实高于新鲜条目
assert deg['N-size-old'] > deg['N-size-new'], '夹具无效：过时条目并非更「连得多」'
assert not next(n for n in nodes if n.nid == 'N-size-old').is_fresh(), '枢纽不应被判为新鲜'

# 断言 2：只按链接数扩展会把过时值顶到第一位；带时效与来源检查的不会
assert lc[0].nid == 'N-size-old' and lc[0].value == 'S', '只按链接数扩展应召回过时值 S'
assert va[0].nid == 'N-size-new' and va[0].value == 'L', '时效检查应召回新鲜值 L'
assert 'S' not in [n.value for n in va], '时效检查不得召回过时值 S'

# 断言 3：同一事实两条不同值判 CONFLICT，两条来源都保留，不得静默覆盖
assert brand.status == 'CONFLICT', '同事实异值未判 CONFLICT'
assert brand.values == ('HuggiesBrand', 'PampersBrand'), '冲突值未完整保留'
assert set(brand.sources) == {'SUP-1', 'SUP-2'}, '冲突来源未完整保留'
assert len([n for n in nodes if n.fact == 'formula_brand']) == 2, '冲突条目被静默覆盖'

# 断言 4：无来源条目不得当事实使用，降级为线索
assert gel.status == 'NO_PROVENANCE', '无来源条目未判 NO_PROVENANCE'
assert gel.values == () and gel.sources == (), '无来源条目被当成了事实'
assert gel.node_ids == ('N-gel',), '无来源条目应作为线索保留其 id'

# 断言 5：确定性——两遍结果一致，随机源固定为 default_rng(42)
assert run()[4:] == (brand, gel, visit_days), '两遍运行结果不一致'

print('记忆图节点数：%d | 显式链接总数：%d' % (len(nodes), sum(deg.values())))
print('diaper_size 候选度数：', {n.nid: deg[n.nid] for n in nodes if n.fact == 'diaper_size'})
print('只按链接数扩展 →', [(n.nid, n.value) for n in lc], '（top1 是过时值 S）')
print('带时效与来源检查 →', [(n.nid, n.value) for n in va], '（top1 是新鲜值 L）')
print('formula_brand 判定：', brand.status, '值', brand.values, '来源', brand.sources)
print('teething_gel 判定：', gel.status, '（降级为线索，不作事实）')
print('干扰记忆访问日（default_rng(42) 且排序）：', visit_days)
print('[✓] Skill-A-MEM-Agentic-Memory-System 测试通过')
```

## ④ 技能关联

- 可组合：[[Skill-Agentic-Memory-Management]]、[[Skill-Long-Term-Preference-Memory]]、[[Skill-MemoryOS-Agent-Memory-Management]]、[[Skill-ReAct-Reasoning-Acting]]
- 延伸：[[Skill-Context-Compression]]（记忆节点在进入上下文前先压缩，与本卡的网络结构互补）、[[Skill-Agent-Memory-KV-Store]]（把记忆节点落到可持久化的 KV 存储层）

## ⑤ 商业价值评估

- ROI 算式：以客服场景估算，错误沿用旧结论导致的重复沟通为单次工单成本的 1.6 倍。设月工单 5,000 条、需跨会话翻历史的占 12%（=600 条），旧结论误用率 15% → 误用工单 90 条；每条多花 1.6 倍成本、单次成本 12 元，则月损失 90 × 12 × 0.6 ≈ 648 元，年化约 0.78 万元；叠加上报口径抽查省下的人工（按本卡规则（2）把 `CONFLICT` 直接抛给人工，替代全量复核）预估年省 1.2–2.4 万元。算式口径：工单成本 12 元/次与占比 12% / 误用率 15% 均为假设值，非实测。
- 口径：本卡 ③ 只量「召回是否正确」（过时值被过滤、冲突双留、无来源降级），**不量 token 节省与线上命中率**；上表数字是假设驱动的估算，不与 ③ 数字同源。
- 未验证项：① 真实 Agent 的记忆图中「过时条目度数更高」的比例未知，需用线上记忆库统计；② `FRESH_HORIZON=30` 是手工先验，不同类目 / 市场的最优窗口未扫；③ `CONFLICT` 后的裁决流程（人工还是规则）未定，冲突率也未实测；④ 记忆演化的回写策略（更新旧节点上下文 / 标签）未在本卡实现，本卡只覆盖读取侧的时效、冲突与来源三闸。
- 实施难度：⭐⭐⭐（结构清晰，难点在来源凭据的采集与冲突裁决流程的落地）
- 优先级：⭐⭐⭐
- 评估依据：本卡为业务规则型，全部数字来自 ③ 的模拟器实测（9 节点 13 链接、度数 5 : 2、过时值 `S` 被链接数法召回、冲突双值与双来源保留、无来源降级、跨 `PYTHONHASHSEED` 确定性），无论文数值。
