---
title: MemoryOS 三级记忆管理 — 容量为 0 必须报错，而不是静默遗忘全部
doc_type: knowledge
module: 16-智能体工程
topic: memoryos-agent-memory-management
status: stable
created: 2026-07-17
updated: 2026-10-04
owner: self
source: human+ai
roadmap_phase: phase3
---

# Skill Card: MemoryOS 三级记忆管理 — 容量为 0 必须报错，而不是静默遗忘全部

> **依据**：本卡是工程规则（非论文萃取）。依据来自操作系统内存分层（L1/L2/L3 缓存、虚拟内存、LRU 淘汰）到 LLM Agent 记忆系统的映射；下列全部结论由 ③ 的模拟器实测得出，没有引用论文数值。
> **桥梁**: 16-智能体工程 ↔ CVS-03 Tool/MCP与API连接（能力供给件）| **类型**: 业务规则型（非论文萃取）
> **反直觉来源**：分层记忆的收益常被写成「命中率提升」，但把三层合并成 0.875 这一个数字恰恰掩盖了真相——L1 命中只花 1 tick 而 L3 命中花 30 tick，代价差 30 倍，代价必须按层计；另一个反直觉处是「容量填 0」：把「不限容量」与「容量为零」混为一谈的实现，上线后表现为 Agent 全失忆却没有任何告警，所以容量非法必须 fail-fast。
> **③ 实测**：容量 4 的 L3 写入 6 条记忆后淘汰 M4(0.1) 与 M2(0.2)（正是分数最低两条）；8 次访问分层命中 L1=2 / L2=1 / L3=4 / 未命中=1；分层延迟恒等式 127 = 2×1 + 1×5 + 4×30 成立；容量 0 与 −1 均抛 CapacityError；两遍运行轨迹逐字节一致，跨 `PYTHONHASHSEED` 输出相同。

## ① 算法原理

核心思想：把操作系统的内存分层范式搬到 LLM Agent 的记忆系统上——L1 工作记忆（当前轮上下文）、L2 会话记忆（本次会话历史）、L3 长期记忆（跨会话沉淀）。每个条目按
`score(m) = α·recency(m) + β·frequency(m) + γ·importance(m)`
定分：recency 取 `DECAY^(now − last_access)`（本卡 DECAY=0.9），frequency 取 `min(freq,10)/10` 归一，importance 由业务侧显式给分；权重 α/β/γ = 0.5/0.3/0.2。容量满时淘汰分数最低者，把「谁该被忘掉」从粗糙的 FIFO 换成可解释的加权排序。

三条工程规则才是本卡真正的交付物，全部由 ③ 实测得出：

（1）**淘汰必须可验证「淘汰的就是最低分」**。容量 4 的 L3 依次写入重要性 0.9 / 0.2 / 0.5 / 0.1 / 0.7 / 0.4 六条记忆，实测淘汰 M4(0.1) 与 M2(0.2)——正是把六条按 `(score, key)` 升序排列后的前两名；且每条被淘汰者的分数都不高于任何被保留者。同时注意淘汰是**降级而非删除**：L1 溢出降到 L2、L2 溢出降到 L3，只有 L3 溢出才是真遗忘，所以低分条目只是被推到更贵的一层，没有凭空消失。

（2）**容量为 0 或负必须 fail-fast 报错，而不是静默丢弃全部**。这是最容易写错的一处：把「不限容量」与「容量为零」混为一谈的实现，在生产里的症状是「记忆功能上线后 Agent 全失忆，但监控无任何告警」。实测传入 0 与 −1 均抛 CapacityError。

（3）**命中统计必须分层，不许合并成一个数**。8 次访问实测 L1 命中 2、L2 命中 1、L3 命中 4、未命中 1，分层命中率 0.25 / 0.125 / 0.5；若合并成 0.875，就恰好掩盖了「一半以上访问仍在最贵的 L3」这个事实。分层延迟恒等式 `127 = 2×1 + 1×5 + 4×30` 成立——L1 命中只花 1 tick、L3 命中花 30 tick，只按总命中数算平均代价根本凑不出这个式子，这也是「按层计价」必须落到实现里的原因。

最后一条是确定性：同分淘汰走稳定 tie-break（同分时淘汰 key 字典序较小者，实测保留 Y、淘汰 X），完整场景跑两遍轨迹逐字节相同，并在 `PYTHONHASHSEED=1` 与 `7` 下输出一致——本卡不使用 `hash(str)`，因为字符串 hash 逐进程加盐，会让「淘汰谁」随进程漂移。

## ② 母婴出海应用案例

**场景 A：客诉与售后 Agent 的跨会话记忆**。母婴跨境客服 Agent 一天要接上千条「奶瓶漏奶」「推车异响」类工单，同一个买家可能在 30 天后因同一 SKU 的同一问题再次进线。把所有历史工单无差别塞进上下文既贵又会让模型抓错重点。按本卡规则，把「买家 + SKU + 问题根因 + 处理结论」写成记忆条目，importance 由「是否涉及安全 / 召回 / 退货运费争议」给分；会话内被反复引用的结论自然升到 L1，只有真正沉淀过的结论留在 L3。数据要求：工单 ID、买家 ID、SKU、根因码、处理结论、时间戳。与本卡 ③ 同口径的观察是：8 次访问里 L1+L2 只承接了 3 次（37.5%），若没有任何分层，这 3 次会全部落到最贵的 L3。

**场景 B：投放 / 选品 Agent 的策略偏好记忆**。运营在投放 Agent 上反复交代「这个品牌在德国站不许用极限词」「这类玩具对 3 岁以下必须标注窒息风险」「去年的爆款是这款恒温调奶器」。这些是跨会话的长期约束，属于 L3；而「本次会话在调哪个广告组」属于 L1。importance 按「合规红线 > 品牌策略 > 历史爆款 > 单次任务上下文」排序，容量满时被淘汰的会是单次任务上下文而不是合规红线——本卡 ③ 中重要性 0.1 与 0.2 的两条正是被 L3 淘汰的两条，量的就是这个排序。数据要求：策略条目、适用范围（市场 / 类目）、生效时间、被引用次数。

## ③ 代码模板

```python
# MemoryOS 三级记忆管理模拟器（业务规则型自建，非论文萃取）
from dataclasses import dataclass

ALPHA, BETA, GAMMA = 0.5, 0.3, 0.2       # recency / frequency / importance 权重
DECAY = 0.9                             # recency 每 tick 衰减
LATENCY = {'L1': 1, 'L2': 5, 'L3': 30}   # 命中代价（相对 tick），L1 与 L3 差 30 倍
TIERS = ('L1', 'L2', 'L3')
LOWER = {'L1': 'L2', 'L2': 'L3', 'L3': None}


class CapacityError(ValueError):
    # 容量为 0 或负必须显式报错，禁止静默丢弃全部记忆
    pass


@dataclass
class Item:
    key: str
    importance: float
    content: str = ''
    freq: int = 1
    last_access_tick: int = 0
    tier: str = 'L3'

    def score(self, now):
        recency = DECAY ** max(0, now - self.last_access_tick)
        freq_norm = min(self.freq, 10) / 10.0
        return ALPHA * recency + BETA * freq_norm + GAMMA * self.importance


class MemoryOS:
    def __init__(self, c1, c2, c3):
        caps = {'L1': c1, 'L2': c2, 'L3': c3}
        for t in TIERS:
            if caps[t] <= 0:
                raise CapacityError(
                    '容量 %s=%d 非法：0 或负会让全部记忆被静默丢弃，必须显式报错' % (t, caps[t])
                )
        self.caps = caps
        self.store = {t: {} for t in TIERS}
        self.hits = {t: 0 for t in TIERS}
        self.misses = 0
        self.latency_ticks = 0
        self.evictions = []      # (tier, key, score, now)

    def _place(self, tier, item, now):
        bucket = self.store[tier]
        bucket[item.key] = item
        item.tier = tier
        if len(bucket) <= self.caps[tier]:
            return
        # 容量溢出：现有条目与新条目同场竞争，淘汰分数最低者；
        # 同分时淘汰 key 字典序较小者（稳定 tie-break，不依赖 hash）
        victim_key = min(bucket, key=lambda k: (bucket[k].score(now), k))
        victim = bucket.pop(victim_key)
        self.evictions.append((tier, victim_key, victim.score(now), now))
        nxt = LOWER[tier]
        if nxt is not None:
            self._place(nxt, victim, now)   # 降级而非删除；只有 L3 溢出才是真遗忘

    def add(self, item, now):
        item.tier = 'L3'
        self._place('L3', item, now)

    def access(self, key, now):
        for tier in TIERS:
            bucket = self.store[tier]
            if key in bucket:
                item = bucket.pop(key)
                item.freq += 1
                item.last_access_tick = now
                self.hits[tier] += 1
                self.latency_ticks += LATENCY[tier]
                self._place('L1', item, now)   # 命中即升迁到 L1
                return tier
        self.misses += 1
        return 'MISS'

    def total_accesses(self):
        return sum(self.hits.values()) + self.misses

    def hit_rate(self):
        tot = self.total_accesses()
        return {t: (self.hits[t] / tot if tot else 0.0) for t in TIERS}


def run_scenario():
    # 跑一遍完整场景，返回可逐字节比对的轨迹
    traj = []
    os_ = MemoryOS(2, 3, 4)
    specs = [('M1', 0.9), ('M2', 0.2), ('M3', 0.5),
             ('M4', 0.1), ('M5', 0.7), ('M6', 0.4)]
    for k, imp in specs:
        os_.add(Item(k, imp, content='SKU 记忆 ' + k), now=0)

    fill_evictions = [k for (_, k, _, _) in os_.evictions]
    traj.append(('L3_after_fill', sorted(os_.store['L3'])))
    traj.append(('fill_evictions', fill_evictions))

    # 断言 1：被淘汰的两条必须正是独立复算出分数最低的两条
    ranked = sorted((Item(k, imp) for k, imp in specs),
                    key=lambda it: (it.score(0), it.key))
    assert fill_evictions == [it.key for it in ranked[:2]], '淘汰者不是分数最低者'
    assert all(t == 'L3' for (t, _, _, _) in os_.evictions), '填充期只应发生 L3 淘汰'
    assert len(fill_evictions) == 2, '容量 4 收 6 条应恰好淘汰 2 条'

    # 断言 2：每条被淘汰者的分数确实不高于任何被保留者
    kept = [Item(k, imp) for k, imp in specs if k in os_.store['L3']]
    for (_, vk, vscore, _) in os_.evictions:
        assert all(vscore <= it.score(0) for it in kept), '淘汰分数高于保留者'

    # 分层命中：同一批记忆依次访问，L1/L2/L3 各自计数
    order = ['M5', 'M5', 'M1', 'M1', 'M3', 'M6', 'M5', 'M9']
    for step, key in enumerate(order, start=1):
        tier = os_.access(key, now=step)
        traj.append(('access', key, tier))

    # 断言 3：命中统计必须分层，不许合并成一个数
    assert set(os_.hit_rate()) == {'L1', 'L2', 'L3'}, '命中率丢失分层'
    assert os_.hits['L1'] > 0 and os_.hits['L3'] > 0, '分层命中出现空层，阶梯未被真实使用'
    assert os_.hits['L1'] + os_.hits['L2'] + os_.hits['L3'] + os_.misses == len(order)
    for t in TIERS:
        assert os_.hit_rate()[t] == os_.hits[t] / len(order), '分层命中率口径不独立'

    # 断言 4：延迟按层计价，总额恒等于各层命中数 × 该层代价（合并成单层就凑不出）
    assert os_.latency_ticks == sum(os_.hits[t] * LATENCY[t] for t in TIERS), '延迟未按层计价'
    assert LATENCY['L1'] < LATENCY['L3'], 'L1 命中不应比 L3 更贵'

    traj.append(('hits', tuple(os_.hits[t] for t in TIERS)))
    traj.append(('misses', os_.misses))
    traj.append(('latency', os_.latency_ticks))

    # 断言 5：容量 0 / 负必须报错，而不是静默丢弃全部
    for bad in (0, -1):
        try:
            MemoryOS(bad, 3, 4)
            raise AssertionError('容量 %d 未报错' % bad)
        except CapacityError:
            traj.append(('capacity_rejected', bad))
    return traj


def tie_break_case():
    # 完全同分时的淘汰必须确定：同分淘汰 key 字典序较小者
    os_ = MemoryOS(1, 1, 1)
    os_.add(Item('X', 0.5), now=0)
    os_.add(Item('Y', 0.5), now=0)
    return sorted(os_.store['L3'])


# ---- 场景执行 ----
trace_a = run_scenario()
trace_b = run_scenario()
assert trace_a == trace_b, '同分淘汰不稳定：两次运行轨迹不一致'

tie_a = tie_break_case()
tie_b = tie_break_case()
assert tie_a == tie_b == ['Y'], '同分淘汰未按稳定 tie-break 收敛'

hits = dict(zip(TIERS, trace_a[10][1]))
misses = trace_a[11][1]
latency = trace_a[12][1]
total = sum(hits.values()) + misses
print('填充后 L3 保留：', trace_a[0][1])
print('被淘汰（L3 溢出）：', trace_a[1][1], '→ 正是分数最低两条')
print('访问轨迹：', [(k, t) for (_, k, t) in trace_a[2:10]])
print('分层命中 L1=%d L2=%d L3=%d 未命中=%d（分母 %d）'
      % (hits['L1'], hits['L2'], hits['L3'], misses, total))
print('分层命中率：', {t: round(hits[t] / total, 4) for t in TIERS})
print('分层延迟合计：%d tick（= %s）'
      % (latency, ' + '.join('%d×%d' % (hits[t], LATENCY[t]) for t in TIERS)))
print('同分淘汰保留：', tie_a)
print('容量 0/-1 均被拒绝：', [e[-1] for e in trace_a if e[0] == 'capacity_rejected'])
print('[✓] Skill-MemoryOS-Agent-Memory-Management 测试通过')
```

## ④ 技能关联

- 可组合：[[Skill-A-MEM-Agentic-Memory-System]]、[[Skill-AgeMem-Unified-Agent-Memory]]、[[Skill-Context-Compression]]、[[Skill-LLMLingua-Context-Compression]]
- 延伸：[[Skill-Agent-Memory-KV-Store]]（把本卡的分层策略落到可持久化的 KV 存储层）、[[Skill-EvoSC-Self-Consolidation]]（长期记忆的自我固化，与本卡 L3 淘汰互补）

## ⑤ 商业价值评估

- ROI 算式：分层延迟 = Σ(hits_t × LATENCY_t)。本卡 ③ 实测 8 次访问共 127 tick；若完全不分层（8 次全部落 L3）则 8 × 30 = 240 tick。相对节省 = (240 − 127) / 240 = 47.1%；其中 L1 承接的 2 次只花 2 tick，同样 2 次若落 L3 要花 60 tick。
- 口径：tick 是本卡自定义的相对代价单位（L1=1 / L2=5 / L3=30），**不是真实毫秒**；「8 次访问 / 会话」取自 ③ 的合成访问序，不是线上实测分布；节省率按同一份访问序做前后对比得出，未跨场景外推。
- 未验证项：① 真实 LLM Agent 的层间命中率分布未知，需用线上会话日志替换合成访问序后重算；② importance 由业务侧人工给分这一环没有自动打分器，打分稳定性未验证；③ 降级（而非删除）会让低分条目长期占用 L3 空间，长期记忆的最终容量压力未做长序列测试；④ recency / frequency / importance 三个权重（0.5 / 0.3 / 0.2）是手工设定的先验，未做权重敏感性扫描。
- 实施难度：⭐⭐⭐（结构本身简单，难点在 importance 口径的统一与真实访问序的采集）
- 优先级：⭐⭐⭐
- 评估依据：本卡为业务规则型，全部数字来自 ③ 的模拟器实测（填充淘汰 2 条、分层命中 2 / 1 / 4、延迟恒等式 127、容量 0 与 −1 报错、跨 PYTHONHASHSEED 确定性），无论文数值。
