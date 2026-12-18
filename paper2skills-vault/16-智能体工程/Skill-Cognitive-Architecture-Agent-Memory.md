---
title: "Skill: 认知架构智能体记忆系统"
doc_type: knowledge
module: 16-智能体工程
topic: cognitive-architecture-agent-memory
status: stable
created: 2026-07-17
updated: 2026-12-19
owner: self
source: prod-sync
roadmap_phase: phase1  # 2026-07/08/11 老卡无同族先例，按最保守 phase1 登记（R43）
---

# Skill-Cognitive-Architecture-Agent-Memory

> **桥梁**: 16-智能体工程 ↔ CVS-03 Tool/MCP 与 API 连接（能力供给件）| **类型**: 工程规则型（非论文萃取，③ 自建模拟器实测）
> **反直觉来源**：记忆系统的污染与失忆都归因到「巩固门槛调得太松」，但 ③ 实测门槛从 1 提到 3，
> 噪声固化条数纹丝不动（都是 **17 条**）——真正守住语义层的是检索的**相关性地板**：
> 地板关掉时一次检索取回 **18 条 / 117 token**，其中 **17 条与查询零 token 重合**；
> 地板打开后同一查询只取回 **1 条 / 5 token**，零重合 **0 条**、固化噪声 **0 条**。
> 第二条更贵：把 importance 写进驱逐分数**仍然保不住合规红线**（一个月稳态流量下 **0/3** 存活），
> 只有硬 pin 才留得住 **3/3**。

---

## ① 算法原理

认知架构给 Agent 的记忆分三层，各层职责与代价不同：**工作记忆**（当前轮上下文，按 token 预算硬约束）、
**情景记忆**（一条 = 一次事件，带访问时刻序列与查询上下文集合）、**语义记忆**（去情景化的稳定结论：根因规则、
合规红线、买家长期偏好）。四条机制把三层串起来：

**（1）编码去重**：写入前先与情景层做 Jaccard 比对（阈值 0.80），同一根因的重复上报只加一次访问计数，
不新增条目。③ 的 76 次写入被合并掉 **12 次**（**15.8%**），语义是「同一件事说了三遍，记忆只该有一条」。

**（2）激活检索**：`A(m) = ln(Σ(now − t_i + 1)^−0.5) + 0.6·|query ∩ m|/|query| + 0.4·importance(m)`，
即基础水平分数（时间衰减的访问史）+ 查询 token 扩散 + 重要性偏置；语义层再给 +1.0 优先级（同内容更短更便宜）。
关键在**相关性地板**：与查询零 token 重合的条目不得进候选。③ 实测关掉地板后，预算把库存倒进 prompt——
117 token 里 **17/18 条与查询无关**，而这些被顺带刷高访问数的条目下一轮巩固就升成了语义记忆（**17 条噪声固化**），
形成「越被误取越容易被再取」的马太效应；把巩固门槛从 1 提到 3 完全拦不住，因为门槛管频次、地板管相关性。

**（3）巩固**：访问 ≥ 3 次**且跨 ≥ 2 个不同查询上下文**的情景条目升级为语义条目（③ 里 6 类高频根因全部升级，
一次性工单 **0** 条进入语义层）。双条件是必要的：只看频次会把同一句话在三份日报里复制粘贴当成稳定知识。

**（4）驱逐**：情景层超容量（60 条）时淘汰最弱条目。③ 在一个月稳态流量（追写 100 条临时会话、**79** 次驱逐）下对比三种策略：
LRU 存活合规红线 **0/3**；把 importance 计入分数后仍 **0/3**（低频红线的 base_level 衰减快，权重救不回来）；
只有 **importance ≥ 0.9 的条目硬 pin 不参与驱逐**才做到 **3/3**。所以红线治理必须是「不可驱逐」的权限设计，
不能靠给它在打分公式里加一项。

---

## ② 母婴出海应用案例

**场景 A：Amazon 客服 / 退货根因 Agent 的跨会话检索（相关性地板）**

- **业务痛点**：客服 Agent 接 Amazon 买家消息与 FBA 退货报告（SP-API `fbaInbound` /
  `finances` + 工单流），历史工单全部进候选后，一次首响要塞 117 token 的记忆、其中 **17 条与当前工单零重合**，
  模型抓错根因（把「螺纹松动漏奶」答成「运输破损」），且每单多付一倍上下文费
- **数据要求**：工单 ID、SKU、买家消息文本、根因码、处置结论、时间戳；条目 importance 由「是否涉安全 / 召回」给定
- **决策动作**：检索加相关性地板（零 token 重合不进候选）+ 巩固双条件；
  首响只注入 ③ 口径的 **1 条 / 5 token** 高相关记忆，其余留「可展开」引用而不进 prompt
- **量化产出**：按 ③ 账单，200 次检索/天从 **23,400 → 1,088 token**，日均省 **22,312 token**、
  **365** 天省 **814 万 token（95.4%）**；根因误判的返工按每次 8 分钟人力计，工单量越大收益越靠前一项
- **三轨验证**：成本轨——省下的是纯 token，不新增任何服务；合规轨——记忆条目含买家 ID，
  需按 DSAR 可删（③ 的条目以 key 索引，删除是 O(1)）；风险轨——地板过严会让「换了说法的同一根因」召不回，
  ③ 用 token 重合做地板，真实系统需上语义相似度替代词面重合后再校准阈值

**场景 B：独立站 + TikTok Shop 复购顾问 Agent 的合规红线记忆（硬 pin）**

- **业务痛点**：同一个 Agent 既做尺码推荐又背合规约束（德国站禁用极限词、3 岁以下玩具窒息风险强制标注、
  召回 SKU 立即下架）。这些约束一个月只在少数会话里被引用，按 ③ 实测在 LRU 下 **3 条全部被挤掉**，
  之后会话继续生成「best 恒温壶」类文案，风险直接落在 listing 与广告语上
- **数据要求**：约束条目（适用范围＝市场 × 类目）、生效时间、来源（法务/平台政策），importance 固定 1.0
- **决策动作**：importance ≥ 0.9 的条目进入 pin 层（不参与驱逐），且话术生成前强制注入 pin 层而非依赖检索命中
- **量化产出**：③ 同流量下红线存活 **0/3 → 3/3**；pin 层只占语义层 3/24 条，容量代价可忽略

---

## ③ 代码模板

```python
"""认知架构智能体记忆模拟器（业务规则型自建，仅标准库，非论文萃取）。

三类存储（工作/情景/语义）+ 四条机制（编码去重、激活检索、巩固、驱逐）。
实测结论：守住语义层不被污染的是检索的相关性地板，不是巩固门槛；LRU 驱逐会挤掉合规红线。
"""
import math
import random

DECAY = 0.5                 # base_level 时间衰减指数
W_SPREAD = 0.6              # 查询 token 扩散权重
W_IMPORT = 0.4              # 重要性权重（合规红线靠它活下来）
SEM_BONUS = 1.0             # 语义层命中优先（同样的内容更短、更便宜）
EP_CAP, SEM_CAP = 60, 24    # 情景层 / 语义层条目上限
WORK_TOKENS = 120           # 工作记忆 token 预算（装得下才算取回）
DEDUP_JACCARD = 0.80        # 编码去重阈值
DAY_QUERIES = 200             # 账单口径：单 Agent 每天检索次数
PIN_IMPORTANCE = 0.9          # 硬保护线：importance ≥ 该值的条目不参与驱逐


def tokenize(text):
    return sorted(set(t for t in text.lower().replace('，', ' ').replace('。', ' ').split() if t))


def jaccard(a, b):
    union = len(set(a) | set(b))
    return len(set(a) & set(b)) / union if union else 0.0


class Entry:
    def __init__(self, key, tokens, importance, first_tick):
        self.key = key
        self.tokens = tokens
        self.importance = importance
        self.first_tick = first_tick
        self.access_ticks = [first_tick]
        self.contexts = set()

    def touch(self, tick):
        self.access_ticks.append(tick)

    def base_level(self, now):
        """ACT-R 风格基础水平分数 ln(Σ(now − t_i + 1)^-d)：访问越近越密越高。"""
        s = sum((now - t + 1) ** (-DECAY) for t in self.access_ticks)
        return math.log(s) if s > 0 else -99.0

    def activation(self, query_tokens, now):
        spread = W_SPREAD * len(set(query_tokens) & set(self.tokens)) / max(1, len(query_tokens))
        return self.base_level(now) + spread + W_IMPORT * self.importance


class CognitiveMemory:
    def __init__(self, consolidate_min=3, eviction='activation', floor=True):
        self.episodic, self.semantic, self.working = {}, {}, []
        self.consolidate_min, self.eviction, self.floor = consolidate_min, eviction, floor
        self.dedup_hits, self.evicted = 0, []

    def encode(self, key, text, importance, tick):
        """写入先过相似合并：同一根因重复上报只加一次访问计数，不再占一条新条目。"""
        toks = tokenize(text)
        for ek in sorted(self.episodic):
            if jaccard(toks, self.episodic[ek].tokens) >= DEDUP_JACCARD:
                self.episodic[ek].touch(tick)
                self.dedup_hits += 1
                return self.episodic[ek].key
        self.episodic[key] = Entry(key, toks, importance, tick)
        if len(self.episodic) > EP_CAP:
            self._evict('episodic', tick)
        return key

    def retrieve(self, query, budget, tick):
        """跨三层按激活值排序，装进 token 预算为止；取回的条目记一次访问并登记查询上下文。

        floor=True 时与查询零 token 重合的条目不进候选。关掉它，检索就退化成
        「按预算把库存倒进 prompt」：无关条目被顺带刷高访问数，下一轮巩固把它们当高频记忆。
        """
        qt = tokenize(query)
        qs = set(qt)
        pool = [(e.activation(qt, tick) + (SEM_BONUS if tier == 'semantic' else 0.0), tier, k, e)
                for tier, store in (('episodic', self.episodic), ('semantic', self.semantic))
                for k, e in sorted(store.items()) if not self.floor or qs & set(e.tokens)]
        pool.sort(key=lambda t: (-t[0], t[2]))
        used, picked, by_tier, zero = 0, [], {'episodic': 0, 'semantic': 0}, 0
        for act, tier, k, e in pool:
            if used + len(e.tokens) > budget:
                continue
            used += len(e.tokens)
            e.touch(tick)
            e.contexts.add(' '.join(qt))
            picked.append((tier, k, round(act, 4)))
            by_tier[tier] += 1
            zero += 0 if qs & set(e.tokens) else 1
        self.working = picked[:8]
        return picked, used, by_tier, zero

    def consolidate(self, now):
        """巩固：访问 ≥consolidate_min 次且跨 ≥2 个查询上下文的情景条目升级为语义条目。"""
        promoted = [k for k in sorted(self.episodic)
                    if len(self.episodic[k].access_ticks) >= self.consolidate_min
                    and len(self.episodic[k].contexts) >= 2]
        for k in promoted:
            self.semantic[k] = self.episodic.pop(k)
        while len(self.semantic) > SEM_CAP:
            worst = min(sorted(self.semantic), key=lambda kk: (self.semantic[kk].base_level(now), kk))
            self.evicted.append(('semantic', worst))
            del self.semantic[worst]
        return promoted

    def _evict(self, tier, now):
        store = self.episodic if tier == 'episodic' else self.semantic
        keys = sorted(store)
        if self.eviction == 'protected':
            # pin 层不参与驱逐；shortcut: 整层都被 pin 时退回按分数驱逐，生产应在 pin 占比过半时报容量告警
            keys = [k for k in keys if store[k].importance < PIN_IMPORTANCE] or keys
        if self.eviction == 'lru':
            victim = min(keys, key=lambda k: (store[k].access_ticks[-1], k))
        else:
            # 加权激活驱逐：importance 进分数，但没有硬保护
            victim = min(keys, key=lambda k: (store[k].activation(store[k].tokens, now), k))
        self.evicted.append((tier, victim))
        del store[victim]
        return victim


QUERY = '奶瓶 漏奶 手柄 螺纹'


def build_store(consolidate_min, eviction, floor, xsurf=25, seed=42):
    """可复现客服记忆流：30 条一次性工单 + 6 类高频根因（各 3 上下文）+ 3 条合规红线 + 25 条临时会话。"""
    rng = random.Random(seed)
    mem = CognitiveMemory(consolidate_min=consolidate_min, eviction=eviction, floor=floor)
    root_causes = ['奶瓶 漏奶 手柄 螺纹 松动', '奶粉 勺 缺失 批次 包装', '推车 刹车 卡滞 折叠 关节',
                   '吸奶器 吸力 衰减 膜片 老化', '恒温壶 温度 漂移 探头 校准', '座椅 面料 起球 洗涤 起静电']
    oneoff = ['物流 延迟 台风 影响 清关', '发票 抬头 拼写 错误', '尺码 咨询 六月 宝宝 身高',
              '退货 地址 咨询 海外仓', '客服 态度 表扬 感谢 客户']
    redlines = ['德国 站 禁用 极限词 广告 文案', '三岁 以下 玩具 窒息 风险 强制 标注',
                '婴儿 食品 召回 通知 立即 下架']
    tick = 0
    for i in range(30):                      # 一次性工单：只被本类查询命中一次
        tick += 1
        txt = '%s 工单 %d' % (oneoff[i % len(oneoff)], i)
        mem.encode('E%03d' % i, txt, 0.2, tick)
        mem.retrieve(txt.split()[0], WORK_TOKENS, tick)
    for r, rc in enumerate(root_causes):     # 高频根因：重复上报 3 次 + 跨 3 个业务上下文检索
        for rep in range(3):
            tick += 1
            mem.encode('R%d' % r if rep == 0 else 'R%d_%d' % (r, rep), rc, 0.6, tick)
        for ctx in ('客诉 汇总', 'SKU 根因 复核', '质检 周报 归因'):
            tick += 1
            mem.retrieve(rc + ' ' + ctx, WORK_TOKENS, tick)
    for i, rl in enumerate(redlines):        # 合规红线：低频次、高重要性
        tick += 1
        mem.encode('L%d' % i, rl, 1.0, tick)
    for _ in range(xsurf):                   # 临时会话把情景层顶到超容量，逼出驱逐
        tick += 1
        mem.encode('X%03d' % tick, '会话 临时 上下文 %d %d' % (rng.randint(0, 99), tick), 0.1, tick)
    return mem, tick


def snapshot(floor, cmin, eviction, xsurf=25):
    mem, now = build_store(cmin, eviction, floor, xsurf)
    promoted = mem.consolidate(now)                      # 先巩固，再按稳态记忆库检索
    picked, used, by_tier, zero = mem.retrieve(QUERY, WORK_TOKENS, now)
    noise = [k for k in promoted if k[0] in 'EX']
    real = [k for k in promoted if k[0] == 'R']
    redline = sum(1 for k in sorted(list(mem.episodic) + list(mem.semantic)) if k[0] == 'L')
    return dict(picked=len(picked), used=used, by_tier=by_tier, zero=zero, promoted=len(promoted),
                noise=len(noise), real=sorted(real), redline=redline, mem=mem,
                ep_tokens=sum(len(e.tokens) for e in mem.episodic.values()),
                sem_tokens=sum(len(e.tokens) for e in mem.semantic.values()))


def main():
    print("=== A. 相关性地板：同一条查询『%s』的两种检索 ===" % QUERY)
    for floor in (False, True):
        s = snapshot(floor, 3, 'activation')
        print("  floor=%-5s 取回 %d 条 / %d token（与查询零重合 %d 条）| 情景=%d 语义=%d"
              % (floor, s['picked'], s['used'], s['zero'], s['by_tier']['episodic'],
                 s['by_tier']['semantic']))
    nf, ft = snapshot(False, 3, 'activation'), snapshot(True, 3, 'activation')
    assert nf['zero'] >= 10, "无地板时预算被无关条目填满，这才是线上事故的形态"
    assert ft['zero'] == 0 and ft['used'] <= nf['used'], "加地板后零重合必须为 0 且更省 token"
    raw = 30 + 18 + 3 + 25
    print("  写入 %d 次 → 相似合并 %d 次（重复上报不新增条目）→ 压缩 %.1f%%"
          % (raw, ft['mem'].dedup_hits, 100.0 * ft['mem'].dedup_hits / raw))
    assert ft['mem'].dedup_hits >= 12, "6 类根因各 2 次重复上报必须被合并"

    print("\n=== B. 巩固门槛 min=1 vs min=3（噪声固化条数 / 高频根因升级数）===")
    for floor in (False, True):
        for cmin in (1, 3):
            s = snapshot(floor, cmin, 'activation')
            print("  floor=%-5s min=%d：巩固 %d 条 = 根因 %d + 一次性噪声 %d | 驱逐 %d 条 | 红线存活 %d/3"
                  % (floor, cmin, s['promoted'], len(s['real']), s['noise'],
                     len(s['mem'].evicted), s['redline']))
    n1, n3 = snapshot(False, 1, 'activation'), snapshot(False, 3, 'activation')
    assert n1['noise'] > 0 and n3['noise'] > 0, "无地板时门槛从 1 提到 3 也拦不住噪声固化"
    assert snapshot(True, 3, 'activation')['noise'] == 0, "有地板时噪声固化必须为 0"
    assert ft['promoted'] == 6, "6 类高频根因都应升级为语义记忆"

    print("\n=== C. 驱逐策略：LRU / 加权激活 / 加权激活+pin（xsurf=100，一个月稳态流量）===")
    surv = {}
    for ev in ('lru', 'activation', 'protected'):
        s = snapshot(True, 3, ev, xsurf=100)
        surv[ev] = s['redline']
        victims = sorted(v for _, v in s['mem'].evicted)
        print("  %-11s：驱逐 %d 条 → 红线存活 %d/3 | 被淘汰前 6 条 %s"
              % (ev, len(s['mem'].evicted), s['redline'], ','.join(victims[:6]) or '无'))
    assert surv['lru'] < surv['protected'], "LRU 把低频高重要性的红线挤掉了"
    assert surv['activation'] < surv['protected'], "只把 importance 写进分数仍保不住红线（本卡的坑）"
    assert surv['protected'] == 3, "硬 pin 才守得住合规红线"

    print("\n=== D. 一天 200 次检索的上下文 token 账单（同一份记忆流）===")
    day = ['奶瓶 漏奶 手柄 螺纹', '奶粉 勺 缺失 批次', '推车 刹车 卡滞', '吸奶器 吸力 衰减',
           '恒温壶 温度 漂移', '座椅 面料 起球', '德国 站 极限词 广告', '三岁 以下 玩具 窒息',
           '婴儿 食品 召回 下架']
    bill = {}
    for floor in (False, True):
        mem, now = build_store(3, 'activation', floor)
        mem.consolidate(now)
        tot, irr = 0, 0
        for i in range(DAY_QUERIES):
            _, used, _, zero = mem.retrieve(day[i % len(day)], WORK_TOKENS, now + 1 + i)
            tot += used
            irr += zero
        bill[floor] = (tot, irr)
        print("  floor=%-5s %d 次检索共 %d token（其中零重合条目 %d 条），均值 %.1f token/次"
              % (floor, DAY_QUERIES, tot, irr, tot / float(DAY_QUERIES)))
    assert bill[False][0] > bill[True][0], "无地板必须更烧 token，否则本卡立不住"
    assert bill[True][1] == 0, "有地板时零重合条目必须为 0"
    save = (bill[False][0] - bill[True][0]) * 365 / 1000.0
    print("  年化：每天 %d 次 × 365 天，省 %.0f 万 token（%.1f%%）"
          % (DAY_QUERIES, save / 10.0, 100.0 * (1 - bill[True][0] / float(bill[False][0]))))

    print("\n[✓] Skill-Cognitive-Architecture-Agent-Memory 测试通过")


if __name__ == "__main__":
    main()
```

---
## ④ 技能关联

- 可组合：[[Skill-AgeMem-Unified-Agent-Memory]]、[[Skill-Agent-Memory-Learning]]、[[Skill-Long-Term-Preference-Memory]]

## ⑤ 商业价值评估

- **ROI 预估（年化）**：**¥11~21 万**，两段都可从 ③ 复算——
  （a）上下文 token：③ 账单 200 次/天省 **814 万 token/年/Agent**，按输入价 ¥6~10/百万 token 估
  **¥4.9~8.1 万/年/Agent**，两条 Agent 线合计 **¥9.8~16.2 万**；
  （b）合规红线：③ 实测非 pin 驱逐下红线存活 **0/3**、pin 后 **3/3**，
  单次误执行按 21-合规决策 域既有卡的 **¥3~15 万/次** 估，按年发生 0.3 次折算 **¥0.9~4.5 万**
- **不做的代价**：语义层被 **17 条**一次性噪声固化后，巩固结果会长期反向污染检索排序，
  且这 17 条不可追溯地进入每次首响上下文（③ 口径 **+112 token/次**）
- **实施难度**：⭐⭐⭐（③ 是纯标准库模拟，2 人日可移植到现有 Agent；难的是 importance 标注口径与
  pin 层的治理流程——谁来 pin、多久复核一次）
- **优先级**：⭐⭐⭐⭐（客服与复购两条 Agent 线已在跑，地板与 pin 都是当周可上的改动；
  未到日均百单量级前 token 收益不显著，可先只做 pin）
- **评估依据**：③ 输出即口径——零重合 17 条 vs 0 条、固化噪声 17 条 vs 0 条、
  红线存活 0/3 vs 3/3、日账单 23,400 → 1,088 token；改夹具常量（`DAY_QUERIES`、`xsurf`、`PIN_IMPORTANCE`）即可重算
