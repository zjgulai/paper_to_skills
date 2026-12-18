---
title: Skill-MemGPT-Virtual-Context-Management
doc_type: knowledge
module: 16-智能体工程
topic: memgpt-virtual-context-management
status: stable
created: 2026-07-17
updated: 2026-12-19
owner: self
source: prod-sync
roadmap_phase: phase1  # 2026-07/08/11 老卡无同族先例，按最保守 phase1 登记（R43）
---

# Skill-MemGPT-Virtual-Context-Management

## ① 算法原理

LLM 的上下文窗口是硬约束：全量历史与档案一起塞进 prompt，成本随会话长度线性上涨，中段信息的注意力还会衰减。虚拟上下文管理（MemGPT 思路）借操作系统的分页内存来组织记忆，分两级：

- **main context（在场）**：系统指令 + 摘要帧 + 近期对话队列，总量固定不变。
- **external context（不在场）**：`recall` 存全量对话原文，`archival` 存 Agent 判定要长期保留的事实。

超预算时按 FIFO 把最老的对话逐出到 external；被逐出的长期事实写进 archival 并由模型递归改写摘要帧，使关键信息以压缩形态常驻。需要旧信息时由模型自己发起 function call（`search` → `page_in`）把记录调回 main context。要点是**分页、写回、召回由 Agent 自主调度**，而不是靠外挂检索一次性拼 prompt，因此可记忆的会话长度近似无限，而每次调用的 token 量恒定。

前提假设：摘要不能漏事实（漏了等于失忆）、逐出策略不能踢掉仍在使用的当前会话、external 召回的 top-k 命中率要够高。三条都需要线上指标盯，不是接完就完。

## ② 母婴出海应用案例

**场景：独立站 + TikTok Shop 客服 Agent 的跨会话客户记忆**

- **业务问题**：同一位妈妈在 Shopify 独立站问过"8 个月宝宝用多大背带"，两周后从 TikTok Shop 私信进来又被问一遍月龄和体重。无状态 Agent 让客户重复叙述，简单问题也滚进人工坐席队列。
- **数据源**：工单系统会话流水（近 30 天全量）、Shopify 客户档案与订单流水、TikTok Shop 私信记录；长期事实字段固定为预产期/月龄、体重、过敏史、收货偏好、未结工单号。
- **决策动作**：Agent 把这些字段写入 archival 常驻摘要帧；新会话开始时按固定 token 预算分页，命中就直接给结论（"宝宝 9.2kg 且髋关节发育不良 → 直接推可调节 M 档"），不再追问，也不重复推过敏配方粉。
- **可核对量级**：③ 用 90 轮跨会话流水实测——全量塞入需 2,480 tokens，分页后常驻 1,189 tokens（48%），6 类长期事实零丢失，已被逐出的事实可在 top-2 召回并调页。按 40,000 会话/月、每会话 8 次模型调用折算：省 token 费 10.6 万元/年；记忆命中让 10% 的重复工单不再产生，再省 15.8 万元/年。

## ③ 代码模板

```python
"""MemGPT 虚拟上下文管理 — main/external 两级分页与自主召回（仅标准库）"""

import re

FACT = "[事实]"


def tokens(s):
    """token 近似：去空白后的字符数（中文客服语料下比 split() 更贴近计费口径）。"""
    return len(re.sub(r"\s+", "", s))


class VirtualContext:
    def __init__(self, budget=1200):
        self.budget = budget
        self.system = "你是母婴出海客服 Agent，跨会话客户事实见【摘要帧】。"   # 固定驻留，不可逐出
        self.summary_frame = "【摘要帧】（暂无）"
        self.frames = []      # main context 可分页区：近期对话
        self.recall = []      # external context：全量对话原文
        self.archival = []    # external context：逐出时被判定要长期保留的事实
        self.evictions = 0

    def used(self):
        return tokens(self.system) + tokens(self.summary_frame) + sum(tokens(f) for f in self.frames)

    def push(self, turn):
        self.frames.append(turn)
        self.recall.append(turn)
        while self.used() > self.budget and len(self.frames) > 1:
            self._evict(self.frames.pop(0))           # FIFO 换页到 external

    def _evict(self, victim):
        self.evictions += 1
        if FACT in victim:
            self.archival.append(victim)
            # 生产系统在此让 LLM 递归改写摘要帧；此处做抽取式压缩，行为等价且可复现
            self.summary_frame = "【摘要帧】" + " / ".join(a.replace(FACT, "") for a in self.archival)

    def search(self, query, k=2):
        """recall 检索：词面重叠打分，同分按写入先后（排序键显式带下标 → 与 hash 盐无关）。"""
        q = _words(query)
        scored = sorted((-len(q & _words(t)), i, t) for i, t in enumerate(self.recall))
        return [t for s, _, t in scored[:k] if s < 0]

    def page_in(self, turn):
        """把外部记录调回 main context，超预算则继续逐出（刚调页的那条不被逐出）。"""
        if turn in self.frames:
            return False
        self.frames.append(turn)
        while self.used() > self.budget and len(self.frames) > 1:
            victim = self.frames.pop(0)
            if victim is not turn:
                self._evict(victim)
        return True


def _words(s):
    return set(re.findall(r"[一-鿿]|[A-Za-z]+|\d{2,}", s.lower()))


def sample_session(n=90):
    """造一段跨会话客服流水：每 6 轮一条长期事实（预产期/体重/过敏史/收货偏好/工单），其余常规问答。"""
    facts = ["客户：预产期 2026-03-11，第一胎。", "客户：9.2kg 且髋关节发育不良，要宽 M 档背带。",
             "客户：牛奶蛋白过敏，配方粉不要再推。", "客户：快递一律送上门，别放驿站。",
             "客户：工单 TK-4471 的补寄至今没收到。", "客户：更正一下，是 2026-01-11 出生。"]
    filler = ["客户：这款背带能登机随身携带吗，折叠尺寸多少？", "客服：可以，折叠 18×45cm，符合随身行李限制。",
              "客户：吸奶器噪音多大，夜里用会不会吵到睡觉？", "客服：实测 48dB，夜间模式 42dB。",
              "客户：帮我查这单到哪了，物流三天没更新。", "客服：包裹在 LA 分拨中心，预计本周四送达。"]
    return [((facts[(i // 6) % len(facts)] + f"（会话 {i // 6 + 1}）" + FACT) if i % 6 == 3 else filler[i % len(filler)] + f"（#{i}）")
            for i in range(n)]


def roi(main_tokens, naive_tokens, sessions_month=40000, calls_per_session=8,
        usd_per_1m_in=3.0, handoff_rate=0.30, repeat_cut=0.10, cost_per_handoff_rmb=11.0, fx=7.1):
    """分页收益 = 少塞进 prompt 的 token 费 + 记忆命中少开的重复工单（假设全显式，返回万元/年）。"""
    tok_usd = (naive_tokens - main_tokens) * calls_per_session * sessions_month / 1_000_000 * usd_per_1m_in
    ticket_rmb = sessions_month * handoff_rate * repeat_cut * cost_per_handoff_rmb
    return {"token_wan": tok_usd * 12 * fx / 10000, "ticket_wan": ticket_rmb * 12 / 10000}


def main() -> None:
    turns = sample_session()
    ctx = VirtualContext()
    for t in turns:
        ctx.push(t)

    facts = [t for t in turns if FACT in t]
    naive = sum(tokens(t) for t in turns)
    assert ctx.used() <= ctx.budget < naive, (ctx.used(), naive)
    assert all(f in ctx.frames or f in ctx.archival for f in facts)              # 换页不丢长期事实
    assert len(ctx.recall) == len(turns) and "髋关节" in ctx.summary_frame
    assert tokens(ctx.summary_frame) < ctx.budget, tokens(ctx.summary_frame)     # 摘要帧自身也得放得下

    hit = ctx.search("体重 尺码 髋关节 背带")
    assert any("9.2kg" in h for h in hit), hit                                   # 被逐出的事实可召回
    target = next(h for h in hit if "9.2kg" in h)
    assert ctx.page_in(target) and target in ctx.frames and ctx.used() <= ctx.budget

    r = roi(ctx.used(), naive)
    print(f"跨会话 {len(turns)} 轮 / {naive} tokens → 分页后驻留 {ctx.used()} tokens（{ctx.used()/naive:.0%}），逐出 {ctx.evictions} 条")
    print(f"摘要帧常驻：{ctx.summary_frame[:52]}…（archival {len(ctx.archival)} 条）")
    print(f"跨会话召回并调页：{target.replace(FACT, '')}")
    print(f"年化收益：省 token 费 {r['token_wan']:.1f} 万 + 省重复工单 {r['ticket_wan']:.1f} 万"
          f" = {r['token_wan'] + r['ticket_wan']:.1f} 万元")
    assert r["token_wan"] > 0 and r["ticket_wan"] > 0
    print("[✓] Skill-MemGPT-Virtual-Context-Management 测试通过")


if __name__ == "__main__":
    main()
```

## ④ 技能关联

- [[Skill-MemoryOS-Agent-Memory-Management]] — 同为分层内存调度，分页思想的操作系统级延伸
- [[Skill-A-MEM-Agentic-Memory-System]] — 智能体记忆组织方案，可替换分页层组合使用


## ⑤ 商业价值评估

- **ROI 预估**：年化 11-26 万元。③ 实测 token 费节省 10.6 万元/年（仅这一项已够本），叠加"记忆命中减少 10% 重复工单"的 15.8 万元/年得 26.4 万元；月会话量降到假设值的一半则约 13 万元，故给区间 11-26 万元。两项都随会话基数线性缩放，基数不足时按比例缩。
- **实施难度**：⭐⭐⭐☆☆ — 分页、预算控制、召回都是纯代码，一两天能跑通；工作量在"哪些字段算长期事实"的写回策略和摘要改写提示，要 2-3 周灰度才能确认不丢关键事实。
- **优先级**：中 — 收益确定但依赖客服会话规模：月会话量低于 ③ 假设（40,000）的三分之一时年化不足 9 万元，此时应先上更轻的推理缓存与语义缓存（见 ④ 关联），Memory 分层随后再补。
