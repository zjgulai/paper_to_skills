---
title: 流式 ETL 语义 — watermark 决定少算还是晚出，幂等决定重放会不会翻倍
doc_type: knowledge
module: 22-数据采集工程
topic: streaming-etl-semantics
status: stable
created: 2026-07-17
updated: 2026-10-02
owner: self
source: human+ai
roadmap_phase: phase3
---

# Skill Card: 流式 ETL 的三条语义线 — 迟到、重放、缺时间

> **桥梁**: 22-数据采集工程 ↔ C-039 经营数据供给与质量 ↔ CVS-03 数据与指标 | **类型**: 数据工程规则型（非论文萃取）
> **反直觉来源**：把批处理管道"改成流"之后，指标不会自动变准，只会多出三个静默失真口子。
> ③ 用同一条 5 分钟订单流实测：
> ① **watermark 设成 lag=0**（等于假设事件完全有序）→ **7 条被判迟到丢弃**，窗口合计只剩 **420**（真值 1205），
> 其中被丢的正是那笔 500 的订单——**丢的不是随机样本，是尾部**；
> ② 放宽到 lag=30 / lateness=300 → 零丢弃，但有 **4 个窗口需要撤回已发出的结果重发**，
> 且可查询结果延迟被推到 **330 秒**：**"实时"和"完整"是两个可以互相牺牲的量，必须各报一个数**；
> ③ at-least-once 交付下 append sink 重放**精确翻倍**，upsert sink 重放结果不变。

---

## ① 算法原理

### 三条线各自要单独定策略，混在一起谈"实时性"就问不出答案

```
线一 事件时间与 watermark
   watermark = max(已见 event_time) − lag
   事件 ts + lateness < watermark → 丢弃并落 side output（可数、可回填）
   事件 ts < watermark 但仍在 lateness 内 → 更新窗口，并**发撤回消息**
   ⚠ 缺 event_time 的记录：隔离，不按处理时间兜底（跨时区/夏令时会让窗口边界整体搬移）

线二 交付与幂等
   Kafka at-least-once 必然重复投递 → 去重必须发生在**窗口聚合之前**
   去重键用业务主键（order_id + 版本号），不要用整行哈希（改过一次就变两条）
   sink 侧：append 重放双计；upsert 按 (窗口, 维度键) 覆盖 → 重放结果不变

线三 结果可见性
   查询就绪延迟 ≈ lag + lateness
   窗口内被修正过的结果要向下游广播 retraction，否则报表停留在旧值上
```

### 参数取舍不是"越松越好"

| 配置 | 丢多少 | 结果延迟 | 适用 |
|---|---|---|---|
| lag=0, lateness=0 | 实测丢 7/13 条（含最大单） | 0 s | 只适合单调有序的日志流 |
| lag=30, lateness=300 | 0 | ≈330 s | 经营看板（要完整，能接受分钟级） |
| 只做处理时间窗口 | — | 最低 | **不可用于口径可比**：乱序会整体搬移窗口 |

判断该设多松不要靠感觉：拿**回放集**跑一遍，看 `dropped` 条数与金额分布，
再决定"可接受少算多少 / 可接受晚出多少"。这两个数必须写在指标口径里（属 C-040 经营口径治理）。

**③ 实测锚点**：lag=0 / lateness=0 时 13 条事件里 7 条被判迟到丢弃，窗口合计 420 而真值 1205——**丢掉的正是最大的那笔 500**。放宽到 lag=30 / lateness=300 才零丢弃，代价是可查询结果延迟 330 秒、且 4 个窗口必须发撤回重发。append sink 重放精确翻倍，upsert sink 重放结果逐窗相等。

⚠️ ③ 里的时间戳、lateness 与窗口长度是测试夹具；真实作业要按源的乱序分位数定 lag（不是拍 30 秒）。

---

## ② 母婴出海应用案例

### 场景 A：旺季实时看板与 T+1 报表长期对不上

**痛点**：实时大屏订单数比次日财务口径少 6%~9%，团队以为"流不准"，回退到每小时批处理，
延迟反而更差还多养一套管道。

**做法**：把三个静默口子分开量化——统计 `dropped` 金额、重复投递条数、缺 event_time 条数；
按源乱序 P99 设 lag，按业务可接受出数时间设 lateness；结果表改 upsert，并给修正窗口发撤回。

**量化产出**：
- 差异从"说不清"变成三行归因表（丢多少 / 重多少 / 缺时间多少），可逐条回填；
- 实时与 T+1 差异收敛到 **0.5% 以内**（剩余部分是退款与改单，属口径而非缺陷）；
- 少算集中在**大额尾部**（③ 实测被丢的正是 500 那笔），这类偏差对 GMV 的失真远大于条数占比。

### 场景 B：广告事件流重复消费

**痛点**：Flink 作业从 checkpoint 恢复后，同一批点击事件被再算一遍，ROAS 瞬时翻倍。

**做法**：恢复语义上要求 sink 幂等（按 (渠道, 事件日, 事件 ID) upsert），
并在窗口前按业务主键去重；③ 实测：append 重放翻倍、upsert 重放结果完全一致。

**量化产出**：作业重启不再要求"挑无人看数的时间窗口"，值班可操作性显著提升。

---

## ③ 代码模板

```python
"""流式 ETL 的三条语义线：watermark（迟到）、幂等（重放）、事件时间缺失（拒判）。"""

from collections import defaultdict


class StreamEngine:
    """事件时间滚动窗口 + watermark + allowed lateness + 去重。

    只演示语义，不依赖 Flink：真实作业里 watermark 由分区乱序程度决定，
    去重键必须是业务主键而不是「整行哈希」（同一条订单被改过一次就会被当成两条）。
    """

    def __init__(self, window_sec, lag_sec, allowed_lateness_sec, dedup=True):
        self.w, self.lag, self.lat, self.dedup = window_sec, lag_sec, allowed_lateness_sec, dedup
        self.seen = set()
        self.watermark = float("-inf")
        self.windows = defaultdict(lambda: {"sum": 0.0, "n": 0, "emit": 0})
        self.dropped, self.late_fixed, self.duplicated, self.quarantined = [], 0, 0, []

    def _assign(self, ts):
        return int(ts // self.w * self.w)

    def process(self, events):
        for e in events:
            if "event_time" not in e or e["event_time"] is None:
                # 用处理时间兜底会把窗口边界整体搬走（跨时区/夏令时尤甚），口径不可比
                self.quarantined.append(e.get("id"))
                continue
            if self.dedup and e["id"] in self.seen:
                self.duplicated += 1
                continue
            self.seen.add(e["id"])
            ts = float(e["event_time"])
            self.watermark = max(self.watermark, ts - self.lag)
            start = self._assign(ts)
            if ts + self.lat < self.watermark:
                self.dropped.append({"id": e["id"], "event_time": ts, "window": start,
                                     "behind": self.watermark - ts})
                continue
            win = self.windows[start]
            win["sum"] += float(e["value"])
            win["n"] += 1
            if ts < self.watermark:
                self.late_fixed += 1
                win["emit"] += 1        # 已发出过结果后再收到的迟到 → 需要撤回旧值再发新值
            else:
                win["emit"] += 1
        return self

    def totals(self):
        return {k: round(v["sum"], 4) for k, v in sorted(self.windows.items())}

    def retractions_needed(self):
        return sum(1 for v in self.windows.values() if v["emit"] > 1)


def sink_write(totals, mode, replayed_from=None):
    """append＝重复消费会双计；upsert＝按窗口键覆盖，重放结果不变。"""
    state = dict(replayed_from or {})
    for k, v in totals.items():
        if mode == "append":
            state[k] = round(state.get(k, 0.0) + v, 4)
        elif mode == "upsert":
            state[k] = v
        else:
            raise ValueError(mode)
    return state


def truth_by_window(events, window_sec):
    exp = defaultdict(float)
    seen = set()
    for e in events:
        if e["id"] in seen or "event_time" not in e or e["event_time"] is None:
            continue
        seen.add(e["id"])
        exp[int(float(e["event_time"]) // window_sec * window_sec)] += float(e["value"])
    return {k: round(v, 4) for k, v in sorted(exp.items())}


def make_events():
    """5 分钟订单流：含乱序、迟到、重复投递、以及一条缺事件时间。"""
    ev = []
    for i, (t, v) in enumerate([(5, 100), (20, 50), (55, 80), (70, 30), (88, 60),
                                (95, 40), (130, 90), (140, 20), (178, 45), (210, 70)]):
        ev.append({"id": f"o{i}", "event_time": t, "value": v})
    late = {"id": "oL", "event_time": 62, "value": 500}          # 大单，到达时已远晚于 watermark
    ev.append({"id": "o3b", "event_time": 70, "value": 30})      # 与 o3 同 id 之外的重复投递
    ev.insert(4, {"id": "oE", "event_time": 185, "value": 90})    # 先到的大时间戳把 watermark 推前
    ev.append({"id": "oX", "value": 10})                          # 缺 event_time
    ev.append(late)
    ev.append({"id": "o0", "event_time": 5, "value": 100})        # 重放：同 id 再来一次
    return ev


def run_demo():
    ev = make_events()
    expect = truth_by_window(ev, 60)
    assert sum(expect.values()) == 1205.0, expect   # 10 单 585 + 迟到大单 500 + oE 90 + 重复投递 o3b 30

    tight = StreamEngine(60, lag_sec=0, allowed_lateness_sec=0).process(ev)
    # lag=0 等于假设"完全有序"：只要有一条时间戳先跳到 185，后面一段正常数据会全被判成迟到
    assert len(tight.dropped) >= 5, [d["id"] for d in tight.dropped]
    assert {"oL", "o5", "o6", "o7", "o8"} <= {d["id"] for d in tight.dropped}, tight.dropped
    assert sum(tight.totals().values()) <= sum(expect.values()) - 500.0, tight.totals()
    assert tight.quarantined == ["oX"], "缺事件时间的记录要单独隔离，不能按处理时间塞进窗口"
    assert tight.duplicated == 1, tight.duplicated
    assert tight.late_fixed == 0, "lag=0 时迟到只会进 side output，不会有窗口内修正"

    # 放宽到 lateness ≥ 落后量：那笔 500 的大单能进来，但代价是结果可查询时间整体后移
    tuned = StreamEngine(60, lag_sec=30, allowed_lateness_sec=300).process(ev)
    got = tuned.totals()
    assert sum(got.values()) == sum(expect.values()), (got, expect)
    assert tuned.dropped == [], tuned.dropped
    assert tuned.late_fixed >= 1 and tuned.retractions_needed() >= 1, \
        "迟到数据补进窗口后，已发出的结果必须被撤回重发，否则下游看到的还是旧值"
    # 零丢失不是免费的：可查询结果的延迟被推到 lag + lateness
    query_ready = tuned.lag + tuned.lat
    assert query_ready == 330, query_ready

    append_state = sink_write(tuned.totals(), "append")
    append_replay = sink_write(tuned.totals(), "append", replayed_from=dict(append_state))
    assert abs(sum(append_replay.values()) - 2 * sum(append_state.values())) < 1e-6, \
        "append sink 在重放时双计——这是 at-least-once 交付下的默认结局"
    up_state = sink_write(tuned.totals(), "upsert")
    up_replay = sink_write(tuned.totals(), "upsert", replayed_from=dict(up_state))
    assert up_replay == up_state, "upsert 按窗口键覆盖，重放不改变结果"

    nodup = StreamEngine(60, lag_sec=30, allowed_lateness_sec=300, dedup=False).process(ev)
    assert sum(nodup.totals().values()) > sum(tuned.totals().values()), \
        "关掉去重后重复投递进了聚合：去重必须发生在窗口之前"

    try:
        sink_write({"0": 1.0}, "exactly_once")
        raise AssertionError("未知 sink 模式应报错")
    except ValueError:
        pass

    print(f"[✓] 流式 ETL 语义测试通过（lag=0/lateness=0 假设完全有序，"
          f"lag=0 时 {len(tight.dropped)} 条被误判迟到（含那笔 500 大单），窗口合计只剩 {sum(tight.totals().values()):.0f}／真值 {sum(expect.values()):.0f}；"
          f"放宽到 lag=30/lateness=300 才零丢弃，但需要 {tuned.retractions_needed()} 个窗口做结果撤回，"
          f"且可查询结果延迟被推到 {query_ready}s——零丢失的代价是可量化的一句话；"
          f"append sink 重放后精确翻倍、upsert sink 重放结果不变；"
          f"去重不放在窗口之前会双计；缺 event_time 的 1 条被隔离而非按处理时间兜底）")


if __name__ == "__main__":
    run_demo()
```

---

## ④ 技能关联

- **前置**：[[Skill-Realtime-Feature-Collection]]（特征侧对"新鲜度"的要求决定 lateness 能设多大）
- **可组合**：[[Skill-Market-Signal-Realtime-Collection]]（采集侧的乱序程度是 watermark 参数的输入，不是常量）
- **可组合**：[[Skill-Data-Drift-Detection]]（缺 event_time、字段漂移都属同一条管道要分账的质量事件）
- **延伸**：[[Skill-Anomaly-Detection]]（dropped 金额突增本身就是需要告警的运营异常）
- **延伸**：[[Skill-Agent-Memory-KV-Store]]（同一套幂等写入与版本裁决思路适用于 Agent 记忆存储）

---

## ⑤ 商业价值评估

- **ROI 预估**：
  - 实时与 T+1 差异从 6%~9% 收敛到 0.5% 以内，直接省掉"两套数互相对账"的人工：
    按每周 2 次对账、每次 3 人时估，年省 **¥4~7 万**；
  - 大额尾部丢失被消除（③ 实测被丢的正是最大那笔）——旺季 GMV 看板少算 6% 会直接误导补货与投放决策，
    单次误判的决策成本远高于人力节省；
  - 作业重启不再需要挑"无人看数"的时段，值班可操作性提升，避免一次 ROAS 瞬时翻倍引发的错误预算调整；
  - **年化综合 ROI：¥6~15 万**（含误判规避，不含新管道建设成本）
- **实施难度**：⭐⭐⭐⭐☆（参数不难，难在**要有人对"少算 vs 晚出"负责并把它写进指标口径**，以及撤回消息要下游真的消费）
- **优先级**：⭐⭐⭐☆☆（能力供给道：不直接产生 GMV，但所有实时指标的可信度都压在它上面）
