---
title: 搜索词意图驱动的履约承诺匹配 — 同一份交付数据，时效词要收紧、比价词要放宽
doc_type: knowledge
module: 25-搜索流量工程
topic: search-driven-logistics-promise
status: stable
created: 2026-07-17
updated: 2026-10-04
owner: self
source: human+ai
roadmap_phase: phase3
expert_seats:
  - AGT-019
expert_seats_source: "biz_map.role_fallback_agt（Round 39 派生：role_basis=confirmed 且 role_node 非 UNMAPPED；显式 expert_seats 优先，本批不覆盖）"
---

# Skill Card: 搜索词意图驱动的履约承诺匹配 — 同一份交付数据，时效词要收紧、比价词要放宽

> **依据**：Amazon A9 排名因子的公开描述（**具体权重随平台算法变化，本卡不内置任何官方权重值，权重均为本卡自定口径**）
> **桥梁**: 25-搜索流量工程 ↔ OL-03 订单履约承诺 ↔ CO-03 站内搜索 | **类型**: 业务规则型（非论文萃取）
> **反直觉来源**：同一份 50 票交付数据、同一张履约报表，只把搜索词意图权重从 0.90 换到 0.20，系统给出的动作就从「收紧到 2 日达」翻成「放宽到 5 日达」——推荐承诺时长不是由履约能力单独决定的，是「履约能力 × 搜索词意图」共同决定的。
> ③ 实测：on_time_rate 2日达=0.40 / 3日达=0.66 / 5日达=0.94；edd_accuracy 2日达=0.66 / 3日达=0.84 / 5日达=0.34；时效词 intent=0.90 → TIGHTEN（window=2）、比价词 intent=0.20 → LOOSEN（window=5）。

## ① 算法原理

Amazon A9 把交付体验纳入排名因子——公开描述包含「准时交付率」与「预计到达日期准确性」，但**不给权重数值**，所以本卡只把这两个量当作可观测的履约事实，权重一律自定并写死在代码里，便于复算。

核心是把「搜索词意图」与「候选交付承诺窗口」做匹配评分。候选窗口有三个：`PROMISE_2DAY` / `PROMISE_3DAY` / `PROMISE_5DAY`，每个窗口带两个自定刻度——`speed_value`（越快越高：1.000 / 0.667 / 0.000）与 `cost_efficiency`（越省越高：0.000 / 0.400 / 1.000）。搜索词给一个意图权重 α（越偏时效越高），匹配价值取 `value = α × speed_value + (1 − α) × cost_efficiency`，在**可承诺窗口**里取 argmax，再与当前承诺窗口（3 日）比较：更短 → `TIGHTEN`、更长 → `LOOSEN`、相等 → `MAINTAIN`。

两个履约指标**必须分别算、不许合并**：`on_time_rate` = 「实际到达天数 ≤ 承诺窗口」的票数占比；`edd_accuracy` = 「|实际到达天数 − 承诺窗口| ≤ 1 天」的票数占比。前者量「有没有按时到」，后者量「承诺的那个日期本身准不准」。同一份 50 票实测：`on_time_rate` 2日达=0.40 / 3日达=0.66 / 5日达=0.94，`edd_accuracy` 2日达=0.66 / 3日达=0.84 / 5日达=0.34。可承诺门槛 `ON_TIME_FLOOR = 0.40`：低于线的窗口**直接从候选里剔除**，不靠加权「稀释」掉。

实测翻转过程：意图 α=0.90 时三个窗口价值分别为 2日达=0.900 / 3日达=0.640 / 5日达=0.100 → 选 2 日达（比当前 3 日更短）→ `TIGHTEN`；意图 α=0.20 时分别为 2日达=0.200 / 3日达=0.453 / 5日达=0.800 → 选 5 日达 → `LOOSEN`。**同一份交付数据，建议相反**，唯一变量是搜索词意图。

容易做错的地方有四处。**一、把两个指标合成一个「交付分」**：实测反例——某票实际早到 4 天（actual=1、window=5），`on_time_rate` = 1.0 却 `edd_accuracy` = 0.0，只看准时率会把「系统性早到」误读成交付优质，而早到恰恰说明承诺日期本身不准。**二、缺履约数据时按默认承诺给建议**：空记录必须判 `UNKNOWN_PROMISE` 拒判（本卡 reason=`MISSING_DELIVERY_DATA`），不许拿「默认 3 日」顶上，否则等于凭空造承诺。**三、把门槛当可调权重**：若不用硬门槛剔除不可承诺窗口，成本权重会在比价词下让 2 日达仍以 0.200 的分数进池；反过来门槛设太高（如 0.60）会把 2 日达整条剔除，时效敏感词反而只能拿到 3 日（`MAINTAIN`）——门槛是政策参数，同样会翻转结论。**四、恰好达到承诺线被误判为「需收紧」**：判据用严格 `<` 而非 `≤`，`on_time_rate = 0.40 = ON_TIME_FLOOR` → `RELIABILITY_OK`，不是 `RELIABILITY_GAP`。

## ② 母婴出海应用案例

### 场景 A：时效敏感词「婴儿奶粉 prime 两日达」

- **业务问题**：某跨境奶粉 SKU 的时效敏感流量集中在带「prime / 两日达」字样的搜索词上，但这些词下的页面当前统一展示 3 日达承诺，与用户预期错配；运营想知道该词下到底该展示几日承诺。
- **数据要求**：该 SKU 近 N 票的历史交付明细（每票的实际到达天数）、搜索词→意图权重映射（本卡自定口径，需运营按词表登记）、当前承诺窗口。
- **预期产出（量化）**：系统对该 SKU 判 `TIGHTEN`，推荐展示承诺由 3 日收紧到 2 日（`window=2`）；同时输出该窗口的履约事实——`on_time_rate = 0.40`（恰好压在 `ON_TIME_FLOOR` 线上，可承诺但不富余）、`edd_accuracy = 0.66`。两条指标分开给，让运营看到「敢承诺」与「承诺准」是两件事。
- **业务价值**：把「两日达」承诺与高时效流量的搜索意图对齐，减少因承诺错配造成的跳出；承诺越短越贴近词意，转化侧受益，代价是 2 日达窗口准时率只有 0.40，需同步评估履约资源（见 ⑤ 未验证项）。

### 场景 B：比价词「婴儿床」

- **业务问题**：同一套履约能力下，比价型搜索词（如「婴儿床」）的用户对到达日期不敏感、对价格敏感；若沿用时效词的激进承诺，会为不被在意的速度多付加急成本。
- **数据要求**：与场景 A 相同的交付明细（**同一份数据**）、比价词的低意图权重、当前承诺窗口。
- **预期产出（量化）**：系统对**同一 SKU、同一份 50 票数据**判 `LOOSEN`，推荐展示承诺由 3 日放宽到 5 日（`window=5`）；该窗口 `on_time_rate = 0.94`、`edd_accuracy = 0.34`。注意 `edd_accuracy` 反而降到 0.34——放宽窗口虽然更容易「按时到」，但承诺的日期离真实到达更远，这正是两个指标必须分开看的地方。
- **业务价值**：把不被在意的速度换成成本，按本卡自定刻度每票保留更高的 `cost_efficiency`（5 日达 1.000 vs 2 日达 0.000）；同时 5 日达窗口 0.94 的准时率给排名因子一个更稳的交付信号（权重未公开，见 ⑤ 未验证项）。

## ③ 代码模板

```python
import numpy as np

PROMISE_OPTIONS = [
    ("PROMISE_2DAY", 2, 1.000, 0.000),
    ("PROMISE_3DAY", 3, 0.667, 0.400),
    ("PROMISE_5DAY", 5, 0.000, 1.000),
]
CURRENT_WINDOW = 3
ON_TIME_FLOOR = 0.40
EDD_FLOOR = 0.50


def option_metrics(actual_days, window):
    n = len(actual_days)
    on_time = sum(1 for d in actual_days if d <= window) / n
    errors = [abs(d - window) for d in actual_days]
    edd_accuracy = sum(1 for e in errors if e <= 1) / n
    return round(on_time, 4), round(edd_accuracy, 4)


def recommend(actual_days, intent_weight, floor=ON_TIME_FLOOR):
    if not actual_days:
        return {"action": "UNKNOWN_PROMISE", "window": None,
                "reason": "MISSING_DELIVERY_DATA"}
    scored = []
    for name, window, speed_value, cost_efficiency in PROMISE_OPTIONS:
        on_time, edd = option_metrics(actual_days, window)
        if on_time < floor:
            continue
        value = intent_weight * speed_value + (1.0 - intent_weight) * cost_efficiency
        scored.append((round(value, 6), name, window, on_time, edd))
    if not scored:
        return {"action": "RELIABILITY_BLOCK", "window": None,
                "reason": "NO_PROMISABLE_WINDOW"}
    scored.sort(key=lambda r: (-r[0], r[1]))
    best = scored[0]
    chosen = best[2]
    if chosen < CURRENT_WINDOW:
        action = "TIGHTEN"
    elif chosen > CURRENT_WINDOW:
        action = "LOOSEN"
    else:
        action = "MAINTAIN"
    return {"action": action, "window": chosen,
            "on_time_rate": best[3], "edd_accuracy": best[4]}


def reliability_verdict(on_time_rate, edd_accuracy,
                        on_time_floor=ON_TIME_FLOOR, edd_floor=EDD_FLOOR):
    if on_time_rate < on_time_floor:
        return "RELIABILITY_GAP"
    if edd_accuracy < edd_floor:
        return "EDD_INACCURATE"
    return "RELIABILITY_OK"


rng = np.random.default_rng(42)
raw = rng.choice([1, 2, 3, 4, 5, 6, 7], size=50, p=[0.10, 0.34, 0.30, 0.14, 0.08, 0.03, 0.01])
sku_delivery = sorted(int(x) for x in raw)

metrics = {name: option_metrics(sku_delivery, w) for name, w, _, _ in PROMISE_OPTIONS}
on_time_map = {name: metrics[name][0] for name, _, _, _ in PROMISE_OPTIONS}
edd_map = {name: metrics[name][1] for name, _, _, _ in PROMISE_OPTIONS}

time_sensitive_query = "婴儿奶粉 prime 两日达"
price_query = "婴儿床"

rec_time = recommend(sku_delivery, intent_weight=0.90)
rec_price = recommend(sku_delivery, intent_weight=0.20)

print("=== 交付记录（同一份商品，50 票，按实际到达天数排序）===")
print(sku_delivery)
print("\n=== 两个指标分别计算（不许合并）===")
print("on_time_rate  =", on_time_map)
print("edd_accuracy  =", edd_map)
print("\n=== 同一份交付数据，两个搜索词意图 ===")
print(f"[{time_sensitive_query}] intent=0.90 -> {rec_time}")
print(f"[{price_query}] intent=0.20 -> {rec_price}")

assert rec_time["action"] == "TIGHTEN", rec_time
assert rec_price["action"] == "LOOSEN", rec_price
assert rec_time["action"] != rec_price["action"]

assert set(on_time_map) == {"PROMISE_2DAY", "PROMISE_3DAY", "PROMISE_5DAY"}
assert on_time_map["PROMISE_2DAY"] == ON_TIME_FLOOR
assert on_time_map["PROMISE_2DAY"] < on_time_map["PROMISE_5DAY"]
assert edd_map["PROMISE_2DAY"] != on_time_map["PROMISE_2DAY"]

early_only = [1, 1, 1, 1]
ot_early, acc_early = option_metrics(early_only, 5)
assert ot_early == 1.0 and acc_early == 0.0, (ot_early, acc_early)
assert reliability_verdict(ot_early, acc_early) == "EDD_INACCURATE"

rec_none = recommend([], intent_weight=0.90)
assert rec_none["action"] == "UNKNOWN_PROMISE", rec_none

rec_block = recommend([9, 9, 9, 9], intent_weight=0.20)
assert rec_block["action"] == "RELIABILITY_BLOCK", rec_block

ok_at_line = reliability_verdict(ON_TIME_FLOOR, 0.80)
assert ok_at_line == "RELIABILITY_OK", ok_at_line
assert reliability_verdict(ON_TIME_FLOOR - 0.001, 0.80) == "RELIABILITY_GAP"

print("\n=== 边界断言 ===")
print("on_time=1.0 但 edd_accuracy=0.0 ->", reliability_verdict(ot_early, acc_early))
print("空履约数据 ->", rec_none["action"])
print("无可用承诺窗口 ->", rec_block["action"])
print(f"恰好达到承诺线 on_time={ON_TIME_FLOOR} ->", ok_at_line)

print("[✓] Skill-Search-Driven-Logistics-Promise 测试通过")
```

## ④ 技能关联

- **前置**：[[Skill-Delivery-Promise-Optimization]]（承诺窗口本身的选择与代价结构）、[[Skill-Amazon-Search-Ranking-Factor-Model]]（交付体验进入排名的因子框架）
- **延伸**：[[Skill-Order-Fulfillment-Rate-Dispatch-Timeliness]]（订单履约率与发货时效的口径）、[[Skill-Last-Mile-Delivery-Prediction]]（末公里到达时间预测，喂给本卡的 actual_days）
- **可组合**：[[Skill-B2C-Delivery-Timeliness-Experience-KPI]]（末端时效体验 KPI）＋[[Skill-Logistics-Plan-Three-Dimension-Accuracy]]（物流计划三维准确度，用于校准承诺窗口）

## ⑤ 商业价值评估

- **ROI 算式（口径）**：年化增益 ≈ 时效敏感词月搜索会话量 × 承诺对齐后的转化增量 × 客单价 × 12。示例口径（**假设值，未用真实数据验证**）：某吸奶器 SKU 时效敏感词月会话 6,000、转化增量 0.8pp、客单价 480 元 → 月增 GMV ≈ 6000 × 0.008 × 480 ≈ 23,040 元，年化 ≈ 27.6 万元。成本侧另一半来自比价词放宽：把承诺从 3 日放宽到 5 日，按本卡自定刻度每票保留更高 `cost_efficiency`（5 日达 1.000 vs 2 日达 0.000）。
- **未验证项**：① `speed_value` / `cost_efficiency` 两个刻度是本卡自定口径，**不是平台官方权重**，也未用真实运费表与转化数据标定；② `ON_TIME_FLOOR = 0.40` 与 `EDD_FLOOR = 0.50` 是政策参数，门槛一变结论就翻（见 ① 第三点），上线前须按实际履约水平重新标定；③ 转化增量 0.8pp 为假设值，**未经 A/B 或因果实验验证**，须由效果评估职责另行检验；④ 「交付体验进入 A9 排名」这一因果链只有公开描述支撑，本卡不主张任何幅度。
- **实施难度**：⭐⭐☆☆☆（只读对账 + 阈值规则，无需建模，交付物是一张承诺建议表）
- **优先级**：⭐⭐⭐⭐☆（搜索词意图与承诺窗口的错配是高频且可直接修的动作，但需先完成门槛标定）
- **评估依据**：③ 实跑锚点——同一份 50 票数据下 `on_time_rate` 0.40 / 0.66 / 0.94、`edd_accuracy` 0.66 / 0.84 / 0.34；意图 0.90 → `TIGHTEN`、意图 0.20 → `LOOSEN`（建议相反）；边界断言覆盖 `UNKNOWN_PROMISE` / `RELIABILITY_BLOCK` / `EDD_INACCURATE` / 恰好达标不判收紧。
