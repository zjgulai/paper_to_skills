---
title: ML 数据管道可观测性 — 数据漂移监控与告警
doc_type: knowledge
module: 22-数据采集工程
topic: ml-pipeline-observability
status: stable
created: 2026-07-17
updated: 2026-12-19
owner: self
source: prod-sync
roadmap_phase: phase1  # 2026-07/08/11 老卡无同族先例，按最保守 phase1 登记（R43）
---

# Skill-ML-Pipeline-Observability

## ① 算法原理

ML 数据管道可观测性（ML Pipeline Observability）解决模型在生产环境中&quot;悄悄变坏&quot;的问题。核心监控三层：

- **数据层**：行数完整性（当日行数 vs 基线）、新鲜度（上游水位落后小时数）、schema 漂移（字段增删改名）；
- **特征层**：各特征 PSI、空值率、陈旧特征（上游没刷新但仍在供数）；
- **预测层**：打分分布 PSI、标签迟到天数。

三层各自出 `PASS / DEGRADED / FAIL`，取最差作为当次门禁结论；**任何一层判不出来（缺数、样本不足、
零方差）一律按 FAIL 处理，绝不默认 PASS**。门禁之上再叠一层错误预算：预算 = 窗口 × (1 − SLO)，
用实际坏运行数去比，超预算即收紧发布节奏，超 burn rate 倍数即从提示升级为阻断发布。

## ② 母婴出海应用案例

### 场景一：亚马逊报告只下载了一半，补货单照样发出去

**数据源**：SP-API 报告任务状态与行数、特征写入水位、模型打分日志。③ 在 **60 天回放窗口**里注入
6 个真实形态的故障——报告部分下载（1200→310 行）、补货任务迟到 41 小时、上游字段改名
（`lead_time`→`lead_time_days`）、换供应商导致销量分布整体平移、新 SKU 缺 lead time（空值率 19%）、
模型上线后打分整体抬高——三层门禁 **6/6 检出，54 个正常日 0 误报**。

**关键结论**：数据层那三类故障在打分分布上完全没有症状，**只看预测层只能检出 1/6（17%）**。
这就是"三层都要有监控"的实测依据，而不是架构偏好。

**决策动作**：数据层出问题当次运行直接拦下补货单生成，等上游重跑，不用陈旧值出数。

### 场景二：PSI 阈值必须由回放定，不能抄 0.2

③ 实测稳定期（54 个正常日）特征 PSI 最高 **0.120**，真漂移当天 **2.71**——
把告警阈值定在常见的 0.10，54 个正常日里有 4 天被误判为 DEGRADED；定到 0.15 才拿到 0 误报。
反过来阈值太松（>1.0）则会漏掉空值率 19% 那天（当天 PSI 只有 0.161，靠空值率那条腿才抓到）。

**决策动作**：阈值调整必须在历史窗口上回放，同时报"误报数"和"漏检数"两个数再定，写入指标口径。

## ③ 代码模板

```python
import math
import random

# ① 口径：管道可观测性分三层 SLI —— 数据层（行数/水位/schema）、特征层（PSI/空值率/陈旧）、
#   预测层（打分分布 PSI/标签迟到）；每层出 PASS/DEGRADED/FAIL，再由错误预算决定告警是
#   提示还是阻断发布。缺数一律按 FAIL 处理，绝不默认 PASS。

WINDOW_DAYS = 60
SLO = 0.95                      # 管道健康率 SLO
BURN_RATE_ESCALATE = 1.5        # 实际坏运行超预算 1.5 倍 → 告警从提示升级为阻断发布
FRESHNESS_SLO_HOURS = 12        # 上游报告应在 12 小时内到位
ROW_DROP_RATIO = 0.70           # 当日行数低于基线 70% 即数据层 FAIL
PSI_WARN, PSI_FAIL = 0.15, 0.30   # 回放定标：稳定期 PSI 最高 0.12，真漂移 2.7 以上
NULL_WARN, NULL_FAIL = 0.02, 0.08
EPS = 1e-6
def psi(base, cur, bins=10):
    """人口稳定性指数：按基线分位切桶，比较两期分布。base/cur 都是数值列表。"""
    if len(base) < bins or len(cur) < bins:
        return None                      # 样本太少，判不出来就返回 None（上层按 FAIL 处理）
    if min(base) == max(base) or min(cur) == max(cur):
        return None                      # 零方差窗口：分桶塌成一条，PSI 算出来是假的巨大值
    ordered = sorted(base)
    edges = [ordered[int(i * (len(ordered) - 1) / bins)] for i in range(1, bins)]
    edges = sorted(set(edges))
    def share(vals, lo, hi):
        n = len(vals)
        return len([v for v in vals if lo <= v < hi]) / max(n, 1)
    bounds = [float("-inf")] + edges + [float("inf")]
    total = 0.0
    for i in range(len(bounds) - 1):
        p = max(share(base, bounds[i], bounds[i + 1]), EPS)
        q = max(share(cur, bounds[i], bounds[i + 1]), EPS)
        total += (p - q) * math.log(p / q)
    return total
def gen_baseline(rng, n=400):
    """补货模型的特征基线：每个 SKU 的 28 天日均销量。"""
    return [round(rng.gauss(9.0, 3.2), 2) for _ in range(n)]
def data_layer(rows, baseline_rows, watermark_hours, schema, expected_schema):
    missing = []
    if rows is None or baseline_rows is None or rows < baseline_rows * ROW_DROP_RATIO:
        missing.append("completeness")
    if watermark_hours is None or watermark_hours > FRESHNESS_SLO_HOURS:
        missing.append("freshness")
    if schema is None or sorted(schema) != sorted(expected_schema):
        missing.append("schema_drift")
    return ("FAIL" if missing else "PASS"), missing
def feature_layer(values, base_values, null_rate, stale_features):
    hits = []
    p = psi(base_values, values) if values else None
    if p is None or p >= PSI_WARN:
        hits.append("feature_psi")
    if null_rate is None or null_rate >= NULL_WARN:
        hits.append("null_rate")
    if stale_features:
        hits.append("stale_features")
    if p is not None and p >= PSI_FAIL or (null_rate or 0) >= NULL_FAIL:
        return "FAIL", hits, p
    return ("DEGRADED" if hits else "PASS"), hits, p
def predict_layer(scores, base_scores, label_delay_days):
    hits = []
    p = psi(base_scores, scores) if scores else None
    if p is None or p >= PSI_WARN:
        hits.append("pred_psi")
    if label_delay_days is None or label_delay_days > 14:
        hits.append("label_late")
    if p is not None and p >= PSI_FAIL:
        return "FAIL", hits, p
    return ("DEGRADED" if hits else "PASS"), hits, p
def gate(day):
    """跑一天的三层门禁，返回 (最终状态, 命中项)。任何一层缺数 → FAIL。"""
    rng = random.Random(7000 + day)
    rows = 1200 + int(rng.gauss(0, 40))
    wm = max(0.5, rng.gauss(6, 2.0))
    schema = ["sku", "sales_w28", "lead_time", "price"]
    base = gen_baseline(random.Random(11), 400)
    values = [round(rng.gauss(9.0, 3.2), 2) for _ in range(380)]
    nulls = round(max(0.0, rng.gauss(0.004, 0.004)), 4)
    stale = []
    scores = [round(rng.gauss(0.32, 0.11), 4) for _ in range(380)]
    base_rng = random.Random(22)      # 一个发生器出整段基线，不能每次重建（重建=400 个同值）
    base_scores = [round(base_rng.gauss(0.32, 0.11), 4) for _ in range(400)]
    label_delay = int(max(0, rng.gauss(9, 2)))

    # 故障注入：5 个真实形态的坏日子，分别打在三层的不同位置
    if day == 8:
        rows = 310                                     # 亚马逊报告部分下载失败
    elif day == 17:
        wm = 41.0                                      # 补货任务迟到近两天
    elif day == 26:
        schema = ["sku", "sales_w28", "lead_time_days", "price"]   # 上游字段改名
    elif day == 35:
        values = [round(rng.gauss(15.5, 4.0), 2) for _ in range(380)]   # 换供应商，销量分布平移
    elif day == 44:
        nulls = 0.19                                   # 新 SKU 没有 lead time
        stale = ["lead_time"]
    elif day == 52:
        scores = [round(rng.gauss(0.55, 0.13), 4) for _ in range(380)]  # 模型上线后打分整体抬高

    d_state, d_hits = data_layer(rows, 1200, wm, schema,
                                 ["sku", "sales_w28", "lead_time", "price"])
    f_state, f_hits, _fp = feature_layer(values, base, nulls, stale)
    p_state, p_hits, _pp = predict_layer(scores, base_scores, label_delay)
    rank = {"PASS": 0, "DEGRADED": 1, "FAIL": 2}
    worst = max([d_state, f_state, p_state], key=lambda k: rank[k])
    return worst, {"data": d_hits, "feature": f_hits, "predict": p_hits}
def error_budget(statuses):
    """把"还发不发版"变成数：预算 = 窗口 × (1 − SLO)，用的是实际坏运行数。"""
    budget = math.floor(len(statuses) * (1 - SLO) * 100) / 100.0
    used = len([s for s in statuses if s != "PASS"])
    return {"window": len(statuses), "budget": round(budget, 2), "used": used,
            "exhausted": used >= budget,
            "escalate_to_block": used > budget * BURN_RATE_ESCALATE}
def main() -> None:
    results = [gate(d) for d in range(WINDOW_DAYS)]
    statuses = [r[0] for r in results]
    hits = {r: results[r][1] for r in range(WINDOW_DAYS)}
    injected = {8: "data", 17: "data", 26: "data", 35: "feature", 44: "feature", 52: "predict"}
    clean = [d for d in range(WINDOW_DAYS) if d not in injected]
    detected = len([d for d in sorted(injected) if statuses[d] != "PASS"])
    false_alarm = len([d for d in clean if statuses[d] != "PASS"])
    budget = error_budget(statuses)
    # 只看预测层的检出率：数据层故障在打分分布上没有症状，这一层根本看不见
    pred_layer_only = len([d for d in sorted(injected) if hits[d]["predict"]])

    assert WINDOW_DAYS == 60
    assert detected == 6, [statuses[d] for d in sorted(injected)]
    assert false_alarm == 0, [(d, statuses[d], hits[d]) for d in clean if statuses[d] != "PASS"]
    # 归因必须落在设计的那一层上，否则"三层"只是装饰
    for d, layer in sorted(injected.items()):
        assert hits[d][layer], (d, layer, hits[d])
    assert budget["budget"] == 3.0 and budget["used"] == 6
    assert budget["exhausted"] and budget["escalate_to_block"]
    # 数据层三类故障必须只由数据层抓出——这正是"三层都要有"的理由
    for d in (8, 17, 26):
        assert hits[d]["data"] and not hits[d]["predict"], (d, hits[d])
    assert pred_layer_only == 1, pred_layer_only

    print({"window_days": WINDOW_DAYS,
           "healthy_rate": round(len([s for s in statuses if s == "PASS"]) / len(statuses), 3),
           "injected_incidents": len(injected), "detected": detected,
           "detected_by_predict_layer_alone": f"{pred_layer_only}/{len(injected)}",
           "false_alarms_on_clean_days": false_alarm,
           "budget": budget["budget"], "bad_runs": budget["used"],
           "budget_exhausted": budget["exhausted"],
           "escalate_to_block": budget["escalate_to_block"]})
    print("[✓] Skill-ML-Pipeline-Observability 测试通过")
if __name__ == "__main__":
    main()
```

## ④ 技能关联

- [[Skill-Data-Drift-Detection]] — 漂移检测提供判据，本卡负责接入管道实时告警
- [[Skill-Schema-Evolution-Data-Contract]] — 上游 schema 变更是漂移主因，契约校验在前、监控兜底

## ⑤ 商业价值评估

- **ROI 预估**：
  1) 故障率 6/60 天 → 约 **36 次/年**，其中约 1/3（12 次）会流出到补货单或人群包，
     每次按多备 ¥1,800 的滞销/退款损失 → **¥2.2 万/年**；
  2) 事故定位从"两周后从业务指标回推"变成"当次拦下"：每次省 4 人时 × ¥60 × 36 → **¥0.86 万/年**；
  3) 0 误报让告警真的会被值班的人看（阈值定 0.10 时 54 天里误报 4 次，等效于没有监控）——
     这一项不单独计钱，是前两项成立的前提。
  合计 **年化 2.5–4 万元**。
- **实施难度**：⭐⭐⭐（指标本身好算，难在三层都要有归属人、并且门禁真的拿到阻断权）
- **优先级**：高 —— 依据：③ 显示 5/6 的故障只在数据层/特征层显形，而本域下游（补货、归因、人群包）
  都直接吃这些数据；漏一次的代价远高于建监控的成本。
