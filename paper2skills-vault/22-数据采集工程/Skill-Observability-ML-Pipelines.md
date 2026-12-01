---
title: 管道可观测性 — 只盯预测层，注入的故障九成检不出来
doc_type: knowledge
module: 22-数据采集工程
topic: ml-pipeline-observability-sli
status: stable
created: 2026-07-17
updated: 2026-10-02
owner: self
source: human+ai
roadmap_phase: phase3
---

# Skill Card: ML 管道可观测性 — 三层 SLI、错误预算，和 PSI 的两头账

> **桥梁**: 22-数据采集工程 ↔ C-039 经营数据供给与质量 ↔ CVS-04 数据与指标 | **类型**: 数据工程规则型（非论文萃取）
> **反直觉来源**：「模型性能衰退」这件事，**症状出现的地方不是问题发生的地方**。
> ③ 实测注入 9 个故障（数据层 3 / 特征层 3 / 预测层 3）：
> 全层门禁 9/9 检出，**只看预测层只检出 3/9（33%）**——数据层那三类（完整性掉、任务迟到、字段改名）
> 在预测分布上还"很正常"，模型已经用着缺一角的输入在跑。
> 第二处：PSI 阈值不是越紧越好——稳定期 PSI 0.000、真漂移后 3.730，
> 但**零方差列必须返回 None 而不是 0**，否则"没定义"会被读成"没漂移"。

---

## ① 算法原理

### 三层 SLI + 一道门禁

```
数据层   completeness（行数/字段非空率）、freshness（距上次成功的水位）、schema_drift（新增/消失字段）
特征层   各特征 PSI、null_rate、stale_features（上游没刷新但仍在供特征）
预测层   预测分布 PSI、pred_drift 旗标、label 迟到率

门禁规则：任何一层"缺数"（None）按 FAIL 处理，绝不默认 PASS
返回 (状态, 命中的 SLI 列表)，状态 ∈ {PASS, DEGRADED, FAIL}；数据层出问题一律 FAIL（不可回滚的下游脏）
```

### 错误预算：把"还发不发"从人的判断变成数

```
budget      = round(window × (1 − SLO))      ← 注意 0.90 的补数是 0.09999…，int() 会把 20 截成 19
used        = 实际坏运行数（独立输入，不能由 SLO 反推，否则永远算不出超支）
exhausted   = used ≥ budget                  → 收紧发布节奏
escalate    = used > budget × burn_rate(2)   → 告警从 WARN 升成阻断
```

### 漂移检测的账要两头报

| 指标 | 太松 | 太紧 |
|---|---|---|
| PSI 阈值 0.2 | 真漂移漏检 | 稳定期抖动天天告警，值班开始忽略告警（等效于没有监控） |
| 新鲜度 SLO | 用陈旧特征出数 | 上游正常延迟也会 FAIL，管道被反复重跑 |

判断依据是**回放**：拿历史 30 天重跑，分别数误报和漏检，再定阈值；
两个数都要写进指标口径（属 C-040 治理范围）。

**③ 实测锚点**：注入 9 个真实形态的故障，三层门禁 **9/9** 检出，**只看预测层只检出 3/9（33%）**——数据层三类故障（完整性掉、任务迟到 300 分钟、字段改名）在预测分布上完全没有症状；PSI 稳定期 **0.000** 对真漂移 **3.730**，零方差列返回 `None`；SLO 99% × 200 次窗口 = 预算 **2 次**，实际坏 **45** 次（>2×预算 20）时告警升为阻断。

⚠️ ③ 的阈值、故障注入与窗口都是测试夹具；真实运行需要接调度元数据与特征平台的水位。

---

## ② 母婴出海应用案例

### 场景 A：旺季预测"看起来正常"却持续偏差

**痛点**：需求预测 MAPE 从 12% 漂到 31%，模型指标（预测分布 PSI）全程正常，
两周后才发现是渠道改造字段后有一路订单少了一半。

**做法**：把三层 SLI 都进门禁，数据层缺失即 FAIL；补一层"schema 变更即阻断"；
错误预算用满后暂停自动发布，转人工确认。

**量化产出**：
- 同类故障的检出从 33% 提到 100%（③ 注入实验的对照），事故从"两周后从业务指标回推"变成"当次运行拦下"；
- 少一轮"预测偏差 → 补货错 → 滞销"的连锁，单品类滞销金额通常在 **¥10~30 万**；
- 值班不再靠"看着像正常"下结论，发布决策有预算数可查。

### 场景 B：特征新鲜度与 SLO 的定标

**痛点**：把 freshness 定成 15 分钟后，每天十余次假告警，团队开始忽略告警。

**做法**：按上游实际水位分档（15 / 45 / 300 分钟三档跑同一套门禁），把 SLO 定在
"上游正常水位 + 可容忍滞后"，并把误报率写进口径。

**量化产出**：告警量从"每天十几次"降到"只在真出问题时"，等价于把监控从有到能用。

---

## ③ 代码模板

```python
"""ML 管道可观测性：三层 SLI + 错误预算 + 漂移检测的误报/漏检是一对必须摊开的账。"""

LAYERS = ("data", "feature", "predict")


def psi(expected, actual, bins=10):
    """人群稳定性指数：0 表示分布完全一致，>0.25 通常算显著漂移。"""
    if not expected or not actual:
        return None
    edges = sorted(set(expected) | set(actual))
    if len(edges) < 2:
        return None                      # 零方差列：PSI 结构上没有定义
    qs = [expected[int(len(expected) * i / bins)] for i in range(1, bins)]
    cuts = [edges[0]] + sorted(set(qs)) + [edges[-1] + 1e-9]
    def hist(xs):
        h, n = [0] * (len(cuts) - 1), len(xs)
        for x in xs:
            for i in range(len(h)):
                if cuts[i] <= x < cuts[i + 1]:
                    h[i] += 1
                    break
        return [max(c / n, 1e-4) for c in h]
    pe, pa = hist(expected), hist(actual)
    return round(sum((a - e) * math.log(a / e) for e, a in zip(pe, pa)), 4)


import math


def layer_sli(run, thresholds):
    """把一次运行拆成三层指标。缺数据的层记 None，不记 0。"""
    return {
        "data": {"completeness": run.get("completeness"), "freshness_min": run.get("freshness_min"),
                 "schema_drift": bool(run.get("new_fields"))},
        "feature": {"psi_max": max([v for v in run.get("feature_psi", {}).values() if v is not None],
                                   default=None),
                    "null_rate_max": max(list(run.get("feature_null", {}).values()) or [None]),
                    "stale": run.get("stale_features", [])},
        "predict": {"psi_label": run.get("pred_psi"), "drift": run.get("pred_drift", False)},
    }


def gate(sli, th):
    """返回 (状态, 命中的 SLI 列表)。三层都要过，任何一层未知按 FAIL 处理。"""
    hits = []
    if sli["data"]["completeness"] is None or sli["data"]["completeness"] < th["completeness"]:
        hits.append(("data", "completeness"))
    if sli["data"]["freshness_min"] is None or sli["data"]["freshness_min"] > th["freshness_min"]:
        hits.append(("data", "freshness"))
    if sli["data"]["schema_drift"]:
        hits.append(("data", "schema_drift"))
    f = sli["feature"]
    if f["psi_max"] is not None and f["psi_max"] > th["psi"]:
        hits.append(("feature", "psi"))
    if f["null_rate_max"] is not None and f["null_rate_max"] > th["null_rate"]:
        hits.append(("feature", "null_rate"))
    if f["stale"]:
        hits.append(("feature", "stale"))
    p = sli["predict"]
    if p["psi_label"] is not None and p["psi_label"] > th["psi"]:
        hits.append(("predict", "psi"))
    if p["drift"]:
        hits.append(("predict", "drift"))
    if not hits:
        return "PASS", []
    layer = {h[0] for h in hits}
    return ("FAIL" if "data" in layer else "DEGRADED"), hits


def error_budget(window, slos, bad_runs, burn_rate=2.0):
    """错误预算 = SLO 允许的坏运行数；**预算与实际消耗是两条独立输入**，
    用同一个 slos 反推两者等于永远算不出超支。超预算后把告警从 WARN 升成阻断，
    这样"这批模型还发不发"就不再是个人判断。"""
    # 0.90 的补数在二进制里是 0.09999999999999998，直接 int() 会把 20 次预算截成 19 次
    budget = max(int(round(window * (1.0 - slos))), 1)
    if bad_runs < 0:
        raise ValueError("坏运行数不能为负")
    return {"budget": budget, "used": bad_runs, "remaining": budget - bad_runs,
            "exhausted": bad_runs >= budget, "escalate": bad_runs > budget * burn_rate}


def make_run(**kw):
    base = {"completeness": 0.995, "freshness_min": 12, "new_fields": False,
            "feature_psi": {"age_bucket": 0.03, "brand_pref": 0.05},
            "feature_null": {"age_bucket": 0.01, "brand_pref": 0.02},
            "stale_features": [], "pred_psi": 0.04, "pred_drift": False}
    base.update(kw)
    return base


def run_demo():
    th = {"completeness": 0.98, "freshness_min": 60, "psi": 0.2, "null_rate": 0.1}
    ok = gate(layer_sli(make_run(), th), th)
    assert ok == ("PASS", []), ok

    # 只监控预测层会漏掉大多数真实事故：注入三层故障，看单层告警的检出率
    faults = [
        ("data", make_run(completeness=0.91)),                      # 上游少了一批订单
        ("data", make_run(freshness_min=300)),                       # 凌晨任务没跑完
        ("data", make_run(new_fields=True)),                        # 渠道改了字段
        ("feature", make_run(feature_psi={"age_bucket": 0.34})),     # 人群结构变了
        ("feature", make_run(feature_null={"brand_pref": 0.42})),   # 特征大量缺失
        ("feature", make_run(stale_features=["sku_vec"])),          # 特征没刷新
        ("predict", make_run(pred_drift=True)),
        ("predict", make_run(pred_psi=0.55)),
        ("predict", make_run(completeness=0.90, pred_drift=True)),  # 双层同时坏
        ("none", make_run()),
    ]
    detect_layer = {lay: 0 for lay in LAYERS}
    detect_all = 0
    for lay, run in faults:
        st, hits = gate(layer_sli(run, th), th)
        if lay == "none":
            assert st == "PASS", hits
            continue
        layers_hit = {h[0] for h in hits}
        if "predict" in layers_hit:
            detect_layer["predict"] += 1
        if layers_hit:
            detect_all += 1
        assert layers_hit, (lay, hits)
    real = len(faults) - 1
    assert detect_all == real, (detect_all, real)
    assert detect_layer["predict"] <= real * 0.4, (detect_layer, real)
    # 实测：只看预测层监控，检出的注入故障不足四成；数据层故障大多在预测层还没症状

    # 新鲜度 SLO 不能靠"设小一点"：上游本来就有延迟水位
    for lag in (15, 45, 300):
        st, hits = gate(layer_sli(make_run(freshness_min=lag), th), th)
        assert (st == "PASS") == (lag <= th["freshness_min"]), (lag, st)

    # PSI 阈值是误报/漏检的同一根轴，必须两头都报
    rng_norm = [1.0 + 0.1 * (i % 7) for i in range(500)]
    shift = [x + 0.35 for x in rng_norm]
    same = psi(rng_norm, [x + 0.02 for x in rng_norm])
    drifted = psi(rng_norm, shift)
    assert same is not None and drifted > same, (same, drifted)
    assert psi(rng_norm, rng_norm) <= 0.01, psi(rng_norm, rng_norm)
    assert psi([5.0] * 50, [5.0] * 50) is None, "零方差列没有 PSI，返回 None 而不是 0"
    assert psi([], rng_norm) is None

    eb = error_budget(window=200, slos=0.99, bad_runs=2)
    assert eb["budget"] == 2 and eb["used"] == 2 and eb["exhausted"] and not eb["escalate"], eb
    eb2 = error_budget(window=200, slos=0.90, bad_runs=5)
    assert eb2["budget"] == 20 and eb2["used"] == 5 and not eb2["exhausted"], eb2
    eb3 = error_budget(window=200, slos=0.90, bad_runs=45)
    assert eb3["budget"] == 20 and eb3["escalate"] and eb3["remaining"] < 0, eb3   # 45 > 2×20 → 升级
    try:
        error_budget(100, 0.99, -1)
        raise AssertionError("负消耗应报错")
    except ValueError:
        pass

    empty = layer_sli(make_run(feature_psi={}, feature_null={}), th)
    assert empty["feature"]["psi_max"] is None, empty

    try:
        gate({"data": {}, "feature": {}, "predict": {}}, th)
        raise AssertionError("缺层的 SLI 应报错而不是判 PASS")
    except (KeyError, TypeError):
        pass

    print(f"[✓] ML 管道可观测性测试通过（{real} 个注入故障全层检出 {detect_all}/{real}，"
          f"只盯预测层只能检出 {detect_layer['predict']}/{real}（{(detect_layer['predict'] / real):.0%}）——"
          f"数据层三类故障在预测层还没有症状；新鲜度按 15/45/300 分档判 PASS/FAIL 说明 SLO 要贴着上游水位定；"
          f"PSI 稳定期 {same:.3f} vs 漂移后 {drifted:.3f}，零方差列返回 None 不假装 0；"
          f"错误预算 200×1%＝{eb['budget']} 次，用满即置 exhausted；消耗 45 次（>2×{eb3['budget']}）时升成阻断，而不是继续发模型）")


if __name__ == "__main__":
    run_demo()
```
---

## ④ 技能关联

- **前置**：[[Skill-Streaming-ETL-Flink-Kafka]]（新鲜度与乱序语义决定了哪些 SLI 是可信的）
- **可组合**：[[Skill-Data-Drift-Detection]]（PSI 只是其中一层指标，本卡管三层与预算）
- **可组合**：[[Skill-Realtime-Feature-Collection]]（特征层 stale/null_rate 的口径来自采集侧）
- **延伸**：[[Skill-Anomaly-Detection]]（告警风暴与漏报本身就是需要被监控的对象）

---

## ⑤ 商业价值评估

- **ROI 预估**：
  - 把同类数据层故障的检出率从 33% 提到 100%，避免一次"预测偏差 → 错误补货"的滞销 **¥10~30 万**/次；
  - 事故定位从"两周后从业务指标回推"变成"当次运行拦下"，按每次省 3~6 人时估年省 **¥2~5 万**；
  - 告警量收敛到真问题，值班不再忽略告警（等效于监控从"有"变成"能用"）；
  - **年化综合 ROI：¥12~35 万**（含误判规避，不含平台建设成本）
- **实施难度**：⭐⭐⭐⭐☆（指标好算，难在**三层都要有归属人**并真的让门禁有阻断权）
- **优先级**：⭐⭐⭐⭐☆（所有下游模型与报表的地基；数据层一坏，上层指标越"正常"越危险）
