---
title: RAG 生产可观测性 — 综合分 0.90 的健康看板，可能正盖着忠实度 0.30
doc_type: knowledge
module: 16-智能体工程
topic: rag-production-observability
status: stable
created: 2026-07-17
updated: 2026-10-04
owner: self
source: human+ai
roadmap_phase: phase3
---

# Skill Card: RAG 生产可观测性 — 一个综合分不够，必须有独立硬底线

> **依据**：指标口径由本卡自定义（检索/生成/系统/业务四维 + 硬底线），不声称符合任何外部标准或认证
> **桥梁**: 16-智能体工程 ↔ CVS-04 Release与运行保障（能力供给件）| **类型**: 业务规则型（非论文萃取）
> **反直觉来源**：加权平均会把致命短板平均掉 —— ③ 实测：检索全 0，把检索权重压到 0.15 后总分仍有
> **0.8475**（看着健康）；忠实度只有 **0.30** 时总分 **0.8994**，也是"健康"数字。两个都会漏过综合分闸门，
> 只能靠**独立硬底线**拦住。延迟归一化用固定 band：p95 2500ms → **0.4688**。

---

## ① 算法原理

核心是把「一个综合分」拆成四类**可复算子分**再加一条**独立硬底线**，让 RAG 上线后的健康判断从
"盯一个仪表盘数字"变成"哪一维坏了就一定能定位"。综合分
`O_RAG = α·Q_retrieval + β·Q_generation + γ·P_system + δ·M_business`，四维各自先归一化到 [0,1] 再加权。
但这条公式有三个必须显式处理的陷阱，否则高分是假的。

**陷阱一：加权平均会把致命短板平均掉。** ③ 实测：检索命中率、MRR、上下文精度全为 0（检索完全失效），
只要其余三维拉满、且把检索权重从 0.30 压到 0.15，总分仍是 **0.8475**，稳稳越过 0.75 的整体阈值，
看板上写着"健康"。这类"总分绿、单维红"的掩盖只能靠**硬底线**（任一维 < floor 直接 FAIL）兜住；
同一套指标换回默认权重总分掉到 **0.6975**，说明权重只是呈现口径，**不能当修复手段**。

**陷阱二：安全关键维不能被权重稀释。** ③ 实测：检索 0.969、系统 0.995、业务 1.0，而生成的
**忠实度只有 0.30**（生成子分 0.55），加权总分仍有 **0.8994** —— 又一个"看着健康"的数字，
但忠实度低于 0.70 硬底线（生成子分 0.55 同样低于 0.70），整体判 FAIL。母婴场景里，忠实度不是
"质量小跌"而是合规事故：一句错的月龄、成分或用量建议就是安全/合规问题，必须走独立闸门，
而不是和延迟、业务指标放进同一个加权和里互相抵消。

**陷阱三：归一化区间是策略参数，不能自适应。** 延迟必须按固定 band 折算（target 800ms 得 1 分、
worst 4000ms 得 0 分）：③ 实测 p95 = 2500ms → **0.4688**。若改成像"除以当批最大观测延迟"这种
自适应口径，同一个 2500ms 会因为当批流量不同算出 **0.375**（max=4000）或 **0.1667**（max=3000），
**同一系统的分数随噪声漂移**，跨天对比失效。所以区间要写死并版本化。

**四维怎么算（本卡口径）**：检索维不看单一指标（单看 hit_rate 会被"多召回一堆无关块"骗过），
取 `0.5·hit_rate + 0.3·MRR + 0.2·context_precision`；生成维取 `0.5·faithfulness + 0.5·answer_relevance`
（RAGAS 式命名）；系统维 `0.4·延迟 + 0.35·可用率 + 0.25·错误率`，越小越好的项走 lower-better band、
越大越好的项走 higher-better band；业务维如一次解决率按 0.30→0.85 的 band 折算。

**边界与口径**：判据是 `>=`，恰好卡在底线上算达标（③ 断言 `q_retrieval(0.60,0.60,0.60) == 0.60` 通过）。
业务维 `M_business`（一次解决率/转人工率）天然滞后，因此**只进总分与趋势，不作实时闸门**。
健康态参考值：四维全在底线上方时总分 **0.9662**、整体 PASS。⚠️ 真实阈值、权重与平台口径须由
运营/数据责任方维护并版本化，本卡代码是检查器，不构成 SLA 承诺。

---

## ② 母婴出海应用案例

### 场景 A：母婴知识库问答（成分/喂养/售后政策）—— 检索失效被总分掩盖

**业务问题**：母婴跨境店铺用 RAG 做售前咨询（奶粉段位、辅食过敏原、退换货政策）。某次索引重建后
检索层静默失效、召回全空，模型只能凭参数回答；但延迟更快、可用率更高、一次解决率还没掉，
**综合分反而涨了** —— 如果只盯总分，这次事故不会被发现。

**数据要求**：每次请求记录 `hit_rate / MRR / context_precision`、`faithfulness / answer_relevance`、
`p95_latency_ms / availability / error_rate`，以及批次级 `containment_rate`（一次解决率）。

**做法**：用 ③ 的 `evaluate` 先算四维子分，再同时看**加权总分**与**硬底线**。实测：检索全 0、
其余拉满、检索权重 0.15 时总分 **0.8475** 仍"健康"，但检索维 0 < 0.60 硬底线 → FAIL，
事故在闸门处被拦下，而不是等差评反馈。

**预期产出（量化）**：同一批指标，默认权重总分 **0.6975**、压权后 **0.8475**，两次都 FAIL（是硬底线
在拦，不是总分）；检索维实测 **0.0**。

**业务价值**：把"检索静默失效"从事后差评/退货动因，前移到上线前的部署门禁；母婴品类的大促咨询
高峰里，一次检索失效会成比例地放大"答非所问→转人工→流失"。

### 场景 B：月龄与成分建议的幻觉 —— 忠实度必须走独立硬底线

**业务问题**：RAG 给出的月龄/用量/成分建议一旦偏离知识库原文（例如把 6 月龄说成 4 月龄、把某
过敏原标成"安全"），在母婴场景是**安全与合规事故**，不是"质量小跌"。而它的检索、系统、业务三维
可以同时很好看。

**数据要求**：`faithfulness`（回答有多少可追溯到检索上下文）与 `answer_relevance`；这两项通常由
离线评测批或人工抽检回填，与实时系统指标分开采集。

**做法**：把 `faithfulness` 也设成一条独立底线（0.70），并让生成子分同样受底线约束。实测：
检索 0.969 / 系统 0.995 / 业务 1.0，忠实度 **0.30**、生成子分 **0.55**，加权总分高达 **0.8994** ——
若只看综合分会被判"健康"；加硬底线后整体 FAIL。把生成权重从 0.20 抬到 0.45，总分降到 **0.7904**，
但**判定不变**（仍是 FAIL）—— 证明权重只改呈现，改不动硬底线。

**预期产出（量化）**：忠实度 **0.30**（底线 0.70）、生成子分 **0.55**，`breaches = [generation, faithfulness]`。

**业务价值**：把"幻觉成本"这类尾部风险，从"出了事再排查"变成"忠实度掉线即红灯"，降低下架/投诉/
法务处置的概率；对母婴跨境而言，事故的期望损失远高于一次人工复核成本。

---

## ③ 代码模板

```python
"""RAG 生产可观测性：把「一个综合分」拆成四路可复算子分 + 独立硬底线。

三条最容易被综合分掩盖的规则：
  1) 加权平均会把致命短板平均掉——某一维为 0 时，只要其余维够高、权重够偏，总分仍然"健康"。
  2) 安全关键维（生成忠实度）必须走**独立硬底线**，不能被权重稀释。母婴场景里一句错的
     月龄/成分建议是合规事故，不是"质量小跌"。
  3) 每个子分的归一化区间是**策略参数**（固定写死），不能随当批流量自适应，否则同一个系统
     分数会随流量漂移——同一套指标，区间一改结论就翻。
"""

WEIGHTS = {"retrieval": 0.30, "generation": 0.20, "system": 0.25, "business": 0.25}
# 被"调绿"的权重：把检索维压到 0.15，短线看总分更漂亮，但它治不了检索为空
WEIGHTS_MASKED = {"retrieval": 0.15, "generation": 0.30, "system": 0.25, "business": 0.30}
# 生成权重加大的安全策略：总分显著下移，但硬底线判定完全不变
WEIGHTS_SAFETY = {"retrieval": 0.20, "generation": 0.45, "system": 0.175, "business": 0.175}

OVERALL_FLOOR = 0.75
# 硬底线：任一维（含 faithfulness）低于 floor 即整体 FAIL，与加权总分无关
FLOORS = {"retrieval": 0.60, "generation": 0.70, "system": 0.80, "business": 0.50,
          "faithfulness": 0.70}


def _clamp(x, lo=0.0, hi=1.0):
    return max(lo, min(hi, x))


def _band_lower_better(value, target, worst):
    # 越小越好（如延迟/错误率）：target 得 1 分，worst 得 0 分，线性
    return _clamp((worst - value) / (worst - target))


def _band_higher_better(value, worst, target):
    # 越大越好（如可用率）：worst 得 0 分，target 得 1 分，线性
    return _clamp((value - worst) / (target - worst))


def q_retrieval(hit_rate, mrr, context_precision):
    # 检索质量不能只用一个指标：单看 hit_rate 可以被"多召回一堆无关块"骗过
    return 0.5 * hit_rate + 0.3 * mrr + 0.2 * context_precision


def q_generation(faithfulness, answer_relevance):
    return 0.5 * faithfulness + 0.5 * answer_relevance


def latency_score(p95_latency_ms, target=800.0, worst=4000.0):
    return _band_lower_better(p95_latency_ms, target, worst)


def p_system(p95_latency_ms, availability, error_rate,
             latency_target=800.0, latency_worst=4000.0):
    lat = _band_lower_better(p95_latency_ms, latency_target, latency_worst)
    avail = _band_higher_better(availability, worst=0.90, target=0.999)
    err = _band_lower_better(error_rate, target=0.0, worst=0.05)
    return 0.4 * lat + 0.35 * avail + 0.25 * err


def m_business(containment_rate, worst=0.30, target=0.85):
    # 业务指标滞后：反映的是"这批答案有没有真正省掉人工"，不作实时闸门
    return _band_higher_better(containment_rate, worst=worst, target=target)


def evaluate(metrics, weights=WEIGHTS):
    qr = q_retrieval(metrics["hit_rate"], metrics["mrr"], metrics["context_precision"])
    qg = q_generation(metrics["faithfulness"], metrics["answer_relevance"])
    ps = p_system(metrics["p95_latency_ms"], metrics["availability"], metrics["error_rate"])
    mb = m_business(metrics["containment_rate"])
    composite = (weights["retrieval"] * qr + weights["generation"] * qg
                 + weights["system"] * ps + weights["business"] * mb)
    subs = {"retrieval": qr, "generation": qg, "system": ps, "business": mb,
            "faithfulness": metrics["faithfulness"]}
    breaches = [k for k, floor in FLOORS.items() if subs[k] < floor]
    passed = (not breaches) and composite >= OVERALL_FLOOR
    return {"composite": round(composite, 4), "subs": {k: round(v, 4) for k, v in subs.items()},
            "breaches": breaches, "pass": passed}


def run_demo():
    # 陷阱一：加权平均会把致命短板平均掉——检索全 0，总分仍"健康"
    dead_retrieval = {"hit_rate": 0.0, "mrr": 0.0, "context_precision": 0.0,
                      "faithfulness": 1.0, "answer_relevance": 1.0,
                      "p95_latency_ms": 700.0, "availability": 0.9995, "error_rate": 0.002,
                      "containment_rate": 0.90}
    masked = evaluate(dead_retrieval, WEIGHTS_MASKED)
    assert masked["composite"] >= OVERALL_FLOOR, masked          # 总分 0.8475，看着没事
    assert masked["subs"]["retrieval"] == 0.0, masked
    assert masked["pass"] is False and "retrieval" in masked["breaches"], masked
    # 换回默认权重，同一套指标总分掉到 0.6975（0.15 的差距全在权重上）——权重不能当修复手段
    default_on_dead = evaluate(dead_retrieval, WEIGHTS)
    assert abs(default_on_dead["composite"] - 0.6975) < 1e-9, default_on_dead
    assert default_on_dead["pass"] is False, default_on_dead

    # 陷阱二：安全关键维必须走独立硬底线——忠实度 0.30 远低于 0.70，总分却有 0.8994
    unsafe = {"hit_rate": 0.98, "mrr": 0.95, "context_precision": 0.97,
              "faithfulness": 0.30, "answer_relevance": 0.80,
              "p95_latency_ms": 650.0, "availability": 0.9997, "error_rate": 0.001,
              "containment_rate": 0.90}
    u = evaluate(unsafe, WEIGHTS)
    assert u["composite"] >= 0.80, u                              # 0.8994，像"健康"
    assert u["subs"]["faithfulness"] == 0.30, u
    assert u["pass"] is False and "faithfulness" in u["breaches"], u
    # 加权重给生成维：总分被拉到 0.7904，但**判定不变**——权重只改呈现，不改硬底线
    u_safety = evaluate(unsafe, WEIGHTS_SAFETY)
    assert u_safety["composite"] < u["composite"], (u["composite"], u_safety["composite"])
    assert u_safety["pass"] is False and "faithfulness" in u_safety["breaches"], u_safety

    # 陷阱三：归一化区间是固定策略，不是自适应——延迟 band 必须复算得出来
    assert abs(latency_score(2500.0) - 0.4688) < 0.001, latency_score(2500.0)
    assert latency_score(700.0) == 1.0 and latency_score(4000.0) == 0.0, \
        (latency_score(700.0), latency_score(4000.0))
    # 同一个 p95 用"除以当批最大观测值"会随流量漂移：最大观测一变，分数就变
    drift_max4000 = (4000.0 - 2500.0) / 4000.0
    drift_max3000 = (3000.0 - 2500.0) / 3000.0
    assert abs(drift_max4000 - 0.375) < 1e-9 and abs(drift_max3000 - 1.0 / 6) < 1e-9, \
        (drift_max4000, drift_max3000)
    assert abs(drift_max4000 - drift_max3000) > 0.2, (drift_max4000, drift_max3000)

    # 边界：恰好卡在底线上是达标（判据是 >=）
    assert _band_lower_better(800.0, 800.0, 4000.0) == 1.0, "恰好 target 满分"
    assert q_retrieval(0.60, 0.60, 0.60) == 0.60, "三指标同分时恰等于 0.60 底线，达标"

    # 健康态：四维都在底线上方，总分 0.9662，整体 PASS
    healthy = {"hit_rate": 0.95, "mrr": 0.90, "context_precision": 0.92,
               "faithfulness": 0.96, "answer_relevance": 0.94,
               "p95_latency_ms": 700.0, "availability": 0.9995, "error_rate": 0.002,
               "containment_rate": 0.85}
    h = evaluate(healthy, WEIGHTS)
    assert h["pass"] is True and not h["breaches"], h
    assert abs(h["composite"] - 0.9662) < 0.001, h

    print("健康态     composite=%.4f pass=%s breaches=%s" % (
        h["composite"], h["pass"], h["breaches"]))
    print("幻觉态     composite=%.4f pass=%s breaches=%s（总分看着健康，忠实度仅 0.30）" % (
        u["composite"], u["pass"], u["breaches"]))
    print("检索为空   composite=%.4f pass=%s breaches=%s（权重压到 0.15 也救不回 0 分）" % (
        masked["composite"], masked["pass"], masked["breaches"]))
    print("延迟 band  p95=2500ms -> %.4f（target 800 / worst 4000 固定区间）" % latency_score(2500.0))
    print("[✓] Skill-RAG-Production-Observability 测试通过")


if __name__ == "__main__":
    run_demo()
```

---

## ④ 技能关联

- **前置**：[[Skill-RAGAS-RAG-Evaluation-Framework]]（本卡直接沿用它的 faithfulness / answer_relevance / context_precision 家族口径，把它从"离线评测指标"接成"生产上线闸门"）
- **前置**：[[Skill-Modular-RAG-Architecture]]（模块化 RAG 把检索、重排、生成拆成显式节点，本卡的四维子分正是按这些节点分别归因；没有显式模块边界就分不出"哪一维坏了"）
- **可组合**：[[Skill-Agent-Observability-Tracing]]（指标先要有 trace 才拿得到：每条链路的检索命中、延迟、错误率都靠调用链埋点采集，本卡是它的 RAG 专用判据层）
- **延伸**：[[Skill-Agent-SLO-Manager]]（把本卡的硬底线接到 SLO/错误预算上：忠实度掉线触发告警与回滚，而不是等运营在总分看板上肉眼发现）

---

## ⑤ 商业价值评估

- **ROI 预估（写成算式 + 口径）**：
  - 口径一（部署门禁前置一次检索失效）：检索层静默失效时，若靠人工/差评发现，平均处置 = 定位 + 重建索引 + 回归约 **2 人日**，按综合人力 **¥1,500/人日** 计 → `2 * 1500 = ¥3,000/次`；按每年 **3 次**这类可被闸门拦下的事故估 → `3 * 3000 ≈ ¥0.9 万/年`。
  - 口径二（合规/尾部风险）：一次月龄/成分幻觉引发的投诉、下架或法务应对，处置成本常在 **¥1~10 万**量级 —— 该项**不可精确估但不为零**，本卡不把它计入上面的年化数字（只作为硬底线存在的理由）。
  - 口径三（人工复核替代）：若能用忠实度红线替代部分全量抽检，按每周省 **2 小时**标注复核、**¥120/小时** 计 → `2 * 120 * 52 ≈ ¥1.25 万/年`；该项需接入真实抽检工时才能定量，**当前未验证**。
  - **年化综合 ROI（仅口径一，可验证部分）：≈ ¥0.9 万**；口径二、三为**未验证项**，不计入数字，避免把"口径"变成"结论"。
- **实施难度**：⭐⭐⭐☆☆（四个纯函数即可算分；真正的难点在**指标谁来采、阈值/权重谁来版本化维护**，以及忠实度评测的离线链路）
- **优先级**：⭐⭐⭐⭐☆（RAG 一旦上线就需要它来区分"真的健康"与"总分健康"；母婴场景的幻觉成本高，独立硬底线不是可选项）
- **评估依据**：③ 的真实 stdout（健康态 0.9662 PASS；幻觉态 0.8994 但忠实度 0.30 → FAIL；检索为空压权后 0.8475 仍 FAIL；延迟 band p95 2500ms → 0.4688）+ 本卡自定义的四维口径；ROI 口径一为可复算人力估算，口径二/三为已标注的未验证项。
