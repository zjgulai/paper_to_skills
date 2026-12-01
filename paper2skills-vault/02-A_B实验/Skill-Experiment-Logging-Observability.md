---
title: 实验日志与可观测性 — 同一份「无效」数据，注入 15% 重复上报后 p 从 0.6729 掉到 0.0011
doc_type: knowledge
module: 02-A_B实验
topic: experiment-logging-observability
status: stable
created: 2026-07-17
updated: 2026-10-04
owner: self
source: human+ai
roadmap_phase: phase3
---

# Skill Card: 实验日志与可观测性 — 实验数据链路的三道体检

> **依据**：判定口径（SRM 阈值 p<0.001、重复上报注入率 15%、宽限期 1800 秒）全部由本卡自定，
> 由 ③ 代码现场计算，不引用论文数值、不使用站点外指标。
> **桥梁**: 02-A_B实验 ↔ CVS-04 Release与运行保障（能力供给件） | **类型**: 业务规则型（非论文萃取）
> **反直觉来源**：一份**真实无效应**的数据，只要转化埋点被两条上报通道各记一次（15% 双计），
> 转化率从 **0.1008** 抬到 **0.1146**，双侧 p 从 **0.6729** 掉到 **0.0011**、z 从 **0.422** 涨到 **3.252**——
> 显著性是被「跑出来」的，不是真的。所以可观测性检查必须在看效应**之前**做：
> 52/48 的分配比例在 20 万样本下 chi2=**320.0**、p=**1.448e-71**，一旦判红就不许下效应结论；
> 而「日志延迟」与「数据缺失」必须分开——延迟可等（WAIT_FOR_LATE_LOGS），缺失不可补救（DATA_INCOMPLETE）。

---

## ① 算法原理

实验可观测性是实验平台的**基础设施层**，它保证的不是「算得对」，而是「算之前数据值得算」。
核心命题：实验结论的可信度上限由数据记录质量决定，而数据问题往往是**隐性**的——它不报错，只是让 p 值偏向你想要的方向。
本卡把它固化为**三道按序执行的体检**，顺序本身是规则的一部分。

**第一道：SRM（Sample Ratio Mismatch，样本比例失衡）必须先于效应看。**
分流器声称 50/50，实际到账却常常不是。对观测到的两组样本数做卡方拟合优度检验，
零假设为 50/50，自由度 1。阈值取 **p<0.001**（比常规 0.05 更严，是因为大样本下轻微偏移也会显著，
用 0.05 会频繁误召）。③ 实测：分配 52/48、总量 20 万时 chi2=**320.0**、p=**1.448e-71**，判红；
50/50 时不判红。**判红的含义是「结论作废不是「效果小」」**——SRM 说明随机化或日志管线被破坏，
此时任何效应估计都建立在被筛选过的样本上，必须先停下修数据，而不是去解读效应。

**第二道：「日志延迟」与「数据缺失」是两种病，不能同一句话打发。**
延迟（latency）指事件确实落了库，只是到达时间晚于分析截止——它**可等**：给出宽限期后重新对账即可补齐，
动作是 WAIT_FOR_LATE_LOGS。缺失（missing）指事件从未被记录（例如 SDK 没接这条埋点、事件表根本没这一列）——
它**不可补救**：再等多久都不会出现，动作是 DATA_INCOMPLETE，必须上抛并改卡/补埋点。
把两者混为一谈会造成两种对称错误：把延迟当缺失→白白丢掉可用数据、提前终止实验；
把缺失当延迟→无限等待，用一段永久缺角的样本硬下结论。③ 实测两条路径进入不同决策分支，且都不许下效应结论。

**第三道：埋点重复上报会让效应量虚高。**
同一转化被两个上报通道（Web 端与服务端、或重试机制）各记一次，就等于给转化**双计**。
它不放大小样本，而是系统性抬高处理组的均值——在真实无差异时制造出假显著。
③ 实测：真实转化率两臂同为 0.10，处理组注入 15% 重复上报后，
处理组读数变成 **0.1146**（对照组仍约 0.10），双侧 p 从 **0.6729**（不显著）塌到 **0.0011**（显著）、z 从 **0.422** 到 **3.252**。
所以「重复上报」必须用**用户级去重**（同一 user_id 的同一转化只计一次）先清洗，再看效应。

三道合起来是一句话：**先证明随机化没坏、再证明数据不许等也不缺角、最后才允许计算效应。**

---

## ② 母婴出海应用案例

### 场景一：婴儿推车详情页新版信任徽章的转化实验，重复上报把「无效」读成「显著」

运营在推车 PDP 上新版信任徽章（Trust Badge）做了 A/B，两臂各 8,000 人。后台看板上处理组转化率
比对照组高、p<0.01，运营准备全量上线（涉及前后端改造约 15 万元）。可观测性层拦下：
把 Web 埋点与服务端成交事件做**用户级对账**，发现处理组约 15% 的转化被两个通道各记一次。
去重后处理组转化率回落到与对照组相同量级，p 回到不显著——**该改版没有真实效应**。
量化：拦下一次错误全量，避免无效改造与错误决策约 **15 万元**；同时把「重复上报率」纳入看板常驻指标。

### 场景二：母乳储奶袋首购券 Push 实验，SRM 与缺失日志同时出现

Push 实验上线 3 天，看板显示实验组 GMV 大幅领先。体检层依次报警：
① 分流到账 **52/48**（chi2 远超高阈值），SRM 判红——先冻结结论；
② 溯源发现 iOS 端离线 SDK 批量上传导致事件**延迟到账**，另有部分「加购」事件在事件表里**根本没有列**（从未埋点）。
系统按规则分流：延迟数据进入 WAIT_FOR_LATE_LOGS 等宽限期后对账补齐；缺失事件上抛为 DATA_INCOMPLETE 并要求补埋点。
补数后重新分析，两臂恢复均衡、缺失列补上，得出 Push 的真实效应方向（此前被 SRM 掩盖）。
量化：避免基于失衡样本的错误放量决策；把「延迟/缺失」纳入上线前预检，减少每次实验的返工约 2 人日/次。

---

## ③ 代码模板

```python
"""
实验可观测性（Experiment Observability）业务规则演示
判定口径全部由本卡自定、由代码计算，不引用论文数值。
"""

import numpy as np
from scipy import stats

RNG = np.random.default_rng(42)


# ── 工具：两比例 z 检验 ──────────────────────────────────────────────
def two_prop_p(c1, n1, c2, n2):
    p1, p2 = c1 / n1, c2 / n2
    p_pool = (c1 + c2) / (n1 + n2)
    se = np.sqrt(p_pool * (1 - p_pool) * (1 / n1 + 1 / n2))
    if se == 0:
        return 1.0, 0.0
    z = (p1 - p2) / se
    return float(2 * stats.norm.sf(abs(z))), float(z)


# ── 规则 1：SRM（样本比例失衡）必须先于效应看 ────────────────────────
def srm_check(counts, expected=(0.5, 0.5), alpha=0.001):
    counts = np.asarray(counts, dtype=float)
    total = counts.sum()
    exp = np.asarray(expected, dtype=float) * total
    chi2 = float(((counts - exp) ** 2 / exp).sum())
    p = float(stats.chi2.sf(chi2, df=len(counts) - 1))
    return {"chi2": chi2, "p": p, "srm_red": bool(p < alpha)}


# ── 规则 2：埋点重复上报会让效应量虚高 ─────────────────────────────
def duplicate_inflation(p_conv=0.10, n=8000, dup_rate=0.15, seed=123):
    rng = np.random.default_rng(seed)
    conv_t = (rng.random(n) < p_conv).astype(int)
    conv_c = (rng.random(n) < p_conv).astype(int)
    p_before, z_before = two_prop_p(conv_t.sum(), n, conv_c.sum(), n)
    dup_mask = rng.random(n) < dup_rate
    logged_t = conv_t + (dup_mask & (conv_t == 1)).astype(int)  # 同一转化被双计
    p_after, z_after = two_prop_p(logged_t.sum(), n, conv_c.sum(), n)
    return {
        "rate_before": float(conv_t.mean()),
        "rate_after": float(logged_t.mean()),
        "p_before": p_before,
        "p_after": p_after,
        "z_before": z_before,
        "z_after": z_after,
    }


# ── 规则 3：日志延迟 ≠ 数据缺失（延迟可等，缺失不可补救）─────────────
BRANCH = {
    "READY": {"action": "use_as_is", "recoverable": True},
    "LATE_WAIT": {"action": "wait_reconcile", "recoverable": True},
    "MISSING_UNRECOVERABLE": {"action": "halt_escalate", "recoverable": False},
}


def route_event(rec, cutoff, grace=1800.0):
    if not rec["logged"]:
        return "MISSING_UNRECOVERABLE"          # 事件从未落库：等也等不到
    if rec["ingest_ts"] > cutoff:
        return "LATE_WAIT"                      # 已落库但晚于分析截止：可等
    return "READY"


# ── 编排：SRM → 可观测性分支 → 效应 ────────────────────────────────
def analyze_experiment(counts, events, cutoff, dup_rate=0.15):
    report = {"srm": srm_check(counts)}
    if report["srm"]["srm_red"]:
        report.update(decision="BLOCKED_BY_SRM", effect=None)
        return report
    routes = [route_event(e, cutoff) for e in events]
    report["n_late"] = routes.count("LATE_WAIT")
    report["n_missing"] = routes.count("MISSING_UNRECOVERABLE")
    if report["n_missing"] > 0:
        report.update(decision="DATA_INCOMPLETE", effect=None)
        return report
    if report["n_late"] > 0:
        report.update(decision="WAIT_FOR_LATE_LOGS", effect=None)
        return report
    report["effect"] = duplicate_inflation(dup_rate=dup_rate)
    report.update(decision="OK")
    return report


CUTOFF = 1_000_000.0
READY_EV = {"logged": True, "ingest_ts": CUTOFF - 30.0}
LATE_EV = {"logged": True, "ingest_ts": CUTOFF + 600.0}
MISS_EV = {"logged": False, "ingest_ts": None}

if __name__ == "__main__":
    # 断言 1：52/48 的分配被判 SRM 红，且此时不许下效应结论
    r_srm = analyze_experiment([104000, 96000], [READY_EV], CUTOFF)
    assert r_srm["srm"]["srm_red"] is True
    assert r_srm["decision"] == "BLOCKED_BY_SRM" and r_srm["effect"] is None
    print(f"[SRM] 52/48 → chi2={r_srm['srm']['chi2']:.1f} p={r_srm['srm']['p']:.3e} "
          f"decision={r_srm['decision']}")

    # 断言 2：50/50 不判 SRM 红
    assert srm_check([100000, 100000])["srm_red"] is False

    # 断言 3：同一份真实无效应的数据，注入 15% 重复上报后显著性被跑出来
    d = duplicate_inflation(dup_rate=0.15)
    assert d["p_before"] > 0.05
    assert d["p_after"] < 0.05
    assert d["z_after"] > d["z_before"]
    print(f"[重复上报] 转化率 {d['rate_before']:.4f}→{d['rate_after']:.4f}；"
          f"p {d['p_before']:.4f}→{d['p_after']:.4f}；z {d['z_before']:.3f}→{d['z_after']:.3f}")

    # 断言 4：延迟与缺失进入不同分支、不同动作
    assert route_event(LATE_EV, CUTOFF) == "LATE_WAIT"
    assert route_event(MISS_EV, CUTOFF) == "MISSING_UNRECOVERABLE"
    assert BRANCH["LATE_WAIT"]["action"] != BRANCH["MISSING_UNRECOVERABLE"]["action"]
    assert BRANCH["LATE_WAIT"]["recoverable"] is True
    assert BRANCH["MISSING_UNRECOVERABLE"]["recoverable"] is False

    # 断言 5：编排层把两种问题导到不同决策，都不下效应结论
    r_late = analyze_experiment([100000, 100000], [READY_EV, LATE_EV], CUTOFF)
    r_miss = analyze_experiment([100000, 100000], [READY_EV, MISS_EV], CUTOFF)
    assert r_late["decision"] == "WAIT_FOR_LATE_LOGS" and r_late["effect"] is None
    assert r_miss["decision"] == "DATA_INCOMPLETE" and r_miss["effect"] is None
    assert r_late["decision"] != r_miss["decision"]

    # 干净数据才放行效应
    r_ok = analyze_experiment([100000, 100000], [READY_EV], CUTOFF)
    assert r_ok["decision"] == "OK" and r_ok["effect"] is not None
    print(f"[分支] 延迟→{r_late['decision']} / 缺失→{r_miss['decision']} / 干净→{r_ok['decision']}")

    print("[✓] Skill-Experiment-Logging-Observability 测试通过")
```

---

## ④ 技能关联

- 前置：[[Skill-Experiment-Data-Quality-Guard]] —— 提供爬虫/日志污染与分组质量检验的采集端基线；本卡在其之上补「重复上报双计」与「延迟/缺失分流」两条判定。
- 延伸：[[Skill-AB-Testing-Platform-Infrastructure]] —— 分流器与事件管线的落地载体，本卡的三道体检应作为其上线的常驻门禁。
- 可组合：[[Skill-CUPED-Variance-Reduction]] —— 数据体检通过后，再用前实验期协变量降方差；顺序不可颠倒（脏数据上做 CUPED 会把偏差一起缩进去）。

---

## ⑤ 商业价值评估

**ROI 算式（口径由本卡自定，未做真实企业核验）**：
`年化收益 ≈ 避免的错误全量次数 × 单次错误全量成本 + 减少的返工人日 × 人日成本`
示例代入：错误全量 1 次/年 × 15 万元 + 返工 2 人日/次 × 12 次/年 × 1,200 元/人日 ≈ **17.88 万元/年**。
**未验证项**：① 单次错误全量成本 15 万元、返工人日单价 1,200 元均为估数，未用真实财务数据核验；
② 重复上报率 15% 取自 ③ 合成夹具，真实平台比例未知；③ SRM 阈值 p<0.001 与宽限期 1800 秒为工程默认，未按各平台流失率标定；
④ 未计入建设成本（对账作业、看板、埋点治理）。
**实施难度**：⭐⭐☆☆☆（纯统计与规则分支，标准库 + numpy/scipy 即可，无需模型；难点在埋点口径统一与用户级去重）。
**优先级评分**：⭐⭐⭐⭐⭐（是效应分析的前置门禁，错误结论的代价远超实施成本；大促与放量决策前必备）。
**评估依据**：③ 实测——52/48 分配 chi2=320.0、p=1.448e-71 判红；真实无效应数据注入 15% 重复上报后 p 由 0.6729 塌到 0.0011（z 0.422→3.252）；延迟与缺失分别落入 WAIT_FOR_LATE_LOGS 与 DATA_INCOMPLETE 两个不同分支且都不下效应结论。
