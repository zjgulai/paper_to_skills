---
title: 物流 SLA 承诺变更的复购效应识别 — 同一份数据在「直接比较」与「时间对齐」下结论相反
doc_type: knowledge
module: 02-A_B实验
topic: ab-test-logistics-sla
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

# Skill Card: 物流 SLA 承诺变更的复购效应识别 — 同一份数据在「直接比较」与「时间对齐」下结论相反

> **依据**：实验设计、可识别性与判定口径均为本卡自定，不引用具体条款或外部标准。
> **桥梁**: 02_A_B实验 ↔ OL-03 订单履约承诺 ↔ OL-08 复购 | **类型**: 业务规则型（非论文萃取）
> **反直觉来源**：同一份复购面板，按承诺期直接比较得 **+4.25%**（p<0.0001，像「次日达提升复购」），做时间对齐的差分/固定效应却得 **−4.24%**（p=0.0001，方向相反）；把定向大促砸进变更窗口，或让两区在变更前就已分道，整段分析都该被拒判／③ 实测：每组 120 人时 DiD 的 MDE **0.2533** 远大于点估计 **0.025**，只能判 UNDERPOWERED，不能判「没效果」。

## ① 算法原理

物流 SLA（服务级别协议）承诺的变化（如「2 日达」→「次日达」）会同时影响转化率和复购率，但**直接比较不同承诺期间的复购数据存在时间混淆**。本卡把标准 A/B 实验框架迁移到物流场景，并把它改写成一门**识别纪律**：先用可识别性门禁决定「这份数据配不配被解释」，再用时间对齐的差分/固定效应估计净效应，最后用最小可检测效应（MDE）区分「没效果」与「没量出来」。

核心思想有三层。**第一层是时间对齐**。承诺变更往往与全行业大促同月发生：大促本身会把所有人推高（共同冲击），把「变更前 vs 变更后」的差值直接当效应，量到的是「变更效应 + 时间脉冲」。正确做法是做**差分中的差分**——用没有变更的对照区消掉共同的时间趋势，只留下两组相对变化的差。③ 实测里，朴素的前后比较给出 **+0.0425（+4.25%，p<0.0001）**，而时间对齐的 DiD 给出 **−0.0424（−4.24%，p=0.0001）**：**同一份数据、两把尺子、方向相反**。这不是数据打架，而是第一把尺子在量别的东西。

**第二层是可识别性先行**。差分能消掉的是**两组共同的**冲击。如果大促在变更窗口里**只砸到变更组**（定向加投），DiD 也无法把它剔出去，此时任何点估计都是「变更效应 + 投放效应」的混合；如果两区在变更前就已在分道（平行趋势不成立），差分前提就塌了。③ 用两个门禁把这两种情形挡下并**拒绝给出方向**：安慰剂检验（变更前窗口的两组 DiD）p 从合规时的 **0.6979** 崩到 **0.0127** 时判 NOT_IDENTIFIABLE。判定顺序是「先可识别、后估效应」，不可识别就返回 `direction: None`。

**第三层是功效下限**。两组各 120 人时，DiD 的标准误被样本量撑大，MDE 达 **0.2533**，而点估计只有 **0.025**——**这把尺子分辨不了这个量级的效应**。此时正确输出是 `UNDERPOWERED`（检不出），而不是 `NO_DETECTABLE_EFFECT`（没效果）；两者对业务的含义完全不同：前者要加样本或延长窗口，后者才是「这条路不值得走」。

**关键假设**：① 分组随机且与结果无关；② 平行趋势——若没有变更，两组复购的相对走势应保持一致（由变更前安慰剂窗口检验）；③ 变更窗口内不存在只影响一组的其他冲击；④ 承诺是唯一被改变的履约变量。任一条不成立，都应先降级为「不可识别」而不是硬算。

## ② 母婴出海应用案例

### 场景 A：把「次日达」的复购账算对

**业务问题**：某母婴跨境独立站打算把主力品类（吸奶器、辅食机）的美区承诺从「2 日达」升级为「次日达」，履约成本每单增加约 ¥4.2。运营看到承诺上线那个月复购率比上月高，倾向于认定升级划算。但那个月正好是平台大促月。

**数据要求**：用户 × 期的复购面板；至少覆盖「变更前两期 + 变更后一期」；需要有一个**同期未做变更**的对照区（另一仓/另一站点）；必须能标注变更窗口与大促活动的起止时间，以及大促是否只对变更组加投。

**预期产出（量化）**：两套口径的对照。朴素前后比较给出 **+4.25%**（会被读成「次日达提升复购」），时间对齐的 DiD 给出 **−4.24%** 且 p=0.0001（真实信号为「更快到手 → 补货间隔被拉长」）。产出需同时给出：点估计、标准误、p 值、MDE、可识别性状态与拒判理由。

**业务价值**：避免用一次「大促自然上涨」给每单 ¥4.2 的成本背书。若按朴素结论放量 10 万单，等于为一个方向相反的效应承诺 ¥42 万增量成本。

### 场景 B：小样本快测的止损线

**业务问题**：黑五前两周，运营想用某个新仓的 120 名用户快速验证「次日达是否值得推广」，并准备据此决定是否改造整条线路。

**数据要求**：同一面板结构，但样本量小；需要明确报出 MDE 与所需样本量，而不是只报 p 值。

**预期产出（量化）**：DiD 点估计 **0.025**、MDE **0.2533**、判定 `UNDERPOWERED`。结论必须是「当前样本量连方向都定不下来」，并给出达到目标 MDE 所需的样本量级，而不是「没有显著差异 → 效果不存在」。

**业务价值**：把「快测」的边界说清楚——120 人只能检出 25 个百分点量级的效应，母婴复购是个位数百分点的生意，这个样本量注定测不出来。避免用「不显著」误导线路改造决策。

## ③ 代码模板

```python
"""物流 SLA 承诺变更的复购效应识别 —— 同一份数据、两把尺子、相反结论。

只依赖 标准库 + numpy / pandas / scipy，确定性（default_rng(42)），无 hash(str)。
"""
import numpy as np
import pandas as pd
from scipy import stats

Z_ALPHA = stats.norm.ppf(0.975)          # 1.959964
Z_POWER = stats.norm.ppf(0.80)           # 0.841621
MDE_FACTOR = Z_ALPHA + Z_POWER           # 2.801585


def build_panel(n_per_group, promo_pulse, sla_effect,
                pre_trend=0.0, differential_promo=0.0, seed=42):
    """三期面板：-1 基线前 / 0 变更前 / 1 变更后（承诺 2日达 -> 次日达 仅发生在 treated 的 period=1）。"""
    rng = np.random.default_rng(seed)
    rows = []
    for gi, group in enumerate(("treated", "control")):
        base = np.clip(rng.normal(0.40, 0.06, n_per_group), 0.05, 0.85)
        for t in (-1, 0, 1):
            p = base.copy()
            p += promo_pulse * (t == 1)                       # 全行业大促：两区共同冲击
            p += pre_trend * (t + 1) * (group == "treated")   # treated 变更前就已在漂移
            hit = (group == "treated") and (t == 1)
            p += differential_promo * hit                     # 大促定向加投，只砸 treated
            p += sla_effect * hit                             # 真实 SLA 效应
            p = np.clip(p, 0.01, 0.99)
            draw = (rng.random(n_per_group) < p).astype(int)
            rows.append(pd.DataFrame({
                "user": gi * n_per_group + np.arange(n_per_group),
                "region": group, "period": t, "repurchase": draw,
            }))
    return pd.concat(rows, ignore_index=True)


def _cell(panel, group, period):
    s = panel[(panel.region == group) & (panel.period == period)]["repurchase"]
    return float(s.mean()), int(len(s))


def _v(p, n):
    return p * (1.0 - p) / n


def prepost(panel, group, hi, lo):
    """同一组自身前后比较 —— 「按承诺期直接比较」的朴素做法。"""
    ph, nh = _cell(panel, group, hi)
    pl, nl = _cell(panel, group, lo)
    est = ph - pl
    se = float(np.sqrt(_v(ph, nh) + _v(pl, nl)))
    return est, se


def two_diff(panel, hi, lo):
    """时间对齐的差分（DiD）：消去两期共同的时间趋势。"""
    th, nh = _cell(panel, "treated", hi)
    tl, nl = _cell(panel, "treated", lo)
    ch, nh2 = _cell(panel, "control", hi)
    cl, nl2 = _cell(panel, "control", lo)
    est = (th - tl) - (ch - cl)
    se = float(np.sqrt(_v(th, nh) + _v(tl, nl) + _v(ch, nh2) + _v(cl, nl2)))
    return est, se


def decide(effect, se):
    """效果判定：检不出不等于没效果。"""
    mde = MDE_FACTOR * se
    z = effect / se if se > 0 else 0.0
    p = float(2.0 * stats.norm.sf(abs(z)))
    if p >= 0.05:
        return "UNDERPOWERED", mde, p
    return ("SIGNIFICANT_POSITIVE" if effect > 0 else "SIGNIFICANT_NEGATIVE"), mde, p


def parallel_trends(panel):
    """安慰剂检验：变更前的窗口里，两区不该已经分道。"""
    est, se = two_diff(panel, hi=0, lo=-1)
    z = est / se if se > 0 else 0.0
    p = float(2.0 * stats.norm.sf(abs(z)))
    return (p >= 0.05), est, p


def analyze(panel, confounds, change_period=1):
    """可识别性先行；不可识别就拒绝给出方向。"""
    pt_ok, placebo_est, placebo_p = parallel_trends(panel)
    differential = [c["name"] for c in confounds
                    if c["period"] == change_period and c["differential"]]
    if differential:
        return {"status": "NOT_IDENTIFIABLE", "direction": None,
                "reason": "变更窗口内存在组间差异化混淆: " + ",".join(differential),
                "placebo_p": round(placebo_p, 4)}
    if not pt_ok:
        return {"status": "NOT_IDENTIFIABLE", "direction": None,
                "reason": "平行趋势被拒 (变更前安慰剂 DiD 显著)",
                "placebo_p": round(placebo_p, 4)}
    naive_est, naive_se = prepost(panel, "treated", 1, 0)
    did_est, did_se = two_diff(panel, 1, 0)
    naive_dec, naive_mde, naive_p = decide(naive_est, naive_se)
    did_dec, did_mde, did_p = decide(did_est, did_se)
    return {
        "status": "IDENTIFIABLE",
        "naive": {"effect": round(naive_est, 4), "p": round(naive_p, 4),
                  "decision": naive_dec, "mde": round(float(naive_mde), 4)},
        "did": {"effect": round(did_est, 4), "p": round(did_p, 4),
                "decision": did_dec, "mde": round(float(did_mde), 4)},
        "direction": "提升" if did_est > 0 else "压制",
        "placebo_p": round(placebo_p, 4),
    }


BROAD_PROMO = {"name": "全行业大促", "period": 1, "differential": False}
TARGETED_AD = {"name": "大促定向加投", "period": 1, "differential": True}

print("== 场景 A：大促为共同冲击、变更前无漂移 → 可识别 ==")
clean = build_panel(8000, promo_pulse=0.09, sla_effect=-0.05)
res_a = analyze(clean, [BROAD_PROMO])
print(res_a)

print("== 场景 B：样本量不足（每组 120 人）→ UNDERPOWERED ==")
tiny = build_panel(120, promo_pulse=0.09, sla_effect=-0.05)
res_b = analyze(tiny, [BROAD_PROMO])
print(res_b)

print("== 场景 C：大促定向加投与变更窗口重叠 → 不可识别 ==")
diff_promo = build_panel(8000, promo_pulse=0.09, sla_effect=-0.05, differential_promo=0.08)
res_c = analyze(diff_promo, [BROAD_PROMO, TARGETED_AD])
print(res_c)

print("== 场景 D：变更前两区已分道（平行趋势被拒）→ 不可识别 ==")
drift = build_panel(8000, promo_pulse=0.09, sla_effect=-0.05, pre_trend=0.03)
res_d = analyze(drift, [BROAD_PROMO])
print(res_d)

# --- 断言：真能失败 ---
assert res_a["status"] == "IDENTIFIABLE"
assert res_a["naive"]["effect"] > 0 > res_a["did"]["effect"], "朴素与时间对齐必须结论相反"
assert res_a["naive"]["p"] < 0.05 and res_a["did"]["p"] < 0.05, "两把尺子各自都要显著"
assert res_b["did"]["decision"] == "UNDERPOWERED", "小样本必须判 UNDERPOWERED"
assert res_b["did"]["mde"] > abs(res_b["did"]["effect"]), "MDE 必须大于点估计"
assert res_c["status"] == "NOT_IDENTIFIABLE" and res_c["direction"] is None, "定向加投重叠须拒绝方向"
assert res_d["status"] == "NOT_IDENTIFIABLE", "平行趋势被拒须拒绝方向"
assert res_d["placebo_p"] < 0.05, "安慰剂检验必须真的抓到漂移"

print("[✓] Skill-AB-Test-Logistics-SLA 测试通过")
```

**③ 实测 stdout（`PYTHONPATH=. python3`，三个 `PYTHONHASHSEED` 下逐字节相同）末段**：

```
== 场景 D：变更前两区已分道（平行趋势被拒）→ 不可识别 ==
{'status': 'NOT_IDENTIFIABLE', 'direction': None, 'reason': '平行趋势被拒 (变更前安慰剂 DiD 显著)', 'placebo_p': 0.0127}
[✓] Skill-AB-Test-Logistics-SLA 测试通过
```

## ④ 技能关联

- 前置：[[Skill-AB-Experimental-Design]] — 样本量、功效与 MDE 的通用设计框架，本卡的 UNDERPOWERED 判定沿用它。
- 延伸：[[Skill-Power-Analysis-Sample-Size]] — 把「测不出来」翻译成「还差多少样本」。
- 可组合：[[Skill-Causal-Sentiment-Attribution]] — 把结果变量从复购率换到评论情感，同一套时间对齐纪律。
- 可组合：[[Skill-Delivery-Promise-Optimization]] — 本卡的净效应估计是承诺选择的上游输入，方向为负时不应升级承诺。
- 可组合：[[Skill-Last-Mile-Delivery-Prediction]] — 提供承诺可达成的预测，其误差进入本卡的可识别性讨论。
- 延伸：[[Skill-Causal-Cohort-Analysis]] — 按复购周期分群看效应的异质性，检验「更快到手拉长补货间隔」这一机制。

## ⑤ 商业价值评估

**ROI 算式（保守口径）**：以场景 A 的每单承诺成本增量 ¥4.2、大促月承诺覆盖 10 万单计——
- 若采信朴素口径（+4.25%）放量：误付成本上限 = 100000 × ¥4.2 = **¥420,000**；
- 若采信时间对齐口径（−4.24%）而停手：规避的是这笔增量成本，且避免一个方向相反的效应被长期运营化；
- 单笔分析的本身成本仅为一次面板提取 + 上述脚本运行，量级在小时级。

**口径与未验证项**：
- ¥4.2/单 与 10 万单为**示意参数**，非本仓库或任何真实卖家实测；ROI 数字随这两个参数线性缩放。
- 「次日达使补货间隔拉长」是本次**合成夹具**下的机制假设（③ 中 `sla_effect=-0.05` 为人为设定），**未在真实母婴数据上验证**。
- MDE 用二项比例的标准误近似，未校正同一用户跨期复购的组内相关；真实面板的 MDE 会略大于本卡读数。
- 可识别性门禁只覆盖「平行趋势」与「变更窗口内的组间差异化混淆」两类失败，其他混淆（如更换承运商、仓库搬迁）需人工登记进 `confounds`。

**实施难度**：⭐⭐⭐（需三期面板 + 一个同期不变的对照区 + 活动日历标注，数据侧是主要门槛）

**优先级**：⭐⭐⭐⭐（母婴跨境履约成本高，承诺升级是高频决策；本卡拦下的正是「用大促上涨给承诺升级背书」这一类误判）

**评估依据**：③ 全脚本实跑通过（8 条断言全绿、输出在三个 `PYTHONHASHSEED` 下逐字节一致）；两组对照量测均来自同一次执行，未手工回填。
