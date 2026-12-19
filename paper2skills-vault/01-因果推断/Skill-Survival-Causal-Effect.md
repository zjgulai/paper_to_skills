---
title: 生存分析因果效应 — 干预把时间推前还是推后，以及这个结论在什么条件下不成立
doc_type: knowledge
module: 01-因果推断
topic: survival-causal-effect
status: stable
created: 2026-07-17
updated: 2026-10-07
owner: self
source: human+ai
roadmap_phase: phase3
expert_seats:
  - AGT-035
expert_seats_source: "biz_map.role_fallback_agt（Round 39 派生：role_basis=confirmed 且 role_node 非 UNMAPPED；显式 expert_seats 优先，本批不覆盖）"
---

# Skill-Survival-Causal-Effect

> **依据**：本文为方法口径（Kaplan-Meier / Breslow 偏似然 Cox / log-rank / Aalen-Johansen 累计发生 / 延迟入组风险集），**不引用具体文献号**；全部数值由本卡 ③ 在合成夹具上实跑打印得到。
> **桥梁**：01-因果推断 ↔ AD-07 效果评估（责任节点 C-038，链 J-05）| **类型**：业务规则型（非论文萃取）
> **反直觉来源**：生存分析的坑不在于「算错」，而在于**口径**——同一份数据，删失怎么处置、暴露从哪天算起、两臂随访到哪天、另一件事算不算事件，四个决定里任何一个变化都会改结论；其中随访窗不对称会把**累计口径的结论方向直接翻面**，而风险比口径纹丝不动。
> **③ 实测**：丢删失把平均生存时间压到 19.9497 天（KM 中位数 36.8535 天 / RMST 30.4917 天，低 45.87%）；immortal time 把 HR 从 0.7797 假报成 0.4699（真值 0.8000）；两臂各读各窗给 -0.1973、统一窗给 +0.1245，方向相反、相差 32.18 pp；全局 HR=1.1443 掩盖分段 0.4704 → 0.9000 → 1.8441 的反号；把复购当删失使退款率虚高 10.23 pp（相对 56.41%）。

## ① 算法原理

生存分析关注事件发生时间（time-to-event），而非二分类结果。因果版本解决：干预（如促销、优惠券、消息推送）对用户流失时间/复购间隔的因果效应。

**与本库既有的 `Skill-Customer-Survival-Analysis` 必须分清**：那张卡是**描述性**的——KM 曲线、log-rank、concordance index，回答「这类用户多久会流失」「模型把先流失的和后流失的排对了吗」。本卡是**干预性**的——回答「这个动作把时间轴推前/推后了多少」以及「这个结论在什么条件下不成立」。c-index 量的是预测排序，对因果结论没有任何约束力：一个 c-index 很高的流失预测模型，照样能把「券只把流失推迟」读成「券把流失砍半」。所以本卡不引入任何预测排序指标，六条判据全部落在**估计量与风险集的定义**上。归属 AD-07 的交付物是「带证据与适用边界的效果判断」，因此下面每一条都同时给出结论和它失效的条件。

**一、删失不是缺失（`CENSOR_DROP_BIAS`）。** 观察窗 45 天里删失占比 0.4208——这些用户只是「还没发生事件」，不是「没有值」。把它们整行删掉后，③ 实测平均生存时间只剩 19.9497 天，而 KM 中位数是 36.8535 天、RMST(45) 是 30.4917 天（合成真值均值 50.0000 天），即对中位数低 45.87%、对 RMST 低 34.57%。**偏差方向随事件的性质翻转，这是最容易读反的一处**：丢删失永远把时间尺子整体压缩，但事件=流失时这被读成「留存被低估」，事件=复购时同样的压缩被读成「复购间隔被低估、留存质量被高估」。失效条件：删失与存活时间无关（非信息删失）时 KM 无偏；若「提前离开观察」本身与流失风险相关（如断埋点），连 KM 也不干净，本卡的判据只能定位偏差来源，不能补救。

**二、风险集定义错误（`IMMORTAL_TIME`，即 immortal time / 零时长偏倚）。** 「领券」发生在注册后第 1 到 30 天之间的某一天，一个人必须**先活到领券日**才可能被打上「已领券」标签。把暴露当成从注册日就生效的静态标签，暴露组就白得一段「不可能流失」的不朽时间（③ 实测平均 13.7136 天）。③ 实测：错法 HR=0.4699（95% 置信区间 [0.4182, 0.5280]，z=-12.7015），而把进组日改成领券日做延迟入组（1600 条记录拆成 2211 条人时记录）后 HR=0.7797（[0.6874, 0.8844]，z=-3.8707），合成真值 0.8000，log 尺度偏倚 0.5064。**方向恒为「把干预显得更有效」**，因为不朽期内不可能出现事件。失效条件：暴露必须在观察起点同时生效（如注册即分流的真随机实验）才可以用静态标签；只要暴露发生在时点上，就必须延迟入组或做 landmark 分析。

**三、两臂随访窗不同会把结论方向直接翻面（`ASYMMETRIC_FOLLOWUP`）。** 处理组是新客 cohort、只有 30 天数据，对照组是老客 cohort、有 90 天。各读各窗的累计流失率：对照 0.5709（90 天窗）对比 处理 0.3736（30 天窗），差 -0.1973，结论「处理组更优」；统一到公共窗 τ=30 天后：对照 0.2491 对比 处理 0.3736，差 +0.1245，结论「处理组更差」。两个结论相差 32.18 pp 且**方向相反**。**但这条翻面只发生在累计口径**：同一份数据的风险比口径 Cox HR=1.6437，统一窗前后一字不变（置信区间 [1.4106, 1.9153]，合成真值 1.5000）——率已经被观察人时正常化，累计发生率没有。所以「先统一随访窗再比较」这条纪律约束的是累计指标与看板 KPI，不是 HR。失效条件：当比例风险不成立时，HR 也会随窗长变号（见第四条）。

**四、单值 HR 把「前期有效、后期反号」抹成中间值（`PH_VIOLATED` + `SINGLE_HR_REJECTED`）。** ③ 造一个 0-14 天把流失风险降到 0.55 倍、14-30 天回到 0.95 倍、30 天后反弹到 1.85 倍的干预。全局单值 HR=1.1443（[1.0598, 1.2355]）——看起来「处理组更差」，但分段实测是 0-14 天 HR=0.4704、14-30 天 HR=0.9000、30-90 天 HR=1.8441，段间 log HR 距全局最大 0.8889。一条不依赖 Cox 的独立证据：Nelson-Aalen 累积风险比在 14 天=0.4669、30 天=0.6943、60 天=1.1994、90 天=1.5067，极差 3.2268，比值随时间漂移即比例风险不成立。**业务读法是「促销把流失推迟并放大了，不是减少了」**，这与「全局 HR 略大于 1」是两个完全不同的决策。再叠一层随访窗差异，翻面更狠：处理组只随访 30 天时 HR=0.6709（[0.5994, 0.7509]），双组随访满 90 天时 HR=1.1443——同一个干预、同一个估计量，跨过 1 翻了号。失效条件：判据阈值（风险比极差 1.25、段间偏离 0.30）是构造设定，真实数据应按业务在意的时窗选分段点，而不是照抄。

**五、竞争事件不能当删失（`COMPETING_RISK`）。** 退款与复购互相抢先：谁先发生，另一个就在这个用户身上不再发生。③ 在 60 天观察窗（退款强度 0.0060、复购强度 0.0200）实测：把复购当删失读 KM，退款发生率 0.2838；手工 Aalen-Johansen 累计发生 0.1814；虚高 10.23 pp，相对虚高 56.41%。更阴的一面是干预读法——把复购强度单独提到 0.0350 而**完全不改变退款的潜在风险**，naive 口径给出 +0.75 pp（「券对退款没影响」），AJ 口径给出 -4.93 pp（实际发生的退款确实少了）。两个口径回答的是两个问题：**预测现金流要用累计发生（AJ），诊断「这件商品本身是否让人退货」要用 naive 的潜在风险**。失效条件：AJ 假设因果机制可分离、删失非信息；若「复购」与「退款」由同一个未观测变量驱动（如商品质量差既压复购又抬退款），独立竞争的假设不成立，本卡的差值只能当上界看。

**六、手工 Cox 必须可验证。** ③ 不用任何生存分析库：Breslow 偏似然 + `scipy` 一维区间搜索求 β，二阶差分取观测信息得标准误，并做三重对账——(a) 与 log-rank 同向：O-E=84.0866、chi2=41.4072、β=0.4969、z=6.3693，而 |z|=6.3693 与 sqrt(chi2)=6.4348 只差 0.0656；(b) 处理标签取反后 β=-0.4969、HR=0.6084，恰为原 HR 1.6437 的倒数（证明 β 真的挂在组上而不是挂在时间上）；(c) 对照组 Cox 基线 exp(-H0) 与 KM 曲线最大偏差 0.000259。**尺子自己也过了一遍自检**：无删失时 KM 与经验生存曲线逐点相同（最大偏差 0.00000000），重度删失（占比 0.46）下 KM 中位数误差 0.7267 天（真值 34.6574）、RMST(40) 误差 0.2517 天（真值 27.5336）——先证明估计器对，再用它去证明别人错。

## ② 母婴出海应用案例

### 场景 A：保温杯类目复购券的效果复盘——三个口径同时踩

**痛点**：德国站「婴儿恒温壶/保温杯」类目上线复购券，券在注册后第 1 到 30 天之间由系统按活跃度推送。运营看板给出两条结论：领券用户平均 19.9497 天就流失（把未流失用户从表里删掉算出来的数），以及「领券把流失风险砍掉一半」。两条都不成立，而且**错在不同地方**。

**做法与数据要求**：每条用户记录要带四个字段——注册日、暴露日（真实领券日，未领到则空）、事件日、事件状态（窗内未流失记为删失，**不许删行**）。① 先按 KM/RMST 处置删失（45 天窗，删失占比 0.4208），② 再把暴露改成延迟入组的人时表（1600 条拆成 2211 条），③ 最后把新客 cohort 与老客 cohort 统一到公共窗 τ=30 天再读累计流失率。

**量化产出**：平均生存时间从 19.9497 天修正到 KM 中位数 36.8535 天 / RMST 30.4917 天（原口径低估 45.87%）；HR 从 0.4699 修正到 0.7797（真值 0.8000，log 尺度偏倚 0.5064）——「砍掉一半」里有一半是 immortal time 造出来的。累计口径的翻面最要命：各读各窗给 -0.1973（券更优），统一窗给 +0.1245（券更差），相差 32.18 pp；而 Cox HR=1.6437 在统一窗前后不变（真值 1.5000）。**给 AD-07 的交付物不是一句「券有没有用」，而是「累计口径的结论方向由随访窗决定，率口径不由它决定」这条适用边界**，据此要求数据侧补齐新客 cohort 到 90 天而不是按 30 天结案。

### 场景 B：大促满减与「退款率下降」——推迟不等于减少，竞争不等于消失

**痛点**：黑五满减活动后 90 天流失复盘给出 HR=1.1443（处理组更差），于是被判「大促引来的是一次性低质客，别再投」；同期另一份退款报表按 naive 口径在两臂间读出差 +0.75 pp，被写成「发券对退款没有影响」——但同一份数据按累计发生口径读出 -4.93 pp。两条都读反了。

**做法与数据要求**：把干预后的时间轴按业务节点切成 0-14 / 14-30 / 30-90 天分段估 HR（每段用延迟入组，只保留该段仍在风险的人），并用 Nelson-Aalen 累积风险比做一条不依赖 Cox 的旁证；退款与复购按竞争事件建模，事件表需带 `cause` 字段（1=退款，2=复购，0=窗内无事件），不允许把复购写成删失。

**量化产出**：分段实测 0-14 天 HR=0.4704、14-30 天 HR=0.9000、30-90 天 HR=1.8441，段间 log HR 距全局 0.8889，累积风险比 14 天 0.4669 → 90 天 1.5067（极差 3.2268）→ 判 `PH_VIOLATED`、拒绝只报一个 HR；处理组只随访 30 天时 HR=0.6709，满 90 天 1.1443，跨过 1 翻号——**真实结论是「满减把流失推迟并放大」，不是「满减增加流失」**，正确处置是配承接动作而不是直接砍掉投放。退款侧：把复购当删失使 60 天退款率虚高 10.23 pp（相对 56.41%，0.2838 对 0.1814）；只提高复购强度（0.0200 → 0.0350）而不动退款潜在风险的券，naive 读作 +0.75 pp「无影响」，Aalen-Johansen 读作 -4.93 pp「实际退款确实减少」——判 `COMPETING_RISK`，并按用途分别报送两个口径。

## ③ 代码模板

```python
"""Skill-Survival-Causal-Effect -- 干预对'时间'的因果效应: 六条会翻转结论的守卫.

只用 numpy + scipy; 确定性 (default_rng(20261007)); 不使用内建哈希函数; 扫描点全部先排序再去重.
逐条用能失败的断言钉住六个机制:
  1 CENSOR_DROP_BIAS    删失不是缺失 -- 丢掉删失者把整条时间尺子压缩.
  2 IMMORTAL_TIME       风险集定义错误 -- 把'还没进入暴露'的人算进暴露组.
  3 ASYMMETRIC_FOLLOWUP 两臂随访窗不同直接把结论方向翻面.
  4 PH_VIOLATED         比例风险违背 -- 单值 HR 把'前期有效 后期反号'抹成中间值.
  5 COMPETING_RISK      竞争风险 -- 把另一事件当删失会虚高发生率并抹掉干预的真实影响.
  6 Cox 可验证性         Breslow 偏似然 + scipy; 与 log-rank 同向; 基线与 KM 一致.
"""

import numpy as np
from scipy.optimize import minimize_scalar
from scipy.stats import chi2

RNG = np.random.default_rng(20261007)

# 判据阈值: 全部是构造设定, 真实业务需按类目复购周期重新标定; ③ 末尾原样打印备查
TH_CENSOR_REL = 0.15    # RMST 相对偏差超过此值 -> CENSOR_DROP_BIAS
TH_LOG_HR = 0.15        # immortal time 造成的 log HR 偏倚超过此值 -> IMMORTAL_TIME
TH_SPREAD = 1.25        # 累积风险比极差超过此值 -> PH_VIOLATED
TH_SEG_DEV = 0.30       # 段间 log HR 距全局超过此值 -> PH_VIOLATED
TH_INFL_REL = 0.30      # 竞争风险相对虚高超过此值 -> COMPETING_RISK


# ---------------------------------------------------------------- 生存曲线工具
def _steps(time, event):
    """返回 (事件时间, 该时刻风险集人数 n, 该时刻事件数 d); 删失者按其删失时刻退出风险集."""
    t = np.asarray(time, dtype=float)
    e = np.asarray(event, dtype=int)
    t_all = np.sort(t)
    t_ev = np.sort(t[e == 1])
    ev_times = np.unique(t_ev)
    if len(ev_times) == 0:
        return ev_times, np.array([]), np.array([])
    n_risk = (len(t_all) - np.searchsorted(t_all, ev_times, side="left")).astype(float)
    d = (np.searchsorted(t_ev, ev_times, side="right")
         - np.searchsorted(t_ev, ev_times, side="left")).astype(float)
    return ev_times, n_risk, d


def km_curve(time, event):
    ev_times, n_risk, d = _steps(time, event)
    if len(ev_times) == 0:
        return np.array([]), np.array([])
    return ev_times, np.cumprod(1.0 - d / n_risk)


def km_at(curve_t, curve_s, tau):
    if len(curve_t) == 0 or curve_t[0] > tau:
        return 1.0
    return float(curve_s[curve_t <= tau][-1])


def km_median(curve_t, curve_s):
    hit = curve_t[curve_s <= 0.5]
    return float(hit[0]) if len(hit) else float("nan")


def rmst(curve_t, curve_s, tau):
    """S(u) 在 [0, tau] 上的积分: 删失者按其实活时间照样计入."""
    if len(curve_t) == 0 or curve_t[0] >= tau:
        return float(tau)
    area = float(curve_t[0])
    for k in range(len(curve_t)):
        t0 = float(curve_t[k])
        if t0 >= tau:
            break
        t1 = float(curve_t[k + 1]) if k + 1 < len(curve_t) else float(tau)
        area += float(curve_s[k]) * (min(t1, float(tau)) - t0)
    return area


def nelson_aalen(time, event):
    ev_times, n_risk, d = _steps(time, event)
    if len(ev_times) == 0:
        return np.array([]), np.array([])
    return ev_times, np.cumsum(d / n_risk)


def na_at(curve_t, curve_h, tau):
    if len(curve_t) == 0 or curve_t[0] > tau:
        return 0.0
    return float(curve_h[curve_t <= tau][-1])


# ------------------------------------------------------------------ Cox (Breslow)
def _cox_context(entry, exit_, event, x):
    """把偏似然里与 beta 无关的量一次算好: 每个事件时刻的分层风险集与事件数."""
    entry = np.asarray(entry, dtype=float)
    exit_ = np.asarray(exit_, dtype=float)
    event = np.asarray(event, dtype=int)
    x = np.asarray(x, dtype=float)
    keep = exit_ > entry                      # 零时长记录显式丢弃 (immortal time 的根)
    entry, exit_, event, x = entry[keep], exit_[keep], event[keep], x[keep]
    ev_times = np.sort(np.unique(exit_[event == 1]))
    if len(ev_times) == 0:
        raise ValueError("没有事件, Cox 无从估计")
    s_entry, s_exit = np.sort(entry), np.sort(exit_)
    n_all = (np.searchsorted(s_entry, ev_times, side="right")
             - np.searchsorted(s_exit, ev_times, side="left")).astype(float)
    n1 = np.zeros(len(ev_times))
    d1 = np.zeros(len(ev_times))
    d_all = np.zeros(len(ev_times))
    for k, tj in enumerate(ev_times):
        at_risk = (entry <= tj) & (exit_ >= tj)
        hit = at_risk & (exit_ == tj) & (event == 1)
        d_all[k] = float(np.sum(hit))
        d1[k] = float(np.sum(hit & (x > 0.5)))
        n1[k] = float(np.sum(at_risk & (x > 0.5)))
    n0 = n_all - n1
    return ev_times, n1, n0, d1, d_all, int(np.sum(keep)), int(np.sum(~keep))


def cox_fit(entry, exit_, event, x, lo=-8.0, hi=8.0):
    """一维 Cox: Breslow 偏似然 + scipy 区间搜索; 返回 beta, se, 梯度, 记录数, 丢弃数."""
    ev_times, n1, n0, d1, d_all, nrec, ndrop = _cox_context(entry, exit_, event, x)
    s1 = float(np.sum(d1))

    def nll(b):
        return -(b * s1 - float(np.sum(d_all * np.log(n1 * np.exp(b) + n0))))

    res = minimize_scalar(nll, bounds=(lo, hi), method="bounded",
                          options={"xatol": 1e-8, "maxiter": 400})
    beta = float(res.x)
    h = 1e-4
    d2 = (nll(beta + h) - 2.0 * nll(beta) + nll(beta - h)) / (h * h)
    grad = (nll(beta + h) - nll(beta - h)) / (2.0 * h)
    se = float(np.sqrt(1.0 / d2)) if d2 > 0 else float("nan")
    return beta, se, float(grad), nrec, ndrop


def cox_hr(beta, se):
    return (float(np.exp(beta)), float(np.exp(beta - 1.959963985 * se)),
            float(np.exp(beta + 1.959963985 * se)))


def log_rank(time, event, x):
    """返回 (O-E, chi2, p); O-E 以 x=1 组为分子, 其符号即方向."""
    t = np.asarray(time, dtype=float)
    e = np.asarray(event, dtype=int)
    g = np.asarray(x, dtype=int)
    oe, var = 0.0, 0.0
    for tj in np.sort(np.unique(t[e == 1])):
        at = t >= tj
        n = float(np.sum(at))
        n1 = float(np.sum(at & (g == 1)))
        d = float(np.sum((t == tj) & (e == 1)))
        d1 = float(np.sum((t == tj) & (e == 1) & (g == 1)))
        oe += d1 - d * n1 / n
        if n > 1.0:
            var += d * (n - d) / (n - 1.0) * (n1 / n) * (1.0 - n1 / n)
    c = float(oe * oe / var) if var > 0 else 0.0
    return float(oe), c, float(chi2.sf(c, 1))


def cif_km_naive(time, event, tau):
    """把关注事件之外的一切当删失, 再读 1-S(tau) 当'发生率'(最常见的错法)."""
    ct, cs = km_curve(time, event)
    return 1.0 - km_at(ct, cs, tau)


def cif_aalen_johansen(time, cause, target, tau):
    """Aalen-Johansen 手工实现: CIF(τ) = Σ_{t_j<=τ} S_any(t_j-) * d_target(t_j) / n(t_j)."""
    t = np.asarray(time, dtype=float)
    c = np.asarray(cause, dtype=int)
    any_ev = (c > 0).astype(int)
    ct, cs = km_curve(t, any_ev)
    ev_times, n_risk, _ = _steps(t, any_ev)
    pos = {float(tv): k for k, tv in enumerate(ev_times)}
    cif = 0.0
    for tj in np.sort(np.unique(t[c == target])):
        if tj > tau:
            break
        k = pos[float(tj)]
        s_prev = 1.0 if k == 0 else float(cs[k - 1])
        dk = float(np.sum((t == tj) & (c == target)))
        cif += s_prev * dk / float(n_risk[k])
    return float(cif)


def hr_str(hr, lo, hi):
    return "HR=%.4f [%.4f, %.4f]" % (hr, lo, hi)


def main():
    # ------------------------------ 0 估计器自检: 先证明这把尺子本身不撒谎
    chk_t = RNG.exponential(50.0, size=800)
    chk_ev = np.ones(800, dtype=int)
    c_t, c_s = km_curve(chk_t, chk_ev)
    emp = np.array([float(np.mean(chk_t > tv)) for tv in c_t])
    max_km_gap = float(np.max(np.abs(c_s - emp)))
    c2_t = RNG.exponential(50.0, size=4000)
    c2_obs = np.minimum(c2_t, 40.0)
    c2_ev = (c2_t <= 40.0).astype(int)
    ct2, cs2 = km_curve(c2_obs, c2_ev)
    med_ana = 50.0 * float(np.log(2.0))
    rmst_ana = 50.0 * (1.0 - float(np.exp(-0.8)))
    med_err = abs(km_median(ct2, cs2) - med_ana)
    rmst_err = abs(rmst(ct2, cs2, 40.0) - rmst_ana)
    cens2 = float(np.mean(c2_ev == 0))
    print("== 0 估计器自检 ==")
    print("无删失时 KM 与经验生存曲线最大偏差=%.8f" % max_km_gap)
    print("重度删失 (%.2f) 下 KM 中位数误差=%.4f 天 (真值 %.4f)  RMST(40) 误差=%.4f 天 (真值 %.4f)"
          % (cens2, med_err, med_ana, rmst_err, rmst_ana))
    assert max_km_gap < 1e-9, max_km_gap
    assert cens2 > 0.40, cens2
    assert med_err < 2.0, med_err
    assert rmst_err < 1.0, rmst_err

    # ------------------------------ 1 CENSOR_DROP_BIAS
    print("\n== 1 删失不是缺失: 丢掉删失者把时间尺子整体压缩 ==")
    n1, lam1, tau1 = 1200, 0.020, 45.0
    t1 = RNG.exponential(1.0 / lam1, size=n1)
    obs1 = np.minimum(t1, tau1)
    ev1 = (t1 <= tau1).astype(int)
    naive_mean = float(np.mean(obs1[ev1 == 1]))
    ct1, cs1 = km_curve(obs1, ev1)
    km_med, km_rmst = km_median(ct1, cs1), rmst(ct1, cs1, tau1)
    cens_share = float(np.mean(ev1 == 0))
    bias_med = (naive_mean - km_med) / km_med
    bias_rmst = (naive_mean - km_rmst) / km_rmst
    censor_code = "CENSOR_DROP_BIAS" if abs(bias_rmst) > TH_CENSOR_REL else "OK"
    print("样本=%d 真均值=%.4f 天 删失占比=%.4f" % (n1, 1.0 / lam1, cens_share))
    print("丢掉删失后的 naive 平均生存时间=%.4f 天" % naive_mean)
    print("KM 中位数=%.4f 天  KM RMST(%.0f)=%.4f 天" % (km_med, tau1, km_rmst))
    print("偏差: 对中位数=%.2f%%  对 RMST=%.2f%%  判定=%s"
          % (100.0 * bias_med, 100.0 * bias_rmst, censor_code))
    print("同一偏差两个方向读: 事件=流失 时留存被低估 %.2f%%; 事件=复购 时间隔被低估 %.2f%% 即留存质量被高估"
          % (100.0 * abs(bias_rmst), 100.0 * abs(bias_rmst)))

    assert cens_share > 0.20, cens_share
    assert naive_mean < km_rmst < km_med, (naive_mean, km_rmst, km_med)
    assert bias_rmst < -0.15, bias_rmst
    assert censor_code == "CENSOR_DROP_BIAS", censor_code
    assert 1.0 / lam1 > km_rmst, (1.0 / lam1, km_rmst)

    # ------------------------------ 2 IMMORTAL_TIME
    print("\n== 2 风险集定义错误: immortal time / 零时长偏倚 ==")
    n2, tau2, lam2, HR_TRUE2 = 1600, 90.0, 0.020, 0.80
    assigned = RNG.random(n2) < 0.5
    coupon_day = RNG.integers(1, 31, size=n2).astype(float)
    u2 = RNG.exponential(1.0, size=n2)
    true_t2 = np.empty(n2)
    for i in range(n2):
        lam_after = lam2 * HR_TRUE2 if assigned[i] else lam2
        cut = float(min(coupon_day[i], tau2)) if assigned[i] else tau2
        h_cut = lam2 * cut
        true_t2[i] = u2[i] / lam2 if u2[i] <= h_cut else cut + (u2[i] - h_cut) / lam_after
    obs2 = np.minimum(true_t2, tau2)
    ev2 = (true_t2 <= tau2).astype(int)
    received = assigned & (coupon_day <= true_t2)          # 只有活到领券日的人才'领到券'
    immortal = float(np.mean(coupon_day[received]))

    b_nv, se_nv, g_nv, rec_nv, drop_nv = cox_fit(np.zeros(n2), obs2, ev2, received.astype(float))
    hr_nv, l_nv, u_nv = cox_hr(b_nv, se_nv)

    ent, ext, evr, xr = [], [], [], []
    for i in range(n2):
        if received[i]:
            ent.append(0.0); ext.append(coupon_day[i]); evr.append(0); xr.append(0.0)
            ent.append(coupon_day[i]); ext.append(obs2[i]); evr.append(int(ev2[i])); xr.append(1.0)
        else:
            ent.append(0.0); ext.append(obs2[i]); evr.append(int(ev2[i])); xr.append(0.0)
    b_ad, se_ad, g_ad, rec_ad, drop_ad = cox_fit(np.array(ent), np.array(ext),
                                                 np.array(evr, dtype=int), np.array(xr))
    hr_ad, l_ad, u_ad = cox_hr(b_ad, se_ad)
    log_gap2 = abs(np.log(hr_nv) - np.log(hr_ad))
    immortal_code = "IMMORTAL_TIME" if log_gap2 > TH_LOG_HR else "OK"
    print("样本=%d 静态记录=%d 延迟入组记录=%d 丢弃零时长=%d 暴露组平均不朽期=%.4f 天"
          % (n2, rec_nv, rec_ad, max(drop_nv, drop_ad), immortal))
    print("错法 从注册日起算静态标签: %s  z=%.4f" % (hr_str(hr_nv, l_nv, u_nv), b_nv / se_nv))
    print("改法 进组日=领券日延迟入组: %s  z=%.4f" % (hr_str(hr_ad, l_ad, u_ad), b_ad / se_ad))
    print("真值 HR=%.4f  log 尺度偏倚=%.4f  判定=%s" % (HR_TRUE2, log_gap2, immortal_code))

    assert hr_nv < 0.70, hr_nv
    assert hr_nv < hr_ad, (hr_nv, hr_ad)
    assert abs(np.log(hr_ad) - np.log(HR_TRUE2)) < 0.15, (hr_ad, HR_TRUE2)
    assert abs(b_ad) < abs(b_nv), (b_ad, b_nv)
    assert immortal_code == "IMMORTAL_TIME", immortal_code
    assert abs(g_nv) < 5e-3 and abs(g_ad) < 5e-3, (g_nv, g_ad)

    # ------------------------------ 3 ASYMMETRIC_FOLLOWUP
    print("\n== 3 随访窗不对称: 结论方向直接翻面 ==")
    n3, lam_c3, lam_t3, win_c, win_t = 1100, 0.010, 0.015, 90.0, 30.0
    tc = RNG.exponential(1.0 / lam_c3, size=n3)
    tt = RNG.exponential(1.0 / lam_t3, size=n3)
    obs_c = np.minimum(tc, win_c)
    ev_c = (tc <= win_c).astype(int)
    obs_t = np.minimum(tt, win_t)
    ev_t = (tt <= win_t).astype(int)

    ci_own_c = cif_km_naive(obs_c, ev_c, win_c)
    ci_own_t = cif_km_naive(obs_t, ev_t, win_t)
    diff_own = ci_own_t - ci_own_c
    tau3 = min(win_c, win_t)
    ci_h_c = cif_km_naive(obs_c, ev_c, tau3)
    ci_h_t = cif_km_naive(obs_t, ev_t, tau3)
    diff_h = ci_h_t - ci_h_c

    obs3 = np.concatenate([obs_c, obs_t])
    ev3 = np.concatenate([ev_c, ev_t])
    x3 = np.concatenate([np.zeros(n3), np.ones(n3)])
    b_asym, se_asym, _, _, _ = cox_fit(np.zeros(2 * n3), obs3, ev3, x3)
    hr_asym, l_asym, u_asym = cox_hr(b_asym, se_asym)

    harm_t = np.concatenate([np.minimum(obs_c, tau3), obs_t])
    harm_e = np.concatenate([((obs_c <= tau3) & (ev_c == 1)).astype(int), ev_t])
    harm_x = x3.copy()
    b_h, se_h, g_h, rec_h, drop_h = cox_fit(np.zeros(2 * n3), harm_t, harm_e, harm_x)
    hr_h, l_h, u_h = cox_hr(b_h, se_h)
    asym_code = "ASYMMETRIC_FOLLOWUP" if np.sign(diff_own) != np.sign(diff_h) else "OK"
    print("各自随访窗: 对照 %.0f 天 处理 %.0f 天  各读各窗 处理-对照=%.4f -> %s"
          % (win_c, win_t, diff_own, "处理组更优" if diff_own < 0 else "处理组更差"))
    print("对照累计流失=%.4f (窗 %.0f 天)  处理累计流失=%.4f (窗 %.0f 天)"
          % (ci_own_c, win_c, ci_own_t, win_t))
    print("统一窗 tau=%.0f 天: 对照=%.4f 处理=%.4f 差=%.4f -> %s"
          % (tau3, ci_h_c, ci_h_t, diff_h, "处理组更优" if diff_h < 0 else "处理组更差"))
    print("判定=%s  累计口径翻面幅度=%.2f pp" % (asym_code, 100.0 * abs(diff_own - diff_h)))
    print("率口径不受窗长影响: 未统一窗 Cox HR=%.4f  统一窗后 %s  真值 HR=%.4f"
          % (hr_asym, hr_str(hr_h, l_h, u_h), lam_t3 / lam_c3))

    assert np.sign(diff_own) != np.sign(diff_h), (diff_own, diff_h)
    assert diff_own < -0.10 and diff_h > 0.05, (diff_own, diff_h)
    assert asym_code == "ASYMMETRIC_FOLLOWUP", asym_code
    assert 1.0 < hr_h and hr_h < 2.0, hr_h
    assert abs(hr_h - lam_t3 / lam_c3) < 0.25, (hr_h, lam_t3 / lam_c3)
    assert abs(hr_asym - hr_h) < 0.05, (hr_asym, hr_h)
    assert abs(g_h) < 5e-3, g_h

    # ------------------------------ 4 PH_VIOLATED
    print("\n== 4 PH 违背: 单值 HR 把'前期有效 后期反号'抹成中间值 ==")
    n4, tau4, lam4 = 1500, 90.0, 0.020
    ratios4 = [0.55, 0.95, 1.85]
    edges4 = np.array([0.0, 14.0, 30.0, tau4])
    x4 = np.concatenate([np.zeros(n4), np.ones(n4)])
    rate4 = np.tile(lam4, (2 * n4, 3))
    rate4[n4:, :] = lam4 * np.array(ratios4)
    u4 = RNG.exponential(1.0, size=2 * n4)
    true_t4 = np.full(2 * n4, np.inf)
    cum4 = np.zeros(2 * n4)
    for j in range(3):
        width = float(edges4[j + 1] - edges4[j])
        hit = (true_t4 == np.inf) & (u4 <= cum4 + rate4[:, j] * width)
        idx = np.where(hit)[0]
        true_t4[idx] = edges4[j] + (u4[idx] - cum4[idx]) / rate4[idx, j]
        cum4 = cum4 + rate4[:, j] * width
    obs4 = np.minimum(true_t4, tau4)
    ev4 = (true_t4 <= tau4).astype(int)

    b_g, se_g, g_g, rec4, _ = cox_fit(np.zeros(2 * n4), obs4, ev4, x4)
    hr_g, l_g, u_g = cox_hr(b_g, se_g)

    win_sw = np.where(x4 > 0.5, 30.0, tau4)              # 处理组只随访 30 天 (数据可得性差异)
    obs_sw = np.minimum(obs4, win_sw)
    ev_sw = ((true_t4 <= win_sw) & (ev4 == 1)).astype(int)
    b_sw, se_sw, _, _, _ = cox_fit(np.zeros(2 * n4), obs_sw, ev_sw, x4)
    hr_sw, l_sw, u_sw = cox_hr(b_sw, se_sw)

    def seg_hr(lo, hi):
        keep = obs4 > lo
        ent_s = np.full(int(np.sum(keep)), lo)
        ext_s = np.minimum(obs4[keep], hi)
        ev_s = ((true_t4[keep] > lo) & (true_t4[keep] <= hi) & (ev4[keep] == 1)).astype(int)
        bs, ss, _, _, _ = cox_fit(ent_s, ext_s, ev_s, x4[keep])
        return cox_hr(bs, ss)

    hr_s1, l_s1, u_s1 = seg_hr(0.0, 14.0)
    hr_s2, l_s2, u_s2 = seg_hr(14.0, 30.0)
    hr_s3, l_s3, u_s3 = seg_hr(30.0, tau4)

    h_c = nelson_aalen(obs4[:n4], ev4[:n4])
    h_t = nelson_aalen(obs4[n4:], ev4[n4:])
    taus4 = sorted([14.0, 30.0, 60.0, 90.0])
    haz_ratio = [float(na_at(h_t[0], h_t[1], tp) / na_at(h_c[0], h_c[1], tp)) for tp in taus4]
    spread4 = float(max(haz_ratio) / min(haz_ratio))
    seg_dev = float(max(abs(np.log(hr_s1) - np.log(hr_g)), abs(np.log(hr_s3) - np.log(hr_g))))
    ph_code = "PH_VIOLATED" if (spread4 > TH_SPREAD or seg_dev > TH_SEG_DEV) else "PH_OK"
    single_hr = "SINGLE_HR_REJECTED" if ph_code == "PH_VIOLATED" else "SINGLE_HR_OK"
    print("全局单值 %s  记录=%d 事件=%d" % (hr_str(hr_g, l_g, u_g), rec4, int(np.sum(ev4))))
    print("分段  0-14 天 %s" % hr_str(hr_s1, l_s1, u_s1))
    print("分段 14-30 天 %s" % hr_str(hr_s2, l_s2, u_s2))
    print("分段 30-90 天 %s" % hr_str(hr_s3, l_s3, u_s3))
    print("累积风险比 H_t/H_c: %d 天=%.4f  %d 天=%.4f  %d 天=%.4f  %d 天=%.4f  极差=%.4f"
          % (taus4[0], haz_ratio[0], taus4[1], haz_ratio[1],
             taus4[2], haz_ratio[2], taus4[3], haz_ratio[3], spread4))
    print("段间 log HR 偏离全局最大=%.4f  判定=%s  %s" % (seg_dev, ph_code, single_hr))
    print("再叠一层: 处理组只随访 30 天时 %s  双组随访满 90 天时 %s"
          % (hr_str(hr_sw, l_sw, u_sw), hr_str(hr_g, l_g, u_g)))

    assert hr_s1 < 0.80 and hr_s3 > 1.30, (hr_s1, hr_s3)
    assert hr_g > hr_s1 + 0.10, (hr_g, hr_s1)
    assert np.sign(b_g) != np.sign(np.log(hr_s1)), (b_g, hr_s1)
    assert ph_code == "PH_VIOLATED" and single_hr == "SINGLE_HR_REJECTED"
    assert spread4 > TH_SPREAD, spread4
    assert hr_sw < 1.0 < hr_g, (hr_sw, hr_g)

    # ------------------------------ 5 COMPETING_RISK
    print("\n== 5 竞争风险: 把另一事件当删失会虚高发生率 ==")
    n5, tau5, lam_ref, lam_rep = 1400, 60.0, 0.006, 0.020

    def build_arm(lam_r):
        t_ref = RNG.exponential(1.0 / lam_ref, size=n5)
        t_oth = RNG.exponential(1.0 / lam_r, size=n5)
        first = np.minimum(t_ref, t_oth)
        cause = np.where(t_ref <= t_oth, 1, 2)
        t_obs = np.minimum(first, tau5)
        c_obs = np.where(first > tau5, 0, cause)
        return t_obs, c_obs

    time_a, cause_a = build_arm(lam_rep)
    time_b, cause_b = build_arm(0.035)
    naive_a = cif_km_naive(time_a, (cause_a == 1).astype(int), tau5)
    aj_a = cif_aalen_johansen(time_a, cause_a, 1, tau5)
    naive_b = cif_km_naive(time_b, (cause_b == 1).astype(int), tau5)
    aj_b = cif_aalen_johansen(time_b, cause_b, 1, tau5)
    infl_pp = naive_a - aj_a
    infl_rel = infl_pp / aj_a
    comp_code = "COMPETING_RISK"
    print("观察窗 %.0f 天 退款强度=%.4f 复购强度 A=%.4f B=%.4f" % (tau5, lam_ref, lam_rep, 0.035))
    print("单臂退款: naive(把复购当删失)=%.4f  Aalen-Johansen=%.4f" % (naive_a, aj_a))
    print("虚高 %.2f pp = 相对虚高 %.2f%%" % (100.0 * infl_pp, 100.0 * infl_rel))
    print("干预只提复购强度(退款潜在风险不变): naive 变化=%.2f pp  AJ 变化=%.2f pp"
          % (100.0 * (naive_b - naive_a), 100.0 * (aj_b - aj_a)))
    print("判定=%s: naive 读出'券对退款毫无影响', AJ 读出实际退款确实下降" % comp_code)

    assert infl_rel > TH_INFL_REL, infl_rel
    assert naive_a > aj_a and naive_b > aj_b
    assert abs(naive_b - naive_a) < 0.02, (naive_b, naive_a)
    assert aj_b < aj_a - 0.02, (aj_b, aj_a)
    assert comp_code == "COMPETING_RISK"

    # ------------------------------ 6 Cox 可验证性
    print("\n== 6 Cox 可验证性: 与 log-rank / KM 基线对账 ==")
    oe_lr, chi_lr, p_lr = log_rank(harm_t, harm_e, harm_x)
    z_cox = b_h / se_h
    b_flip, se_flip, _, _, _ = cox_fit(np.zeros(2 * n3), harm_t, harm_e, 1.0 - harm_x)
    hr_flip, _, _ = cox_hr(b_flip, se_flip)
    ctl_h = nelson_aalen(obs_c, ev_c)
    ctl_km = km_curve(obs_c, ev_c)
    s_cox = np.exp(-ctl_h[1])
    s_km = np.array([km_at(ctl_km[0], ctl_km[1], tv) for tv in ctl_h[0]])
    base_gap = float(np.max(np.abs(s_cox - s_km)))
    print("log-rank O-E=%.4f chi2=%.4f p=%.6f | Cox beta=%.4f se=%.4f z=%.4f"
          % (oe_lr, chi_lr, p_lr, b_h, se_h, z_cox))
    print("标签取反后 beta=%.4f HR=%.4f (应为原 HR %.4f 的倒数 %.4f)"
          % (b_flip, hr_flip, hr_h, 1.0 / hr_h))
    print("|z|=%.4f  sqrt(chi2)=%.4f  差=%.4f" % (abs(z_cox), float(np.sqrt(chi_lr)),
                                               abs(abs(z_cox) - float(np.sqrt(chi_lr)))))
    print("对照组 Breslow 基线 exp(-H0) 与 KM 最大偏差=%.6f" % base_gap)

    assert np.sign(b_h) == np.sign(oe_lr), (b_h, oe_lr)
    assert abs(abs(z_cox) - float(np.sqrt(chi_lr))) < 0.65, (z_cox, chi_lr)
    assert abs(b_flip + b_h) < 1e-3, (b_flip, b_h)
    assert abs(hr_flip - 1.0 / hr_h) < 1e-3, (hr_flip, hr_h)
    assert base_gap < 0.02, base_gap
    assert abs(g_g) < 5e-3, g_g

    print("\n口径备查: PH 夹具分段风险比 0-14=%.2f 14-30=%.2f 30-90=%.2f "
          "(分段点 %d/%d/%d/%d 天)"
          % (ratios4[0], ratios4[1], ratios4[2], taus4[0], taus4[1], taus4[2], taus4[3]))
    print("判据阈值(构造设定, 非业务标定): RMST 相对偏差>%.2f | log HR 偏倚>%.2f | "
          "累积风险比极差>%.2f | 段间偏离>%.2f | 竞争虚高>%.2f"
          % (TH_CENSOR_REL, TH_LOG_HR, TH_SPREAD, TH_SEG_DEV, TH_INFL_REL))
    print("[✓] Skill-Survival-Causal-Effect 测试通过")


main()
```

## ④ 技能关联

**前置（prerequisite）**：
- [[Skill-Customer-Survival-Analysis]]：KM / Cox / concordance index 的描述性底座。本卡复用它的估计器，但把问题从「预测多久」换成「干预改变了多少」；c-index 对本卡的因果结论没有任何约束力，这一分工必须在读代码前先建立。
- [[Skill-DiD-Difference-in-Differences]]：面板差中差消掉时不变的组间差异，本卡消掉的是**随访窗与删失处置**造成的差异；同一个干预用两套口径给出互补结论，任一方单独成立都不该直接放量。

**延伸 / 可组合（combinable）**：
- [[Skill-Repurchase-Trigger-Timing-Model]]：复购时点预测（该在哪个时点推送）。本卡回答「推送到底把复购时间提前了多少、这个结论在什么窗长下翻面」，两者共用同一张人时表，一个负责排程一个负责归因。
- [[Skill-Uplift-Modeling]]：二分类增量建模（谁被干预才会转化）。把结果变量从「是否转化」换成「事件时间」就是本卡；本卡的四条判据（删失/风险集/窗/PH）同样适用于它的标签构造，尤其是暴露时点晚于分组时的那一类。
- [[Skill-Sensitivity-Analysis-Causal]]：Rosenbaum Γ 界量化「未测量混淆要多强才能推翻结论」。本卡处理的是**可由设计消除**的结构性错误（口径与风险集），顺序上应先做完本卡六条，再去谈 Γ——否则 Γ 界建立在已经被 immortal time 污染过的差值上。
- [[Skill-Policy-Learning-Observational]]：观察数据上的策略学习，其奖励项若取「存活时间增量」，必须先通过本卡的 PH 与随访窗判据，否则策略学到的是窗长差异而不是干预效应。

## ⑤ 商业价值评估

- **口径**：本卡交付的是**带适用边界的效果判断**（六条判据 + 每个结论的失效条件），不是效应大小本身。ROI 按「避免一次按错误口径得出的放量/停投决策」的机会成本估，③ 的 HR 与 pp 差值是合成夹具，**不可直接换算成金额**。
- **算式**：年化避免损失 = 一年中口径争议的评估数 N × 单次涉及的投放金额 M × 误判造成的超额损失比例 r。取 N=12、M=25 万元、r=0.10 → 12 × 25 × 0.10 = **30 万元/年**（口径示例，非企业实测）。单次价值可直接读 ③ 的两个「方向级」差异：随访窗未统一时同一结论从 -0.1973 翻到 +0.1245（32.18 pp），静态暴露标签把 HR 从 0.7797 假报到 0.4699——这两类误差都不是「估得不准」，而是「结论反了」。
- **未验证项**：① N / M / r 三个参数未用企业真实数据核验；② 判据阈值（`CENSOR_DROP_BIAS` 的 15%、`IMMORTAL_TIME` 的 log 差 0.15、`PH_VIOLATED` 的极差 1.25 与段间偏离 0.30、竞争事件相对虚高的 30%）是构造设定，真实业务应按类目复购周期重新标定，本卡不给出普适阈值；③ 分段点 14 / 30 / 90 天取自母婴耐用品的常见复购节奏假设，未经该企业数据验证；④ 竞争风险部分假设退款与复购的潜在发生时间相互独立，现实里二者可能同源于商品质量，此时 AJ 差值只能当上界；⑤ 本卡只保证「结论随口径如何变化」，不对任何真实券/促销的实际效应作断言。
- **实施难度**：⭐⭐⭐⭐☆（不需要新依赖，但要改数据契约：暴露必须有真实时点、事件表要带 `cause`、两臂随访窗要在报表里显式声明；难点在把「人时表 + 延迟入组」落进现有 BI 口径）。
- **优先级**：⭐⭐⭐⭐☆（AD-07 的核心交付物之一；本卡的六条判据里有两条能让结论直接翻面，属于「不修就会持续产出反向决策」的类别）。
- **依据**：Kaplan-Meier、Breslow 偏似然、log-rank、延迟入组风险集与 Aalen-Johansen 累计发生均为方法口径名，本卡不引用具体文献号；③ 全部数字来自其在 cwd=仓库根、`PYTHONPATH=.` 下的实测 stdout，三个 `PYTHONHASHSEED` 下逐字节一致。
