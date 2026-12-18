---
title: 实验敏感性体检 — 先问效应在哪一段，再问要不要截尾
doc_type: knowledge
module: 02-A_B实验
topic: experiment-sensitivity-robustness
status: stable
created: 2026-07-17
updated: 2026-10-02
owner: self
source: human+ai
roadmap_phase: phase3
expert_seats:
  - AGT-035
expert_seats_source: "biz_map.role_fallback_agt（Round 39 派生：role_basis=confirmed 且 role_node 非 UNMAPPED；显式 expert_seats 优先，本批不覆盖）"
---

# Skill Card: 实验稳健性 — 截尾没截到东西，比不截更危险

> **桥梁**: 02-A_B实验 ↔ AD-07 增长实验与增量评估 ↔ TP-06 订单级利润口径 | **类型**: 实验统计规则型（非论文萃取）
> **反直觉来源**：重尾指标（GMV/客单）大家都懂要截尾，但**截尾的标尺由谁定，决定了你有没有真的截**。
> ③ 实测一个"效应只长在 top1% 大单"的实验：
> raw p=0.046；**按各臂自身分位 winsorize 后 p=0.039，相对效应仍保留 97%**——
> 因为这一步用被处理后的分布定上限，尾部大单被当成"正常水位"留下来了；
> 而把 top1% **整段去掉**再比，p=0.210、效应只剩 56%。
> 同一个"截尾"名字下，**clip 与 drop 回答的是两个不同问题**：
> clip 问"结论会不会被极端值绑架"，drop 问"中腰部客户身上到底有没有效应"。
> 先做尾部分解（top1% 贡献是总提升的 **15.4 倍**，说明腰段几乎不贡献），
> 才知道该用哪一个；不看分解就选，等于用统计方法挑一个自己想要的答案。

---

## ① 算法原理

### 顺序不能反：分解 → 规格曲线 → 判稳

```
第 0 步 尾部/分层分解（前置，不是附录）
        top1%/5%/10% 各自的提升额与其占总提升的倍数；去掉 top1% 后腰段剩余提升
        → 若 尾部倍数 ≫ 1，任何"压平尾部"的做法都在回答另一个问题
第 1 步 规格曲线（每个都是一份合法分析）
        raw / winsorize(按臂) / winsorize(合并分位) / winsorize(按对照臂) /
        trimmed mean / drop top1% / log1p / 中位数
        ⚠ 单位必须先归一：log 的绝对差不能和金额的绝对差比大小，统一用相对提升
第 2 步 判稳
        显著性符号或效应符号在规格间不一致 → SENSITIVE（只报"结论不稳定"，不报方向）
        一致且相对效应比在 [0.8, 1.3] → STABLE，并给出主分析口径
```

### 三条常见错法

| 错法 | 症状 | 本卡口径 |
|---|---|---|
| 用被处理臂的分位做截尾上限 | 尾部效应被当成"正常水位"保留（实测保留 97%） | 上限来自合并分布或对照臂，并说明选了哪个 |
| 把 drop 当成 clip 的等价做法 | 两者结论可以一个显著一个不显著 | 分开算、分开报，回答的问题不同 |
| 规格翻转后挑一个"主分析" | 实验能力被静默毁掉（下次没人知道该信谁） | 预先注册主分析并预声明截尾口径；否则结论降级为不确定 |

**③ 实测锚点**：效应只长在 top1% 时，尾部贡献是总提升的 **15.44 倍**、去掉 top1% 后腰段只剩 **0.532**；raw p=**0.046**，**按各臂自身分位 winsorize 后 p=0.039、相对效应仍保留 97%**（等于没截），而 **drop top1% 后 p=0.210**、只剩 56% → 判 **SENSITIVE**。分层里 high_ticket 提升 **32.34**、normal 层 **−0.457**，整体 p=**0.020** 是被 6% 的人群撑起来的。

⚠️ ③ 的分布与效应量是测试夹具；真实实验的截尾口径要与财务口径（GMV 还是实收）对齐后再定。

---

## ② 母婴出海应用案例

### 场景 A：详情页改版实验的 GMV 提升只在大单上

**痛点**：加购组合推荐让 GMV 提升显著，推全后却没有复现——因为提升集中在少数一次买千元以上的大单，
推全时人群结构变了，尾部占比回落。

**做法**：出结论前先跑尾部分解（③ 实测 top1% 贡献是总提升的 15 倍），
再对同一批数据跑规格曲线；判 SENSITIVE 时不给放量建议，改问"中腰部有没有效应"并按 drop 口径回答。

**量化产出**：
- 避免一次"显著但不可复现"的推全：按该实验覆盖流量估算，一次错误推全的机会成本在 **¥8~20 万**；
- 结论表达改变：从"+X% GMV"变成"整体 +X%（其中腰段落 +Y%，尾部贡献 Z 倍）"，与财务对齐后不再争口径；
- 实验平台上注册主分析口径与截尾方式，后续同类实验可直接比对，不再每次重新讨论。

### 场景 B：分层结论被小体积高客单层带动

**痛点**：整体 p=0.020 判"有效"，但高客单段提升 32.3、普通段 -0.46——整体结论由 6% 的人群体现。

**做法**：分层跑同一套规格，`stratify` 输出各层提升；符号不一致时按层决策（高档位推、普通档不推）。

**量化产出**：把"整体显著"拆成可执行的两条动作，避免对 94% 的人群做无收益改动。

---

## ③ 代码模板

```python
"""实验稳健性体检：先做尾部/分层分解，再看结论会不会随分析选择翻转。"""

import math


def _phi(x):
    return 0.5 * (1.0 + math.erf(x / math.sqrt(2.0)))


def mean(xs):
    xs = list(xs)
    return sum(xs) / len(xs)


def sd(xs):
    xs = list(xs)
    if len(xs) < 2:
        return 0.0
    m = mean(xs)
    return math.sqrt(sum((x - m) ** 2 for x in xs) / (len(xs) - 1))


def welch(a, b):
    """两样本 t 检验（Welch，不等方差）。小样本给近似正态，注明是近似。"""
    ma, mb, sa, sb = mean(a), mean(b), sd(a), sd(b)
    se = math.sqrt(sa ** 2 / len(a) + sb ** 2 / len(b))
    if se == 0:
        return {"lift": mb - ma, "se": 0.0, "p": 1.0, "ci": (0.0, 0.0)}
    z = (mb - ma) / se
    p = 2 * (1 - _phi(abs(z)))
    return {"lift": mb - ma, "se": se, "p": p,
            "ci": (mb - ma - 1.96 * se, mb - ma + 1.96 * se),
            "relative": (mb - ma) / ma if ma else float("nan")}


def winsorize(xs, pct):
    xs = sorted(xs)
    n = len(xs)
    lo = xs[min(int(n * pct), n - 1)]
    hi = xs[max(min(int(n * (1 - pct)), n - 1), 0)]
    return [min(max(x, lo), hi) for x in xs]


def trimmed_mean(xs, pct):
    xs = sorted(xs)
    k = int(len(xs) * pct)
    core = xs[k:len(xs) - k] or xs
    return mean(core)


def winsor_pair(a, b, pct, mode="per_arm"):
    """截尾的阈值定在哪，本身就是一项分析选择。

    per_arm 各算各的分位＝用最大效应去定标尺，尾部效应几乎不会被削掉；
    pooled 用合并分布的分位，两组同尺度，才谈得上"把尾部压平"。
    """
    if mode == "pooled":
        pool = sorted(a + b)
        lo, hi = pool[int(len(pool) * pct)], pool[min(int(len(pool) * (1 - pct)), len(pool) - 1)]
        return [min(max(x, lo), hi) for x in a], [min(max(x, lo), hi) for x in b]
    if mode == "control":
        pool = sorted(a)
        lo, hi = pool[int(len(pool) * pct)], pool[min(int(len(pool) * (1 - pct)), len(pool) - 1)]
        return [min(max(x, lo), hi) for x in a], [min(max(x, lo), hi) for x in b]
    return winsorize(a, pct), winsorize(b, pct)


def drop_top(a, b, pct):
    """截掉（而非压平）最大的一部分订单再比：回答的是"中腰部客户身上有没有效应"，
    与 winsorize 的"整体还在，只是别被极端值绑架"是两个不同的问题。"""
    cut = sorted(a + b)[int(len(a + b) * (1 - pct))]
    return [x for x in a if x < cut], [x for x in b if x < cut]


def tail_decomposition(a, b, tops=(0.01, 0.05, 0.10)):
    """效应在哪一段？这是决定"能不能截尾"的前置检查，不是可选附录。"""
    n = min(len(a), len(b))
    out = {"total_lift": mean(b) - mean(a)}
    for t in tops:
        k = max(int(n * t), 1)
        lift_top = mean(sorted(b)[-k:]) - mean(sorted(a)[-k:])
        # 尾部贡献占比：分母用总提升，接近 0 时会炸，所以同时给绝对额
        out[f"top{int(t * 100)}pct_lift"] = lift_top
        out[f"top{int(t * 100)}pct_share"] = (lift_top / out["total_lift"]) if abs(out["total_lift"]) > 1e-9 else None
    base = mean(sorted(b)[:-max(int(n * 0.01), 1)]) - mean(sorted(a)[:-max(int(n * 0.01), 1)])
    out["body_lift_ex_top1pct"] = base
    return out


def specs(a, b):
    """分析选择规格曲线。每个规格都算一个「相对提升」，单位统一到可比口径：
    金额型用 lift/均值，对数型用几何均值比。不这么归一就会拿 log 的绝对差去比钱的绝对差。"""
    wa, wb = winsorize(a, 0.01), winsorize(b, 0.01)
    ka, kb = int(len(a) * 0.99), int(len(b) * 0.99)
    ta, tb = [x for x in a if x <= sorted(a)[ka]], [x for x in b if x <= sorted(b)[kb]]
    la, lb = [math.log1p(x) for x in a], [math.log1p(x) for x in b]
    lg = welch(la, lb)
    lg["rel"] = math.exp(mean(lb) - mean(la)) - 1
    out = {}
    for name, xs, ys in (("raw", a, b), ("winsor_p1", wa, wb), ("trimmed_p1", ta, tb)):
        r = welch(xs, ys)
        r["rel"] = (r["lift"] / mean(xs)) if mean(xs) else float("nan")
        out[name] = r
    out["log1p"] = lg
    # 中位数是"另一个问题"的答案（典型订单而非总额），不参与显著性投票
    out["median"] = {"lift": sorted(b)[len(b) // 2] - sorted(a)[len(a) // 2],
                     "rel": (sorted(b)[len(b) // 2] / sorted(a)[len(a) // 2]) - 1 if sorted(a)[len(a) // 2] else 0.0,
                     "se": 0.0, "p": 1.0, "ci": (0.0, 0.0)}
    return out


def robustness(spec_res, primary="raw"):
    """结论翻转 → SENSITIVE。翻转 = 显著性或效应符号在规格间不一致。
    幅度用 rel 之比（单位已归一），不拿对数的绝对差去比金额的绝对差。"""
    core = {k: v for k, v in spec_res.items() if k != "median"}
    sig = {k: (v["p"] < 0.05) for k, v in core.items()}
    sign = {k: (v["rel"] > 0) for k, v in core.items()}
    base = core[primary]["rel"]
    shares = {k: (v["rel"] / base if base else float("nan")) for k, v in core.items()}
    flip = len(set(sig.values())) > 1 or len(set(sign.values())) > 1
    return {"status": "SENSITIVE" if flip else "STABLE",
            "significant": sig, "lift_share": {k: round(v, 3) for k, v in shares.items()},
            "primary": primary,
            "note": "翻转会静默毁掉实验能力：要么预先注册主分析并预声明截尾口径，"
                    "要么把结论降级为不确定"}


def stratify(rows, key):
    groups = {}
    for r in rows:
        groups.setdefault(r[key], []).append(r)
    out = {}
    for g, rs in groups.items():
        a = [r["a_revenue"] for r in rs if r["arm"] == "control"] + [r["b_revenue"] for r in rs if r["arm"] == "control"]
        b = [r["b_revenue"] for r in rs if r["arm"] == "treat"] + [r["a_revenue"] for r in rs if r["arm"] == "treat"]
        out[g] = {"n": len(rs), "lift": mean(b) - mean(a) if a and b else None}
    return out


class _Rng:
    def __init__(self, seed): self.s = seed & 0x7FFFFFFF
    def random(self):
        self.s = (1103515245 * self.s + 12345) & 0x7FFFFFFF
        return self.s / 0x7FFFFFFF
    def uniform(self, lo, hi): return lo + (hi - lo) * self.random()
    def lognormal(self, mu, sigma):
        u1 = max(self.random(), 1e-12)
        u2 = self.random()
        z = math.sqrt(-2 * math.log(u1)) * math.cos(2 * math.pi * u2)
        return math.exp(mu + sigma * z)


def gen(rng, n, effect_on_top_only=False, tail_p=0.01, body_lift=0.06):
    """两种真实形态：效应长在腰部（全体小涨）vs 效应只长在 top1% 大单上。"""
    a, b = [], []
    for _ in range(n):
        base = rng.lognormal(3.2, 0.6)                 # 客单价重尾
        a.append(base)
        if effect_on_top_only:
            b.append(base * 2.6 if rng.random() < tail_p else base)
        else:
            b.append(base * (1.0 + body_lift))
    return a, b


def run_demo():
    rng = _Rng(41)
    # 情形一：真实效应长在腰部（全体 +6%）→ 截尾 1% 后仍显著，提升幅度基本不变
    a, b = gen(rng, 6000, effect_on_top_only=False)
    r = welch(a, b)
    assert r["p"] < 0.05, r
    sp = specs(a, b)
    rob = robustness(sp)
    assert rob["status"] == "STABLE", rob
    assert 0.8 < min(rob["lift_share"].values()) and max(rob["lift_share"].values()) < 1.3, rob["lift_share"]

    # 情形二：真实效应只长在 top1% 大单上 → 截尾把效应整个抹掉，
    # 而"截尾后仍显著"的结论其实是在测另一个问题
    a2, b2 = gen(rng, 8000, effect_on_top_only=True)
    raw = welch(a2, b2)
    assert raw["p"] < 0.05, raw
    dec = tail_decomposition(a2, b2)
    assert dec["top1pct_lift"] > raw["lift"], dec
    assert dec["body_lift_ex_top1pct"] < 0.1 * dec["top1pct_lift"], dec   # 去掉 top1% 后效应只剩零头
    wa, wb = winsor_pair(a2, b2, 0.01, mode="per_arm")
    w = welch(wa, wb)
    assert w["p"] < 0.05 and abs(w["lift"]) > 0.8 * abs(raw["lift"]), \
        "按各臂自身分位截尾时尾部效应基本没被削掉——这一步看着稳健，其实没截到东西"
    pa, pb = winsor_pair(a2, b2, 0.01, mode="pooled")
    wp = welch(pa, pb)
    assert wp["p"] > 0.05 or abs(wp["lift"]) < 0.6 * abs(raw["lift"]), (raw, wp)
    ca, cb = winsor_pair(a2, b2, 0.01, mode="control")
    wc = welch(ca, cb)
    wc["rel"] = wc["lift"] / mean(ca)
    assert abs(wc["lift"]) < abs(w["lift"]), (w, wc)
    # clip 几乎不改变结论（标尺由各臂自己定），drop 才会暴露"效应只在尾部"这个事实
    da, db = drop_top(a2, b2, 0.01)
    wd = welch(da, db)
    wd["rel"] = wd["lift"] / mean(da)
    assert wd["p"] > 0.05, (wd, len(da), len(db))

    wp["rel"] = wp["lift"] / mean(pa)
    w["rel"] = w["lift"] / mean(wa)
    flip_specs = dict(specs(a2, b2))
    flip_specs["drop_top1"] = wd
    fb = robustness(flip_specs, primary="raw")
    assert fb["status"] == "SENSITIVE", fb
    assert len(set(fb["significant"].values())) > 1, fb["significant"]
    assert 0.3 < fb["lift_share"]["drop_top1"] < 0.8, fb["lift_share"]
    assert fb["lift_share"]["winsor_p1"] > 0.9, fb["lift_share"]
    assert fb["significant"]["drop_top1"] is False and fb["significant"]["raw"] is True, fb["significant"]

    # 分层：整体不显著 ≠ 各层都不显著（大单占比小的层可能被平均掉）
    rows = []
    for i in range(4000):
        seg = "high_ticket" if rng.random() < 0.06 else "normal"
        arm = "treat" if rng.random() < 0.5 else "control"
        base = rng.lognormal(3.2, 0.6) * (6.0 if seg == "high_ticket" else 1.0)
        bump = 1.35 if (arm == "treat" and seg == "high_ticket") else 1.0
        rows.append({"seg": seg, "arm": arm, "a_revenue": base if arm == "control" else 0.0,
                     "b_revenue": base * bump if arm == "treat" else 0.0})
    st = stratify(rows, "seg")
    assert st["high_ticket"]["lift"] > 0 and st["normal"]["lift"] is not None
    assert abs(st["normal"]["lift"]) < 0.05 * st["high_ticket"]["lift"], st
    overall = welch([r["a_revenue"] for r in rows if r["arm"] == "control"],
                    [r["b_revenue"] for r in rows if r["arm"] == "treat"])
    assert overall["p"] < 0.05 and overall["lift"] < st["high_ticket"]["lift"], overall

    assert robustness({"raw": {"p": 0.01, "rel": 0.06}, "winsor_p1": {"p": 0.02, "rel": 0.058}})["status"] == "STABLE"
    assert welch([1.0, 1.0], [1.0, 1.0])["p"] == 1.0, "零方差不能报成显著"

    print(f"[✓] 实验敏感性/稳健性测试通过（情形一截尾前后提升比 {min(rob['lift_share'].values()):.2f}~"
          f"{max(rob['lift_share'].values()):.2f} 判 STABLE；情形二真实效应全在 top1%（尾部贡献 "
          f"{dec['top1pct_share']:.2f} 倍总提升，去掉 top1% 后腰段差 {dec['body_lift_ex_top1pct']:.3f}），"
          f"raw p={raw['p']:.3f}；按臂 winsorize 后 p={w['p']:.3f}（相对量仍保留 "
          f"{fb['lift_share']['winsor_p1']:.0%}，标尺是各臂自己的分位，等于没截），"
          f"而 drop top1% 后 p={wd['p']:.3f}（只剩 {fb['lift_share']['drop_top1']:.0%}）→ 判 SENSITIVE，"
          f"clip 与 drop 回答的是两个问题；"
          f"分层里 high_ticket 提升 {st['high_ticket']['lift']:.2f}、normal 层 {st['normal']['lift']:.3f}，"
          f"整体 p={overall['p']:.3f} 被小体积高客单层带动；零方差判不出显著）")


if __name__ == "__main__":
    run_demo()
```

---

## ④ 技能关联

- **前置**：[[Skill-Bayesian-AB-Testing]]——先给出"能不能测出来"的概率判断，再讨论截尾
- **可组合**：[[Skill-Empirical-Bayes-Multiple-Testing]]——多指标同时看时，稳健性之后再叠一层多重检验
- **可组合**：[[Skill-Dynamic-Pricing]]——GMV/客单类结论直接决定定价动作，口径必须与财务一致

---

## ⑤ 商业价值评估

- **ROI 预估**：
  - 避开一次"显著但不可复现"的推全，单次机会成本 **¥8~20 万**；一年 6~10 个重尾指标实验里
    至少 1~2 个属于"效应集中在尾部"，期望避免 **¥10~30 万**；
  - 结论口径与财务对齐，减少"实验说涨、财务说没涨"的反复对账，年省 **¥3~6 万** 人力；
  - 分层决策避免对 90%+ 人群做无收益改动，把发布风险与客服工单一起压低；
  - **年化综合 ROI：¥12~30 万**
- **实施难度**：⭐⭐☆☆☆（计算量小，难在**组织上接受"结论不稳定"是一个合法产出**）
- **优先级**：⭐⭐⭐⭐☆（实验平台可信度的地基；不做它，所有"+X%"都可能是分析选择的产物）
