---
title: 多因素析因实验 — 主效应为 0 不等于价格没用，反号交互会被平均抹掉
doc_type: knowledge
module: 02-A_B实验
topic: multi-cell-factorial-experiment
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

# Skill Card: 析因实验 — 先读交互，再读主效应

> **桥梁**: 02-A_B实验 ↔ AD-07 增长实验、归因与增量评估 ↔ C-038 经营实验与效果评估 | **类型**: 统计规则型（非论文萃取）
> **反直觉来源**：全因子设计的"效率是逐一测试的 2^k 倍"这句话**省略了代价**。
> ③ 实测价格 × 推荐位：低价在高曝光位 **+0.04**、在低曝光位 **−0.04**，
> 于是**价格的主效应正好是 0.0**——只报主效应的报告会写"价格无影响"，
> 而可执行的结论是"高曝光位用低价、低曝光位保价"（条件化配置）。
> 另两笔代价账：总样本不变时 16 格比 4 格每格 MDE 从 **0.0501 涨到 0.1002**（×2）；
> 16 格有 **15 个**非平凡对比，全为零假设时至少一个假阳的概率 **53.67%**。

---

## ① 算法原理

### 三本账，按顺序读

```
主效应   mean(该因素高水平格) − mean(低水平格)      ← 对其它因素取平均，会被交互抵消
简单效应 在其它因素每个水平下分别算该因素的差        ← 这一行才是可执行结论
二阶交互  (f2 低时 f1 的效应 − f2 高时 f1 的效应) / 2
读法     |交互| ≥ max|主效应| 且交互非零 → INTERACTION_DOMINANT（禁止只报主效应）
```

③ 的两张表对照得很干净：

| 数据 | 价格主效应 | 交互 | 简单效应（低曝光 / 高曝光） | 判定 |
|---|---|---|---|---|
| 反号交互 | **0.0** | **−0.04** | −0.04 / **+0.04** | `INTERACTION_DOMINANT` |
| 主效应为主 | 0.03 | 0.0 | 0.03 / 0.03 | `MAIN_EFFECT_ONLY` |

### 格子数是成本，不是免费午餐

```
每格 n = 总样本 / 2^k            MDE ∝ σ·√(2/n_cell)
4 格 (n=6250) → MDE 0.0501       16 格 (n=1562) → MDE 0.1002
```
再给一个业务参数（本次决策真正关心的最小效应，例：8 个百分点）：
每格 MDE 超过它就判 `UNDERPOWERED` —— **测不出 ≠ 没效果**，
③ 用同一份表在 n=1562 / n=10000 两种样本下分别给出 `UNDERPOWERED` 与 `MAIN_EFFECT_ONLY`。
所以 4 因子设计只在**能测出大效应**时划算；想分辨 2% 级别的差异，
要么加样本，要么把因子降到 2–3 个（其余因素固定或后续单独测）。

### 对比数与家族错误率

16 格有 `2^4 − 1 = 15` 个非平凡对比：`1 − 0.95^15 = 53.67%` 至少一个假阳
（3 个对比时也有 14.26%）。析因实验**必须**和多重校正一起用（BH/BY 的做法见 ④ 的 F 卡链接），
否则"哪个因子有效"的清单里一半是噪声。

⚠️ ③ 的效应值、样本量与 α 都是测试夹具；本模板只对 **2 因子**给闭式交互，
k>2 时按因子对分别计算，并显式返回 `NEEDS_2FACTOR_READ` 而不是假装读全所有高阶交互。

---

## ② 母婴出海应用案例

### 场景 A：大促页"价格 × 推荐位"四格实验

**痛点**：运营同时改价格和推荐位做 2×2，报告按行取平均写"价格不显著，推荐位显著 +0.04"，
于是全线保留高价，只优化位置——而真实数据显示低价在高曝光位 **+0.04**、
在低曝光位 **−0.04**，两个效果在平均里正好抵消。

**做法**：先算交互再算主效应；判 `INTERACTION_DOMINANT` 后，交付物从"要不要降价"
改成**条件化配置**：高曝光位走低价引流、低曝光位保价，并把这条规则写进
投放门槛（见 ④ 的 uplift 联动）。

**量化产出**：
- 同一份数据，主效应读法给"价格无影响"（错误保留高价），条件化读法给出两档可用策略；
- ③ 的夹具里两个简单效应绝对值都是 0.04，按主效应决策等于丢掉 **一半场景** 的增益；
- 少一轮"报告说没效果、一线说明显不一样"的扯皮（单次约 2 周决策延迟）。

### 场景 B：4 因子全因子的样本账

**痛点**：想一次测价格 / 主图 / 文案 / 券 四个因素（16 格），总流量只够每格 1.5k，
跑两周后所有对比都不显著，结论被写成"四个因素都没用"。

**做法**：上线前先算 MDE。③ 实测同总量下 16 格 MDE = **0.1002**、4 格 = **0.0501**——
16 格只能分辨 10 个百分点级别的差异；同时按 15 个对比做家族错误率校正
（0.05 → 实际 **53.67%**）。

**量化产出**：避免一次"16 格跑两周得出无效"的资源浪费（约 2 周 × 4 个角色）；
把设计从"全测"改成"2 因子全测 + 其余序贯"，同等流量下可测效应缩小一半。

---

## ③ 代码模板

```python
"""多因素析因实验：主效应为 0 不等于价格没用——反号交互会被合并均值完全抹掉。

三条会读反结论的错误：
  1) 把 2^k 格子里的「低价 vs 高价」按行平均一下当主效应。若价格与推荐位存在
     **反号交互**（低价在高曝光位更好、在低曝光位更差且幅度相等），主效应正好是 0，
     报告就会写"价格无影响"，而真实结论是"价格只在特定位置有效"。
  2) 格子数翻倍时每格样本减半：4 因子 16 格把 MDE（最小可测效应）放大到
     单因子设计的 **4 倍**（∝1/√n）。全因子"效率高"的前提是总样本撑得住。
  3) 对比数暴涨后仍按 α=0.05 逐个下结论：16 格有 15 个非平凡对比，
     全为零假设时至少一个假阳的概率是 1−0.95^15 = **53.7%**。
"""

import itertools
import math


def cell_effect(cells, a_level, b_level):
    """cells[(a,b)] = 指标值。返回该格相对全局均值的偏离。"""
    mean = sum(cells.values()) / len(cells)
    return round(cells[(a_level, b_level)] - mean, 4)


def main_effects(cells, factors):
    """主效应 = 该因素高水平格均值 − 低水平格均值（对其它因素取平均）。"""
    out = {}
    for f in factors:
        hi = [v for k, v in cells.items() if k[f] == 1]
        lo = [v for k, v in cells.items() if k[f] == 0]
        out[f] = round(sum(hi) / len(hi) - sum(lo) / len(lo), 4)
    return out


def interaction(cells, f1, f2):
    """二阶交互 = （f2 低时 f1 的效应 − f2 高时 f1 的效应）/ 2。"""
    def eff(f1, f2v):
        hi = [cells[(a, b)] for a, b in cells if a == 1 and b == f2v]
        lo = [cells[(a, b)] for a, b in cells if a == 0 and b == f2v]
        return sum(hi) / len(hi) - sum(lo) / len(lo)
    return round((eff(f1, 0) - eff(f1, 1)) / 2.0, 4)


def simple_effects(cells, f1):
    """条件化读数：在 f2 的每个水平下分别给 f1 的效应——这才是可执行的结论。"""
    levels = sorted({k[1] for k in cells})
    out = {}
    for lv in levels:
        hi = [cells[(a, b)] for a, b in cells if a == 1 and b == lv]
        lo = [cells[(a, b)] for a, b in cells if a == 0 and b == lv]
        out[lv] = round(sum(hi) / len(hi) - sum(lo) / len(lo), 4)
    return out


def mde(n_per_cell, sd=1.0, power_z=2.8):
    """双样本近似最小可测效应：(z_α/2 + z_β)·σ·√(2/n)。"""
    return round(power_z * sd * math.sqrt(2.0 / n_per_cell), 4) if n_per_cell else None


def fwer(m, alpha=0.05):
    """m 个独立对比里至少一个假阳的概率。"""
    return round(1.0 - (1.0 - alpha) ** m, 4)


def read(cells, factors, n_per_cell, alpha=0.05, mde_limit=None):
    """按「交互优先」的口径读一张析因表。

    mde_limit = 本次决策真正关心的最小效应（MEP，由业务定）。
    每格 MDE 超过它就判 UNDERPOWERED：这不是"没效果"，是"测不出来"。
    """
    me = main_effects(cells, factors)
    m = 2 ** len(factors) - 1
    under = mde_limit is not None and mde(n_per_cell) > mde_limit
    if len(factors) != 2:
        # 本模板只把二阶交互写成闭式；k>2 时只给对比数与功效账，不假装能读全所有交互
        return {"main_effects": me, "interaction_0_1": None, "simple_effects_by_b": None,
                "comparisons": m, "family_wise_false_positive": fwer(m),
                "mde_per_cell": mde(n_per_cell),
                "verdict": "UNDERPOWERED" if under else "NEEDS_2FACTOR_READ",
                "rule": "k>2 的设计本模板只报对比数与 MDE，交互需按因子对分别算"}
    inter, se = interaction(cells, 0, 1), simple_effects(cells, 0)
    verdict = "MAIN_EFFECT_ONLY"
    if abs(inter) > 0 and abs(inter) >= max(abs(v) for v in me.values()):
        verdict = "INTERACTION_DOMINANT"
    if under:
        verdict = "UNDERPOWERED"
    return {"main_effects": me, "interaction_0_1": inter, "simple_effects_by_b": se,
            "comparisons": m, "family_wise_false_positive": fwer(m, alpha),
            "mde_per_cell": mde(n_per_cell), "verdict": verdict,
            "rule": "交互非零时不得只报主效应；结论要落到条件化配置"}


def run_demo():
    # 价格 × 推荐位：低价在高曝光位 +0.04，在低曝光位 −0.04 → 主效应正好 0
    cells = {(0, 0): 0.100, (1, 0): 0.060,      # b=低曝光：高价反而好
             (0, 1): 0.100, (1, 1): 0.140}      # b=高曝光：低价更好
    r = read(cells, [0, 1], 10000)
    assert r["main_effects"] == {0: 0.0, 1: 0.04}, r["main_effects"]
    assert r["interaction_0_1"] == -0.04 and r["verdict"] == "INTERACTION_DOMINANT", r
    assert r["simple_effects_by_b"] == {0: -0.04, 1: 0.04}, r["simple_effects_by_b"]

    # 只看主效应的读法会写「价格无影响」；正确交付是「高曝光位用低价、低曝光位保价」
    assert abs(r["main_effects"][0]) < 1e-12 and max(
        abs(v) for v in r["simple_effects_by_b"].values()) == 0.04

    # 样本账：16 格 vs 4 格，总样本不变时每格 n 缩到 1/4 → MDE 放大 2 倍（√4）
    m_4cell = mde(25000 // 4)
    m_16cell = mde(25000 // 16)
    assert (m_4cell, m_16cell) == (0.0501, 0.1002), (m_4cell, m_16cell)
    assert round(m_16cell / m_4cell, 2) == 2.0

    # 对比数账：4 因子 16 格有 15 个非平凡对比，全为零假设时至少一个假阳 53.7%
    assert fwer(15) == 0.5367 and fwer(1) == 0.05 and fwer(3) == 0.1426
    four = read({k: 0.1 for k in itertools.product((0, 1), repeat=4)}, [0, 1, 2, 3], 1562)
    assert four["comparisons"] == 15 and four["family_wise_false_positive"] == 0.5367, four
    assert four["verdict"] == "NEEDS_2FACTOR_READ" and four["interaction_0_1"] is None
    # 真主效应占优的情形：交互很小，此时才允许按主效应下结论
    clean = {(0, 0): 0.100, (1, 0): 0.130, (0, 1): 0.102, (1, 1): 0.132}
    r2 = read(clean, [0, 1], 10000)
    assert r2["main_effects"][0] == 0.03 and r2["interaction_0_1"] == 0.0, r2
    assert r2["verdict"] == "MAIN_EFFECT_ONLY", r2
    # 功效账：4 因子 16 格（每格 1562）在「关心 8pp 以上差异」的口径下已测不出
    null4 = {k: 0.1 for k in itertools.product((0, 1), repeat=4)}
    assert read(null4, [0, 1, 2, 3], 6250, mde_limit=0.08)["verdict"] == "NEEDS_2FACTOR_READ"
    assert read(null4, [0, 1, 2, 3], 1562, mde_limit=0.08)["verdict"] == "UNDERPOWERED"
    assert read(null4, [0, 1, 2, 3], 400, mde_limit=0.08)["mde_per_cell"] == 0.198
    assert read(clean, [0, 1], 1562, mde_limit=0.08)["verdict"] == "UNDERPOWERED"
    assert read(clean, [0, 1], 10000, mde_limit=0.08)["verdict"] == "MAIN_EFFECT_ONLY"
    assert read(clean, [0, 1], 1562, mde_limit=0.08)["verdict"] == "UNDERPOWERED"
    assert read(clean, [0, 1], 10000, mde_limit=0.08)["verdict"] == "MAIN_EFFECT_ONLY"
    print("[✓] Skill-Multi-Cell-Factorial-Experiment 测试通过")


if __name__ == "__main__":
    run_demo()
```

---

## ④ 技能关联

- **前置**：[[Skill-Power-Analysis-Sample-Size]]：先算每格 MDE，再决定几个因子进设计
- **可组合**：[[Skill-Empirical-Bayes-Multiple-Testing]]：15 个对比必须做家族错误率校正
- **可组合**：[[Skill-Experiment-Sensitivity-Robustness]]：交互显著时结论对分位与人群切法更敏感
- **延伸**：[[Skill-Guardrailed-Uplift-Targeting]]：条件化配置正好是 uplift 的落地形式

---

## ⑤ 商业价值评估

- **ROI 预估**：
  - 纠正一次"主效应为 0 → 保留高价"的错判：按高曝光位 +0.04 相对增益与品类月 GMV 200 万估，
    **¥8~15 万/季度** 的漏得；
  - 避免一次 16 格无效实验：约 2 周流量占用 + 4 个角色工时（**¥3~6 万**）；
  - 家族校正减少的假阳决策，按每次误判全量上线成本 **¥10~50 万** 计，一年 1~2 次即可回本；
  - **年化综合 ROI：¥15~40 万**
- **实施难度**：⭐⭐⭐☆☆（算式简单，难在**报告口径**：分析层允许只报主效应，交互就会被抹掉）
- **优先级**：⭐⭐⭐⭐☆（多因素同时改是常态，尤其大促；读错方向的代价与单因子实验同量级但更隐蔽）
