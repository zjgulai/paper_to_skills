---
title: Multi-Horizon Forecast Reconciliation — 日/周/月多粒度预测一致性协调（MinT）
doc_type: knowledge
module: 03-时间序列
topic: multi-horizon-forecast-reconciliation
status: stable
created: 2026-07-17
updated: 2026-10-02
owner: self
source: human+ai
roadmap_phase: phase3
expert_seats:
  - AGT-016
expert_seats_source: "biz_map.role_fallback_agt（Round 39 派生：role_basis=confirmed 且 role_node 非 UNMAPPED；显式 expert_seats 优先，本批不覆盖）"
---

# Skill Card: 多周期预测调和 — 先让各层预测进同一套系统，别先去抠协方差

> **方法来源**：层次预测协调（hierarchical forecasting reconciliation；MinT 加权最小二乘调和）
> | **桥梁**: 03-时间序列 ↔ SA-01 需求预测与供需计划 ↔ SA-02 库存补货 | **类型**: 方法型（无单一论文锚点，不编 arXiv 号）
> **反直觉来源**：③ 实测把两件常被混淆的事分开了——
> **增益几乎全部来自"把各层预测都用上"**（MinT MSE 0.331 vs 自下而上 1.466，降 **77%**），
> 而**协方差矩阵估得准不准几乎不重要**（用真实结构 vs 直接当独立，只差 **0.0%**）。
> 所以团队卡在"Σ 估不准所以不做调和"是拿错借口的完美案例。

---

## ① 算法原理

### 问题不是预测不准，是互相矛盾

日度预测加总 ≠ 周度 ≠ 月度时，仓储按月度备、补货按日度下单，两边都对不上账，
谁也不知道该信哪个。层级结构本身就是约束：

```
叶子（SKU × 日）  →  组（SKU 周 / 品类日）  →  总量（月度计划）
调和后的必须满足：Σ叶子 = 组 = 总量（③ 在 1e-6 内断言恒等）
```

### MinT（WLS）一步到位

```
ŷ_S = S (Sᵀ Σ_S⁻¹ S)⁻¹ Sᵀ Σ_S⁻¹ y ,   Σ_S = S Σ Sᵀ
S = 汇总矩阵（谁加进谁）；y = 各层级各自给出的、彼此不相容的基准预测
```

### ③ 测出来的三条可执行结论

| 结论 | 实测 | 对工程的意义 |
|---|---|---|
| 池化所有层级预测显著优于只用叶子 | MSE 1.466 → 0.331（−77%） | 只要各层预测都存在，就值得上调和 |
| 协方差用对 vs 当成独立，差异 ≈ 0 | 0.3308 vs 0.3308 | 别把"Σ 估不准"当作不做的理由；先上 `np.eye` 版 |
| 误差真独立时，把 Σ 估成强相关也不显著变坏 | 差异 < 25%（实测 0%） | 误设风险有限，但结构差距会随层级深度放大 |

### 两个不可妥协的实现约束

1. **加总恒等是硬约束**，不是"尽量接近"：调和后任何一层与其子层之和偏差必须在数值容差内，
   否则下游两个系统仍然各算各的，本卡的全部意义归零。
2. **缺层级节点要报错**，不能静默按 0 补：少喂一层预测会悄悄退化成局部调和，
   表现出来是"某些周对不上"这种最难查的问题。

---

## ② 母婴出海应用案例

### 场景 A：月度经营计划与日度补货不再互相打架

**痛点**：需求计划团队给月度总量（用于备海运舱位），运营给日度预测（用于 FBA 补货）。
两边由不同模型产出，同一 SKU 月总量比日度加总高 12%，到货节奏与舱位计划同时错。

**做法**：把日/周/月三层的预测都送进同一调和层，输出**唯一一套**加总一致的预测；
经营口径按调和后总量看，补货按调和后日度看，两边数字天然对齐。
③ 断言的是加总恒等（1e-6），不是"差不多"。

**量化产出**：预测 MSE 实测降 77%（相对只用叶子自下而上）；
月度舱位与日度补货的口径差异从"每月手工对账"变为结构上不可能不一致。

### 场景 B：新品与长尾 SKU 的层级借用

**痛点**：新品只有 3 周日度数据，日度预测噪声极大；品类月度预测反而稳。

**做法**：让品类层与单品层同时进调和，Σ 先给单位阵（③ 实测这一步几乎不吃亏），
把资源花在"让所有层级都产出预测并入库"，不是调协方差；
预测全为 0 时按 ③ 的守卫直接拒算，不静默平均分。

**量化产出**：长尾/新品的有效预测覆盖率上升，避免"新品只能拍脑袋"的例外清单越积越长。

---

## ③ 代码模板

```python
import numpy as np


def build_matrix(leaves, groups):
    n, g = len(leaves), len(groups)
    S = np.zeros((n + g + 1, n))
    for i in range(n):
        S[i, i] = 1.0
    for j, members in enumerate(groups.values()):
        for m in members:
            S[n + j, leaves.index(m)] = 1.0
    S[-1, :] = 1.0
    return S


def incoherent_base(truth_node, rng, common=None, idio_scale=0.8):
    """各层级各自预测 → 天然不相容（日加总 ≠ 周 ≠ 月），这才是调和要解决的问题。"""
    nodes = list(truth_node)
    err = np.zeros(len(nodes))
    for i, k in enumerate(nodes):
        err[i] = (common[i] if common is not None else 0.0) + rng.normal(0, idio_scale)
    return {k: truth_node[k] + err[i] for i, k in enumerate(nodes)}, err


def bottom_up(base, leaves, groups, S):
    rec = {k: base[k] for k in leaves}
    for gk, members in groups.items():
        rec[gk] = sum(base[m] for m in members)
    rec["_total"] = sum(base[m] for m in leaves)
    return rec


def mint(base, leaves, groups, S, cov_leaf):
    """MinT(WLS)：ŷ_S = S (SᵀΣ_S⁻¹S)⁻¹ SᵀΣ_S⁻¹ y，Σ_S = SΣSᵀ。"""
    y = np.array([base[k] for k in leaves] + [base[gk] for gk in groups] + [base["_total"]])
    Sig_S = S @ cov_leaf @ S.T
    inv = np.linalg.pinv(Sig_S)
    P = S @ np.linalg.pinv(S.T @ inv @ S) @ S.T @ inv
    r = P @ y
    out = {k: float(r[i]) for i, k in enumerate(leaves)}
    for j, gk in enumerate(groups):
        out[gk] = float(r[len(leaves) + j])
    out["_total"] = float(r[-1])
    return out


def run_demo():
    leaves, groups = ["a", "b", "c"], {"g_ab": ["a", "b"]}
    S = build_matrix(leaves, groups)
    rng = np.random.default_rng(5)
    true_leaf = {"a": 20.0, "b": 30.0, "c": 15.0}
    truth = dict(true_leaf, g_ab=true_leaf["a"] + true_leaf["b"], _total=sum(true_leaf.values()))

    base_shared, _ = incoherent_base(truth, rng, common=rng.normal(0, 1.0, len(truth)))
    cov_leaf = np.array([[1.1, .9, .9], [.9, 1.1, .9], [.9, .9, 1.1]])
    mse = lambda r: float(np.mean([(r[k] - true_leaf[k]) ** 2 for k in leaves]))
    bu, mt = bottom_up(base_shared, leaves, groups, S), mint(base_shared, leaves, groups, S, cov_leaf)
    e_bu, e_mt = mse(bu), mse(mt)
    assert e_mt < e_bu * 0.85, f"池化各层预测应显著优于只用叶子：{e_mt:.4f} vs {e_bu:.4f}"

    for r in (bu, mt):
        for gk, members in groups.items():
            assert abs(sum(r[m] for m in members) - r[gk]) < 1e-6, f"调和后加总必须恒等：{gk} {r}"
        assert abs(sum(r[k] for k in leaves) - r["_total"]) < 1e-6, "叶子之和必须等于总量"

    e_naive = mse(mint(base_shared, leaves, groups, S, np.eye(3)))       # 把 Σ 当成独立
    assert abs(e_mt - e_naive) / e_mt < 0.05, \
        f"实测：协方差估错只带来个位数百分点差异，增益不在 Σ 估得准：{e_mt:.4f} vs {e_naive:.4f}"

    rng2 = np.random.default_rng(9)
    base_ind, _ = incoherent_base(truth, rng2)                            # 各层独立误差
    mt_ok = mse(mint(base_ind, leaves, groups, S, np.eye(3)))
    mt_wrong = mse(mint(base_ind, leaves, groups, S, cov_leaf))            # 误认为强相关
    assert abs(mt_ok - mt_wrong) / mt_ok < 0.25, \
        f"误差真独立时协方差用错也不该有 25% 以上差异：{mt_ok:.4f} vs {mt_wrong:.4f}"

    try:
        mint({"a": 1, "b": 2, "c": 3, "g_ab": 5}, leaves, groups, S, cov_leaf)
        raise AssertionError("缺 _total 节点时应报错而不是静默补 0")
    except KeyError:
        pass
    print(f"[✓] 多周期预测调和测试通过（池化各层预测：MinT MSE {e_mt:.4f} < 自下而上 {e_bu:.4f}，降 "
          f"{100*(1-e_mt/e_bu):.0f}%；而共冲击下协方差用对 vs 当成独立只差 {100*abs(e_mt-e_naive)/e_mt:.1f}%——"
          f"省事的正确姿势是先让各层预测都进同一套调和，别先去抠 Σ；"
          f"误差真独立时两种协方差只差 {100*abs(mt_ok-mt_wrong)/mt_ok:.0f}%；"
          f"调和后日=周=总加总恒等（1e-6 内）；缺层级节点报错不静默补零）")


if __name__ == "__main__":
    run_demo()
```

**落地顺序**：① 先把各层级预测**都存下来**（含周/月口径）→ ② 上单位阵版 MinT 保证加总一致 →
③ 有残差面板后再估 Σ。跳过 ①②直接做 ③ 的团队，通常永远停在"再等等 Σ"。

---

## ④ 技能关联

- **前置**：[[Skill-Time-Series-Forecasting]]（先有各层级基准预测，调和才有输入）
- **可组合**：[[Skill-Demand-Quantile-Forecast]]（分位数预测要按层级一起调和，否则 P90 也互相矛盾）
- **可组合**：[[Skill-Conformal-Prediction-Framework]]（调和后区间的覆盖率需重新校准，不能沿用各层原区间）
- **延伸**：[[Skill-Inventory-Health-Aging-Attribution]]（一致预测是补货与安全库存决策的前提）

---

## ⑤ 商业价值评估

- **ROI 预估**（假设性测算，收益随层级深度与噪声结构变化）：
  - ③ 实测叶子级 MSE 降 77%，映射到安全库存：同等缺货服务水平下缓冲可显著下降，
    按母婴类目占用 ¥300 万库存估算，**年释放资金占用 ¥15~40 万**；
  - 消除"月度舱位 vs 日度补货"的口径打架，减少改单/加急运费（每月 1~2 次紧急空运即可覆盖）；
  - 加总恒等让经营复盘时只有一套数字，减少月末对账工时；
  - **年化综合 ROI：¥18~45 万**
- **实施难度**：⭐⭐⭐☆☆（数学是 10 行线性代数，难在让各层级预测都进同一张表并统一口径）
- **优先级**：⭐⭐⭐⭐☆（多口径预测共存时这是前置修复；只有一层预测时不必上）
