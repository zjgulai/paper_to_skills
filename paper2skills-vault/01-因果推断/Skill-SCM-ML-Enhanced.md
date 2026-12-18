---
title: 合成控制 + 机器学习增强 — 约束权重、留出检验与近邻泄漏
doc_type: knowledge
module: 01-因果推断
topic: scm-ml-enhanced
status: stable
created: 2026-07-17
updated: 2026-10-05
owner: self
source: human+ai
roadmap_phase: phase3
expert_seats:
  - AGT-035
expert_seats_source: "biz_map.role_fallback_agt（Round 39 派生：role_basis=confirmed 且 role_node 非 UNMAPPED；显式 expert_seats 优先，本批不覆盖）"
---

# Skill-SCM-ML-Enhanced

> **依据**: Abadie & Gardeazabal 2003 与 Abadie et al. 2010 的合成控制法（捐赠单元加权组合构造反事实，权重最小化预处理期误差）／**桥梁**: 01-因果推断 ↔ AD-07 效果评估（方法基础件，把「权重怎么求、求出来的能不能信」变成可检验的步骤）／**类型**: 业务规则型（非论文萃取）／**反直觉来源**: 「预处理期拟合好」不是「反事实可信」——③ 里拟合窗 RMSE 0.00000000 的解，留出窗 RMSE 却有 1.9609；不把后段留出来做伪样本外检验，一个完美拟合的解会直接被放行。／**③ 实测**: 无约束解最小权重 -0.1334、权重和 3.6121、把真效应 +3.0 算成 ATT -2.0786（符号都反），加非负 + 和为 1 约束后为 3.0912；近邻捐赠单元（与处理单元相关 1.0000）抢走全部权重 1.0000、把真效应 +2.0 估成 0.0000，标 LEAKAGE_NEIGHBOR 并剔除后回到 1.9690。

## ① 算法原理

传统合成控制法（Abadie 2003）用捐赠单元（donor pool）的加权组合构造「反事实对照组」：把若干个未受干预的市场/产品/地区按权重拼成处理单元的样子，权重通过最小化预处理期误差获得。关键局限是两点：仅支持线性组合，且捐赠单元数量少时拟合差。**合成控制 + 机器学习增强**在这一步上做三件事：把权重求解从「无约束回归」变成**带硬约束的优化**（非负、和为 1），把「拟合得准不准」拆成**拟合窗 + 留出后段的伪样本外检验**，并给捐赠池加一道**近邻泄漏守卫**。

**第一条，硬约束不是装饰。** ③ 场景 A 里，同一份预处理数据、同一个捐赠池，无约束最小二乘给出的权重含负值（最小 **-0.1334**）、权重和 **3.6121**（根本不是凸组合），据此外推处理期把真效应 **+3.0** 估成 **ATT -2.0786** —— 不是偏差，是**符号翻转**。把权重约束到非负且和为 1 之后，最小权重 **0.0000**、权重和 **1.0000**、ATT **3.0912**，回到真值附近。负权重意味着某个捐赠单元被当成「反向指标」用，一旦它进入处理期偏离，整条反事实就崩掉。

**第二条，预处理期拟合好 ≠ 反事实可信。** ③ 场景 B 故意构造一个在拟合窗表现完美的权重解：拟合窗 RMSE **0.00000000**（等权凸组合精确重现），只看拟合窗的门禁一定会放行；但把它放到**留出的预处理后期**上，RMSE 冲到 **1.9609**，比值约 **1.1e10**。所以系统必须把预处理期切成「拟合窗 + 留出窗」，留出窗不过关就判 **`POOR_PRE_FIT_HOLDOUT`**，不能拿一个漂亮的内样本拟合数冒充可信。

**第三条，捐赠池含被处理单元的近邻会泄漏。** ③ 场景 C 往捐赠池里塞一个与处理单元完全同步的单元（预处理期相关 **1.0000**）——它其实和处置了一起动，权重于是全给它（**1.0000**），合成控制变成了处理单元的自我复制，估计 ATT **0.0000**（真值 **+2.0**，效应被彻底吃掉）。系统识别出这个近邻并标 **`LEAKAGE_NEIGHBOR`**，剔除后 ATT 回到 **1.9690**。近邻在因果上是「被处理单元的同源冲击」，不满足捐赠单元的未受干预前提。

## ② 母婴出海应用案例

### 场景 A：单站点大促/会员权益的增量评估（捐赠池只有一个位数）

**痛点**：在德国站上线「婴儿有机辅食」会员权益后销量涨了，但同期美/英/法三个对标站也在涨，且涨幅各不相同。母婴跨境的现实是**对标站点常常只有 3–5 个**，直接在这么小的捐赠池上做无约束回归，很容易出现负权重；团队拿着一个「看起来拟合很好」的权重就去汇报增量，结论方向都可能反。

**做法**：把权重求解改成非负 + 和为 1 的约束最小二乘（③ 的 `fit_constrained`），再按 ③ 的方式把预处理期切出后段做留出检验；对捐赠池逐个查与处理单元的同步度，超线就标 `LEAKAGE_NEIGHBOR`。

**量化产出**：给出「这条反事实可不可信」的判定（判定 OK 才用，判定 `POOR_PRE_FIT_HOLDOUT` 就打回补数据或换口径），并把「负权重导致符号翻转」这类错误挡在汇报之前 —— ③ 里同样数据下无约束 ATT -2.0786 与有约束 ATT 3.0912 是两个相反的业务结论。

### 场景 B：把「同一波平台流量」误当对照组

**痛点**：评估某站一次投放的增量时，团队顺手把「同一区域、被同一波平台大促流量带动」的另一个站点放进捐赠池。它看起来是最像的对照，其实和处置站点同源受冲击，正是 ③ 场景 C 那类近邻。

**做法**：建池阶段先跑同步度筛查（③ 的 `leak_code` 口径），把高同步单元挑出来，给出**含近邻与剔除近邻两个结论及其差异**，让业务自己看到「这个捐赠单元是留还是剔」会改变多少。

**量化产出**：③ 里含近邻 ATT 0.0000、剔除后 1.9690（真值 2.0）——差异 1.9690，等于**把一次真实有效的投放误判成完全无效**。这道守卫直接避免据此砍掉一个正 ROI 的渠道。

## ③ 代码模板

```python
"""Skill-SCM-ML-Enhanced —— 约束权重 + 留出伪样本外检验 + 近邻泄漏守卫。

只用 numpy + scipy.optimize（不装 Synth/Synthdid）：凸组合权重用约束最小二乘求，
三条会把人带偏的错误逐条用能失败的断言钉住：
  1) 硬约束不是装饰：无约束最小二乘给出负权重（最小 -0.1334）、权重和 3.6121，
     外推到处理期把真效应 +3.0 算成 -2.0786（符号都反）；加非负 + 和为 1 后为 3.0912。
  2) 预处理期拟合好 != 反事实可信：拟合窗 RMSE 0.00000000 的解，留出窗 RMSE 1.9609，
     只看拟合窗的门禁会放行，必须留出后段并判 POOR_PRE_FIT_HOLDOUT。
  3) 捐赠池含近邻会泄漏：与处理单元完全同步的捐赠单元抢走全部权重，
     把真效应 +2.0 估成 0.0000；标 LEAKAGE_NEIGHBOR 并剔除后回到 1.9690。
"""

import numpy as np
from scipy.optimize import minimize

RNG = np.random.default_rng(42)          # 固定种子，禁 hash(str)


def rmse(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def fit_unconstrained(D, y):
    w, *_ = np.linalg.lstsq(D, y, rcond=None)
    return w


def fit_constrained(D, y):
    J = D.shape[1]

    def obj(w):
        r = D @ w - y
        return float(r @ r)

    res = minimize(obj, np.full(J, 1.0 / J), method="SLSQP",
                   bounds=[(0.0, 1.0)] * J,
                   constraints=({"type": "eq", "fun": lambda w: w.sum() - 1.0},),
                   options={"maxiter": 800, "ftol": 1e-14})
    w = np.clip(res.x, 0.0, None)
    return w / w.sum()


def fit_validate(Dpre, ypre, n_hold=6, ratio_max=3.0):
    """只用拟合窗求权重，再在留出的预处理后期做伪样本外检验。"""
    n_fit = len(ypre) - n_hold
    w = fit_constrained(Dpre[:n_fit], ypre[:n_fit])
    fit_r = rmse(Dpre[:n_fit] @ w, ypre[:n_fit])
    hold_r = rmse(Dpre[n_fit:] @ w, ypre[n_fit:])
    ratio = hold_r / max(fit_r, 1e-12)
    verdict = "POOR_PRE_FIT_HOLDOUT" if ratio > ratio_max else "OK"
    return w, fit_r, hold_r, ratio, verdict


def scm_att(w, Dpost, ypost):
    return float(np.mean(ypost - Dpost @ w))


# ================= 场景 A：硬约束（非负 + 和为 1）真的被施加 =================
T, T_PRE, JB = 36, 24, 6
t = np.arange(T)
levels = RNG.uniform(9, 14, JB)
slopes = RNG.uniform(0.0, 0.15, JB)
base = levels + t[:, None] * slopes + RNG.normal(0, 0.5, (T, JB))

w_true = np.zeros(JB); w_true[0] = 0.6; w_true[1] = 0.4
yA = base @ w_true + RNG.normal(0, 0.12, T)
EFFECT_A = 3.0
yA[T_PRE:] += EFFECT_A

mirror = -base[:, 0] + RNG.normal(0, 0.03, T)   # 与 donor0 近似共线（取负）
mirror[T_PRE:] += 4.0                            # 后期偏离，放大外推
DA = np.column_stack([base, mirror])             # 末列 = 镜像捐赠单元
DA_pre, DA_post = DA[:T_PRE], DA[T_PRE:]
yA_pre, yA_post = yA[:T_PRE], yA[T_PRE:]

w_cst, fitA, holdA, ratioA, verdA = fit_validate(DA_pre, yA_pre)
w_ols = fit_unconstrained(DA_pre[:18], yA_pre[:18])
att_ols = scm_att(w_ols, DA_post, yA_post)
att_cst = scm_att(w_cst, DA_post, yA_post)

print("== 场景 A：约束是否真被施加 ==")
print("无约束权重 (末位为镜像列) =", np.round(w_ols, 4).tolist())
print("有约束权重 (末位为镜像列) =", np.round(w_cst, 4).tolist())
print("无约束: 最小权重=%.4f  权重和=%.4f  ATT=%.4f" % (w_ols.min(), w_ols.sum(), att_ols))
print("有约束: 最小权重=%.4f  权重和=%.4f  ATT=%.4f" % (w_cst.min(), w_cst.sum(), att_cst))
print("拟合 RMSE=%.6f  留出 RMSE=%.6f  比值=%.3f  判定=%s" % (fitA, holdA, ratioA, verdA))
print("真值 ATT=%.4f" % EFFECT_A)

assert (w_ols < 0).any(), w_ols
assert abs(w_ols.sum() - 1.0) > 0.05, w_ols.sum()
assert w_cst.min() >= -1e-9 and abs(w_cst.sum() - 1.0) < 1e-9
assert abs(att_cst - EFFECT_A) < 0.6, att_cst
assert abs(att_ols - EFFECT_A) > abs(att_cst - EFFECT_A) + 0.5, (att_ols, att_cst)
assert verdA == "OK" and ratioA < 3.0
print("PASS A")

# ================= 场景 B：预处理期拟合好 != 反事实可信 =================
JB2, T2PRE = 15, 12
D2 = RNG.normal(10.0, 1.0, (T2PRE, JB2))
w_eq = np.full(JB2, 1.0 / JB2)
y2 = np.empty(T2PRE)
y2[:6] = D2[:6] @ w_eq                       # 拟合窗：等权凸组合精确重现
w_other = np.zeros(JB2); w_other[3] = 1.0
y2[6:] = D2[6:] @ w_other + 1.5              # 留出窗：另一条路径 + 水平位移

w2, fitB, holdB, ratioB, verdB = fit_validate(D2, y2)
naive_gate_ok = fitB < 0.01                  # 只看拟合窗的门禁会放行

print("\n== 场景 B：拟合好 != 反事实可信 ==")
print("拟合窗 RMSE=%.8f  留出窗 RMSE=%.6f  比值=%.1f" % (fitB, holdB, ratioB))
print("只看拟合窗是否放行=%s  留出检验判定=%s" % (naive_gate_ok, verdB))
print("权重和=%.4f  最小权重=%.6f" % (w2.sum(), w2.min()))

assert naive_gate_ok, fitB
assert verdB == "POOR_PRE_FIT_HOLDOUT", verdB
assert ratioB > 3.0, ratioB
assert holdB > 1.0, holdB
assert abs(w2.sum() - 1.0) < 1e-9
print("PASS B")

# ================= 场景 C：捐赠池含近邻 -> 泄漏 =================
JB3, T3PRE, T3 = 8, 24, 12
t3 = np.arange(T3PRE + T3)
lev3 = RNG.uniform(9, 15, JB3); sl3 = RNG.uniform(0.0, 0.2, JB3)
D3 = lev3 + t3[:, None] * sl3 + RNG.normal(0, 0.4, (T3PRE + T3, JB3))
w_true3 = RNG.uniform(0.1, 1.0, JB3); w_true3 /= w_true3.sum()
y3 = D3 @ w_true3 + RNG.normal(0, 0.12, len(t3))
EFFECT_C = 2.0
y3[T3PRE:] += EFFECT_C

leak = y3.copy()                              # 近邻捐赠单元：复制处理单元（含效应）
D3L = np.column_stack([D3, leak])
LEAK_IDX = JB3
corr_leak = float(np.corrcoef(D3L[:T3PRE, LEAK_IDX], y3[:T3PRE])[0, 1])

D3L_pre, D3L_post = D3L[:T3PRE], D3L[T3PRE:]
y3_pre, y3_post = y3[:T3PRE], y3[T3PRE:]

w3L = fit_constrained(D3L_pre, y3_pre)
att3L = scm_att(w3L, D3L_post, y3_post)
flagged = [j for j in range(D3L.shape[1])
           if j != LEAK_IDX and abs(np.corrcoef(D3L_pre[:, j], y3_pre)[0, 1]) > 0.98]
leak_flag = corr_leak > 0.98
leak_code = "LEAKAGE_NEIGHBOR" if leak_flag else "OK"

keep = [j for j in range(D3L.shape[1]) if j != LEAK_IDX]
w3N = fit_constrained(D3L_pre[:, keep], y3_pre)
att3N = scm_att(w3N, D3L_post[:, keep], y3_post)

print("\n== 场景 C：捐赠池含近邻 -> 泄漏 ==")
print("近邻与处理单元预处理期相关=%.4f  邻接状态码=%s  其它高相关捐赠=%s"
      % (corr_leak, leak_code, flagged))
print("近邻权重=%.4f" % w3L[LEAK_IDX])
print("含近邻 ATT=%.4f  剔除近邻 ATT=%.4f  差值=%.4f  真值=%.4f"
      % (att3L, att3N, abs(att3N - att3L), EFFECT_C))

assert leak_code == "LEAKAGE_NEIGHBOR" and not flagged, (corr_leak, flagged)
assert w3L[LEAK_IDX] > 0.95, w3L[LEAK_IDX]
assert abs(att3L) < 0.3, att3L
assert abs(att3N - EFFECT_C) < 0.6, att3N
assert abs(att3N - att3L) > 1.0, (att3L, att3N)
print("PASS C")

print("\n[✓] Skill-SCM-ML-Enhanced 测试通过")
```

## ④ 技能关联

- **前置（prerequisite）**：[[Skill-Augmented-Synthetic-Control-ML]] —— 同为合成控制族；那张卡讲「用 ML 修正拟合残差」，本卡讲「权重必须满足硬约束、且要留出后段检验」，是它的前置纪律
- **前置（prerequisite）**：[[Skill-ClusterSC-Synthetic-Control]] —— 合成控制的聚类扩展；本卡的约束求解与留出检验可直接复用到它的权重步骤上
- **可组合（combinable）**：[[Skill-Counterfactual-Evaluation]] —— 反事实评估总框架；本卡负责「对照组权重怎么求、可不可信」这一段
- **延伸（extends）**：[[Skill-Causal-Time-Series-CausalImpact]] —— 同属时序反事实家族；把「拟合好不等于可信」的判据搬到它的干预前后对照上
- **延伸（extends）**：[[Skill-Causal-Representation-Disentangle]] —— 都强调「指标好看不等于结论可信」，可拼成一套上线前的反事实自检清单

## ⑤ 商业价值评估

- **ROI 算式（口径：以「避免一次错误的市场效果归因 × 单次误判损失」估，非实测折算）**：
  设一年内做 $m$ 次跨市场效果评估，每次误判（把真实有效当无效、或反之）造成的决策损失按 $c=10\sim50$ 万元计，
  其中 $n=2\sim4$ 次是本来会踩中「负权重符号翻转」或「近邻泄漏吃掉效应」而由本卡拦下的。
  则避免损失约 $n\times c\approx \mathbf{¥20\sim200\ 万/年}$（区间宽，因 $m$、$n$、$c$ 均依赖具体经营，本卡不核验）。
  单次价值可用 ③ 的差异直接读：场景 C 中误判把一次真效应 +2.0 记成 0.0000，
  等于据此砍掉一个正 ROI 渠道；场景 A 的 -2.0786 vs 3.0912 是两个相反的方向性结论。
- **未验证项**：① 真实站点数据是否满足「线性可逆混合」这一前提，本卡用构造数据未做真实校准；② 留出比值阈值 3.0 与近邻相关阈值 0.98 是构造设定，不是从真实数据标定的；③ 「符号翻转 / 泄漏吃掉效应」换算成 GMV 或 ROI 的系数未做实测；④ 真实捐赠池里近邻的常见相关水平未知（本卡按 1.0000 的极端同步构造）。
- **实施难度**：⭐⭐⭐⭐☆（方法本身是约束最小二乘，难在「切出留出的预处理后段」与「定义并筛查近邻」这两步要落到具体站点数据上）
- **优先级**：⭐⭐⭐☆☆（方法基础件；决定单站点评估结论可不可信，但不直接产生单次经营收益）
- **依据**：Abadie & Gardeazabal 2003 与 Abadie et al. 2010 给出合成控制与约束权重的原始边界；本卡全部数字来自 ③ 在 cwd=仓库根、`PYTHONPATH=.` 下的实测 stdout（`PYTHONHASHSEED` 取 1 / 7 / 42 时输出逐字节一致），未引用外部实验值。
