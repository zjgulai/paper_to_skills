---
title: Pricing Causal Identification — 工具变量 IV 识别真实价格弹性（同一份数据里 OLS 说涨价增销、IV 说降价增量）
doc_type: knowledge
module: 17-价格优化
topic: pricing-causal-identification
status: stable
created: 2026-07-17
updated: 2026-10-04
owner: self
source: human+ai
roadmap_phase: phase3
expert_seats:
  - AGT-026
expert_seats_source: "biz_map.role_fallback_agt（Round 39 派生：role_basis=confirmed 且 role_node 非 UNMAPPED；显式 expert_seats 优先，本批不覆盖）"
---

# Skill Card: Pricing Causal Identification — 工具变量 IV 识别真实价格弹性

> **依据**：方法口径（计量经济学联立方程识别），非论文萃取；③ 为纯合成数据自洽演示，用于说明识别逻辑与拒判边界。
> **桥梁**: 17-价格优化 ↔ CO-04 定价与渠道冲突 | **类型**: 业务规则型（非论文萃取）
> **反直觉来源**：同一份存在反向因果的数据，OLS 说「涨价反增销量」（弹性 +0.50），IV 却说「降价增量」（弹性 −4.10）——符号完全相反。
> **③ 实测**：OLS 弹性 +0.5012 / IV 弹性 −4.1030 / 真值 −3.9991；强工具第一阶段 F=222.94；弱工具 F=0.76 时直接报 WEAK_INSTRUMENT 拒判。

## ① 算法原理

用普通最小二乘（OLS）把销量对价格回归来估价格弹性时，存在**内生性偏差**：高销量时商家倾向提价、低销量时倾向降价，于是价格与需求冲击同向变动，OLS 会把「商家随行就市」误读成「价格与销量正相关」。在联立供需系统里，这种反向因果足以让 OLS 估计的弹性**符号翻掉**——看起来「降价没用、甚至涨价更好卖」。工具变量（IV）的思路是找一个**只影响价格、不直接影响销量**的外生变量（跨境电商里最典型的是**成本冲击**，如原料指数、汇率、海运费），用两阶段最小二乘（2SLS）把价格中「由成本外生推动」的那一部分拆出来，从而识别真实需求弹性。

③ 在合成数据上把这件事跑了出来：真实需求斜率 −2.0（弹性约 −4.00），OLS 给出弹性 **+0.5012**（说涨价增销），IV 给出 **−4.1030**，与真值 −3.9991 同号且接近——**同一份数据的两个估计量符号相反**。

但 IV 有两个不能绕过的边界，③ 都做了显式处置。其一是**弱工具变量**：若工具与价格几乎无关，2SLS 的偏误比 OLS 还大。③ 用第一阶段的 F 统计量把关（Staiger-Stock 经验线 F=10），强工具场景实测 **F=222.94** 放行；把成本冲击调到几乎无效后实测 **F=0.76**，代码**直接报 WEAK_INSTRUMENT 并拒绝给出弹性数字**，而不是硬输出一个看起来很精确的错值。其二是**工具变量外生性不可检验**：我们无法用同一份数据证明成本冲击真的不进需求方程，这一条只能在结论里**显式标注为假设**，靠先验论证（成本冲击经由价格传导、不直接改变消费者偏好）而不是统计检验来支撑。

## ② 母婴出海应用案例

**场景 A：竞品降价潮里，该不该跟着降——用成本冲击校正「假弹性」**
- **业务问题**：某婴儿推车 SKU 过去一年价格与销量数据被人事/老板直接跑了个回归，结论是「价格与销量正相关，降价没用」，于是决定黑五不降价。运营总监怀疑这个结论被「旺季自己先提价、淡季再促销」的操作带偏了。
- **数据要求**：日级别 SKU 价格与销量；一个**外生成本指标**作为工具变量——如核心原料（铝合金/牛津布）价格指数、或海运费指数；两者需与价、量同频对齐。
- **预期产出**：同时给出 OLS 弹性与 IV 弹性，并标出第一阶段 F。若两者符号相反且 F 过线，以 IV 为准并触发「基于被污染的相关性做定价」的风险提示。
- **业务价值**：避免因符号错误的弹性而做反决策（该降不降导致滞销，或该守不守导致无谓价格战）。

**场景 B：新品定价前的弹性体检——先确认工具变量够不够强，不够就不出数**
- **业务问题**：新品刚上架，历史价格变化几乎全由平台规则驱动，找不到干净的外生成本冲击。此时若硬做 IV，会得到一个噪声巨大的伪弹性。
- **数据要求**：候选工具变量的时间序列；第一阶段回归。
- **预期产出**：输出状态字段而不是数字——F 低于经验线即返回 WEAK_INSTRUMENT，并提示「换工具变量 / 加样本 / 退回区间估计」，禁止把弱工具下的 IV 点估计直接喂给定价引擎。
- **业务价值**：把「不知道就说不知道」变成系统行为，防止弱工具偏误被当成结论下发。

## ③ 代码模板

```python
import numpy as np
import pandas as pd
from sklearn.linear_model import LinearRegression

# ============================================================================
# Skill-Pricing-Causal-Identification: 工具变量(IV)识别真实价格弹性
# 关键陷阱：同一份存在反向因果的数据，OLS 弹性与 IV 弹性符号可以相反
# ============================================================================
F_THRESHOLD = 10.0   # Staiger-Stock 经验线：第一阶段 F < 10 判弱工具变量
TRUE_SLOPE = -2.0    # 真实需求斜率 dQ/dP（母婴快消同质品，价格敏感度高）


def simulate_market(rng, n, w_coef, w_sd, u_sd, v_sd,
                    a=100.0, b=2.0, c=10.0, d=1.5):
    """联立供需系统（内生性来源）。
    需求：Q = a - b*P + u     （b=2.0 为真实需求斜率）
    供给：P = c + d*Q + w_coef*W + v
    商家随销量反向调价（d>0）→ P 与误差项 u 相关 → OLS 有偏。
    W 为成本冲击：只进供给、不进需求，是需求方程的候选工具变量。
    """
    u = rng.normal(0.0, u_sd, n)   # 需求冲击（未观测，是内生性根源）
    v = rng.normal(0.0, v_sd, n)   # 供给冲击
    W = rng.normal(0.0, w_sd, n)   # 成本指数（工具变量候选）
    det = 1.0 + b * d              # 联立方程行列式
    rhs_q = a + u
    rhs_p = c + w_coef * W + v
    Q = (rhs_q - b * rhs_p) / det
    P = (rhs_p + d * rhs_q) / det
    return pd.DataFrame({"price": P, "qty": Q, "cost_index": W})


def identify_elasticity(df, instrument="cost_index"):
    """OLS vs IV(2SLS)。返回带仲裁状态的结论字典。"""
    P = df["price"].to_numpy()
    Q = df["qty"].to_numpy()
    W = df[instrument].to_numpy()
    n = len(df)

    # --- 朴素 OLS：直接把销量对价格回归（错误做法）---
    ols = LinearRegression().fit(P.reshape(-1, 1), Q)
    ols_slope = float(ols.coef_[0])

    # --- 第一阶段：价格对工具变量回归，并算 F 统计量 ---
    first = LinearRegression().fit(W.reshape(-1, 1), P)
    resid = P - first.predict(W.reshape(-1, 1))
    sigma2 = float(resid @ resid) / (n - 2)
    var_w = float(((W - W.mean()) ** 2).sum())
    se_beta = np.sqrt(sigma2 / var_w)
    f_stat = float((first.coef_[0] / se_beta) ** 2)   # 单工具变量：F = t^2

    # --- 弱工具变量门：低于经验线直接拒判，不给数 ---
    if f_stat < F_THRESHOLD:
        return {
            "status": "WEAK_INSTRUMENT",
            "ols_slope": ols_slope,
            "iv_slope": None,
            "f_stat": f_stat,
            "note": "第一阶段 F 低于 10，IV 估计量有严重偏误，拒绝给出弹性",
        }

    # --- 第二阶段（2SLS）：用第一阶段拟合的价格预测值替代真实价格 ---
    P_hat = first.predict(W.reshape(-1, 1))
    second = LinearRegression().fit(P_hat.reshape(-1, 1), Q)
    iv_slope = float(second.coef_[0])

    return {
        "status": "OK",
        "ols_slope": ols_slope,
        "iv_slope": iv_slope,
        "f_stat": f_stat,
        "note": "IV 已识别；工具变量外生性不可由本数据检验",
    }


def elasticity_at_mean(slope, df):
    return slope * float(df["price"].mean()) / float(df["qty"].mean())


rng = np.random.default_rng(42)

# 场景一：成本冲击强 → 工具变量有效
strong = simulate_market(rng, n=1500, w_coef=0.80, w_sd=1.5, u_sd=2.0, v_sd=0.5)
r1 = identify_elasticity(strong)
ols_e1 = elasticity_at_mean(r1["ols_slope"], strong)
iv_e1 = elasticity_at_mean(r1["iv_slope"], strong)

# 场景二：成本冲击微弱 → 弱工具变量，必须拒判
weak = simulate_market(rng, n=1500, w_coef=0.02, w_sd=1.5, u_sd=2.0, v_sd=0.5)
r2 = identify_elasticity(weak)

print("=" * 68)
print("【场景一】成本冲击强（工具变量有效）")
print(f"  OLS  弹性 = {ols_e1:+.4f}   (斜率 {r1['ols_slope']:+.4f})")
print(f"  IV   弹性 = {iv_e1:+.4f}   (斜率 {r1['iv_slope']:+.4f})")
print(f"  真实弹性  = {elasticity_at_mean(TRUE_SLOPE, strong):+.4f}")
print(f"  第一阶段 F = {r1['f_stat']:.2f}  (门槛 {F_THRESHOLD})")
print(f"  结论状态  = {r1['status']}")
print(f"  ⚠ {r1['note']}")
print("-" * 68)
print("【场景二】成本冲击微弱（弱工具变量）")
print(f"  第一阶段 F = {r2['f_stat']:.2f}  (< 门槛 {F_THRESHOLD})")
print(f"  结论状态  = {r2['status']}")
print(f"  IV 弹性   = {r2['iv_slope']}  (拒判，不给数)")
print(f"  决策      = {r2['note']}")
print("=" * 68)

# ===== 真能失败的断言 =====
# 1) 同一份数据：OLS 弹性与 IV 弹性符号相反（OLS 被反向因果带成正值）
assert ols_e1 > 0 > iv_e1, f"符号必须相反，实测 OLS={ols_e1}, IV={iv_e1}"
# 2) IV 弹性接近真实弹性，而 OLS 远离
assert abs(iv_e1 - elasticity_at_mean(TRUE_SLOPE, strong)) < 0.35, "IV 应接近真实弹性"
assert abs(ols_e1 - elasticity_at_mean(TRUE_SLOPE, strong)) > 2.0, "OLS 应显著偏离真实弹性"
# 3) 强工具变量下 F 过线、弱工具变量下 F 不过线
assert r1["f_stat"] > F_THRESHOLD >= r2["f_stat"], "F 统计量分档必须成立"
# 4) 弱工具变量必须走拒判分支而不是给数
assert r2["status"] == "WEAK_INSTRUMENT" and r2["iv_slope"] is None, "必须拒判"
# 5) 外生性不可检验，必须在结论里显式声明
assert "不可由本数据检验" in r1["note"], "外生性不可检验必须标注"

print("[✓] Skill-Pricing-Causal-Identification 测试通过")
```

## ④ 技能关联

- **前置**：[[Skill-Price-Elasticity-Estimation]]（价格弹性的基础估计与业务口径）
- **延伸**：[[Skill-Counterfactual-Price-Elasticity]]（用双重机器学习做反事实弹性，与本卡同属「去混杂」家族）
- **组合**：[[Skill-Dynamic-Pricing-Elasticity]]（把识别出的弹性接入动态调价决策）
- **组合**：[[Skill-Causal-RL-Dynamic-Pricing]]（因果强化学习定价，需要干净弹性作为环境信号）

## ⑤ 商业价值评估

- **ROI 预估（算式与口径）**：设某推车 SKU 年 GMV 300 万元、毛利率 35%（即毛利 105 万元）。若因符号错误的 OLS 弹性（本卡实测 +0.50，读作「降价无用」）而放弃一次本有效的 8% 降价促销——按 IV 真弹性（实测 −4.10）测算，8% 降价约带来销量 +32.8%、收入约 ×0.92×1.328 ≈ 1.222 即 +22.2%，对应增量毛利约 300×0.222×0.35 ≈ **23.3 万元/年**（口径：单 SKU、忽略竞品响应与库存上限的静态估算）。识别成本主要是「一个外生成本指标 + 一次 2SLS」。
- **实施难度**：⭐⭐⭐（⭐1-5；难点不在算法，而在**找到一个真正外生的工具变量**并论证其外生性）
- **优先级评分**：⭐⭐⭐⭐（同类 OLS 弹性若符号被污染，会让全部促销/定价决策反向，属于「一旦踩中就系统性做错」的高杠杆修正）
- **评估依据**：③ 实测 OLS(+0.5012) 与 IV(−4.1030) 符号相反、IV 逼近真值(−3.9991)、强工具 F=222.94、弱工具 F=0.76 触发拒判。
- **未验证项**：① 上述 ROI 的 23.3 万元为**静态单 SKU 估算，未经真实投放核验**，未计入竞品响应、库存/产能上限与需求非价格弹性；② 合成数据仅用于演示识别逻辑，**真实业务中成本冲击是否满足外生性需要业务侧论证**（本卡只做显式标注，不做检验）；③ 工具变量外生性**不可由数据自证**，必须靠先验论证承担风险。
