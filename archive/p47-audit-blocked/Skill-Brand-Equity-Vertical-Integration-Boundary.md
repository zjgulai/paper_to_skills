---
title: Brand Equity & Vertical Integration Boundary — 品牌资产与下游自营边界：面板 VAR 滞后因果 + 治理替代求解
doc_type: knowledge
module: 01-因果推断
topic: brand-equity-vertical-integration-boundary
status: stable
created: 2026-10-08
updated: 2026-10-08
owner: self
source: arxiv:2508.06824
roadmap_phase: phase2
---

# Skill Card: Brand-Equity-Vertical-Integration-Boundary（品牌资产 × 垂直整合边界）

> **论文**：The impact of brand equity on vertical integration in franchise systems（Journal of Retailing 101 (2025) 197–216）
> **arXiv**：2508.06824（econ.GN）| **桥梁**: 01-因果推断 ↔ 15-营销投放分析 ↔ 23-运营财务 | **类型**: 经济学实证方法的业务化
> **反直觉结论**：品牌资产不是「需要被自营保护的品牌」，而是「替你把合同执行下去的治理工具」——品牌越硬，越应该**少**自营渠道，而不是多。

---

## ① 算法原理

### 核心思想

论文用 **Bayesian 面板向量自回归（BPVARX）** 重算了特许连锁领域争论了五十年的问题：品牌资产强了，直营门店比例该升还是该降？

传统答案（交易成本理论、代理理论、所有权重定向假说）都说「升」——品牌是值钱资产，怕经销商砸牌子，所以要自己控。
论文的实测答案是**降**，机制来自 Klein 的自我执行合同 + Emerson 的权力-依赖：品牌越强，渠道伙伴离开你损失的租金越多（胡萝卜），而你换掉他的可置信威胁也越大（大棒），于是**治理问题被合同自己解决了，不需要再花钱买控制权**。

本卡把这个结论拆成两层可用件：**（A）滞后因果动态的读法**（效应几年才走完，不能当年考核），**（B）自营边界的求解器**（给定品牌资产强度与自营成本，直接算该自营多少、什么时候归零）。

### 数学直觉 A — 滞后因果动态（ARDL 的 MA(∞) 递推）

$$\psi_h=\gamma_h+\sum_{l=1}^{5}\varphi_l\,\psi_{h-l},\qquad \text{长期乘数}=\frac{\sum_l\gamma_l}{1-\sum_l\varphi_l}$$

`③` Part 1 用论文 Table 4 Panel A **报告的系数**（论文报告值，非本地复现）复算脉冲响应，实测：

- 品牌资产代理「倒序排名」一个单位冲击 → 自营比例 **5 年累计 = −1.0071**，闭式长期乘数 **−1.0034**，5 年覆盖长期效应的 **100.37%**；
- 但**第 1 年只实现 6.30%，前两年累计 29.75%，第 3 年才到 58.23%**；单期响应最强出现在**第 4 年**，其绝对值是第 1 年的 **5.09 倍**——效应「先不动、后越动越大」，不是当年见效，也不会衰减；
- 第二条代理「广告基金比例」方向相同但量级只有前者的 **1/13.15**（5 年累计 −0.0766），且**第 5 年单期响应翻正为 +0.0099**，把累计从 −0.0865 **回缩到 −0.0766**——同一条结论在两个代理上量级差一个数量级，且其中一个会中途回弹；
- 自营比例自身 5 阶滞后系数之和只有 **−0.0021**：模型里它几乎不含惯性，全部动态来自品牌冲击的滞后分布。**这意味着「今年结构没变」不等于「品牌没起作用」**。

### 数学直觉 B — 治理替代边界（本卡的求解器）

$$\min_{a\in[0,1]}\; c\cdot a+E(B)\,e^{-\gamma a},\qquad E(B)=(1-\mathrm{cov}(B))L+F,\qquad a^{*}=\frac{\ln\!\big(\gamma E(B)/c\big)}{\gamma}$$

`a` 是自营（自己控）比例，`c` 是自营单位成本，`cov(B)` 是合同自我执行能覆盖的治理问题份额（随品牌资产上升），`F` 是**与品牌无关的残余敞口地板**。闭式解给出一个**临界品牌资产 B\***：越过它，答案不是「少自营一点」而是直接落到 **`CORNER_NO_OWNERSHIP`（自营比例归零）**。

`③` Part 4 实测（`GAMMA_OWN` = 2.2，敞口口径示例）：

- 自营单位成本 45 → **B\* = 0.7895**；成本 120（资源紧张）→ **B\* = 0.4044**；
- 给「国际在场」加地板 F=12 → **B\* = 1.0455，越出可测品牌域**，即品牌再高也压不到零自营，判定码转为 `BRAND_ALONE_INSUFFICIENT`；零售导向 F=9 → **B\* = 0.9613**；
- 覆盖率曲线 `cov(B)`：B=0.10→**0.1978**、0.20→**0.2689**、0.45→**0.5000**、0.70→**0.7311**、0.85→**0.8320**；
- 品牌指数取不到时返回 `UNKNOWN_BRAND_INDEX` 并拒绝输出比例（不给「先拍一个数」留路径）；自营成本极低且残余敞口大时触顶 `AT_OWNERSHIP_CAP`（实测 a\* = **1.0000**）。

### 四条边界条件：论文实测 ↔ 本卡模型

| 边界条件 | 论文假设/实测 | 本卡 ③ 实测 |
|---|---|---|
| 资源越多 | H2 预测「更弱」，**实测相反（更强）** | 同一品牌跨度 B:0.20→0.70 降幅 **0.4545 vs 0.1331（3.41 倍）**，方向与论文一致 |
| 国际在场 | H3 支持（更弱） | 降幅 **0.3559 < 0.4545**，且 B\* 越出定义域 |
| 零售导向（相对服务型） | H5 支持（更弱） | 同地板机制下 B\* = 0.9613，B=0.85 处仍需自营 **0.1055**（国内为 **0.0000**） |
| 连锁规模 | H4 **不显著** | 敞口与成本同比放大 3 倍后 a\* **0.406281 vs 0.406281，差 0.00e+00**（比值不变） |

**资源方向为什么反了？③ 给出的机制是截角，不是新故事**：资源紧张的系统只在**过了本档归零临界 B\*=0.4044 之后**被顶角钉在 0（③ 的采样点里从 B=0.45 起全为 0.0000），**那一段**本来就没有可降的幅度；但顶角是**压缩**降幅而不是把它清零——③ 打印自营昂贵/国内服务 B=0.10→**0.1753**、B=0.20→**0.1331**，到 B=0.45 才落到 0.0000。这意味着「资源放大效应」在数据里可能只是**样本被切在角点上**的读数，而不是独立的资源机制——这是本卡对该结论的原创性重读，属模型推论，不是论文结论。

### 识别强度：这张卡的结论能用到什么程度（务必先读这段）

- **它确实处理了不随时间变的异质性**。③ Part 2 在真值已知（植入合计效应 **−0.4900**）的合成面板上实测：含链固定效应的 Wald = **113.59**，点估计偏差只有 **+0.0132**；去掉固定效应后偏差扩大到 **+0.3751**（**28.4 倍**）。面板内变换确实有效。
- **但它处理不了随时间变的共同驱动**。③ Part 3 植入「品牌与自营之间结构系数恰好为 0、两者只被同一个宏观驱动推着走」的夹具，结果正向 Wald = **802.08**、反向 Wald = **6.49**——**两个方向同时判「显著」**，且假阳性自带一个看似合理的负号 **−0.9160**；把这个驱动当控制变量放进去后，品牌滞后合计塌到 **−0.0152**、卡方 **0.15**，假阳性消失。
- 结论：**Granger 因果是预测性因果，不是识别**。论文没有工具变量、没有断点、没有实验；它的可信度来自一篮子稳健性（换代理、换先验、换滞后阶、换平衡子面板、去 0%/100% 顶角、缩尾 ±5/±10 分位、去控制变量、机制转换模型），而不是某一个硬设计。
- 两处必须如实记下的量级警告：论文 Panel A 的调整 R² 只有 **9.26%（论文报告值）**，即模型只解释自营比例方差的不到一成；第三个品牌代理「期初加盟费 Upfront Franchise Fee」（论文取自然对数，定义见第 822 行、口径见第 868 行）**没有检出 Granger 因果（论文报告值）**——结论对「用哪个品牌代理」是敏感的。
- 短面板代价（③ Part 2 同步实测）：同一夹具把链长从 T=18 缩到 **T=9（论文的数据量级）**，估计偏差从 **+0.0132** 扩大到 **+0.0732**，而 Wald 仍有 **50.81**。**显著性不会跟着点估计一起变差**——这是「大样本假安全」的来源，也是本卡不建议把效应量当精度用的直接理由。（此读数针对本卡自己的面板内估计器；论文用的是贝叶斯池化估计，偏差结构不同，不能把它算作论文的缺陷。）

### 关键假设

1. `cov(B)` 单调上升且可被单一指数品牌代理刻画——论文用**代理**（广告基金比例、媒体排名）而非品牌资产本身，代理与构念之间的链条是「合理假设」不是度量。
2. 效应分布在 5 年窗口内走完（5 年覆盖 **100.37%**），因此**观察窗短于 5 年的企业数据无法证伪也无法验证该结论**。
3. 残余敞口地板 `F` 与品牌无关——国际在场、库存与位置控制这类治理缺口只能靠所有权或合同设计关闭，不能靠投放预算。
4. 自营覆盖按 `e^{−γ a}` 边际递减；γ 取 2.2 是口径示例，不是标定值。
5. 结论只在**前向（下游）垂直整合**上成立：论文研究的是「自营门店占比」，作者自己把「后向（对供应商的自制/外包）」列为需要未来研究的问题，仅引了沃尔玛与亚马逊的**轶事证据**。

### 非共识与跨学科迁移

方法出自**宏观计量经济学的贝叶斯向量自回归**（货币政策冲击响应那一套），问题出自**组织经济学里五十年的特许连锁争论**。对母婴出海的降维打击在于：团队的本能叙事是「品牌做起来了就把分销收回来自己做——控价、控评论、控库存」，这正是论文反驳的所有权重定向假说。③ 的读数是相反的：**品牌越硬，收回自营的边际理由越少**；而且论文给出的「品牌投入是双重投资」（同时买品牌与买渠道治理）意味着，省下自营资本的收益不是延迟补偿，而是同一笔钱可以继续留在品牌上复利。

### 未验证项（论文无法离线表达、本卡不做数字承诺的部分）

- **效应量的可比单位**：论文 Figure 1 的 GIRF 图是以「残差一个标准差」为冲击单位画出来的，纯文本抽取里只有 ARDL 系数表，没有残差标准差。③ 的 −1.0071 是**每 1 个倒序排名单位**的响应，**不能**换算成「一个典型品牌 campaign 之后自营比例降多少个百分点」。
- **机制链未被度量**：作者明确说他们没有检验 underlying process（依赖、自我可执行性、可替代性、终止制裁、机会主义行为），需要问卷数据，他们的数据源拿不到。④ 的 `cov(B)` 是**对本卡模型的参数化**，不是对被检验机制的复现。
- **后向垂直整合（自制 vs 外包给工厂）没有证据**：论文的因变量是自营门店占比，供应侧自制/外包被留作未来研究。**不要把本卡直接读成「品牌强就可以少自产/少控供应链」**。
- **非特许零售场景的外推**：样本是北美 44 个行业的特许体系、2001–2009 年 9,151 个观测；作者自己把「能否推广到非特许零售」列为局限。Amazon 授权分销与特许经营并非同一治理结构（平台规则、账期与流量分配在论文数据里不存在）。
- **分组式调节检验的固有缺陷**：论文脚注自陈分组检验不容纳调节变量自身的主效应；且其行业切分在另外两种口径（三类住宿/餐饮口径、八行业口径）下**测不出行业效应**——「零售弱于服务」这一条对口径是敏感的。
- **本卡 `L`、`F`、`c`、`γ` 全部是口径示例**，没有一项来自企业实测；换成真实数据前，③ 的 a\* 只能当**结构形状**用，不能当目标值用。

---

## ② 母婴出海应用案例

### 场景一：品牌词份额起来之后，要不要把三家授权经销收回自营

- **业务问题**：电动吸奶器在美国站品牌词搜索份额从 0.14 做到 0.58（这两个数是场景的**输入假设**，既非企业实测、也不是 ③ 打印出来的结果），团队主张把三家授权经销商的库存与定价权收回自营，理由是「品牌值钱了，怕他们砸牌子、串货、乱降价」。论文与本卡模型的方向恰好相反：品牌越硬，经销商越不敢乱来，因为**离开你的损失变大了**。
- **数据要求**：① 品牌资产代理指数 B（品牌词搜索份额、Brand Registry 后的自然流量占比、评论提及品牌名比例的合成，0–1）；② 各渠道的治理事故率（乱价次数、控价失效单数、串货投诉）→ 用来估 `L`；③ 自营一店的年化增量成本（人力 + 海外仓 + 平台费差）→ `c`；④ 与品牌无关的地板敞口 `F`（新品认证、平台合规、库存滞销风险）。
- **预期产出**：`③` Part 4 的 a\* 曲线与临界值 B\*，按「资源充裕/资源紧张 × 国内/国际 × 服务/零售」四档给出**可比较的组合配置**与判定码。示例口径（`③` 实测）：自营单位成本 45 的国内体系 **B\* = 0.7895**——B 从 0.20 升到 0.70 时自营比例从 **0.5790 掉到 0.1244**，继续升到 0.85 直接落到 **0.0000（`CORNER_NO_OWNERSHIP`）**；而自营成本 120 的体系 **B\* 只有 0.4044**，B=0.45 就已经是 **0.0000**。
- **业务价值**：把「收回自营」从一次身份/情绪决策变成一条可核对的边界。**同一品牌跨度下资源充裕方的降幅是资源紧张方的 3.41 倍**（0.4545 vs 0.1331），说明真正该先回答的是「我们养不养得起自营」，而不是「品牌够不够强」。
- **决策写法**：输出三个字段——`建议自营比例 a*`、`所处边界（是否已过 B*）`、`若判定码为 BRAND_ALONE_INSUFFICIENT 则同时给出必须用合同或所有权关闭的地板敞口`。不允许只输出前两个。

### 场景二：进德国（新市场）时，美国那套「零自营」结论不能直接搬

- **业务问题**：美国站跑通了纯授权分销，判断进德国也可以不自营。论文的边界条件实测：**国际在场会削弱品牌对自营的抑制**。
- **预期产出**：`③` Part 4 给国际在场加地板 F=12 后，**B\* = 1.0455，越出可测品牌域**——意思是**在德国，品牌资产再高也压不到零自营**，判定码变成 `BRAND_ALONE_INSUFFICIENT`；同一品牌跨度 B:0.20→0.70 的降幅只有 **0.3559**（国内 **0.4545**）。零售导向口径（F=9）同理，B=0.85 处仍需自营 **0.1055**，而国内是 **0.0000**。
- **业务价值**：把「新市场要不要自营」和「母市场要不要自营」拆成两个不同答案，避免把母市场的结论当默认值带走。与本节点（品牌、产品线与渠道组合设计）的交付一致：识别的是**重叠客群、价格冲突与资源挤占**，产出的是**可比较的配置与取舍说明**。

### 三轨验证

- **成本轨**：本卡的主要产出是「**不做什么**」（不自营），因此成本验证走的是避开的资本占用；风险在于把 a\* 当目标值直接用——`c`、`L`、`F` 全是口径示例，误用会把「零自营」当成结论执行而错过必须自持的地板敞口。判定码 `UNKNOWN_BRAND_INDEX` 就是为这条设的：B 取不到就不给比例。
- **合规轨**：收拢或释放分销权涉及既有经销合同的期限与终止条款，属真实法律动作，本卡只做结构比较，不产出终止指令；平台侧（Amazon 授权分销/品牌备案）不触发高频调价类红线。跨区串货治理若改用技术追踪需另走隐私合规。
- **风险轨**：① **代理依赖风险**——两个品牌代理的效应量级差 **13.15 倍**且第三个代理检不出因果，选错代理会让 B\* 完全不可用；② **混淆驱动风险**——③ Part 3 实测共同宏观驱动能让两个方向同时「显著」（Wald **802.08 / 6.49**），若把该结论当因果证据去支撑一次性资本决策，等于用一个未被识别的相关性做承诺；③ **窗口风险**——第 1 年只实现 **6.30%** 的长期效应，5 年内的经营复盘会把「没有变化」误读为「策略无效」。

---

## ③ 代码模板

```python
"""
Brand Equity vs Vertical Integration —— 品牌资产与下游自营边界的可计算取舍
arXiv 2508.06824 (Journal of Retailing 101 (2025) 197-216) 核心机制的离线演示
仅用 numpy + 标准库；确定性；cwd=仓库根运行。
"""
import numpy as np

# ----------------------------------------------------------------------------
# Part 1. 论文 Table 4 Panel A（被解释变量 = 垂直整合 VI）报告的 ARDL 系数
#         下面三组常数一律标注「论文报告值」，不是本地复现值。
# ----------------------------------------------------------------------------
PHI_VI = np.array([0.0004, 0.0019, 0.0003, -0.0001, -0.0046])   # VI 自身 1-5 阶滞后
G_AD = np.array([-0.0003, -0.0217, -0.0391, -0.0253, 0.0100])    # ΔAd(广告基金比例) 1-5 阶
G_ME = np.array([-0.0632, -0.2353, -0.2855, -0.3210, -0.1005])   # ΔMedia(倒序排名) 1-5 阶


def irdl(ar, dl, H=12):
    """ARDL 的 MA(∞) 脉冲响应：psi_h = dl_h + sum_l ar_l * psi_{h-l}，psi_{h<=0}=0。"""
    psi = np.zeros(H + 1)
    for h in range(1, H + 1):
        acc = dl[h - 1] if h <= len(dl) else 0.0
        for lag in range(1, len(ar) + 1):
            if h - lag >= 1:
                acc += ar[lag - 1] * psi[h - lag]
        psi[h] = acc
    return psi


def long_run(ar, dl):
    """闭式长期乘数 = sum(dl) / (1 - sum(ar))，用来核对递推结果。"""
    return float(dl.sum() / (1.0 - ar.sum()))


# ----------------------------------------------------------------------------
# Part 2-3. 手写面板内 (within) 回归 + Wald 格兰杰检验（不依赖 statsmodels）
# ----------------------------------------------------------------------------
CHI2_CRIT = {2: (5.991, 9.210)}          # 自由度 2 的卡方临界值（5% / 1%）


def flatten(panel):
    """把 (n, T) 展平成 (展平值, 链编号)。"""
    n, T = panel.shape
    return panel.reshape(-1), np.repeat(np.arange(n), T)


def lag_col(panel, lag):
    """按链构造滞后列（展平），每条链前 lag 期为 NaN。"""
    n, T = panel.shape
    out = np.full((n, T), np.nan)
    out[:, lag:] = panel[:, :T - lag]
    return out.reshape(-1)


def within_demean(vec, mat, grp, keep):
    """链内去均值（吸收固定效应），只在保留行上做。"""
    units = np.unique(grp[keep])
    counts = np.array([np.sum(grp[keep] == g) for g in units])
    reps = np.repeat(units, counts)
    out = vec[keep] - np.repeat(
        np.array([vec[keep][reps == g].mean() for g in units]), counts)
    M = mat[keep].copy()
    for j in range(M.shape[1]):
        M[:, j] = M[:, j] - np.repeat(
            np.array([M[reps == g, j].mean() for g in units]), counts)
    return out, M


def panel_wald(dv, iv, ar_lags=2, exog_lags=2, use_fe=True, extra=None):
    """
    dv ~ sum_l phi_l dv_{t-l} + sum_l beta_l iv_{t-l} (+ extra)
    无约束含 iv 滞后，受约束不含；Wald = ((RSS_r-RSS_u)/q)/(RSS_u/(obs-k_u))。
    use_fe=True 时做链内去均值（只吸收**不随时间变**的异质性）。
    """
    dv_f, grp = flatten(dv)
    cols_u = [lag_col(dv, l) for l in range(1, ar_lags + 1)]
    cols_u += [lag_col(iv, l) for l in range(1, exog_lags + 1)]
    if extra is not None:
        cols_u += [lag_col(extra, l) for l in range(1, 3)]
    Xu = np.column_stack(cols_u)
    Xr = Xu[:, :ar_lags]

    keep = ~(np.isnan(dv_f) | np.isnan(Xu).any(axis=1))
    if use_fe:
        Y, Fu = within_demean(dv_f, Xu, grp, keep)
        _, Fr = within_demean(dv_f, Xr, grp, keep)
        k_u = Fu.shape[1]
    else:
        ones = np.ones(keep.sum())[:, None]
        Y = dv_f[keep]
        Fu = np.column_stack([ones, Xu[keep]])
        Fr = np.column_stack([ones, Xr[keep]])
        k_u = Fu.shape[1] - 1

    bu, _, _, _ = np.linalg.lstsq(Fu, Y, rcond=None)
    br, _, _, _ = np.linalg.lstsq(Fr, Y, rcond=None)
    rss_u = float(np.sum((Y - Fu @ bu) ** 2))
    rss_r = float(np.sum((Y - Fr @ br) ** 2))
    dof = len(Y) - k_u
    q = exog_lags
    wald = ((rss_r - rss_u) / q) / (rss_u / dof)
    V = np.linalg.pinv(Fu.T @ Fu) * (rss_u / dof)
    se = np.sqrt(np.diag(V))
    idx = [ar_lags + j for j in range(q)]
    total = float(sum(bu[i] for i in idx))
    # 合计是系数的线性组合，SE 必须含滞后系数之间的协方差；sum(se_i^2) 只在正交时成立
    cvec = np.zeros(Fu.shape[1])
    cvec[idx] = 1.0
    tot_se = float(np.sqrt(max(cvec @ V @ cvec, 0.0)))
    return {
        "wald": float(wald), "q": q, "obs": int(len(Y)), "dof": int(dof),
        "exog_coefs": [(float(bu[i]), float(se[i])) for i in idx],
        "total": total, "total_se": tot_se,
    }


# ----------------------------------------------------------------------------
# Part 4. 治理替代模型：合同自我执行覆盖率 → 残余敞口 → 最优自营比例
#         Klein(1985) 自我执行 + Emerson(1962) 权力-依赖 的可计算写法
# ----------------------------------------------------------------------------
GAMMA_OWN = 2.2          # 自营对残余敞口的覆盖效率（指数型边际递减）
S_SLOPE = 4.0            # 合同覆盖率对品牌资产的敏感度
S_MID = 0.45             # 覆盖率过半处的品牌资产（口径示例）
BASE_EXPOSURE = 100.0    # 治理完全失效时的单期敞口（口径示例，非企业实测）


def contract_coverage(brand):
    """合同自我执行对治理问题的覆盖率 cov(B)：依赖失衡 + 可置信终止威胁随品牌上升。"""
    return 1.0 / (1.0 + np.exp(-S_SLOPE * (brand - S_MID)))


def residual_exposure(brand, floor=0.0, exposure=BASE_EXPOSURE):
    """品牌压不掉的残余敞口 = (1-cov)*基础敞口 + 与品牌无关的地板敞口。"""
    return (1.0 - contract_coverage(brand)) * exposure + floor


def optimal_integration(brand, own_unit_cost, floor=0.0, exposure=BASE_EXPOSURE):
    """
    min_a  own_unit_cost * a + residual_exposure * exp(-GAMMA_OWN * a),  a in [0,1]
    一阶条件 -> a* = ln(GAMMA_OWN * residual / own_unit_cost) / GAMMA_OWN，截到 [0,1]。
    返回 (a*, 判定码)。
    """
    if brand is None or not np.isfinite(brand) or not (0.0 <= brand <= 1.0):
        return float("nan"), "UNKNOWN_BRAND_INDEX"
    if own_unit_cost <= 0:
        return float("nan"), "UNKNOWN_OWNERSHIP_COST"
    res = residual_exposure(brand, floor, exposure)
    ratio = GAMMA_OWN * res / own_unit_cost
    if ratio <= 1.0:
        return 0.0, "CORNER_NO_OWNERSHIP"
    a = float(np.log(ratio) / GAMMA_OWN)
    if a >= 1.0:
        return 1.0, "AT_OWNERSHIP_CAP"
    code = "BRAND_ALONE_INSUFFICIENT" if floor > 0.0 else "OWNERSHIP_JUSTIFIED"
    return a, code


def brand_threshold(own_unit_cost, floor=0.0, exposure=BASE_EXPOSURE):
    """a* 恰好归零的品牌资产临界值 B*：(1-cov(B*))*exposure + floor = cost/GAMMA_OWN。"""
    need = own_unit_cost / GAMMA_OWN - floor
    if need <= 0.0:
        return 0.0
    if need >= exposure:
        return float("inf")
    cov_star = 1.0 - need / exposure
    return float(S_MID + np.log(cov_star / (1.0 - cov_star)) / S_SLOPE)


# ----------------------------------------------------------------------------
# 合成面板夹具：链固定效应与品牌漂移相关（不随时间变的混淆），真值已知
# ----------------------------------------------------------------------------
N_CHAIN = 150
B1_TRUE, B2_TRUE = -0.18, -0.31
TRUE_TOTAL = B1_TRUE + B2_TRUE


def make_dgp(T, n_chain=N_CHAIN, seed=20261008):
    """按链长 T 生成夹具，返回 (含链固定效应的结果, 不含固定效应的结果)。"""
    rng = np.random.default_rng(seed)
    fe = rng.normal(0.0, 3.0, n_chain)
    drift = 0.35 * fe + rng.normal(0.0, 1.0, n_chain)
    media = np.cumsum(drift[:, None] + rng.normal(0.0, 1.2, (n_chain, T)), axis=1)
    d_media = np.diff(media, axis=1, prepend=media[:, :1])
    dv = np.zeros((n_chain, T))
    dv[:, 0] = fe
    for t in range(1, T):
        lag2 = d_media[:, t - 2] if t >= 2 else d_media[:, 0]
        dv[:, t] = (0.55 * dv[:, t - 1] + 0.06 * fe + B1_TRUE * d_media[:, t - 1]
                    + B2_TRUE * lag2 + rng.normal(0.0, 1.4, n_chain))
    return (panel_wald(dv, d_media, use_fe=True),
            panel_wald(dv, d_media, use_fe=False))


def main():
    print("=" * 74)
    print("品牌资产 × 垂直整合 —— 滞后因果动态、格兰杰检验边界与自营边界求解")
    print("=" * 74)

    # ---------- Part 1 ----------
    print("\n【1】用论文 Table 4 Panel A 系数复算脉冲响应（系数=论文报告值）")
    for name, dl in (("Media(倒序排名)", G_ME), ("Ad(广告基金比例)", G_AD)):
        psi = irdl(PHI_VI, dl)
        cum = np.cumsum(psi[1:])
        lr = long_run(PHI_VI, dl)
        print("  响应变量 VI ← 冲击 %s" % name)
        print("    单期响应 h=1..5 : " + " ".join("%+.4f" % v for v in psi[1:6]))
        print("    5 年累计响应 = %+.4f   闭式长期乘数 = %+.4f   5 年覆盖长期效应的 %.2f%%"
              % (cum[4], lr, 100 * cum[4] / lr))
        print("    已实现占长期效应比例  h=1 : %.2f%%   h=2 : %.2f%%   h=3 : %.2f%%"
              % (100 * cum[0] / lr, 100 * cum[1] / lr, 100 * cum[2] / lr))
        peak_h = int(np.argmax(np.abs(psi[1:6]))) + 1
        print("    单期响应最强出现在第 %d 年，其绝对值是第 1 年的 %.2f 倍"
              % (peak_h, abs(psi[peak_h] / psi[1])))

    psi_me, psi_ad = irdl(PHI_VI, G_ME), irdl(PHI_VI, G_AD)
    cum_me, cum_ad = np.cumsum(psi_me[1:]), np.cumsum(psi_ad[1:])
    print("  两条品牌资产代理的对比：")
    print("    5 年累计 |Media| / |Ad| = %.2f 倍" % (abs(cum_me[4] / cum_ad[4])))
    print("    Ad 通道第 5 年单期响应翻正为 %+.4f，使累计从第 4 年的 %+.4f 回缩到 %+.4f"
          % (psi_ad[5], cum_ad[3], cum_ad[4]))
    print("    VI 自身 5 阶滞后系数之和 = %+.4f（几乎无惯性，动态全部来自滞后分布）"
          % PHI_VI.sum())

    # ---------- Part 2 ----------
    print("\n【2】手写面板内 Wald 格兰杰检验：真值已知时能不能认出来")
    res_fe, res_pooled = make_dgp(18, N_CHAIN, 20261008)
    c5 = CHI2_CRIT[2]
    bias_fe = res_fe["total"] - TRUE_TOTAL
    bias_pooled = res_pooled["total"] - TRUE_TOTAL
    print("  观测数 %d，残差自由度 %d，约束数 q=2，卡方临界值 5%%=%.3f / 1%%=%.3f"
          % (res_fe["obs"], res_fe["dof"], c5[0], c5[1]))
    print("  含链固定效应：Wald = %.2f → 拒绝『品牌资产不格兰杰引起自营比例』" % res_fe["wald"])
    print("    外生滞后系数 : " + "  ".join("%+.4f(SE %.4f)" % (b, s)
                                            for b, s in res_fe["exog_coefs"]))
    print("    合计效应 = %+.4f (SE %.4f)，植入真值 %+.4f，估计偏差 %+.4f"
          % (res_fe["total"], res_fe["total_se"], TRUE_TOTAL, bias_fe))
    print("  不含固定效应：Wald = %.2f，合计效应 %+.4f，估计偏差 %+.4f"
          % (res_pooled["wald"], res_pooled["total"], bias_pooled))
    print("  → 面板内变换把偏差从 %+.4f 压到 %+.4f（改善 %.1f 倍）"
          % (bias_pooled, bias_fe, abs(bias_pooled) / max(abs(bias_fe), 1e-9)))
    short_fe, _ = make_dgp(6, N_CHAIN, 20261008)
    pap9_fe, _ = make_dgp(9, N_CHAIN, 20261008)
    print("  同一夹具改样本长度（动态面板固定效应估计有 Nickell 偏差，T 越短越重）：")
    for lbl, r in (("T=18", res_fe), ("T=9（论文量级）", pap9_fe), ("T=6", short_fe)):
        print("    %-14s 观测 %4d  Wald %8.2f  合计效应 %+.4f  偏差 %+.4f  SE %.4f"
              % (lbl, r["obs"], r["wald"], r["total"], r["total"] - TRUE_TOTAL, r["total_se"]))
    print("    短面板不仅偏差变大，SE 也同步失真：T=6 时 Wald = %.2f 仍'显著'，"
          % short_fe["wald"])
    print("      但点估计已偏到 %+.4f（真值 %+.4f）——显著性与无偏是两件事"
          % (short_fe["total"], TRUE_TOTAL))

    # ---------- Part 3 ----------
    print("\n【3】反向验证：随时间变的共同驱动会让格兰杰在两个方向同时假阳性")
    T = 18
    n_chain = N_CHAIN
    rng2 = np.random.default_rng(99001)
    driver = np.zeros((n_chain, T))
    driver[:, 0] = rng2.normal(0.0, 2.0, n_chain)
    for t in range(1, T):
        driver[:, t] = 0.7 * driver[:, t - 1] + rng2.normal(0.0, 1.6, n_chain)
    media3 = np.cumsum(0.8 * driver + rng2.normal(0.0, 1.0, (n_chain, T)), axis=1)
    d_media3 = np.diff(media3, axis=1, prepend=media3[:, :1])
    dv3 = np.zeros((n_chain, T))
    for t in range(1, T):
        dv3[:, t] = 0.5 * dv3[:, t - 1] - 0.95 * driver[:, t - 1] + rng2.normal(0.0, 1.3, n_chain)
    fwd = panel_wald(dv3, d_media3, use_fe=True)
    rev = panel_wald(d_media3, dv3, use_fe=True)
    ctrl = panel_wald(dv3, d_media3, use_fe=True, extra=driver)
    print("  植入的真实结构系数 = 0.0000（自营比例只依赖共同驱动，不依赖品牌资产）")
    print("  正向 品牌→自营  Wald = %.2f → %s" % (fwd["wald"], "拒绝" if fwd["wald"] > c5[0] else "不拒绝"))
    print("  反向 自营→品牌  Wald = %.2f → %s" % (rev["wald"], "拒绝" if rev["wald"] > c5[0] else "不拒绝"))
    print("  假阳性合计效应 = %+.4f (SE %.4f)：带上了一个看似合理的负号" % (fwd["total"], fwd["total_se"]))
    chi2_ctrl = float((ctrl["total"] / ctrl["total_se"]) ** 2)
    print("  把共同驱动一并放进方程后：品牌滞后合计 = %+.4f (SE %.4f)，卡方 = %.2f → %s"
          % (ctrl["total"], ctrl["total_se"], chi2_ctrl,
             "仍拒绝" if chi2_ctrl > c5[0] else "假阳性消失"))

    # ---------- Part 4 ----------
    print("\n【4】治理替代求解：品牌资产 → 最优自营比例的边界")
    COST_VERY_CHEAP, COST_BASE, COST_POOR = 15.0, 45.0, 120.0
    brands = [0.10, 0.20, 0.45, 0.70, 0.85]
    print("  合同自我执行覆盖率 cov(B)：" + "  ".join(
        "B=%.2f→%.4f" % (b, contract_coverage(b)) for b in brands))
    print("  各情形下的最优自营比例 a*：")
    for label, cost, floor in (
            ("自营极便宜/国内服务", COST_VERY_CHEAP, 0.0),
            ("自营适中/国内服务", COST_BASE, 0.0),
            ("自营昂贵/国内服务", COST_POOR, 0.0),
            ("自营适中/国际在场", COST_BASE, 12.0),
            ("自营适中/零售导向", COST_BASE, 9.0),
    ):
        vals, codes = [], []
        for b in brands:
            a, code = optimal_integration(b, cost, floor)
            vals.append("B=%.2f→%.4f" % (b, a))
            codes.append(code)
        thr = brand_threshold(cost, floor)
        thr_txt = ("%.4f" % thr if np.isfinite(thr)
                   else "不存在（地板高于临界值）")
        if np.isfinite(thr) and thr > 1.0:
            thr_txt = "%.4f（越出可测品牌域，即品牌再高也压不到零）" % thr
        print("    %-20s %s" % (label, "  ".join(vals)))
        print("    %-20s 判定码(首/末) %s / %s   归零临界品牌资产 B* = %s"
              % ("", codes[0], codes[-1],
                 thr_txt))

    a_cheap_lo, _ = optimal_integration(0.20, COST_BASE, 0.0)
    a_cheap_hi, _ = optimal_integration(0.70, COST_BASE, 0.0)
    a_poor_lo, _ = optimal_integration(0.20, COST_POOR, 0.0)
    a_poor_hi, _ = optimal_integration(0.70, COST_POOR, 0.0)
    d_cheap, d_poor = a_cheap_lo - a_cheap_hi, a_poor_lo - a_poor_hi
    print("  同一品牌跨度 B:0.20→0.70 的自营比例降幅：")
    print("    资源充裕(自营单位成本 %.0f) %.4f ｜ 资源紧张(%.0f) %.4f → 前者是后者的 %.2f 倍"
          % (COST_BASE, d_cheap, COST_POOR, d_poor, d_cheap / max(d_poor, 1e-9)))
    _poor = [(b, optimal_integration(b, COST_POOR, 0.0)) for b in brands]
    _first0 = next((b for b, (a, _c) in _poor if a <= 1e-9), None)
    _thr_poor = brand_threshold(COST_POOR, 0.0)
    assert _first0 is not None and np.isfinite(_thr_poor), \
        "资源紧张档应存在被顶角钉在 0 的品牌水平，否则截角机制解释不成立"
    assert abs(dict((b, a) for b, (a, _c) in _poor)[0.20] - 0.1331) < 5e-4, \
        "B=0.20 的读数变了，正文引用的 0.1331 需同步改"
    print("    论文 H2 预测『资源多则效应更弱』，实测方向相反；模型给出的成因是截角：")
    print("    资源紧张档只在 B>=%.2f（归零临界 B*=%.4f）起被顶角钉在 0，该段无可降幅度；" \
          "B 低于它仍有幅度：%s"
          % (_first0, _thr_poor,
             "  ".join("B=%.2f->%.4f" % (b, a) for b, (a, _c) in _poor if a > 1e-9)))

    a_intl_lo, _ = optimal_integration(0.20, COST_BASE, 12.0)
    a_intl_hi, _ = optimal_integration(0.70, COST_BASE, 12.0)
    a_ret_hi, _ = optimal_integration(0.85, COST_BASE, 9.0)
    a_intl_85, _ = optimal_integration(0.85, COST_BASE, 12.0)
    a_dom_85, code_dom_85 = optimal_integration(0.85, COST_BASE, 0.0)
    print("  残余敞口地板（与品牌无关的治理缺口）在 B=0.85 处的影响：")
    print("    国内服务 %.4f(%s) ｜ 国际在场 %.4f ｜ 零售导向 %.4f"
          % (a_dom_85, code_dom_85, a_intl_85, a_ret_hi))
    print("  国际在场降幅 %.4f < 国内降幅 %.4f → 品牌对自营的抑制被削弱（论文 H3/H5 同向）"
          % (a_intl_lo - a_intl_hi, d_cheap))

    scale = 3.0
    a_base, _ = optimal_integration(0.45, COST_BASE, 0.0)
    a_scaled, _ = optimal_integration(0.45, COST_BASE * scale, 0.0,
                                      exposure=BASE_EXPOSURE * scale)
    print("  规模中性检验（敞口与自营成本同比放大 %.1f 倍）：a* %.6f vs %.6f → 差 %.2e"
          % (scale, a_base, a_scaled, abs(a_base - a_scaled)))
    print("    论文 H4（连锁规模加强效应）实测不显著；模型里规模只同时放大分子分母，不改变比值")

    a_cap, code_cap = optimal_integration(0.10, COST_VERY_CHEAP, 60.0)
    print("  自营极便宜 + 高残余敞口下的顶角解：a* = %.4f，判定码 %s" % (a_cap, code_cap))
    a_unk, code_unk = optimal_integration(None, COST_BASE, 0.0)
    print("  品牌资产指数缺失时的处置：a* = %s，判定码 %s（拒绝输出比例）"
          % ("nan" if np.isnan(a_unk) else "%.4f" % a_unk, code_unk))

    # ---------------- 断言（全部可失败） ----------------
    lr_me = long_run(PHI_VI, G_ME)
    assert abs(cum_me[4] / lr_me - 1.0) < 0.01, "5 年累计应覆盖长期效应的 99% 以上"
    assert lr_me < 0.0, "品牌资产对自营的长期效应应为负"
    assert abs(cum_me[0] / lr_me) < 0.10, "第 1 年应只实现很小一部分长期效应"
    assert abs(cum_me[1] / lr_me) < 0.40, "前两年累计应未过半"
    assert psi_ad[5] > 0.0 and cum_ad[4] > cum_ad[3], "广告基金通道第 5 年应翻正"
    assert abs(PHI_VI.sum()) < 0.01, "VI 自回归持续性应极弱"

    assert res_fe["wald"] > c5[1], "真值存在时面板内 Wald 必须在 1% 水平拒绝"
    assert res_fe["total"] < 0.0, "回收的合计效应必须为负"
    assert abs(bias_fe) < 0.05, "面板内估计必须接近植入真值"
    assert abs(bias_pooled) > abs(bias_fe), "不含固定效应应更偏"
    assert abs(pap9_fe["total"] - TRUE_TOTAL) > abs(bias_fe), "T=9 短面板应放大估计偏差"
    assert pap9_fe["wald"] > c5[1], "短面板的显著性不会跟着变差——假安全来源"

    assert fwd["wald"] > c5[0], "共同驱动下正向应出现假阳性"
    assert rev["wald"] > c5[0], "共同驱动下反向应同时假阳性"
    assert chi2_ctrl < c5[0], "控制共同驱动后假阳性必须消失"

    assert a_cheap_hi < a_cheap_lo, "品牌升→自营降（论文核心结论）"
    assert d_cheap > d_poor, "资源充裕一方的抑制幅度必须更大（复现论文对 H2 的反驳）"
    assert a_intl_lo - a_intl_hi < d_cheap, "国际在场必须削弱品牌对自营的抑制"
    assert a_dom_85 == 0.0 and a_intl_85 > 0.0 and a_ret_hi > 0.0, "国内应进顶角、另两类不能"
    assert abs(a_base - a_scaled) < 1e-9, "规模中性：同比放大不应改变自营比例"
    assert code_cap == "AT_OWNERSHIP_CAP" and a_cap == 1.0, "极端残余敞口必须触顶"
    assert code_unk == "UNKNOWN_BRAND_INDEX" and np.isnan(a_unk), "品牌指数缺失必须拒判"
    assert brand_threshold(COST_BASE, 0.0) > brand_threshold(COST_POOR, 0.0), \
        "资源紧张的系统应更早停止为自营辩护"

    print("\n[✓] Brand-Equity-Vertical-Integration-Boundary 测试通过")


if __name__ == "__main__":
    main()
```

---

## ④ 技能关联

- **前置（prerequisite）**：[[Skill-Multivariate-Cointegration]]（VAR/VECM 那一套：单位根检验、协整 rank 检验、滞后阶选择——论文的 LLC/ADF/Johansen/五判据选阶正是它的前置件；不懂它就读不懂「为什么 Ad 与 Media 要进一阶差分而 VI 进水平」）
- **前置（prerequisite）**：[[Skill-DiD-Difference-in-Differences]]（非实验识别的对照基准。用它作参照才能看清本卡的弱点：DiD 至少要求一个可指认的外生处理，而 Granger 只要求「先发生」，③ Part 3 就是在演示「先发生」可以是被第三因素造出来的）
- **延伸（extends）**：[[Skill-Sensitivity-Analysis-Causal]]（同一精神的另一实现：那个技能问「多大的未测混淆能翻结论」，本卡 ③ Part 3 问「混淆存在时检验会给出什么读数」。两张卡应配对使用——先读本卡的假阳性演示，再去做敏感性定标）
- **延伸（extends）**：[[Skill-Brand-Penetration-Modeling]]（品牌资产的另一条度量线：Bass 扩散给出的是各市场品牌渗透轨迹，可直接作为本卡 `B` 指数的输入；该卡回答「品牌能长多快」，本卡回答「长起来之后渠道结构要不要改」）
- **可组合（combinable）**：[[Skill-Contribution-Margin-By-Channel]]（把 a\* 落到钱上：该卡给的渠道贡献毛利是自营单位成本 `c` 与治理敞口 `L` 的取数来源；没有它，本卡的边界只能停在形状，不能定标）
- **可组合（combinable）**：[[Skill-Marketing-Mix-Modeling]]（论文称品牌投入为「双重投资」：在 MMM 里品牌广告与渠道投入是两条竞争同一预算的响应曲线，本卡提供的是它们之间的**结构替代率**；两张卡合用才能回答「这笔钱该投品牌还是投自营」）

---

## ⑤ 商业价值评估

- **ROI 口径（算式 + 口径标注，非企业实测）**：本卡的收益项是**避开的自营资本占用**，不是新增 GMV。
  算式：`年避资本占用 ≈ 门店总数 × 单店年占用资本 × (a*(B_旧) − a*(B_新))`（**差值式**）。
  为什么不用比值式 `(1 − a*(B_新)/a*(B_旧))`：本卡主打的交付正是 `a*(B_旧) = 0` 的 `CORNER_NO_OWNERSHIP` 顶角，比值式在那里**分母为 0 而无定义**；差值式在顶角自然给出 0，即「已经没有自营可避」，与 ③ Part 4 的读数一致。
  形状取自 ③ Part 4（`a*(B)` 在 B 从 0.20 到 0.70 区间降 **0.4545**，资源紧张时只降 **0.1331**），**单店年占用资本必须用本卡 `c` 换成企业口径重算后才有金额**；本卡不承诺金额，因为 `L`、`F`、`c` 全为口径示例。
- **第二项收益（可量化但不属于本卡产出）**：品牌投入的治理替代价值 = 「为达到同样治理效果所需自营成本」与「同等预算的品牌投入」之差。③ 的 `B*` 就是拐点：**成本 45 时 B* = 0.7895，成本 120 时只有 0.4044**——养不起自营的体系更早该把钱转到品牌侧。
- **实施难度**：⭐⭐⭐⭐☆（1–5）。不是代码难——③ 只用 numpy 闭式递推。难在**取数**：需要 ≥5 年的渠道结构与品牌代理面板（年度、按市场分链），而 ③ Part 1 显示第 1 年只实现 **6.30%** 的长期效应，短窗口数据根本无法验证；且品牌代理要两个以上（③ 显示两个代理的量级差 **13.15 倍**）。
- **优先级评分**：⭐⭐⭐☆☆。**方向价值高（能挡掉一次不划算的自营收购）但可验证性低**：调整 R² 9.26%（论文报告值）、无硬识别设计、机制链未被检验、且**后向自制/外包没有证据**。当「结构取舍的讨论框架」用值得排，当「一个可以立项的量化模型」用不值得。
- **评估依据**：论文自身的一篮子稳健性（换代理、换先验、换滞后阶、平衡子面板、去顶角、缩尾、去控制变量、机制转换模型）都在同一方向上成立，因此**结论的方向**可信度高于一般观察性面板研究；但 ③ Part 3 本地实测证明：**只要存在一个随时间变的共同驱动，Granger 在两个方向同时给出「显著」且带合理符号的假效应（Wald 802.08 / 6.49，合计 −0.9160）**。所以本卡的定位是**给出可比较的组合配置与取舍说明，而不是给出因果证明**。
- **使用边界（必须随交付一起说）**：该结论只能用于**前向（下游）渠道所有权**。供应侧自制/外包、以及非特许的平台经销体系均超出论文的实证范围，属 ① 的未验证项，不得由本卡外推。
