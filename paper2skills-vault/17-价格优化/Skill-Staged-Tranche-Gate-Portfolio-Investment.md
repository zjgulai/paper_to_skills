---
title: Staged Tranche Gate Portfolio Investment — 分阶段里程碑门控投资
doc_type: knowledge
module: 17-价格优化
topic: staged-tranche-gate-portfolio-investment
status: stable
created: 2026-12-18
updated: 2026-12-18
owner: self
source: arxiv:1910.09132
roadmap_phase: phase4
expert_seats:
  - AGT-008
  - MGT-001
---

# Skill Card: Staged Tranche Gate Portfolio Investment — 分阶段里程碑门控投资

> **论文**：Multi-Stage Compound Real Options Valuation in Residential PV-Battery Investment（arXiv:1910.09132，2019-10-21，econ.EM/q-fin.GN，10 页 2 表 7 图；comment 标 submitted to Elsevier Energy，无 journal_ref/DOI，按预印本口径）
> **arXiv**：1910.09132 | **桥梁**: 17-价格优化 ↔ 06-增长模型（立项 ECV / 组合排序） | **画布机制**: `C-021 商业论证 / C-036 经营经济性评估` | **席位**: `AGT-008`, `MGT-001`
> **反直觉来源**：标准 NPV 判 –240k AUD 立即放弃，联立定价的复合期权值 660k、弹性投资值 420k（Table 2 S1，p8）；把延期与扩容拆开各拍一次，660k 塌到 350k、Year 5 执行概率 90%→84%（§4.3 p8）——组合结论落不成节拍，根因是每级 tranche 没把后续期权价值回加进门判据。
> **业务桥**：母婴新品的「首单试水→追单→品类扩张」不是三次独立批款，而是同一条美式复合期权链；门不是达成 KPI 即放款，而是 `Π_t + F_{t+1} ≥ Φ_t(X_t)`——立即行权的 payoff 加后续期权价值，要大于等于继续等的期望价值。节拍是执行年份的概率分布，不是 0/1 结论。

---

## ① 算法原理

### 核心思想

实证锚点（Table 2 S1，p8）：NPV –240k AUD vs 复合 ROV 660k ⇒ 弹性投资值 420k；忽略期权交互塌到 350k、Year 5 概率 90%→84%；第二期扩容期权单独值 330k、Year 5 执行 81%（§4.3 p8）。

论文把投资拆成两期决策窗（各 5 年、逐年节点），用 LSMC 反向回归估延续价值 Φ：终值折现到当前状态变量的一组幂基上，逐路径按式(6)/(10) `Φ ≤ Π + F_{h+1}` 更新停时 τ，再用所有 in-the-money 路径的折现 payoff 均值给期权定价（式(7)，Ω=10,000 条 MC 路径）。τ 的频次分布就是投资节拍。门是**相对量**——继续持有到下一里程碑的期望价值——而不是固定 KPI 阈值；负 payoff 路径直接放弃，止损内生。

### 数学直觉

`F_h(t) = max(Π_h(t) + F_{h+1}(t), Φ_h(t))`，`F_{h+1}(t₀) = (1/|Ω|) Σ_ω e^{-rτ(ω)} Π_{h+1}(τ(ω), X_τ(ω))`。论文明确授权 n 级嵌套：第 h+n 级 payoff 必须并入第 h+n−1 级的门（§2.1 p4）；但只做了 2 级数值验证，3 级以上属外推。状态一变节拍就变：µd=3% ⇒ Y5 90%→77%（ROV 740k / 弹性值 630k）；βf=15% ⇒ 97%；σpv=20% ⇒ 92%；σf=20% ⇒ 84%（Table 2 S2–S6，p8）——期权价值与执行概率可以反向移动，不能用估值高低代替节拍判断。

### 关键假设与迁移

- 论文状态过程：需求 GBM µ=1.5%/σ=9.8%，柴油价 OU β=5%/水平 2.6/σ=4.7%，设备单价风险中性 GBM r=6%/σ=9%（§3.2 式(15)–(21) p6）；数据为 Ausgrid Top Ryde 变电站 2014–2017 实测，DG 600 $/kW、DNSP 承担 70% 采购成本（§3.1 p5）。母婴场景必须重标定，σ/µ 不可沿用。
- 论文只处理单资产、无预算约束与跨候选排序；`Σ_i b_i ≤ Budget` 与 MPI/ECV 排序须外接既有组合排序卡。论文也没有成功概率的贝叶斯更新，「ECV 动态重估」= 本卡门判据 + 既有立项 ECV 式的拼接，属本项目构造，不是论文结论。

## ② 母婴出海应用案例

### 场景1：新品首单→追单→品类扩张的三段放款节拍

- **业务问题**：母婴新品立项后，财务按固定 KPI 逐年批款；首单达标就追单，扩张单独再评，结果组合取舍落不成投资节拍，钱压在长尾 SKU 上。
- **预期产出**：把三段 tranche 建成嵌套期权链，每年节点用截面回归给出 Φ_t，按 `Π_t + F_{t+1} ≥ Φ_t` 逐路径更新 τ；输出每段执行年份概率分布与联立估值，拆开拍板的低估额单列，作为「必须先批哪一段」的取舍依据。
- **三轨验证**：成本参数是回归拟合与 10,000 条模拟路径的计算开销（论文未给运行时与收敛误差界）；合规是放款依据必须可复算、负 payoff 自动放弃；风险是三阶段用论文 2 级外推，需限定在首单/追单/扩张三级以内。

### 场景2：状态漂移触发的节拍重估

- **业务问题**：需求增速上修或采购单价波动抬高，团队看到 ROV 变高就追加追单预算，但执行概率反而下移，现金排期错配。
- **预期产出**：按 Table 2 S2/S4/S5/S6 的方向语义做敏感性回放，输出「估值变化 + Y5 执行概率变化」双轴；估值升但概率降时锁住资金节拍、只调门阈值，不提前放款。
- **三轨验证**：成本是敏感性网格的重复拟合；合规是保留每次重估的输入快照与版本；风险是论文的负 payoff 丢弃规则在小样本下可能高估尾部价值，需要以实测回测校准。

## ③ 代码模板

```python
# 纯标准库简化版：固定路径 + 解析 Φ，演示门判据与方向语义，非 LSMC 数值复现。
# 失效边界：真实 LSMC 需 10,000 条路径、逐年幂基回归，路径数与基函数决定精度。
R = 0.06
HORIZON = 5

def continuation(year, mu_d, sigma_f):
    # Φ：继续等的价值；需求 drift 与不确定性升高都抬升它。
    return 400.0 + 1000.0 * (mu_d - 0.015) + 600.0 * (sigma_f - 0.047)

def payoff(year, mu_d, sigma_f):
    # 设备单价学习曲线随年份下降（postpone 越久 payoff 越高）；燃料波动抬升成本。
    return -240.0 + 100.0 * year + 500.0 * (mu_d - 0.015) - 500.0 * (sigma_f - 0.047)

def option_value(mu_d=0.015, sigma_f=0.047, next_value=330.0):
    """返回 (期权价值, 停时年份)；tau=0 表示逐年节点都没过门。"""
    tau, pi = 0, payoff(HORIZON, mu_d, sigma_f)  # 未过门时 pi 仍是末年强投 payoff，只有 tau 挡得住
    for year in range(1, HORIZON + 1):
        current = payoff(year, mu_d, sigma_f)
        if current + next_value >= continuation(year, mu_d, sigma_f):
            tau, pi = year, current  # 式(10) Φ <= Π + F_{h+1}：平局也算过门，故取 >= 不是 >
    if tau == 0:
        return 0.0, None  # 逐年节点都没过门
    if pi <= 0.0:
        return 0.0, None  # 负 payoff 路径放弃，止损内生
    return pi / (1.0 + R) ** tau, tau

def portfolio_gate(budgets, candidates):
    """级联放行：后续 tranche 价值回加后才允许当前级过门。"""
    released, remaining = [], sum(budgets)
    for name, need, future_value in candidates:
        value, tau = option_value(next_value=future_value)
        if value >= need and tau == HORIZON and need <= remaining:
            released.append((name, tau))
            remaining -= need
    return released, remaining

base_value, base_tau = option_value()
fast_value, fast_tau = option_value(mu_d=0.03)
volatile_value, volatile_tau = option_value(sigma_f=0.20)
never_value, never_tau = option_value(next_value=0.0)  # 逐年都没过门
stop_value, stop_tau = option_value(mu_d=-0.40, sigma_f=0.20)  # Y5 过门但 payoff=-24.0
zero_value, zero_tau = option_value(mu_d=-0.32, sigma_f=0.232)  # Y5 过门且 payoff==0.0
tie_value, tie_tau = option_value(next_value=140.0)  # 平局：260 + 140 == Φ 400
# 探针先算先断：删判定时要拿到 AssertionError，而不是崩在后面那行 TypeError。
assert never_tau is None and never_value == 0.0  # 删 `tau == 0` 即按未过门的强投 payoff 计价
assert stop_tau is None and stop_value == 0.0  # 删 `pi <= 0.0` 即泄漏 -17.9 的负价值
assert zero_tau is None and zero_value == 0.0  # `pi <= 0.0` 改 `pi < 0.0` 即把零 payoff 当可行
assert tie_tau == HORIZON and tie_value > 0.0  # 式(10) 门改成严格 `>` 即把平局判成不过门
coupled = option_value(next_value=330.0)[0]
split = option_value(next_value=0.0)[0]
released, remain = portfolio_gate(
    [240.0, 120.0],
    [("扩产", 300.0, 330.0), ("首单", 100.0, 330.0), ("追单", 120.0, 0.0), ("清尾", 0.0, 0.0)])
over, over_remain = portfolio_gate([150.0, 60.0], [("首单", 100.0, 330.0), ("扩张", 190.0, 330.0)])

assert base_tau == HORIZON and base_value > 0              # 基准门可达
assert fast_tau == HORIZON and fast_value > base_value     # µd↑：ROV 升（S2 740k）
assert volatile_tau == HORIZON and volatile_value < base_value  # σf↑：ROV 降（S5 640k）
assert coupled > split                                      # 联立 > 拆开：660k vs 350k
assert len(released) == 1 and remain == 260.0               # 扩产超估值、清尾节拍未到：都不放行
assert over == [("首单", HORIZON)] and over_remain == 110.0  # 预算门：额度用尽即停，过门也不放行
print(f"base={base_value:.1f} fast={fast_value:.1f} volatile={volatile_value:.1f}")
print(f"coupled={coupled:.1f} split={split:.1f} released={released} remain={remain:.1f}")
print("[✓] 分阶段里程碑门控投资测试通过")
```

## ④ 技能关联

- **前置**：[[Skill-Product-Definition-Business-Case-Gate]]（立项门的静态 ECV；本卡接其后的资金节拍）
- **前置**：[[Skill-Global-Portfolio-Ranking-Resource-Reallocation]]（MGT-001 的跨候选排序与预算分配；本卡把排序结论编译为 tranche 日历）
- **可组合**：[[Skill-Real-Options-Product-Launch-Timing]]（同域期权记号：期权费/标的/波动率；本卡升级为 n 级嵌套与逐年门）
- **延伸**：[[Skill-Strategic-Stop-Kill-Decision-Criteria]]（负 payoff 路径放弃属模型内生止损，停投判据由该卡细化）

## ⑤ 商业价值评估

- **ROI 预估（业务假设，非论文事实，需项目实测校准）**：以单次新品投放预算 240k–660k AUD 量级为参照，避免一次「拆开拍板」的 310k（+89%）系统性低估、或把执行概率 90% 的节拍提前到 77% 场景的错配，即覆盖建模与回归拟合成本；ROI 量级区间按可释放预算的 10%–40% 估计，未经回测不视为承诺值。
- **实施难度**：⭐⭐⭐⭐☆；成本在状态变量标定、截面回归的 Φ 拟合与逐年现金流口径统一，算法本身是标准 LSMC 递归。
- **优先级**：⭐⭐⭐⭐⭐；涉及多批资金放行、预算上限与跨候选取舍的新品立项场景优先。
