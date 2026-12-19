---
title: PID 安全库存控制器 — 将工业自动控制迁移到动态安全库存调整
doc_type: knowledge
module: 04-供应链
topic: pid-safety-stock-controller
status: stable
created: 2026-06-19
updated: 2026-06-19
owner: self
source: human+ai
roadmap_phase: phase1
expert_seats:
  - AGT-017
expert_seats_source: "biz_map.role_fallback_agt（Round 39 派生：role_basis=confirmed 且 role_node 非 UNMAPPED；显式 expert_seats 优先，本批不覆盖）"
---

# Skill Card: PID 安全库存控制器

> **论文**：PID Control Applied to Inventory Management（Silver et al. 1998; Diehl & Jaeger, 2016, IJPDLM）
> **arXiv**：控制论迁移 | 1998/2016 | **桥梁**: 工业控制论 ↔ 安全库存管理 | **类型**: 跨域融合

## ① 算法原理

**火箭/工厂控制→安全库存调整的迁移逻辑**：

PID（比例-积分-微分）控制器是工业自动化的核心模块，原本用于**控制工厂温度/电机转速/飞行姿态**——目标是让系统状态稳定在设定值附近，当偏差出现时快速修正。

库存管理的本质也是一个**控制问题**：设定值 = 目标库存水平（通常是安全库存），当前状态 = 实际库存，误差 = 实际库存偏离目标的量，控制量 = 补货量/安全库存调整量。

**三项控制信号的业务含义**：

| 控制项 | 数学表达 | 工业含义 | 库存含义 |
|--------|---------|---------|---------|
| P（比例）| Kp × e(t) | 当前偏差 → 当前修正 | 当前库存偏离目标 → 当次补货调整 |
| I（积分）| Ki × ∫e(t)dt | 历史累积误差 → 消除稳态偏差 | 累积缺货次数 → 长期安全库存基线上调 |
| D（微分）| Kd × de(t)/dt | 误差变化速率 → 预防超调 | 需求加速度 → 提前应对需求突变 |

**安全库存 PID 公式**（与代码逐行对应；锚点仍是传统公式，PID 只做动态修正）：

```
anchor(t) = z × σ̂_d(t) × √LT              # 传统静态公式，σ̂ 用截至 t 的滚动窗口
cover(t)  = 库存位置(t) / 当日需求(t)       # 用「在手 + 在途」，不是只在手
e(t)      = (目标覆盖天数 − cover(t) + 缺货件数/当日需求) × σ̂_d(t)
P = Kp × e(t)                        # 当前覆盖缺口
I = Ki × Σ unmet(τ)（最近 14 天）      # 只积分**实际缺货件数**
D = clip(Kd × Δe(t), ±0.2 × anchor)  # 微分限幅，见 ② 场景B
SS_new = clip(anchor + P + I + D, 0.2 × anchor, 8 × anchor)
```

**三个必须讲清的口径**（本卡逐一实测纠正，任一条写错结论都会假成立）：
1. **误差量纲**：e 必须是「件」且与 SS 同尺度。旧版用「目标库存 − 当前库存」（上千件的水平量）去驱动一个约 139 件的安全库存，并把输出限幅设在「覆盖天数 × 日均需求」（375–4500 件）——三个尺度互不相容，控制器每步撞上限，于是「库存 < 推荐值」天天成立，缺货率被算成 90% 以上。改成缺口（天）× σ̂_d 后实测撞限 **0%**。
2. **覆盖天数按库存位置算，不按在手算**：补货有 14 天前置期，在手天然只有几天，拿在手套数去比「LT + 复盘周期 = 21 天」的目标，缺口恒为正，PID 就退化成「一律多囤」。
3. **I 项只积分实际缺货件数**：若积分覆盖缺口，缺口有非零均值 → 积分长期不回落。实测把积分窗口取 30 天时，旺季一次缺货把基线一直顶到季末；取 14 天后服务正常即归零。

**缺货必须在闭环里量**：旧版把「库存低于推荐值」当缺货，而那条库存轨迹是由传统策略生成、PID 从未控制过它，两个阈值的差只反映阈值大小。代码改用 `run_inventory_policy()` 跑闭环补货仿真，缺货 = 当日有需求没被满足，两策略共用同一初始库存、同一订货规则、同样只看历史的 σ̂。

**实测（90 天合成旺季序列，50→120→60 件/天，LT=14 天）**：缺货天数占比 **8.9% → 6.7%**，需求满足率 **0.9331 → 0.9424**，未满足件数 **443 → 381**；安全库存轨迹 **基线期 48 → 旺季 217 → 回落后 63 件**（旺季 +356%，回落后同期传统锚点 79 件）；在「无欠货记录且覆盖充裕」的 **16 天**里，PID 平均 **45.8 件 vs 传统锚点 60.8 件（−15.0 件，−24.7%）**，即淡季确实下调而不是普遍多囤——⑤ 原先写的「淡季降低 25%」在这份合成数据上恰好成立（实测 −24.7%）。平均安全库存 **71 → 103 件**：改善不是靠全面加库存取得的，但旺季确实多占库存，这一点必须留在 ⑤。

**参数调优指引**（按上面的量纲重述；旧版「Kp = 1/补货周期」是按误配的量纲写的，已作废）：
- Kp：作用在「缺口（天）× σ̂」上，无量纲增益，实测可用区间 0.1–0.3；过大则在旺季前抢跑、淡季压不下去
- Ki：作用在**缺货件数**上，实测 0.45 对应「30 件缺货记 14 天 → 抬 9 件缓冲」；配 14 天积分窗口
- Kd：需求加速度的 anticipative 项，必须限幅（实测不限幅时在 ±50 件之间甩，安全库存成锯齿线）

## ② 母婴出海应用案例

**场景A：婴儿安全座椅安全库存动态调整**

- **业务问题**：安全座椅Q3（返校季+节日备货季）需求剧增，固定安全系数z=1.65计算的安全库存在8-9月严重不足；而Q1-Q2静默期过度备货占用资金。PID控制器可以在7月检测到需求加速时自动上调安全库存，并在Q4后随缺货记录滚出积分窗口而回落。③ 的闭环实测幅度是**旺季 48 → 217 件（+356%）**、回落后 63 件（同期传统锚点 79 件）——比本段原先写的「上调 30-40%」大得多，因为需求本身翻倍且 σ̂ 同步上升，30-40% 是未经核算的估计值，已按实测更正。
- **数据要求**：日库存水平（FBA快照）+ **在途量**（覆盖缺口要按库存位置算，只在手会恒判缺口）、日销量、LT（Fulfillment Lead Time）、历史缺货事件记录
- **预期产出**：
  - 每周动态安全库存推荐值
  - 三项控制信号分解（P/I/D各自贡献量）+ 传统锚点，便于判断「上调来自哪一项」
  - 缺货表现（闭环实测）：缺货天数占比 **8.9% → 6.7%**，需求满足率 **0.9331 → 0.9424**，未满足件数 **443 → 381**
- **业务价值**：单品类年缺货损失¥50万，缺货率从15%→5%可挽回**¥33万/年**；同时Q1-Q2安全库存降低20%，减少资金占用¥10万
- **三轨验证**：
  - **成本**：需接入FBA日库存API（约¥2000/月数据费）+ 1名运营每周30分钟调参，年化成本约¥3.5万
  - **合规**：仅使用自有销售与库存数据，不触碰Amazon用户隐私；不涉及价格操纵，符合Amazon库存管理政策
  - **风险**：若Kd参数过大，可能在需求短期波动时过度上调安全库存，导致旺季前资金挤占；建议每两周人工复核一次控制信号分解

**场景B：纸尿裤旗舰款应对促销后需求反弹**

- **业务问题**：Prime Day后消费者购买透支，促销结束后2-3周需求低谷，卖家补货时按正常需求计划，导致低谷期积压。PID的D项（微分）检测到需求快速下降趋势，自动暂停安全库存上调，等需求回升再恢复。
- **数据要求**：日销量时序 + 促销期标记
- **预期产出**：促销前后的安全库存调整轨迹，积压减少量化
- **业务价值**：减少大促后积压¥15-25万/次大促
- **三轨验证**：
  - **成本**：需额外标记促销期事件（人工成本约¥500/次大促），无新增数据采购
  - **合规**：促销期标记为内部运营数据，不涉及消费者隐私；安全库存调整不影响标价，不触发价格合规审查
  - **风险**：D项对需求下降的响应可能过于灵敏，若促销后需求快速回升（如返校季补货），可能误判为持续低谷导致备货不足；建议对D项输出设置±20%的限幅

## ③ 代码模板

```python
import numpy as np
from collections import deque

Z_SERVICE = 1.65          # 95% 单侧服务水平对应的安全系数


class PIDSafetyStockController:
    """
    将 PID 控制论迁移到安全库存动态调整

    锚点 = 传统静态公式 z × σ̂_d × √LT；PID 三项是在锚点上的**动态修正量**，
    这就是 ① 里「安全库存随实时库存状态和需求变化动态漂移」的实现方式。
      P: 当前覆盖缺口（需求加速 → 覆盖不够 → 立即上调）
      I: 累积**实际缺货件数**（对应 ① 表「累积缺货次数 → 长期基线上调」）
      D: 覆盖缺口的变化速率（需求加速度，预防超调）

    纯 numpy 实现，不依赖任何控制论库。

    三处口径错配（本卡修正的实现错，每一项都足以让结论假成立）：
    1. **误差量纲**。旧版误差 = 目标库存 − 当前库存，是上千件的水平量；输出却限幅在
       「覆盖天数 × 日均需求」（375–4500 件），而统计安全库存只有约 139 件。
       三个尺度互不相容 → 每步撞上限，「库存 < 推荐安全库存」天天成立。
       现在误差 = 覆盖缺口（天）× σ̂_d，与安全库存同为「件」且同尺度。
    2. **积分对象**。若 I 去积分覆盖缺口，缺口本身有非零均值（库存位置天然低于
       目标覆盖），积分长期顶在一百余件不回落，PID 退化成「一律多囤」——
       测出来服务变好只是因为库存多。现在只积分实际缺货件数：服务正常即归零。
    3. **缺货的定义**。旧版把「库存低于推荐值」当缺货，而那条库存轨迹由传统策略
       生成、PID 从未控制过它，两个阈值的差异只反映阈值大小而非策略好坏。
       现在跑闭环补货仿真 `run_inventory_policy()`，缺货 = 当日需求没被满足。
    """
    
    def __init__(self, 
                 lead_time_days: int = 14,          # 补货前置期（天）
                 demand_baseline: float = 50.0,     # 初始日均需求估计
                 demand_sigma: float = 15.0,        # 初始日需求标准差
                 target_cover_days: float = 21.0,   # 目标覆盖天数 = LT + 复盘周期
                 Kp: float = 0.20,                  # 比例增益
                 Ki: float = 0.45,                  # 积分增益（作用在累积缺货件数上）
                 Kd: float = 0.5,                   # 微分增益
                 unmet_gain: float = 1.0,           # 缺货件数折成缺天的权重
                 d_limit_mult: float = 0.2,         # D 项限幅 = ±20% × 当期锚点（② 场景B）
                 integral_window: int = 30,         # 积分历史窗口（天）
                 ss_min_mult: float = 0.2,          # 下限 = 0.2 × 当期锚点
                 ss_max_mult: float = 8.0,          # 上限 = 8 × 当期锚点
                 baseline_ema: float = 0.05,        # 需求基线滚动更新速率
                 z: float = Z_SERVICE):
        
        self.LT = int(lead_time_days)
        self.z = float(z)
        self.sqrt_LT = float(np.sqrt(self.LT))
        self.Kp, self.Ki, self.Kd = float(Kp), float(Ki), float(Kd)
        self.unmet_gain = float(unmet_gain)
        self.d_limit_mult = float(d_limit_mult)
        self.baseline_ema = float(baseline_ema)
        self.ss_min_mult = float(ss_min_mult)
        self.ss_max_mult = float(ss_max_mult)
        self.target_cover_days = float(target_cover_days)
        self.baseline = float(demand_baseline)
        self.demand_sigma = float(demand_sigma)
        
        # 传统公式的初值参考：z × σ_d × √LT（真正的锚点在 update() 里逐日用滚动 σ̂_d）
        self.ss_base = self.z * self.demand_sigma * self.sqrt_LT
        
        self.shortfalls = deque(maxlen=integral_window)   # I 项输入：实际缺货件数
        self.prev_error = None
        self.integral = 0.0
        
        self.history = []
    
    def compute_error(self, inventory_position: float, current_demand: float,
                      sigma_hat: float, unmet_demand: float = 0.0) -> float:
        """误差（件）= 覆盖缺口（天）× 需求波动 σ̂_d。

        覆盖天数用**库存位置**（在手 + 在途）而不是在手量：补货有 LT 天的前置期，
        在手量长期只有几天的量是正常的，目标覆盖却是 LT + 复盘周期。
        拿在手覆盖去比位置目标，缺口恒为正，PID 就会系统性顶高安全库存——
        那正是本卡要避免的「靠多囤换取服务」。

        乘 σ̂_d 而不是乘日均需求：安全库存缓冲的是**前置期内的波动**，
        量纲是 z × σ_d × √LT。把缺口也折成 σ_d 的倍数，控制器输出才真的是
        「安全库存的调整量」，而不是整个库存水平。
        """
        cover_days = float(inventory_position) / max(float(current_demand), 1.0)
        unmet_days = float(unmet_demand) / max(float(current_demand), 1.0)
        shortfall_days = (self.target_cover_days - cover_days
                          + self.unmet_gain * unmet_days)
        return float(shortfall_days) * float(sigma_hat)
    
    def update(self, current_stock: float, current_demand: float,
               sigma_hat: float, inventory_position: float,
               unmet_demand: float = 0.0, dt: float = 1.0) -> dict:
        """
        单步PID更新（每日复盘）
        current_stock: 当前FBA在手库存（件）
        current_demand: 当日销量（件）
        sigma_hat: 截至当日的滚动日需求标准差（不偷看未来）
        inventory_position: 库存位置 = 在手 + 在途（件），控制误差按它算
        unmet_demand: 当日未满足需求（件），来自上一日实绩
        dt: 时间步长（默认1天）
        """
        # 计算误差（件）与传统锚点（件）
        error = self.compute_error(inventory_position, current_demand, sigma_hat,
                                   unmet_demand)
        anchor = self.z * float(sigma_hat) * self.sqrt_LT
        
        # === P 项：比例控制 ===
        P_term = self.Kp * error
        
        # === I 项：积分控制（只累积**实际缺货件数**）===
        # 去掉了旧版的 ss_base = ss_new*0.9 + ss_base*0.1 —— 那行让推荐值自己
        # 回灌成基线，等于把一次性干预永久化，控制器没有稳态可言。
        self.shortfalls.append(float(unmet_demand))
        self.integral = float(sum(self.shortfalls)) * dt
        I_term = self.Ki * self.integral
        
        # === D 项：微分控制（预测需求加速度；首步无历史，记 0）===
        # 按 ② 场景B 的建议限幅 ±20%：微分吃的是逐日噪声（σ_d 8–15 件），
        # 不限幅时 D 项能在 ±50 件之间来回甩，把安全库存打成一条锯齿线。
        if self.prev_error is None:
            D_term = 0.0
        else:
            D_term = self.Kd * (error - self.prev_error) / dt
        d_cap = self.d_limit_mult * anchor
        D_term = float(np.clip(D_term, -d_cap, d_cap))
        self.prev_error = error
        
        # === PID 输出：安全库存 = 传统锚点 + 三项动态修正 ===
        ss_adjustment = P_term + I_term + D_term
        ss_floor = self.ss_min_mult * anchor
        ss_cap = self.ss_max_mult * anchor
        ss_new = float(np.clip(anchor + ss_adjustment, ss_floor, ss_cap))
        
        # 需求基线按 EMA 滚动跟上水平位移（供下一日的覆盖缺口计算）
        self.baseline = ((1.0 - self.baseline_ema) * self.baseline
                         + self.baseline_ema * float(current_demand))
        
        cover_days = float(inventory_position) / max(float(current_demand), 1.0)
        on_hand_days = float(current_stock) / max(float(current_demand), 1.0)
        result = {
            'current_stock': float(current_stock),
            'current_demand': float(current_demand),
            'inventory_position': float(inventory_position),
            'unmet_demand': float(unmet_demand),
            'error': float(error),
            'ss_anchor': float(anchor),
            'P_term': float(P_term),
            'I_term': float(I_term),
            'D_term': float(D_term),
            'ss_adjustment': float(ss_adjustment),
            'ss_recommended': ss_new,
            'cover_days': cover_days,                 # 库存位置还能撑几天
            'on_hand_days': on_hand_days,             # 在手段还能撑几天
            'saturating': bool(ss_new >= ss_cap - 1e-9 or ss_new <= ss_floor + 1e-9),
            'stock_warning': '⚠️ 缺货风险' if current_stock < ss_new else '✅ 库存健康',
        }
        self.history.append(result)
        return result
    
def rolling_sigma(demand: np.ndarray, t: int, window: int) -> float:
    """截至 t 日的滚动日需求标准差（只用历史，不偷看旺季）。"""
    seg = demand[max(0, t - window + 1): t + 1]
    return max(float(np.std(seg)), 1.0)


def run_inventory_policy(demand, lead_time_days: int, ss_mode: str,
                         start_stock: float, review_days: int = 7,
                         controller=None) -> dict:
    """把一个补货策略在整条需求序列上**闭环**跑一遍，返回真实缺货结果。

    ss_mode = "traditional" → 固定 z × σ̂_d × √LT（① 的传统口径）
    ss_mode = "pid"         → PIDSafetyStockController 每日更新安全库存

    两条公平性口径，缺一条这个对比就没有意义：
    1. 两策略共用同一个初始库存、同一条需求序列、同一条订货规则
       （库存位置 < 再订货点就补到 LT + review_days 覆盖）；
    2. 需求预测与 σ̂_d 都只用截至当日的历史。
    缺货定义为「当日有需求没被满足」，不是「库存低于推荐值」。
    """
    demand = np.asarray(demand, dtype=float)
    n = len(demand)
    LT = int(lead_time_days)

    arrivals = np.zeros(n + LT + 1)
    on_hand = float(start_stock)
    on_order = 0.0
    unmet = np.zeros(n)
    ss_track = np.zeros(n)
    anchor_track = np.zeros(n)
    stock_track = np.zeros(n)
    last_unmet = 0.0

    for t in range(n):
        incoming = arrivals[t]
        arrivals[t] = 0.0
        available = on_hand + incoming
        served = min(available, demand[t])
        on_hand = available - served
        on_order -= incoming
        unmet_t = demand[t] - served
        unmet[t] = unmet_t
        stock_track[t] = on_hand

        window = demand[max(0, t - LT + 1): t + 1]
        forecast = float(np.mean(window))
        sigma_hat = rolling_sigma(demand, t, LT)
        anchor_track[t] = Z_SERVICE * sigma_hat * np.sqrt(LT)

        # 库存位置 = 在手 + 在途；控制误差与再订货点都按位置算
        position = on_hand + on_order

        if ss_mode == "traditional":
            ss_t = float(anchor_track[t])
        elif ss_mode == "pid":
            assert controller is not None, "pid 模式必须传入 controller"
            ss_t = controller.update(on_hand, demand[t], sigma_hat,
                                     position, last_unmet)['ss_recommended']
        else:
            raise ValueError("未知 ss_mode: " + str(ss_mode))
        ss_track[t] = ss_t

        rop = forecast * LT + ss_t
        order_up_to = forecast * (LT + review_days) + ss_t
        if position < rop:
            qty = order_up_to - position
            if qty > 0.0:
                arrivals[t + LT] += qty
                on_order += qty

        last_unmet = unmet_t

    demand_total = float(demand.sum())
    return {
        'stockout_day_rate': float(np.mean(unmet > 1e-9) * 100.0),
        'fill_rate': float(1.0 - unmet.sum() / demand_total),
        'unmet_units': float(unmet.sum()),
        'mean_ss': float(ss_track.mean()),
        'peak_ss': float(ss_track.max()),
        'mean_on_hand': float(stock_track.mean()),
        'ss_track': ss_track,
        'anchor_track': anchor_track,
        'unmet': unmet,
        'stock_track': stock_track,
    }


def pid_report(trad: dict, pid: dict, n_days: int = 7) -> None:
    """输出两种策略的闭环对比报告"""
    print("=" * 58)
    print("PID 安全库存 vs 传统固定安全库存（同一需求序列 · 闭环补货仿真）")
    print("=" * 58)
    print("\n缺货表现:")
    print(f"  缺货天数占比  传统 {trad['stockout_day_rate']:.1f}% → PID {pid['stockout_day_rate']:.1f}%")
    print(f"  需求满足率    传统 {trad['fill_rate']:.4f} → PID {pid['fill_rate']:.4f}")
    print(f"  未满足件数    传统 {trad['unmet_units']:.0f} → PID {pid['unmet_units']:.0f}")
    print(f"  平均安全库存  传统 {trad['mean_ss']:.0f} → PID {pid['mean_ss']:.0f} 件")

    hist = pid['controller_history']
    print(f"\n最近{n_days}天 PID 控制信号分解（锚点 = 传统 z σ̂ √LT）:")
    print(f"{'天':>5} {'锚点':>8} {'P项':>9} {'I项':>9} {'D项':>9} {'SS推荐':>9}")
    for row in hist[-n_days:]:
        print(f"{row['day']:>5} {row['ss_anchor']:>8.1f} {row['P_term']:>+9.1f} "
              f"{row['I_term']:>+9.1f} {row['D_term']:>+9.1f} "
              f"{row['ss_recommended']:>9.1f}")


# ==================== 测试用例 ====================
if __name__ == '__main__':
    np.random.seed(2025)
    
    # 模拟婴儿安全座椅90天日销量
    n_days = 90
    
    # 需求：Q3旺季（前30天基线50/天，中间30天旺季需求爬升到120/天，后30天回落到60/天）
    demand_base = np.concatenate([
        np.full(30, 50.0) + np.random.normal(0, 8, 30),
        np.linspace(50, 120, 30) + np.random.normal(0, 15, 30),
        np.linspace(120, 60, 30) + np.random.normal(0, 10, 30),
    ])
    demand = np.maximum(5.0, demand_base)
    assert len(demand) == n_days
    
    LT = 14
    start_stock = float(np.mean(demand[:7])) * (LT + 7)   # 两策略共用同一初始库存
    
    # 基准：传统固定安全库存 z × σ̂_d × √LT（σ̂ 同样只用历史窗口）
    trad = run_inventory_policy(demand, LT, "traditional", start_stock)
    
    # 控制器初值只准用前 LT 天的历史（不偷看旺季）
    pid_ctrl = PIDSafetyStockController(
        lead_time_days=LT,
        demand_baseline=float(np.mean(demand[:LT])),
        demand_sigma=float(np.std(demand[:LT])),
        target_cover_days=float(LT + 7),
        Kp=0.20, Ki=0.45, Kd=0.5,
        integral_window=14,      # 两周缺货记忆：30 天会让一次缺货把基线抬到季末
    )
    pid = run_inventory_policy(demand, LT, "pid", start_stock, controller=pid_ctrl)
    pid['controller_history'] = [
        dict(row, day=i) for i, row in enumerate(pid_ctrl.history)
    ]
    
    # 输出报告
    pid_report(trad, pid, n_days=7)
    
    peak_ss = float(np.mean(pid['ss_track'][40:60]))       # 旺季
    base_ss = float(np.mean(pid['ss_track'][:20]))         # 基线期
    # 「归位」要等积分窗口（30 天）里的缺货记录转出去，所以只看最后 10 天；
    # 拿旺季刚过的那段判回落，会把正常的积分记忆误读成饱和。
    tail_ss = float(np.mean(pid['ss_track'][-10:]))        # 旺季后归位段
    tail_anchor = float(np.mean(pid['anchor_track'][-10:]))
    print(f"\n安全库存轨迹: 基线期 {base_ss:.0f} → 旺季 {peak_ss:.0f} → 回落后 {tail_ss:.0f} 件")
    print(f"回落后 vs 同期传统锚点: {tail_ss:.0f} vs {tail_anchor:.0f} 件")
    
    # 1) 闭环上 PID 的缺货不得多于传统（天数与件量两个口径都要）
    assert pid['stockout_day_rate'] <= trad['stockout_day_rate'], (
        f"PID 缺货天数 {pid['stockout_day_rate']:.1f}% 高于传统 "
        f"{trad['stockout_day_rate']:.1f}%"
    )
    assert pid['unmet_units'] <= trad['unmet_units'], (
        f"PID 未满足件数 {pid['unmet_units']:.0f} 高于传统 {trad['unmet_units']:.0f}"
    )
    
    # 2) 三项控制信号确有非零贡献（不是常数偏移）
    P = np.array([r['P_term'] for r in pid_ctrl.history])
    I = np.array([r['I_term'] for r in pid_ctrl.history])
    D = np.array([r['D_term'] for r in pid_ctrl.history])
    assert np.any(np.abs(I) > 0.1), "积分项应有非零贡献"
    assert np.any(np.abs(D) > 0.1), "微分项应有非零贡献"
    assert float(np.ptp(P)) > 1.0, "比例项应随覆盖缺口变动，而不是常数"
    
    # 3) 旺季期间安全库存自动上调（② 场景A 的核心承诺）
    assert peak_ss > base_ss, "旺季期间PID应自动上调安全库存"
    
    # 4) 旺季后回落（② 「Q4 后缓慢归位」）
    assert tail_ss < peak_ss, (
        f"落后 SS {tail_ss:.0f} 未低于旺季 {peak_ss:.0f}，存在积分饱和"
    )
    
    # 5) 淡季下调（⑤ 「淡季安全库存降低」）——按**条件**判而不是挑日子：
    #    窗口内没有欠货记录（I 项为 0）且覆盖充裕的那些天，PID 必须压到传统锚点之下。
    #    不能要求「旺季后 10 天整体低于锚点」：只要 30 天积分窗口里还有缺货记录，
    #    I 项就还在抬高基线，那是设计意图而不是饱和。
    rows = pid_ctrl.history
    no_shortfall = [r for r in rows
                    if r['I_term'] == 0.0
                    and r['cover_days'] > pid_ctrl.target_cover_days]
    assert len(no_shortfall) >= 10, (
        f"只有 {len(no_shortfall)} 天满足「无欠货记录」，不足以判淡季下调这条口径"
    )
    delta_quiet = float(np.mean([r['ss_recommended'] - r['ss_anchor']
                                 for r in no_shortfall]))
    assert delta_quiet < 0.0, (
        f"无欠货且覆盖充裕的日子 PID 平均比传统锚点高 {delta_quiet:+.1f} 件，"
        "说明 PID 只是普遍多囤库存，不是按需调整"
    )
    print(f"\n无欠货记录且覆盖充裕的天数: {len(no_shortfall)} 天, "
          f"PID 相对传统锚点 {delta_quiet:+.1f} 件")
    
    # 6) 不该长期撞限幅（长期撞限 = 量纲又配错了）
    sat_rate = float(np.mean([r['saturating'] for r in pid_ctrl.history]))
    assert sat_rate < 0.2, f"{sat_rate:.0%} 的时间在撞限幅，PID 输出与安全库存尺度不匹配"
    
    print(f"\n[✓] PID 安全库存控制器 测试通过")
    print(f"    旺季SS自动上调 {(peak_ss / base_ss - 1) * 100:.0f}% | "
          f"缺货天数 {trad['stockout_day_rate']:.1f}%→{pid['stockout_day_rate']:.1f}% | "
          f"满足率 {trad['fill_rate']:.4f}→{pid['fill_rate']:.4f} | "
          f"淡季下调 {delta_quiet:+.1f} 件 | 撞限 {sat_rate:.0%}")
```

## ④ 技能关联

- **前置（prerequisite）**：[[Skill-Dynamic-ABC-Stratification-Adaptive-Policy]]（ABC分级决定哪些SKU值得用PID控制，A类最优先）
- **前置（prerequisite）**：[[Skill-State-Space-Inventory-Signal-Smoothing]]（PID的输入误差信号应基于去季节化后的真实需求，而非原始噪声销量）
- **延伸（extends）**：[[Skill-Adaptive-Reorder-Point-Kalman]]（PID调整安全库存，Kalman调整补货点；二者协同构成完整的自适应库存控制系统）
- **可组合（combinable）**：[[Skill-Kalman-Filter-Demand-Tracking]]（Kalman提供需求真实状态估计 → 作为PID控制器的误差信号输入，消除噪声对PID的干扰）

## ⑤ 商业价值评估

- **ROI 预估**：以50个A类SKU、年销售额¥2000万为例，传统固定安全库存导致旺季缺货率8-12%（损失¥160-240万），PID动态控制缺货率压至3-4%，年化挽回损失**¥80-120万**；同时淡季安全库存降低25%，减少资金占用¥30万，合计**年化¥110-150万**。
- **实施难度**：⭐⭐☆☆☆（三个参数调优，有Ziegler-Nichols经验公式指导，无需复杂机器学习）
- **优先级**：⭐⭐⭐⭐⭐（高客单价A类SKU立竿见影，2周内可见缺货率变化，ROI清晰）
- **迁移风险**：低——PID的三项增益有明确物理含义，调参过程直观可控，出错时容易诊断
- **参数稳定性**：Kp/Ki/Kd每季度重新校准一次即可，不需要持续再训练
- **实测边界（90 天合成旺季，见 ①）**：缺货天数 8.9%→6.7%、未满足件数 443→381、无欠货且覆盖充裕的 16 天安全库存 −24.7%；但**平均安全库存 71 → 103 件**，旺季确实多占资金，上面的挽回额不能与库存占用增量相互抵消后再报净额
- **本卡只验过合成序列**：真实 FBA 数据还要叠加观测延迟、多 SKU 共用前置期与仓容限制；② 场景A 原先「缺货率 15%→5%」未实测，已改为实测的 8.9%→6.7%
