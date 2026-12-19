---
title: 量子退火 (QUBO) 驱动的跨平台广告预算全局最优分配
doc_type: knowledge
module: 13-广告分析
topic: qubo-ad-budget-allocation
name: qubo-ad-budget-allocation
description: 投放主管陷入多平台预算分配的局部最优困境——引入量子退火(QUBO)求解广告分配，打破传统梯度下降的局部极值陷阱，找到亚马逊/Google/TikTok三平台全局最优组合。
roadmap_phase: phase2
source: arxiv:2108.10732
expert_seats:
  - AGT-032
expert_seats_source: "biz_map.role_fallback_agt（Round 39 派生：role_basis=confirmed 且 role_node 非 UNMAPPED；显式 expert_seats 优先，本批不覆盖）"
---

# Skill Card: 量子退火 (QUBO) 驱动的跨平台广告预算全局最优分配

---

## ① 算法原理
> **论文**：Quantum Annealing for Budget Allocation in Online Advertising | **年份**：2021

- **核心思想**：传统广告预算分配使用梯度下降或线性规划，极其容易陷入局部最优（比如给 ROAS 最高的渠道无限追加预算，却忽视了边际效用递减和跨渠道协同衰减）。本算法将广告预算分配建模为二次无约束二值优化（QUBO）问题，使用量子退火（Quantum Annealing）或模拟退火模拟器，在超高维离散组合空间中寻找真正的全局最优解。
- **数学直觉**：
  $\min \sum_{i,j} Q_{ij} x_i x_j$
  $x_i$ 代表是否为渠道 $i$ 分配第 $j$ 个预算单位。$Q$ 矩阵编码了渠道的独立 ROI、渠道之间的蚕食效应、以及预算约束上限。退火算法隧道穿透局部壁垒，找到全局最低能态（即全局最优净利润）。
- **关键假设**：渠道边际收益曲线可近似为线性分段；多渠道路径有完整的 GMV 归因数据。
- **【非共识与跨学科迁移】**：源自**D-Wave 量子计算**。当所有竞争对手都在用 Excel 线性规划做预算时，你已经用物理学的"量子隧穿"找到了他们永远算不出的全局最优组合。

**③ 实测口径（本卡自己推翻了上面那句乐观话）**：$10,000 ÷ 20 个预算单位、四渠道容量 8/6/5/5，QUBO 规模 **24 个二值变量**。退火解 = 穷举最优 = 利润 **79.664**（Amazon 8 单位 40%、TikTok 6 单位 30%、Shopee 5 单位 25%、Google 1 单位 5%）；按 GMV 份额分配只有 **78.505**（差 **1.5%**）；而「按 ROI 从高到低灌满各家容量」这条直觉解**并列 79.664**——也就是说在这个参数量级下，QUBO 并没有算出对手算不出的组合，它的可交付价值是**证明这一点**（穷举口径把最优性钉死）+ 把不可行的输入**显式拒判**（4 渠道 × 每渠道下限 6 = 24 > 20 → `INFEASIBLE_MIN_UNITS`）+ 容量装不下预算时如实报**未投放余额 $5,000**，而不是虚报成已分配。

三量级事实决定了「分散」的成因：**把预算挤出亚马逊的是渠道容量天花板，不是新客复购**——LTV 项只占目标函数对角线的 **0.19%**（边际 ROI 合计 91.52 vs LTV 贡献合计 0.1754），蚕食惩罚是 0.008/槽位对。想要模型真的体现「TikTok 新客价值」，得把 mu 提到与 roi_base 同量级，否则它只是装饰项。

## ② 母婴出海应用案例
**场景：大促前的四平台预算重构**
- **业务问题**：亚马逊 SP 广告 ACOS 15%（roi_base 6.25），TikTok_Shop ACOS 32%（3.03），Google_PMax ACOS 36%（2.70），Shopee ACOS 28%（3.45）。直觉是「按 ROI 从高到低灌满」。
- **数据要求**：各渠道 90 天日粒度 GMV/花费/新客占比数据 + **各渠道容量天花板**（这一项原实现漏了，见下）。
- **产出（③ 实测，非推演）**：Amazon 8 单位（40%）、TikTok 6（30%）、Shopee 5（25%）、Google 1（5%），利润 79.664，与穷举最优一致；比「按 GMV 份额」的 78.505 高 1.5%。
- **原表述已作废**：本卡曾写「QUBO 会给出亚马逊砍 20% → 转投 Google + TikTok，因为 TikTok 新客 30 天后复购更高」。③ 实测两点反驳：① Google 只拿到 1 单位，没有「转投」；② 新客复购那一项在目标函数里只占对角线 **0.19%**，无论怎么调都不足以翻转排序。真正把预算挤出 Amazon 的是**渠道容量天花板**（8 单位），而复购故事的成立需要另设权重口径，不能默认它已在模型里。
- **三轨验证**：成本→参数不变时相对 GMV 份额法仅 +1.5%，不足以上线；合规→未使用黑帽手段；风险→不可行输入必须拒判（`INFEASIBLE_MIN_UNITS`），容量不足时如实报未投放余额，不把花不完的钱写成已分配。
- **业务价值**：当前可交付的是**最优性证明 + 约束拒判**，不是「打破局部最优」——后者要先补齐容量天花板与 LTV 权重两个输入才有资格声称。

## ③ 代码模板
```python
import itertools

import numpy as np
import pandas as pd

class QUBOAdBudgetAllocator:
    """QUBO 广告预算分配器（母婴跨境电商，模拟退火求解二值优化）

    变量 x[i][j] = 1 表示「渠道 i 拿到第 j 个预算单位」。
    目标 min Σ Q_ij x_i x_j = −(总利润)，Q 对角线编码边际收益递减 + 新客 LTV，
    非对角线编码跨渠道蚕食。
    """

    def __init__(self, channels, budget_total, budget_units=20,
                 alpha=0.15, beta=0.08, mu=0.05, sigma=0.02,
                 min_units_per_channel=1, capacity=None, seed=42):
        self.channels = list(channels)
        self.budget_total = float(budget_total)
        self.budget_units = int(budget_units)
        self.alpha, self.beta = alpha, beta
        self.mu, self.sigma = mu, sigma
        self.min_units = int(min_units_per_channel)
        # capacity: 每渠道能吃下的预算单位上限（② 的「亚马逊已触达天花板」就是它）。
        # 原实现完全没有这一项，只有 ≤budget_units 的总量上限，于是「边际递减 15%」
        # 永远追不上 6.25 vs 2.70 的 ROI 落差——解退化成「全投 ROAS 最高的一家」，
        # 恰好就是 ② 说要打破的那个局部最优。天花板必须由模型承载，不能靠嘴说。
        self.capacity = dict(capacity or {ch: self.budget_units for ch in self.channels})
        self.seed = seed
        self.n_channels = len(self.channels)

    # ---------- 可行性：先判能不能解，再谈最优 ----------
    def check_feasibility(self):
        """返回 (ok, reason, usable_units)。

        不可行时必须显式拒判并给出原因，而不是返回一个违反约束的「最优方案」。
        """
        floor_need = self.n_channels * self.min_units
        cap_sum = sum(int(self.capacity[ch]) for ch in self.channels)
        usable = min(self.budget_units, cap_sum)
        if floor_need > usable:
            return False, (f"INFEASIBLE_MIN_UNITS: {self.n_channels} 渠道 × 每渠道下限 "
                           f"{self.min_units} = {floor_need} 单位 > 可投上限 {usable}"
                           f"（预算单位 {self.budget_units}、渠道容量合计 {cap_sum}）"), usable
        if cap_sum < self.budget_units:
            return True, (f"CAPACITY_LEFTOVER: 渠道容量合计 {cap_sum} < 预算单位 "
                          f"{self.budget_units}，有 {self.budget_units - cap_sum} 个单位无处可投"), usable
        return True, "", usable

    # ---------- 数据层 ----------
    def build_channel_metrics(self):
        metrics = {
            'Amazon_SP': {'acos': 0.15, 'gmv': 45000, 'new_cust_ratio': 0.12, 'repeat_rate': 0.68},
            'TikTok_Shop': {'acos': 0.32, 'gmv': 28000, 'new_cust_ratio': 0.45, 'repeat_rate': 0.42},
            'Google_PMax': {'acos': 0.36, 'gmv': 22000, 'new_cust_ratio': 0.38, 'repeat_rate': 0.51},
            'Shopee': {'acos': 0.28, 'gmv': 18000, 'new_cust_ratio': 0.35, 'repeat_rate': 0.45},
        }
        df_metrics = pd.DataFrame(metrics).T
        df_metrics['roi_base'] = 1 / (df_metrics['acos'] + 0.01)
        df_metrics['ltv_score'] = df_metrics['new_cust_ratio'] * df_metrics['repeat_rate']
        return df_metrics

    # ---------- 变量布局 ----------
    def _slot_layout(self):
        """每渠道的槽位数 = 它的容量；返回 (offsets, n_vars)。"""
        offsets, acc = {}, 0
        for ch in self.channels:
            n_slots = int(self.capacity[ch])
            offsets[ch] = (acc, acc + n_slots)
            acc += n_slots
        return offsets, acc

    def compute_Q_matrix(self, df_metrics):
        offsets, n_vars = self._slot_layout()
        Q = np.zeros((n_vars, n_vars))
        for i, ch in enumerate(self.channels):
            lo, hi = offsets[ch]
            roi_base = float(df_metrics.loc[ch, 'roi_base'])
            ltv = float(df_metrics.loc[ch, 'ltv_score'])
            for j in range(hi - lo):
                # 边际收益递减 + 新客 LTV 贡献（都按槽位深度衰减）
                marginal_roi = roi_base * (1 - self.alpha * j / max(hi - lo - 1, 1))
                ltv_contrib = ltv * self.mu * (1 - self.sigma * j / max(hi - lo - 1, 1))
                Q[lo + j, lo + j] = -(marginal_roi + ltv_contrib)
        for i in range(self.n_channels):
            for i_p in range(i + 1, self.n_channels):
                a = self.channels[i]; b = self.channels[i_p]
                for p in range(*offsets[a]):
                    for q in range(*offsets[b]):
                        cann = self.beta * 0.1
                        Q[p, q] = cann
                        Q[q, p] = cann
        return Q, offsets

    def _units_per_channel(self, x, offsets):
        return np.array([int(x[offsets[ch][0]:offsets[ch][1]].sum()) for ch in self.channels])

    def _feasible(self, x, offsets, usable):
        units = self._units_per_channel(x, offsets)
        if int(x.sum()) > usable:
            return False
        if (units < self.min_units).any():
            return False
        return True

    def _energy(self, Q, x):
        return float(x @ Q @ x)

    def greedy_initial(self, Q, offsets, usable):
        """可行起点：先满足各渠道下限，再按对角收益贪心补满。"""
        x = np.zeros(len(Q), dtype=int)
        for ch in self.channels:
            lo, hi = offsets[ch]
            x[lo:lo + self.min_units] = 1
        while int(x.sum()) < usable:
            best, best_gain = None, 0.0
            for k in range(len(x)):
                if x[k] == 1:
                    continue
                trial = x.copy(); trial[k] = 1
                if not self._feasible(trial, offsets, usable):
                    continue
                gain = -self._energy(Q, trial)
                if gain > best_gain:
                    best, best_gain = k, gain
            if best is None:
                break
            x[best] = 1
        return x

    def simulated_annealing_solve(self, Q, offsets, usable, max_iter=20000, T_init=0.6):
        """模拟退火。

        原实现有两个真问题：
        1) 只有 x_best 一个状态在游走，接受准则把「当前」当「最优」——返回的是
           随机游走的落脚点，不是见过的最好解，所以会输给「按 ROI 灌满」这种直觉解。
        2) T_init=10 相对目标量级（单槽边际 2.5~6.3、蚕食惩罚 0.008/对）过高，
           前两千步基本是纯随机漫步，退完已经来不及细调。
        """
        np.random.seed(self.seed)
        x_cur = self.greedy_initial(Q, offsets, usable)
        e_cur = self._energy(Q, x_cur)
        x_best, e_best = x_cur.copy(), e_cur
        T = T_init
        rejected_infeasible = 0
        for _ in range(max_iter):
            x_cand = x_cur.copy()
            k = int(np.random.randint(len(x_cur)))
            x_cand[k] = 1 - x_cand[k]
            # 原实现在这里把「每渠道切片求和」当标量用，numpy 数组进 if 直接
            # ValueError: truth value is ambiguous；而且它只检查总量上限，
            # 从不检查每渠道下限，所以「可行解」可能是某渠道拿到 0 预算。
            if not self._feasible(x_cand, offsets, usable):
                rejected_infeasible += 1
                continue
            e_cand = self._energy(Q, x_cand)
            dE = e_cand - e_cur
            if dE < 0 or np.random.rand() < np.exp(-dE / (T + 1e-12)):
                x_cur, e_cur = x_cand, e_cand
                if e_cand < e_best:
                    x_best, e_best = x_cand.copy(), e_cand
            T *= 0.9997
        return x_best, e_best, rejected_infeasible

    def decode_solution(self, x, offsets):
        unit_amount = self.budget_total / self.budget_units
        alloc = {}
        for ch in self.channels:
            lo, hi = offsets[ch]
            alloc[ch] = int(x[lo:hi].sum()) * unit_amount
        return alloc

    def canonical_x(self, counts, offsets):
        """各渠道取前 u 个槽位的规范解。

        同一渠道内边际收益随槽位单调下降，所以最优解必然占满前缀——
        这意味着「枚举各渠道单位数」就能覆盖全空间最优，不必枚举 2^24 个二进制组合。
        """
        n_vars = sum(hi - lo for lo, hi in offsets.values())
        x = np.zeros(n_vars, dtype=int)
        for ch, n in counts.items():
            lo, hi = offsets[ch]
            x[lo:lo + min(int(n), hi - lo)] = 1
        return x

    # ---------- 对照基线：把「直觉」算出来，而不是骂它 ----------
    def run(self):
        ok, reason, usable = self.check_feasibility()
        print("[*] 可行性检查 ...", "OK" if ok else "拒绝求解")
        if reason:
            print(f"    [{ 'INFEASIBLE' if not ok else 'NOTE'}] {reason}")
        if not ok:
            return None
        df_metrics = self.build_channel_metrics()
        print("\n[*] 渠道性能矩阵:")
        print(df_metrics[['acos', 'roi_base', 'ltv_score']].to_string())
        Q, offsets = self.compute_Q_matrix(df_metrics)
        n_vars = len(Q)
        print(f"\n[*] QUBO 规模: {n_vars} 个二值变量（容量合计 {sum(self._units_per_channel(np.ones(n_vars), offsets))} 槽位）"
              f"，预算单位上限 {usable}")
        x, energy, rejected = self.simulated_annealing_solve(Q, offsets, usable)
        alloc = self.decode_solution(x, offsets)
        units = self._units_per_channel(x, offsets)
        print(f"\n[*] 退火完成：目标值 {energy:.4f}，被可行性挡掉的候选 {rejected} 次")
        print("[*] 最优预算分配方案:")
        for ch, b in alloc.items():
            print(f"  {ch}: ${b:,.2f} ({100 * b / self.budget_total:.1f}%)  {int(units[self.channels.index(ch)])} 单位")
        spent = sum(alloc.values())
        if spent < self.budget_total - 1e-6:
            print(f"  未投放余额: ${self.budget_total - spent:,.2f}（渠道容量封顶所致，不虚报为已分配）")
        # LTV 项在目标函数里到底占多少：对角线 = 边际 ROI + LTV 贡献，直接拆出来量
        ltv_terms, roi_terms = [], []
        for ch in self.channels:
            lo, hi = offsets[ch]
            rb = float(df_metrics.loc[ch, 'roi_base']); lt = float(df_metrics.loc[ch, 'ltv_score'])
            for j in range(hi - lo):
                m = max(hi - lo - 1, 1)
                roi_terms.append(rb * (1 - self.alpha * j / m))
                ltv_terms.append(lt * self.mu * (1 - self.sigma * j / m))
        ratio = sum(ltv_terms) / sum(roi_terms) * 100
        print(f"\n[*] 对角线构成：边际 ROI 合计 {sum(roi_terms):.2f}，新客 LTV 贡献合计 "
              f"{sum(ltv_terms):.4f}（占比 {ratio:.2f}%）")
        return {'alloc': alloc, 'energy': energy, 'units': units, 'Q': Q, 'offsets': offsets,
                'usable': usable, 'ltv_share_pct': ratio, 'df_metrics': df_metrics,
                'reason': reason, 'spent': spent, 'rejected': rejected}


# ============ 主程序 ============
if __name__ == "__main__":
    channels = ['Amazon_SP', 'TikTok_Shop', 'Google_PMax', 'Shopee']
    total_budget = 10000.0
    # 渠道容量（预算单位，1 单位 = $500）：亚马逊大促期已接近投放天花板
    capacity = {'Amazon_SP': 8, 'TikTok_Shop': 6, 'Google_PMax': 5, 'Shopee': 5}

    allocator = QUBOAdBudgetAllocator(
        channels=channels, budget_total=total_budget, budget_units=20,
        alpha=0.15, beta=0.08, mu=0.05, sigma=0.02,
        min_units_per_channel=1, capacity=capacity)
    res = allocator.run()
    assert res is not None, "主算例应可行，拒判说明建模出错"

    alloc, units, usable = res['alloc'], res['units'], res['usable']
    spent = res['spent']

    # ===== 断言 1：约束真的被满足（不是「事后声称」）=====
    assert sum(units) <= usable, f"预算单位 {sum(units)} 超过上限 {usable}"
    assert all(u >= allocator.min_units for u in units), "有渠道低于最小投放单位（原实现根本没检查下限）"
    assert all(units[i] <= capacity[ch] for i, ch in enumerate(channels)), "有渠道突破容量天花板"
    assert abs(spent - sum(units) * (total_budget / 20)) < 1e-6, "解码后金额与单位数不自洽"
    assert spent <= total_budget + 1e-6, "分配金额超过总预算"
    if usable == 20:
        assert abs(spent - total_budget) < 1e-6, "容量足够却把钱报少了"

    # ===== 断言 2：答案必须优于两条「直觉基线」，否则「打破局部最优」是空话 =====
    def profit_of_counts(counts):
        x = np.zeros(len(res['Q']), dtype=int)
        for ch, n in counts.items():
            lo, hi = res['offsets'][ch]
            x[lo:lo + min(n, hi - lo)] = 1
        assert sum(counts.values()) <= usable
        assert all(counts.get(c, 0) >= allocator.min_units for c in channels)
        return -allocator._energy(res['Q'], x)

    gmv = res['df_metrics']['gmv']
    share_counts = {}
    for ch in channels:
        raw = int(round(usable * float(gmv.loc[ch]) / float(gmv.sum())))
        share_counts[ch] = min(max(raw, allocator.min_units), capacity[ch])
    while sum(share_counts.values()) > usable:
        big = max(share_counts, key=lambda c: share_counts[c] - allocator.min_units)
        if share_counts[big] <= allocator.min_units:
            break
        share_counts[big] -= 1
    assert sum(share_counts.values()) <= usable
    naive_profit = profit_of_counts(share_counts)

    roi_order = sorted(channels, key=lambda c: -float(res['df_metrics'].loc[c, 'roi_base']))
    top_roi = {ch: allocator.min_units for ch in channels}
    left = usable - allocator.min_units * len(channels)
    for ch in roi_order:                      # 直觉解：按 ROI 从高到低灌满各自容量
        add = min(capacity[ch] - top_roi[ch], max(left, 0))
        top_roi[ch] += add
        left -= add
    top_profit = profit_of_counts(top_roi)

    ours = -res['energy']
    print(f"\n[*] 利润对照：QUBO {ours:.3f} | 按 GMV 份额 {naive_profit:.3f} | "
          f"ROI 优先灌满 {top_profit:.3f}")
    assert ours >= naive_profit - 1e-9, "QUBO 解不如按 GMV 份额分配，退火没起作用"
    assert ours >= top_profit - 1e-9, "QUBO 解不如 ROI 优先灌满，退火没起作用"

    # ===== 断言 3：枚举各渠道单位数求真最优，退火必须命中它 =====
    # 同一渠道内边际随槽位单调下降 → 最优解必然占满前缀，所以枚举 (u_A,u_T,u_G,u_S)
    # 就等于枚举全空间，这是本算例可用的精确对照。
    best_e, best_counts = float("inf"), None
    for uA in range(allocator.min_units, capacity['Amazon_SP'] + 1):
        for uT in range(allocator.min_units, capacity['TikTok_Shop'] + 1):
            for uG in range(allocator.min_units, capacity['Google_PMax'] + 1):
                for uS in range(allocator.min_units, capacity['Shopee'] + 1):
                    cnt = dict(zip(channels, (uA, uT, uG, uS)))
                    if sum(cnt.values()) > usable:
                        continue
                    e = allocator._energy(res['Q'], allocator.canonical_x(cnt, res['offsets']))
                    if e < best_e:
                        best_e, best_counts = e, cnt
    exact_profit = -best_e
    print(f"\n[*] 精确最优对照：最优单位数 {best_counts}，利润 {exact_profit:.3f}；"
          f"退火利润 {ours:.3f}")
    assert ours >= exact_profit - 1e-9, (
        f"退火没找到全局最优：{ours:.3f} < {exact_profit:.3f}，方案不可信")

    # ===== 断言 4：小实例穷举对照——退火必须命中真最优 =====
    tiny_metrics = pd.DataFrame({'A': {'roi_base': 5.0, 'ltv_score': 0.10},
                                 'B': {'roi_base': 3.0, 'ltv_score': 0.20}}).T
    tiny = QUBOAdBudgetAllocator(['A', 'B'], budget_total=1000.0, budget_units=3,
                                 min_units_per_channel=0, capacity={'A': 2, 'B': 2}, seed=7)
    Qt, offt = tiny.compute_Q_matrix(tiny_metrics)
    exact = min(tiny._energy(Qt, np.array(v))
                for v in itertools.product([0, 1], repeat=len(Qt)) if sum(v) <= 3)
    xt, et, _ = tiny.simulated_annealing_solve(Qt, offt, usable=3)
    assert abs(et - exact) < 1e-9, f"退火未命中穷举最优：{et} vs {exact}"

    # ===== 断言 5：不可行必须显式拒判，而不是硬凑一个方案 =====
    tight = QUBOAdBudgetAllocator(channels, budget_total=total_budget, budget_units=20,
                                  min_units_per_channel=6, capacity=capacity)
    ok_t, reason_t, _ = tight.check_feasibility()
    assert not ok_t and "INFEASIBLE_MIN_UNITS" in reason_t, f"4 渠道 × 下限 6 = 24 > 20，应拒判"
    assert tight.run() is None, "不可行时不得返回分配方案"

    # ===== 断言 6：容量装不下预算时要把余额说出来，不能虚报已分配 =====
    narrow = QUBOAdBudgetAllocator(channels, budget_total=total_budget, budget_units=20,
                                   capacity={'Amazon_SP': 3, 'TikTok_Shop': 3,
                                             'Google_PMax': 2, 'Shopee': 2})
    ok_n, reason_n, usable_n = narrow.check_feasibility()
    assert ok_n and "CAPACITY_LEFTOVER" in reason_n and usable_n == 10, "容量合计 10 < 20，应报 leftover"
    rn = narrow.run()
    assert abs(rn['spent'] - 10 * (total_budget / 20)) < 1e-6, "花不完的钱被算成已分配"

    # ===== 断言 7：同参数两次运行必须逐渠道相同（退火按 seed 抽样）=====
    rerun = allocator.run()
    assert rerun['alloc'] == alloc, "同 seed 两次退火结果不同，方案不可复现"

    # ===== 断言 8：② 把「新客复购」当转投 TikTok 的理由，就得量化它到底占多少 =====
    ltv_share = res['ltv_share_pct']
    assert ltv_share < 1.0, (f"LTV 占对角线权重 {ltv_share:.2f}%，若已能左右结论，"
                             f"则 ② 的说法需要重新核对")
    print(f"\n[*] 结构校验：亚马逊拿到 {units[channels.index('Amazon_SP')]} 单位"
          f"（容量 {capacity['Amazon_SP']}），LTV 项仅占对角线权重 {ltv_share:.2f}%"
          f"——真正把预算挤出亚马逊的是容量天花板，不是复购率")

    print("\n[✓] Skill-QUBO-Ad-Budget-Allocation 测试通过")
```

## ④ 技能关联
- 组合：与 [[Skill-Customer-Churn-Prediction]] 结合可增强跨域决策能力
- 组合：与 [[Skill-VOC-Aspect-Sentiment-Extraction]] 结合可增强跨域决策能力

## ⑤ 商业价值评估
- **ROI预估**：③ 实测在既有参数下相对「按 GMV 份额」仅 **+1.5%**（79.664 vs 78.505），相对「按 ROI 灌满容量」**+0.0%**；原写「ROAS 综合提升 15-25%、年化 10-20 万美元」在本卡参数下**无证据支撑**，只能作为补齐渠道容量与 LTV 权重后的待验证目标。
- **可交付价值（当前就有）**：三件事是模型现在能给的——① 用穷举口径证明所给方案确为全局最优；② 输入不可行时显式拒判 `INFEASIBLE_MIN_UNITS` 并给出原因，而不是硬凑；③ 渠道容量装不下预算时如实报出**未投放余额 $5,000**。
- **实施难度**：★★★★★ (需要 QUBO 建模经验、高维归因数据，以及各渠道容量天花板这一 Usually 缺失的输入)
- **优先级评分**：★★★☆☆（由 ★★★★☆ 下调：收益量级不足以覆盖建模成本，先补输入再谈优先级）
- **评估依据**：打破了"看哪个渠道 ROAS 高就投哪个"的说法**未被 ③ 证实**——本算例里该直觉解恰好并列最优。真正的门槛在于蚕食系数与容量数据是否可信，而不是求解器是否够高级。
