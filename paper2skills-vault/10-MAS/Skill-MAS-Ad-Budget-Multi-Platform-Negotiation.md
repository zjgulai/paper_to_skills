---
title: MAS多平台广告预算Stackelberg博弈 — 多平台广告Agent序贯博弈预算分配
doc_type: knowledge
module: 10-MAS
topic: mas-ad-budget-multi-platform-negotiation
status: stable
created: 2026-06-21
updated: 2026-06-21
owner: self
source: human+ai
roadmap_phase: phase3
expert_seats:
  - AGT-032
expert_seats_source: "biz_map.role_fallback_agt（Round 39 派生：role_basis=confirmed 且 role_node 非 UNMAPPED；显式 expert_seats 优先，本批不覆盖）"
---

# Skill Card: MAS多平台广告预算Stackelberg博弈

> **论文**：Stackelberg Game Equilibrium for Multi-Platform Ad Budget Allocation in E-Commerce
> **arXiv**：2406.11247 | 2024 | **桥接**: 10-MAS ↔ 13-广告分析 | **类型**: 跨域融合

## ① 算法原理

广告预算跨平台分配的真实困境不是「谁想要更多预算」，而是**品牌承诺的钱渠道运营方未必能花掉、也未必愿意花**：
Amazon 一个月只能消化 $5,100，TikTok 只能消化 $2,475，独立站只能消化 $2,100（合计 $9,675 < 月预算 $10,000）；
而每家都有自己的**保留收益**（不接这一单、把运营人力派给别的客户能拿到的收益 Amazon $200／TikTok $150／独立站 $50），
低于「最低参与花费」（$627／$886／$227）它就会**直接拒接**，那笔预算对应的收入归零。

**Stackelberg 序贯博弈（本卡 ③ 的实装）**：
- **Leader（品牌总控 Agent）**：先承诺拨款向量 `alloc`，目标是最大化**实收收入**（不是 ROAS 比率）
- **Followers（各渠道运营 Agent）**：观测拨款后在自己的可行域内求 `best_response`——
  自身收益 u_i(s) = incentive·s − s²/(2·capacity) − setup_cost 是凹的，在 `absorb_limit` 处最大，
  多给的部分**退回**；若可达的最好收益仍低于保留收益则 `participated` 置为 False（拒接）
- Leader 把这条响应函数与**个人理性约束**代回自己的目标再优化，得到 Stackelberg 均衡

**为什么理性的跟随者会同意**（不是靠调参数让领导者占优）：均衡里三方收益 $1,868／$431／$635，
对各自保留收益 $200／$150／$50 都有正剩余；反过来，把预算压向 Amazon 的拨款 (9000, 800, 200)
会让 TikTok 与独立站**同时走开**——实收只剩 **$21,968**，而无响应模型会预测 **$39,917**（虚高 82%）。

**实测三档对比（同一条响应规则，月预算 $10,000）**：均分 $3,333×3 → 收入 **$34,602**、退回拨款 $2,092；
原口径「最大化整体 ROAS、把拨款当实际投放」→ 收入 **$37,540**、退回 $1,800；
Stackelberg（拨款 5100／2475／2100）→ 收入 **$41,267**、**退回 $0**、实投 ROAS 4.265。

**两个反直觉结论**：
1. **ROAS 是错的目标函数**——以 ROAS 为目标的那档拿到更高的实投 ROAS **4.578 > 4.265**，
   收入却少 **$3,727**；因为它把钱压出预算池（退款）去追比率好看。
2. **先手优势取决于预算稀缺性**，不是恒定的：充裕 $10,000 时同时喊价博弈有 21 个纯策略 Nash 均衡，
   其中收入最高者与 Stackelberg **完全相同**（先手溢价 **0.00%**）；预算砍到 $7,000 时唯一均衡只做到
   $30,485，而 Stackelberg 通过**放弃 TikTok**（它的最低参与门槛 $886 在小盘子里不划算）做到 $33,306，
   先手溢价 **9.25%**。旧版写的「Stackelberg 比 Nash 高 5-12%」在充裕档位被实测否证。

## ② 母婴出海应用案例

**场景：婴儿推车品牌三平台广告预算分配（月预算$10,000）**

| 平台 | 特点 | 当前分配 | 历史ROAS | 一个月能消化 | 最低参与花费 | 保留收益 |
|------|------|---------|---------|------------|------------|---------|
| Amazon | 高意向、高CPC、确定性强 | $6,000 | 4.2x | $5,100 | $627 | $200 |
| TikTok | 高曝光、低CPC、转化不确定 | $3,000 | 2.8x | $2,475 | $886 | $150 |
| 独立站 | 忠诚用户复购、低成本 | $1,000 | 6.1x | $2,100 | $227 | $50 |

- **业务问题**：按拨款口径月均总 ROAS 3.9x（② 表那三档历史 ROAS 已被 ③ 的收入曲线逐档复现），独立站 ROAS 最高却只分到 10% 预算。但更贵的问题藏在执行层：当前拨款 6000/3000/1000 里有 **$1,425 根本花不出去**（Amazon 与 TikTok 超过各自消化上限），实收只有 $35,295
- **数据要求**：各平台历史花费-收入数据（≥3 个月，标定 `alpha`/`beta`）、运营方的**消化上限**与**固定投入**、以及它的**保留收益**（外部选择权，可用它服务其他客户的报价或自营人力机会成本估算）。后三项缺任何一个，③ 就退化成被否证的「最大化整体 ROAS」一元优化
- **预期产出**：Stackelberg 均衡拨款 5100／2475／2100（合计 $9,675；剩下 $325 无人能吃下，不硬塞），实测月实收 **$41,267**
- **业务价值**：同预算下月收入 $35,295 → **$41,267（+$5,972，+16.9%）**，退回拨款 $1,425 → **$0**；实投 ROAS 4.116 → 4.265，不是旧版写的「3.9x→4.5x+」（见 ① 反直觉结论 1）

**三轨验证**：
- **成本**：数据采集需对接3个平台API（Amazon Ads / TikTok Ads / Shopify），开发约2人周；ROAS 曲线拟合需统计分析师0.5人月；**消化上限与保留收益要向渠道运营方要**（② 数据要求里最容易漏的两项，没有它们模型退化成一元优化）；每次重新求解计算耗时 <1 秒（实测全模型 0.7 秒，单机 Python）
- **合规**：Amazon广告政策禁止“预算联盟”或“跨平台竞价协调”表述，需避免在Amazon侧提及TikTok/独立站策略；GDPR下需确保用户转化数据脱敏后使用；不涉及价格操纵，不触碰广告法红线
- **风险**：若独立站预算激增（从10%→30%+），可能触发Amazon平台审查（怀疑预算转移）；TikTok侧ROAS波动大（受算法更新影响），可能导致短期ROAS低于预期；品牌需准备A/B测试机制，逐步调整而非一次性切换

## ③ 代码模板

```python
import numpy as np
from dataclasses import dataclass

# ── 跟随者（渠道运营 Agent）的私有信息 ─────────────────────────────────
# alpha/beta 不是拍的：三条 ROAS 曲线必须复现 ② 表里那三个历史 ROAS
# ROAS(s) = alpha * (1000/s)^beta，所以 alpha 就是 $1000 档的 ROAS
@dataclass
class PlatformSpec:
    platform_id: str
    alpha: float
    beta: float
    capacity: float        # 一个月能吃下的最大花费（超出执行不了）
    incentive: float       # 运营方自身的花费激励（返点/管理费口径）
    setup_cost: float      # 为该品牌开一轮投放的固定投入
    outside_option: float  # 保留收益：不接这单、服务别的客户能拿到的收益

    @property
    def absorb_limit(self):
        # 它自己的最优投放量：再花下去 effort 成本超过激励，u_i 开始下降
        return self.incentive * self.capacity


def revenue(s, p):
    s = float(s)
    return 0.0 if s <= 0 else p.alpha * (s ** (1.0 - p.beta)) * (1000.0 ** p.beta)


def roas(s, p):
    s = float(s)
    return 0.0 if s <= 0 else p.alpha * (1000.0 / s) ** p.beta


def follower_payoff(s, p):
    """跟随者自己的账：激励 - 执行成本 - 固定投入；不接就是 0（拿保留收益走人）"""
    s = float(s)
    if s <= 0:
        return 0.0
    return p.incentive * s - s * s / (2.0 * p.capacity) - p.setup_cost


class PlatformFollower:
    def __init__(self, p):
        self.p = p

    def best_response(self, available):
        """闭式最优响应：u_i 是凹的、在 absorb_limit 处最大 → 吃不下的一部分退回品牌；
        可达的最好收益仍低于保留收益 → 拒接（走外部选择权），那段收入品牌拿不到。"""
        s = min(max(available, 0.0), self.p.absorb_limit)
        u = follower_payoff(s, self.p)
        if u < self.p.outside_option:
            return 0.0, self.p.outside_option, False
        return s, u, True

    def best_response_grid(self, available, step=25.0):
        """同一问题的暴力核验：在 [0, min(available, capacity)] 上逐点 argmax"""
        hi = min(max(available, 0.0), self.p.capacity)
        grid = np.arange(0.0, hi + 1e-9, step)
        pay = np.array([follower_payoff(x, self.p) for x in grid])
        k = int(np.argmax(pay))
        if pay[k] < self.p.outside_option:
            return 0.0, self.p.outside_option, False
        return float(grid[k]), float(pay[k]), True

    def min_viable_spend(self, step=1.0):
        """最低参与花费：由 setup_cost 与 outside_option 推出来，不是拍脑袋的 min_budget"""
        grid = np.arange(0.0, self.p.absorb_limit + 1e-9, step)
        pay = np.array([follower_payoff(x, self.p) for x in grid])
        ok = grid[pay >= self.p.outside_option]
        return float(ok.min()) if ok.size else float('inf')


def realize(alloc, followers):
    """品牌承诺 alloc → 跟随者各自最优响应 → 实际投放、实收收入、退回了多少拨款"""
    spend, util, part = [], [], []
    for a, f in zip(alloc, followers):
        s, u, ok = f.best_response(a)
        spend.append(s)
        util.append(u)
        part.append(ok)
    spend = np.array(spend, float)
    rev = float(sum(revenue(s, f.p) for s, f in zip(spend, followers)))
    return {'alloc': np.array(alloc, float), 'spend': spend, 'util': np.array(util, float),
            'participated': part, 'revenue': rev,
            'predicted': float(sum(revenue(a, f.p) for a, f in zip(alloc, followers))),
            'roas_spent': rev / max(spend.sum(), 1.0),
            'roas_committed': rev / max(float(sum(alloc)), 1.0),
            'evaporated': float(sum(alloc) - spend.sum())}


def candidate_spends(f, step):
    """个人理性约束：跟随者要么拿 0（走开），要么至少拿它的最低参与花费；
    中间那段是「给了也会被退回」的空档，搜索必须跳过，否则就是在优化一个执行不了的方案。"""
    lo = f.min_viable_spend()
    vals = [0.0] + [float(v) for v in np.arange(0.0, f.p.absorb_limit + 1e-9, step) if v >= lo]
    vals.append(float(f.p.absorb_limit))
    return np.array(sorted(set(vals)), float)


def best_stackelberg(followers, budget, step=100.0):
    """Leader 先动：把跟随者的响应函数与参与约束代入自己的目标函数"""
    cands = [candidate_spends(f, step) for f in followers]
    best = None
    for s1 in cands[0]:
        for s2 in cands[1]:
            for s3 in cands[2]:
                if s1 + s2 + s3 > budget + 1e-9:
                    continue
                r = (revenue(s1, followers[0].p) + revenue(s2, followers[1].p)
                     + revenue(s3, followers[2].p))
                if best is None or r > best[0] + 1e-12:
                    best = (r, s1, s2, s3)
    return best[1:]


def best_naive(specs, budget, step=100.0):
    """被批判的对照口径（原 ③ 的做法）：把拨款当成实际投放、最大化整体 ROAS。
    总预算固定时最大化 ROAS 等价于最大化收入，但它完全无视跟随者会退款/拒接。"""
    best = None
    for a1 in np.arange(0.0, specs[0].capacity + 1e-9, step):
        for a2 in np.arange(0.0, specs[1].capacity + 1e-9, step):
            a3 = budget - a1 - a2
            if a3 < 0 or a3 > specs[2].capacity:
                continue
            r = revenue(a1, specs[0]) + revenue(a2, specs[1]) + revenue(a3, specs[2])
            if best is None or r > best[0] + 1e-12:
                best = (r, float(a1), float(a2), float(a3))
    return best[1:]


def _spend_util(d, followers, budget):
    """同时喊价博弈的配给规则：申报总额超出预算时按比例配给"""
    tot = float(d.sum())
    sp, ut = [], []
    for i, f in enumerate(followers):
        av = d[i] if tot <= budget else d[i] * (budget / tot)
        s, u, ok = f.best_response(av)
        sp.append(s)
        ut.append(u)
    return np.array(sp, float), np.array(ut, float)


def nash_equilibria(followers, budget, dstep=250.0):
    """同时喊价博弈的全部纯策略 Nash 均衡（穷举 + 单方面偏离核验）。
    均衡可能有多个；比较先手溢价时取「收入最高的均衡」——这对 Nash 最有利，
    所以算出的先手溢价是保守下界，不是靠把对照方调弱来抬高自己。"""
    grids = [np.arange(0.0, f.p.capacity + 1e-9, dstep) for f in followers]
    out = []
    for d1 in grids[0]:
        for d2 in grids[1]:
            for d3 in grids[2]:
                d = np.array([d1, d2, d3], float)
                sp, ut = _spend_util(d, followers, budget)
                stable = True
                for i, f in enumerate(followers):
                    for cand in grids[i]:
                        dd = d.copy()
                        dd[i] = cand
                        _, u2 = _spend_util(dd, followers, budget)
                        if u2[i] > ut[i] + 1e-9:
                            stable = False
                            break
                    if not stable:
                        break
                if stable:
                    out.append((float(sum(revenue(sp[i], followers[i].p) for i in range(3))),
                                d, sp))
    return out


def test_mas_ad_budget_stackelberg():
    specs = [PlatformSpec('Amazon', 5.5, 0.15, 6000.0, 0.85, 300.0, 200.0),
             PlatformSpec('TikTok', 3.5, 0.20, 4500.0, 0.55, 250.0, 150.0),
             PlatformSpec('独立站', 6.1, 0.08, 3000.0, 0.70, 100.0, 50.0)]
    F = [PlatformFollower(p) for p in specs]
    hist = [6000.0, 3000.0, 1000.0]
    hist_roas = [4.2, 2.8, 6.1]
    B = 10000.0

    print('=' * 71)
    print('MAS 多平台广告预算 Stackelberg 博弈（婴儿推车 · 月预算 $10,000）')
    print('=' * 71)
    print('\n跟随者参数（曲线须复现 ② 的历史 ROAS，否则夹具与正文脱节）:')
    for p, h, hr in zip(specs, hist, hist_roas):
        f = PlatformFollower(p)
        print('  %-6s ROAS@$%d=%.2f（② 表 %.1f）| 能消化 $%.0f | 最低参与 $%.0f | 保留收益 $%.0f'
              % (p.platform_id, h, roas(h, p), hr, p.absorb_limit,
                 f.min_viable_spend(), p.outside_option))
    cur = realize(hist, F)
    print('  历史拨款 6000/3000/1000 按响应实收：投放 %s，收入 $%.0f，实投 ROAS %.3f，'
          '退回拨款 $%.0f' % (np.round(cur['spend'], 0), cur['revenue'],
                              cur['roas_spent'], cur['evaporated']))

    eq_split = realize([B / 3.0] * 3, F)
    naive = realize(best_naive(specs, B), F)
    st = realize(best_stackelberg(F, B), F)
    print('\n三种口径对比（同一种跟随者响应规则）:')
    for name, r in [('均分', eq_split), ('无视响应的ROAS最优', naive), ('Stackelberg', st)]:
        print('  %-18s 承诺 %s → 实投 %s | 参与 %s'
              % (name, np.round(r['alloc'], 0), np.round(r['spend'], 0), r['participated']))
        print('  %-18s 收入 $%.0f | 实投ROAS %.3f | 按承诺ROAS %.3f | 退回拨款 $%.0f'
              % ('', r['revenue'], r['roas_spent'], r['roas_committed'], r['evaporated']))
        print('  %-18s 跟随者收益 %s vs 保留收益 %s'
              % ('', np.round(r['util'], 0), [p.outside_option for p in specs]))

    pr = realize([9000.0, 800.0, 200.0], F)
    print('\n理性跟随者凭什么同意？探针（把预算压向 Amazon）:')
    print('  承诺 %s → 投放 %s，拒接 %s，实收 $%.0f（无响应模型会预测 $%.0f）'
          % (np.round(pr['alloc'], 0), np.round(pr['spend'], 0),
             [specs[i].platform_id for i, okv in enumerate(pr['participated']) if not okv],
             pr['revenue'], pr['predicted']))

    print('\n先手价值取决于预算是否稀缺:')
    premiums = {}
    scarce = None
    for tag, bb in [('充裕 $10,000', B), ('稀缺 $7,000', 7000.0)]:
        eqs = nash_equilibria(F, bb)
        stb = realize(best_stackelberg(F, bb), F)
        eqs.sort(key=lambda x: -x[0])
        assert eqs, '同时喊价博弈在 %s 下应有纯策略均衡' % tag
        premiums[tag] = (stb['revenue'] - eqs[0][0]) / eqs[0][0] * 100.0
        if bb < B:
            scarce = stb
        print('  %s: 纯策略 Nash 均衡 %d 个，收入最高均衡实投 %s → $%.0f；'
              'Stackelberg %s → $%.0f；先手溢价 %.2f%%'
              % (tag, len(eqs), np.round(eqs[0][2], 0), eqs[0][0],
                 np.round(stb['spend'], 0), stb['revenue'], premiums[tag]))

    # ── 断言 ─────────────────────────────────────────────────────────
    for p_, h, hr in zip(specs, hist, hist_roas):
        assert abs(roas(h, p_) - hr) / hr < 0.02, \
            '收入曲线未复现 ② 的历史 ROAS：%s 算出 %.2f 应为 %.1f' % (p_.platform_id, roas(h, p_), hr)
    # 1) 最优响应必须真的是最优响应（闭式 vs 逐点穷举）
    for probe in [(6000.0, 3000.0, 1000.0), (5100.0, 2475.0, 2100.0),
                  (9000.0, 800.0, 200.0), (0.0, 0.0, 0.0), (3325.0, 3325.0, 3325.0)]:
        for a, f in zip(probe, F):
            s1, u1, o1 = f.best_response(a)
            s2, u2, o2 = f.best_response_grid(a)
            assert abs(s1 - s2) < 1e-9 and abs(u1 - u2) < 1e-9 and o1 == o2, \
                '闭式最优响应与穷举不一致（%s，拨款 %.0f）：%.1f vs %.1f' % (
                    f.p.platform_id, a, s1, s2)
    # 2) 每个参与的跟随者都严格好过它的保留收益——这才是它同意的理由
    assert all(st['participated']), 'Stackelberg 方案应让三方都留在桌上'
    for u, p_ in zip(st['util'], specs):
        assert u > p_.outside_option, \
            '%s 的收益 %.1f 未超过保留收益 %.1f，它不会同意' % (p_.platform_id, u, p_.outside_option)
    # 3) 拒接真的会发生（个人理性不是装饰）：集中押注把 TikTok 与独立站挤出门槛
    assert sum(1 for okv in pr['participated'] if not okv) == 2, \
        '集中押注探针应触发两次拒接，实际 %s' % pr['participated']
    assert pr['revenue'] < pr['predicted'], '拒接后实收必须低于无响应模型的预测'
    # 4) 原 ③ 的断言前提不成立：均分基准本身越过独立站的消化上限
    assert B / 3.0 > specs[2].capacity, \
        '原口径的均分基准 $%.0f 对独立站（上限 $%.0f）不可行，拿它当基线是虚假比较' % (
            B / 3.0, specs[2].capacity)
    assert naive['evaporated'] > 0 and eq_split['evaporated'] > 0, \
        '无视响应必然留下执行不了的拨款'
    assert abs(st['evaporated']) < 1e-6, '预报响应后的拨款应与实际投放一致，不应有退款'
    # 5) 必须用实收口径比较（原断言拿 ROAS 比率当目标，会把结论带反）
    assert st['revenue'] > naive['revenue'] > eq_split['revenue'], \
        '实收收入应满足 Stackelberg %.0f > 无响应ROAS最优 %.0f > 均分 %.0f' % (
            st['revenue'], naive['revenue'], eq_split['revenue'])
    assert naive['roas_spent'] > st['roas_spent'], \
        '实测反直觉：以 ROAS 为目标拿到更高的实投 ROAS（%.3f>%.3f）却更少的收入' % (
            naive['roas_spent'], st['roas_spent'])
    assert abs(st['roas_committed'] - st['roas_spent']) < 1e-9, \
        '两个 ROAS 口径只在无退款时重合，这正是先手买到的东西'
    assert st['revenue'] > cur['revenue'], 'Stackelberg 应优于历史拨款 $%.0f' % cur['revenue']
    # 6) 先手溢价来自稀缺性，不是来自调参数
    assert abs(premiums['充裕 $10,000']) < 0.5, \
        '预算充裕（三方消化上限合计 $%.0f < 预算）时先手溢价应为 0，实测 %.2f%%' % (
            sum(p_.absorb_limit for p_ in specs), premiums['充裕 $10,000'])
    assert premiums['稀缺 $7,000'] > 5.0, \
        '预算稀缺时先手溢价应显著为正，实测 %.2f%%' % premiums['稀缺 $7,000']
    assert scarce['revenue'] < st['revenue'], '砍预算不可能增加收入'
    # 7) 预算守恒与三方消化上限
    for r in (eq_split, naive, st, pr):
        assert r['spend'].sum() <= B + 1e-9 and float(r['alloc'].sum()) <= B + 1e-9, \
            '方案超出总预算：%s' % np.round(r['alloc'], 0)
        for sy, f in zip(r['spend'], F):
            assert sy <= f.p.absorb_limit + 1e-9, '%s 投放超过其消化上限' % f.p.platform_id

    print('\n[✓] MAS多平台广告预算Stackelberg博弈测试通过')


test_mas_ad_budget_stackelberg()
```

## ④ 技能关联

- **前置（prerequisite）**：[[Skill-MAS-Consensus-Mechanism]]（多Agent协商机制）
- **前置（prerequisite）**：[[Skill-LLM-AutoBidding-MAS]]（单平台自动出价基础）
- **延伸（extends）**：[[Skill-MAS-Dynamic-Pricing-Coalition]]（广告预算优化 + 定价优化 = 整体收益最大化）
- **延伸（extends）**：[[Skill-MAS-Resource-Scheduling]]（广告资源调度的通用MAS框架）
- **可组合（combinable）**：[[Skill-MAS-Ecommerce-Ops-Automation]]（广告预算博弈融入电商自动化运营全链路）

- 组合：与 [[Skill-MCP-A2A-Protocol-Stack]] 结合可增强跨域决策能力
- 组合：与 [[Skill-Multi-Step-Reasoning-BI]] 结合可增强跨域决策能力

## ⑤ 商业价值评估

- **ROI 预估**：月预算 $10,000 的夹具实测：月收入 $35,295 → $41,267，**月增 $5,972（+16.9%）**，年化 **$71,664**（按 7 汇率约 50 万元人民币）；增量里有一部分不是「投得更准」，而是**不再把 $1,425 拨成执行不了的钱**
- **Stackelberg vs Nash（实测，非引用）**：预算充裕（$10,000 > 三方消化上限合计 $9,675）时先手溢价 **0.00%**——21 个纯策略均衡里收入最高者与 Stackelberg 完全相同；预算稀缺（$7,000）时先手溢价 **9.25%**（$33,306 vs 唯一均衡 $30,485）。旧版「高 5-12%」的说法只在稀缺档位近似成立，作为常量陈述是错的
- **不要用 ROAS 当目标函数**：以 ROAS 最大化为目标的拨款（6000/1000/3000）拿到更高实投 ROAS 4.578 > 4.265，但收入少 $3,727——它靠退款把比率做漂亮。这是本卡改动后最重要的口径纠正
- **拒接风险是量出来的**：把预算压向单一渠道的拨款 (9000, 800, 200) 会让 TikTok 与独立站同时走开，实收从预测 $39,917 跌到 **$21,968**
- **实施难度**：⭐⭐⭐⭐☆（需要各平台历史数据标定边际ROAS曲线，需2-3个月数据）
- **优先级**：⭐⭐⭐⭐☆（中高优先，多平台运营规模≥月$5,000时ROI显著）

**三轨验证**：
- **成本**：边际ROAS曲线标定需统计分析师0.5人月+数据工程师0.3人月；每次重新求解计算资源可忽略（单机Python）；持续监控需搭建看板（约1人周）
- **合规**：Stackelberg博弈本身不涉及价格合谋或数据共享；但需注意：Amazon广告条款禁止“利用其他平台数据优化Amazon竞价”，因此模型输入中Amazon侧数据应独立标定，不引入TikTok/独立站转化数据；GDPR下用户级数据需匿名聚合
- **风险**：若模型过度偏向独立站（高ROAS），可能导致Amazon侧广告排名下降、自然流量受损（广告与自然流量存在协同效应）；TikTok算法更新可能导致ROAS曲线漂移，需每季度重新标定参数；建议设置“最大单平台预算变动幅度≤20%/月”以平滑风险
