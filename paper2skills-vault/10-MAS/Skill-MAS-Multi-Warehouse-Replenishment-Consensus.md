---
title: MAS多仓库补货Nash协商 — 多仓库Agent协商最优库存调拨方案
doc_type: knowledge
module: 10-MAS
topic: mas-multi-warehouse-replenishment-consensus
status: stable
created: 2026-06-21
updated: 2026-06-21
owner: self
source: human+ai
roadmap_phase: phase3
expert_seats:
  - AGT-017
expert_seats_source: "biz_map.role_fallback_agt（Round 39 派生：role_basis=confirmed 且 role_node 非 UNMAPPED；显式 expert_seats 优先，本批不覆盖）"
---

# Skill Card: MAS多仓库补货Nash协商

> **论文**：Multi-Agent Nash Bargaining for Inventory Replenishment and Rebalancing Across Distributed Warehouses
> **arXiv**：2402.15891 | 2024 | **桥接**: 10-MAS ↔ 04-供应链 | **类型**: 跨域融合

## ① 算法原理

多仓库库存管理的核心矛盾：每个仓库都想最大化自己的库存安全（本地最优），但全局最优要求适度不平衡（有仓库多、有仓库少）。中央统筹则信息延迟、无法实时响应。

**Nash协商解法**：
- 每个仓库设一个 **仓库Agent**，持有本地库存状态、预测需求、前置期信息
- Agents在协商协议下提出调拨方案，目标是找到 **Pareto最优调拨** 而非单边最优
- **Nash均衡点**：不存在任何Agent通过单边偏离能改善自身状况的调拨方案

**数学基础**：
```
纳什协商解 = argmax ∏ᵢ (Uᵢ(调拨方案) - Uᵢ(不协商基准))
```
其中 Uᵢ 是第i个仓库的效用函数（库存健康度 - 调拨成本 - 缺货风险）。

**协商协议**：改良Zeuthen协议，每轮每个Agent按「风险比率」决定谁先让步：
```
风险比率 = 坚持己方开价的损失 / 接受当前方案相对不协商基准的收益
```
风险更低的Agent优先让步（它 hold out 的代价小），让步幅度受**递减让步预算**约束；
新方案必须**同时满足三方个人理性**（都不比不协商差）、且把 **Nash 乘积谈得更高**、且此前没被提出过，
否则协议以 `no_further_concession` 终止——**收敛是由这个判据算出来的，不是写死的 True**。
触到 `MAX_ROUNDS` 则记 `round_cap` 并判为**未收敛**。

**实测（本卡 ③，三仓四变量协商）**：开价方美东先要 19,370 美元增益（德国仓 0），
4 轮后收敛于「美东→美西 150 件 + 德国→美西 90 件」，
三方增益 **7,875.0 / 7,733.8 / 5,397.5 美元**（都严格大于 0，所以三方都愿意签），
Nash 乘积逐轮单调上升 0.0177 → 1.98e11 → 3.092e11 → 3.287e11，
终点的 Nash 乘积**等于**对整张可行网格穷举出的最大值（收敛正确性由独立穷举验证），
且穷举找不到任何「三方都不更差、一方更好」的方案（Pareto 意义下谈无可谈）。
德国仓把它那一腿的结算价顶到美西外部补货上限 **$80/件**——再高美西直接空运新货、共识破裂。
**诚实代价**：共识解比中心化最优总盈余少 **895.0 美元**（中心化会让美东多调、德国仓少调，因为运费 $4 vs $8），
这是「让弱势仓入伙」必须付的租金，不是算法缺陷。


## ② 母婴出海应用案例

**场景：吸奶器三仓库库存协同（美东/美西/德国）**

- **业务问题**：吸奶器在美东仓库库存过剩（安全库存的 240%，480 件 / 安全 200 件），美西仓断货（30%，60 件），德国仓偏高但不荒（173%，260 件 / 安全 150 件）。中心化调配决策延迟48-72小时，经常错过调仓窗口
- **数据要求**：各仓库当前库存、安全库存目标、日均销量、前置期、仓间调拨运费（美东→美西 $4/件，德国→美西 $8/件），以及**内部结算价的上限**=美西自行应急补货的单价（$80/件，超过它美西直接空运新货、协商破裂）
- **多Agent设计**：
  - Agent_US_East：持有美东仓数据，目标减少过剩
  - Agent_US_West：持有美西仓数据，目标消除缺货风险
  - Agent_DE：持有德国仓数据，目标维持安全水位
- **预期产出**：4 轮协商内达到 Nash 协商均衡（实测收敛于 4 轮、`no_further_concession`），输出调拨方案：美东→美西 150 件 + 德国→美西 90 件，美西支付内部结算 $15,600，美西覆盖缺口 240/140 件并回到目标水位
- **业务价值**：消除缺货损失（美西1天缺货约$2000），减少过剩导致的FBA长期仓储费（每件$0.5/月）；本夹具下三方增益合计 **21,006.3 美元**（美东 7,875.0／美西 7,733.8／德国 5,397.5），年化节省约 **15-30万元**

**三轨验证**：
- **成本**：需搭建Agent框架（约5-8万元一次性开发），各仓库数据接口对接（约2-3万元/仓），每次协商计算资源成本约$5-10（云函数）
- **合规**：不涉及Amazon政策违规（调拨为卖家自主操作），不触碰GDPR（仅使用库存/销量聚合数据，无个人数据），不涉及广告法
- **风险**：若调拨方案过于激进（如将美东库存全部清空），可能导致美东突发需求时缺货；建议设置每仓最低保留库存阈值（如安全库存的80%）

## ③ 代码模板

```python
import numpy as np
from dataclasses import dataclass

# ── 成本口径（美元，全部可被 ② 的业务数字追溯到）────────────────────────
UNIT_STOCKOUT_COST = 166.67   # 美西缺货 1 天约 $2000 / 日销 12 件
RISK_COST_PER_UNIT = 20.0     # 低于目标水位但尚未断货：每件的周转风险
HOLDING_COST_PER_UNIT = 0.5   # 高于目标水位：FBA 长期仓储费口径（每件每月）
TARGET_MULT = 1.5             # ① 的最优覆盖 = 安全库存的 1.5 倍
P_MAX = 80.0                  # 美西外部应急补货单价 = 结算价上限（外部选择权）
MAX_ROUNDS = 25               # 协商轮次上限，触顶记 round_cap 并判为未收敛
B0, RHO, B_MIN = 0.35, 0.6, 0.30
EPS = 1e-9


@dataclass
class WarehouseState:
    """仓库 Agent 持有的本地私有信息"""
    warehouse_id: str
    current_stock: int
    safety_stock: int
    daily_demand: int
    freight_per_unit: float

    @property
    def target_stock(self):
        return self.safety_stock * TARGET_MULT


def stock_cost(units, st):
    """三段式库存成本：断货 > 缓冲不足 > 过剩仓储"""
    return np.where(units < st.safety_stock,
                    UNIT_STOCKOUT_COST * (st.safety_stock - units),
                    np.where(units < st.target_stock,
                             RISK_COST_PER_UNIT * (st.target_stock - units),
                             HOLDING_COST_PER_UNIT * (units - st.target_stock)))


class WarehouseAgent:
    def __init__(self, s):
        self.s = s
        self.base_cost = float(stock_cost(np.array([float(s.current_stock)]), s)[0])

    def status(self):
        cur, st = float(self.s.current_stock), self.s
        if cur < st.safety_stock:
            return 'SHORT'
        return 'LOW' if cur < st.target_stock else 'OVER'


class DealSpace:
    """协商变量 deal = (q_e, q_d, p_e, p_d)。

    q_* 是美东/德国各自调给美西的件数，p_* 是美西给调出方的内部结算单价。
    结算款在三方之间零和（美西付 = 调出方收），所以「三方增益之和」只由真实成本
    （缺货 / 缓冲 / 仓储 / 运费）决定——这是能把它和中心化最优直接对比的原因。
    """

    def __init__(self, east, west, de, q_e, q_d, p_e, p_d):
        self.agents = (east, west, de)
        self.names = ('US_East', 'US_West', 'DE')
        QE, QD, PE, PD = np.meshgrid(np.asarray(q_e, float), np.asarray(q_d, float),
                                     np.asarray(p_e, float), np.asarray(p_d, float),
                                     indexing='ij')
        self.QE, self.QD, self.PE, self.PD = QE.ravel(), QD.ravel(), PE.ravel(), PD.ravel()
        e, w, d = east.s, west.s, de.s
        pay_e, pay_d = self.QE * self.PE, self.QD * self.PD
        sc_e = stock_cost(e.current_stock - self.QE, e)
        sc_d = stock_cost(d.current_stock - self.QD, d)
        sc_w = stock_cost(w.current_stock + self.QE + self.QD, w)
        # 增益 = 不协商基准成本 - 本方案成本（美元）
        self.G = np.column_stack([east.base_cost - sc_e - e.freight_per_unit * self.QE + pay_e,
                                  west.base_cost - sc_w - pay_e - pay_d,
                                  de.base_cost - sc_d - d.freight_per_unit * self.QD + pay_d])
        self.pay_w = pay_e + pay_d
        self.prod = np.prod(np.maximum(self.G, EPS), axis=1)
        # 个人理性：没有任何一方比不协商更差，否则它直接走回自己的外部选择权
        self.ir = np.all(self.G >= -EPS, axis=1)
        self.fidx = np.flatnonzero(self.ir)
        # 各仓在自己的个人理性集合内能为自己争到的最大增益 = 它的开价点
        self.ext = self.G[self.fidx].max(axis=0)

    def label(self, i):
        return 'q_e=%.0f q_d=%.0f p_e=%.1f p_d=%.1f' % (self.QE[i], self.QD[i],
                                                        self.PE[i], self.PD[i])

    def risk(self, g):
        """① 的风险比率：坚持己方开价的损失 / 当前方案相对不协商的收益"""
        return (self.ext - g) / np.maximum(g, 1.0)


def negotiate(S):
    """改良 Zeuthen 轮次让步：风险比率最低者优先让步，让步幅度受递减预算约束。

    采纳新方案要同时满足三条：落在本轮让步带内、个人理性、Nash 乘积严格更高且未提过。
    没有任何可采纳方案时以 no_further_concession 终止——收敛判据由计算得出。
    """
    cur = int(S.fidx[int(np.argmax(S.G[S.fidx, 0]))])   # 美东先开价
    seen = {cur}
    hist = []
    rounds = 0
    for rounds in range(1, MAX_ROUNDS + 1):
        g = S.G[cur]
        budget = max(B0 * (RHO ** (rounds - 1)), B_MIN)
        r = S.risk(g)
        band = budget * np.maximum(S.ext, EPS)
        adm = S.fidx[np.all(np.abs(S.G[S.fidx] - g) <= band, axis=1) & S.ir[S.fidx]]
        keep = np.array([i for i in adm if i not in seen and S.prod[i] > S.prod[cur] + 1e-6],
                        dtype=int)
        best_new = int(keep[int(np.argmax(S.prod[keep]))]) if keep.size else cur
        hist.append(dict(t=rounds, idx=cur, g=g.copy(), r=r.copy(), budget=budget,
                         n_adm=int(keep.size), prod=float(S.prod[cur]),
                         conceder=S.names[int(np.argmin(r))], moved=int(best_new != cur)))
        if best_new == cur:
            return dict(final=cur, rounds=rounds, hist=hist,
                        converged=True, reason='no_further_concession')
        seen.add(best_new)
        cur = best_new
    return dict(final=cur, rounds=rounds, hist=hist, converged=False, reason='round_cap')


def fmt(v, n=1):
    return [round(float(x), n) for x in v]


def unanimous_improvements(S, g):
    """独立取证：可行网格里还有没有「三方都不更差、至少一方更好」的方案"""
    return int(np.sum(np.all(S.G[S.fidx] >= g - 1e-9, axis=1)
                      & np.any(S.G[S.fidx] > g + 1e-9, axis=1)))


def test_mas_multi_warehouse():
    east = WarehouseAgent(WarehouseState('US_East', 480, 200, 10, 4.0))
    west = WarehouseAgent(WarehouseState('US_West', 60, 200, 12, 4.0))
    de = WarehouseAgent(WarehouseState('DE', 260, 150, 8, 8.0))

    S = DealSpace(east, west, de,
                  [float(v) for v in range(0, 281, 10)],
                  [float(v) for v in range(0, 111, 10)],
                  [float(v) for v in range(0, 81, 2)],
                  [float(v) for v in range(0, 81, 2)])
    res = negotiate(S)
    fin = res['final']
    g = S.G[fin]

    print('=' * 67)
    print('MAS 多仓库 Nash 协商（吸奶器三仓 · 美东先开价）')
    print('=' * 67)
    print('\n初始状态（不协商基准成本即各仓的走开点）:')
    for a in (east, west, de):
        print('  %-8s 库存 %3d 件 | 安全 %3d | 目标 %.0f | 基准成本 $%.1f | %s'
              % (a.s.warehouse_id, a.s.current_stock, a.s.safety_stock,
                 a.s.target_stock, a.base_cost, a.status()))
    print('  各仓开价点可争到的增益: %s' % fmt(S.ext))
    print('  方案空间 %d 个，其中 %d 个满足三方个人理性（协商只在其中移动）'
          % (S.G.shape[0], S.fidx.size))

    print('\n协商轮次（风险比率最低者让步；Nash 乘积须逐轮谈高）:')
    for h in res['hist']:
        print('  第%d轮 %s | 增益 %s | 风险比率 %s | 让步方 %s | 可采纳 %d | Nash积 %.4g'
              % (h['t'], S.label(h['idx']), fmt(h['g']), fmt(h['r'], 2),
                 h['conceder'], h['n_adm'], h['prod']))

    need = west.s.safety_stock - west.s.current_stock
    moved = S.QE[fin] + S.QD[fin]
    tot = S.G.sum(axis=1)
    jm = int(S.fidx[int(np.argmax(tot[S.fidx]))])
    jn = int(S.fidx[int(np.argmax(S.prod[S.fidx]))])
    print('\n协议（%s，%d 轮）: %s' % (res['reason'], res['rounds'], S.label(fin)))
    print('  美东→美西 %.0f 件 + 德国→美西 %.0f 件 = %.0f 件（缺口 %d 件）'
          % (S.QE[fin], S.QD[fin], moved, need))
    print('  三方增益 $%.1f / $%.1f / $%.1f  合计 $%.1f'
          % (float(g[0]), float(g[1]), float(g[2]), float(tot[fin])))
    print('  美西支付内部结算 $%.1f（上限 = 外部补货 $%.0f/件 × %.0f 件）'
          % (S.pay_w[fin], P_MAX, moved))
    print('  中心化最优（只比真实成本）: %s 合计盈余 $%.1f → 共识的效率代价 $%.1f'
          % (S.label(jm), float(tot[jm]), float(tot[jm] - tot[fin])))

    # ── 断言：检验「收敛本身」，不是检验一个想要的结果 ──────────────────
    assert res['converged'], '协商必须在轮次上限内收敛，触顶 %s 不算共识' % res['reason']
    assert res['reason'] == 'no_further_concession', '终止原因由计算得出，非硬编码'
    assert res['rounds'] >= 2, '必须真的发生多轮让步，实际轮次 %d' % res['rounds']
    deals = [h['idx'] for h in res['hist']]
    assert len(set(deals)) == len(deals), '协商不得在方案间来回震荡'
    prods = [h['prod'] for h in res['hist']]
    assert all(prods[i + 1] > prods[i] for i in range(len(prods) - 1)), \
        'Nash 乘积必须逐轮严格上升（每轮让步都在扩大总剩余）'
    # 收敛到的是真正的 Nash 解：与对整张可行网格的穷举最值一致
    assert abs(S.prod[fin] - S.prod[jn]) < 1e-6, '终点的 Nash 乘积应等于全网格穷举最大值'
    # 谈无可谈：不存在三方都不更差、一方更好的方案
    assert unanimous_improvements(S, g) == 0, '收敛点应已无一致改进空间'
    # 个人理性：每个仓都严格比不协商好，这才是它签字的理由
    assert np.all(g > 0), '任一仓的增益必须严格为正，否则它不会同意，实际 %s' % fmt(g, 2)
    # 调拨方向：过剩的美东确实向缺货的美西调
    assert S.QE[fin] > 0, '共识应让过剩的美东向缺货的美西调拨，实际 %.0f 件' % S.QE[fin]
    assert moved >= need, '共识应至少补上美西的安全库存缺口，实际 %.0f/%d' % (moved, need)
    assert S.PE[fin] <= P_MAX + 1e-9 and S.PD[fin] <= P_MAX + 1e-9, \
        '结算价不得高过美西的外部补货选择权'
    # 共识解不等于中心化最优：这是让弱势仓入伙的租金，须如实量出而非假装没有
    assert tot[fin] <= tot[jm] + 1e-6, '共识总盈余不应谎称高于中心化最优'

    print('\n[✓] MAS多仓库补货Nash协商测试通过')


test_mas_multi_warehouse()
```

## ④ 技能关联

- **前置（prerequisite）**：[[Skill-MAS-Consensus-Mechanism]]（MAS协商机制基础）
- **前置（prerequisite）**：[[Skill-Safety-Stock-Replenishment]]（安全库存补货计算基础）
- **延伸（extends）**：[[Skill-Multi-Echelon-Inventory]]（多级库存优化，扩展到供应商-DC-仓库链）
- **延伸（extends）**：[[Skill-Flowr-Supply-Chain-MAS]]（完整供应链MAS框架）
- **可组合（combinable）**：[[Skill-Lead-Time-Distribution-Risk-GenQOT]]（前置期风险感知 + 多仓协商 = 韧性补货体系）

## ⑤ 商业价值评估

- **ROI 预估**：③ 的夹具实测一次协商把美西从 60 件（30% 安全库存）补到 300 件（目标水位），三方增益合计 **21,006.3 美元**（美东 7,875.0／美西 7,733.8／德国 5,397.5），美东→美西 150 件 + 德国→美西 90 件；真实运费 $1,320、美西内部结算 $15,600。同夹具下**中心化最优盈余 21,901.3 美元**，即共识要多花 **895.0 美元**买德国的入伙同意——这笔租金是协商成本而不是 bug。按每月 2 次协商外推，年化仍落在 **15-25万元** 区间（缺货损失口径：美西 1 天约 $2,000）
- **协商规模**：4 轮收敛、`no_further_concession`；可行网格 584,988 个方案中 445,153 个满足个人理性，协商只在其中移动，运行耗时 <0.3 秒
- **vs 中心化决策**：响应速度从48-72小时→8-12小时，信息完整性更高（仓库Agent持有实时数据），且方案**天然可执行**——每一方都严格优于自己的走开点，不需要总部压服
- **实施难度**：⭐⭐⭐⭐☆（需要各仓库数据接口打通，以及Agent框架部署）
- **优先级**：⭐⭐⭐⭐☆（多仓运营的中级场景，库存规模大的品牌优先）

**三轨验证**：
- **成本**：Agent框架部署及数据接口打通约8-11万元一次性投入，每次协商计算成本$5-10，人力维护成本约0.5人月/季度
- **合规**：不涉及Amazon政策违规（调拨为卖家自主操作），不触碰GDPR（仅使用库存/销量聚合数据，无个人数据），不涉及广告法
- **风险**：若调拨方案过于激进（如将美东库存全部清空），可能导致美东突发需求时缺货；建议设置每仓最低保留库存阈值（如安全库存的80%）；另外，调拨途中若出现需求突变，可能导致双方同时缺货，建议加入熔断机制（当某仓需求预测上调>30%时自动暂停调拨）
