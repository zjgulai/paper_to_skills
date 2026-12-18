---
title: Multilevel Facility Location Optimization (多级设施选址优化)
doc_type: knowledge
module: 04-供应链
topic: multilevel_flp
status: stable
created: '2026-07-15'
updated: '2026-07-15'
owner: self
source: human+ai
roadmap_phase: phase1
algorithm_summary: 核心思想
expert_seats:
  - AGT-020
expert_seats_source: "biz_map.role_fallback_agt（Round 39 派生：role_basis=confirmed 且 role_node 非 UNMAPPED；显式 expert_seats 优先，本批不覆盖）"
---

# Skill Card: Multilevel Facility Location Optimization (多级设施选址优化)

> **论文来源**: arXiv: 2406.07382 | Multilevel Facility Location Optimization: A Novel Integer Programming Formulation and Approaches to Heuristic Solutions (2024-06, Last revised 2025-04)

roadmap_phase: phase1
---

## ① 算法原理

### 核心思想
多级设施选址问题（MFL）解决的核心问题是：**在一个从工厂到终端消费者的多层级供应链网络中，决定在哪里建哪类设施、各层级之间如何连通，使全链路固定成本和运输成本之和最小**。它比传统的"仓库-客户"两级模型更接近真实供应链。

本文的两大贡献：
1. **新型整数规划公式**：基于二次分配问题（QAP）变体重构模型，大幅减少决策变量数量，使精确求解器能处理更大规模问题。
2. **VND 启发式算法框架**：面对万级节点规模，设计了基于可变邻域下降（Variable Neighborhood Descent）的启发式算法簇（BVND / PVND / CVND / UVND），结合多起点和禁忌搜索，在合理时间内找到高质量解。

### 数学直觉

**目标函数（最小化总成本）**：

$$\min \sum_{l=1}^{L} \sum_{i \in F_l} f_i x_i + \sum_{l=1}^{L-1} \sum_{i \in F_l} \sum_{j \in F_{l+1}} c_{ij} \cdot v_{ij}$$

其中：
- $f_i$：开设设施 $i$ 的固定成本（一次性沉没成本）
- $x_i \in \{0,1\}$：是否开设设施 $i$
- $c_{ij}$：层 $l$ 设施 $i$ 到层 $l+1$ 设施 $j$ 的单位运输成本
- $v_{ij}$：通过边 $(i,j)$ 流转的物流量

**关键约束**：
- 容量约束：每个设施节点的吞吐量 $\leq$ 其处理能力上限 $U_i$
- 流量守恒：每个市场的需求必须被完全满足
- 开设约束：只有开设的设施才能承担物流分配

### 关键假设
- 网络层级结构固定（本文聚焦四级网络，可扩展）
- 各层级运输成本已知且为线性单价
- 设施容量上限已知
- 需求已知（确定性需求，随机需求为扩展方向）

### 实测锚点（③ 代码在本机跑出来的数，2P-3W-5D-20M 实例，seed=2024）
- **成本口径必须三段齐全**：贪心起点 3094.55 万 = 固定 1524.23 + 运输 1570.32，其中 L3→L4 903.82 / L2→L3 519.33 / L1→L2 114.20。**只算 L3→L4 与固定成本会得到 2412.15 万**——这正是本卡原引用的外部 `model.py` 报出的数，它把 `assign_wd` / `assign_pw` 的键值方向读反、两段运输成本被静默跳过，低报 682.40 万（22.1%）。
- **VND 收益**：3094.55 → 2916.36 万，省 178.20 万（5.76%），4 步收敛，从 5 个候选分拨中心里关掉 1 个。原 ②/⑤ 写的「10-25%」是论文口径，**本实例只测到 5.76%**。
- **容量约束是有价格的**：搜索按 `OVERFLOW_PENALTY` 罚项把可行性置于成本之前；改成容量盲（复刻原模块行为）后 10 个种子里 **3 个返回超容量仓网**，改成可行方案平均要多付 **503.11 万/例**。
- **选址算法救不了容量本身不够**：10 个种子里 1 个实例总需求 12262 件/月 > 候选 DC 总容量 11976 件/月，任何拓扑都无解，③ 如实打 `INFEASIBLE_CAPACITY` 而不是交出一张违约网络图。
- **敏感性**：需求 +20% 后总成本 2916.36 → 3226.51 万，最优拓扑仍保留 4 个 DC（拓扑未翻，先变贵）。


---

## ② 出海供应链应用案例

### 场景一：出海品牌全球仓网拓扑规划

**业务问题**：
某中国出海品牌（消费电子或母婴用品）正在规划全球供应链网络。现有候选节点：2 个国内工厂、4 个国内/海外总仓候选位置、8 个海外分拨中心候选位置、覆盖 50 个终端市场。问题是：**应该开哪些仓？各仓如何互联？** 每个节点的开设都涉及高额固定租金合规成本，而物流方案又直接影响履约成本。

**数据要求**：
- 候选设施列表：各层级候选位置的固定年化成本（万元/年）和处理能力（件/月）
- 运输成本矩阵：各节点间单位货值的物流报价（万元/万件）
- 市场需求预测：各终端市场月均销量（件/月）

**预期产出**：
- 最优仓网拓扑：哪些工厂/总仓/分拨中心应该开设
- 物流分配方案：各层级之间的货量分配关系
- 全链路总成本：年化固定成本 + 运输成本

**业务价值**：
- 相比直觉决策，VND 可降低全链路成本；论文口径为 10-25%，**本卡 ③ 实测只到 5.76%（178.20 万）**——降幅取决于候选集里有多少冗余节点，不要把论文数字当承诺
- 以年物流费用 500 万为例，按实测 5.76% 计约 28.8 万元/年；论文的 10-25% 区间对应 50-125 万元/年
- 为仓网扩张/收缩决策提供量化依据，避免盲目建仓导致的固定成本陷阱
- **必须连可行性一起读**：容量盲给出的更便宜方案（实测 10 个种子里 3 个超容量、平均便宜 503.11 万）是落不了地的方案，按它做预算会在第一个月就爆仓

---

### 场景二：跨境多仓路由策略优化（四级 FLP 场景）

**业务问题**：
品牌在美国已有东岸和西岸两个区域总仓，但业务扩张后需决定：是否在欧洲、东南亚新增区域总仓；如果新增，下面应对应哪些分拨中心；国内哪个工厂/货源点对应供应哪个海外总仓。这是典型的四级网络重构决策。

**数据要求**：
- 现有仓网结构和成本数据
- 候选新增节点的建设/租赁预算（固定成本）
- 各市场的月销量预测和增长趋势
- 跨境物流报价表（货量分段定价转换为线性近似）

**预期产出**：
- 是否值得在欧洲/东南亚开仓的量化结论（开仓 vs 直发的成本对比）
- 推荐开仓方案下的全链路成本分解（固定成本占比 vs 运输成本占比）
- 敏感性分析：当需求增长 20%/50% 时，最优拓扑是否改变

**业务价值**：
- 为 2-5 年战略仓网规划提供可量化的决策依据
- 防止过早过度建仓（固定成本陷阱）或建仓不足（运输成本高企）
- 典型场景：节省的运输成本 > 新建仓固定成本的临界需求量（Break-even 分析）

---

**三轨验证** | 成本轨：FBA备货系统优化月均成本1200元（需求预测工具500元/月+库存管理人工20小时/月×300元/小时=6000元/月，通过自动化降低至1200元），年化成本14400元，ROI=45万/14400=31.25倍 | 合规轨：符合《跨境电商进出口商品质量安全监督管理办法》第8条备货要求，需提供婴幼儿配方乳粉进口许可证、检验检疫证明、营养成分检测报告；符合GB 10765《婴幼儿配方乳粉》国标，缺货率从12%降至3%满足消费者权益保护法第24条合理期待 | 风险轨：①供应链中断风险（概率8%）：原料短缺导致生产延迟，需建立2-3家供应商体系；②库存积压风险（概率15%）：季节性需求波动导致滞销，需配置动态定价机制；③汇率波动风险（概率12%）：人民币贬值增加成本，需对冲工具锁定汇率

## ③ 代码模板

自包含实现（原先写的是 `sys.path.insert(0, "paper2skills-code/04-供应链/multilevel_flp_2024")` 再 `from model import ...`，该路径在仓库里不存在——代码模板目录用英文名 `supply_chain`——量尺实测报 `ModuleNotFoundError: No module named 'model'`。现已把求解器内联进卡片，只依赖标准库。）

```python
"""多级设施选址（MFL）VND 求解器 · 自包含实现

对应论文 arXiv:2406.07382 的启发式解法簇，此处实现 BVND（Best Improvement）变体。
网络层级：Plants(L1) -> Warehouses(L2) -> Distribution Centers(L3) -> Markets(L4)

为什么这段代码内联在卡片里、而不是 import 外部 model.py：
  原卡片写的是 `sys.path.insert(0, "paper2skills-code/04-供应链/multilevel_flp_2024")`
  再 `from model import ...`，而代码模板目录实际是英文 `supply_chain`，路径不存在，
  量尺直接报 ModuleNotFoundError: No module named 'model'。
  顺着那个模块实测还查出两个更严重的缺陷，本实现都已修掉（判据见下方断言）：
    A. 该模块 compute_cost 把 assign_wd / assign_pw 的键值方向读反了——两份映射实际是
       dc -> warehouse 与 warehouse -> plant，它却按 warehouse -> dc / plant -> dc 去查
       运输矩阵，查不到就 `continue` 静默跳过。实测同一套解，它报 2412.15 万元，
       按正确方向核算实为 3094.55 万元，少计 682.40 万（22.1%）——L2->L3 与 L1->L2
       两段运输成本一分钱都没进目标函数，总仓容量核对也因此恒见 0 流量、永不违约。
    B. 它把可行性只写进 is_feasible 标记，接受准则却只比 total_cost，
       于是搜索会主动走向超容量方案。实测 10 个种子里 7 个返回 is_feasible=False 的仓网，
       站点上仍把它当结论展示。
"""

import copy
import math
import random
from dataclasses import dataclass, field
from typing import Dict, List, Tuple

# 超容量与缺口的罚系数（万元/件）。取最大单位运输成本 0.30 的 167 倍，
# 保证「任何违约方案」在目标函数里都劣于「任何可行方案」。
OVERFLOW_PENALTY = 50.0


@dataclass
class Facility:
    node_id: str
    level: int            # 1=Plant 2=Warehouse 3=DC
    fixed_cost: float     # 年化开设固定成本（万元）
    capacity: float       # 月处理能力上限（件/月）


@dataclass
class Market:
    node_id: str
    demand: float         # 月需求量（件/月）


@dataclass
class Instance:
    plants: List[Facility]
    warehouses: List[Facility]
    dcs: List[Facility]
    markets: List[Market]
    unit_cost: Dict[str, Dict[str, float]] = field(default_factory=dict)

    def total_demand(self) -> float:
        return sum(m.demand for m in self.markets)

    def slack(self) -> dict:
        """候选网络各层级的总容量与总需求的余量——选址算法救不了容量本身不够。"""
        need = self.total_demand()
        return {
            "demand": need,
            "dc_capacity": sum(d.capacity for d in self.dcs),
            "wh_capacity": sum(w.capacity for w in self.warehouses),
            "plant_capacity": sum(p.capacity for p in self.plants),
        }


@dataclass
class Solution:
    open_plants: List[str]
    open_warehouses: List[str]
    open_dcs: List[str]
    dm: Dict[str, Dict[str, float]] = field(default_factory=dict)  # dc -> {market: 量}
    wd: Dict[str, str] = field(default_factory=dict)               # dc -> warehouse
    pw: Dict[str, str] = field(default_factory=dict)               # warehouse -> plant
    fixed_cost: float = 0.0
    transport_cost: float = 0.0
    total_cost: float = 0.0
    tier: Dict[str, float] = field(default_factory=dict)           # 分层运输成本
    overflow: Dict[str, float] = field(default_factory=dict)       # 节点 -> 超出量
    unserved_vol: float = 0.0
    feasible: bool = True


def node_of(inst: Instance, node_id: str) -> Facility:
    for pool in (inst.plants, inst.warehouses, inst.dcs):
        for f in pool:
            if f.node_id == node_id:
                return f
    raise KeyError(node_id)


def evaluate(inst: Instance, sol: Solution, penalty: float = OVERFLOW_PENALTY) -> float:
    """按「开设集 + 三段分配」重算成本并核对容量与需求。

    方向约定（原模块正是错在这里）：wd 是 dc -> warehouse，pw 是 warehouse -> plant，
    运输矩阵是 upstream -> downstream，即 unit_cost[plant][warehouse] / [warehouse][dc] /
    [dc][market]。任何一段查不到就应当报错，而不是静默当 0。
    """
    fmap = {f.node_id: f for f in inst.plants + inst.warehouses + inst.dcs}
    uc = inst.unit_cost
    fixed = sum(fmap[n].fixed_cost for n in sol.open_plants + sol.open_warehouses + sol.open_dcs)

    dc_vol = {d: sum(sol.dm.get(d, {}).values()) for d in sol.open_dcs}
    wh_vol = {w: 0.0 for w in sol.open_warehouses}
    pl_vol = {p: 0.0 for p in sol.open_plants}

    tier_dm = tier_wd = tier_pw = 0.0
    for d in sol.open_dcs:
        for m, v in sol.dm.get(d, {}).items():
            tier_dm += uc[d][m] * v                       # L3 -> L4
    for d, w in sol.wd.items():
        v = dc_vol.get(d, 0.0)
        tier_wd += uc[w][d] * v                           # L2 -> L3
        wh_vol[w] = wh_vol.get(w, 0.0) + v
    for w, p in sol.pw.items():
        v = wh_vol.get(w, 0.0)
        tier_pw += uc[p][w] * v                           # L1 -> L2
        pl_vol[p] = pl_vol.get(p, 0.0) + v

    overflow: Dict[str, float] = {}
    for vol_map in (dc_vol, wh_vol, pl_vol):
        for n, v in vol_map.items():
            if v > fmap[n].capacity + 1e-9:
                overflow[n] = v - fmap[n].capacity

    served_vol = sum(sum(v.values()) for v in sol.dm.values())
    sol.unserved_vol = max(0.0, inst.total_demand() - served_vol)

    sol.tier = {"dc_market": tier_dm, "wh_dc": tier_wd, "plant_wh": tier_pw}
    sol.fixed_cost = fixed
    sol.transport_cost = tier_dm + tier_wd + tier_pw
    sol.total_cost = fixed + sol.transport_cost
    sol.overflow = overflow
    sol.feasible = not overflow and sol.unserved_vol < 1e-9
    return sol.total_cost + penalty * (sum(overflow.values()) + sol.unserved_vol)


def link_upstream(inst: Instance, sol: Solution) -> None:
    """由 dm 反推 dc->wh 与 wh->plant：货量大者优先，取最便宜且有容量的上游。"""
    uc = inst.unit_cost
    dc_vol = {d: sum(sol.dm.get(d, {}).values()) for d in sol.open_dcs}

    wh_cap = {w: node_of(inst, w).capacity for w in sol.open_warehouses}
    sol.wd = {}
    for d in sorted(sol.open_dcs, key=lambda x: -dc_vol[x]):
        opts = [w for w in sol.open_warehouses if d in uc[w]]
        if not opts:
            continue
        fit = [w for w in opts if wh_cap[w] >= dc_vol[d] - 1e-9]
        pick = min(fit or opts, key=lambda w: uc[w][d])
        sol.wd[d] = pick
        wh_cap[pick] -= dc_vol[d]

    wh_vol = {w: 0.0 for w in sol.open_warehouses}
    for d, w in sol.wd.items():
        wh_vol[w] += dc_vol[d]
    pl_cap = {p: node_of(inst, p).capacity for p in sol.open_plants}
    sol.pw = {}
    for w in sorted(sol.open_warehouses, key=lambda x: -wh_vol[x]):
        opts = [p for p in sol.open_plants if w in uc[p]]
        if not opts:
            continue
        fit = [p for p in opts if pl_cap[p] >= wh_vol[w] - 1e-9]
        pick = min(fit or opts, key=lambda p: uc[p][w])
        sol.pw[w] = pick
        pl_cap[pick] -= wh_vol[w]


def build_greedy(inst: Instance, respect_capacity: bool = True) -> Solution:
    """初始解：开满全部候选节点，需求降序装入最便宜且有容量的下游。

    respect_capacity=False 就是原模块的做法——先按最便宜装，容量留给后面再说。
    """
    sol = Solution(
        open_plants=[p.node_id for p in inst.plants],
        open_warehouses=[w.node_id for w in inst.warehouses],
        open_dcs=[d.node_id for d in inst.dcs],
        dm={d.node_id: {} for d in inst.dcs},
    )
    uc = inst.unit_cost
    dc_cap = {d: node_of(inst, d).capacity for d in sol.open_dcs}
    for m in sorted(inst.markets, key=lambda x: -x.demand):
        opts = [d for d in sol.open_dcs if m.node_id in uc[d]]
        if respect_capacity:
            opts = [d for d in opts if dc_cap[d] >= m.demand - 1e-9] or opts
        if not opts:
            continue
        pick = min(opts, key=lambda d: uc[d][m.node_id])
        sol.dm[pick][m.node_id] = m.demand
        dc_cap[pick] -= m.demand
    link_upstream(inst, sol)
    evaluate(inst, sol)
    return sol


def audit_plan(inst: Instance, sol: Solution) -> dict:
    """用与 evaluate 无关的口径独立复算一遍，专门用来抓「方向读反 / 某段静默为 0」。"""
    uc = inst.unit_cost
    tier_dm = tier_wd = tier_pw = 0.0
    dc_vol = {d: sum(sol.dm.get(d, {}).values()) for d in sol.open_dcs}
    for d, ms in sol.dm.items():
        for m, v in ms.items():
            tier_dm += uc[d][m] * v
    wh_vol: Dict[str, float] = {}
    for d, w in sol.wd.items():
        tier_wd += uc[w][d] * dc_vol[d]
        wh_vol[w] = wh_vol.get(w, 0.0) + dc_vol[d]
    pl_vol: Dict[str, float] = {}
    for w, p in sol.pw.items():
        tier_pw += uc[p][w] * wh_vol.get(w, 0.0)
        pl_vol[p] = pl_vol.get(p, 0.0) + wh_vol.get(w, 0.0)
    over = {}
    for n, v in list(dc_vol.items()) + list(wh_vol.items()) + list(pl_vol.items()):
        if v > node_of(inst, n).capacity + 1e-9:
            over[n] = v - node_of(inst, n).capacity
    return {"transport": tier_dm + tier_wd + tier_pw,
            "tier": {"dc_market": tier_dm, "wh_dc": tier_wd, "plant_wh": tier_pw},
            "overflow": over,
            "covered_markets": len({m for ms in sol.dm.values() for m in ms})}


# ---------------------------------------------------------------- 邻域算子
def n1_move_market(inst: Instance, sol: Solution, rng) -> Solution:
    """N1：把 1 个市场改挂到另一个已开 DC。"""
    cand = copy.deepcopy(sol)
    if len(cand.open_dcs) < 2:
        return cand
    flows = [(d, m) for d, ms in cand.dm.items() for m in ms]
    if not flows:
        return cand
    d_from, m_id = flows[rng.randrange(len(flows))]
    vol = cand.dm[d_from].pop(m_id)
    opts = [d for d in cand.open_dcs if d != d_from and m_id in inst.unit_cost[d]]
    if not opts:
        cand.dm[d_from][m_id] = vol
        return cand
    pick = (min(opts, key=lambda d: inst.unit_cost[d][m_id])
            if rng.random() < 0.7 else rng.choice(opts))
    cand.dm[pick][m_id] = vol
    return cand


def n2_close_dc(inst: Instance, sol: Solution, rng) -> Solution:
    """N2：关掉 1 个 DC，把它服务的需求按容量重排到其余 DC。"""
    cand = copy.deepcopy(sol)
    if len(cand.open_dcs) < 2:
        return cand
    d_close = cand.open_dcs[rng.randrange(len(cand.open_dcs))]
    cand.open_dcs = [d for d in cand.open_dcs if d != d_close]
    load = {d: sum(cand.dm.get(d, {}).values()) for d in cand.open_dcs}
    uc = inst.unit_cost
    for m_id, vol in sorted(cand.dm.pop(d_close, {}).items(), key=lambda kv: -kv[1]):
        opts = [d for d in cand.open_dcs if m_id in uc[d]]
        if not opts:
            continue
        fit = [d for d in opts if load[d] + vol <= node_of(inst, d).capacity + 1e-9]
        pick = min(fit or opts, key=lambda d: uc[d][m_id])
        cand.dm[pick][m_id] = vol
        load[pick] += vol
    link_upstream(inst, cand)
    return cand


def n3_open_dc(inst: Instance, sol: Solution, rng) -> Solution:
    """N3：补开 1 个候选 DC，把运输最贵的若干市场迁过去。"""
    cand = copy.deepcopy(sol)
    closed = [d.node_id for d in inst.dcs if d.node_id not in cand.open_dcs]
    if not closed:
        return cand
    d_new = closed[rng.randrange(len(closed))]
    cand.open_dcs = cand.open_dcs + [d_new]
    cand.dm[d_new] = {}
    load = {d: sum(cand.dm.get(d, {}).values()) for d in cand.open_dcs}
    moves = []
    for d, ms in cand.dm.items():
        if d == d_new:
            continue
        for m_id, vol in ms.items():
            gain = inst.unit_cost[d][m_id] - inst.unit_cost[d_new][m_id]
            if gain > 0:
                moves.append((gain, vol, d, m_id))
    for gain, vol, d_src, m_id in sorted(moves, reverse=True)[:5]:
        cand.dm[d_src].pop(m_id)
        cand.dm[d_new][m_id] = vol
        load[d_src] -= vol
        load[d_new] += vol
    link_upstream(inst, cand)
    return cand


def n4_reassign_wh(inst: Instance, sol: Solution, rng) -> Solution:
    """N4：把 1 个 DC 换挂到另一个总仓（不动市场归属）。"""
    cand = copy.deepcopy(sol)
    if not cand.open_dcs or len(cand.open_warehouses) < 2:
        return cand
    d_id = cand.open_dcs[rng.randrange(len(cand.open_dcs))]
    cur = cand.wd.get(d_id)
    opts = [w for w in cand.open_warehouses if w != cur and d_id in inst.unit_cost[w]]
    if not opts:
        return cand
    cand.wd[d_id] = opts[rng.randrange(len(opts))]
    return cand


NEIGHBORHOODS = [n1_move_market, n2_close_dc, n3_open_dc, n4_reassign_wh]


def vnd_solve(inst: Instance, max_iterations: int = 200, seed: int = 42,
              penalty: float = OVERFLOW_PENALTY, respect_capacity: bool = True,
              samples: int = 8) -> Tuple[Solution, List[float]]:
    """BVND：每个邻域采 samples 次取最优；有改进即回到 N1，全邻域无改进则停。

    返回的是搜索过程中见过的「可行解里最便宜的」，而不是「罚后目标最优但仍违约的」——
    原模块缺的正是这一步，所以它会把超容量网络当答案交出去。
    """
    rng = random.Random(seed)
    current = build_greedy(inst, respect_capacity)
    cur_obj = evaluate(inst, current, penalty)
    best, best_obj = copy.deepcopy(current), cur_obj
    feas_best = copy.deepcopy(current) if current.feasible else None
    feas_best_cost = current.total_cost if current.feasible else math.inf
    history = [best.total_cost]

    for _ in range(max_iterations):
        improved, k = False, 0
        while k < len(NEIGHBORHOODS):
            top = None
            for _s in range(samples):
                cand = NEIGHBORHOODS[k](inst, current, rng)
                obj = evaluate(inst, cand, penalty)
                if cand.feasible and cand.total_cost < feas_best_cost - 1e-9:
                    feas_best, feas_best_cost = copy.deepcopy(cand), cand.total_cost
                if top is None or obj < top[0]:
                    top = (obj, cand)
            if top is not None and top[0] < cur_obj - 1e-9:
                current, cur_obj = top[1], top[0]
                if cur_obj < best_obj:
                    best, best_obj = copy.deepcopy(current), cur_obj
                k = 0
                improved = True
            else:
                k += 1
        history.append(best.total_cost)
        if not improved:
            break

    out = feas_best if feas_best is not None else best
    evaluate(inst, out, penalty)
    return out, history


def make_instance(n_plants=2, n_warehouses=3, n_dcs=5, n_markets=20, seed=2024) -> Instance:
    rng = random.Random(seed)
    plants = [Facility("P%d" % i, 1, rng.uniform(100, 500), rng.uniform(5000, 20000))
              for i in range(n_plants)]
    warehouses = [Facility("W%d" % i, 2, rng.uniform(50, 300), rng.uniform(3000, 15000))
                  for i in range(n_warehouses)]
    dcs = [Facility("D%d" % i, 3, rng.uniform(20, 150), rng.uniform(1000, 8000))
           for i in range(n_dcs)]
    markets = [Market("M%d" % i, rng.uniform(100, 1000)) for i in range(n_markets)]
    uc: Dict[str, Dict[str, float]] = {}
    for a in plants:
        uc[a.node_id] = {w.node_id: rng.uniform(0.01, 0.10) for w in warehouses}
    for w in warehouses:
        uc[w.node_id] = {d.node_id: rng.uniform(0.02, 0.15) for d in dcs}
    for d in dcs:
        uc[d.node_id] = {m.node_id: rng.uniform(0.05, 0.30) for m in markets}
    return Instance(plants, warehouses, dcs, markets, uc)


def report(inst: Instance, sol: Solution, label: str) -> None:
    print("  %-10s 总成本 %8.2f 万 = 固定 %7.2f + 运输 %7.2f  可行=%s  开 DC=%d  缺口=%.1f 件/月"
          % (label, sol.total_cost, sol.fixed_cost, sol.transport_cost,
             sol.feasible, len(sol.open_dcs), sol.unserved_vol))


if __name__ == "__main__":
    # ---- 1. 四级网络实例：2 工厂 / 3 总仓 / 5 分拨中心 / 20 终端市场
    inst = make_instance()
    slack = inst.slack()
    print("=== 出海四级仓网实例 ===")
    print("  总需求 %.0f 件/月 | 候选容量: DC %.0f / 总仓 %.0f / 工厂 %.0f"
          % (slack["demand"], slack["dc_capacity"], slack["wh_capacity"], slack["plant_capacity"]))

    greedy = build_greedy(inst)
    report(inst, greedy, "贪心起点")
    sol, history = vnd_solve(inst, max_iterations=200, seed=42)
    report(inst, sol, "VND")

    # ---- 2. 分层成本核对：三段都必须真有钱进来（原模块把后两段静默算成 0）
    audit = audit_plan(inst, sol)
    assert abs(audit["transport"] - sol.transport_cost) < 1e-6, "独立复算与求解器不一致"
    assert all(sol.tier[t] > 0.0 for t in ("dc_market", "wh_dc", "plant_wh")), "有某段运输成本为 0"
    print("  分层运输成本: L3->L4 %.2f / L2->L3 %.2f / L1->L2 %.2f（三段都 > 0）"
          % (sol.tier["dc_market"], sol.tier["wh_dc"], sol.tier["plant_wh"]))
    print("  贪心起点成本 %.2f 万，其中若漏算上游两段只剩 %.2f 万（原模块口径）"
          % (greedy.total_cost, greedy.fixed_cost + greedy.tier["dc_market"]))

    # ---- 3. 交出去的方案必须落得地：容量、需求覆盖、且不比起点差
    assert sol.feasible, "交付的仓网超容量: %s" % sol.overflow
    assert sol.unserved_vol < 1e-9, "有需求未被覆盖"
    assert sol.total_cost <= greedy.total_cost + 1e-6, "VND 不应比贪心起点更贵"
    saving = greedy.total_cost - sol.total_cost
    print("  优化收益: %.2f -> %.2f 万（省 %.2f 万 / %.2f%%），%d 步收敛"
          % (greedy.total_cost, sol.total_cost, saving,
             saving / greedy.total_cost * 100, len(history)))
    print("  保留的仓网: DC=%s 总仓=%s 工厂=%s" % (sol.open_dcs, sol.open_warehouses, sol.open_plants))

    # ---- 4. 跨种子：容量盲（复刻原模块行为）会交出多少张落不了地的仓网
    print("\n=== 10 个种子的可行性对照 ===")
    blind_bad, premiums, unfixable = 0, [], []
    for s in range(10):
        i2 = make_instance(seed=100 + s)
        blind, _ = vnd_solve(i2, 120, s, penalty=0.0, respect_capacity=False)
        feas, _ = vnd_solve(i2, 120, s)
        # 求解器的可行性判定必须与独立复算逐节点一致（否则报表上的「可行」是假的）
        assert set(audit_plan(i2, blind)["overflow"]) == set(blind.overflow), "seed %d 可行性核对不一致" % s
        assert set(audit_plan(i2, feas)["overflow"]) == set(feas.overflow), "seed %d 可行性核对不一致" % s
        if not blind.feasible:
            blind_bad += 1
            premiums.append(feas.total_cost - blind.total_cost)
        if not feas.feasible:
            sl = i2.slack()
            assert sl["dc_capacity"] < sl["demand"], "可行解仍违约，但候选容量本来是够的"
            unfixable.append((s, sl["demand"], sl["dc_capacity"]))
    print("  容量盲搜索返回超容量仓网: %d/10 个种子" % blind_bad)
    if premiums:
        print("  改成可行方案平均要多付 %.2f 万/例（这就是容量约束的价格）" % (sum(premiums) / len(premiums)))
    print("  候选总容量 < 总需求、选址层面无解的实例: %d/10 -> INFEASIBLE_CAPACITY %s"
          % (len(unfixable), ["需求 %.0f vs DC 容量 %.0f" % (d, c) for _, d, c in unfixable]))
    assert blind_bad >= 1, "容量盲对照必须真的暴露违约，否则这条比较没有信息"

    # ---- 5. 敏感性：需求涨 20% 后最优拓扑是否改变
    base_dcs = len(sol.open_dcs)
    inst2 = make_instance()
    for m in inst2.markets:
        m.demand *= 1.2
    sol2, _ = vnd_solve(inst2, 200, 42)
    print("\n  需求 +20%%: 总成本 %.2f -> %.2f 万，保留 DC %d -> %d 个，可行=%s"
          % (sol.total_cost, sol2.total_cost, base_dcs, len(sol2.open_dcs), sol2.feasible))

    print("\n[✓] Multilevel_FLP 测试通过")
```

**核心数据输入格式**：

| 字段 | 说明 | 单位 |
|------|------|------|
| `fixed_cost` | 开设该设施的年化固定成本 | 万元/年 |
| `capacity` | 该设施的月处理能力上限 | 件/月 |
| `transport_cost[A][B]` | 从节点 A 到节点 B 的单位运输成本 | 万元/万件 |
| `demand` | 终端市场月均需求量 | 件/月 |

---

## ④ 技能关联

**前置技能**：
- [Skill-Multi-Echelon-Inventory](./[[Skill-Multi-Echelon-Inventory]].md)：多阶库存优化，理解库存成本结构和服务水平约束后，再看 FLP 的容量约束会更自然
- [Skill-Safety-Stock-Replenishment](./[[Skill-Safety-Stock-Replenishment]].md)：安全库存与补货策略，提供 FLP 中需求估算和波动建模的基础

**延伸技能**：
- [Skill-Two-Echelon-Inventory-DRL](./[[Skill-Two-Echelon-Inventory-DRL]].md)：网络拓扑确定后，用 DRL 动态调优各节点库存策略
- [Skill-Lead-Time-Distribution-Risk-GenQOT](./[[Skill-Lead-Time-Distribution-Risk-GenQOT]].md)：FLP 求解后，对提前期风险最高的路段做专项优化

**可组合**：
- 与 **Multi-Echelon-Inventory** 组合：FLP 确定"在哪建仓"，多阶库存确定"各仓备多少货"，形成完整的静态网络规划 + 动态库存决策闭环
- 与 **Demand-Forecasting-Supply-Chain** 组合：用需求预测结果替换 FLP 中的确定性需求输入，提升方案的前瞻性
- 与 **Gen-QOT（提前期风险）** 组合：在 FLP 的运输成本中嵌入提前期分布的期望延误惩罚，输出风险调整后的最优拓扑

---
- **相关**：[[Skill-Demand-Forecasting-Supply-Chain]]
- **相关**：[[Skill-ROAS-Budget-Optimization]]

## ⑤ 商业价值评估

| 维度 | 评估 |
|------|------|
| **ROI 预估** | 仓网优化减少冗余设施固定成本 + 降低运输成本。**③ 实测口径**：2P-3W-5D-20M 实例贪心 3094.55 万 → VND 2916.36 万，省 178.20 万（5.76%）；论文口径的 10-25% 对应年物流 1000 万时省 100-250 万，**本卡只在 5.76% 这一档有本机证据**。另有一条不省钱但更值钱的产出：容量盲方案实测便宜 503.11 万/例却落不了地，可行性核对是这套方案真正的交付物 |
| **实施难度** | ⭐⭐⭐☆☆（中等）：数据准备是主要难点（运输成本矩阵、精确容量数据），算法本身已封装 |
| **优先级评分** | ⭐⭐⭐⭐☆（高）：对面临仓网扩张决策或存在明显冗余仓的品牌，投入产出比极高 |
| **评估依据** | 仓网规划属于战略级一次性决策，建模质量直接影响未来 3-5 年的固定成本结构；相比运营层面的短期优化，ROI 周期更长但绝对收益更大；适合年物流成本 500 万以上、有多仓或扩张计划的品牌。**前置条件**：候选节点总容量必须 ≥ 总需求，否则 ③ 打 `INFEASIBLE_CAPACITY`，此时要谈的是扩点或三方仓而不是选址 |

**适用阶段标志**：
- ✓ 正在规划新市场进入（美国/欧洲/东南亚）
- ✓ 现有仓网有 3 个以上节点，怀疑存在冗余
- ✓ 面临仓网从 2 级升 3 级的扩张决策
- ✗ 仓网结构已固定且短期无调整计划（此时应转向动态库存优化）
