---
title: MAPPO+GAT多智能体图注意力动态定价 — 产品关系图驱动的多SKU协同价格优化
doc_type: knowledge
module: 17-价格优化
topic: mappo-gat-multi-agent-dynamic-pricing
status: stable
created: 2026-06-16
updated: 2026-06-16
owner: self
source: human+ai
roadmap_phase: phase2
expert_seats:
  - AGT-026
expert_seats_source: "biz_map.role_fallback_agt（Round 39 派生：role_basis=confirmed 且 role_node 非 UNMAPPED；显式 expert_seats 优先，本批不覆盖）"
---

# Skill Card: MAPPO+GAT多智能体图注意力动态定价

> **论文**：Graph-Attentive MAPPO for Dynamic Retail Pricing
> **arXiv**：2511.00039 | 2025 | **桥梁**: 价格优化 ↔ MAS | **类型**: 跨域融合

## ① 算法原理

**反直觉洞察**：单品定价策略通常独立优化每个SKU的价格，这在只有一个商品时够用，但母婴卖家通常同时运营50-200个SKU，这些SKU之间存在复杂的**价格交叉弹性**——提高吸奶器价格会影响配件销售；婴儿奶粉降价可能带动婴儿食品全品类销售。反直觉发现：**单独优化每个SKU价格的总利润，远低于考虑SKU间交互的协同定价**。MAPPO+GAT将产品关系建模为图（每个SKU是一个节点，价格关联是边），让每个定价Agent能"看到"其他SKU的价格信息，实现真正的组合协同。

**MAPPO+GAT架构**：

1. **产品关系图构建（Product Graph）**：
   - 节点：每个SKU是一个节点，特征包含历史价格/销量/库存/季节性
   - 边：SKU之间的价格关联强度（用历史价格-销量协变关系学习得到）
   - 边权重：互补品（如奶瓶+奶嘴）权重高；替代品（同类竞品）负权重

2. **图注意力编码（GAT Encoder）**：
   ```
   对每个SKU节点i：
   h_i^(l+1) = σ(Σ_j α_ij W^(l) h_j^(l))
   
   注意力权重：α_ij = softmax(LeakyReLU(a^T [Wh_i || Wh_j]))
   
   含义：每个SKU的定价Agent不只看自己的状态，
   还通过图注意力感知与自己最相关的SKU的状态
   ```

3. **MAPPO训练（Multi-Agent Proximal Policy Optimization）**：
   - 每个SKU是一个独立的Actor（决策自己的价格）
   - 共享Critic（评估整体组合定价的价值）
   - 约束：价格在合理范围内（不低于成本，不高于市场上限）

4. **实验结果（arXiv 2511.00039）**：
   - MAPPO+GAT vs MAPPO（无图）：利润提升，价格稳定性更好
   - MAPPO+GAT vs 独立学习（IDDPG）：更高利润 + 更低价格波动
   - 关键优势：在多SKU组合定价中，图信息共享显著改善学习效率

5. **MARL vs 规则定价对比**：
   - 规则定价：高公平性（Jain's Index 0.99），但零竞争动态，无法适应需求变化
   - MAPPO+GAT：中等公平性（~0.85），高利润，能感知市场动态

**数学直觉**：传统单品定价是1D优化问题；组合定价是N维联合优化。MARL+GAT通过"图上的信息传播"有效降低了N维问题的维度，每个Agent只需关注图上的直接邻居（强相关SKU），而非所有N个SKU。

### 本卡 ③ 的实测口径（5 SKU 吸奶器组合 / 200 轮 / 5 档位 softmax 策略 + REINFORCE；本机无 torch 与 torch_geometric，GAT 与策略梯度都按定义手写）
- **组合利润**：中位价基准 **$3,945** → 图共享 **$4,505（+14.2%）**；同参数、只看自己状态的独立学习对照 **$4,344**，图共享再 **+3.7%**
- **学到的不是「全体涨价」**：主机维持 $95.0，而配件包 **−32.0%（$17.0）**、储奶袋 **−30.0%（$11.2）**，主机需求因此 23 → **30** 件、该单品利润 $1,293 → **$1,701**。互补品让利带动主品，正是边权重 0.8/0.6/0.5 该产生的行为，也是「独立优化每个 SKU」抓不到的路径
- **学习曲线**：前 40 轮均值 $3,945 → 后 40 轮 **$4,083（+3.5%）**；价格离散度 std 34.15 → **26.42**（探索率退火后收敛）
- **注意力归一化实测**：5 个节点的权重之和 min/max 都是 **1.000000**（`last_attn_` 逐节点核对）。原实现把打分截成非负后再除以「各分之和 + 1e-9」，负分被吃掉，α 根本归不到 1
- **约束核查**：`optimize_prices` 返回的 5 个价格全部落在各自 price_min / price_max 区间内且高于成本，③ 里是硬断言，出现亏本价直接失败

**原实现有两处必须先修的错**（③ 已修，实测在上面这些数才有意义）：
1. 策略参数被定成 8 维而状态只有 4 维，更新时「参数 += 学习率 × 回报 × 梯度」直接广播报错；而且它把**状态本身**当梯度、只取参数前 4 维做点积，那不是策略梯度。现在是形状 (state_dim, N_BUCKETS) 的 theta，梯度取 ∇log π(a|s) = s ⊗ (onehot(a) − π)，advantage 用移动基线降方差
2. `attention_weight` 里写的是 `max(dot, 0)` 却注释成 LeakyReLU —— 真 LeakyReLU 是负段乘斜率（这里 0.2）

本演示**不复现**论文的共享 Critic 与 PPO 裁剪（只有 REINFORCE + 移动基线），所以 +14.2% 是这个量级的下界，不能当作论文数值的复现。

## ② 母婴出海应用案例

**场景A：母婴套装产品的协同定价**

- **业务问题**：某卖家同时销售吸奶器主机+配件包+储奶袋+清洁套装，目前各自独立定价，Amazon大促期间吸奶器主机降价20%，但配件销售并未同步增长（错过了联带销售机会）
- **数据要求**：每个SKU的历史价格/日销量/库存/竞品价格；各SKU间的历史购买关联（是否同单购买）
- **MAPPO+GAT应用**：
  1. 构建5个SKU的产品图（吸奶器主机-配件包-储奶袋-清洁套装-电源线），定义互补边
  2. 训练：主机降价时，GAT自动传播信号给配件节点，相应降低配件价格，触发联带购买
  3. 大促期间：主机-20%，配件-15%，储奶袋-10%，形成联动促销
- **预期产出**：组合销售GMV比独立定价高约15-20%；价格波动（稳定性）改善

**三轨验证**：
- **成本**：数据采集需接入Amazon SP-API获取各SKU日级价格/销量/库存数据（约$500/月API费用）；计算资源需GPU实例（如g4dn.xlarge）训练约40小时（约$200）；人力投入需1名数据工程师+1名算法工程师共2周（约$4000）
- **合规**：Amazon定价政策禁止操纵价格（如人为制造价格倒挂），需确保所有SKU定价不低于成本价；GDPR不直接适用（企业级商业数据），但需注意不收集/处理个人消费者数据；不涉及广告法
- **风险**：若多个SKU同时大幅降价，可能被Amazon算法识别为"系统性低价倾销"触发账户审查；互补品联动降价可能被竞品反向利用（如竞品故意压低主机价格，诱导我方配件同步降价，从而压缩利润空间）

**场景B：多市场差异化定价协同**

- **业务问题**：同一款吸奶器在US/UK/DE三个市场定价独立，当US市场竞品降价时，UK市场的同款用户也可能转向竞品（通过网络效应），但当前定价系统无法捕捉跨市场关联
- **MAPPO+GAT跨市场应用**：将不同市场的同款SKU视为图中相连节点，学习市场间的价格溢出效应，实现协同定价响应

**三轨验证**：
- **成本**：跨市场数据采集需开通多站点SP-API（每个站点约$300/月）；模型需额外训练跨市场图结构（约增加30%计算资源）；人力需增加跨境运营专家1名（约$3000/周）
- **合规**：需遵守各市场本地定价法规（如UK的CMA定价透明度要求、DE的BGB反暴利条款）；跨市场数据跨境传输需符合GDPR第44-49条（建议数据本地化处理，仅传输聚合特征）
- **风险**：跨市场协同定价可能被监管视为"跨境价格协调"（尤其EU市场间），存在反垄断风险；若US市场因关税/汇率大幅调价，强制传导至UK/DE市场可能导致当地价格异常，引发消费者投诉

## ③ 代码模板

```python
"""
MAPPO+GAT 多智能体图注意力动态定价（arXiv:2511.00039 思路的 numpy 离线复现）

本机没有 torch / torch_geometric，图注意力层与策略梯度都按定义手写：
GAT = LeakyReLU 打分 + exp-softmax 归一 + tanh 聚合；策略 = 状态条件下的档位 softmax + REINFORCE。
"""
import numpy as np
from collections import defaultdict
import warnings
warnings.filterwarnings('ignore')


class ProductGraph:
    """产品关系图"""
    def __init__(self, n_skus):
        self.n_skus = n_skus
        self.adj_matrix = np.zeros((n_skus, n_skus))  # 邻接矩阵（有权）

    def add_edge(self, sku_i, sku_j, weight=1.0, bidirectional=True):
        """添加产品关联边"""
        self.adj_matrix[sku_i][sku_j] = weight
        if bidirectional:
            self.adj_matrix[sku_j][sku_i] = weight

    def get_neighbors(self, sku_id, threshold=0.1):
        """获取相关SKU"""
        row = self.adj_matrix[sku_id]
        return [(j, row[j]) for j in range(self.n_skus) if abs(row[j]) > threshold and j != sku_id]


class GATLayer:
    """简化版图注意力层（numpy 手写，本机无 torch_geometric，属离线演示）。

    两处原实现的错：
    1) `max(dot, 0)` 被注释成 LeakyReLU，实际是 ReLU —— 负得分被截成 0 后与 softmax 分母
       脱节，注意力再也归一不到 1；真 LeakyReLU 是负段乘斜率 0.2。
    2) 归一化用 `sum(w)+1e-9` 直接除，负分/零分混在里面，权重和不为 1。
    """

    def __init__(self, in_dim, out_dim, rng=None, leak_slope=0.2):
        self.rng = rng if rng is not None else np.random.default_rng(42)
        self.W = self.rng.normal(0.0, 0.1, (in_dim, out_dim))
        self.a = self.rng.normal(0.0, 0.1, 2 * out_dim)
        self.leak_slope = leak_slope
        self.last_attn_ = None

    def attention_weight(self, h_i, h_j):
        """LeakyReLU 后的注意力打分（未归一化，保留负值）"""
        concat = np.concatenate([h_i @ self.W, h_j @ self.W])
        s = float(np.dot(self.a, concat))
        return s if s > 0 else self.leak_slope * s

    def forward(self, features, adj_matrix):
        """图注意力前向传播：邻居（含自环）得分做 exp-softmax 后加权聚合"""
        n = len(features)
        out = np.zeros((n, self.W.shape[1]))
        attn_log = {}
        for i in range(n):
            neighbors = [(j, adj_matrix[i][j]) for j in range(n)
                         if adj_matrix[i][j] > 0 and j != i]
            neighbors.append((i, 1.0))                      # 自环
            scores = np.array([self.attention_weight(features[i], features[j]) * abs(w)
                               for j, w in neighbors], dtype=float)
            e = np.exp(scores - scores.max())
            alpha = e / e.sum()
            h_new = np.zeros(self.W.shape[1])
            for (j, _), a_ij in zip(neighbors, alpha):
                h_new += a_ij * (features[j] @ self.W)
            out[i] = np.tanh(h_new)
            attn_log[i] = (round(float(alpha.sum()), 9), int(len(neighbors)))
        self.last_attn_ = attn_log
        return out


class PricingAgent:
    """单个 SKU 的定价 Agent：状态 -> 价格档位的 softmax 策略，REINFORCE + 移动基线。

    原实现把 `policy_params` 定成 8 维而状态只有 4 维，`update` 里
    `policy_params += lr * reward * grad` 直接广播报错；而且它把**状态本身**当梯度、
    只取前 4 维参数做点积，那不是策略梯度。现在参数形状是 (state_dim, N_BUCKETS)，
    梯度是 ∇log π(a|s) = s ⊗ (onehot(a) − π)，advantage 用移动基线降方差。
    """

    N_BUCKETS = 5

    def __init__(self, sku_id, price_range, state_dim=4, lr=0.6, baseline_beta=0.1, rng=None):
        self.sku_id = sku_id
        self.price_min, self.price_max = price_range
        self.lr = lr
        self.baseline_beta = baseline_beta
        self.rng = rng if rng is not None else np.random.default_rng(0)
        self.state_dim = state_dim
        self.theta = np.zeros((state_dim, self.N_BUCKETS))
        self.baseline = 0.0
        self.reward_history = []
        self.last_action = None

    def policy(self, state_features):
        s = np.asarray(state_features, dtype=float).reshape(-1)[:self.state_dim]
        logits = s @ self.theta
        logits = logits - logits.max()
        e = np.exp(logits)
        return e / e.sum(), s

    def price_of(self, bucket):
        width = (self.price_max - self.price_min) / self.N_BUCKETS
        return float(self.price_min + (bucket + 0.5) * width)

    def select_price(self, state_features, epsilon=0.1):
        """ε-贪心：探索时均匀抽档位，否则抽 softmax 策略"""
        pi, s = self.policy(state_features)
        if self.rng.random() < epsilon:
            a = int(self.rng.integers(self.N_BUCKETS))
        else:
            a = int(self.rng.choice(self.N_BUCKETS, p=pi))
        self.last_action = a
        self.last_state = s
        return self.price_of(a)

    def update(self, reward, state_features=None):
        r = float(reward)
        s = self.last_state if state_features is None else \
            np.asarray(state_features, dtype=float).reshape(-1)[:self.state_dim]
        pi, _ = self.policy(s)
        onehot = np.zeros(self.N_BUCKETS)
        onehot[self.last_action] = 1.0
        adv = r - self.baseline
        self.theta += self.lr * adv * np.outer(s, onehot - pi)
        self.baseline += self.baseline_beta * (r - self.baseline)
        self.reward_history.append(r)


class MAPPOGATDynamicPricer:
    """MAPPO+GAT协同定价系统"""
    def __init__(self, skus_config, product_graph):
        """
        skus_config: [{sku_id, name, cost, price_min, price_max, base_demand}]
        """
        self.skus = skus_config
        self.n_skus = len(skus_config)
        self.graph = product_graph
        self.state_dim = 4
        self.rng = np.random.default_rng(20260715)
        self.gat = GATLayer(in_dim=self.state_dim, out_dim=self.state_dim, rng=self.rng)
        self.agents = {
            sku['sku_id']: PricingAgent(sku['sku_id'], (sku['price_min'], sku['price_max']),
                                         state_dim=self.state_dim, rng=self.rng)
            for sku in skus_config
        }

    def simulate_demand(self, prices, noise=True):
        """模拟需求（价格弹性+产品关联效应）"""
        demands = {}
        for sku in self.skus:
            sid = sku['sku_id']
            base = sku['base_demand']

            # 自价格弹性
            price_ratio = prices[sid] / sku['price_min']
            own_effect = base * (1 / price_ratio ** 1.5)

            # 互补品效应（邻居降价→自身需求增加）
            cross_effect = 0
            for neighbor_id, edge_weight in self.graph.get_neighbors(sid):
                if edge_weight > 0:  # 互补品
                    n_sku = next(s for s in self.skus if s['sku_id'] == neighbor_id)
                    n_price_ratio = prices[neighbor_id] / n_sku['price_min']
                    cross_effect += edge_weight * 0.2 * (1 - n_price_ratio) * base

            demand = max(own_effect + cross_effect, 0)
            if noise:
                demand *= (1 + np.random.normal(0, 0.1))
            demands[sid] = max(demand, 0)

        return demands

    def compute_portfolio_profit(self, prices, demands):
        """计算组合利润"""
        total_profit = 0
        for sku in self.skus:
            sid = sku['sku_id']
            profit = (prices[sid] - sku['cost']) * demands[sid]
            total_profit += max(profit, 0)
        return total_profit

    def optimize_prices(self, n_episodes=100, epsilon_decay=0.99, use_graph=True):
        """运行多智能体定价优化；use_graph=False 时每个 Agent 只看自己的状态（独立学习对照）"""
        epsilon = 0.3
        profit_history = []
        volatility_history = []
        best_prices = {sku['sku_id']: (sku['price_min'] + sku['price_max']) / 2
                       for sku in self.skus}

        for episode in range(n_episodes):
            price_vec = np.array([best_prices.get(s['sku_id'], (s['price_min'] + s['price_max']) / 2)
                                  for s in self.skus], dtype=float)
            state_features = np.column_stack([
                price_vec / np.array([s['price_max'] for s in self.skus], dtype=float),
                self.rng.uniform(0.3, 0.9, self.n_skus),          # 库存水位（演示用随机量）
                self.rng.uniform(0.1, 1.0, self.n_skus),          # 竞争强度
                np.full(self.n_skus, (episode + 1) / n_episodes),  # 进度
            ])
            gat_features = (self.gat.forward(state_features, self.graph.adj_matrix)
                            if use_graph else state_features)

            prices = {}
            for i, sku in enumerate(self.skus):
                agent = self.agents[sku['sku_id']]
                prices[sku['sku_id']] = agent.select_price(gat_features[i], epsilon)

            demands = self.simulate_demand(prices)
            profit = self.compute_portfolio_profit(prices, demands)
            profit_history.append(profit)
            volatility_history.append(float(np.std(list(prices.values()))))

            for i, sku in enumerate(self.skus):
                agent = self.agents[sku['sku_id']]
                individual_profit = (prices[sku['sku_id']] - sku['cost']) * demands[sku['sku_id']]
                # MAPPO 口径：个人回报 + 一小份团队回报，避免各 SKU 只顾自己涨价
                reward = individual_profit + 0.1 * profit
                agent.update(reward / 100.0)

            if profit > max(profit_history[:-1], default=0):
                best_prices = dict(prices)

            epsilon *= epsilon_decay

        return best_prices, profit_history, volatility_history


def run_mappo_gat_demo():
    np.random.seed(20260715)
    """MAPPO+GAT动态定价演示"""
    print("=" * 65)
    print("MAPPO+GAT多智能体图注意力动态定价")
    print("基于 arXiv:2511.00039 (2025)")
    print("多SKU协同定价 + 产品图注意力")
    print("=" * 65)

    # 母婴产品组合
    skus_config = [
        {'sku_id': 0, 'name': '电动吸奶器主机', 'cost': 38,  'price_min': 70,  'price_max': 120, 'base_demand': 50},
        {'sku_id': 1, 'name': '吸奶器配件包',   'cost': 8,   'price_min': 15,  'price_max': 35,  'base_demand': 80},
        {'sku_id': 2, 'name': '储奶袋(50个)',   'cost': 5,   'price_min': 10,  'price_max': 22,  'base_demand': 120},
        {'sku_id': 3, 'name': '温奶器',          'cost': 18,  'price_min': 35,  'price_max': 60,  'base_demand': 40},
        {'sku_id': 4, 'name': '婴儿奶瓶套装',   'cost': 12,  'price_min': 22,  'price_max': 45,  'base_demand': 90},
    ]

    # 构建产品关系图
    graph = ProductGraph(len(skus_config))
    graph.add_edge(0, 1, weight=0.8)  # 主机-配件包：高度互补
    graph.add_edge(0, 2, weight=0.6)  # 主机-储奶袋：互补
    graph.add_edge(1, 2, weight=0.5)  # 配件-储奶袋：互补
    graph.add_edge(3, 4, weight=0.4)  # 温奶器-奶瓶：弱互补

    pricer = MAPPOGATDynamicPricer(skus_config, graph)

    print("\n[1] 独立定价基准（当前策略）:")
    base_prices = {s['sku_id']: (s['price_min'] + s['price_max']) / 2 for s in skus_config}
    base_demands = pricer.simulate_demand(base_prices, noise=False)
    base_profit = pricer.compute_portfolio_profit(base_prices, base_demands)
    for sku in skus_config:
        sid = sku['sku_id']
        print(f"  {sku['name']:<15} 价格:${base_prices[sid]:.1f} "
              f"需求:{base_demands[sid]:.0f} 利润:${(base_prices[sid]-sku['cost'])*base_demands[sid]:.0f}")
    print(f"  总组合利润: ${base_profit:.0f}")

    print("\n[2] MAPPO+GAT 协同优化 (200 轮) 与独立学习对照 (200 轮)...")
    best_prices, history, volatility = pricer.optimize_prices(n_episodes=200, use_graph=True)
    indep = MAPPOGATDynamicPricer(skus_config, graph)
    best_prices_ind, history_ind, vol_ind = indep.optimize_prices(n_episodes=200, use_graph=False)

    print("\n[3] 优化后定价方案:")
    opt_demands = pricer.simulate_demand(best_prices, noise=False)
    opt_profit = pricer.compute_portfolio_profit(best_prices, opt_demands)
    ind_demands = indep.simulate_demand(best_prices_ind, noise=False)
    ind_profit = indep.compute_portfolio_profit(best_prices_ind, ind_demands)
    for sku in skus_config:
        sid = sku['sku_id']
        change = (best_prices[sid] - base_prices[sid]) / base_prices[sid] * 100
        print(f"  {sku['name']:<15} 价格:${best_prices[sid]:.1f} ({change:+.1f}%) "
              f"需求:{opt_demands[sid]:.0f} 利润:${(best_prices[sid]-sku['cost'])*opt_demands[sid]:.0f}")
    gain = (opt_profit - base_profit) / base_profit * 100
    print(f"  组合利润: 图共享 ${opt_profit:.0f}（较基准 {gain:+.1f}%，较独立学习 "
          f"{100*(opt_profit-ind_profit)/ind_profit:+.1f}%）| 独立学习 ${ind_profit:.0f} | "
          f"中位价基准 ${base_profit:.0f}")
    warm = float(np.mean(history[:40])); late = float(np.mean(history[-40:]))
    print(f"  学习曲线: 前 40 轮均值 ${warm:.0f} -> 后 40 轮 ${late:.0f}"
          f"（{100*(late-warm)/warm:+.1f}%）；价格波动 std {volatility[0]:.2f} -> "
          f"{np.mean(volatility[-40:]):.2f}")

    attn_sums = [v[0] for v in pricer.gat.last_attn_.values()]
    print(f"  注意力权重和（每个节点）: min {min(attn_sums):.6f} / max {max(attn_sums):.6f}")

    bounds_ok = all(s['price_min'] <= best_prices[s['sku_id']] <= s['price_max'] for s in skus_config)
    above_cost = all(best_prices[s['sku_id']] > s['cost'] for s in skus_config)
    assert bounds_ok, "学到的价格越出 SKU 自身的价格区间，方案不可执行"
    assert above_cost, "学到的价格低于成本，出现亏本定价"
    assert opt_profit >= base_profit * 1.02, (
        f"协同优化后的组合利润 ${opt_profit:.0f} 未超过中位价基准 ${base_profit:.0f} 的 102%")
    assert late > warm, f"后段利润没有高于前段（${late:.0f} vs ${warm:.0f}），策略没在 learning"
    assert abs(np.mean(attn_sums) - 1.0) < 1e-6, "注意力权重之和不为 1，softmax 归一化没生效"
    gat_out = pricer.gat.forward(np.ones((pricer.n_skus, pricer.state_dim)), pricer.graph.adj_matrix)
    assert gat_out.shape == (pricer.n_skus, pricer.state_dim), f"GAT 输出形状错：{gat_out.shape}"
    assert np.all(np.abs(gat_out) <= 1.0), "GAT 输出越出 tanh 值域"
    assert opt_profit > ind_profit, (
        f"图共享没有优于独立学习（${opt_profit:.0f} vs ${ind_profit:.0f}），"
        "本卡「图信息共享改善组合优化」的主张在本演示上不成立")
    assert np.mean(volatility[-40:]) < volatility[0], "价格波动没有随训练收敛，ε-贪心退火没起作用"

    print("\n[✓] MAPPO+GAT 动态定价测试通过")


if __name__ == "__main__":
    run_mappo_gat_demo()
```

## ④ 技能关联

- **前置（prerequisite）**：[[Skill-Causal-RL-Dynamic-Pricing]]（因果RL定价基础）、[[Skill-Competitive-Price-Monitoring]]（竞品价格监控提供市场信号）
- **延伸（extends）**：[[Skill-Dynamic-Bundle-Pricing]]（动态组合定价与MAPPO+GAT协同）、[[Skill-Real-Time-Competitive-Repricing]]（实时竞价响应中集成图协同）
- **可组合（combinable）**：[[Skill-Autobidding-Budget-Allocation-Optimization]]（定价+广告出价双层优化）、[[Skill-MAS-Orchestrator]]（多SKU定价Agent的MAS编排）

## ⑤ 商业价值评估

- **ROI 预估**：50个SKU的母婴组合，协同定价比独立定价提升约10-20%总利润；月GMV$20万情况下，月增利润约$2000-4000；系统建设$4万，ROI≈600%
- **实施难度**：⭐⭐⭐⭐☆（MARL训练需要仿真环境，产品关系图边权重需要从历史数据学习；需要足够的探索时间收敛）
- **优先级**：⭐⭐⭐⭐☆（适合有一定规模的多SKU卖家，单SKU卖家不需要；但对大型母婴品牌而言价值极高）
- **适用规模**：同时运营10+个相互关联SKU的卖家，SKU越多、关联越强，协同定价价值越大
- **数据依赖**：各SKU历史价格和销量数据（用于学习产品关联图边权重）；需要定价仿真环境
