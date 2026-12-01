"""
跨境供应链网络设计
P-Median 选址 + Newsvendor 库存分配
"""
import numpy as np
from typing import List, Dict, Tuple, Optional
from scipy.stats import norm
from scipy.optimize import linprog


class SupplyChainNetworkDesigner:
    """
    跨境供应链网络设计器
    支持：P-Median 选址 + 库存分配优化
    """

    def __init__(
        self,
        demand_points: List[Dict],    # [{"name": ..., "demand": ..., "lat": ..., "lon": ...}]
        candidate_warehouses: List[Dict],  # [{"name": ..., "fixed_cost": ..., "capacity": ..., "storage_rate": ...}]
        transport_cost_matrix: np.ndarray,  # (n_warehouses, n_demand_points) 单位运输成本
        p: int = 2,                  # 最多选 p 个仓库
    ):
        self.demand_points = demand_points
        self.warehouses = candidate_warehouses
        self.cost_matrix = transport_cost_matrix
        self.p = p
        self.n_warehouses = len(candidate_warehouses)
        self.n_demand = len(demand_points)

    def p_median_greedy(self) -> Tuple[List[int], float]:
        """
        P-Median 贪心求解
        返回：选中仓库索引列表、总加权运输成本
        """
        demands = np.array([d["demand"] for d in self.demand_points])
        selected = []
        remaining = list(range(self.n_warehouses))

        # 贪心：每次选择加入后使总成本降低最多的仓库
        for _ in range(min(self.p, self.n_warehouses)):
            best_warehouse = None
            best_cost = float("inf")

            for j in remaining:
                candidate = selected + [j]
                # 每个需求点分配给最近的候选仓
                cost = self._assignment_cost(candidate, demands)
                if cost < best_cost:
                    best_cost = cost
                    best_warehouse = j

            if best_warehouse is not None:
                selected.append(best_warehouse)
                remaining.remove(best_warehouse)

        final_cost = self._assignment_cost(selected, demands)
        return selected, final_cost

    def _assignment_cost(self, warehouse_indices: List[int], demands: np.ndarray) -> float:
        """计算给定仓库配置的总加权运输成本"""
        if not warehouse_indices:
            return float("inf")
        sub_matrix = self.cost_matrix[warehouse_indices, :]   # (|S|, n_demand)
        min_costs = sub_matrix.min(axis=0)                    # 每个需求点的最低成本
        return float((min_costs * demands).sum())

    def local_search_improve(
        self, initial_solution: List[int], n_iter: int = 50
    ) -> Tuple[List[int], float]:
        """
        局部搜索改善：尝试用未选仓库替换已选仓库
        """
        demands = np.array([d["demand"] for d in self.demand_points])
        current = list(initial_solution)
        current_cost = self._assignment_cost(current, demands)

        improved = True
        iteration = 0
        while improved and iteration < n_iter:
            improved = False
            for i in range(len(current)):
                not_selected = [j for j in range(self.n_warehouses) if j not in current]
                for j in not_selected:
                    candidate = current.copy()
                    candidate[i] = j
                    cost = self._assignment_cost(candidate, demands)
                    if cost < current_cost - 0.01:
                        current = candidate
                        current_cost = cost
                        improved = True
            iteration += 1

        return current, current_cost

    def newsvendor_allocation(
        self,
        selected_warehouses: List[int],
        demand_means: np.ndarray,
        demand_stds: np.ndarray,
        service_level: float = 0.95,
        unit_cost: float = 100.0,
        unit_price: float = 200.0
    ) -> Dict:
        """
        Newsvendor 模型为每个仓分配最优库存量
        service_level: 目标服务水平（默认 95%）
        """
        # 计算需求分配：每个需求点分配给最近仓
        cost_sub = self.cost_matrix[selected_warehouses, :]
        assignments = np.argmin(cost_sub, axis=0)  # 每个需求点分配给哪个仓（selected_warehouses 中的索引）

        allocation = {}
        for k, wh_idx in enumerate(selected_warehouses):
            wh_name = self.warehouses[wh_idx]["name"]
            # 该仓覆盖的需求点
            covered = np.where(assignments == k)[0]
            if len(covered) == 0:
                allocation[wh_name] = {"demand_mean": 0, "optimal_stock": 0, "covered_points": []}
                continue

            total_mean = demand_means[covered].sum()
            total_std = np.sqrt((demand_stds[covered] ** 2).sum())

            # Newsvendor 最优订货量：$P(D \leq q^*) = (p-c)/p$
            cr = (unit_price - unit_cost) / unit_price  # Critical ratio
            z_star = norm.ppf(max(cr, service_level))
            optimal_stock = total_mean + z_star * total_std

            allocation[wh_name] = {
                "covered_demand_points": [self.demand_points[i]["name"] for i in covered],
                "demand_mean": round(float(total_mean), 1),
                "demand_std": round(float(total_std), 1),
                "optimal_stock": round(float(optimal_stock), 0),
                "service_level": service_level,
            }
        return allocation


# ─── 测试用例 ──────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    np.random.seed(42)

    # 美国 5 个需求区域
    demand_points = [
        {"name": "Northeast(NY/NJ)", "demand": 3500},
        {"name": "Southeast(FL/GA)",  "demand": 2200},
        {"name": "Midwest(IL/OH)",    "demand": 2800},
        {"name": "Southwest(TX/AZ)",  "demand": 2400},
        {"name": "West(CA/WA)",       "demand": 4100},
    ]

    # 候选仓库（4 个地点）
    candidate_warehouses = [
        {"name": "NJ仓", "fixed_cost": 50000, "capacity": 10000, "storage_rate": 0.8},
        {"name": "TX仓", "fixed_cost": 35000, "capacity": 12000, "storage_rate": 0.6},
        {"name": "CA仓", "fixed_cost": 60000, "capacity": 15000, "storage_rate": 0.9},
        {"name": "IL仓", "fixed_cost": 40000, "capacity": 11000, "storage_rate": 0.65},
    ]

    # 运输成本矩阵：仓 × 需求点（单位：元/单）
    # 行=仓库，列=需求区域
    transport_cost = np.array([
        [2.0, 4.5, 3.5, 5.0, 6.5],  # NJ仓
        [5.5, 3.0, 3.8, 2.5, 4.8],  # TX仓
        [6.0, 5.5, 5.0, 4.0, 2.0],  # CA仓
        [3.5, 4.0, 2.5, 3.5, 5.5],  # IL仓
    ])

    designer = SupplyChainNetworkDesigner(
        demand_points, candidate_warehouses, transport_cost, p=2
    )

    print("=== 供应链网络设计优化 ===\n")

    # P-Median 贪心选址
    greedy_solution, greedy_cost = designer.p_median_greedy()
    print(f"贪心初始方案:")
    for idx in greedy_solution:
        print(f"  {candidate_warehouses[idx]['name']}")
    print(f"  总加权运输成本: {greedy_cost:.0f} 元/日")

    # 局部搜索改善
    improved_solution, improved_cost = designer.local_search_improve(greedy_solution)
    print(f"\n局部搜索优化后:")
    for idx in improved_solution:
        print(f"  {candidate_warehouses[idx]['name']}")
    print(f"  总加权运输成本: {improved_cost:.0f} 元/日")
    print(f"  改善幅度: {(greedy_cost - improved_cost)/greedy_cost*100:.1f}%")

    # Newsvendor 库存分配
    demand_means = np.array([d["demand"] for d in demand_points])
    demand_stds = demand_means * 0.2  # 假设变异系数 20%

    allocation = designer.newsvendor_allocation(
        improved_solution, demand_means, demand_stds,
        service_level=0.95, unit_cost=150, unit_price=280
    )

    print(f"\n最优库存分配（服务水平 95%）:")
    total_stock = 0
    for wh_name, info in allocation.items():
        print(f"  {wh_name}:")
        print(f"    覆盖区域: {', '.join(info['covered_demand_points'])}")
        print(f"    需求均值: {info['demand_mean']:.0f} 单/月, 标准差: {info['demand_std']:.0f}")
        print(f"    最优备货: {info['optimal_stock']:.0f} 单")
        total_stock += info["optimal_stock"]
    print(f"  总备货量: {total_stock:.0f} 单")

    # 对比单仓方案
    single_wh_cost = designer._assignment_cost([0], demand_means)  # 只用 NJ 仓
    savings_pct = (single_wh_cost - improved_cost) / single_wh_cost * 100
    print(f"\n对比单仓方案（仅 NJ 仓）: {single_wh_cost:.0f} 元/日")
    print(f"双仓方案节省: {savings_pct:.1f}%")

    # 验证
    assert len(improved_solution) <= 2, "选择仓库数量超过 p"
    assert improved_cost <= greedy_cost, "局部搜索后成本应该不增加"
    assert sum(v["optimal_stock"] for v in allocation.values()) > 0, "备货量为 0"

    print("\n[✓] 跨境供应链网络设计 测试通过")
