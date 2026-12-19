---
title: Network Interference Causal — 网络干扰下的因果推断（peer effects）
doc_type: knowledge
module: 01-因果推断
topic: network-interference-causal
status: stable
created: 2026-07-17
updated: 2026-12-19
owner: self
source: prod-sync
expert_seats:
  - AGT-035
expert_seats_source: "biz_map.role_fallback_agt（Round 39 派生：role_basis=confirmed 且 role_node 非 UNMAPPED；显式 expert_seats 优先，本批不覆盖）"
roadmap_phase: phase4
---

# Skill-Network-Interference-Causal

## ① 算法原理

标准因果推断假设 SUTVA（稳定单元处理值假设）：个体 i 的结果只受自身处理影响，不受他人处理影响。但在社交平台、家庭购物、KOL 带货场景中，网络干扰（interference）普遍存在——用户 A 的购买决策会影响关联用户 B。

## ② 母婴出海应用案例

**场景 1：TikTok Shop 妈妈社群种子用户计划的 ROI 复核**

- **业务问题**：品牌每月投 800 个种子用户（寄样 + 佣金，单人成本 $18），运营用"种子用户成交 − 非种子用户成交"算增量，得到 52.3 美元/人、ROI 1.31，据此要把预算翻倍。但种子是按粉丝量挑的高中心度账号，同一个妈妈群里的未寄样用户也被其他已转化邻居带动，这部分被错记到种子自己头上。
- **数据源**：抖店订单流 + 巨量千川达人成交明细 + 社群关系表（拼团/互相关注构造的邻接边，仅取店铺自有粉丝群，不跨平台标识个人）。
- **决策动作**：对「自身是否种子 + 网络暴露度（已转化邻居数）」做双变量回归拆开直接效应与外溢效应 → 直接效应 45.83 美元/人（外溢系数 11.93 美元/邻居），含外溢的总效应 92.68 美元/人。预算决策改为：扩量只按直接 ROI 1.15 批，外溢 46.86 美元/人不计入 KOL 单价，转投整群随机的小规模验证。
- **可核对量级**：年 9,600 个种子，naive 口径每年多算 $62,165（约 44 万元 GMV）；真实直接增量 $439,923 + 同伴外溢 $449,812。

**场景 2：独立站家庭/拼团推荐的溢出控制**

- **业务问题**：Shopify 老带新推荐码在同一家庭设备指纹内互相传染，个体随机分流会污染对照组。
- **决策动作**：按家庭/社群整群随机（cluster randomization），并在报表里把"同一群内 ≥1 人使用推荐码"的未处理成员单列外溢行，避免推荐 ROI 重复计入。

**三轨验证** | 成本轨：需构造邻接关系表（拼团/关注/同收货地址），数据工程 20 小时/首期，月均维护 6 小时（约 1,800 元/月），年化 2.2 万元 | 合规轨：只用店铺自有的社群与订单关系，不留存跨平台个人标识，符合 GDPR 与《个人信息保护法》对关系型数据的最小必要要求；GDPR 下需给社群数据设保留期 | 风险轨：关系表稀疏导致暴露度估计不稳（概率 25%，退化为整群随机）；外溢系数对社群定义敏感（概率 20%，需做换阈值的稳健性检验）；把外溢错当直接效应继续加预算（概率 15%，即本卡要防的原错）

## ③ 代码模板

```python
"""Network Interference Causal（网络干扰下的因果推断）— Python 标准库实现。

SUTVA 破坏场景：KOL/种子用户是网络高中心度节点，其粉丝同时被其他已转化邻居影响。
个体层 naive 组间差会把同伴外溢（peer effect）算进 KOL 头上 → 直接效应被高估；
用「处理指示 + 网络暴露度」双变量 OLS 拆分直接效应与外溢效应。
"""
import random
import statistics

SEED_COST_USD = 18.0        # 单个种子/KOL 用户成本（样品 + 佣金 + 内容授权）
GROSS_MARGIN = 0.45         # 母婴品类毛利率
SEEDS_PER_MONTH = 800       # TikTok Shop 妈妈社群计划月投放种子用户数
FX_USD_CNY = 7.1
TAU = 45.0                  # 真实直接效应：种子用户自身带货增量 GMV（美元）
DELTA = 12.0                # 真实外溢效应：每个已转化邻居带来的增量 GMV（美元）


def make_network(n_clusters=70, cluster_size=16, edge_p=0.22, seed=29):
    """社群内随机连边；高中心度用户更可能被选为种子（KOL 天然高连接）。"""
    rng = random.Random(seed)
    rows = []                              # (cluster_id, treated, exposure, y)
    for cid in range(n_clusters):
        m = cluster_size + rng.randint(-3, 3)
        adj = [[0] * m for _ in range(m)]
        for i in range(m):
            for j in range(i + 1, m):
                if rng.random() < edge_p:
                    adj[i][j] = 1
                    adj[j][i] = 1
        deg = [sum(adj[i]) for i in range(m)]
        treated = []
        for i in range(m):
            p = min(max(0.08 + 0.11 * deg[i], 0.02), 0.85)
            treated.append(1 if rng.random() < p else 0)
        if sum(treated) == 0:
            treated[max(range(m), key=lambda i: deg[i])] = 1
        for i in range(m):
            exposure = sum(treated[j] for j in range(m) if adj[i][j])
            base = 60.0 + rng.gauss(0.0, 8.0) + cid * 0.2
            y = base + TAU * treated[i] + DELTA * exposure + rng.gauss(0.0, 5.0)
            rows.append((cid, treated[i], exposure, y))
    return rows


def solve(mat, vec):
    p = len(vec)
    a = [row[:] for row in mat]
    b = vec[:]
    for col in range(p):
        piv = max(range(col, p), key=lambda r: abs(a[r][col]))
        a[col], a[piv] = a[piv], a[col]
        b[col], b[piv] = b[piv], b[col]
        for r in range(col + 1, p):
            factor = a[r][col] / a[col][col]
            if factor:
                for c in range(col, p):
                    a[r][c] -= factor * a[col][c]
                b[r] -= factor * b[col]
    out = [0.0] * p
    for r in reversed(range(p)):
        out[r] = (b[r] - sum(a[r][c] * out[c] for c in range(r + 1, p))) / a[r][r]
    return out


def ols(rows, columns):
    """列下标即自变量（最后一列恒为因变量 y），标准库最小二乘。"""
    p = len(columns)
    n = len(rows)
    xtx = [[sum(r[c1] * r[c2] for r in rows) for c2 in columns] for c1 in columns]
    xty = [sum(r[c] * r[-1] for r in rows) for c in columns]
    for i in range(p):
        xtx[i][i] += 1e-6     # 仅为数值可逆，不改变解
    return solve(xtx, xty)


def naive_contrast(rows):
    treated = [r[3] for r in rows if r[1] == 1]
    control = [r[3] for r in rows if r[1] == 0]
    return statistics.mean(treated) - statistics.mean(control)


def main() -> None:
    rows = make_network()
    design = [[1.0, float(r[1]), float(r[2]), r[3]] for r in rows]
    _, direct, peer = ols(design, [0, 1, 2])
    naive = naive_contrast(rows)
    n_seeds = sum(r[1] for r in rows)
    spill_per_seed = peer * sum(r[2] for r in rows) / n_seeds
    total_per_seed = direct + spill_per_seed

    over_claim = naive - direct
    naive_roi = naive * GROSS_MARGIN / SEED_COST_USD
    direct_roi = direct * GROSS_MARGIN / SEED_COST_USD
    total_roi = total_per_seed * GROSS_MARGIN / SEED_COST_USD
    annual_seeds = SEEDS_PER_MONTH * 12
    annual_overclaim = over_claim * annual_seeds
    annual_real_direct = direct * annual_seeds
    annual_spillover = spill_per_seed * annual_seeds

    assert naive > direct, "同伴外溢应使 naive 高估 KOL 直接效应"
    assert abs(direct - TAU) < 4.0, f"直接效应回收偏差过大: {direct:.2f}"
    assert abs(peer - DELTA) < 2.0, f"外溢效应回收偏差过大: {peer:.2f}"
    assert total_per_seed > direct > 0 and spill_per_seed > 0
    assert naive_roi < 1.6 and direct_roi < naive_roi and annual_overclaim > 0

    print({"naive": round(naive, 2), "direct": round(direct, 2), "peer": round(peer, 2),
           "spillover_per_seed": round(spill_per_seed, 2), "total_per_seed": round(total_per_seed, 2),
           "naive_roi": round(naive_roi, 2), "direct_roi": round(direct_roi, 2),
           "total_roi": round(total_roi, 2)})
    print(f"年 {annual_seeds:,} 个种子：naive 口径多算 ${annual_overclaim:,.0f}"
          f"（约 {annual_overclaim * FX_USD_CNY / 10000:.0f} 万元 GMV）；"
          f"真实直接增量 ${annual_real_direct:,.0f} + 外溢 ${annual_spillover:,.0f}")
    print("[✓] Skill-Network-Interference-Causal 测试通过")


if __name__ == "__main__":
    main()
```

## ④ 技能关联

- **延伸（extends）**：[[Skill-Interference-Spillover-Correction]] — 聚类随机与溢出校正是落地纠偏手段
- **可组合（combinable）**：[[Skill-KOL-ROI-Causal-Attribution]] — KOL 带货需先扣 peer effect 再估增量 ROI

## ⑤ 商业价值评估

- **ROI 预估**：年化避免虚增 KOL 归因 $6.2 万 GMV（约 44 万元，③ 实测 6.47 美元/人 × 9,600 种子/年），按 45% 毛利折 $2.8 万毛利虚增；同时保住含外溢总 ROI 2.32 的正确结论，不被 naive 口径的 1.31 误导成"只按直接效应砍预算"。影响区间 **$2.8 万–6.2 万/年（约 20–44 万元）**
- **实施难度**：⭐⭐⭐（需社群邻接表 + 双变量回归，无需改投放系统）
- **优先级**：**中** — 高估幅度 14%（52.3→45.8）小于纯混杂场景，但决定 KOL 预算是否翻倍，需在季度预算评审前完成
- **评估依据**：③ 在 70 个社群、真值 τ=45、δ=12 的设定下回收 direct 45.83 / peer 11.93（回收误差 <2%），naive 52.3 高估 6.47 美元/人，按 800 种子/月线性外推得 $62,165/年
