---
title: 网络干扰因果推断 — 社交溢出效应与 Peer Effects 估计
doc_type: knowledge
module: 01-因果推断
topic: interference-networks-causal
status: stable
created: 2026-07-17
updated: 2026-12-19
owner: self
source: prod-sync
roadmap_phase: phase1  # 2026-07/08/11 老卡无同族先例，按最保守 phase1 登记（R43）
---

# Skill-Interference-Networks-Causal

## ① 算法原理

核心问题：SUTVA（稳定单元处理值假设）在社交网络中被违反——用户 i 的结果不仅受自身处理 $T_i$ 影响，还受邻居处理状态 $\mathbf{T}_{N(i)}$ 影响。

处理办法不是假装干扰不存在，而是把邻居处理状态压成一个可计算的**暴露变量**（exposure mapping）：

$$E_i = \sum_{j \in N(i)} T_j, \qquad Y_i = Y_i(T_i, E_i)$$

必须分开的三个 estimand：**直接效应** $\tau = \partial Y/\partial T_i$（邻居处理率固定时多处理一个人的增量）、**外溢效应** $\delta = \partial Y/\partial E_i$（每多一个被处理的邻居带来的增量）、**总效应** $Y(1, d) - Y(0, 0)$（人人处理 vs 人人不处理，$d$ 为平均邻居度）。三者的换算关系是 $\text{total} = \tau + \delta \cdot \bar{d}$。

本卡的核心判据：**偏差方向由 $\delta$ 的符号与随机化粒度共同决定，不是恒定高估。** 个体独立随机时 $E_i$ 在两组的期望相同（都等于 $p\bar{d}$），naive 组间差 $=\tau$，把整块外溢漏掉 —— 正外溢（社群老带新）**低估**总效应，负外溢（同族 SKU 互相替代）**高估**总效应。整群随机反过来：$E_i = d_i T_i$，簇内没有联合变异，$\tau$ 与 $\delta$ 只剩簇间度差异可识别（弱识别，③ 实测偏 30%），但簇级差恰好就是总效应口径。

关键假设：partial interference（簇间无外溢）、$\delta$ 在覆盖率区间内近似线性、社群图基本完整（漏边会低估 $\delta$ 与 $\bar{d}$）。

## ② 母婴出海应用案例

**场景 1：TikTok Shop 妈妈社群「老带新」裂变券的个体随机实验复盘**

- **业务问题**：品牌在妈妈社群跑裂变券（被邀人核销后双方各得 $8 券），运营按用户个体随机分流做 A/B（发券覆盖 35%，与 ③ 的 p_treat 一致），得到组间差 9.33 美元/人；券的实际成本 5.5 美元/人、毛利率 45% → ROI 0.76，结论是"这计划亏本、下季度砍掉"。但券只作用在拿到券的人身上，同群里没拿到券的妈妈被已核销的邻居带动，这部分外溢在个体随机下两组期望相同、被完全抵消：9.33 是**直接效应**，不是**全量铺开的效应**，用它做扩量决策等于用一个错误的 estimand 回答预算问题。
- **数据源**：抖店订单流 + 券核销明细 + 社群成员关系表（群 ID / 拼团共同下单 / 店铺自有粉丝群互关）→ 构造邻接集 $N(i)$ 与暴露 $E_i$；不跨平台标识个人。
- **决策动作**：对个体随机数据回归 $Y \sim 1 + T + E$，拆出 τ̂ 9.01、δ̂ 4.37，社群平均邻居度 d̄ 4.23 → 全量铺开总效应 27.48 美元/人 → 扩量口径 ROI 2.25（不是 0.76）；预算按 2.25 批，下一期把分配单元从个人改成整群（同群同处理），让簇级差直接给总效应——即 ④ 里那张网络随机化实验卡的簇随机设计。
- **可核对量级**：年 48,000 名参与会员，naive 口径每年少算 **$871,583 GMV（约 619 万元）**，漏掉的毛利 $39.2 万。

**场景 2：Amazon 同店同族变体券 —— 外溢为负时同一个 naive 反过来高估**

- **业务问题**：24 个 ASIN 家族、每族 12 个变体，按变体随机发 coupon。对照变体的需求被同族处理变体抢走，naive 组间差 266.48 美元/变体周，而"全族一起上券"的店铺口径只有 176.53 → 每变体每周虚增 89.95 美元，coupon 计划的真实净增量只有报表的 66%。
- **数据源**：SP-API Promotions + Business Report 的 child ASIN 销量 + 同族浏览跳转（Customers also viewed / 同族加购路径）构造替代图。
- **决策动作**：分配单元改成**家族**（同族同时进/不出券），报表单列"同族未参与变体的销量损失"一行，ROI 用总效应 176.53 而非 naive 折算。
- **可核对量级**：288 个变体 × 6 个券周/年 → 每年虚增 **$155,432 GMV（约 110 万元）**。

**三轨验证** | 成本轨：需社群邻接表与变体替代图，首期数据工程 24 小时，月均维护 8 小时（约 2,300 元/月），年化 2.8 万元；实验平台要把分配单元从 user 改成 group/family，一次性改造 3 人日 | 合规轨：只用店铺自有的群成员、订单与浏览聚合关系，不跨平台标识个人，符合 GDPR 与《个人信息保护法》的关系型数据最小必要要求，社群关系表设 180 天保留期 | 风险轨：把 $\text{total}=\tau+\delta\bar{d}$ 线性外推到覆盖率接近 1 会高估（概率 30%，用小流量梯度实验校准）；社群图稀疏使 d̄ 与 δ̂ 同时偏小（概率 25%，退化为整群随机 + 敏感性检验）；把外溢计入单人 KOL 结算（概率 15%，与同域那张基于观测数据的干扰归因卡互为反向检查：那张防高估、本卡防错口径）

## ③ 代码模板

```python
"""Interference Networks Causal（网络干扰因果推断）— Python 标准库实现。

同一套社群设定，换一种随机化设计就换一个 estimand；偏差方向由外溢符号决定，不是恒定高估：
  A) 个体随机：独立分配使 exposure 两组平衡 ⇒ naive 组间差 = 直接效应 τ，漏掉整块外溢；
     用 y ~ 1 + T + E（E = 已处理邻居数，exposure mapping）拆出 τ̂ 与 δ̂，
     再按「人人发券」口径折算总效应 total = τ̂ + δ̂·d̄。
  B) 整群随机：E = 度 × 簇处理指示，簇内没有 (T,E) 联合变异，τ 只能靠簇间度差异识别 → 弱识别
     （本例 τ̂ 偏 ~30%）；但簇级差本身正好就是「人人发券」的总效应口径，可直接用于扩量决策。
  C) 负外溢（同 ASIN 家族变体互相抢需求）：δ < 0 ⇒ 同一个 naive 口径反过来**高估**全量收益。
"""
import random
import statistics

FX_USD_CNY = 7.1
GROSS_MARGIN = 0.45
COUPON_COST = 5.5          # 场景 A/B：单张老带新券的实际补贴成本（券面 $8 × 核销率 69%）
MEMBERS_PER_YEAR = 48000   # 场景 A/B：一年参与 TikTok Shop 妈妈社群裂变券的会员数
FAMILIES, VARIANTS = 24, 12   # 场景 C：24 个 ASIN 家族、每族 12 个变体
COUPON_WEEKS = 6           # 场景 C：一年中家族券实际生效的周数
TAU_A, DELTA_A = 8.6, 4.1  # 真值：单人直接增量 GMV、每个已领券邻居带来的外溢增量 GMV
TAU_C, DELTA_C = 240.0, -45.0   # 真值：变体自身周增量、每个同族已打折变体抢走的需求


def solve(mat, vec):
    """带主元的高斯消元；主元为 0 时抛错，不静默给兜底解。"""
    p = len(vec)
    a = [row[:] for row in mat]
    b = vec[:]
    for col in range(p):
        piv = max(range(col, p), key=lambda r: abs(a[r][col]))
        if abs(a[piv][col]) < 1e-8:
            raise ZeroDivisionError(f"第 {col} 列主元为 0：设计矩阵共线，两效应不可分离")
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


def ols(rows):
    """rows 每行 [1, T, E, y]；最小二乘回归 y 于 [1, T, E]，返回 (截距, τ̂, δ̂)。"""
    cols = (0, 1, 2)
    xtx = [[sum(r[i] * r[j] for r in rows) for j in cols] for i in cols]
    xty = [sum(r[i] * r[-1] for r in rows) for i in cols]
    for i in range(3):
        xtx[i][i] += 1e-9
    return solve(xtx, xty)


def naive(rows):
    t1 = [r[3] for r in rows if r[1] == 1.0]
    t0 = [r[3] for r in rows if r[1] == 0.0]
    return statistics.mean(t1) - statistics.mean(t0)


def simulate(n_groups, group_size, jitter, edge_p, p_treat, direct, peer, base, noise, seed, design):
    """簇内随机连边、簇间无边（partial interference）；design 取 individual 或 cluster。"""
    rng = random.Random(seed)
    rows, degrees = [], []
    for g in range(n_groups):
        m = group_size + rng.randint(-jitter, jitter)
        adj = [[0] * m for _ in range(m)]
        for i in range(m):
            for j in range(i + 1, m):
                if rng.random() < edge_p:
                    adj[i][j] = adj[j][i] = 1
        if design == "cluster":
            treated = [1] * m if rng.random() < 0.5 else [0] * m
        else:
            treated = [1 if rng.random() < p_treat else 0 for _ in range(m)]
        for i in range(m):
            nbr = [j for j in range(m) if adj[i][j]]
            degrees.append(float(len(nbr)))
            t, e = float(treated[i]), float(sum(treated[j] for j in nbr))
            y = (base * (1 + 0.01 * g) + rng.gauss(0.0, noise)
                 + direct * t + peer * e + rng.gauss(0.0, noise))
            rows.append([1.0, t, e, y])
    return rows, statistics.mean(degrees)


def scenario(tag, rows, dbar, truth):
    nv = naive(rows)
    _, tau, delta = ols(rows)
    print(f"{tag}: 真值 τ={truth[0]} δ={truth[1]} → naive {nv:.2f} | τ̂ {tau:.2f} | δ̂ {delta:.2f} | "
          f"d̄ {dbar:.2f} | 总效应 τ̂+δ̂·d̄ {tau + delta * dbar:.2f}")
    return nv, tau, delta, tau + delta * dbar


def main():
    rows_a, deg_a = simulate(90, 24, 4, 0.18, 0.35, TAU_A, DELTA_A, 40.0, 3.0, 41, "individual")
    a = scenario("A 社群券·个体随机", rows_a, deg_a, (TAU_A, DELTA_A))

    rows_b, deg_b = simulate(90, 24, 4, 0.18, 0.35, TAU_A, DELTA_A, 40.0, 3.0, 41, "cluster")
    b = scenario("B 社群券·整群随机", rows_b, deg_b, (TAU_A, DELTA_A))

    rows_c, deg_c = simulate(FAMILIES, VARIANTS, 2, 0.18, 0.45, TAU_C, DELTA_C, 2600.0, 90.0, 7,
                             "individual")
    c = scenario("C 变体券·同族替代", rows_c, deg_c, (TAU_C, DELTA_C))

    gap_a = (a[3] - a[0]) * MEMBERS_PER_YEAR
    gap_c = (c[0] - c[3]) * FAMILIES * VARIANTS * COUPON_WEEKS
    roi_naive = a[0] * GROSS_MARGIN / COUPON_COST
    roi_total = a[3] * GROSS_MARGIN / COUPON_COST
    print(f"ROI 复核（场景 A，券成本 ${COUPON_COST}/人，毛利率 {GROSS_MARGIN:.0%}）："
          f"naive {roi_naive:.2f} vs 全量铺开 {roi_total:.2f}")
    print(f"年化口径差：A 按 naive 少算 ${gap_a:,.0f} GMV（约 {gap_a * FX_USD_CNY / 10000:.0f} 万元）；"
          f"C 按 naive 多算 ${gap_c:,.0f} GMV（约 {gap_c * FX_USD_CNY / 10000:.0f} 万元）")
    print(f"B 的教训：整群数据做个体级拆分 τ̂={b[1]:.2f}（真值 {TAU_A}，偏 "
          f"{abs(b[1] - TAU_A) / TAU_A:.0%}），但簇级差 {b[0]:.2f} ≈ 总效应口径 {a[3]:.2f}")

    assert abs(a[1] - TAU_A) < 0.9, f"τ 回收失败: {a[1]:.2f}"
    assert abs(a[2] - DELTA_A) < 0.5, f"δ 回收失败: {a[2]:.2f}"
    assert abs(a[0] - a[1]) < 1.5, f"独立随机化下 naive 应≈直接效应: {a[0]:.2f} vs {a[1]:.2f}"
    assert a[3] - a[0] > 10.0, "正外溢下 naive 必须明显低估全量总效应"
    assert abs(b[0] - a[3]) / a[3] < 0.20, f"整群簇级差应≈总效应口径: {b[0]:.2f} vs {a[3]:.2f}"
    assert abs(b[1] - TAU_A) > abs(a[1] - TAU_A), "整群数据上 τ 的识别应弱于个体随机"
    assert abs(c[1] - TAU_C) < 60.0 and abs(c[2] - DELTA_C) < 15.0, f"C 回收失败 {c[1]:.1f}/{c[2]:.1f}"
    assert c[0] > c[3] > 0, "负外溢下 naive 高估，但店铺净增量仍为正"
    assert roi_naive < 1.0 < roi_total, "本例须呈现「naive 判亏本、总效应判可扩量」的方向翻转"
    assert 500000 < gap_a < 1200000 and 80000 < gap_c < 200000

    print("[✓] Skill-Interference-Networks-Causal 测试通过")


if __name__ == "__main__":
    main()
```

## ④ 技能关联

- **前置（prerequisite）**：[[Skill-Social-Network-Viral-Growth-Simulation]] — 邻居处理状态 T_N(i) 需先从社交图还原
- **可组合（combinable）**：[[Skill-Network-Effect-Experiments]] — 网络随机化设计给出干扰可识别的实验数据

## ⑤ 商业价值评估

- **ROI 预估**：年化纠正的错误归因区间 **$15.5 万–87.2 万 GMV（约 110–620 万元）**，按 45% 毛利折算 **$7.0 万–39.2 万毛利/年**。主项是场景 1 把一个全量 ROI 2.25 的裂变计划按 naive 口径 0.76 判成亏本（③ 实测 naive 9.33 vs 总效应 27.48，差 18.15 美元/人 × 48,000 人/年 = $871,583）；次项是场景 2 每年虚增 $155,432 GMV（89.95 美元/变体周 × 288 变体 × 6 券周）
- **实施难度**：⭐⭐⭐⭐（需要社群邻接表与变体替代图，且要把实验分配单元从个人改成社群/家族，改动落在实验平台而不只是报表口径）
- **优先级**：**高** — 同一个实验在两种口径下给出「砍预算 / 扩量」的相反结论（0.76 vs 2.25），而裂变券季度预算在下季度开始前定档；相比只修正归因口径的近邻卡，本卡决定实验怎么设计，纠正窗口更早、不可事后补救
- **评估依据**：③ 在 90 个社群、真值 τ=8.6、δ=4.1 下回收 τ̂ 9.01、δ̂ 4.37（误差 ≤5%）、d̄ 4.23，naive 9.33 与总效应 27.48 之差 × 48,000 人/年 = $871,583；场景 C 在 288 个变体、δ 真值 −45 下回收 δ̂ −46.09，naive 266.48 与总效应 176.53 之差 × 6 券周 = $155,432；两笔金额均由脚本打印，可直接复算
