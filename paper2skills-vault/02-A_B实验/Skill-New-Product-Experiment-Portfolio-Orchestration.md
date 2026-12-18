---
title: New Product Experiment Portfolio Orchestration — 新品实验组合编排
doc_type: knowledge
module: 02-A_B实验
topic: new-product-experiment-portfolio-orchestration
status: stable
created: 2026-12-17
updated: 2026-12-17
owner: self
source: arxiv:2605.26990
expert_seats: [AGT-008, AGT-035, AGT-024]
roadmap_phase: phase4
---

# Skill Card: New Product Experiment Portfolio Orchestration — 新品实验组合编排

> **论文**：Constrained Bayesian Experimental Design via Online Planning（COPEx），ICML 2026（43rd, Seoul；PMLR 306），24 页 9 图，代码 https://github.com/yujiag21/COPEx
> **arXiv**：2605.26990 | **桥梁**：02-A_B实验 ↔ 06-增长模型 ↔ 04-供应链 | **席位**：`AGT-008`, `AGT-035`, `AGT-024` | **承接缺口**：D-60 `SKILL-AGT-008-02`（只有单实验方法、无实验组合层，BVS-02 新品证据工厂起点）
> **反直觉来源**：CES 预算任务（Table 1，B_total=100，100 runs，95% CI）上 myopic 变体累计 EIG 5.26±0.39，加一步规划（H=1）升到 7.03±0.55；但规划到 H=3 反跌回 6.36±0.59，每设计耗时从 19.47±1.90 涨到 28.81±2.03 秒。近零耗时的 ALINE（0.07±0.01 秒）只有 4.46±0.21，因为它不在测试期优化全局预算。
> **业务桥**：既有卡回答"单个实验怎么设计、何时停"；新品季真正的问题是几十条候选线抢一份固定实验预算——先跑哪个、跑几步、何时停投，这是组合层资源分配，不是单实验统计设计。

## ① 算法原理

**实证锚点**：预算使实验互为机会成本——先跑贵的那个会砍掉后面整条信息链。COPEx 把设计序列写成带约束状态的有限时域动态规划：状态 = 历史 D_{t-1} + 约束状态 z_t（含剩余预算 b_t 与上一个设计），奖励 EIG，转移 b_{t+1}=b_t−c(x, ẑ_t)、‖x_t−x_{t-1}‖≤δ，预算耗尽即 campaign 终止。

**数学直觉**：Bellman 递归（Eq.4）被 H 步 scenario tree 展开为一次性优化（Eq.5）——每层采 m 个 fantasy 结果，摊销 posterior q_φ（MDN，Eq.6）做快速信念更新与幻想采样，无约束策略 π_ψ 只当 warm-start；固定 base noise 后用 SLSQP 解整棵树（Eq.9），只执行根设计、下一步重规划（receding horizon）。深度收益有上界 ε_trunc(H) ≤ Σ_{ℓ=H+1} γ^ℓ R_max，而后验偏差按 ε_post(H)=O(H·ε_φ) 沿 rollout 复利（App. A.5），所以最优 H 很浅：推荐 H∈{0,…,3}、m∈{1,2}。

**关键假设与迁移**：需可采样似然与共训的 q_φ；c(x) 与 δ 必须业务可读；约束一变就要重算，摊销策略不免费。母婴映射：候选新品实验 = 设计 x，c(x) = 实验点投入，δ = 转向幅度上限，b = 当季实验预算。

**实测锚点（首屏数字的含义）**：
CES 预算任务（Table 1，B_total=100、100 runs、95% CI）累计 EIG：myopic `5.26±0.39` → H=1 `7.03±0.55` → H=3 `6.36±0.59`；每设计耗时从 `19.47±1.90` 涨到 `28.81±2.03` 秒；ALINE `0.07±0.01` 秒、EIG 仅 `4.46±0.21`。

## ② 母婴出海应用案例

### 场景1：新品季实验组合排序

- **业务问题**：当季 100 个实验点预算对 6 条候选线（奶瓶、学饮杯、吸奶器、辅食机、婴儿监视器、待产包），按单实验贪心先跑信息最大的贵实验，剩余预算被位移约束卡在邻近区域，两条线整季拿不到结论。
- **预期产出**：一张带成本与剩余预算的有序实验队列，每步标 继续/转向/停止；本卡 fixture 里 H=1 相对 myopic 的累计增益 2.72→3.35，每单位已花预算的信息 0.0299→0.0457（假设口径，非生产事实）。
- **三轨验证**：成本上复用现有实验点台账、不新增数据源；合规上只改内部排期、不动平台政策；风险是跨品信息迁移强度估偏会让排序退化，须先用 2 个历史季回测校准迁移尺度。

### 场景2：新市场上架前的证据编排

- **业务问题**：新国家上线前认证送检、尺码实测、Listing 本地化三类实验成本差数倍且互相占用窗口，先押最贵的认证会让另两项在上市窗口内来不及做，准入判断停在"疑似可行"。
- **预期产出**：以窗口预算与阶段位移为约束的继续/转向/停止队列；"停止"指预算或可行集耗尽，不等于项目失败，而是证据边界已到、需回 C-021 重新立项。
- **三轨验证**：成本上并入 BVS-04 准入台账；合规上只交付带适用范围的准入判断，法定签署仍由真人；风险是 c(x) 未与渠道准入清单（AGT-024）对齐，队列不可执行。

## ③ 代码模板

```python
import math, random

# 锚点 arXiv:2605.26990 §3.1(b_{t+1}=b_t-c(x)、‖x_t-x_{t-1}‖≤δ、预算耗尽即终止)、§3.2(Eq.5 scenario
# tree 展开 Bellman 递归)、§3.4(解整棵树、只执行根设计后重规划)。参数为母婴新品假设口径；论文参照
# Table 1(B_total=100：myopic 5.26±0.39 / H=1 7.03±0.55 / H=3 6.36±0.59，耗时 10.05/19.47/28.81s)。
EPS_PHI, L_SCALE, LAM, INIT_POS, M = 0.30, 0.35, 0.35, 0.5, 2   # ε_φ / 跨品迁移尺度 / 决策权重 / z1 / fantasy 分支
CANDS = [{"name": n, "pos": p, "cost": c, "sd": s, "mu": 0.0, "sp": 1.0} for n, p, c, s in [
    ("奶瓶-主图场景化", 0.45, 12, 0.60), ("学饮杯-价格档切换", 0.62, 20, 0.80),
    ("吸奶器-静音卖点", 0.30, 34, 0.70), ("辅食机-组合装", 0.15, 45, 0.90),
    ("婴儿监视器-Listing改写", 0.80, 16, 0.55), ("待产包-订阅制试点", 0.95, 28, 1.10)]]

def util(c, depth):
    """节点效用 = 高斯 EIG 0.5·log(1+σ²/σ_obs²)（深层按 ε_post(H)=O(H·ε_φ) 膨胀）+ 决策权重"""
    return 0.5 * math.log(1 + c["sp"] ** 2 / c["sd"] ** 2) * (1 + EPS_PHI * depth) + LAM * abs(c["mu"])

def observe(cands, x, obs, bias=0.0):
    """执行 x 得 obs：联合正态条件化，邻近品信念同步收缩；bias 即 q_φ 的传递性高估"""
    vx, out = x["sp"] ** 2 + x["sd"] ** 2, []
    for c in cands:
        k = math.exp(-abs(c["pos"] - x["pos"]) / L_SCALE) * c["sp"] * x["sp"] * (1 + bias)
        out.append({**c, "mu": c["mu"] + k * (obs - x["mu"]) / vx,
                    "sp": math.sqrt(max(c["sp"] ** 2 - k * k / vx, 1e-4))})
    return out

def plan(cands, budget, prev, depth, H, delta, rng, nodes):
    """Eq.5 树搜索，返回 (树值, 根设计)；H=0 即 myopic；nodes 记在线规划展开节点数"""
    feas = [c for c in cands if c["cost"] <= budget + 1e-9 and abs(c["pos"] - prev) <= delta]
    if not feas:
        return 0.0, None
    nodes[0] += 1
    if H <= 0:
        return max(((util(x, depth), x) for x in feas), key=lambda t: t[0])
    scored = []
    for x in feas:
        roll = 0.0
        for _ in range(M):                                    # fantasy 分支
            obs = rng.gauss(x["mu"], math.hypot(x["sp"], x["sd"]))
            kid = [c for c in observe(cands, x, obs, EPS_PHI) if c["name"] != x["name"]]
            roll += plan(kid, budget - x["cost"], x["pos"], depth + 1, H - 1, delta, rng, nodes)[0]
        scored.append((util(x, depth) + roll / M, x))         # γ=1（App. A.5 口径）
    return max(scored, key=lambda t: t[0])

def orchestrate(cands, B_total, H, delta, seed):
    """§3.4 receding horizon：解树→执行根实验→观测→重规划。继续=组合与贪心同选，
    转向=组合层重排了顺序（预算/位移耦合），停止=无可行实验"""
    rng, nodes, state = random.Random(seed), [0], [dict(c) for c in cands]
    budget, prev, queue, eig_sum = float(B_total), INIT_POS, [], 0.0
    while state:
        _, greedy = plan(state, budget, prev, 0, 0, delta, rng, [0])
        if greedy is None:
            break
        root = greedy if H <= 0 else plan(state, budget, prev, 0, H, delta, rng, nodes)[1]
        obs = rng.gauss(root["mu"], math.hypot(root["sp"], root["sd"]))
        nxt = observe(state, root, obs)
        eig_sum += (sum(.5 * math.log(c["sp"] ** 2) for c in state) - sum(.5 * math.log(c["sp"] ** 2) for c in nxt)
                    + LAM * abs(root["mu"] - next(c["mu"] for c in nxt if c["name"] == root["name"])))
        budget -= root["cost"]
        queue.append({"step": len(queue) + 1, "exp": root["name"], "cost": root["cost"], "left": round(budget, 2),
                      "action": "继续" if root["name"] == greedy["name"] else "转向"})
        state = [c for c in nxt if c["name"] != root["name"]]
        prev = root["pos"]
    queue.append({"step": len(queue) + 1, "exp": "-", "cost": 0, "action": "停止", "left": round(budget, 2)})
    return {"eig": eig_sum, "nodes": nodes[0], "queue": queue, "left": budget}

if __name__ == "__main__":
    B, D = 100, 0.30                                            # Table 1 的 B_total=100 口径
    R = {H: [orchestrate(CANDS, B, H, D, s) for s in range(1, 21)] for H in (0, 1, 3)}
    g = lambda H, k: sum(r[k] for r in R[H]) / 20
    q1 = R[1][6]["queue"]
    pos = [INIT_POS] + [next(c["pos"] for c in CANDS if c["name"] == x["exp"]) for x in q1[:-1]]
    assert sum(x["cost"] for x in q1) <= B and all(abs(b - a) <= D + 1e-9 for a, b in zip(pos, pos[1:])), "预算/位移超约束"
    assert q1[-1]["action"] == "停止" and any(x["action"] == "转向" for x in q1), "队列应以停止收尾"
    assert g(1, "eig") > g(0, "eig"), "lookahead 应优于 myopic"                            # Table 1
    assert g(1, "eig") / (B - g(1, "left")) > g(0, "eig") / (B - g(0, "left")), "每元预算信息应更高"
    # shortcut: fixture 信念近精确故 H=3 仍有增益；论文里 ε_post(H)=O(H·ε_φ) 复利才使 H=3 反跌(App. A.5)
    assert g(3, "nodes") >= 3 * g(1, "nodes") and (g(3, "eig") - g(1, "eig")) / g(1, "eig") < 0.20, "深视域应高成本低边际"

    print(f"平均累计增益(20 seeds)：myopic={g(0,'eig'):.2f}  H=1={g(1,'eig'):.2f}  H=3={g(3,'eig'):.2f}"
          f"；每元信息 {g(0,'eig')/(B-g(0,'left')):.4f}→{g(1,'eig')/(B-g(1,'left')):.4f}；节点数 {g(1,'nodes'):.0f}→{g(3,'nodes'):.0f}")
    print("\n".join(f"  step{x['step']} [{x['action']}] {x['exp']} cost={x['cost']} left={x['left']}" for x in q1))
    print("[✓] 新品实验组合编排测试通过")
```

## ④ 技能关联

- **互补（单实验层 ↔ 组合层）**：[[Skill-BCCB-Causal-Bandits]]、[[Skill-Adaptive-Experiment-Design]] 管一条实验内部的流量与停止；本卡管多条实验之间先买哪一条——这是 D-60 `SKILL-AGT-008-02` 与它们的分界。
- **上游（成本与判据输入）**：[[Skill-Power-Analysis-Sample-Size]] 给出每个候选实验的最小成本 c(x)；[[Skill-Sequential-AB-Testing]] 给出队列中单步的停止判据。
- **下游（结论落点）**：[[Skill-New-Product-Opportunity-Mining]] 提供候选池；[[Skill-Real-Options-Product-Launch-Timing]] 把"继续"结论转成放量与备货时机。
- **同构方法**：[[Skill-Multi-SKU-Procurement-Budget-Allocation]] 同为预算约束下的分配，差别在实验价值按信息而非利润计价。

## ⑤ 商业价值评估

- **ROI 预估（业务假设，非生产事实）**：按每季 6 条候选线、100 实验点预算计，若"每元预算信息"提升约 50%（fixture 0.0299→0.0457），等价于同预算下多产出 1–2 条可下结论的新品证据链；少押错一条线（单线试点备货 5–8 万元）即可覆盖在线规划的算力成本（H=1 每设计约 20 秒量级）。
- **实施难度**：⭐⭐⭐☆☆；算法本身不重，成本在实验台账把 c(x) 与实验间可迁移性结构化，以及信念模型需历史实验回测校准。
- **优先级**：⭐⭐⭐⭐☆；BVS-02 主责席 AGT-008 的起点件，候选线多于 4 条且实验预算受限的场景优先落地。
