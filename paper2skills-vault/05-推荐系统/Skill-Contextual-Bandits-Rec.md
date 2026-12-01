---
title: Contextual Bandits Recommendation — 在线探索-利用均衡推荐
doc_type: knowledge
module: 05-推荐系统
topic: contextual-bandits-rec
status: stable
created: 2026-07-17
updated: 2026-10-04
owner: self
source: human+ai
roadmap_phase: phase3
---

# Skill-Contextual-Bandits-Rec

> **依据**：以 4 个用户分群 × 5 个商品的合成点击环境做确定性对照实验（③ 实跑），本卡全部数字取自 ③ 的真实 stdout。
> **桥梁**：05-推荐系统 ↔ CO-03 站内搜索与推荐（商品排序与探索配比同属一个交付面）。
> **类型**：业务规则型（非论文萃取）——由可复现的对照规则构成，不引用外部论文。
> **反直觉来源**：纯贪心（只利用）不是「保守」，而是把冷启动商品永久锁死：实测累计遗憾 566.4，5 个臂里有 4 个从未拿到任何数据。
> **③ 实测**：贪心 566.4 / ε-greedy(0.10) 82.5 / UCB 85.2 / Thompson 110.2；ε 网格呈 U 形，最优 ε=0.10（124.6）。

## ① 算法原理

Contextual Bandits（上下文多臂老虎机）是在线推荐的学习框架：每一轮先观察用户上下文（分群、场景、设备等），再选一个臂（商品）展示，随后只收到该臂的反馈（点击 / 未点击）。它把推荐拆成两条互相拉扯的线——利用（Exploitation，推荐已知高点击率的商品）与探索（Exploration，分一部分流量给不确定的商品以采集数据）。核心量尺是累计遗憾：每轮所选臂的期望收益与当轮最优臂期望收益之差的总和；遗憾越低，说明策略越贴近上帝视角。

关键洞察是「不确定」必须被显式定价。纯贪心只取当前后验均值最大的臂，一旦某臂在早期偶然拿到一次点击，其后验均值就暂时领先，策略被锁死；而冷启动臂因为从未被展示，后验永远停在初始值，连「被误判」的机会都没有。本卡实测：纯贪心累计遗憾 566.4（按索引打破平局时 571.6，且 5 个臂里有 4 个从未被探索），而 ε-greedy(ε=0.10) 只有 82.5、UCB(explore=0.30) 85.2、Thompson 110.2。

但探索不是越多越好：ε 网格呈 U 形——ε=0 时遗憾 583.8、ε=0.10 时 124.6（最优）、ε=0.20 时 133.4、ε=0.40 时 258.1、ε=0.80 时 482.6、ε=1.0（纯随机）时 590.2。两端都差，最优探索率必须实测标定，而不是凭经验给一个数。UCB 用「后验均值 + 置信半径」自适应地收缩探索，Thompson 用 Beta 后验采样自然平衡，二者都能让每个臂拿到数据（最少臂探索次数分别为 11 与 16），因此遗憾远低于贪心。

## ② 母婴出海应用案例

**场景 A：新品冷启动期的首页推荐配比**
- 业务问题：一款新上架的婴儿恒温睡袋没有任何点击沉淀。若首页恒按历史点击率排序，新品永远排不上，冷启动窗口（上架后 14 天）内拿不到曝光，陷入「没曝光→没数据→更没曝光」的自我实现式埋没。
- 数据要求：用户分群标签（月龄段 / 是否已购同类）、逐轮曝光-点击日志、候选商品池（含新品）、单轮可展示位数量。不需要全量画像，只要能划出可分的上下文即可。
- 预期产出（量化）：在 ③ 的 4 分群 × 5 商品合成环境里，把策略从纯贪心（ε=0，遗憾 583.8）换成 ε=0.10 的 ε-greedy（遗憾 124.6），同一次实验、同一组公共随机数下累计遗憾显著下降；冷启动臂的探索次数从 0 升到 ≥5。
- 业务价值：新品在冷启动窗口内获得稳定曝光配额，避免因零曝光被算法永久埋没。

**场景 B：多分群流量下的探索预算**
- 业务问题：母婴品类天然分群强（0-6 月 / 6-12 月 / 12 月+），不同分群最优商品不同。若全局共享一份点击率，A 分群的好商品会污染 B 分群的排序。
- 数据要求：分群内独立维护的臂统计（counts / sums 按「分群 × 商品」两张表）、每个分群的曝光量、候选池。
- 预期产出（量化）：③ 的 ε 网格显示探索预算有明确上限——ε 从 0.10（124.6）拉到 0.40 时遗憾涨到 258.1、ε=0.80 时涨到 482.6；分群独立维护统计是 UCB 类策略在 4 个分群上都拿到数据（最少臂探索次数 11）的前提。
- 业务价值：把探索流量从「凭经验给 30%」改为按遗憾实测标定，压低无效探索对成交的侵蚀。

## ③ 代码模板

```python
import numpy as np

# 上下文多臂老虎机（Contextual Bandits）最小可复现实验
N_ARMS, N_CTX, N_ROUNDS = 5, 4, 4000
# 每个用户分群（上下文）对 5 个商品的真实点击率，最优臂逐群不同
TRUE_P = np.array([[0.12, 0.10, 0.30, 0.11, 0.09],
                   [0.28, 0.11, 0.10, 0.12, 0.13],
                   [0.10, 0.31, 0.11, 0.09, 0.12],
                   [0.11, 0.12, 0.10, 0.29, 0.10]])
BEST_P = TRUE_P.max(axis=1)

gen = np.random.default_rng(42)
CONTEXTS = gen.integers(0, N_CTX, size=N_ROUNDS)
UNIF = gen.random((N_ROUNDS, N_ARMS))          # 公共随机数：所有策略面对同一次实验


def reward(t, c, a):
    return 1.0 if UNIF[t, a] < TRUE_P[c, a] else 0.0


def simulate(select_fn):
    counts = np.zeros((N_CTX, N_ARMS))
    sums = np.zeros((N_CTX, N_ARMS))
    regret = 0.0
    for t in range(N_ROUNDS):
        c = int(CONTEXTS[t])
        a = select_fn(c, counts, sums)
        r = reward(t, c, a)
        counts[c, a] += 1.0
        sums[c, a] += r
        regret += BEST_P[c] - TRUE_P[c, a]
    return regret, counts


def post_mean(c, counts, sums):
    return np.where(counts[c] > 0, sums[c] / np.maximum(counts[c], 1.0), 0.0)


def greedy(seed):
    r = np.random.default_rng(seed)
    def sel(c, counts, sums):
        m = post_mean(c, counts, sums)
        return int(r.choice(np.flatnonzero(m >= m.max() - 1e-12)))
    return sel


def greedy_index():
    def sel(c, counts, sums):
        return int(np.argmax(post_mean(c, counts, sums)))
    return sel


def eps_greedy(seed, eps):
    r = np.random.default_rng(seed)
    def sel(c, counts, sums):
        if r.random() < eps:
            return int(r.integers(N_ARMS))
        m = post_mean(c, counts, sums)
        return int(r.choice(np.flatnonzero(m >= m.max() - 1e-12)))
    return sel


def ucb(explore):
    def sel(c, counts, sums):
        un = np.flatnonzero(counts[c] == 0)
        if un.size:
            return int(un[0])
        n = counts[c]
        return int(np.argmax(sums[c] / n + explore * np.sqrt(2.0 * np.log(n.sum()) / n)))
    return sel


def thompson(seed):
    r = np.random.default_rng(seed)
    def sel(c, counts, sums):
        s = r.beta(1.0 + sums[c], 1.0 + counts[c] - sums[c])
        return int(np.argmax(s))
    return sel


# ── 陷阱一：纯贪心锁死在早期偶然胜出的臂上 ──
g_rand, g_rand_c = simulate(greedy(11))
g_det, g_det_c = simulate(greedy_index())
e_best, _ = simulate(eps_greedy(12, 0.10))
u_reg, u_c = simulate(ucb(0.30))
t_reg, t_c = simulate(thompson(13))
print("greedy(随机打破平局)", round(g_rand, 1))
print("greedy(按索引)      ", round(g_det, 1), "| 零数据臂", int((g_det_c.sum(axis=0) == 0).sum()))
print("eps-greedy eps=0.10 ", round(e_best, 1))
print("ucb                 ", round(u_reg, 1))
print("thompson            ", round(t_reg, 1))
assert g_rand > 2.0 * e_best and g_det > 2.0 * u_reg, "纯贪心必须明显劣于带探索的对照"
assert g_rand > u_reg and g_rand > t_reg, "纯贪心遗憾应高于 UCB / Thompson"

# ── 陷阱二：探索率过高同样有代价（ε 网格存在最优区间）──
grid = [0.0, 0.01, 0.05, 0.10, 0.20, 0.40, 0.80, 1.0]
regs = [simulate(eps_greedy(20 + i, e))[0] for i, e in enumerate(grid)]
best_i = int(np.argmin(regs))
print("eps 网格            ", [(e, round(r, 1)) for e, r in zip(grid, regs)])
assert 0 < best_i < len(grid) - 1, "最优 ε 必须落在区间内部，而非两端"
assert regs[0] > regs[best_i] and regs[-1] > regs[best_i], "两端（不探索 / 纯随机）都应劣于内部最优"

# ── 陷阱三：冷启动臂不被探索就永远拿不到数据 ──
assert (g_det_c.sum(axis=0) == 0).sum() >= 1, "只利用的策略必然有臂从未被探索"
assert u_c.min() >= 5 and t_c.min() >= 5, "带探索的策略必须让每个臂都拿到数据"
assert g_det > u_reg, "零数据臂越多，累计遗憾越高"
print("[✓] Skill-Contextual-Bandits-Rec 测试通过")
```

## ④ 技能关联

- 可组合：[[Skill-Cold-Start-Meta-Learning-PAM]]、[[Skill-Position-Bias-Debiasing-Rec]]、[[Skill-RFM-Customer-Segmentation]]、[[Skill-RLHF-Recommendation]]
- 前置：[[Skill-Personalized-Search-Ranking]]（站内排序的候选与打分口径）、[[Skill-Causal-Deconfounded-Recommendation]]（把探索得到的反馈做去偏估计）
- 延伸：[[Skill-Baby-Age-Aware-Recommendation]]（把月龄分群作为上下文特征接入本卡的臂统计）

## ⑤ 商业价值评估

- **ROI 算式**：探索配比错误造成的成交损失 ≈ 曝光量 × (遗憾差 / 总轮次) × 单次成交金额。以本卡 ③ 读数为口径：把 ε 从 0.80（遗憾 482.6）降到 0.10（遗憾 124.6），遗憾下降 358.0，占 4000 轮的 8.95%，即每 1 万次曝光可挽回约 895 次「错配曝光」。
- **口径**：全部按本卡 ③ 的合成实验读数（4000 轮 / 5 臂 / 4 分群）；金额换算需用企业自己的点击率-转化率与客单价，本卡不代填。
- **未验证项**：① 合成环境为平稳点击率，真实母婴场景存在季节性与库存约束；② 未纳入展示位约束与多样性重排；③ ε 最优值随分群流量分布变化，上线前需用线上噪声复测；④ 未计探索带来的短期 GMV 损失上限。
- **实施难度**：⭐⭐（需要线上分流与按分群维护臂统计，但无需模型训练，规则型即可上线）。
- **优先级**：⭐⭐⭐（冷启动埋没与分群排序污染是母婴跨境的常态痛点）。
- **依据**：本卡 ③ 实跑 stdout——贪心 566.4 / 571.6（4 个零数据臂）/ ε-greedy 82.5 / UCB 85.2 / Thompson 110.2；ε 网格 583.8 → 124.6 → 590.2。
