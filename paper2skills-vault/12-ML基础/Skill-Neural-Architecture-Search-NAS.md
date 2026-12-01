---
title: Neural Architecture Search (NAS) — 轻量神经网络自动设计（母婴电商边缘部署）
doc_type: knowledge
module: 12-ML基础
topic: neural-architecture-search-nas
status: stable
created: 2026-07-17
updated: 2026-10-05
owner: self
source: human+ai
roadmap_phase: phase3
---

# Skill-Neural-Architecture-Search-NAS

> **依据**：NAS 把「架构」当作可搜索对象，在给定延迟/参数量约束下自动寻找更优结构；本卡按业务规则型重建，用解析代价模型替代真实训练来暴露选型规则。
> **桥梁**：12-ML基础 ↔ CVS-02 知识与Skill供应（方法基础件）。
> **类型**：业务规则型（非论文萃取）。
> **反直觉来源**：参数量是最常用的 NAS 代理指标，但它忽略输入分辨率与深度串行开销。按参数量选出的「最省」架构在真机精度上明显落后（0.6272 vs 0.8175，排序 spearman = −0.7531），即代理几乎把好坏判反。
> **③ 实测**：代理选 w16/d1/r128（0.272KB、5.71ms、0.6272）；真机选 w32/d2/r224（21.06ms、0.8175）；预算 600 下随机搜索评估 30 次 vs 权重共享 480 次，可比 = False。

## ① 算法原理

核心思想：手工设计神经网络架构依赖专家经验与反复试错，NAS 把「架构」当成可搜索的对象，在给定延迟/参数量约束下自动寻找更优结构。早期 NAS 需要为每个候选从头训练，成本以千 GPU 日计；现代 NAS（如 Once-for-All、EfficientNet 一族）用权重共享（超网一次训练、子网免训练评估）把搜索成本压到可接受量级。

本卡按业务规则型重建，重点是三条可被检验的选型规则，而不是复刻某一篇论文。

**第一，代理指标不是目标本身。** NAS 常用参数量、FLOPs 等廉价代理来减少评估次数，但代理与真机表现可以排序不一致。③ 用解析代价模型实测：把参数量当代理时选出的「最省」架构是 w16/d1/r128（0.272KB、真机延迟 5.71ms、真机精度 0.6272）；而在 22ms 延迟预算内真机精度最高的却是 w32/d2/r224（21.06ms、精度 0.8175）。两者不仅不是同一个架构，代理与真机精度的排序相关系数 spearman 为 −0.7531，即代理几乎把好坏判反了。根因是参数量只看宽度与深度、完全忽略分辨率，而分辨率以平方进入真机容量与延迟。

**第二，约束可以可选，但必须可满足。** 搜索必须先在候选空间里做可行性判定：若约束条件在整个空间内无解，正确行为是判 INFEASIBLE_CONSTRAINT 并返回空，而不是回退给出「最接近」的那一个。③ 实测：延迟 ≤22ms 时可行架构 45 个（status=OK）；而参数量 ≤0.05KB 时可行数为 0，status=INFEASIBLE_CONSTRAINT、choice=None。若写成最近邻兜底，它会静默返回一个根本不合约束的架构，把「无解」伪装成「有解」。

**第三，搜索成本必须计入。** 随机搜索每个候选都要从头训练，权重共享只训一次超网、之后子网评估近乎免费。③ 在预算 600 下实测：随机搜索只能评估 30 个架构，权重共享可评估 480 个。两者评估次数不同，因此「谁找到的架构更好」在没有共同成本基准时不可比（comparable_by_cost=False）——把两种搜索法放在同一张对比表里却不标成本，是最常见的误读来源。

关键假设：解析代价模型只捕捉量级与趋势，不等于真机基准；真机精度用容量饱和曲线近似，未含数据分布与训练配方差异。若把本卡的选型当作放行依据，必须先在目标设备与数据集上重测。

## ② 母婴出海应用案例

**场景 A：母婴 App 端侧哭声/睡眠分类。** 团队要在手机端部署一个婴儿哭声与睡眠阶段分类模型，预算约束是单帧推理 ≤22ms。若直接用「参数量最小」当代理选型，会选中 w16/d1/r128 这类极窄浅、且输入分辨率被压到 128 的架构，看起来最省内存（0.272KB），但真机精度只有 0.6272；改为在真机延迟预算内以精度为目标选型，则落到 w32/d2/r224（21.06ms、精度 0.8175）。数据要求：目标机型上的延迟基准 + 验证集精度；量化产出：同一延迟预算下精度提升 19.03 个百分点。

**场景 B：跨境多语言客服意图模型的自动化选型。** 多语言意图分类模型部署在受限推理实例上，需要在一批候选宽度/深度/分辨率组合中自动挑一个。若忽略搜索成本，会觉得「随机搜索也够」；把成本计入后，权重共享式在预算 600 下可评估 480 个候选，而随机搜索只有 30 个，前者才更可能在延迟预算内找到可用架构。数据要求：候选搜索空间定义、每次候选的评估成本口径、统一预算；量化产出：同预算下候选评估量提升 16 倍（480/30）。

## ③ 代码模板

```python
# Skill-Neural-Architecture-Search-NAS —— ③ 代码模板
# 业务规则型：解析代价模型 + 小规模离散搜索模拟（不训练真实网络，不依赖 torch）
import numpy as np

WIDTHS = [16, 24, 32, 48]
DEPTHS = [1, 2, 3, 4]
RESOLUTIONS = [128, 160, 192, 224]
SPACE = [(w, d, r) for w in WIDTHS for d in DEPTHS for r in RESOLUTIONS]

LATENCY_BUDGET_MS = 22.0


def params_proxy(w, d):
    # 代理指标：参数量（KB）。只看宽度与深度，完全忽略输入分辨率。
    return d * (w * w + w) / 1000.0


def real_latency_ms(w, d, r):
    # 真机解析代价模型：FLOPs 吞吐 + 深度串行开销 + 激活显存带宽项。
    flops = d * w * w * r * r / 1e6
    depth_serial = 4.0 * d
    act_mem = 0.6 * (w * r * r) / 1e5
    return flops / 30.0 + depth_serial + act_mem


def true_accuracy(w, d, r):
    # 真机精度：容量饱和曲线，分辨率以平方进入容量。
    capacity = (w / 16.0) * (d / 1.0) * (r / 128.0) ** 2
    return 0.60 + 0.34 * (1.0 - np.exp(-capacity / 12.0))


def proxy_pick(space):
    # 代理只优化参数量（忽略延迟与分辨率），并列时按 (w, d, r) 排序取最小。
    return min(space, key=lambda a: (params_proxy(a[0], a[1]), a[0], a[1], a[2]))


def real_pick(space, budget_ms):
    # 真机选型：在真实延迟预算内取真机精度最高的架构。
    feasible = [a for a in space if real_latency_ms(*a) <= budget_ms]
    return max(feasible, key=lambda a: (true_accuracy(*a), -a[0], -a[1], -a[2]))


def rankdata(vals):
    order = sorted(range(len(vals)), key=lambda i: vals[i])
    ranks = [0.0] * len(vals)
    for pos, idx in enumerate(order):
        ranks[idx] = float(pos)
    return ranks


def spearman(a, b):
    ra, rb = rankdata(a), rankdata(b)
    ra = np.asarray(ra); rb = np.asarray(rb)
    ra = ra - ra.mean(); rb = rb - rb.mean()
    denom = np.sqrt((ra ** 2).sum() * (rb ** 2).sum())
    return float((ra * rb).sum() / denom) if denom > 0 else 1.0


def search(space, constraint):
    # 约束可选的搜索：不可行时必须判 INFEASIBLE_CONSTRAINT，绝不回退到最近邻。
    feasible = [a for a in space if constraint(a)]
    if not feasible:
        return {'status': 'INFEASIBLE_CONSTRAINT', 'choice': None, 'feasible_count': 0}
    best = min(feasible, key=lambda a: (params_proxy(a[0], a[1]), a[0], a[1], a[2]))
    return {'status': 'OK', 'choice': best, 'feasible_count': len(feasible)}


def search_budget(budget, method):
    # 把搜索成本计入：随机搜索每次评估都要从零训练；权重共享只训一次超网。
    full_train_cost = 20.0
    supernet_train_cost = 120.0
    shared_eval_cost = 1.0
    if method == 'random':
        n = int(budget // full_train_cost)
    elif method == 'weight_sharing':
        n = 0 if budget < supernet_train_cost else int((budget - supernet_train_cost) // shared_eval_cost)
    else:
        raise ValueError('unknown method')
    return n


def compare_methods(budget):
    n_rand = search_budget(budget, 'random')
    n_share = search_budget(budget, 'weight_sharing')
    res = {'budget': budget, 'n_random': n_rand, 'n_weight_sharing': n_share}
    # 只有评估次数相同才可比；否则「谁更好」这个结论没有共同成本基准。
    res['comparable_by_cost'] = (n_rand == n_share)
    if n_rand != n_share:
        res['reason'] = 'INCOMPARABLE_COST_BASIS'
    return res


# ---------- 断言 1：「代理指标好」不等于「真机好」 ----------
proxy_best = proxy_pick(SPACE)
real_best = real_pick(SPACE, LATENCY_BUDGET_MS)
proxy_acc = true_accuracy(*proxy_best)
real_acc = true_accuracy(*real_best)
proxy_lat = real_latency_ms(*proxy_best)
real_lat = real_latency_ms(*real_best)

proxy_scores = [params_proxy(a[0], a[1]) for a in SPACE]
real_scores = [true_accuracy(*a) for a in SPACE]
rank_corr = spearman([-s for s in proxy_scores], real_scores)

assert proxy_best != real_best, (
    '代理选型与真机选型不应一致，实际都是 %s' % (proxy_best,))
assert proxy_acc < real_acc, (
    '按参数量代理选出的架构真机精度应更低：proxy=%.4f real=%.4f' % (proxy_acc, real_acc))
assert rank_corr < 0.999, (
    '参数量代理与真机精度的排序不应完全一致，spearman=%.4f' % rank_corr)

# ---------- 断言 2：约束可选，但必须可满足；不可可行时判 INFEASIBLE_CONSTRAINT ----------
feasible_res = search(SPACE, lambda a: real_latency_ms(*a) <= LATENCY_BUDGET_MS)
infeasible_res = search(SPACE, lambda a: params_proxy(a[0], a[1]) <= 0.05)

assert feasible_res['status'] == 'OK', '延迟预算内应存在可行架构'
assert feasible_res['choice'] is not None
assert infeasible_res['status'] == 'INFEASIBLE_CONSTRAINT', (
    '参数量上限 0.05KB 无解，应判 INFEASIBLE_CONSTRAINT，实际 %s' % infeasible_res['status'])
assert infeasible_res['choice'] is None, (
    '不可行时不得返回所谓最接近的架构，实际 %s' % (infeasible_res['choice'],))
# 反证：若写成「返回最近邻」，它会静默给出一个架构 —— 这正是要拦住的错法。
closest_naive = min(SPACE, key=lambda a: abs(params_proxy(a[0], a[1]) - 0.05))
assert closest_naive is not None, '最近邻兜底会返回架构，说明 INFEASIBLE 分支是必要的'

# ---------- 断言 3：搜索成本必须计入，否则结论不可比 ----------
BUDGET = 600.0
cmp_res = compare_methods(BUDGET)
assert cmp_res['n_random'] != cmp_res['n_weight_sharing'], (
    '同等预算下随机搜索与权重共享的评估次数不应相同：%d vs %d'
    % (cmp_res['n_random'], cmp_res['n_weight_sharing']))
assert cmp_res['comparable_by_cost'] is False, '评估次数不同时不得声称可比'

# ---------- 输出（排序稳定、无随机漂移） ----------
print('[NAS] 代理选型 (min params): w=%d d=%d r=%d | params=%.3fKB | 真机延迟=%.2fms | 真机精度=%.4f'
      % (proxy_best[0], proxy_best[1], proxy_best[2], params_proxy(proxy_best[0], proxy_best[1]),
         proxy_lat, proxy_acc))
print('[NAS] 真机选型 (max acc @<=%.0fms): w=%d d=%d r=%d | 真机延迟=%.2fms | 真机精度=%.4f'
      % (LATENCY_BUDGET_MS, real_best[0], real_best[1], real_best[2], real_lat, real_acc))
print('[NAS] 代理-真机排序 spearman=%.4f (<1 即排序不一致)' % rank_corr)
print('[NAS] 可行约束 status=%s 可行数=%d | 不可行约束 status=%s choice=%s'
      % (feasible_res['status'], feasible_res['feasible_count'],
         infeasible_res['status'], infeasible_res['choice']))
print('[NAS] 预算=%.0f | 随机搜索评估=%d 次 | 权重共享评估=%d 次 | 可比=%s'
      % (BUDGET, cmp_res['n_random'], cmp_res['n_weight_sharing'], cmp_res['comparable_by_cost']))
rng = np.random.default_rng(42)
sampled = sorted(int(i) for i in rng.choice(len(SPACE), size=5, replace=False))
print('[NAS] 种子42抽样索引=%s' % (sampled,))
print('[✓] Skill-Neural-Architecture-Search-NAS 测试通过')
```

## ④ 技能关联

- 前置 / 可组合：[[Skill-Hyperparameter-Optimization]] —— 两者同属「在候选空间内做预算受限搜索」；NAS 搜结构、HPO 搜超参，评估成本账与代理指标陷阱同构。
- 延伸：[[Skill-Model-Compression-Edge-Deployment]] —— 搜到架构后的量化、剪枝、蒸馏是端侧落地的下一段；压缩同样要防「代理指标好≠真机好」。
- 可组合：[[Skill-AutoML-Pipeline-Design]] —— 把搜索、验证与放行串成流水线时，本卡的三条规则（代理不可信、不可行必须拒判、成本必须计入）是流水线的准入判据。
- 可组合：[[Skill-Mixture-of-Experts-Routing]] —— 宽度/深度/分辨率的离散选择与专家路由共享「按约束挑子结构」的决策形态，可互为候选空间构造参考。

## ⑤ 商业价值评估

- ROI 算式：以代理选型（真机精度 0.6272）与真机选型（0.8175）之差折算，Δacc = 19.03 个百分点；年化 ≈ Δacc × R，其中 R = 端侧分类每提升 1 个百分点精度对应的年化留存/激活收益（元）。示例口径：若 R = 2 万元，则年化 ≈ 38.06 万元。
- 口径：仅计「同一延迟预算下架构选型差异」带来的精度增量，不含数据、标注、训练配方与后处理；R 为占位口径，未在本卡验证。
- 未验证项：真机延迟与真机精度均为解析代价模型输出，未在真实机型/数据集上做基准；权重共享评估次数按固定成本（超网 120、单次子网评估 1）假设，真实超网训练成本未测；ROI 中的 R 属示例值，落地前须以实际业务数据替换。
- 实施难度：⭐⭐⭐（需构造代价模型、可行性判定与统一成本账，且必须先在目标设备上校准）。
- 优先级：⭐⭐⭐⭐（端侧/边缘部署的选型前置件，误选会在上线后以精度损失形式暴露）。
- 评估依据：③ 实测（代理选型 0.272KB / 5.71ms / 0.6272，真机选型 21.06ms / 0.8175，排序 spearman −0.7531；不可行约束 status=INFEASIBLE_CONSTRAINT；预算 600 下 30 次 vs 480 次、可比 = False）。
