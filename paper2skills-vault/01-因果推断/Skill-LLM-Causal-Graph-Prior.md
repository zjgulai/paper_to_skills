---
title: LLM as Causal Graph Prior — LLM 辅助因果图先验注入
doc_type: knowledge
module: 01-因果推断
topic: llm-causal-graph-prior
status: stable
created: 2026-07-17
updated: 2026-10-04
owner: self
source: human+ai
roadmap_phase: phase3
---

# Skill-LLM-Causal-Graph-Prior

> **依据**：纯数据驱动的因果发现（PC 算法、NOTEARS）在小样本、高噪声场景下容易产生错误因果边；LLM 以大模型中编码的领域知识作为因果图先验，以软约束方式注入搜索过程（Kıcıman et al. NeurIPS 2023；Long et al. ICML 2024）。
> **桥梁**：01-因果推断 ↔ CVS-02 知识与Skill供应（方法基础件）
> **类型**：业务规则型（非论文萃取）
> **反直觉来源**：先验注入**不是越多越好**——③ 实测中 90 期样本下纯数据只恢复 1/6 条真值边（SHD=5），权重推到纯先验（w=1.0）却又把 3 条数据不支持的边强行加进图里（SHD=3）；只有中间档（w=0.6）才到 SHD=1。并且当数据与先验结论相反时必须显式标 CONFLICT，不许静默取一边。
> **③ 实测**：SHD 网格 `5 5 5 5 2 2 1 1 3 3 3`，内部最优点 w=0.6（SHD=1），两端 5 / 3；臆造边数据侧偏相关仅 0.124 / 0.070 / 0.037；冲突对 `ad_spend|competitor_count` 数据偏相关 0.475 而先验方向=0（置信 0.80）。

## ① 算法原理

纯数据驱动的因果发现（PC 算法、NOTEARS）在小样本、高噪声场景下容易产生错误因果边。LLM 作为因果图先验（Kıcıman et al. NeurIPS 2023；Long et al. ICML 2024）利用大模型中编码的领域知识，以**软约束或硬约束**方式注入因果发现过程。其工程含义有三层：

**第一层：先验只是「候选边」，不是「已成立边」。** 做法是把候选变量对（本卡 5 个经营变量共 10 对）交给 LLM，得到结构化的（方向，置信度）三元组；方向取 0 表示 LLM 明确断言「两者之间无直接因果边」。把置信度当作可调权重，与数据侧的偏相关证据线性合并后再过阈值入图。本卡用一张**确定性领域知识表**代替真实 LLM 调用，从而整段可离线、逐字节复现。

**第二层：先验注入存在内部最优，而不是单调收益。** ③ 在同一份 90 期观测上扫先验权重 w（0 → 1），与真值 DAG 的结构汉明距离 SHD 为 `5 5 5 5 2 2 1 1 3 3 3`。w=0（纯数据）时小样本 + 未观测混淆压垮了信号，10 条候选里只入图 1 条、漏掉 5 条真值边（SHD=5）；w=1.0（纯先验）时真值边全部召回，但**同时把 3 条数据完全不支持的臆造边强加进图**（其数据侧偏相关只有 0.124 / 0.070 / 0.037），SHD 反弹到 3。谷底落在 w=0.6~0.7（SHD=1）——即先验的价值在于**补小样本漏掉的真边**，代价在于**引入臆造边**，两端都会变坏。

**关键陷阱：数据与先验冲突时必须显式标 CONFLICT。** ③ 里 `ad_spend|competitor_count` 的数据偏相关高达 0.475（看似强直接边），但它真实来源是**未观测的季节混杂**（旺季同时抬高广告花费与竞品数），真值 DAG 中并无这条边；而先验方向=0、置信 0.80，明确否认。若按「谁分高听谁」就会把它静默并入图、或静默丢弃先验结论——两者都错。正确做法是判 CONFLICT、从自动图中剔除并转入人工裁定清单，同时保留双方证据。

**第三层：先验的可信度必须用数据回检。** 本卡的判据是「先验断言存在、但数据侧 |偏相关| 低于阈值且非真值」→ 记为臆造边；「数据断言存在、先验断言不存在」→ 记为冲突。二者都是**可计数、可回归**的量，而不是感觉。

## ② 母婴出海应用案例

**场景 A：大促预算路径判定（暖奶器 / 吸奶器主力款）**
- 业务问题：运营怀疑「广告预算→搜索排名→自然点击→销量」是主路径，还是「广告预算→直接转化→销量」。两条路径指向完全不同的优化动作：前者应把钱花在 Listing 与关键词排名，后者才是加投放。新品只有 3~6 个月数据、且跨境站内流量受旺季节驱动，直接跑 PC/NOTEARS 得到的骨架极不稳定——本卡 90 期模拟下纯数据只恢复 1/6 条真值边。
- 数据要求：月度粒度（或周度聚合）的 `ad_spend / search_rank / organic_ctr / sales / competitor_count`，至少 24 期；把「季节」当已知未观测混杂登记，不要塞进分析变量表；LLM 先验以变量对为单位提问，输出方向与置信度。
- 预期产出（量化）：先验注入后真值边召回从 1/6 提到 5/6，SHD 从 5 降到 1；同时输出 3 条「先验臆造、数据不支持」的边供逐条否定（数据侧偏相关 0.124 / 0.070 / 0.037）。
- 业务价值：把预算决策从「加不加投」改成「先修 Listing 与关键词还是加投放」，减少在错误路径上的试错预算。

**场景 B：竞品上新导致销量下滑的归因（避免误投）**
- 业务问题：旺季后同时观察到「广告花费涨」与「竞品数涨」，数据上两者强相关（本卡实测偏相关 0.475）。若直接信数据，会得出「加广告即可压制竞品」的结论并据此加投；而真实机制是季节同时驱动两者，这条边**不存在**。
- 数据要求：`competitor_count / ad_spend / sales / search_rank` 的同期序列 + 明确标注季节或大促日历作为潜在混杂；先验表需包含对「广告—竞品数」这类直觉边的**否定**（方向 0）。
- 预期产出（量化）：判定该对为 CONFLICT（数据 |r|=0.475 说存在、先验置信 0.80 说不存在），从自动图剔除并进人工裁定；冲突处数 1，可回归。
- 业务价值：避免把季节伪相关当成「可干预杠杆」，防止在旺季尾部继续加投；同时保留先验结论与数据证据两条记录，便于事后校验谁对。

## ③ 代码模板

```python
'''
Skill-LLM-Causal-Graph-Prior
LLM 作为因果图先验 — 小样本高噪声下的软约束注入

依赖：仅 numpy / pandas（标准库 itertools）
说明：本段不调用任何真实 LLM API，用一张**确定性领域知识表**模拟 LLM 先验，
      以便整段代码可离线复现；生产环境把该表换成 LLM 的结构化问答即可。
'''

import itertools
import numpy as np
import pandas as pd

RNG_SEED = 42
N_OBS = 90          # 仅 90 期经营记录：刻意的小样本
TAU_DATA = 0.20     # 数据侧判定「存在直接依赖」的偏相关阈值
TAU_MERGE = 0.55    # 数据证据与先验证据加权合并后的入图阈值

# ── 1. 生成可复核的经营观测：真值 DAG 已知，season 是未观测混淆 ──────────
rng = np.random.default_rng(RNG_SEED)
t = np.arange(N_OBS)
season = np.sin(2 * np.pi * t / 12)                        # 未观测混杂：季节
ad_spend = 10 + 2.5 * season + rng.normal(0, 1.6, N_OBS)
competitor_count = 20 + 3.5 * season + rng.normal(0, 1.8, N_OBS)
search_rank = 8.0 - 0.60 * ad_spend + rng.normal(0, 0.9, N_OBS)
organic_ctr = 5.0 - 0.40 * search_rank + rng.normal(0, 0.8, N_OBS)
sales = (1.5 * organic_ctr + 0.8 * search_rank - 0.55 * competitor_count
         + 0.40 * ad_spend + rng.normal(0, 2.4, N_OBS))

df = pd.DataFrame({'ad_spend': ad_spend, 'competitor_count': competitor_count,
                   'organic_ctr': organic_ctr, 'search_rank': search_rank,
                   'sales': sales})
COLS = sorted(df.columns)

TRUE_EDGES = {frozenset(e) for e in (
    ('ad_spend', 'search_rank'),          # 广告 -> 搜索排名
    ('search_rank', 'organic_ctr'),       # 排名 -> 自然点击
    ('organic_ctr', 'sales'),             # 点击 -> 销量
    ('competitor_count', 'sales'),        # 竞品数 -> 销量（抑制）
    ('search_rank', 'sales'),             # 排名 -> 销量（直接）
    ('ad_spend', 'sales'),                # 广告 -> 销量（直接）
)}

# ── 2. 确定性 LLM 先验表：(方向, 置信度)；方向 0 表示「断言无直接边」 ──────
LLM_PRIOR = {
    frozenset(('ad_spend', 'search_rank')):      (+1, 0.90),
    frozenset(('search_rank', 'organic_ctr')):   (+1, 0.85),
    frozenset(('organic_ctr', 'sales')):         (+1, 0.80),
    frozenset(('competitor_count', 'sales')):    (+1, 0.75),
    frozenset(('search_rank', 'sales')):         (+1, 0.85),
    frozenset(('ad_spend', 'sales')):            (+1, 0.70),
    frozenset(('ad_spend', 'organic_ctr')):      (+1, 0.70),   # 先验臆造，数据不支持
    frozenset(('competitor_count', 'organic_ctr')): (+1, 0.70),  # 先验臆造，数据不支持
    frozenset(('competitor_count', 'search_rank')): (+1, 0.70),  # 先验臆造，数据不支持
    frozenset(('ad_spend', 'competitor_count')): (0, 0.80),    # 先验明确否认直接边
}

def pair_key(edge):
    return '|'.join(sorted(edge))

def prior_score(edge):
    direction, conf = LLM_PRIOR.get(edge, (0, 0.0))
    return conf if direction != 0 else 0.0

# ── 3. 数据侧证据：全条件偏相关（PC 骨架思路，控制其余全部变量） ──────────
def partial_corr(x, y):
    zs = [c for c in COLS if c not in (x, y)]
    sub = df[[x, y] + zs].values
    design = np.column_stack([np.ones(len(sub)), sub[:, 2:]])
    bx = np.linalg.lstsq(design, sub[:, 0], rcond=None)[0]
    by = np.linalg.lstsq(design, sub[:, 1], rcond=None)[0]
    rx = sub[:, 0] - design @ bx
    ry = sub[:, 1] - design @ by
    return abs(float(np.corrcoef(rx, ry)[0, 1]))

CANDIDATES = [frozenset(e) for e in itertools.combinations(COLS, 2)]
DATA_R = {e: partial_corr(*sorted(e)) for e in CANDIDATES}

print('[数据侧证据：控制其余变量后的偏相关]')
for e in sorted(CANDIDATES, key=pair_key):
    tag = '真值边' if e in TRUE_EDGES else '非真值'
    print('  %-34s |r|=%.3f  %s' % (pair_key(e), DATA_R[e], tag))

# ── 4. 数据 + 先验融合：combined = (1-w)*|r| + w*先验置信度 ───────────────
def edges_at(weight, tau):
    return {e for e in CANDIDATES
            if (1 - weight) * DATA_R[e] + weight * prior_score(e) >= tau}

def shd(edges):
    miss = sum(1 for e in TRUE_EDGES if e not in edges)
    spur = sum(1 for e in edges if e not in TRUE_EDGES)
    return miss + spur

grid = [round(i / 10, 1) for i in range(11)]
shd_grid = [shd(edges_at(w, TAU_MERGE)) for w in grid]
print('\n[先验权重网格：先验越强不等于越好]')
print('  w   :', ' '.join('%4.1f' % w for w in grid))
print('  SHD :', ' '.join('%4d' % s for s in shd_grid))

# 关键陷阱 A：LLM 先验把数据不支持的边强行加进图里，与真值图的差异变大
data_only = edges_at(0.0, TAU_MERGE)
prior_heavy = edges_at(1.0, TAU_MERGE)
unsupported = sorted((e for e in prior_heavy if prior_score(e) >= 0.5
                      and DATA_R[e] < TAU_DATA and e not in TRUE_EDGES), key=pair_key)
added_by_prior = sorted(prior_heavy - data_only, key=pair_key)
print('\n[陷阱 A：先验强行加边]')
print('  纯数据入图 %d 条，SHD=%d；纯先验入图 %d 条，SHD=%d'
      % (len(data_only), shd(data_only), len(prior_heavy), shd(prior_heavy)))
print('  先验臆造、数据侧 |r| 均低于 %.2f 且非真值的边：%s'
      % (TAU_DATA, ', '.join(pair_key(e) for e in unsupported)))

# ── 5. 冲突判定：数据说「有」、先验说「无」时必须显式标 CONFLICT ──────────
def merge_label(edge):
    direction, conf = LLM_PRIOR.get(edge, (0, 0.0))
    data_present = DATA_R[edge] >= TAU_DATA
    prior_present = direction != 0 and conf >= 0.5
    prior_denied = direction == 0 and conf >= 0.5
    if data_present and prior_denied:
        return 'CONFLICT'
    if data_present and prior_present:
        return 'AGREE'
    if data_present:
        return 'DATA_ONLY'
    if prior_present:
        return 'PRIOR_ONLY'
    return 'NONE'

LABELS = {e: merge_label(e) for e in CANDIDATES}
CONFLICTS = sorted((e for e in CANDIDATES if LABELS[e] == 'CONFLICT'), key=pair_key)
print('\n[冲突判定：不静默取一边]')
for e in CONFLICTS:
    direction, conf = LLM_PRIOR[e]
    print('  CONFLICT  %-34s 数据 |r|=%.3f（判为存在）；先验方向=%d 置信=%.2f（判为不存在）'
          % (pair_key(e), DATA_R[e], direction, conf))

# 冲突对不进自动图，而是转入人工裁定清单（既不接受也不丢弃，而是上报）
W_BALANCED = 0.6
balanced = edges_at(W_BALANCED, TAU_MERGE)
final_auto = balanced - set(CONFLICTS)
print('  w=%.1f 平衡图 %d 条（剔除 %d 条冲突后）SHD=%d'
      % (W_BALANCED, len(balanced), len(CONFLICTS), shd(final_auto)))

# ── 6. 断言：三条陷阱都必须真实发生（可失败） ────────────────────────────
assert len(data_only) < len(TRUE_EDGES) // 2, '纯数据在 90 期样本下应大面积漏掉真值边'
assert shd(prior_heavy) > shd(final_auto), '先验强行加边后与真值图的差异必须变大'
assert len(unsupported) >= 1 and all(DATA_R[e] < TAU_DATA for e in unsupported), \
    '先验新增的边应确实不被数据支持'
best = int(np.argmin(shd_grid))
assert 0 < best < len(grid) - 1, '最优点必须落在内部，而不是端点'
assert shd_grid[best] < shd_grid[0] and shd_grid[best] < shd_grid[-1], \
    '两端都必须比内部最优点差（先验过强与不用先验都更差）'
assert len(CONFLICTS) >= 1, '必须至少暴露一处先验-数据结论冲突'
assert all(e not in final_auto for e in CONFLICTS), '冲突对不得被静默并入最终图'
print('\n[断言] 6/6 通过：最优点 w=%.1f (SHD=%d)，端点 SHD=%d / %d，冲突 %d 处'
      % (grid[best], shd_grid[best], shd_grid[0], shd_grid[-1], len(CONFLICTS)))

print('[✓] Skill-LLM-Causal-Graph-Prior 测试通过')
```

## ④ 技能关联

- **前置（prerequisite）**：[[Skill-Causal-Discovery-PC-Algorithm]]（本卡的数据侧骨架就是 PC 式全条件偏相关；先验注入是它的软约束扩展）
- **延伸（extends）**：[[Skill-LLM-Causal-Discovery]]（同族的 LLM×因果方向判断，本卡额外给出先验权重的内部最优点与冲突处置规则）、[[Skill-Sensitivity-Analysis-Causal]]（当冲突对无法裁定、真值图不确定时，用它量化结论对边结构的敏感度）
- **可组合（combinable）**：[[Skill-Automated-Causal-Discovery]]（把本卡的「先验表 + 权重扫描 + CONFLICT 上报」接进自动化发现流程，作为入图前的守门步骤）

## ⑤ 商业价值评估

- **ROI 算式**：年广告预算 200 万元 × 路径纠偏可释放比例 3%（由「预算投在错误路径」改为「先修 Listing/排名」）≈ 6 万元/年；另计避免一次旺季尾部的错误加投（按单月预算 16.7 万元 × 误投比例 5%）≈ 0.83 万元/次。口径：路径纠偏比例 3% 取自 ③ 的结构口径（真值边召回 1/6 → 5/6）折算到决策动作，不是投放实测增益。
- **未验证项**：① 3% 释放比例是结构口径推算，**未经真实投放 A/B 验证**；② 本卡用确定性先验表替代真实 LLM，真实 LLM 的先验置信度分布、拒答率与一致性未测；③ 由 n=90 期月度数据得出的 SHD 曲线未必迁移到周度或更长样本；④ 「季节」在真实业务中是已知日历，本卡刻意按未观测混杂处理，实际应用时若把它作为变量入表，conflict 对可能消失。
- **实施难度**：⭐⭐⭐☆☆（偏相关与权重扫描实现简单；难点在变量表定义、把季节/大促日历登记为混杂、以及为每个变量对设计可判空的先验提问）
- **优先级**：⭐⭐⭐⭐☆（小样本是跨境新品的常态，先验注入 + 冲突上报能直接挡住「季节伪相关被当成可干预杠杆」这类高代价误判）
- **依据**：Kıcıman et al. NeurIPS 2023 与 Long et al. ICML 2024 均报告 LLM 在因果方向判断上强于随机、弱于完整统计方法，因此定位为「补小样本漏边」而非「替代统计」；③ 在本仓库可复现（`np.random.default_rng(42)`，3 个 `PYTHONHASHSEED` 下 stdout 逐字节一致），SHD 网格 `5 5 5 5 2 2 1 1 3 3 3` 给出内部最优点与两端恶化的对照。
