"""
Skill-Geo-Holdout-Experiment
地理区域控制实验 — 营销广告增量测量

依赖：pip install numpy pandas scipy
"""

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.preprocessing import StandardScaler

np.random.seed(42)

# ── 1. 生成多地区时序数据 ─────────────────────────────────────────────
n_regions  = 20   # 20个DMA市场
n_pre      = 8    # 8周前期数据（用于匹配和基线）
n_post     = 4    # 4周后期（实验期）
n_total    = n_pre + n_post

true_geo_effect = 0.083  # 真实增量8.3%

# 各区域基线销量（含区域固定效应 + 共同趋势）
region_baselines = np.random.uniform(100, 500, n_regions)
common_trend     = 0.05  # 每周0.5%增长

# 生成时序（含周季节性和噪声）
sales_matrix = np.zeros((n_regions, n_total))
for r in range(n_regions):
    base = region_baselines[r]
    for t in range(n_total):
        trend   = base * (1 + common_trend) ** t
        season  = 0.1 * base * np.sin(2*np.pi*t/4)
        noise   = np.random.normal(0, base * 0.05)
        sales_matrix[r, t] = trend + season + noise

# 前8周（Pre-period）
pre_sales = sales_matrix[:, :n_pre]

# ── 2. 配对匹配：按前期指标相似性配对 ─────────────────────────────────
def match_markets(pre_sales: np.ndarray) -> list[tuple]:
    """按前期均值和趋势配对（最近邻配对）"""
    metrics = np.column_stack([
        pre_sales.mean(axis=1),
        np.array([np.polyfit(range(pre_sales.shape[1]), pre_sales[r], 1)[0]
                  for r in range(pre_sales.shape[0])]),
    ])
    scaler = StandardScaler()
    metrics_sc = scaler.fit_transform(metrics)

    used = set()
    pairs = []
    for i in range(len(metrics_sc)):
        if i in used: continue
        dists = np.linalg.norm(metrics_sc - metrics_sc[i], axis=1)
        dists[list(used) + [i]] = np.inf
        j = dists.argmin()
        if j not in used:
            pairs.append((i, j))
            used.add(i); used.add(j)
    return pairs

pairs = match_markets(pre_sales)
print(f"配对成功: {len(pairs)}对 ({len(pairs)*2}/{n_regions}个区域)")

# ── 3. 随机分配：每对中随机一个处理 ──────────────────────────────────
treatment_regions = []
control_regions   = []
for i, j in pairs:
    if np.random.random() < 0.5:
        treatment_regions.append(i); control_regions.append(j)
    else:
        treatment_regions.append(j); control_regions.append(i)

# ── 4. 验证平行趋势（实验有效性前提）────────────────────────────────
t_sales = pre_sales[treatment_regions].mean(axis=0)
c_sales = pre_sales[control_regions].mean(axis=0)
corr = np.corrcoef(t_sales, c_sales)[0, 1]
print(f"前期平行趋势相关性: {corr:.4f} (目标>0.95)")

# ── 5. 生成后期数据（含真实处理效应）────────────────────────────────
post_sales = sales_matrix[:, n_pre:]
for r in treatment_regions:
    post_sales[r] *= (1 + true_geo_effect)  # 处理效应

# ── 6. Geo DiD估计 ───────────────────────────────────────────────────
y_t_pre  = pre_sales[treatment_regions].mean()
y_t_post = post_sales[treatment_regions].mean()
y_c_pre  = pre_sales[control_regions].mean()
y_c_post = post_sales[control_regions].mean()

did_estimate = (y_t_post/y_t_pre - 1) - (y_c_post/y_c_pre - 1)  # 相对效应

# 通过Jackknife估计标准误
jack_estimates = []
for leave_out in range(len(pairs)):
    tr = [treatment_regions[i] for i in range(len(pairs)) if i != leave_out]
    ct = [control_regions[i] for i in range(len(pairs)) if i != leave_out]
    j_did = ((post_sales[tr].mean()/pre_sales[tr].mean() - 1) -
              (post_sales[ct].mean()/pre_sales[ct].mean() - 1))
    jack_estimates.append(j_did)

jack_se  = np.std(jack_estimates) * np.sqrt(len(pairs)-1)
ci_lower = did_estimate - 1.96 * jack_se
ci_upper = did_estimate + 1.96 * jack_se

print(f"\n【Geo Holdout实验结果】")
print(f"  处理组前期均值: {y_t_pre:.0f} | 后期均值: {y_t_post:.0f} ({(y_t_post/y_t_pre-1)*100:+.1f}%)")
print(f"  控制组前期均值: {y_c_pre:.0f} | 后期均值: {y_c_post:.0f} ({(y_c_post/y_c_pre-1)*100:+.1f}%)")
print(f"  Geo DiD估计:    {did_estimate:+.1%}")
print(f"  95%置信区间:    [{ci_lower:+.1%}, {ci_upper:+.1%}]")
print(f"  真实效应:       {true_geo_effect:+.1%}")
print(f"  与真实偏差:     {abs(did_estimate-true_geo_effect)*100:.1f}pp")

# 平台归因 vs 真实增量对比
platform_attributed = 0.23  # 平台归因（虚高）
print(f"\n  平台归因数据:   {platform_attributed:+.1%} ← 过度归因")
print(f"  Geo实验真实值:  {did_estimate:+.1%}")
print(f"  高估幅度:       {(platform_attributed-did_estimate)*100:.1f}pp")
print(f"  → 广告预算虚高约{(platform_attributed-did_estimate)/platform_attributed:.0%}，建议重新分配")

assert corr > 0.8, f"平行趋势相关性过低: {corr:.4f}"
assert ci_lower < true_geo_effect < ci_upper or abs(did_estimate-true_geo_effect) < 0.05
print('\n[✓] Geo Holdout实验 测试通过')
