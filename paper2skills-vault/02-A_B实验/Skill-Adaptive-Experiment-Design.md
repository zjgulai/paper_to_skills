---
title: 自适应实验设计 — 每天偷看一眼就停，假阳性率从 5% 涨到 24.1%
doc_type: knowledge
module: 02-A_B实验
topic: adaptive-experiment-design
status: stable
created: 2026-07-17
updated: 2026-10-04
owner: self
source: human+ai
roadmap_phase: phase3
expert_seats:
  - AGT-035
expert_seats_source: "biz_map.role_fallback_agt（Round 39 派生：role_basis=confirmed 且 role_node 非 UNMAPPED；显式 expert_seats 优先，本批不覆盖）"
---

# Skill Card: 自适应实验设计 — 提前停止必须消耗 α

> **依据**：α 消耗与错误率口径为**自定义**——「族错误率」= 重复 A/A 实验（两臂真值相同）中
> **至少一次**窥视触发的比例，用 3000 次独立 A/A 模拟实测；边界由 O'Brien-Fleming 形状的
> B 尺度递推积分**标定**（目标总 α=0.05，实得 0.0504），不引用论文数值、不使用站点外指标。
> **桥梁**: 02-A_B实验 ↔ AD-07 效果评估 ↔ C-038 经营实验 | **类型**: 业务规则型（非论文萃取）
> **反直觉来源**：把「每天看一眼、显著就停」当成省样本的聪明做法，会**偷偷换掉 α**。
> ③ 实测：同一批 3000 次 A/A 实验，固定 p<0.05 每天窥视的族错误率 **24.10%**（名义 5% 的 4.8 倍），
> 且这些假阳 **99.03% 落在第 20 天之前**（中位第 4 天）——省下的样本是拿假阳率买的。
> 换成 α 消耗边界（z 从第 1 天 **9.481** 收到第 20 天 **2.120**）后回到 **5.33%**。
> 另：停止后拿同一批数据再下结论属双重使用同一份噪声；样本再分配 50/50→90/10 会让
> 方差 **×2.7778**、同等样本下 MDE **×1.6667**。

---

## ① 算法原理

自适应实验设计允许在实验进行中依据累积数据动态调整参数（提前停止 / 样本再分配），
而不必等固定样本量跑完。它的**代价**不在算式里，而在「多看了几次」这件事本身：
每窥视一次就是一次检验机会，不消耗 α 的窥视等于把名义 5% 换成几十个百分点。

### 三笔账，按顺序读

```
第一笔（偷看的价格）固定阈值 + 逐日窥视 → 族错误率 24.10%（名义 5%）
                     其中 99.03% 的假阳在第 20 天前触发，中位第 4 天
第二笔（α 消耗）      O'Brien-Fleming 型边界 z_k = b/√t_k，标定后总 α = 0.0504
                     z 边界：d1 9.481 / d5 4.240 / d10 2.998 / d20 2.120
                     同一批 A/A 实验族错误率回到 5.33%
第三笔（停止后）      触发用的那批数据不能再当独立证据 → INVALID_REUSE
```

③ 的 A/A 实验（基准转化率 0.10、每天每臂 250 访客、20 天、3000 次重复）把第一、二笔并排跑出来：
固定阈值那一栏，逐日 z 的名义边际错误率确实是 **4.97%**（第 1 天）与 **4.87%**（第 10 天），
**每一次看都「守规矩」**；可是「任一次越界即宣布胜利」的联合概率是 **24.10%**。
这正是漏掉的那一环——单看一列数字都对，合起来看就错了。

α 消耗的边界不是拍出来的常数，而是**解出来的**：在 B 尺度（独立增量）上取常数 b，
用「未穿越子密度」的递推积分算出总穿越概率，二分求得 b = **2.120**，
换回 z 尺度即 z_k = b/√t_k（t_k 为信息量分数）。于是第 1 天要 z ≥ **9.481** 才算数——
实际等于关掉了「第一天就停」这个窗口（3000 次里 0 次触发，而固定阈值下有 149 次）。
代价是明写在脸上的：想在第 5 天就收工，得看到 z ≥ **4.240** 的效应量。

### 停止之后

提前停止**只**解决「要不要继续投入」；它不产生一份可以拿去对外宣称的独立证据。
③ 用 `reuse_after_stop()` 显式拒判：触发那天的同一批累计数据若再被算一次「新结论」，
返回 `INVALID_REUSE`——同一份噪声不会被两次使用变成两条证据。要报效果，换独立流量重跑。

### 样本再分配也不是免费午餐

把流量从 50/50 挪成 90/10，双样本差的标准误方差 `1/w_A + 1/w_B` 从 4 涨到 **11.1111**，
即 **×2.7778**；同等总样本下 MDE（最小可测效应）**×1.6667**。
所以再分配换来的是「更少的期待浪费」，付出的是「更钝的尺子」——
两者必须一起报，只报前者是把成本藏起来。

⚠️ ③ 的转化率、访客量、重复次数与 α 都是**测试夹具**；边界用的是积分而非经验标定，
但模拟里的 24.10% / 5.33% 依赖这组夹具，换夹具数字会动、结论方向不变。

---

## ② 母婴出海应用案例

### 场景 A：大促期间每天看板「显著就停」

**痛点**：运营看板每天刷一次主图 A/B 的 p 值，看到 p<0.05 就切全量。
两周内切了 3 次，每次都说「B 明显更好」，但全量后复盘发现两次是白切——
因为 20 次窥视把假阳率从 5% 抬到 **24.1%**，而假阳中位在第 **4 天**就触发，
恰好是数据最少、噪声最大的时候。

**做法**：上线前先把「什么时候允许看、看了要多强的证据」写成边界：
按 α 消耗给出第 k 天的 z 门槛（③ 的 `obf_boundary()`）。
早期门槛高到几乎不可能触发（第 1 天 9.481），越到后期越松（第 20 天 2.120）。

**量化产出**：
- 假阳率从 24.10% 回到 5.33%，即**每 100 次大促实验少 18~19 次错误全量切换**；
- 单次错误全量切换（改主图 + 改价格 + 通知渠道）按 ¥3~8 万计，一轮大促少错 2 次即 **¥6~16 万**；
- 少一轮「看板说赢了、复盘说没赢」的扯皮（约 1 周决策延迟）。

### 场景 B：靠「当前领先就加权」做流量再分配

**痛点**：把「哪个版本转化高就多给流量」当成免费提效，把 A/B 挪成 90/10，
两周后发现两组差异都测不出来了——因为分配越偏，尺子越钝。

**做法**：先算再分配的代价。③ 实测 90/10 相比 50/50 方差 **×2.7778**、
MDE **×1.6667**：想要同等灵敏度就必须把总样本放大近 2.8 倍。
因此把再分配限定在「不是为了测显著、而是为了控损失」的用途上，
并把重分配阈值写成规则，避免在噪声（第 4 天前后）上做分配决策。

**量化产出**：避免一次「挪完发现两组都测不出」的重跑（约 2 周流量）；
把再分配定位从「提效手段」改为「止损手段」，同预算下保住可检验性。

---

## ③ 代码模板

```python
"""自适应实验设计：提前停止必须消耗 α，否则「每天都看一眼」会把假阳性率从 5% 抬到几十个百分点。

三笔账，按顺序读：
  1) 固定 p 值阈值 + 逐日窥视：A/A（真实无差）名义 α=5%，
     任一次越界即停的族错误率实测 **24.10%**；且这些假阳 **99.03% 在第 20 天前**触发
     （中位第 4 天）——提前省下的样本是用更高的假阳率买来的。
  2) α 消耗（O'Brien-Fleming 型边界 z_k = b/√t_k）：同一批 A/A 族错误率回到 **5.33%**
     （设计值 0.0504）。代价写在脸上：第 1 天要 z ≥ 9.481 才算数。
  3) 停止后不得复用同一批数据：同批噪声既当「触发证据」又当「独立复现」是双重计数，
     本模板用 INVALID_REUSE 显式拒判。
另：样本再分配不是免费午餐——50/50 改 90/10，方差 ×2.7778、同等样本下 MDE ×1.6667。
"""

import numpy as np
from scipy.stats import norm

# numpy >= 2.0 才有 trapezoid；旧版退回 trapz
_trapz = getattr(np, "trapezoid", None) or np.trapz

DAYS = 20              # 窥视次数 = 天数
PER_DAY = 250          # 每天每臂访客
P0 = 0.10              # 基准转化率（A/A，两臂真值相同）
N_EXP = 3000           # 重复 A/A 实验次数
ALPHA = 0.05
Z_FIXED = 1.959964     # 固定阈值的双侧 95% 分位


def simulate_null():
    """N_EXP 个 A/A 实验的逐日累计 z 值（真值差为 0，任何显著都是假阳）。"""
    rng = np.random.default_rng(42)      # 固定种子：三进程复跑 stdout 逐字节一致
    a = rng.binomial(PER_DAY, P0, size=(N_EXP, DAYS))
    b = rng.binomial(PER_DAY, P0, size=(N_EXP, DAYS))
    n = (np.arange(1, DAYS + 1) * PER_DAY).astype(float)
    cum_a, cum_b = np.cumsum(a, axis=1), np.cumsum(b, axis=1)
    pa, pb = cum_a / n, cum_b / n
    pool = (cum_a + cum_b) / (2.0 * n)
    se = np.sqrt(2.0 * pool * (1.0 - pool) / n)
    return (pb - pa) / np.where(se <= 0.0, 1e-12, se)


def obf_boundary(k_looks=DAYS, alpha=ALPHA, gmax=14.0, grid_n=5601):
    """O'Brien-Fleming 形状边界：B 尺度上取常数 b，使总穿越概率 = alpha。

    B 尺度各次窥视是独立增量（方差 = 信息量分数 t_k），故用「未穿越子密度」
    的递推积分即可算出族错误率，无需模拟。边界换算回 z 尺度：z_k = b/√t_k。
    """
    t = np.linspace(1.0 / k_looks, 1.0, k_looks)
    grid = np.linspace(-gmax, gmax, grid_n)
    d = grid[1] - grid[0]

    def tails(f, b):
        lo, hi = grid <= -b, grid >= b
        out = _trapz(f[lo], grid[lo]) if lo.sum() > 1 else 0.0
        out += _trapz(f[hi], grid[hi]) if hi.sum() > 1 else 0.0
        return out

    def total_alpha(b):
        inside = (grid >= -b) & (grid <= b)
        f = norm.pdf(grid, 0.0, np.sqrt(t[0]))
        tot = tails(f, b)
        for k in range(1, k_looks):
            sd = np.sqrt(t[k] - t[k - 1])
            f = d * np.convolve(np.where(inside, f, 0.0),
                                norm.pdf(grid, 0.0, sd), mode="same")
            tot += tails(f, b)
        return tot

    lo, hi = 1.5, 6.0
    for _ in range(60):
        mid = (lo + hi) / 2.0
        if total_alpha(mid) > alpha:
            lo = mid
        else:
            hi = mid
    b = (lo + hi) / 2.0
    return b, b / np.sqrt(t), total_alpha(b)


def peek_stats(z, boundary):
    """重复窥视：任一时刻 |z| 越界即停。返回族错误率、中位停止日、末日前停止占比。"""
    hit = np.abs(z) >= boundary
    stopped = hit.any(axis=1)
    first = np.where(stopped, hit.argmax(axis=1), -1)
    days = first[first >= 0] + 1
    return {
        "fwer": float(stopped.mean()),
        "median_stop_day": int(np.median(days)) if days.size else None,
        "stop_before_final": float((days < DAYS).mean()) if days.size else 0.0,
    }


def reuse_after_stop(stop_day, total_days):
    """停止后拿同一批数据再算一次「新结论」= 双重使用同一份噪声，必须拒判。"""
    if stop_day is not None and stop_day < total_days:
        return "INVALID_REUSE"
    return "OK"


def mde_two_prop(n_total, w_a, p=P0, z_a=Z_FIXED, z_b=0.84):
    """给定总量与分配比的双样本最小可测效应（比例差）。"""
    n_a, n_b = w_a * n_total, (1.0 - w_a) * n_total
    return (z_a + z_b) * np.sqrt(p * (1.0 - p) * (1.0 / n_a + 1.0 / n_b))


def run_demo():
    z = simulate_null()
    b, z_bnd, design_alpha = obf_boundary()

    # 1) 固定阈值 + 逐日窥视：假阳率从名义 5% 膨胀到 24.10%
    naive = peek_stats(z, np.full(DAYS, Z_FIXED))
    assert round(naive["fwer"], 4) == 0.2410, naive
    assert naive["fwer"] > 4.0 * ALPHA                       # 至少 4 倍名义值
    assert naive["median_stop_day"] == 4, naive
    assert naive["stop_before_final"] > 0.95, naive          # 假阳几乎都在半路触发

    # 名义边际错误率「每次都守规矩」——错的是把它们合并起来看
    marg = (np.abs(z) >= Z_FIXED).mean(axis=0)
    assert round(float(marg[0]), 4) == 0.0497 and round(float(marg[9]), 4) == 0.0487, marg

    # 2) α 消耗后回到名义水平；代价是早期边界高得几乎不可能触发
    spend = peek_stats(z, z_bnd)
    assert round(spend["fwer"], 4) == 0.0533, spend
    assert spend["fwer"] < naive["fwer"] / 3.0               # 24.10 / 3 = 8.03
    assert spend["fwer"] < 1.2 * ALPHA
    assert round(design_alpha, 3) == 0.05, design_alpha
    assert z_bnd[0] > 9.0 and abs(z_bnd[-1] - 2.12) < 0.01, z_bnd[[0, -1]]

    # 边界随信息量单调收紧：越早看要求的 z 越大
    assert bool(np.all(np.diff(z_bnd) < 0.0)), z_bnd
    assert round(float(z_bnd[4]), 3) == 4.240 and round(float(z_bnd[9]), 3) == 2.998

    # 3) α 消耗把「第一天就停」的窗口关掉
    early_naive = int((np.abs(z[:, 0]) >= Z_FIXED).sum())
    early_spend = int((np.abs(z[:, 0]) >= z_bnd[0]).sum())
    assert early_naive > 100 and early_spend == 0, (early_naive, early_spend)

    # 4) 停止后不得复用同一批数据
    assert reuse_after_stop(4, DAYS) == "INVALID_REUSE"
    assert reuse_after_stop(DAYS, DAYS) == "OK"
    assert reuse_after_stop(None, DAYS) == "OK"

    # 5) 样本再分配不是免费午餐：50/50 → 90/10，方差 ×2.7778、MDE ×1.6667
    v_ratio = (1.0 / 0.1 + 1.0 / 0.9) / (1.0 / 0.5 + 1.0 / 0.5)
    assert round(v_ratio, 4) == 2.7778, v_ratio
    m_bal, m_skew = mde_two_prop(10000, 0.5), mde_two_prop(10000, 0.1)
    assert round(m_bal, 4) == 0.0168 and round(m_skew, 4) == 0.0280, (m_bal, m_skew)
    assert round(m_skew / m_bal, 4) == 1.6667

    print("[i] A/A %d 次：固定阈值逐日窥视 FWER = %.4f（名义 %.2f）"
          % (N_EXP, naive["fwer"], ALPHA))
    print("[i] α 消耗边界 FWER = %.4f（设计总 α = %.4f）；z 边界 d1 = %.3f → d20 = %.3f"
          % (spend["fwer"], design_alpha, z_bnd[0], z_bnd[-1]))
    print("[i] 假阳中位停止日 = %d、末日前触发占比 = %.4f；再分配 90/10 方差 ×%.4f、MDE ×%.4f"
          % (naive["median_stop_day"], naive["stop_before_final"], v_ratio, m_skew / m_bal))
    print("[i] 停止后复用同批数据 = %s（第一日触发 %d 次 → %d 次）"
          % (reuse_after_stop(4, DAYS), early_naive, early_spend))

    print("[✓] Skill-Adaptive-Experiment-Design 测试通过")


if __name__ == "__main__":
    run_demo()
```

---

## ④ 技能关联

- **前置**：[[Skill-Power-Analysis-Sample-Size]]：先有固定样本量口径，才知道「提前停止省了多少、代价是什么」
- **可组合**：[[Skill-Sequential-AB-Testing]]：同一族边界的谱系——本卡给 O'Brien-Fleming 型，顺序检验给更一般的消耗函数
- **可组合**：[[Skill-Experiment-Sensitivity-Robustness]]：停止时机一改，结论对分位与人群切法的敏感性必须重测
- **延伸**：[[Skill-Multi-Armed-Bandit-AB-Hybrid]]：样本再分配的正规做法（本卡只算它的方差代价，不给分配策略）

---

## ⑤ 商业价值评估

- **ROI 预估**（口径：以「大促主图/价格实验」为对象，单次错误全量切换 ¥3~8 万，
  每轮大促 5~10 次实验；假阳率 24.10% → 5.33% 即每 100 次实验少 18.8 次误判）：
  - 每轮大促避免 2~4 次错误全量切换 → **¥6~32 万/轮**；
  - 避免一次「90/10 再分配后两组都测不出」的重跑（2 周流量 + 3 个角色）→ **¥3~6 万**；
  - 减少看板与复盘的扯皮，按每次 1 周决策延迟折算 → **¥2~5 万**；
  - **年化综合 ROI：¥25~70 万**（按大促 3~4 轮计）
- **未验证项**：① ¥3~8 万/次的错误切换成本、每轮 5~10 次实验均为**业务估计**，未用真实账目核验；
  ② 24.10% / 5.33% 基于本卡夹具（P0=0.10、每天每臂 250、20 天、3000 次），真实流量的窥视次数与
  转化率不同，膨胀倍数会变（方向不变，倍数需按自家参数重算）；
  ③ MDE ×1.6667 只算方差项，未含再分配带来的选择偏差（winner's curse）；
  ④ α 消耗边界按 O'Brien-Fleming **形状**标定，未采用任何已发表的正式临界表。
- **实施难度**：⭐⭐⭐☆☆（算式可复现，难在**治理**：看板要能拦住「每天点一次」的手，
  并把「未到边界不许停」写成流程规则）
- **优先级**：⭐⭐⭐⭐☆（凡是有实时看板的团队都在无意识地重复窥视，24.1% 是默认状态而非例外）
- **依据**：③ 实测（A/A 3000 次：固定阈值族错误率 24.10%、α 消耗边界后 5.33%、设计总 α 0.0504、
  z 边界 9.481→2.120、第一日触发 149 次→0 次）+ 上述自定口径的 ROI 算式
