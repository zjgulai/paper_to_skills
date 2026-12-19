---
title: Demand-Side Incrementality Portfolio — 需求侧跨渠道增量组合账
doc_type: knowledge
module: 15-营销投放分析
topic: demand-side-incrementality-portfolio
status: stable
created: 2026-12-17
updated: 2026-12-17
owner: self
source: arxiv:2607.09608
expert_seats:
  - MGT-002
  - AGT-021
  - AGT-035
roadmap_phase: phase4
---

# Skill Card: Demand-Side Incrementality Portfolio — 需求侧跨渠道增量组合账

> **论文**：Media Measurement and the Assisted Own Goal: Attribution, Marketing-Mix Models, and Individual-Level Incrementality (2026)
> **arXiv**：2607.09608 | **桥梁**: 15-营销投放分析 ↔ 02-A_B实验 ↔ 01-因果推断 ↔ 13-广告分析 | **席位**: `MGT-002`, `AGT-021`, `AGT-035`
> **反直觉来源**：广告做得更有效，反而可能让它的被记收入更低。论文 §6 仿真：τ=0.75、φ=0 时，上游种草平台只被记到它真实造成转化的 1/4；τ(α)=0.5+0.25(α−1)、φ=0.1 时 attributed revenue 在 α≈1.7 达峰，α=2.6 时实际有效性已超 baseline 2 倍，却被砍掉接近一半峰值收入。
> **业务桥**：母婴品牌在 TikTok/达人种草，消费者转到 Amazon 等可信 marketplace 结账——这部分成交对平台侧归因不可见。把各渠道 attributed ROAS 直接相加做预算分配，会系统性把种草渠道的钱抽向收割渠道。

---

## ① 算法原理

### 核心思想

关键实证锚点：200,000 用户/臂、channel-complete 基线转化率 2%、真值 15 增量转化/1,000，恢复实验中 ITT 估 15.4±1.0（真值内），last-touch 报 5.5，MMM（600 个 market-level 格）报 9.7±2.4 且把缺口错记给收割渠道 R（§6, p.10）。个体级 PIE 在 2,226 个 Meta RCT 上做到增量转化/美元 OOS R²=0.88，7 天 last-click 仅 0.19（§5.3, p.8）。

论文把"助攻乌龙"（assisted own goal）形式化：生成需求的平台 G（短视频/达人）造成增量购买，但份额 τ 的消费者因不信任平台内结账，改到可信 marketplace R 完成交易；R 不回传信号（φ≈0），于是这批转化对 G 的归因系统不可见（§2.3–2.5, p.3–4）。三种测量体制对它的表现不同：attribution 结构上看不见；MMM 只在总量里看见，且因收割渠道的投放内生追踪到达需求而把它错记给收割方（多重共线），粒度又止于 channel/week；受众级 ITT 随机化天然免疫（§4, Table 2, p.6–7）。

替代方案是把记账单位从"渠道 attributed ROAS 相加"换成"各受众 channel-complete Δ_ITT × 受众规模"：每个激活受众用确定性盐值哈希自带常驻对照（§5.1），在品牌首方 channel-complete 成交上取 ITT 对比（§5.2），再用个体级 PIE 把实验结论外推到没有 holdout 的受众（§5.3）。

### 数学直觉

意图生成 q(s)=αs^β（β<1 递减回报，α=创意/定向有效性），可观测份额 κ=1−τ(1−φ)∈(0,1]，故 ROAS_attr=κ·ROAS_true（Prop.1 attribution wedge，§2.6, p.4）。ROAS 阈值 λ 下种草渠道仅拿到 first-best 的 κ^(1/(1−β))（Prop.2, §2.7, p.5）——预算错配比 κ 本身更严重，因为 β 把它指数放大。ITT 估计量 Δ=E[Y|Z=1]−E[Y|Z=0] 用 assignment 而非 exposure，Y 为跨渠道合并成交，故对 τ、φ 与收割方认领份额 η 均不变（Prop.3, §5.2, p.8）。

### 关键假设与迁移

- 需要 channel-complete 首方成交（平台内+marketplace+线下合并记账），否则 ITT 不是无偏锚。
- Ambient 个体级随机化要求分配全集在激活时可枚举（可寻址 ID）；拉新/lookalike 不可枚举时须退到 geo 或时间脉冲，粒度更粗（§5.4, p.9）。
- PIE 外推假设条件效应 δ(x) 在训练人群（如 retargeting）与目标人群（如拉新）间可搬运——论文明确这是强假设（§5.4 脚注）。

## ② 母婴出海应用案例

### 场景1：TikTok 种草预算被归因口径砍错

- **业务问题**：母婴 DTC 品牌在 TikTok 投放短视频种草，消费者转去 Amazon 下单；归因显示 TikTok ROAS 只有 1.2 低于阈值，预算被挪去 Amazon，而 TikTok 造成的真实增量远高。
- **预期产出**：按受众 channel-complete Δ_ITT 重算 TikTok 组合账，输出"种草被低估的增量份额 κ 折价"与重配预算建议（α/β 承接内容×达人侧效果差异）。
- **三轨验证**：成本是常驻 holdout 让出的曝光与实验工程；合规上首方成交须跨平台合并（marketplace 订单回传限制即 φ）；风险是不可枚举拉新人群须退 geo 脉冲。

### 场景2：达人×流量×履约跨渠道增量组合账

- **业务问题**：运营把达人、信息流、搜索、私域四路 attributed ROAS 相加给 CFO 报"总回报 4.5"，实为重复计数同一批订单，达人渠道的贡献被系统性吃掉。
- **预期产出**：每路渠道下的每个激活受众各自出一个 ITT 增量，按受众规模加权汇总成组合账；个体级 δ̂(x) 用于给下一波人群按预测增量排序。
- **三轨验证**：成本是各受众分流与实验库维护；合规上是哈希分桶的无状态可审计性；风险是并发实验重叠带来的相互污染。

## ③ 代码模板

```python
"""
需求侧跨渠道增量组合账 — 观测折价与 ITT 组合口径
锚定 arXiv:2607.09608 §2.5–2.7 (Prop.1/2) 与 §5.2 (Prop.3), §6 仿真
"""

def kappa(tau, phi):
    """可观测份额 κ = 1 − τ(1−φ) (§2.5, eq.4, p.4)"""
    return 1 - tau * (1 - phi)

def attributed_roas(true_roas, tau, phi):
    """归因口径 ROAS 被折价 (§2.6, eq.6, p.4)"""
    return true_roas * kappa(tau, phi)

def under_investment_ratio(tau, phi, beta):
    """ROAS 阈值法下种草渠道拿到 first-best 的比例 κ^(1/(1−β)) (Prop.2, §2.7, p.5)"""
    return kappa(tau, phi) ** (1.0 / (1.0 - beta))

def itt_delta(y_treated, y_control):
    """channel-complete ITT 估计 (§5.2, eq.9, p.8) — 对 τ/φ/η 不变 (Prop.3)"""
    n_t = len(y_treated); n_c = len(y_control)
    return sum(y_treated) / n_t - sum(y_control) / n_c

# --- 论文 §6 复现：τ=0.75, φ=0 → 仅记到真实增量的 1/4 ---
assert kappa(0.75, 0.0) == 0.25
assert attributed_roas(4.0, 0.75, 0.0) == 1.0

# --- 阈值法预算错配比 κ 更狠 (β=0.5 → 指数 2) ---
assert abs(under_investment_ratio(0.75, 0.0, 0.5) - 0.0625) < 1e-12

# --- 组合账：各受众 ITT 加权求和，而非各渠道 attributed ROAS 相加 ---
audiences = [
    {"name": "达人种草", "size": 20000, "itt": 15.4 / 1000, "spend": 6000},  # §6 ITT 15.4±1.0 /1000
    {"name": "信息流收割", "size": 12000, "itt": 15.0 / 1000, "spend": 4000},
    {"name": "Marketplace拉新", "size": 8000, "itt": 9.7 / 1000, "spend": 5000},  # MMM 口径 9.7±2.4
]
tot_inc = sum(a["size"] * a["itt"] for a in audiences)
tot_spend = sum(a["spend"] for a in audiences)
inc_per_dollar = tot_inc / tot_spend
assert abs(tot_inc - (20000 * 0.0154 + 12000 * 0.015 + 8000 * 0.0097)) < 1e-9

# --- ITT 在 channel-complete 合并成交上不受"转去 marketplace"影响 ---
treat = [1, 0, 1, 1, 0, 1, 0, 1, 1, 1, 0, 1]   # 含平台内+下游下单，一律计入 Y
ctrl = [1, 0, 0, 1, 0, 0, 0, 1, 0, 0, 0, 0]
d = itt_delta(treat, ctrl)
assert abs(d - (sum(treat) / len(treat) - sum(ctrl) / len(ctrl))) < 1e-12

print(f"κ(τ=0.75,φ=0)={kappa(0.75,0.0):.2f}  budget_ratio={under_investment_ratio(0.75,0.0,0.5):.4f}")
print(f"组合增量={tot_inc:.0f} 单/期  增量/美元={inc_per_dollar:.4f}")
print(f"ITT={d:.4f} (channel-complete, 不随结账渠道变化)")
print("[✓] 需求侧增量组合账测试通过")
```

## ④ 技能关联

- **接口/须被校验**：[[Skill-Marketing-Mix-Modeling]]：本卡是它的增量锚点——MMM 因收割渠道内生投放错记需求、粒度止于 channel/week（§4.2, p.6），其饱和系数不可当增量口径，须由受众级 ITT 校验。
- **前置/可组合**：[[Skill-GeoExperiment-Structural-MMM-Calibration]]：§5.4 的不可枚举退路（个体级 ambient ITT → geo/时间脉冲）与该卡同一降级顺序。
- **前置/可组合**：[[Skill-Channel-Saturation-Curve]]：α/β 中的 β 递减回报即该卡刻画的渠道饱和。
- **前置**：[[Skill-Long-Term-Holdout-Group-Design]]：ambient 受众级常驻对照是其受众级实例。
- **延伸**：[[Skill-Uplift-Modeling]]：个体级 δ̂(x) 用 heterogeneous-treatment-effect learner 拟合（§5.3, p.8）。
- **延伸**：[[Skill-KOL-ROI-Causal-Attribution]]：达人渠道的 τ/η 错记由本卡组合账口径承接。

## ⑤ 商业价值评估

- **ROI 预估（业务假设，非生产事实）**：论文仿真给出量级方向而非本品牌数值——τ=0.75、φ=0 时种草渠道仅获 25% 记功（§6, p.9），阈值法下预算只拿到 first-best 的 κ^(1/(1−β))（Prop.2, p.5）；若某母婴品牌种草预算占 30% 且长期按 attributed ROAS 分配，改组合账口径后预期把被错记的种草增量重新计入，具体幅度须用自有 ITT 实验库实测，不得直接引用论文模拟值作为生产结论。
- **实施难度**：⭐⭐⭐⭐☆；主要成本在 channel-complete 首方成交数据打通与受众级 ambient 分流工程，以及 marketplace 信号回传（φ）受平台政策压制，不在算法本身。
- **优先级**：⭐⭐⭐⭐☆；凡种草/达人预算占比高且按 attributed ROAS 分配的账户优先；人群不可枚举的纯拉新账户先走 geo 脉冲降级版。
