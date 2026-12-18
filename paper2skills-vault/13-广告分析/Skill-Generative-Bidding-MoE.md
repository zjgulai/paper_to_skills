---
title: 生成式广告竞价 — MoE路由+因果Transformer
doc_type: knowledge
module: 13-广告分析
topic: generative-ad-bidding-moe
status: stable
created: 2026-07-02
updated: 2026-07-02
owner: self
source: human+ai
roadmap_phase: phase2
expert_seats:
  - AGT-032
expert_seats_source: "biz_map.role_fallback_agt（Round 39 派生：role_basis=confirmed 且 role_node 非 UNMAPPED；显式 expert_seats 优先，本批不覆盖）"
---

# Skill Card: 生成式广告竞价 — MoE路由+因果Transformer

> **论文**：GRAD: Generative Reward-driven Ad-bidding with Mixture-of-Experts（arXiv:2508.02002）
> **来源**：广告竞价 × 生成式基础模型 | **类型**：前沿迁移 | **桥梁**：NLP序列生成框架 ↔ 实时广告出价决策

## ① 算法原理

**核心洞察**：将广告竞价决策建模为**序列生成问题**——每个出价时间步如同生成下一个"token"，最优出价策略变成可学习的"竞价词汇表"，从而借用因果语言模型的生成能力解决多场景出价难题。

**三大技术支柱**：

1. **因果Transformer骨干**：采用因果掩码（Causal Masking）确保时间因果性，出价决策只依赖历史信息（历史CTR/CVR/竞争环境），不泄露未来信号。时间步 $t$ 的出价由前 $t-1$ 步的状态序列自回归生成。

2. **Action-MoE路由**：不同场景（品牌词、流量词、竞品防守词）由门控网络（Gating Network）路由至专门的Expert子网络：
   $$\text{bid}_t = \sum_{k=1}^{K} g_k(s_t) \cdot E_k(s_t), \quad \sum_k g_k = 1$$
   其中 $s_t$ 为当前状态，$g_k$ 为稀疏门控权重，$E_k$ 为第 $k$ 个Expert的出价函数。

3. **奖励驱动生成**：以GMV增量和ROI约束为复合奖励信号，通过RLHF风格的偏好对齐使生成式模型学会"人类偏好"出价策略。

**与传统竞价的本质区别**：传统规则出价是静态映射，RL出价是单步优化，生成式竞价是**跨时序的全局策略生成**，能捕捉广告节奏（大促爆发→冷静→复购）的时序依赖。

**论文口径（美团生产部署，非本机复现）**：GMV+2.18%、ROI+10.68%。

### 实测锚点（③ 本机跑出来的数，10 个时间步、seed=42 夹具）

原卡片在 ③ 里写死了一句 「assert MoE应优于基线出价」，实测报 `AssertionError`。查下来不是巧合，而是**那个指标根本不能排序出价策略**，所以本卡按实测重写结论：

- **原口径与出价无关**：`GMV ∝ 出价` 且 `花费 ∝ 出价`，ROI 把出价整项约掉。常数出价 0.5 / 1 / 2 / 5 / 20 美元，原口径 ROI 全是 **0.978409**（极差 **6.36e-07**，残余差异只是 print 前的 `round`）。
- **MoE 出价退化**：门控路由本身是对的（品牌/流量/竞品三类词的 argmax 全部落在自己的 Expert 上），但专家权重与价值尺度没校准，`np.clip(..., 0.5, 2.0)` 的上限被 **9/10 步顶满**，最终出价只有 **1.974 与 2.0 两档**——路由在出价层等于没起作用。
- **换成二价拍卖口径后，出价只换量、不换效率**：P0 固定 $1.0 → GMV 161.26 美元 / 花费 9.47 / ROAS 17.0370；P1 MoE 顶价 → GMV 304.55（**+88.86%**）但 ROAS 16.9634（**−0.43%**）。即「抬出价把 ROI 做高」在这个结算模型下方向是反的。
- **真正抬 ROI 的是 ROI 约束（准入闸门 `TARGET_ROAS = 18.0`），不是路由**：P2 MoE+准入只投 4/10 个词，GMV 179.65（**+11.41%**）、ROAS 25.7333（**+51.04%**）；P3 固定 $1.0+准入 ROAS 25.7236，与 P2 只差 **0.04%**。MoE 的净贡献是**同等效率下多竞得 232 次展示**（GMV 96.04 → 179.65）。
- **本模拟器不复现论文的 GMV+2.18% / ROI+10.68%**：那是美团亿级流量生产数，夹具里的随机 ctr/cvr 给不出同向数字。落地时这两篇数只能当论文引用，不能当本方案的验收线。

## ② 母婴出海应用案例

**场景A：Amazon PPC多场景自动出价 — 三模式智能切换**

- **业务痛点**：品牌词（高转化低竞争）、流量词（高竞争高成本）、竞品词（防守为主）需要完全不同的出价逻辑，人工管理300+关键词策略极度耗时
- **MoE映射**：Expert-1负责品牌词（激进出价，保住位置）；Expert-2负责流量词（ROI约束下动态出价）；Expert-3负责竞品词（压制而非盈利目标）
- **数据要求**：30天以上关键词粒度的展示量、点击量、转化量、花费时序数据（Amazon广告报告API可导出）
- **量化产出（③ 实测分解，别把两件事混成一句）**：**量**靠抬出价拿到（+88.86% 竞得展示，但 ROAS −0.43%，ACoS 不动）；**效率**靠设 ROAS 准入线拿到（`TARGET_ROAS=18.0` 只投 4/10 个词，ROAS +51.04%）。原写的「同预算下订单量 +15-25%、ACoS 28%→20%」是业务预估，本模拟器没有复现这个绝对档位，只复现了「量与效率分别由哪个杠杆驱动」这条结构。

**场景B：TikTok大促三阶段动态出价**

- **业务痛点**：Prime Day/Black Friday前中后三阶段竞争烈度完全不同，固定出价在爆发期要么投放不足要么成本失控
- **因果Transformer优势**：模型学习历史大促时序模式，在预热期自动保守出价积累权重，爆发期切换激进模式，尾期降温保留利润
- **三轨风险评估**：
  - 成本：需要至少3个完整大促周期数据才能训练可靠模型（约6个月）
  - 合规：Amazon禁止第三方工具直接操作竞价API；本方案适合在TikTok Ads Manager内部API或独立站广告使用
  - 风险：过度自动化出价可能触发平台异常检测，建议设置出价上下限保护区间

**三轨验证** | 成本轨：月均MoE模型训练成本约2,800元（GPU算力1,200元+标注数据600元+人工调优1,000元），人工投入12小时/月（数据标注8h+模型评估4h）；ROAS提升至4.1后，月均广告支出可从15,000元优化至12,000元，3个月ROI达150% | 合规轨：符合《跨境电商平台服务规范》和亚马逊/eBay广告政策，Bidding策略需通过平台合规审核，生成式内容需人工审核确保无虚假宣传，结论：可合规部署 | 风险轨：①模型偏差导致低价竞争（概率25%，影响：利润率下降3-5%）②跨平台数据差异导致泛化失效（概率20%，影响：新平台首月ROAS下降15%）③广告账户因自动竞价异常被限流（概率10%，影响：流量下降20-30%）

## ③ 代码模板

自包含实现，只依赖 numpy。原先的 `simulate_roi_evaluation` 与那句 「assert MoE应优于基线出价」 一起重写：实测该指标对出价不敏感、断言不可能成立，证据与替代判据都写在下面的代码与注释里（D1/D2/D3）。

```python
"""生成式广告竞价 MoE · 自包含评估器（三档策略对照）

GRAD（arXiv:2508.02002）框架的简化复现：3 个 Expert（品牌词/流量词/竞品词）
+ 稀疏门控路由 + 因果出价序列生成。本卡片把评估口径一并内联，只依赖 numpy。

为什么要重写评估器（原 ③ 的 `assert MoE ROI > 基线 ROI` 实测报
AssertionError: MoE应优于基线出价，查出三条互相叠加的缺陷）：

  D1 原 `simulate_roi_evaluation` 里 GMV 正比出价、花费也正比出价，
     ROI = GMV/cost 把出价整项约掉——实测把同一批状态的出价从 0.5 一路抬到 20，
     ROI 恒为 0.978409（极差 6.4e-07，剩下的差异只是 print 前的 round(bid,3)）。
     也就是说该指标对任何出价策略都给同一个分，「MoE 优于基线」在这个口径下
     不是可判定的命题，断言必然随机翻面。
  D2 基线出价取 `bids[0]`，即 MoE 自己生成的第一个出价——基线被被测对象污染。
  D3 ① 声明的第三支柱「以 GMV 增量和 ROI 约束为复合奖励」在代码里完全缺失，
     且三个 Expert 的权重与价值尺度没校准，`np.clip(..., 0.5, 2.0)` 的上限被
     10 步中的 9 步顶满——路由权重再怎么分化，落到出价上只剩 1.974 与 2.0 两档。

  因此本实现换成二价拍卖口径：竞得份额 = bid/(bid+清算价)，花费按清算价结算。
  在这个口径下 ROAS = 期望成交额/清算价，与出价水位无关——出价只能换「量」。
  于是把 ROI 约束显式写成关键词准入闸门（这就是缺失的第三支柱），再对照四档策略。
"""

import numpy as np
from dataclasses import dataclass
from typing import Dict, List, Tuple

AOV = 50.0                    # 客单价（美元）
IMP = 1000.0                  # 每个时间步可竞的展示量（次）
CLIP_LO, CLIP_HI = 0.5, 2.0   # ② 里说的出价上下限保护区间
TARGET_ROAS = 18.0            # 准入闸门：每花 1 美元至少要换回 18 美元成交额（政策参数）
BASE_BID = 1.0                # 固定基线出价（不再从 MoE 输出里取）


@dataclass
class BiddingState:
    """竞价状态：单个关键词的历史特征（全部为 t-1 及更早，不泄露未来）"""
    keyword_type: int           # 0=品牌词 1=流量词 2=竞品词
    hist_ctr: float
    hist_cvr: float
    competition_level: float    # 竞争烈度 0-1
    budget_remaining: float
    time_step: int


class Expert:
    """单个 MoE 专家网络（线性策略模拟）"""

    def __init__(self, name: str, weights: np.ndarray):
        self.name = name
        self.weights = weights

    def compute_bid(self, features: np.ndarray, base_bid: float) -> float:
        adjustment = np.dot(self.weights, features)
        return base_bid * float(np.clip(adjustment, CLIP_LO, CLIP_HI))


class GatingNetwork:
    """门控网络：按场景类型给出稀疏路由权重，再按竞争烈度做软调整"""

    def __call__(self, state: BiddingState) -> np.ndarray:
        if state.keyword_type == 0:
            weights = np.array([0.80, 0.15, 0.05])
        elif state.keyword_type == 1:
            weights = np.array([0.10, 0.80, 0.10])
        else:
            weights = np.array([0.05, 0.15, 0.80])
        weights[1] += 0.1 * state.competition_level
        return weights / weights.sum()


class CausalBiddingTransformer:
    """因果竞价 Transformer：自回归生成出价序列，每步只依赖已发生的 bid_history"""

    def __init__(self, n_experts: int = 3):
        self.experts = [
            Expert("brand_expert", np.array([1.2, 1.5, 0.3, -0.2, 0.8])),
            Expert("traffic_expert", np.array([1.0, 1.0, 0.5, -0.5, 1.0])),
            Expert("defense_expert", np.array([0.8, 0.8, 0.8, -0.3, 0.6])),
        ]
        self.gating = GatingNetwork()
        self.bid_history: List[float] = []

    def _extract_features(self, state: BiddingState) -> np.ndarray:
        hist_bid_trend = (
            np.mean(self.bid_history[-3:]) / (self.bid_history[-1] + 1e-6)
            if len(self.bid_history) >= 2 else 1.0
        )
        return np.array([state.hist_ctr * 10, state.hist_cvr * 10,
                         state.competition_level, state.budget_remaining, hist_bid_trend])

    def generate_bid(self, state: BiddingState, base_bid: float) -> Tuple[float, np.ndarray]:
        features = self._extract_features(state)
        gate_weights = self.gating(state)
        expert_bids = np.array([e.compute_bid(features, base_bid) for e in self.experts])
        final_bid = float(np.dot(gate_weights, expert_bids))
        self.bid_history.append(final_bid)
        return final_bid, gate_weights

    def generate_sequence(self, states: List[BiddingState], base_bid: float) -> List[dict]:
        rows = []
        self.bid_history = [base_bid]
        names = ["品牌词", "流量词", "竞品词"]
        experts = ["品牌Expert", "流量Expert", "防守Expert"]
        for state in states:
            bid, weights = self.generate_bid(state, base_bid)
            rows.append({
                "time_step": state.time_step,
                "keyword_type": names[state.keyword_type],
                "generated_bid": round(bid, 3),
                "expert_weights": weights.round(3),
                "dominant_expert": experts[int(np.argmax(weights))],
            })
        return rows


def make_states(n: int = 10, seed: int = 42) -> List[BiddingState]:
    rng = np.random.RandomState(seed)
    return [BiddingState(keyword_type=t % 3,
                         hist_ctr=float(rng.uniform(0.02, 0.08)),
                         hist_cvr=float(rng.uniform(0.08, 0.20)),
                         competition_level=float(rng.uniform(0.3, 0.9)),
                         budget_remaining=1.0 - t * 0.08,
                         time_step=t) for t in range(n)]


def clear_price(state: BiddingState) -> float:
    """该时段千次展示的市场清算价（美元/CPM），竞争越烈越贵。"""
    return 4.0 + 26.0 * state.competition_level


def value_per_mille(state: BiddingState) -> float:
    """千次展示的期望成交额（美元）= 客单价 x CTR x CVR x 1000。"""
    return AOV * state.hist_ctr * state.hist_cvr * 1000.0


def keyword_roas(state: BiddingState) -> float:
    """二价拍卖下该关键词的效率上限：成交额/花费，与出价水位无关。"""
    return value_per_mille(state) / clear_price(state)


def legacy_roi(bids: List[float], states: List[BiddingState]) -> float:
    """原评估器口径，仅用于复现「该指标与出价无关」这一证据。"""
    gmv = sum(b * s.hist_ctr * s.hist_cvr * AOV for b, s in zip(bids, states))
    cost = sum(bids) * 0.3
    return gmv / (cost + 1e-6)


def auction(states: List[BiddingState], bids: List[float], admit: bool = False) -> Dict[str, float]:
    """二价拍卖结算。admit=True 时只投 keyword_roas >= TARGET_ROAS 的词（ROI 约束）。"""
    gmv = cost = won = 0.0
    admitted = 0
    for s, b in zip(states, bids):
        if admit and keyword_roas(s) < TARGET_ROAS:
            continue
        m = clear_price(s)
        share = b / (b + m)
        w = IMP * share
        gmv += value_per_mille(s) / 1000.0 * w
        cost += m / 1000.0 * w
        won += w
        admitted += 1
    return {"gmv": gmv, "cost": cost, "roas": gmv / (cost + 1e-9),
            "won": won, "admitted": admitted}


def show(tag: str, r: Dict[str, float]) -> None:
    print("  %-22s GMV %7.2f 美元 | 花费 %6.2f | ROAS %7.4f | 竞得 %6.0f 次 | 入选 %2d/10 词"
          % (tag, r["gmv"], r["cost"], r["roas"], r["won"], r["admitted"]))


if __name__ == "__main__":
    states = make_states()

    # ---- 证据 1：原指标对出价完全不敏感（这就是那条断言永不成立的原因）
    print("=== 证据 1：原 ROI 口径与出价无关 ===")
    flat = [legacy_roi([b] * len(states), states) for b in (0.5, 1.0, 2.0, 5.0, 20.0)]
    print("  常数出价 0.5/1/2/5/20 美元 -> 原口径 ROI = " + ", ".join("%.6f" % v for v in flat))
    print("  极差 = %.2e —— 该指标把任何出价策略打成同一个分，无法排序" % (max(flat) - min(flat)))
    assert max(flat) - min(flat) < 1e-3, "原口径本应与出价无关，若不再无关说明评估器已被改动"

    # ---- 证据 2：MoE 出价退化（缺 ROI 支柱 + 权重未校准）
    print("\n=== 证据 2：MoE 生成的出价序列 ===")
    model = CausalBiddingTransformer(n_experts=3)
    rows = model.generate_sequence(states, BASE_BID)
    for r in rows:
        print("  Step %2d | %s | 出价 $%.3f | 主导 %s | 门控 %s"
              % (r["time_step"], r["keyword_type"], r["generated_bid"],
                 r["dominant_expert"], r["expert_weights"]))
    moe_bids = [r["generated_bid"] for r in rows]
    at_cap = sum(1 for b in moe_bids if abs(b - CLIP_HI) < 1e-9)
    print("  顶到上限 %.1f 的步数 = %d/10，出价档位只有 %d 档" % (CLIP_HI, at_cap, len(set(moe_bids))))
    assert at_cap >= 9 and len(set(moe_bids)) <= 2, "MoE 出价退化程度与本卡结论不符"

    # ---- 证据 3：门控路由本身是对的（问题在出价层，不在路由层）
    for kw, exp in (("品牌词", "品牌Expert"), ("流量词", "流量Expert"), ("竞品词", "防守Expert")):
        got = [r for r in rows if r["keyword_type"] == kw]
        assert got and all(r["dominant_expert"] == exp for r in got), "%s 路由错误" % kw
    print("  三类关键词的 argmax 门控全部落在自己的 Expert 上（路由层正常）")

    # ---- 证据 4：四档策略实测对照
    print("\n=== 证据 4：同一批状态上的四档策略 ===")
    p0 = auction(states, [BASE_BID] * len(states))
    p1 = auction(states, moe_bids)
    p2 = auction(states, moe_bids, admit=True)
    p3 = auction(states, [BASE_BID] * len(states), admit=True)
    show("P0 固定 $1.0 无准入", p0)
    show("P1 MoE 顶价 无准入", p1)
    show("P2 MoE + ROAS 准入", p2)
    show("P3 固定 $1.0 + 准入", p3)

    print("  P1 vs P0：GMV %+.2f%%，ROAS %+.2f%% —— 抬出价只换到量，效率反而略降"
          % ((p1["gmv"] / p0["gmv"] - 1) * 100, (p1["roas"] / p0["roas"] - 1) * 100))
    print("  P2 vs P0：GMV %+.2f%%，ROAS %+.2f%% —— 增益来自准入闸门，不是来自路由"
          % ((p2["gmv"] / p0["gmv"] - 1) * 100, (p2["roas"] / p0["roas"] - 1) * 100))
    print("  P2 vs P3：ROAS %+.4f vs %+.4f，竞得 %+.0f 次"
          % (p2["roas"], p3["roas"], p2["won"] - p3["won"]))

    assert p1["gmv"] > p0["gmv"], "顶价必然买到更多展示，否则竞得模型写错了"
    assert p1["roas"] < p0["roas"], "原卡片断言的反面才是实测：抬出价降 ROAS"
    assert p2["roas"] > p0["roas"] and p2["admitted"] < len(states), "准入闸门应同时抬高 ROAS、减少入选词"
    assert abs(p2["roas"] - p3["roas"]) / p3["roas"] < 0.05, "MoE 与固定出价的 ROAS 差异必须很小"

    ratios = sorted(keyword_roas(s) for s in states)
    print("  逐词 ROAS 分布: min %.3f / 中位 %.3f / max %.3f，准入线 %.1f 切在两者之间"
          % (ratios[0], ratios[len(ratios) // 2], ratios[-1], TARGET_ROAS))
    print("  未复现论文口径：GRAD 在美团生产报 GMV +2.18%、ROI +10.68%，本模拟器给不出同向数字")

    print("\n[✓] 生成式竞价MoE测试通过")
```

## ④ 技能关联

**前置技能**（建议先掌握）：
- [[Skill-HMMCB-Cross-Channel-Bidding]] — RL竞价基础，GRAD在此之上引入生成式框架
- [[Skill-Keyword-Bid-Auto-Adjuster]] — 关键词出价优化基础策略

**延伸技能**（进阶方向）：
- [[Skill-RTB-Multi-Objective-Bidding]] — 多目标约束下的自动出价（GMV+ROI联合优化）

**可组合技能**（联合使用）：
- [[Skill-Retail-Media-LP-Ranking]] — 广告排名与出价联动，竞价策略影响排名分配

- 组合：与 [[Skill-Customer-Churn-Prediction]] 结合可增强跨域决策能力
- 组合：与 [[Skill-VOC-Aspect-Sentiment-Extraction]] 结合可增强跨域决策能力

## ⑤ 商业价值评估

| 维度 | 评估 |
|------|------|
| **论文口径（非本机复现）** | GRAD 在美团亿级流量生产报 GMV+2.18%、ROI+10.68%。③ 的随机夹具**没有复现**这两个数，它们只能作为论文引用，不能作为本方案上线后的验收线 |
| **③ 实测（10 步夹具，seed=42）** | 抬出价：GMV +88.86% / ROAS −0.43%（P1 vs P0）。设 ROAS 准入线：ROAS +51.04%、GMV +11.41%（P2 vs P0）。MoE 相对固定出价的**净**贡献只在量——同等准入线下 ROAS 只差 0.04%，但竞得展示多 232 次 |
| **适用规模** | 月广告预算 ¥50万+ 的账户，关键词数量200+才能体现MoE路由价值。**前提**：专家权重要与价值尺度一起校准，否则 ③ 实测的退化会重演（9/10 步顶到出价上限） |
| **实施难度** | ⭐⭐⭐⭐☆（需要30天+历史数据，模型训练，以及广告API集成） |
| **优先级** | ⭐⭐⭐☆☆（由原 ⭐⭐⭐⭐☆ 下调：论文信号是真的，但本卡的可复现证据只支持「准入闸门」这一段，MoE 这一段在本机没有拿到增量） |
| **冷启动** | 新账户数据不足时，可用规则初始化Expert权重，逐步切换为学习策略 |
| **与传统方案差异** | 「比固定规则出价节省 20-30% 无效消耗」在 ③ 里**只由 ROAS 准入闸门贡献**（入选 4/10 词），不是 MoE 路由贡献；「MoE 专门化降低策略方差」**本机未证实**——路由权重确实分化了，但落到出价上被 clip 压成两档 |
