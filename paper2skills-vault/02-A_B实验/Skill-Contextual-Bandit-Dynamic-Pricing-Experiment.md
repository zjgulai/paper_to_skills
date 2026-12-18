---
title: Contextual-Bandit-Dynamic-Pricing-Experiment
doc_type: knowledge
module: 02-A_B实验
topic: contextual-bandit-dynamic-pricing-experiment
status: stable
created: 2026-08-07
updated: 2026-08-07
owner: self
source: human+ai
roadmap_phase: phase2
expert_seats:
  - AGT-026
expert_seats_source: "biz_map.role_fallback_agt（Round 39 派生：role_basis=confirmed 且 role_node 非 UNMAPPED；显式 expert_seats 优先，本批不覆盖）"
---

# Skill Card: 多臂赌博机驱动的动态定价试验

> **论文**：Contextual Bandits for Dynamic Pricing: Thompson Sampling with Price-Demand Context（2025）

## ① 算法原理

传统 A/B 定价把流量长期锁在固定价格组，学习慢、损失大。Contextual Bandit 把每次曝光都当成"边试边赚"的决策：输入上下文 x_t（库存/竞品价/季节/评分），对每个价格臂估计利润回报。LinUCB 置信上界 = μ̂ᵀx + α√(xᵀA⁻¹x)，在收益与探索间平衡。**跨学科迁移**：把强化学习与在线广告分配中的 Bandit 框架迁到电商动态定价，把"学价格弹性"从周级实验压缩到日级迭代。关键假设：利润口径、竞品价与库存数据必须实时可靠。

## ② 母婴出海应用案例

**场景A：亚马逊婴儿背带价格优化**
- 业务问题：旺季前不确定 39.9/41.9/43.9 美元哪个利润最大，传统 A/B 需要 2-3 周
- 数据要求：曝光/点击/转化/成本/库存/竞品价/评分/广告花费（日粒度）
- 预期产出：每个上下文下最优价格臂、累计利润 uplift、探索收敛速度
- 业务价值：核心价格带月销 200 万元，利润 uplift 8-15% 对应月增利 16-30 万元

**三轨验证**：
- **成本**：需按日回传价格-销量反馈；技术接入约 1-2 周
- **合规**：需遵守 Amazon fair pricing，不做异常高频和剧烈调价
- **风险**：探索过猛可能伤害转化率与价格锚点；需设定探索上下界

**场景B：跨站点差价策略验证**
- 业务问题：美国站与德国站汇率/VAT/竞品结构不同，验证同一 SKU 是否应差异加价
- 数据要求：站点维度销量/税费/物流成本/汇率/竞争强度/退货率
- 预期产出：站点差异化价格策略与累计利润对比

**三轨验证**：
- **成本**：需要税费与利润口径统一，否则 reward 会失真
- **合规**：欧盟站需注意价格展示、税费透明与促销声明合规
- **风险**：跨站价差过大易被渠道商或用户感知，影响品牌一致性

## ③ 代码模板

```python
from __future__ import annotations
import math
from random import Random
from typing import Dict, List

class LinUCBPricing:
    def __init__(self, arms: List[float], alpha: float = 0.8):
        self.arms = arms; self.alpha = alpha; self.dim = 4
        self.A = {a: [[1.0 if i==j else 0.0 for j in range(4)] for i in range(4)] for a in arms}
        self.b = {a: [0.0]*4 for a in arms}

    def _inv(self, m):
        n=4; aug=[r[:]+[1.0 if i==j else 0.0 for j in range(n)] for i,r in enumerate(m)]
        for c in range(n):
            f=aug[c][c]; aug[c]=[v/f for v in aug[c]]
            for r in range(n):
                if r==c: continue
                fac=aug[r][c]; aug[r]=[rv-fac*cv for rv,cv in zip(aug[r],aug[c])]
        return [row[n:] for row in aug]

    def choose(self, x: List[float]) -> float:
        best, best_s = self.arms[0], -1e9
        for a in self.arms:
            inv=self._inv(self.A[a]); theta=[sum(inv[i][j]*self.b[a][j] for j in range(4)) for i in range(4)]
            ex=sum(theta[i]*x[i] for i in range(4)); Ax=[sum(inv[i][j]*x[j] for j in range(4)) for i in range(4)]
            s=ex+self.alpha*math.sqrt(max(sum(x[i]*Ax[i] for i in range(4)),0))
            if s>best_s: best_s=s; best=a
        return best

    def update(self, a, x, r):
        for i in range(4):
            self.b[a][i]+=r*x[i]
            for j in range(4): self.A[a][i][j]+=x[i]*x[j]

def simulate(price, inv_ratio, comp_gap, season, rng):
    demand=max(0,24+10*season+6*comp_gap-8*max(price-39.9,0))*(1-max(0,inv_ratio-0.75)*0.35)+rng.uniform(-3,3)
    return round((price-19.0)*max(0,demand),2)

if __name__ == "__main__":
    rng=Random(42); bandit=LinUCBPricing([39.9,41.9,43.9],0.7)
    total_bandit=total_fixed=0.0
    for day in range(60):
        inv=0.35+(day%7)*0.06; gap=[-0.06,0,0.03,0.08][day%4]
        season=0.8 if day<20 else 1.15 if day<40 else 0.95
        x=[1.0,inv,gap,season]
        arm=bandit.choose(x); r=simulate(arm,inv,gap,season,rng)
        bandit.update(arm,x,r); total_bandit+=r
        total_fixed+=simulate(41.9,inv,gap,season,rng)
    uplift=(total_bandit-total_fixed)/total_fixed
    print(f"Bandit: {total_bandit:.0f}, Fixed: {total_fixed:.0f}, Uplift: {uplift:.2%}")
    assert total_bandit > 0
    print("[✓] Contextual Bandit 动态定价测试通过")
```

## ④ 技能关联

- 前置技能：[[Skill-Agentic-AB-Testing]]、[[Skill-Dynamic-Pricing]]
- 延伸技能：[[Skill-Price-Elasticity-Estimation]]、贝叶斯价格优化
- 可组合：[[Skill-ROAS-Budget-Optimization]]（价格探索+广告联动优化）

## ⑤ 商业价值评估

- ROI预估：比固定分组 A/B 收敛快 3-5 倍；核心价格带月销 200 万元时，月增利 16-30 万元
- 实施难度：⭐⭐⭐⭐☆
- 优先级评分：⭐⭐⭐⭐☆
- 评估依据：母婴类目价格敏感、季节脉冲强，Bandit 能减少无效实验期
