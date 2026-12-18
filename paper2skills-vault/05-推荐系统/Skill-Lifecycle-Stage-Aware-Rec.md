---
title: Lifecycle Stage Aware Recommendation — 用户生命周期感知推荐
doc_type: knowledge
module: 05-推荐系统
topic: lifecycle-stage-aware-rec
status: stable
created: 2026-07-17
updated: 2026-12-19
owner: self
source: prod-sync
roadmap_phase: phase1  # 2026-07/08/11 老卡无同族先例，按最保守 phase1 登记（R43）
---

# Skill-Lifecycle-Stage-Aware-Rec

> **领域**：05-推荐系统 | **类型**: 生命周期感知推荐

## ① 算法原理

母婴消费者的需求随用户生命周期阶段（备孕期→孕期→新生儿期→婴儿期→幼儿期）发生结构性跃迁，传统推荐系统将用户视为静态偏好载体，无法捕捉这种相变式转型。

解法是把"宝宝当前月龄"当成可推断隐变量 $\hat a_u$，用它替代静态用户向量做阶段过滤。商品 $i$ 有适用月龄区间 $[l_i,h_i]$、中心 $c_i=(l_i+h_i)/2$、距今天数 $\Delta t_i$，按 45 天半衰期加权反推：

$$\hat a_u=\frac{\sum_i 0.5^{\Delta t_i/45}\left(c_i+\Delta t_i/30\right)}{\sum_i 0.5^{\Delta t_i/45}}$$

排序分 $r(u,i)=\text{ctr}_i\cdot f(\hat a_u,l_i,h_i)$，$f=1.0$（命中当前月龄）、$0.6$（命中提前量 $\hat a_u+lead\in[l_i,h_i]$）、$0.15$（错阶段）；$lead=1.5$ 个月，对应奶粉段数与尺码换段要提前种草。关键假设：月龄是母婴需求的主导隐变量；商品适用月龄标签可靠（错标会把用户推到下一阶段）；近 120 天订单足以定位阶段，纯新用户须回退到月龄分桶热启。

## ② 母婴出海应用案例

**场景 A：独立站 + App 的奶粉换段召回**

- 数据源：独立站订单明细（近 120 天 SKU + 下单日）、Baby Registry 填写的预产期、SP-API `_GET_ALL_ORDERS_` 补 Amazon 端订单、App 埋点浏览。
- 决策动作：离线日更 $\hat a_u$，把 Stage 1 召回池整体切到 Stage 2/3，对进入换段窗（$\hat a_u+1.5$ 月落在段数区间）的用户提前推送订阅补货提醒与换段券。
- 量级（③ 复算，400 名会员样本）：月龄估计 MAE 2.55 个月；纯 CTR 排序时 69.2% 的用户 top-1 落在错阶段（top-1 恒为 `stage2_formula`），加阶段过滤后降到 4.0%，即约 65 个百分点的曝光从错段商品重定向到当前段与下一段。

**场景 B：TikTok Shop 跃迁人群的素材分桶投放**

- 数据源：TikTok Shop 订单流、直播间点击流、评论文本中抽取的"宝宝 8 个月/换 2 段"月龄线索。
- 决策动作：按 $\hat a_u$ 分桶建 ad group——学步鞋与训练杯素材只投 10-14 月龄桶，果泥/辅食器具投 6-12 月龄桶，不再对新生儿家长投幼儿品。
- 量级：③ 样本中 12 月龄以上用户占 65.2%，这部分人群的 top-1 在纯 CTR 排序下全部命中 `stage2_formula`（6-12 月龄），换桶后被替换为当前阶段与提前量窗口内的商品。

## ③ 代码模板

```python
import random

STAGES = [("新生儿期", 0.0, 1.0), ("婴儿期", 1.0, 12.0), ("幼儿期", 12.0, 36.0)]
# sku: (适用月龄下限, 适用月龄上限, 基础点击率)
CATALOG = {
    "newborn_swaddle": (0.0, 3.0, 0.031),
    "stage1_formula": (0.0, 6.0, 0.048),
    "stage2_formula": (6.0, 12.0, 0.052),
    "bottle_warmer": (1.0, 12.0, 0.027),
    "puree_set": (6.0, 15.0, 0.035),
    "stage3_formula": (12.0, 36.0, 0.044),
    "toddler_shoes": (12.0, 30.0, 0.029),
    "potty_seat": (18.0, 36.0, 0.021),
}
LEAD_MONTHS = 1.5  # 段数/尺码跃迁提前种草窗口


def stage_of(age_months: float) -> str:
    for name, lo, hi in STAGES:
        if lo <= age_months < hi:
            return name
    return STAGES[-1][0]


def make_cohort(n_users: int = 400, seed: int = 2026) -> list:
    """造会员样本：真实月龄 + 近 0-120 天与该月龄匹配的订单 (sku, 距今天数)。"""
    rng = random.Random(seed)
    cohort = []
    skus = sorted(CATALOG)
    for _ in range(n_users):
        true_age = round(rng.uniform(0.5, 34.0), 1)
        events = []
        for _ in range(rng.randint(3, 6)):
            bought_age = max(0.0, true_age - rng.uniform(0.0, 6.0))
            pool = [s for s in skus if CATALOG[s][0] <= bought_age <= CATALOG[s][1]]
            if pool:
                events.append((rng.choice(pool), rng.randint(0, 120)))
        cohort.append((true_age, events))
    return cohort


def estimate_age(events: list) -> float:
    """近期加权反推当前月龄：订单商品月龄中心 + 已过天数换算的月龄增量。"""
    if not events:
        return 0.0
    wsum = vsum = 0.0
    for sku, age_days in sorted(events):
        lo, hi, _ = CATALOG[sku]
        weight = 0.5 ** (age_days / 45.0)
        vsum += weight * ((lo + hi) / 2.0 + age_days / 30.0)
        wsum += weight
    return vsum / wsum


def rank_by_stage(age: float) -> list:
    """阶段感知排序：命中当前月龄满分，命中提前量打折，错阶段重罚。"""
    scored = []
    for sku in sorted(CATALOG):
        lo, hi, ctr = CATALOG[sku]
        if lo <= age <= hi:
            fit = 1.0
        elif lo <= age + LEAD_MONTHS <= hi:
            fit = 0.6
        else:
            fit = 0.15
        scored.append((sku, round(ctr * fit, 5)))
    return sorted(scored, key=lambda x: (-x[1], x[0]))


def main() -> None:
    cohort = make_cohort()
    blind_sku = sorted(CATALOG, key=lambda s: (-CATALOG[s][2], s))[0]
    errs = []
    hit_aware = hit_blind = 0
    for true_age, events in cohort:
        age = estimate_age(events)
        errs.append(abs(age - true_age))
        lo_a, hi_a, _ = CATALOG[rank_by_stage(age)[0][0]]
        lo_b, hi_b, _ = CATALOG[blind_sku]
        if lo_a - LEAD_MONTHS <= true_age <= hi_a + LEAD_MONTHS:
            hit_aware += 1
        if lo_b - LEAD_MONTHS <= true_age <= hi_b + LEAD_MONTHS:
            hit_blind += 1
    mae = sum(errs) / len(errs)
    aware_rate = hit_aware / len(cohort)
    blind_rate = hit_blind / len(cohort)
    assert len(cohort) == 400
    assert mae < 3.0
    assert aware_rate > blind_rate
    assert stage_of(7.5) == "婴儿期" and stage_of(20.0) == "幼儿期"
    print({"users": len(cohort), "age_mae_months": round(mae, 2),
           "stage_aware_top1": round(aware_rate, 3), "ctr_only_top1": round(blind_rate, 3),
           "toddler_share": round(sum(1 for a, _ in cohort if a >= 12) / len(cohort), 3)})
    print(f"错阶段 top-1 曝光 {1 - blind_rate:.1%} → {1 - aware_rate:.1%}（月龄 MAE {mae:.2f} 月）")
    print("[✓] Skill-Lifecycle-Stage-Aware-Rec 测试通过")


if __name__ == "__main__":
    main()
```

## ④ 技能关联

- 可组合：[[Skill-Baby-Age-Aware-Recommendation]]、[[Skill-Cross-Platform-Transfer-Rec]]、[[Skill-Customer-Churn-Prediction]]、[[Skill-LTV-Prediction-ZILN]]

## ⑤ 商业价值评估

- ROI预估：按 ③ 口径——错阶段 top-1 曝光从 69.2% 降到 4.0%。取试点人群 1.2 万名 0-34 月龄段活跃会员、月均 0.35 单、客单价 $34，月 GMV 约 $14.3 万；65 个百分点错配曝光修复按 2-4% 挽回率折算增量转化，年化 GMV 增量 16-32 万元，按 30% 毛利口径净利 5-10 万元。
- 实施难度：⭐⭐⭐☆☆
- 优先级：中
- 评估依据：只改召回过滤与投放分桶、不动模型主体，② 的月龄 MAE 与命中率均可由 ③ 直接复算；风险集中在商品月龄标签质量，需先做标签抽检。
