---
title: Bundle Recommendation Complementary — 互补商品捆绑推荐
doc_type: knowledge
module: 05-推荐系统
topic: bundle-recommendation-complementary
status: stable
created: 2026-07-17
updated: 2026-10-28
owner: self
source: human+ai
roadmap_phase: phase1  # 2026-07/08/11 老卡无同族先例，按最保守 phase1 登记（R43）
---

# Skill-Bundle-Recommendation-Complementary

> **依据**：订单篮共现统计（support / lift）+ 品类货架位（function slot）。无监督，不需要曝光或点击日志，只需要订单行。
> **类型**：关联规则挖掘 + 约束组合优化
> **反直觉来源**：**lift 高不等于该组捆**。lift 只衡量「同现强度」，不衡量「互补性」。两个竞品奶粉品牌在大促捆绑页同时被曝光时，lift 会被促销日历抬高，但它们互为替代——放进同一捆只会自我蚕食。真正的互补要同时满足两个方向相反的条件：**同现强（lift ≥ 1.2）且二选一弱（exclusivity < 0.5）**。
> **③ 实测**：4,000 笔合成订单篮 / 8 个 SKU / 28 个候选对 → 6 组 `COMPLEMENT`、1 组 `SUBSTITUTE`（奶粉 A×B：共现 17、lift 0.17、二选一 0.97）。吸奶器锚点出捆 3 件、合计 ¥1,057、综合毛利率 42.6%；婴儿车锚点 lift 3.20 但综合毛利率 34.2% < 35% 门槛 → **不出捆**。

## ① 算法原理

### 1. 从订单篮到共现统计

订单篮是一组「同一笔订单内的 SKU 集合」。对候选对 $(a,b)$，记 $N$ 为总订单数，$n_a$、$n_b$、$n_{ab}$ 分别为含 $a$、含 $b$、同时含两者的订单数：

$$\text{support}(a,b)=\frac{n_{ab}}{N},\qquad \text{conf}(a\to b)=\frac{n_{ab}}{n_a},\qquad \text{lift}(a,b)=\frac{n_{ab}\cdot N}{n_a\cdot n_b}$$

其中 lift 是唯一与方向无关、且已扣除单品自身热度的量：$\text{lift}>1$ 表示同现频率高于「两件各自独立出现在各自订单里」的期望。support 用来防止「小众组合被偶然放大」，confidence 用来看推荐方向的强度（$a\to b$ 与 $b\to a$ 不同）。

### 2. 互补 vs 替代：两个方向相反的判据

lift 单用会把替代误判为互补。补一个**互斥指数**（本文记作「二选一」），衡量「买了其中一个的订单里，另一个有多大概率不出现」：

$$E_{ab}=1-\frac{n_{ab}}{\min(n_a,n_b)}\in[0,1]$$

- $E_{ab}\to 1$：两件几乎从不进同一个篮子 → 二选一特征；
- $E_{ab}\to 0$：两件高度绑定 → 绑定特征。

判别规则：

| 关系 | 条件 | 业务含义 |
|---|---|---|
| `SUBSTITUTE` | **同货架位** 且 $E_{ab}\ge 0.75$ 且 $\text{lift}<1$ | 替代品，不得同捆 |
| `COMPLEMENT` | $E_{ab}<0.5$ 且 $\text{lift}\ge 1.2$ | 互补品，可同捆 |
| `WEAK` | 其余 | 无结论，不参与组捆 |

「同货架位」是替代的**必要条件**，不是充分条件。这一条必须写进假设：跨类目的「零共现」只说明两个购物任务互不重叠（买婴儿车的客户和买奶粉的客户是两拨人），不构成替代。反过来，**同货架位也不自动是替代**——③ 的实测里玻璃奶瓶与硅胶奶瓶同属「喂养器具」，但共现 278 笔、lift 1.78、二选一 0.33，被判为 `COMPLEMENT`（家长会同时买两只不同用途的奶瓶）。所以货架位只做「准入」，真正的判决由 $E_{ab}$ 和 lift 给出。

### 3. 小样本收缩：lift 在对数尺度上会爆

lift 的分母是 $n_a\cdot n_b$，两件冷门 SKU 只要共现 2 次就能得到 lift = 30 这种数字。所以排序分不能直接用 lift：

$$\text{score}(a,b)=\ln\big(\text{lift}(a,b)\big)\cdot\frac{n_{ab}}{n_{ab}+K},\qquad K=20$$

第二项是 Beta 先验式的收缩因子：$n_{ab}\ll K$ 时把分数压向 0，$n_{ab}\gg K$ 时几乎不惩罚。同时设 `min_co=8` 的硬下限，支撑不足的对直接判 `WEAK`，不进入排序——这是「宁可不推，不推噪声」的具体实现。取对数是因为 lift 的分布右偏严重（1.2 与 3.2 的差距远小于 3.2 与 30 的差距，后者多半是噪声）。

### 4. 约束组捆：贪心 + 三类硬约束

组捆本质是带约束的最大覆盖问题（每件商品只能选一次、每个货架位只能出一个、替代对冲突、毛利率下限），是 NP-hard 的。用贪心求解，目标函数为与已选集合的互补分之和：

1. **货架位约束**：一个捆里每个 category 最多一件（不能出现两个奶瓶）；
2. **替代否决**：候选与已选任一件构成 `SUBSTITUTE` 则整件淘汰（一票否决，不是扣分）；
3. **毛利率门槛**：$\dfrac{\sum_i p_i m_i}{\sum_i p_i}\ge \rho$（默认 $\rho=0.35$），不过线则**整捆不出**，而不是降级输出。

贪心每轮选「与已选集合互补分之和最大且通过全部约束」的一件，直到达到件数上限或无候选。贪心不保证全局最优，但在这个规模（单锚点候选 < 100）与这个目标（近似次模）上差距可忽略，且能解释——运营能看懂为什么选了这一件。

### 5. 关键假设与失效边界

- **品类树必须准确**。货架位映射错了，替代和互补会一起错。这是全流程唯一的人工重活。
- **共现不是因果增量**。lift 高只说明一起买，不说明是捆绑让它一起买。真实增量要靠 A/B 或 MNL 估计，本卡不含。
- **促销会污染 lift**。大促期间的满减、凑单会把不相关商品塞进同一篮。生产上应对促销期订单降权或单独建模。
- **冷启动 SKU 无解**。新品没有共现，只能退回内容/类目相似度。

**实测锚点**（③ 的 4,000 笔合成订单篮）：婴儿车锚点候选对 lift 3.20 但组捆综合毛利率 34.2% < 35% 门槛 → 不出捆；对照吸奶器锚点出捆 3 件、合计 ¥1,057、综合毛利率 42.6%。

## ② 母婴出海应用案例

**场景 A：双边电动吸奶器（¥899）做「哺乳三件套」捆绑**

- **业务问题**：吸奶器是低频高客单的引流款，单独卖的毛利率 42%，但客户从浏览到下单周期长，且买完就走。后台能看到 1,531 笔含吸奶器的订单里有 973 笔同时含储奶袋（占 63.6%），可详情页只做了单点「买了又买」，没有成套方案，等于把这层关联白白浪费。
- **数据要求**：近 90 天订单行（`order_id`、`sku`、`qty`、成交价）；SKU 成本表（算毛利率）；SKU→品类货架位映射表。**不需要用户 ID**，因此不触达 GDPR / CCPA 的个人数据口径。
- **预期产出**：吸奶器 × 储奶袋 → 共现 973、lift 2.27、二选一 0.13 → `COMPLEMENT`；吸奶器 × 奶瓶 → lift 1.36、二选一 0.48 → `COMPLEMENT`；吸奶器 × 硅胶奶瓶 lift 1.77。锚点出捆 = 吸奶器(¥899) + 储奶袋(¥69) + 硅胶奶瓶(¥89)，合计 ¥1,057，综合毛利率 **42.6%**。同货架位的玻璃奶瓶被货架位约束挡掉，两个奶粉品牌根本不进入候选。
- **业务动作**：详情页与加购后弹窗上「一键加购全套」；储奶袋是耗材，按 30/60 天做复购提醒（这是捆绑之外的第二个收益来源，不计入 ⑤ 的算式）。

**场景 B：两个奶粉品牌的替代识别，决定「任选组合」能不能做**

- **业务问题**：运营想做一个「1 段奶粉任选 + 奶瓶」的组合，把两个主力奶粉品牌都放进去让客户挑。表面上是给了更多选择，实际是两个自有 SKU 互相蚕食，而且两个品牌的进货成本与毛利率不同（A 28% / B 30%），任选意味着毛利不可控。
- **数据要求**：同上，另加品牌字段。关键只看一个量：两件在订单篮里的共现次数。
- **预期产出**：奶粉 A × 奶粉 B → 共现 **17** 笔（且这 17 笔全部来自随机噪声订单，不是真实共购）、lift **0.17**、二选一 **0.97** → `SUBSTITUTE`。数据自己给出结论：这两件几乎从不同时出现在一个篮子里。算法据此把两者设为互斥，同一捆里只能出现一个。
- **业务动作**：捆绑只保留毛利率更高的 B（30%），A 走单独促销；同时把 A×B 的「二选一」值（0.97）作为品牌切换率监控指标，若某月跌到 0.8 以下，说明客户开始同时买两个品牌，是「囤货」或「换奶失败」的信号，需要看客服工单。

**口径说明**：以上阈值（`min_co=8`、`lift ≥ 1.2`、二选一 ≥ 0.75、毛利率 ≥ 35%）为业务参数，由 ③ 的合成夹具标定，**未在真实订单流上做标注校准**；场景中的 973 / 1,531 等数字来自 ③ 的合成数据，仅用于演示判据如何落地，不是真实经营数据。

## ③ 代码模板

```python
"""
Skill-Bundle-Recommendation-Complementary
互补商品捆绑推荐：从订单篮挖掘「互补 vs 替代」，再在毛利率与货架位约束下组捆。
依赖：标准库 + numpy。固定随机种子，输出跨进程可复现。
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import combinations

import numpy as np


@dataclass(frozen=True)
class Item:
    sku: str
    name: str
    category: str
    price: float
    margin_rate: float


CATALOG = {
    "pump":      Item("pump", "双边电动吸奶器", "泵奶设备", 899.0, 0.42),
    "bag":       Item("bag", "储奶袋 200ml×100", "储奶耗材", 69.0, 0.48),
    "glass":     Item("glass", "玻璃奶瓶 240ml", "喂养器具", 99.0, 0.45),
    "silicone":  Item("silicone", "硅胶奶瓶 160ml", "喂养器具", 89.0, 0.45),
    "formula_a": Item("formula_a", "配方奶粉 A 1段", "配方奶粉", 328.0, 0.28),
    "formula_b": Item("formula_b", "配方奶粉 B 1段", "配方奶粉", 298.0, 0.30),
    "stroller":  Item("stroller", "高景观婴儿车", "出行大件", 1899.0, 0.35),
    "carseat":   Item("carseat", "0-4岁安全座椅", "汽车安全", 1299.0, 0.33),
}


def generate_baskets(n: int = 4000, seed: int = 7) -> list[frozenset[str]]:
    """合成订单篮：泵奶 / 奶粉 / 出行 三种购物任务 + 随机单件噪声。"""
    rng = np.random.default_rng(seed)
    skus = list(CATALOG)
    baskets = []
    for _ in range(n):
        u = rng.random()
        b: set[str] = set()
        if u < 0.34:                                  # 泵奶任务
            b.add("pump")
            if rng.random() < 0.72:
                b.add("bag")
            if rng.random() < 0.55:
                b.add("glass")
                if rng.random() < 0.35:               # 同槽位加购（备用奶瓶）
                    b.add("silicone")
        elif u < 0.58:                                # 奶粉任务：A/B 二选一
            b.add("formula_a" if rng.random() < 0.55 else "formula_b")
            if rng.random() < 0.62:
                b.add("glass")
        elif u < 0.80:                                # 出行任务
            b.add("stroller")
            if rng.random() < 0.66:
                b.add("carseat")
        else:                                         # 噪声 / 单件
            k = int(rng.integers(1, 3))
            idx = rng.choice(len(skus), size=k, replace=False)
            b.update(skus[int(i)] for i in idx)
        baskets.append(frozenset(b))
    return baskets


@dataclass(frozen=True)
class PairStats:
    a: str
    b: str
    n_both: int
    lift: float
    exclusivity: float      # 1 - n_ab / min(n_a, n_b)：越高越像「二选一」
    relation: str           # COMPLEMENT / SUBSTITUTE / WEAK


def count_baskets(baskets):
    single: dict[str, int] = {}
    pair: dict[tuple[str, str], int] = {}
    for b in baskets:
        for s in b:
            single[s] = single.get(s, 0) + 1
        for p in combinations(sorted(b), 2):
            pair[p] = pair.get(p, 0) + 1
    return single, pair


def classify_pair(a, b, single, pair, n,
                  min_co=8, lift_min=1.2,
                  subst_excl=0.75, comp_excl=0.5) -> PairStats:
    """lift 判同现强度，exclusivity 判二选一；同货架位是「替代」的必要条件。"""
    n_ab = pair.get(tuple(sorted((a, b))), 0)
    n_a, n_b = single[a], single[b]
    lift = (n_ab * n) / (n_a * n_b)
    excl = 1.0 - n_ab / min(n_a, n_b)
    same_slot = CATALOG[a].category == CATALOG[b].category
    if n_ab < min_co:
        rel = "WEAK"                       # 支撑不足：lift 再高也是小样本噪声
    elif same_slot and excl >= subst_excl and lift < 1.0:
        rel = "SUBSTITUTE"
    elif excl < comp_excl and lift >= lift_min:
        rel = "COMPLEMENT"
    else:
        rel = "WEAK"
    return PairStats(a, b, n_ab, round(lift, 4), round(excl, 4), rel)


SHRINK_K = 20.0


def pair_score(ps: PairStats) -> float:
    """log-lift × 贝叶斯收缩：同等 lift 下，只有几条共现的组合不许排到前面。"""
    if ps.relation != "COMPLEMENT":
        return 0.0
    return math.log(ps.lift) * (ps.n_both / (ps.n_both + SHRINK_K))


def build_bundle(anchor, stats, max_items=3, min_margin_rate=0.35,
                 min_score=0.15) -> dict:
    """贪心组捆：每货架位最多一件，任一替代关系一票否决，毛利率不过线不出。"""
    chosen = [anchor]
    cats = {CATALOG[anchor].category}
    while len(chosen) < max_items:
        best, best_s = None, min_score
        for sku in CATALOG:
            if sku in chosen or CATALOG[sku].category in cats:
                continue
            s, ok = 0.0, False
            for c in chosen:
                ps = stats.get(tuple(sorted((c, sku))))
                if ps is None or ps.relation == "SUBSTITUTE":
                    ok = False
                    break
                if ps.relation == "COMPLEMENT":
                    ok, s = True, s + pair_score(ps)
            if ok and s > best_s:
                best, best_s = sku, s
        if best is None:
            break
        chosen.append(best)
        cats.add(CATALOG[best].category)

    items = [CATALOG[s] for s in chosen]
    total = sum(i.price for i in items)
    margin = sum(i.price * i.margin_rate for i in items)
    rate = margin / total
    keep = rate >= min_margin_rate
    return {
        "anchor": anchor,
        # 毛利率不过线就整体不出捆：宁可空手，不发亏钱的组合
        "skus": chosen if keep else [],
        "total_price": round(total, 2),
        "gross_margin": round(margin, 2),
        "margin_rate": round(rate, 4),
        "passes_margin": keep,
    }


def run_demo() -> None:
    baskets = generate_baskets()
    n = len(baskets)
    single, pair = count_baskets(baskets)
    stats = {p: classify_pair(p[0], p[1], single, pair, n)
             for p in combinations(sorted(CATALOG), 2)}

    print("=" * 70)
    print("Bundle Recommendation Complementary — 互补捆绑推荐")
    print("=" * 70)
    print(f"订单篮 {n} 笔 / SKU {len(CATALOG)} 个 / 候选对 {len(stats)} 组")

    for rel in ("COMPLEMENT", "SUBSTITUTE"):
        rows = [p for p in stats.values() if p.relation == rel]
        print(f"\n[{rel}] {len(rows)} 组")
        for p in sorted(rows, key=lambda x: -x.lift):
            print(f"  {CATALOG[p.a].name} × {CATALOG[p.b].name}  "
                  f"共现={p.n_both:4d} lift={p.lift:5.2f} "
                  f"二选一={p.exclusivity:.2f} 得分={pair_score(p):.3f}")

    bundle = build_bundle("pump", stats)
    stroller_bundle = build_bundle("stroller", stats)
    for b in (bundle, stroller_bundle):
        print(f"\n[捆绑方案] 锚点 = {CATALOG[b['anchor']].name}")
        for sku in b["skus"]:
            it = CATALOG[sku]
            print(f"  - {it.name:<18} {it.category:<6} ¥{it.price:>7.2f} "
                  f"毛利率 {it.margin_rate:.0%}")
        print(f"  候选合计 ¥{b['total_price']:.2f} / 毛利 ¥{b['gross_margin']:.2f} "
              f"/ 综合毛利率 {b['margin_rate']:.1%} / 出捆={b['passes_margin']}")

    # 1) 真互补：吸奶器 → 储奶袋
    p_bag = stats[("bag", "pump")]
    assert p_bag.relation == "COMPLEMENT" and p_bag.lift > 2.0, "互补对漏判"
    assert p_bag.exclusivity < 0.5, "互补对不应高二选一"

    # 2) 真替代：两奶粉品牌互斥，且 lift < 1
    p_milk = stats[("formula_a", "formula_b")]
    assert p_milk.relation == "SUBSTITUTE", "替代对漏判"
    assert p_milk.exclusivity > 0.9 and p_milk.lift < 1.0

    # 3) 同槽位但常同购（备用奶瓶）→ 数据判互补，不是替代
    assert stats[("glass", "silicone")].relation == "COMPLEMENT", "同槽位共购被误判为替代"

    # 4) 组捆：只收互补；替代品牌不得同捆；同货架位只留一件
    assert bundle["skus"][0] == "pump" and "bag" in bundle["skus"]
    assert sum(CATALOG[s].category == "喂养器具" for s in bundle["skus"]) == 1
    assert not {"formula_a", "formula_b"} & set(bundle["skus"]), "替代品牌进了同一捆"
    assert bundle["margin_rate"] >= 0.35 and bundle["passes_margin"]

    # 5) 毛利率硬约束：婴儿车+安全座椅 34.2% < 35% 门槛 → 整捆不出
    assert stroller_bundle["margin_rate"] < 0.35
    assert stroller_bundle["skus"] == [] and not stroller_bundle["passes_margin"]

    # 6) 收缩项：同 lift 下小样本必须排在后面
    assert pair_score(PairStats("x", "y", 5, 2.5, 0.2, "COMPLEMENT")) < \
           pair_score(PairStats("x", "y", 500, 2.5, 0.2, "COMPLEMENT"))

    # 7) 弱关联（跨类目且近乎零共现）不得判互补
    assert stats[("formula_a", "pump")].relation == "WEAK"

    print("\n[✓] Skill-Bundle-Recommendation-Complementary 测试通过")


if __name__ == "__main__":
    run_demo()
```

## ④ 技能关联

- 前置：[[Skill-Matrix-Factorization]]（订单篮稀疏、pair 共现不足时，先用隐向量做召回补全，再进 pair 统计）
- 前置：[[Skill-IIA-Substitution-Pattern-Analysis]]（替代结构的参数化版本；本卡用二选一指数据判替代，Nested Logit 给出可解释的品类树与替代弹性）
- 可组合：[[Skill-Diversity-Reranking-SMMR]]（组捆结果在页面上还要做多样性重排，避免每个锚点都推同一件耗材）
- 可组合：[[Skill-Price-Sensitive-Recommendation]]（毛利率门槛本质是价格/成本约束，两卡共用价格与成本口径）
- 延伸：[[Skill-MNL-Purchase-Choice-Model]]（把「买不买这一捆」建成选择模型，能估增量而非只算共现）
- 可组合：[[Skill-Topological-Data-Analysis-Cross-Sell]]（跨类目的隐性关联销售路径，补 pair 挖掘看不到的高阶结构）

## ⑤ 商业价值评估

- **ROI 算式与口径**

  $$\text{年增量毛利}\approx \text{日曝光}\times 365\times \text{CTR}\times \text{加购率}\times \bar{p}\times \bar{m}\times \lambda-\text{维护成本}$$

  代入单店假设：日曝光 5,000 次、CTR 3%、加购率 15%、加购件均价 $\bar p=¥69$、加购件毛利率 $\bar m=44\%$、增量折损系数 $\lambda=0.6$（扣掉本来就会单独购买的那部分）：

  $$\text{年增量毛利}\approx 5000\times365\times0.03\times0.15\times69\times0.44\times0.6\approx 14.9\ \text{万元}$$

  维护成本：搭建 3-5 人日（品类货架位映射 + 成本数据对齐 + 规则调参）约 ¥1.2 万一次性，加 0.5 人日/月 运维。首年净增毛利约 **¥13-14 万**；按曝光量与 CTR 的不同，合理区间 **¥8-30 万/年**。

  **口径说明**：以上为内部估算，**不是实测财务数据**。参数（CTR 3%、加购率 15%、$\lambda=0.6$）来自母婴类目详情页捆绑模块的经验值，未经本店 A/B 验证；实际值必须以自有流量分层实测替换后再用于预算。

- **未验证项**
  - 增量性未证明：`lift` 只说明同现，不说明捆绑卡片促成了这笔加购。$\lambda=0.6$ 是拍的，不是测的。要坐实需做 2 周 A/B（曝光组 vs 对照组），看加购件数与客单价。
  - 毛利率门槛 35% 是业务参数，不同品类（奶粉 28-30% / 耗材 45-48%）差异极大，一刀切会系统性压掉大件组合——③ 里婴儿车 + 安全座椅就是被这一刀切掉的（34.2%），是否放行取决于清库存压力。
  - 未处理跨站点（US / EU / JP）的共现差异，同一 SKU 在不同站点的搭配结构可能完全不同。
  - 平台规则：Amazon 对「捆绑」的类目与折扣展示有单独政策，**以平台当年公布为准**；不能把这里的组捆结果直接当强制搭售。

- **实施难度**：⭐⭐☆☆☆（算法本身百余行；真正的工作量在 SKU 品类货架位映射与成本数据准确性，通常需要 1 名运营 + 1 名数据同学 1 周内跑通）

- **优先级评分**：⭐⭐⭐⭐☆（直接抬客单价，不需要新的数据源，只用已有订单行；且替代识别顺带解决「竞品放进同一组合」这类会自我蚕食的低级错误）

- **评估依据**：③ 实测中，同一套判据同时给出「吸奶器 × 储奶袋 = 互补 / lift 2.27」「奶粉 A × B = 替代 / 二选一 0.97」「同货架位奶瓶 = 互补」三种方向不同的结论，且婴儿车组合在毛利率 34.2% 时被硬门槛拦下——说明判据不是单一阈值的一刀切，而是 lift（同现强度）× 二选一（互斥程度）× 货架位（替代准入）× 毛利率（经济性）四个正交维度的联合裁决。
