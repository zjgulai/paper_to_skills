---
title: Target Cost Teardown Modeling — 无拆车部件级目标成本拆解
doc_type: knowledge
module: 17-价格优化
topic: target-cost-teardown-modeling
status: stable
created: 2026-12-18
updated: 2026-12-18
owner: self
source: arxiv:2006.08828
roadmap_phase: phase4
expert_seats:
  - AGT-009
---

# Skill Card: Target Cost Teardown Modeling — 无拆车部件级目标成本拆解

> **论文**：Explainable AI for a No-Teardown Vehicle Component Cost Estimation: A Top-Down Approach（IEEE Transactions on Artificial Intelligence 2(2):185–199, 2021-04；arXiv 2006.08828v1 单一版本未修订）
> **arXiv**：2006.08828 | **桥梁**: 17-价格优化 ↔ 04-供应链（BOM 成本聚合 / 供应商谈判） ↔ 12-ML基础（Shapley 归因） | **画布机制**: `C-023 产品定义 / C-036 经营经济性评估` | **席位**: `AGT-009`
> **反直觉来源**：行业对「制造成本→零售价」的倍率根本没有共识——DOE 用 RPE 1.5（原文称 resulting in an average markup of 1.25）、Ricardo 给 ICM 1.02–1.45、NRC 认为 RPE 2.0 更合适（§I, p2）。论文干脆不用倍率：只用公开可观测规格回归售价，五折嵌套 CV 的 RMSE 略低于 $1000、MAPE 2.2%（§VI-B, p7），再把归因当部件价。
> **业务桥**：目标成本不是拆车拆出来的，是从市场可观测价格里归因出来的。立项约束包因此有锚，OEM 谈判因此有逐部件底牌——同型两配置的差额拆解在论文里就是涡轮 ≈ +$1500、铝合金轮毂 ≈ +$850（§VII-B, p10）。

## ① 算法原理
### 核心思想
实证锚点：ArVAD 库 64,000+ 车型（MY1990–MY2020）筛至 ~152 特征（§IV, p4）；CatBoost ~4000 棵树 depth=4 回归 MSRP，五折嵌套 CV RMSE 略低于 $1000、MAPE 2.2%、100 次 bootstrap 取稳（§VI-B, p7）；同型两 trim 差给出涡轮 ≈ +$1500、铝轮 ≈ +$850（§VII-B, p10）。

链条四段：聚类分档（5 簇，>$250k 簇剔除，§V）——论文称此步 vital（降方差）；档位内回归终端售价；Shapley 把总额拆成部件份额（SCP，从档位平均车加减分）；交互值 φij 量化打包定价。锚建在公开规格与可观测价格上，绕开 teardown 样本稀缺与倍率无共识。

### 数学直觉
`φi = Σ_{S⊆M∖{i}} [|S|!(M−|S|−1)!/M!] · [f_x(S∪{i}) − f_x(S)]`，取值口径是边际期望 `f_x(S) = E[f(x)|do(x_S)]`：论文选 Pearl 的 do() 而不用条件期望，因为条件版存在 `φi ≠ 0 ⇏ f 依赖 xi` 的反例、违反 missingness（§VII-A, p8–9）。效率公理直接给出验收式「基线 + Σφi = 预测总额」。精确枚举是 O(2^M)，树集成算法降到 O(T·L·D²)（§VII-A, p9–10），这才是 64k 样本 × 152 特征能算的原因。

### 关键假设与迁移
- 归因对象是 MSRP，不是制造成本。论文只否证了常数倍率，没给出「零售价→FOB 成本」的替代解（§IX-B 自认文献只有制造成本层级）；母婴要 OEM 底牌，必须再叠一层按品类分层的折算，且不得把这层写成论文结论。
- 分层无偏是准入门而非收尾活：论文按厂商/车型/分类看残差分布、用 Durbin-Watson 查时序相关、确认 engine power 与 weight 上的同方差（§VI-C, p7）。缺这组检查，锚会对某品类系统性压价或抬价。
- 归因不输出不确定性（§IX-D 自认），且总价误差会传导到部件价、低精度样本与低价部件更受污染（§IX-C）。谈判建议必须自带 bootstrap 或分位口径，单件小额份额不可单独引用。
- 数据与代码不公开（§X：Argonne 财产，R + Python + Tableau + Gephi 混合实现），实测数字全属汽车域；152 特征 / ~4000 树 / depth=4 / 5 簇这些配置不可照抄到特征稀疏得多的母婴类目。

**实测锚点（首屏数字的含义）**：
`1.5` = DOE 采用的 RPE 倍率（原文自陈等效 markup `1.25`）、`1.02–1.45` = Ricardo 的 ICM 区间、`2.0` = NRC 认为更合适的 RPE（§I, p2）；三家无共识，故论文弃倍率改用公开规格回归售价。

## ② 母婴出海应用案例

### 场景1：新品立项约束包的目标成本锚
- **业务问题**：出海款伞车的目标价靠「竞品售价 × 统一倍率」倒推，财务问「这价凭什么」、研发问「哪件贵了」都答不出来，立项包里的成本项是无锚假设。
- **预期产出**：公开规格（车架材质、自重、安全配置、轮组）→ 档位内售价回归 → 逐部件份额表，份额和等于目标价才算过效率验收；超档位价格界或品类残差超容差的档位直接判「无锚」，不许进立项包。
- **三轨验证**：成本是规格抓取与档位标定（论文 GPU 训练量级 ~10³ 分钟，母婴可缩到千级 SKU）；合规是每条份额可复算、可追溯到归因口径；风险是归因价是售价份额而非制造成本，只能当立项约束与谈判起点。

### 场景2：OEM 年度议价的部件底牌表
- **业务问题**：OEM 报「换铝合金架 +120、加五点式安全扣 +40、打包优惠 30」，采购无法判断单项是否虚高，也不知道这个捆绑里到底含不含折让。
- **预期产出**：同型两配置差分给出逐部件加价额；再用 φij 把裸价与交互拆开——主导交互为正 ⇒ 捆绑里有溢价可砍，为负 ⇒ 捆绑已含折让只能打裸价；输出按部件排列的质证清单与目标降价额区间。
- **三轨验证**：成本是要有成对配置（同型不同 trim）的规格与报价样本；合规是底牌表必须标注档位均值与参照基线，否则对方可质疑口径；风险是低价部件份额受总额误差污染，谈判桌上只引用带区间的项。

## ③ 代码模板

```python
# Skill-Target-Cost-Teardown-Modeling ③ —— 无拆车 top-down 拆解：规格回归 → Shapley 份额 → 部件底牌表
# 夹具口径：特征与系数是演示值，非论文标定；论文实测（RMSE < $1000、MAPE 2.2%、turbo ≈ $1500）属汽车域，不可照搬母婴。
from itertools import combinations
from math import factorial

# 档位 = 论文 §V 聚类分档替身（同档位共享基线均值与系数，跨档位不共用倍率）；holdout = §VI-C 档位×品类留出残差。
TIERS = {
 "base": {"b0": 120.0, "ceiling": 360.0, "tolerance": 0.03125,
  "mean": {"alloy": 0.35, "bar": 0.40, "buckle": 0.55, "mass_kg": 3.8},
  "main": {"alloy": 90.0, "bar": 40.0, "buckle": 30.0, "mass_kg": 8.5},
  "pair": {("alloy", "buckle"): -18.0, ("bar", "buckle"): 25.0},
  "holdout": {"stroller": [0.02, 0.02, -0.01, 0.01], "sling": [0.01, -0.02, 0.0, 0.01], "carrier": [-0.10, -0.12, -0.09, -0.11]}},
 "premium": {"b0": 215.0, "ceiling": 560.0, "tolerance": 0.03125,
  "mean": {"alloy": 0.80, "bar": 0.75, "buckle": 0.90, "mass_kg": 4.6},
  "main": {"alloy": 132.0, "bar": 58.0, "buckle": 22.0, "mass_kg": 14.0},
  "pair": {("alloy", "buckle"): -30.0, ("bar", "buckle"): 9.0},
  "holdout": {"stroller": [0.10, 0.10, 0.06, 0.06], "sling": [0.0, -0.0625]}},
}

def value(coalition, x, tier):
    """E[f(x)|do(x_S)]：S 内锁目标规格，S 外取档位均值（边际期望口径，不是条件期望）。"""
    held = {f: (x[f] if f in coalition else tier["mean"][f]) for f in x}
    return (tier["b0"] + sum(b * held[f] for f, b in tier["main"].items())
            + sum(g * held[a] * held[b] for (a, b), g in tier["pair"].items()))

def attribute(x, tier):
    """同一次枚举给出式(2) 份额 φi 与 §VII-B 交互 φij；φij 权重和为 1/2，故 φij+φji = 该部件对的 Harsanyi 红利。"""
    feats, n, v = sorted(x), len(x), lambda s: value(s, x, tier)
    share = {f: sum(factorial(k) * factorial(n - k - 1) / factorial(n) * (v(set(s) | {f}) - v(set(s)))
                    for k in range(n) for s in combinations([g for g in feats if g != f], k)) for f in feats}
    pair = {(a, b): sum(factorial(k) * factorial(n - k - 2) / (2.0 * factorial(n - 1)) * (v(set(s) | {a, b}) - v(set(s) | {a})
            - v(set(s) | {b}) + v(set(s))) for k in range(n - 1) for s in combinations([g for g in feats if g not in (a, b)], k))
           for a, b in combinations(feats, 2)}
    return share, pair

def teardown_anchor(sku, tier_name):
    """档位价格界 → 分层无偏门 → 份额/交互 → 裸价；任一门前不过返回 None，不给立项约束包一个假锚。"""
    tier, rows = TIERS[tier_name], TIERS[tier_name]["holdout"][sku["group"]]
    if sku["price"] > tier["ceiling"] or abs(sum(rows) / len(rows)) > tier["tolerance"]:
        return None  # 超界（论文剔除 >$250k 簇口径）或该档位对该品类残差超容差 ⇒ 无锚
    share, pair = attribute(sku["spec"], tier)
    bare = {f: share[f] - sum(v for (a, b), v in pair.items() if f in (a, b)) for f in share}
    return {"share": share, "pair": pair, "bare": bare, "baseline": value(set(), sku["spec"], tier), "predicted": value(set(sku["spec"]), sku["spec"], tier)}

def bargaining_label(anchor, feat):
    """谈判标签：主导交互为正 ⇒ 捆绑里有溢价可砍；为负 ⇒ 捆绑已含折让只能打裸价；无交互 ⇒ 独立计价。"""
    links = [v for (a, b), v in anchor["pair"].items() if feat in (a, b)]
    return "standalone" if not links else ("bundle_premium_squeeze" if max(links, key=abs) > 0.0 else "bundle_already_discounted")

SPEC = {"buckle": 1.0, "alloy": 1.0, "bar": 1.0, "mass_kg": 3.6}  # 故意乱序入表：底牌表键序必须被归一
BASE_SKU = {"group": "stroller", "price": 245.0, "spec": {**SPEC, "alloy": 0.0, "mass_kg": 4.3}}
HIGH_SKU = {"group": "stroller", "price": 312.0, "spec": SPEC}
base, high = teardown_anchor(BASE_SKU, "base"), teardown_anchor(HIGH_SKU, "base")
assert base is not None and high is not None and list(base["share"]) == ["alloy", "bar", "buckle", "mass_kg"] and list(base["pair"])[0] == ("alloy", "bar")
# 效率公理：基线 + 全部份额 == 预测总额；missingness：规格全取均值的「平均车」份额必须全为 0。
assert abs(base["baseline"] + sum(base["share"].values()) - base["predicted"]) < 1e-9 and all(abs(v) < 1e-9 for v in attribute(TIERS["base"]["mean"], TIERS["base"])[0].values())
# 交互：无二阶系数的部件对严格为 0；有系数的复现闭式红利 γ(x_i−m_i)(x_j−m_j)/2。
gap_to_mean = lambda f: BASE_SKU["spec"][f] - TIERS["base"]["mean"][f]
assert abs(base["pair"][("bar", "mass_kg")]) < 1e-9 and abs(base["pair"][("alloy", "buckle")]
           - 0.5 * TIERS["base"]["pair"][("alloy", "buckle")] * gap_to_mean("alloy") * gap_to_mean("buckle")) < 1e-9
# 倍率必须分层：同规格在 base/premium 下份额不同，统一 markup 系数在这一步就露馅。
assert attribute(SPEC, TIERS["premium"])[0]["alloy"] != attribute(SPEC, TIERS["base"])[0]["alloy"]
# 同型 trim 差分 = 谈判底牌表；差分和必须等于两配置预测总额差，否则逐项加价对不上总额。
delta = {f: high["share"][f] - base["share"][f] for f in base["share"]}
assert abs(sum(delta.values()) - (high["predicted"] - base["predicted"])) < 1e-9 and delta["alloy"] > 0.0 and delta["mass_kg"] < 0.0
# 裸价与捆绑拆开：安全扣正交互 ⇒ 捆绑溢价可砍；铝架×安全扣负交互 ⇒ 只能打裸价；无交互 ⇒ 独立计价。
assert base["bare"]["buckle"] < base["share"]["buckle"] and bargaining_label(base, "buckle") == "bundle_premium_squeeze"
assert bargaining_label(high, "alloy") == "bundle_already_discounted" and bargaining_label({"pair": {}}, "alloy") == "standalone"
# 两道门各自独立、压线口径明确：超界或残差超容差（正负都算）拒锚；等于界、等于容差仍出锚。
assert teardown_anchor({**HIGH_SKU, "price": 361.0}, "base") is None and teardown_anchor({**HIGH_SKU, "price": 360.0}, "base") is not None
assert (teardown_anchor(HIGH_SKU, "premium") is None and teardown_anchor({**HIGH_SKU, "group": "carrier"}, "base") is None
        and teardown_anchor({**HIGH_SKU, "group": "sling"}, "premium") is not None)
gap = high["predicted"] - base["predicted"]
print(f"trim_delta alloy={delta['alloy']:+.1f} mass={delta['mass_kg']:+.1f} total={gap:+.1f} buckle_bundled={base['share']['buckle']:.1f} bare={base['bare']['buckle']:.1f}")
print("no_anchor_when_out_of_band_or_tier_biased")
print("[✓] 目标成本拆解建模测试通过")
```

## ④ 技能关联
- **前置/可组合**：[[Skill-SHAP-Shapley-Feature-Attribution]]：归因口径与 efficiency/missingness/consistency 公理在此，本卡把解释对象从模型预测换成售价总额。
- **前置/可组合**：[[Skill-BOM-Cost-Rollup-Tag-Engine]]：bottom-up 的 BOM 成本聚合，与本卡 top-down 归因互为对账两侧，两者差额即谈判与降本空间。
- **延伸技能**：[[Skill-Supplier-Negotiation-Equilibrium-Guardrail]] 把底牌表接进谈判协议与报价门控；[[Skill-Cost-Plus-Dynamic-Tariff-Pricing]] 的前提正是本卡否证的「统一倍率」，倍率须按品类与配置分层。

## ⑤ 商业价值评估

- **ROI 预估（业务假设，非生产事实）**：单 SKU 底牌表搭建约 2–4 人周（规格抓取 + 档位标定 + 残差门）。设目标价虚高 3%–8%、单 SKU 年采购额 80–300 万元，则逐件质证可撬动的年度议价空间约 2.4 万–24 万元/SKU，做到 3–5 个 SKU 即覆盖投入；立项侧收益是目标成本从假设变成可复算约束（未实测，需议价记录回填校准）。
- **实施难度**：⭐⭐⭐⭐☆；算法本身是标准库量级，成本在规格结构化、档位标定与残差门的持续维护，以及「售价份额→FOB 成本」那一层论文没有给的自建折算。
- **优先级**：⭐⭐⭐⭐☆；直接进 OEM 报价与新品目标价的场景优先，无成对配置样本的类目先补规格再上卡。
