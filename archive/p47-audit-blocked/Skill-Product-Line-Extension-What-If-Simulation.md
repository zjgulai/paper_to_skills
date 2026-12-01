---
title: 产品线扩展的 What-If 决策支持
doc_type: knowledge
module: 04-供应链
topic: product-line-extension-what-if-simulation
status: stable
created: 2026-10-08
updated: 2026-10-08
owner: self
source: arxiv:2511.11646
roadmap_phase: phase2
---

# Skill Card: 产品线扩展的 What-If 决策支持

> 论文：What-If Decision Support for Product Line Extension Using Conditional Deep Generative Models（CTVAE），Yinxing Li、Tsukasa Ishigaki，东北大学经济学与管理学研究科，arXiv:2511.11646，2025 年预印本。

---

## ① 算法原理

### 核心思想：把「条件分布」当查询接口，而不是把「预测」当答案

普通需求模型学的是购买随 SKU 历史的变化，它对一条**还没做出来的设计**没有任何可说的话。CTVAE 换了条件方向：从家庭扫描面板（论文用 206,561 条购买记录、20,682 名消费者、746 款软饮料）学

$$p(\text{消费者与情境属性} \mid \text{产品设计属性})$$

设计属性里**形态 / 容量 / 风味 / 卡路里是论文的可控变量**（论文原文：container type, volume, flavor, calorie content）；**「价格带」是本卡自加的替身，论文数据里没有价格属性**（全文仅一次 price，出现在文献引用的 price competition 里）——用它做的价格冲突判断不能归给论文。产品线名、月龄段、配方属**身份属性**，做扩展时留在源品上（论文记作 Others = Product A2）。**注意这是本卡的划法**：论文 §4.3.2 的风味案例把 ingredients 当**可控项**处理，所以「配方永远算身份属性」不能引论文背书。运营提出一条扩展 = 提交一个**尚不存在的设计向量**，模型**生成该设计下的客群构成**（论文每情景生成 30,000 个合成人），于是能读三件业务上真正要判的事，但**三件里只有第一件沾到论文边，且是论文宣称不是论文度量**：重叠客群（论文只在摘要 1 次、引言 3 次、结论 1 次宣称要评估 cannibalization，**§4/§5 正文从未量化，也没有任何 overlap 度量**；本卡的「画像重叠率」是**自建代理**）、价格冲突（论文数据里没有价格属性，全文仅一次 price 且在文献引用里，**本卡自加**）、资源挤占（**完全在论文之外，本卡自加**）。这才是 SP-02 要的「可比较的组合配置与取舍说明」，不是一台预测机。

### 三个必须自己量出来的地板（以下数字全部是 ③ 的**合成夹具**实测，不是企业数据、也不是论文实验复现）

条件生成本身**不附带不确定度**，论文也只给点分布。判定前必须先量这把尺子的分辨率，③ 的实测读数：

| 地板 | 实测值 | 含义 |
|---|---|---|
| 留出分布误差 | TV 均值 **0.1305** / 最大 0.2519 | 模型在 6 条**未参与拟合的在售设计**上，客群构成整体偏这么多 |
| 交换保真度残差 | TV 均值 **0.1860**（108 组可验证交换） | 只改可控属性时落点比留出误差**更差**——身份属性残差是额外一层误差，不是模型没训好 |
| 逐客群份额误差 | 多孩 0.0090 / 祖辈 0.0146 / TikTok 0.0165 / **送礼 0.0942**（最大 0.2382） | 分辨率**按客群不均匀**；生效的是**分组地板**（各自与本客群地板比），0.0336 只是四组地板的均值、不参与任何判定 |

由此得到三条硬规则，③ 把它们落成判定而不是口号：

1. **支持性检查先于读数**。参与拟合的 18 条设计彼此最近邻距离中位 1.0270、P90 1.5696，取 P90 为支持半径。候选 V4（0-6m 免敏玻璃罐改袋装 350 mL 高端）距最近拟合设计 **1.9221 > 1.5696** → `REFUSE_EXTRAPOLATION`，**对它一行数字都不出**。其余四条（V1 1.0000 / V2 1.0000 / V3 1.0000 / V5 1.3017）为 `INSIDE_SUPPORT`。
2. **位移超过地板、且区间不含 0，才可当结论**。V1（瓶装改袋装 300 mL）多孩 **+0.355** 区间 [+0.340, +0.374]、祖辈 **+0.210** 区间 [+0.167, +0.230] → 方向成立；V2 的多孩 **−0.015** 区间 [−0.048, +0.014] 含 0 → 只标 `DIRECTION_ONLY`，**禁止写成「不影响多孩客群」**。
3. **排序要过可分辨性，而「能不能过」三样东西都说了不算：规则、ρ 网格、种子**。先说唯一稳的东西：把 ③ 的 `SEED` 逐个换掉重跑 6 次，**「ρ=1 时最优组合从 {V1+V3} 翻成 {V2} 单条」6/6 成立，且 pick0/pick1 逐字一致**（逐行读数见台账回执 `seed_robustness.md`）。其余全是读数：**规则**——同一批区间用本卡的合取规则（所有 ρ 档都不重叠才算可分）判 2 对不可分，换成析取规则（任一档不重叠即算可分）③ 实测判 **0 对**，即「排序会失败」这件事的量级由规则选择产生；**网格**——本种子 5 档判 2 对、加密到 9/21 档判 3 对（多出 V1 vs V3）；但这一跳不是每个种子都有：6 个种子里 5 个加密后多判 1 对、1 个不变，且按 5 档判时本身就有 1 对与 2 对两种读数（③ 逐档打印名单：5 档 [V5×V2, V5×V3]，9/21 档多出 V1×V3）；**种子**——只用 ρ=0 单档判，6 个种子的读数是 0 或 1 对（2 个种子为 1），所以「V5 vs V2 纯由 ρ 造成」这种归因不能脱离种子引用：在 ρ=0 就重叠的那两个种子里它根本不是 ρ 造成的。另需更正一处自我印象：**ρ 的真实翻转点 ③ 密网格实测在 0.830**（0.825 仍选 {V1+V3}），卡内只取五档，所以它显示成「只有把重叠全额当转移（ρ=1）才翻」——那是网格错觉，实测折到 ρ=0.830 就够翻面。本次种子、卡内网格、合取规则三个条件齐全时：6 对里 2 对不可分——V5 vs V2 差 **1389 美元/月**（ρ=0.25/0.50 重叠）、V5 vs V3 差 **8890**（ρ=1.00 重叠）；其余 4 对（差 3615 / 2227 / 7502 / 5275）处处可分 → `DISTINGUISHABLE`。

### 反直觉来源与本卡的真实增量

- **多抽合成人不解决不确定性**：抽 20,000 人次的蒙特卡洛半宽最大只有 **±0.0069**，而最宽那一组（送礼）的留出地板是 **0.0942**。危险的不是抽样量，是**与决策相关的那个客群恰好落在模型误差最大的一组上**。
- **自蚀只做筛查，不做折算**：在售条目彼此的最大画像重叠中位 **0.9129** 是基线。V1 与既有 PS-P300 重叠 **0.9322** → `CANNIBALISATION_DOMINANT`（毛量 3233 件/月、毛贡献 **14,227 美元/月**；ρ=0 区间 [13,947, 14,547]，ρ=1 区间 [907, 1,311] —— **两端都报，不取单点**，因为把重叠率当转移率没有证据）；V2 重叠 0.7525 低于基线 → `DISTINCT_SEGMENT`。**同一批数据里，方向可信与量级可信是两件事。**
- **结论随资源约束与 ρ 双重翻转**：2 坑位、首单预算 11,000 美元时，单点前二 {V2+V5} 首单合计 **18,960 美元 > 预算** → 不可行，V2 与 V5 **两条**都被 `CROWD_OUT`；ρ 取 0/0.25/0.5/0.75 四档时最优都是 **{V1+V3} = 22,677 → 7,498 美元/月（首单 9,240）**，而 ③ 密网格实测**从 ρ=0.830 起**整体换成 **{V2} 单条 = 3,681 美元/月（首单 9,480）**——不是「要折到 100% 才翻」；放宽到 3 坑位 / 20,000 美元（ρ=0）则是 **{V1+V3+V5} = 40,138 美元/月（首单 18,720）**。所以取舍说明必须同时写明**用的是哪个约束、取的哪个 ρ**，否则同一份模型输出能支持相反决定。
- **区间自己也不诚实**：名义 90% 的购买级自助区间在 24 个留出客群份额上实测覆盖率只有 **0.708**，所以 ③ 额外用留出集的毛量绝对误差 **295.3 件**加宽一层，并把「自助宽度」与「留出宽度」分开打印。

### 关键假设与适用边界（含对两条题设的顶撞）

- **H1 需要修正**：论文**没有**证明能外推到任意新设计。它的全部反事实都锚在已观测设计上（A1/A2 同品牌同内容、C 只改容器、D 只加风味），头条指标 0.764（TVAE 0.737 / CTGAN 0.745）量的是**留出真实产品上的分布保真度**，不是反事实有效性。它确实不需要「这条扩展自己的历史销量」，但**需要目录里有一大片可交换的邻近设计**——论文原话是约 600 款产品才够拟合（674 训练 / 72 保留）。**门槛是设计密度，不是有没有新销量。**本卡 ③ 只用 18 条拟合，送礼组地板就到 0.0942，这条边界是实测出来的。
- **H2 结论对、机制错**：论文不处理 OOD，也不输出任何不确定度（§5.4 自己把「什么条件下生成的知识才可靠」列为待研究，§6 承认只建模静态消费者属性、无时间动态）。所以 `REFUSE_EXTRAPOLATION` 是**本卡加的闸门，不能归给论文**。单点 what-if 危险的主因不是「设计太新」，而是 **① 身份属性残差（0.1860 > 0.1305）与 ② 决策客群与高误差客群重合**。
- **落地障碍（未验证）**：母婴品牌线通常只有 20–80 个在售设计，远低于论文量级，本卡 ③ 的 24 条已属乐观。目录过薄时的正确动作是**扩大观测口径**（跨渠道合并、拉长面板窗口）而不是给判定加启发式。

---

## ② 母婴出海应用案例

### 场景 A：把 6-12m 瓶装主力改袋装 300 mL 做「家庭装」——方向可信，但被自蚀拦下

**业务问题**：团队想用一条袋装大容量打进多孩家庭与祖辈带养场景，直觉证据很强：评论里反复出现「二宝共用」「奶奶喂」。

**用本卡怎么问**：基体 = PS-B240（PureSip / 6-12m / 瓶装 / 中价 / 240 mL），只把可控属性改为 袋装 + 300 mL，身份属性留在源品上。

**实测产出（③ 第一至四步）**：

- 支持性：距最近拟合设计 1.0000 ≤ 阈值 1.5696 → `INSIDE_SUPPORT`，可以读数。
- 客群位移：多孩 **+0.355**（[+0.340, +0.374]）、祖辈 **+0.210**（[+0.167, +0.230]）两条区间都不含 0 → **方向结论成立**；送礼 −0.009、TikTok −0.012 未过地板，不得引用。
- 但客群迁移不等于新增需求：与既有 PS-P300 的画像重叠 **0.9322** 超过重叠基线 **0.9129** → `CANNIBALISATION_DOMINANT`；同时与 PS-B200、PS-P240 同价位带同月龄 → `PRICE_BAND_CONFLICT`。
- **毛贡献 14,227 美元/月**（ρ=0 区间 [13,947, 14,547]）；若按 ρ=1（把画像重叠率整个当需求转移率）折算，区间塌到 **[907, 1,311]**。两端差约 **15 倍**，而 ρ 没有任何证据支撑，所以本卡**不给单一净量**。

**取舍说明（这才是交付物）**：择优组合**随 ρ 翻转**——ρ≤0.75 时选 **{V1 + V3}**（保守下界 22,677 → 7,498 美元/月，首单 9,240），ρ=1 时整体翻成 **{V2} 单条**（3,681 美元/月）。所以本卡交出的不是「哪个方案好」，而是**「这个决策取决于你信多少自蚀」+ 两条与 ρ 无关、但各自依赖一个口径选择的判定**：V1 与既有 PS-P300 画像重叠 **0.9322 > 基线 0.9129** → `CANNIBALISATION_DOMINANT`——它与 ρ 无关，但**余量只有 +0.0193**：③ 实测把基线从中位换成 P90（0.9421）后该条**不再告警**（告警条数 1 → 0）；V4 出支持域 → 不出点估计，它依赖的支持半径同样是「拟合设计互叠最近邻的 P90」这一选择。另需记一笔：**翻不翻面还由首单预算决定**——③ 实测预算 11,000/15,000 时随 ρ 翻面，到 19,000 及以上各档都选 {V2+V5}，ρ 就不再改变选择了。注意 ③ 不许的输出：不许说「袋装能带来多孩 +0.355 的销量」——+0.355 是**份额位移**，换成钱要过可及规模与 ρ 两道，而 **ρ 没有证据**，所以不给净量点估计。

**三轨验证**：
- **成本轨**：本卡只吃已有交易表与商品主数据，无新增采集；但要把送礼组地板从 0.0942 压下来，得先补高端小容量段的历史观测，这是数据工程成本而非算力成本。
- **合规轨**：300 mL 袋装用于 6-12m 涉及食品接触材料申报（FDA 21 CFR 177、EU 10/2011 迁移测试）。模型把配方当**身份属性**留在源品上，**不会替你判断新材质要不要重测**，判定必须接给准入侧的 [[Skill-REACH-Chemical-Compliance]]。
- **风险轨**：`PRICE_BAND_CONFLICT` 被忽视的后果是在同一月龄段内自相压价，Amazon 端表现为同店铺 listing 互抢购物车；0.9322 的重叠率说明这是「换皮」而不是「扩线」。

### 场景 B：只升价格带做「送礼位」——唯一进经营评审的候选，与一条必须拒绝的候选

**业务问题**：学饮杯（12-36m 中价）想上高端价做礼盒位；同时另一条线想把 0-6m 免敏玻璃罐改成袋装 350 mL 高端。

**实测产出**：

- V2（只把 EP-C240 的中价升为高端，形态、容量、月龄都不动）：距最近拟合设计 1.0000 → `INSIDE_SUPPORT`；送礼 **+0.253**（[+0.132, +0.361]）成立；与 PS-C240 重叠 0.7525 低于基线 → `DISTINCT_SEGMENT`；毛贡献 **16,453 美元/月**（ρ=0 区间 [16,075, 17,020]；ρ=1 区间 [3,681, 4,231]）——本条原来写的「净增量」单点是 ρ=1 折算的产物却被当成事实，已撤回。它同时把多孩读出 **−0.015**（[−0.048, +0.014]）→ 标 `DIRECTION_ONLY`，**报告里禁止写「对多孩客群无影响」**，只能写「方向为负、量级不可判定」。
- V4（0-6m 免敏玻璃罐 → 袋装 350 mL 高端）：距最近拟合设计 **1.9221 > 阈值 1.5696** → `REFUSE_EXTRAPOLATION`，③ 对它**不出点估计**，原本号称给两条出路：把改动拆小一步（先只改容量或先只改价格带）再重问，或走小批量预测试。**实测把这条出路拆成两半**（③ 补测段逐属性量）：支持域是**逐属性**的事——只改形态 nn **1.0541**、只改价位 nn **0.8333** 都进到支持域内（阈值 1.5696），但**只改容量 nn 2.1667 仍在域外**，所以拆小一步只对部分问法有效，不是万能出路；而落点误差**一步没降**：单属性交换残差均值 form 0.3448 / vol 0.3801 / band 0.3453，全部**大于**三属性同改的 0.1860。诚实的说法是「拆小一步救得回改形态与改价位，救不回改容量，且哪种拆法都不会更准」，容量这类设计只剩「小批量预测试」一条真出路。这就是方法自己的输出告诉你不该信它的地方。
- 资源挤占：2 个坑位、首单预算 11,000 美元。单点前二 {V2+V5} 首单合计 **18,960 > 预算** → 不可行，**V2 与 V5 两条都被 `CROWD_OUT`**；ρ=0 择优得 **{V1+V3} = 22,677 美元/月（首单 9,240）**，ρ=0.830 起就变成 **{V2} = 3,681**（③ 密网格实测）；约束放宽到 3 坑位 / 20,000 美元（ρ=0）后最优变 **{V1+V3+V5} = 40,138 美元/月（首单 18,720）**。
- 排序禁区：**V5 与 V2**（ρ=0.25/0.50 上区间重叠）、**V5 与 V3**（ρ=1.00 上重叠）→ **不许用「谁更值得」的语言写这两对**，只能并列送审；且要写明：**V5 vs V2 由 ρ 造成，V5 vs V3 是 ρ×抽样共同作用**（换种子后这一对可分）；破平要靠供给端 MOQ 差异或一个**有证据的 ρ**，不能靠调 ρ 或换种子。

**三轨验证**：
- **成本轨**：升价格带不改模具与 MOQ，首单 9480 美元主要花在礼盒与标签；V2 与 V5 单件成本同档（7.90 美元），争的是同一笔首单资金，属**资金挤占**而非产能挤占。
- **合规轨**：高端定位带来的宣称变化（「礼盒」「新生儿首选」）属广告合规面，本卡不判定，交给 [[Skill-Multi-Market-Ad-Copy-Compliance]]。
- **风险轨**：V4 的拒绝若被绕过（强行读模型点估计），等于在**没有任何可比在售设计**的情况下给 0-6m 免敏品类定投产规模；留出误差显示这类读数的分布偏差可达 0.2519。

---

## ③ 代码模板

```python
"""
产品线扩展 What-If 决策支持 —— 条件生成模型的决策接口（可跑替身）
论文: What-If Decision Support for Product Line Extension Using Conditional Deep
      Generative Models (CTVAE), arXiv:2511.11646
"""

import itertools
import numpy as np

SEED = 20261008
N_BOOT = 12                 # 购买级重重新拟合的次数（给决策量配区间）
N_POP_DRAW = 20000          # 每个情景生成的合成人次（论文每情景 30000）

# ----------------------------------------------------------------------
# 1. 设计空间：可控属性（一次 What-If 只改这三样）与身份属性
#    身份属性 = 论文的 "Others"（产品线名 / 月龄段 / 配方），做扩展时留在源品上
# ----------------------------------------------------------------------
FORMS = ["bottle", "pouch", "jar", "cup"]
STAGES = ["0_6m", "6_12m", "12_36m"]
BANDS = ["value", "core", "premium"]
LINES = ["PureSip", "EveryPack", "LittleGlass"]


def sku(name, line, form, stage, band, hypo, vol, n_hist, split):
    return dict(name=name, line=line, form=form, stage=stage, band=band,
                hypo=hypo, vol=vol, n_hist=n_hist, split=split)


CATALOG = [
    sku("PS-B200", "PureSip", "bottle", "6_12m", "core", 0, 200, 4180, "train"),
    sku("PS-B240", "PureSip", "bottle", "6_12m", "core", 0, 240, 6390, "train"),
    sku("PS-B150", "PureSip", "bottle", "0_6m", "value", 0, 150, 2240, "train"),
    sku("PS-B300", "PureSip", "bottle", "6_12m", "premium", 0, 300, 1810, "train"),
    sku("PS-B180", "PureSip", "bottle", "0_6m", "core", 1, 180, 2660, "train"),
    sku("PS-P240", "PureSip", "pouch", "6_12m", "core", 0, 240, 3540, "train"),
    sku("PS-P300", "PureSip", "pouch", "6_12m", "value", 0, 300, 2980, "train"),
    sku("PS-J200", "PureSip", "jar", "0_6m", "core", 1, 200, 1560, "train"),
    sku("PS-J150", "PureSip", "jar", "0_6m", "premium", 1, 150, 1230, "train"),
    sku("PS-C240", "PureSip", "cup", "12_36m", "core", 0, 240, 3370, "train"),
    sku("EP-P240", "EveryPack", "pouch", "12_36m", "core", 0, 240, 4610, "train"),
    sku("EP-P300", "EveryPack", "pouch", "12_36m", "core", 0, 300, 8740, "train"),
    sku("EP-C240", "EveryPack", "cup", "12_36m", "core", 0, 240, 2510, "train"),
    sku("EP-C200", "EveryPack", "cup", "6_12m", "value", 0, 200, 1970, "train"),
    sku("EP-C300", "EveryPack", "cup", "12_36m", "value", 0, 300, 2760, "train"),
    sku("LG-J200", "LittleGlass", "jar", "0_6m", "core", 1, 200, 2140, "train"),
    sku("LG-J240", "LittleGlass", "jar", "6_12m", "value", 0, 240, 1680, "train"),
    sku("LG-B200", "LittleGlass", "bottle", "6_12m", "premium", 0, 200, 1420, "train"),
    # 保留集：都是在售品，只是没参与拟合（论文 674 训练 / 72 保留的同构）
    sku("PS-P200", "PureSip", "pouch", "0_6m", "premium", 1, 200, 1310, "hold"),
    sku("PS-C300", "PureSip", "cup", "12_36m", "value", 0, 300, 1890, "hold"),
    sku("EP-P350", "EveryPack", "pouch", "12_36m", "premium", 0, 350, 1500, "hold"),
    sku("EP-B240", "EveryPack", "bottle", "12_36m", "value", 0, 240, 2230, "hold"),
    sku("LG-J300", "LittleGlass", "jar", "6_12m", "premium", 1, 300, 1760, "hold"),
    sku("LG-C150", "LittleGlass", "cup", "0_6m", "premium", 1, 150, 1180, "hold"),
]
BY_NAME = {}
for _s in CATALOG:
    BY_NAME[_s["name"]] = _s
TRAIN = [s for s in CATALOG if s["split"] == "train"]
HOLD = [s for s in CATALOG if s["split"] == "hold"]

# ----------------------------------------------------------------------
# 2. 客群 / 情境空间（论文 13 个消费者变量里取 4 个作替身）
# ----------------------------------------------------------------------
HOUSEHOLD = ["only_child", "multi_child"]
BUYER = ["parent", "grandparent"]
OCCASION = ["self_use", "gift"]
CHANNEL = ["amazon", "tiktok", "site"]

CELLS = [(h, b, o, c) for h in HOUSEHOLD for b in BUYER for o in OCCASION for c in CHANNEL]
CELL_IDX = {}
for _i, _c in enumerate(CELLS):
    CELL_IDX[_c] = _i
N_CELL = len(CELLS)

# 各客群月均可及买家数（把分布换成量的口径；本卡夹具，非企业实测）
POOL = np.zeros(N_CELL)
for (h, b, o, c), i in sorted(CELL_IDX.items(), key=lambda kv: kv[1]):
    base = 420000.0 if h == "multi_child" else 680000.0
    base *= 0.78 if b == "grandparent" else 1.0
    base *= 0.42 if o == "gift" else 1.0
    base *= {"amazon": 0.52, "tiktok": 0.31, "site": 0.17}[c]
    POOL[i] = base

GROUPS = [("多孩", 0, "multi_child"), ("祖辈", 1, "grandparent"),
          ("送礼", 2, "gift"), ("TikTok", 3, "tiktok")]
GROUP_MASK = {}
for _g, _k, _w in GROUPS:
    GROUP_MASK[_g] = np.array([1.0 if c[_k] == _w else 0.0 for c in CELLS])


def design_vector(d):
    """设计属性 -> 模型特征向量（14 维）。"""
    v = [1.0]
    v += [1.0 if d["form"] == f else 0.0 for f in FORMS[1:]]
    v += [(d["vol"] - 225.0) / 60.0]
    v += [1.0 if d["band"] == "premium" else 0.0, 1.0 if d["band"] == "value" else 0.0]
    v += [1.0 if d["stage"] == "6_12m" else 0.0, 1.0 if d["stage"] == "12_36m" else 0.0]
    v += [float(d["hypo"])]
    v += [1.0 if d["line"] == l else 0.0 for l in LINES[1:]]
    return np.array(v, dtype=float)


def truth_logits(d):
    """
    数据生成过程（真值）。含一项模型特征里没有的交互：
    「袋装 x 高端价 x 送礼」的超加性偏好 —— 留出误差与交换残差正来自这里。
    """
    u_pouch = 1.0 if d["form"] == "pouch" else 0.0
    u_jar = 1.0 if d["form"] == "jar" else 0.0
    u_cup = 1.0 if d["form"] == "cup" else 0.0
    u_pre = 1.0 if d["band"] == "premium" else 0.0
    u_val = 1.0 if d["band"] == "value" else 0.0
    st_mid = 1.0 if d["stage"] == "6_12m" else 0.0
    st_late = 1.0 if d["stage"] == "12_36m" else 0.0
    hy = float(d["hypo"])
    vol_z = (d["vol"] - 225.0) / 60.0
    out = np.zeros(N_CELL)
    for (h, b, o, c), i in sorted(CELL_IDX.items(), key=lambda kv: kv[1]):
        g = 0.35 if c == "amazon" else (-0.10 if c == "tiktok" else -0.25)
        g += -0.10 if h == "multi_child" else 0.0
        g += -0.45 if b == "grandparent" else 0.0
        g += -0.60 if o == "gift" else 0.0
        if h == "multi_child":
            g += 1.25 * u_pouch + 0.70 * u_val + 0.55 * vol_z
        else:
            g += 0.90 * u_jar + 0.60 * hy
        if b == "grandparent":
            g += 0.80 * u_cup + 0.75 * u_pouch
        if o == "gift":
            g += 0.95 * u_pre - 0.40 * u_cup
            g += 1.30 * u_pouch * u_pre
        if c == "tiktok":
            g += 0.50 * st_late
        if c == "site":
            g += 0.45 * st_mid
        out[i] = g
    return out


def softmax(x):
    z = x - np.max(x, axis=-1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=-1, keepdims=True)


# ----------------------------------------------------------------------
# 3. 造观测数据：每个在售 SKU 按真值分布抽 n_hist 次购买（论文 QPR 家庭扫描面板同构）
# ----------------------------------------------------------------------
sim_rng = np.random.default_rng(SEED)
OBS_COUNT = {}
OBS_DIST = {}
for _s in CATALOG:
    _p = softmax(truth_logits(_s)[None, :])[0]
    _cnt = sim_rng.multinomial(_s["n_hist"], _p)
    OBS_COUNT[_s["name"]] = _cnt.astype(float)
    OBS_DIST[_s["name"]] = _cnt / float(_s["n_hist"])


# ----------------------------------------------------------------------
# 4. 条件生成模型 p(客群 | 设计)：logits = Z @ W，多项式交叉熵 + Adam
#    论文用 CTVAE 学这同一个条件分布；这里用同接口、纯 numpy 的双线性头
# ----------------------------------------------------------------------
def fit_conditional(skus, iters=4000, lr=0.05, counts=None):
    Z = np.array([design_vector(s) for s in skus])
    Cnt = (np.array([OBS_COUNT[s["name"]] for s in skus]) if counts is None else counts)
    Nrm = Cnt.sum(axis=1, keepdims=True)
    W = np.zeros((Z.shape[1], N_CELL))
    m = np.zeros_like(W)
    v = np.zeros_like(W)
    b1, b2, eps = 0.9, 0.999, 1e-8
    for t in range(1, iters + 1):
        P = softmax(Z @ W)
        grad = np.clip(Z.T @ ((P * Nrm - Cnt) / Nrm) / len(skus), -5.0, 5.0)
        m = b1 * m + (1 - b1) * grad
        v = b2 * v + (1 - b2) * grad ** 2
        W -= lr * (m / (1 - b1 ** t)) / (np.sqrt(v / (1 - b2 ** t)) + eps)
    P = softmax(Z @ W)
    loss = float(-np.sum(Cnt * np.log(P + 1e-12)) / Cnt.sum())
    return W, loss


def predict_dist(W, d):
    return softmax(design_vector(d)[None, :] @ W)[0]


def share(W, d, g):
    return float(np.dot(GROUP_MASK[g], predict_dist(W, d)))


def tv_distance(p, q):
    return float(0.5 * np.sum(np.abs(p - q)))


def profile_overlap(p, q):
    return float(np.sum(np.minimum(p, q)))


def swap_design(source, changes):
    """论文的 A2 -> A1：只改可控属性，身份属性留在源品上。"""
    d = dict(source)
    d.update(changes)
    return d


PRICE_MULT = {"value": 1.30, "core": 1.00, "premium": 0.52}
UNIT_MARGIN = {"value": 1.90, "core": 4.40, "premium": 8.80}
UNIT_COST = {"value": 3.10, "core": 4.60, "premium": 7.90}
MOQ = 1200
PENETRATION = 0.030


def units_of(p, band):
    return float((p * POOL).sum() * PRICE_MULT[band] * PENETRATION)


# ----------------------------------------------------------------------
# 5. 主流程
# ----------------------------------------------------------------------
def run_card():
    print("=" * 78)
    print("产品线扩展 What-If 决策支持（CTVAE 条件生成接口 · arXiv:2511.11646）")
    print("=" * 78)

    W, loss = fit_conditional(TRAIN)
    Zt = np.array([design_vector(s) for s in TRAIN])
    print("在售 SKU %d 条（参与拟合 %d / 保留 %d）· 拟合损失 %.4f"
          % (len(CATALOG), len(TRAIN), len(HOLD), loss))

    # 标定一：模型在「没参与拟合的在售设计」上的分布误差
    resid = [tv_distance(predict_dist(W, h), OBS_DIST[h["name"]]) for h in HOLD]
    model_bias = float(np.mean(resid))
    print("\n[标定一 · 留出分布误差] %d 个未参与拟合的在售品：TV 误差 均值 %.4f / 最大 %.4f"
          % (len(resid), model_bias, max(resid)))
    print("  对照论文值：CTVAE 的 MC 均值 0.764（TVAE 0.737 / CTGAN 0.745），"
          "等价分布差 **1−0.764 = 0.236（本卡推导值，论文未直接给出）** —— 由论文 MC 0.764 做 1−0.764 得到的**本卡推导值**，且 MC 混用 KS 与 TV 补量、量纲不可比")

    # 标定二：交换保真度（身份属性留在源品上 -> 落点必然不完整）
    tvs = []
    for s in TRAIN:
        for h in HOLD:
            pr = predict_dist(W, swap_design(s, {"form": h["form"], "vol": h["vol"],
                                                 "band": h["band"]}))
            tvs.append(tv_distance(pr, OBS_DIST[h["name"]]))
    swap_bias = float(np.mean(tvs))
    print("[标定二 · 交换保真度] %d 组可验证的属性交换：与目标观测分布的 TV 偏差 均值 %.4f"
          % (len(tvs), swap_bias))
    print("  位移方向能读，落点平均仍差 %.4f（论文 4.3.1 的 A1->A2 位移不完整是同一现象）"
          % swap_bias)

    # 标定三：分辨率地板 —— 直接量在决策口径上（客群份额位移），逐组算留出 MAE
    calib_group = {}
    for g, _k, _w in GROUPS:
        errs = [abs(share(W, h, g) - float(np.dot(GROUP_MASK[g], OBS_DIST[h["name"]])))
                for h in HOLD]
        calib_group[g] = (float(np.mean(errs)), float(np.max(errs)))
    RESOLUTION = float(np.mean([v[0] for v in calib_group.values()]))
    print("[标定三 · 分辨率地板] 客群份额的留出绝对误差（均值 / 最大）："
          + "  ".join("%s %.4f/%.4f" % (g, calib_group[g][0], calib_group[g][1])
                      for g, _k, _w in GROUPS))
    print("  各客群留出地板的均值 %.4f（份额空间）——生效的是分组地板：位移要超过所属客群自己的地板且区间不含 0 才允许写进结论；第五步的美元差值不用它" % RESOLUTION)
    RHO_GRID = (0.0, 0.25, 0.5, 0.75, 1.0)  # 自蚀转移强度：无证据，只做敏感性扫描，不取单点

    # 标定四：支持半径（只看参与拟合的设计彼此的距离）
    nn_train = []
    for i in range(len(TRAIN)):
        dd = np.linalg.norm(Zt - Zt[i], axis=1)
        dd[i] = np.inf
        nn_train.append(float(dd.min()))
    support_radius = float(np.percentile(nn_train, 90))
    print("[标定四 · 支持半径] 拟合设计彼此最近邻距离 中位 %.4f / P90 %.4f -> 阈值 %.4f"
          % (float(np.median(nn_train)), float(np.percentile(nn_train, 90)), support_radius))

    # 标定五：自蚀基线（在售条目彼此的最大画像重叠）
    own_ov = []
    for a in TRAIN:
        others = [b for b in TRAIN if b["name"] != a["name"]]
        own_ov.append(max(profile_overlap(OBS_DIST[a["name"]], OBS_DIST[b["name"]])
                          for b in others))
    cannib_bar = float(np.median(own_ov))
    print("[标定五 · 自蚀基线] 在售条目彼此的最大画像重叠：中位 %.4f（超过它才算新增自蚀）"
          % cannib_bar)

    # 自助重抽：对设计有放回重采样后重新拟合，给决策量配区间
    # 重抽单位是「同一 SKU 内的购买记录」，18 个设计本身不动 —— 抽设计会把
    # "整条 SKU 消失" 当成不确定性，那不是决策要问的问题
    boot_rng = np.random.default_rng(SEED + 991)
    Wb_list = []
    Ztr = np.array([design_vector(s) for s in TRAIN])
    P_hat = softmax(Ztr @ W)
    for _ in range(N_BOOT):
        cnt_b = np.array([boot_rng.multinomial(int(TRAIN[i]["n_hist"]), P_hat[i])
                          for i in range(len(TRAIN))]).astype(float)
        Wb, _ = fit_conditional(TRAIN, iters=1500, counts=cnt_b)
        Wb_list.append(Wb)

    cov_hit = 0
    cov_tot = 0
    for h in HOLD:
        for g, _k, _w in GROUPS:
            obs = float(np.dot(GROUP_MASK[g], OBS_DIST[h["name"]]))
            draws = np.array([share(Wb, h, g) for Wb in Wb_list])
            lo, hi = np.percentile(draws, [5, 95])
            cov_tot += 1
            cov_hit += 1 if lo <= obs <= hi else 0
    coverage = cov_hit / float(cov_tot)
    print("[标定六 · 区间校准] 名义 90%% 的自助区间在 %d 个留出客群份额上实测覆盖率 %.3f"
          % (cov_tot, coverage))
    print("  覆盖率低于名义值 -> 自助区间本身偏乐观，后面的择优只按区间下界，不按点估计")

    # 留出集上"量"这一口径的实测误差（不靠传播公式猜）
    vol_err = float(np.mean([abs(units_of(predict_dist(W, h), h["band"])
                                - units_of(OBS_DIST[h["name"]], h["band"]))
                             / PRICE_MULT[h["band"]] for h in HOLD]))
    print("[标定七 · 量的误差] 留出集上毛量的绝对误差（除以价格带倍数后）= %.1f 件" % vol_err)

    eval_rng = np.random.default_rng(SEED + 7)
    VARIANTS = [
        dict(id="V1_袋装中价放量", base="PS-B240",
             chg=dict(form="pouch", vol=300, band="core"),
             note="PureSip 6-12m 瓶装 240 中价 -> 袋装 300 mL 中价"),
        dict(id="V2_杯装高端送礼", base="EP-C240", chg=dict(band="premium"),
             note="EveryPack 学饮杯 12-36m 中价 -> 高端价（送礼位）"),
        dict(id="V3_瓶装低价大容", base="PS-B200", chg=dict(vol=300, band="value"),
             note="PureSip 6-12m 瓶装 200 中价 -> 300 mL 低价"),
        dict(id="V4_免敏袋装高端", base="PS-J200",
             chg=dict(form="pouch", vol=350, band="premium"),
             note="PureSip 0-6m 免敏玻璃罐 200 中价 -> 袋装 350 mL 高端"),
        dict(id="V5_罐装小容高价", base="LG-J240", chg=dict(vol=150, band="premium"),
             note="LittleGlass 6-12m 玻璃罐 240 低价 -> 150 mL 高端"),
    ]

    rows = []
    print("\n[第一步 · 支持性检查] 先问这个设计离已拟合设计有多远，再决定要不要读点估计")
    for v in VARIANTS:
        base = BY_NAME[v["base"]]
        q = swap_design(base, v["chg"])
        nn = float(np.linalg.norm(Zt - design_vector(q), axis=1).min())
        if nn > support_radius:
            print("  %-20s 距最近拟合设计 %.4f > 阈值 %.4f -> REFUSE_EXTRAPOLATION"
                  % (v["id"], nn, support_radius))
            rows.append(dict(v=v, ood=True, nn=nn, q=q))
            continue
        print("  %-20s 距最近拟合设计 %.4f <= 阈值 -> INSIDE_SUPPORT" % (v["id"], nn))
        rows.append(dict(v=v, ood=False, nn=nn, q=q, base=base))

    print("\n[第二步 · 客群位移] 按 %d 合成人次读份额；* = 超地板且区间不含 0（可当结论）；"
          "~ = 超地板但区间含 0（只报方向不报量级）" % N_POP_DRAW)
    for r in rows:
        if r["ood"]:
            print("  %-20s 不出点估计：这个形态x价位x月龄的组合在已拟合设计里没有近邻，"
                  "要么把改动拆小一步再问，要么先做小批量预测试" % r["v"]["id"])
            continue
        p_new = predict_dist(W, r["q"])
        p_base = predict_dist(W, r["base"])
        synth_new = eval_rng.multinomial(N_POP_DRAW, p_new) / float(N_POP_DRAW)
        synth_base = eval_rng.multinomial(N_POP_DRAW, p_base) / float(N_POP_DRAW)
        shifts = {}
        txt = []
        mc_max = 0.0
        for g, _k, _w in GROUPS:
            a = float(np.dot(GROUP_MASK[g], synth_base))
            b = float(np.dot(GROUP_MASK[g], synth_new))
            p_real = float(np.dot(GROUP_MASK[g], p_new))
            mc_max = max(mc_max, float(1.96 * np.sqrt(p_real * (1 - p_real) / N_POP_DRAW)))
            delta = b - a
            floor = calib_group[g][0]
            draws = np.array([share(Wb, r["q"], g) - share(Wb, r["base"], g)
                              for Wb in Wb_list])
            lo, hi = np.percentile(draws, [5, 95])
            lo -= floor
            hi += floor
            robust = bool(lo > 0.0 or hi < 0.0)
            shifts[g] = (a, b, delta, lo, hi, floor, robust)
            mark = "*" if (abs(delta) > floor and robust) else ("~" if abs(delta) > floor else " ")
            txt.append("%s %+0.3f[%+0.3f,%+0.3f]%s" % (g, delta, lo, hi, mark))
        r["shifts"] = shifts
        r["p_new"] = p_new
        r["mc"] = mc_max
        print("  %-20s %s" % (r["v"]["id"], " ".join(txt)))

    print("  抽 %d 人次的蒙特卡洛半宽最大 ±%.4f，而最宽的一组留出地板是 %.4f —— "
          "多抽人次不解决不确定性" % (N_POP_DRAW, max(r["mc"] for r in rows if not r["ood"]),
                                      max(calib_group[g][0] for g, _k, _w in GROUPS)))
    print("\n[第三步 · 重叠与自蚀] 毛量 = 客群分布 x 可及规模 x 价格带倍数 x 渗透率")
    for r in rows:
        if r["ood"]:
            continue
        gross = units_of(r["p_new"], r["q"]["band"])
        ov = sorted([(profile_overlap(r["p_new"], OBS_DIST[s["name"]]), s["name"])
                     for s in TRAIN if s["name"] != r["base"]["name"]], key=lambda x: (-x[0], x[1]))
        cannib_share, cannib_sku = ov[0]
        clash = [(o, n) for o, n in ov
                 if BY_NAME[n]["band"] == r["q"]["band"] and BY_NAME[n]["stage"] == r["q"]["stage"]]
        codes = []
        if cannib_share > cannib_bar:
            codes.append("CANNIBALISATION_DOMINANT")
        if clash:
            codes.append("PRICE_BAND_CONFLICT")
        if not codes:
            codes.append("DISTINCT_SEGMENT")
        r.update(gross=gross, cannib_share=cannib_share, cannib_sku=cannib_sku, clash=clash,
                 codes=codes, margin=UNIT_MARGIN[r["q"]["band"]],
                 cost_unit=UNIT_COST[r["q"]["band"]])
        print("  %-20s 毛量 %6.0f 件/月  与 %s 画像重叠 %.4f（基线 %.4f，超它才告警）  判定 %s"
              % (r["v"]["id"], gross, cannib_sku, cannib_share, cannib_bar, "/".join(codes)))
        if clash:
            print("       同价位同月龄的既有冲突条目：%s" % "、".join(sorted(n for _, n in clash)))

    print("\n[第四步 · 量区间] 自助（购买级重抽）+ 留出集实测的量误差，两层相加")
    print("  自蚀折算系数 ρ 是**无证据的政策参数**：ρ=0 表示「画像重叠不减少任何增量」，"
          "ρ=1 才等于把重叠率当转移率（旧写法）。本卡不给单一净量，只给决策随 ρ 的变化。")
    ok = [r for r in rows if not r["ood"]]
    for r in ok:
        boot_g, boot_o = [], []
        for Wb in Wb_list:
            pb = predict_dist(Wb, r["q"])
            boot_g.append(units_of(pb, r["q"]["band"]))
            boot_o.append(max(profile_overlap(pb, OBS_DIST[s["name"]])
                              for s in TRAIN if s["name"] != r["base"]["name"]))
        r["boot_g"], r["boot_o"] = np.array(boot_g), np.array(boot_o)
        model_band = (vol_err * PRICE_MULT[r["q"]["band"]] * PENETRATION * r["margin"])
        r["model_band"] = model_band
        for rho in RHO_GRID:
            b = r["boot_g"] * (1.0 - rho * r["boot_o"]) * r["margin"]
            r.setdefault("band", {})[rho] = (float(np.percentile(b, 5)) - model_band,
                                             float(np.percentile(b, 95)) + model_band)
        lo1, hi1 = r["band"][1.0]
        r["contrib"] = r["gross"] * r["margin"]
        print("  %-20s 毛贡献 %7.0f 美元/月  ρ=0 区间 [%7.0f, %7.0f]  ρ=1 区间 [%7.0f, %7.0f]  %s"
              % (r["v"]["id"], r["contrib"], r["band"][0.0][0], r["band"][0.0][1], lo1, hi1,
                 "/".join(r["codes"])))
    neg_rho1 = [r["v"]["id"] for r in ok if r["band"][1.0][0] < 0.0]
    if neg_rho1:
        for r in ok:
            if r["band"][1.0][0] < 0.0:
                r["codes"].append("NO_CLEAN_INCREMENT")
        print("  按 ρ=1 折算后下界转负（即该候选的增量完全可能被自蚀吃干净）：%s" % "、".join(neg_rho1))
    else:
        print("  全部候选即使按 ρ=1 折算，下界仍非负 → NO_CLEAN_INCREMENT 在本夹具上不触发（不设死分支）")

    print("  区间由两层构成，分开报：自助宽度 = 同一条候选 p95−p5；留出宽度贡献 = 2×该条自己的留出误差")
    for r in ok:
        print("    %-20s 自助宽度 %6.0f 美元/月  留出宽度贡献 %6.0f 美元/月  合计 %6.0f 美元/月"
              % (r["v"]["id"], r["band"][0.0][1] - r["band"][0.0][0] - 2 * r["model_band"],
                 2 * r["model_band"], r["band"][0.0][1] - r["band"][0.0][0]))

    print("\n[第五步 · 可分辨性] 必须在**所有** ρ 档位上区间都不重叠，才允许写排序结论")
    ok.sort(key=lambda r: -r["contrib"])
    verdicts, broken_at = [], {}
    for a, b in itertools.combinations(ok, 2):
        seps = {rho: (a["band"][rho][0] > b["band"][rho][1] or b["band"][rho][0] > a["band"][rho][1])
                for rho in RHO_GRID}
        sep = all(seps.values())
        verdicts.append("DISTINGUISHABLE" if sep else "NOT_DISTINGUISHABLE")
        if not sep:
            broken_at["%s vs %s" % (a["v"]["id"], b["v"]["id"])] =                 [rho for rho, s in seps.items() if not s]
        print("  %-20s vs %-20s 差 %7.0f 美元/月 -> %s%s"
              % (a["v"]["id"], b["v"]["id"], abs(a["contrib"] - b["contrib"]), verdicts[-1],
                 "" if sep else "（在 ρ=%s 上重叠）" % "/".join("%.2f" % x for x in broken_at[
                     "%s vs %s" % (a["v"]["id"], b["v"]["id"])])))
    n_dist = verdicts.count("DISTINGUISHABLE")
    n_not = verdicts.count("NOT_DISTINGUISHABLE")
    # ---- 合取规则的隐含前提：判数随 ρ 网格密度变，所以它是读数不是性质 ----
    _grids = {5: tuple(RHO_GRID),
              9: tuple(i / 8.0 for i in range(9)),
              21: tuple(i / 20.0 for i in range(21))}
    def _band_at(r, _rho):
        _b = r["boot_g"] * (1.0 - _rho * r["boot_o"]) * r["margin"]
        return (float(np.percentile(_b, 5)) - r["model_band"],
                float(np.percentile(_b, 95)) + r["model_band"])
    _bands = {id(r): {x: _band_at(r, x) for _g in _grids.values() for x in _g} for r in ok}
    _counts, _who = {}, {}
    for _n, _grid in _grids.items():
        _bad = []
        for _a, _z in itertools.combinations(ok, 2):
            if not all(_bands[id(_a)][_x][0] > _bands[id(_z)][_x][1]
                       or _bands[id(_z)][_x][0] > _bands[id(_a)][_x][1] for _x in _grid):
                _bad.append("%s×%s" % (_a["v"]["id"].split("_")[0], _z["v"]["id"].split("_")[0]))
        _counts[_n], _who[_n] = len(_bad), _bad
    print("  上一条判数还依赖 ρ 网格密度（**本种子读数**）：%s（档数 → 对数 | 名单）"
          % "；".join("%d 档 %d 对 [%s]" % (_k, _counts[_k], ",".join(_who[_k])) for _k in sorted(_counts)))
    assert all(v >= 1 for v in _counts.values()), \
        f"每条网格都应至少判出一对不可分，否则本卡没测到『排序会失败』这件事：{_counts}"
    # 「不可分」有多少，取决于规则；把规则换成析取（任一档可分即可分）就一对都不剩
    _fine = tuple(round(i / 200.0, 6) for i in range(201))
    for r in ok:
        for _rho in _fine:
            if _rho not in r["band"]:
                r["band"][_rho] = _band_at(r, _rho)
    def _dis_at(grid):
        return sum(1 for _a, _z in itertools.combinations(sorted(ok, key=lambda x: x["v"]["id"]), 2)
                   if not any(_a["band"][x][0] > _z["band"][x][1]
                              or _z["band"][x][0] > _a["band"][x][1] for x in grid))
    _dis5, _dis21, _dis_fine = _dis_at(tuple(RHO_GRID)), _dis_at(_grids[21]), _dis_at(_fine)
    print("  同一批区间只换规则（同网格对比）：5 档 合取 %d 对 → 析取 %d 对；21 档 合取 %d 对 → 析取 %d 对；" \
          "析取在 %d 档密网格仍判 %d 对 →「排序会失败」这件事完全由合取规则产生，不是数据直接给的"
          % (_counts[5], _dis5, _counts[21], _dis21, len(_fine), _dis_fine))
    assert _dis5 <= _counts[5] and _dis21 <= _counts[21], \
        f"同一网格上析取判出的不可分不可能多于合取，若多则两条判定至少有一条写错：{_dis5}/{_counts[5]} {_dis21}/{_counts[21]}"
    assert _dis5 < _counts[5], \
        f"5 档上析取应少于合取，否则本卡『不可分来自规则』这条不成立：{_dis5} vs {_counts[5]}"
    dir_only = []
    for r in ok:
        g_list = [g for g, _k, _w in GROUPS
                  if abs(r["shifts"][g][2]) > r["shifts"][g][5] and not r["shifts"][g][6]]
        if g_list:
            r["codes"].append("DIRECTION_ONLY")
            dir_only.append("%s(%s)" % (r["v"]["id"], "、".join(g_list)))
    if dir_only:
        print("  只报方向不报量级：%s" % "；".join(dir_only))

    print("\n[第六步 · 资源挤占] 上新坑位 2 个、首单预算 11000 美元（首单 = MOQ x 单件成本）")
    SLOTS = 2
    BUDGET = 11000.0
    for r in ok:
        r["moq_cost"] = MOQ * r["cost_unit"]
        print("  %-20s 首单 %6.0f 美元  毛贡献 %7.0f 美元/月  ρ=0 下界 %7.0f  ρ=1 下界 %7.0f"
              % (r["v"]["id"], r["moq_cost"], r["contrib"],
                 max(r["band"][0.0][0], 0.0), max(r["band"][1.0][0], 0.0)))

    def pick(slots, budget, rho):
        feas = []
        for k in range(1, slots + 1):
            for comb in itertools.combinations(sorted(ok, key=lambda r: r["v"]["id"]), k):
                c = sum(x["moq_cost"] for x in comb)
                if c <= budget:
                    feas.append((sum(max(x["band"][rho][0], 0.0) for x in comb),
                                 tuple(x["v"]["id"] for x in comb), c))
        feas.sort(key=lambda x: (-x[0], x[1]))
        return feas[0]

    picks = {rho: pick(SLOTS, BUDGET, rho) for rho in RHO_GRID}
    best = picks[0.0]
    best3 = pick(3, 20000.0, 0.0)
    top_alone = tuple(sorted([ok[0]["v"]["id"], ok[1]["v"]["id"]]))
    cost_top_alone = ok[0]["moq_cost"] + ok[1]["moq_cost"]
    print("  单点前二 {%s} 首单合计 %.0f 美元 -> %s"
          % ("+".join(top_alone), cost_top_alone,
             "超预算，不可行" if cost_top_alone > BUDGET else "可行"))
    for rho in RHO_GRID:
        print("  ρ=%.2f → 最优 {%s} = %.0f 美元/月（首单 %.0f）"
              % (rho, "+".join(picks[rho][1]), picks[rho][0], picks[rho][2]))
    print("  3 坑位 x 预算 20000（ρ=0）：{%s} = %.0f 美元/月（首单 %.0f）"
          % ("+".join(best3[1]), best3[0], best3[2]))
    for e in [x["v"]["id"] for x in ok if x["v"]["id"] in top_alone and x["v"]["id"] not in best[1]]:
        print("  %-20s 单点排前二，但挤占同一首单预算被剔除 -> CROWD_OUT" % e)
    _pf = {x: pick(SLOTS, BUDGET, x)[1] for x in _fine}
    _fi = next((i for i, x in enumerate(_fine) if _pf[x] != _pf[_fine[0]]), None)
    assert _fi is not None and _fine[_fi] < 1.0, \
        "密网格上应存在小于 1 的翻转点，否则『只有端点才翻』这句该保留"
    print("  ρ 的翻转点实测在 %0.3f：%0.3f 时仍选 {%s}，再高换成 {%s}；"
          "卡内网格只取 0/0.25/0.5/0.75/1.0，所以它**看起来**像「只有极端折算 ρ=1 才翻」——那是网格错觉"
          % (_fine[_fi], _fine[_fi - 1], "+".join(v.split("_")[0] for v in _pf[_fine[0]]),
             "+".join(v.split("_")[0] for v in _pf[_fine[_fi]])))
    # 翻面不只由 ρ 决定，也由首单预算决定：预算一宽，ρ 就不再改变选择
    _flips_by_budget = {}
    for _bud in (11000.0, 15000.0, 19000.0, 25000.0):
        _sel = {x: pick(SLOTS, _bud, x)[1] for x in (0.0, 0.5, 0.83, 1.0)}
        _flips_by_budget[_bud] = len({tuple(v) for v in _sel.values()}) > 1
        print("    预算 %6.0f 美元：ρ=0 选 {%s}，ρ=0.83 选 {%s}，ρ=1 选 {%s} → 随 ρ 翻面 = %s"
              % (_bud, "+".join(v.split("_")[0] for v in _sel[0.0]),
                 "+".join(v.split("_")[0] for v in _sel[0.83]),
                 "+".join(v.split("_")[0] for v in _sel[1.0]), _flips_by_budget[_bud]))
    assert not _flips_by_budget[25000.0], \
        "预算宽到 25,000 后应不再随 ρ 翻面，否则『ρ 单独决定决策』这句该保留"
    # 自蚀告警同样不是硬判定：它取决于基线取哪个分位数
    _bar_med = float(np.median(own_ov))
    _bar_p90 = float(np.percentile(own_ov, 90))
    _n_med = sum(1 for r in rows if not r["ood"] and r["cannib_share"] > _bar_med)
    _n_p90 = sum(1 for r in rows if not r["ood"] and r["cannib_share"] > _bar_p90)
    _m = max((r for r in rows if not r["ood"]), key=lambda r: r["cannib_share"] - _bar_med)
    print("  自蚀告警的余量只有 %+.4f：基线取中位 %.4f 时 %d 条告警，取 P90 %.4f 时 %d 条"
          % (_m["cannib_share"] - _bar_med, _bar_med, _n_med, _bar_p90, _n_p90))
    assert _n_p90 < _n_med, \
        f"将基线从中位改到 P90 应减少告警，否则这条判定对分位数其实不敏感：{_n_med} vs {_n_p90}"

    refused = [r["v"]["id"] for r in rows if r["ood"]]
    print("\n[交付 · 可比较的经营选项与取舍说明]")
    print("  建议进经营评审：%s（按 ρ=0 的保守下界择优；ρ 无证据，故同时给各 ρ 的选择）"
          % "+".join(best[1]))
    print("  拒绝出点估计：%s —— 设计在拟合支持之外" % "、".join(refused))
    print("  重叠/价格带扣分：%s" % "、".join(sorted({x["v"]["id"] for x in ok
                                                    if "DISTINCT_SEGMENT" not in x["codes"]})))
    print("  未验证项：可及规模与渗透率是夹具口径；区间只含模型与抽样误差，"
          "不含竞品反应、平台费率变化与供给约束")

    # ---- 复现性 + 断言（都能真失败）
    W2, loss2 = fit_conditional(TRAIN)
    assert loss2 == loss, "拟合不确定（未播种或依赖集合顺序）"
    assert np.array_equal(predict_dist(W, BY_NAME["PS-B240"]), predict_dist(W2, BY_NAME["PS-B240"]))

    assert model_bias > 0.01, "留出误差为零 = 夹具在自证，没测到模型自己的误差"
    assert swap_bias > model_bias, "交换残差应大于留出误差：身份属性留在源品上，落点必然不完整"
    assert RESOLUTION > 0.0, "分辨率地板必须为正，否则等于宣称模型无误差"
    assert n_not >= 1, "至少一对候选在某档 ρ 上区间重叠，否则本卡没测到『不可分辨』这件事"
    assert broken_at, "应有候选对因 ρ 取值而不可分辨，否则自蚀参数不影响任何结论"
    assert n_dist >= 1, "至少一对候选要能被区间分开，否则排序环节形同虚设"
    assert coverage < 0.90, "自助区间若足量覆盖名义值，说明本夹具的不确定性被低估这件事没测出来"
    assert len(set(tuple(r["codes"]) for r in ok)) >= 3, "候选判定若全同，阈值就没有区分力"

    assert len(refused) == 1, "拒绝分支必须真被触发且只触发该触发的候选"
    assert rows[[r["v"]["id"] for r in rows].index("V4_免敏袋装高端")]["nn"] > support_radius

    v1 = [r for r in rows if r["v"]["id"] == "V1_袋装中价放量"][0]
    v2 = [r for r in rows if r["v"]["id"] == "V2_杯装高端送礼"][0]
    v3 = [r for r in rows if r["v"]["id"] == "V3_瓶装低价大容"][0]
    assert v1["cannib_share"] > cannib_bar, "瓶装改袋装应与既有袋装条目重叠超基线"
    assert v2["cannib_share"] <= cannib_bar, "单改价位带应低于自蚀基线，否则该判定失去区分力"
    assert all(v1["band"][RHO_GRID[i + 1]][1] < v1["band"][RHO_GRID[i]][1] for i in range(4)), \
        "ρ 越大净贡献上界必须越小，否则折算参数根本没进模型"
    assert v1["shifts"]["多孩"][2] > v1["shifts"]["多孩"][5], \
        "瓶装改袋装应把多孩家庭份额推高且超过地板（论文 A2->A1 同方向）"
    assert v2["shifts"]["送礼"][2] > 0, "升高端价应把送礼份额推高"
    assert v1["shifts"]["多孩"][6], "V1 的多孩位移应同时过地板与区间两道（否则本卡没有可用结论）"
    assert not v2["shifts"]["多孩"][6], "小幅位移不该被标成结论（区间含 0）"
    assert v3["model_band"] > 0.0, "留出误差没折算进决策区间 = 区间只量了抽样噪声"

    assert picks[1.0][1] != picks[0.0][1], \
        "ρ=0 与 ρ=1 的最优组合应不同——若相同，说明被争议的那个折算参数其实不影响决策"
    # 曾经这里还有一条 len(不同组合) >= 2 —— 它被上一条端点断言逻辑蕴含，永远不可能失败，故删除
    assert cost_top_alone > BUDGET, "首单预算必须真卡住单点前二，否则 CROWD_OUT 是空话"
    assert best[1] != top_alone, "组合最优应与单点前二不同"
    assert best3[1] != best[1], "放开坑位与预算后组合应改变，说明约束真的在起作用"

    # ---- 拆小一步到底有没有用：实测（第二轮审核要求把这条出路拿数据钉住） ----
    v4 = [v for v in VARIANTS if v["id"].startswith("V4")][0]
    b4 = BY_NAME[v4["base"]]
    print("\n[补测 · 拆小一步] 把 V4 的三处改动拆成单属性，逐个量最近邻距离（阈值 %.4f）" % support_radius)
    split_nn = {}
    for k in ("form", "vol", "band"):
        q1 = swap_design(b4, {k: v4["chg"][k]})
        split_nn[k] = float(np.linalg.norm(Zt - design_vector(q1), axis=1).min())
        print("  只改 %-5s → nn %.4f -> %s" % (k, split_nn[k],
              "仍在支持域外" if split_nn[k] > support_radius else "进入支持域"))
    print("  三处同改（V4 原样）nn %.4f" % [r["nn"] for r in rows if r["v"]["id"] == v4["id"]][0])
    one_attr = {}
    for k in ("form", "vol", "band"):
        tv1 = [tv_distance(predict_dist(W, swap_design(s, {k: h[k]})), OBS_DIST[h["name"]])
               for s in TRAIN for h in HOLD if s[k] != h[k]]
        one_attr[k] = (float(np.mean(tv1)), len(tv1))
        print("  单属性交换（只改 %-5s）TV 残差 均值 %.4f（可验证组 %d）" % (k, one_attr[k][0], one_attr[k][1]))
    print("  对照：三属性同改的 TV 残差均值 %.4f → **拆小一步不降低落点误差**" % swap_bias)
    _worst_single = max(v[0] for v in one_attr.values())
    assert any(nn > support_radius for nn in split_nn.values()) \
        and any(nn <= support_radius for nn in split_nn.values()), \
        f"拆小一步应表现为**逐属性**有效/无效混合，否则不该写成万能出路：{split_nn}"
    assert _worst_single > swap_bias, \
        f"单属性交换残差均值（最大 {_worst_single:.4f}）应大于三属性同改的 {swap_bias:.4f}，否则「拆小一步更安全」这条不该写进卡"
    print("[✓] 拆小一步补测断言通过：支持域是**逐属性**的事，落点误差一步没降")
    print("\n[✓] 产品线扩展 What-If 决策支持 测试通过")
    return rows


if __name__ == "__main__":
    run_card()
```

---

## ④ 技能关联

- **前置（prerequisite）**：[[Skill-New-Product-Demand-Cold-Start]]（冷启动回答「这条新品能卖多少件」，本卡回答「这条设计会引来谁、抢谁的单」；两者共用设计描述符，而本卡要求目录里已有可比设计，冷启动正是补足它的第一步）
- **前置（prerequisite）**：[[Skill-Demand-Forecasting-Supply-Chain]]（毛量口径里的可及规模与渗透率来自需求侧；本卡的条件分布只给客群**构成**，不给总量）
- **前置（prerequisite）**：[[Skill-Latent-Class-Demand-Segmentation]]（客群轴——家庭结构 / 购买者 / 情境 / 渠道——必须先固化，否则「多孩 +0.355」没有可比口径）
- **前置（prerequisite）**：[[Skill-Conjoint-Analysis-Product-Design]]（联合分析给属性级偏好的陈述性证据，本卡给交易数据里的条件分布，两者的位移方向应互验）
- **延伸（extends）**：[[Skill-Baby-Age-Aware-Recommendation]]（识别出的新客群要落到月龄感知的推荐与投放，本卡输出的客群构成是它的输入）
- **延伸（extends）**：[[Skill-Price-Elasticity-Estimation]]（`PRICE_BAND_CONFLICT` 只说明同价位带同月龄已有人，价格冲突的实际损失要弹性来定）
- **可组合（combinable）**：[[Skill-SKU-Level-PL-Dashboard]]（毛贡献美元/月要落回 SKU 级 P&L 复核，尤其首单资金占用与仓储阶梯费；**净量要先由财务定 ρ**，本卡不替你定）
- **可组合（combinable）**：[[Skill-Product-Opportunity-Scoring]]（组合择优结果作为一条候选进入选品评分池；不要把 `DIRECTION_ONLY` 的位移读成正分）
- **可组合（combinable）**：[[Skill-SC-WhatIf-Scenario-Analysis-Engine]]（那个引擎管运营杠杆的 what-if，本卡管设计属性的 what-if，共用「按区间下界择优」这条纪律）
- **可组合（combinable）**：[[Skill-Safety-Stock-Replenishment]]（MOQ 与单件成本决定 `CROWD_OUT` 到底卡不卡；预算口径一变结论就变，见 ③ 第六步）

---

## ⑤ 商业价值评估

- **ROI 公式与口径**（美元金额取自 ③ 的 stdout，推导与假设逐行标明；**金额为合成夹具读数，非企业实测**）：**单条扩展的年化贡献 = 在架月数 × 逐条 ρ 区间下界**，而每条的 ρ 区间下界由 ③ 按**自助分布逐次抽样先折算、再取 5% 分位、再各外扩一条自己的留出宽度**得到（`band_low(ρ) = p5( boot_g × (1 − ρ·boot_o) × margin ) − 留出误差`），**ρ 无证据、由财务先定**；⚠ **禁止写成「毛贡献下界 × (1 − ρ·画像重叠率)」**——那是把折算乘在已经取过下界的数上，既不是 ③ 的做法，又会精确复算出本卡第一轮撤回的那两个单点（折算乘在下界上，V1 与 V2 各得一个无证据的定值）。**被拦候选省下的首单 = Σ（MOQ × 单件成本）**；**本方法的净价值 = 被拦首单 + 误判导致的清货折价 − 观测补齐成本**。

  - 年化贡献**不给单点**（原写法把 ρ=1 那一档的下界乘 12 当成唯一的「年化贡献」，已被撤回：ρ=0 时 V2 下界是 16,075、ρ=1 时是 3,681，同一个「年化贡献」有两个端点值，选哪个全在一个没有证据的参数上）。③ 打印的是两端：毛贡献下界 **16,075**（ρ=0）与 **[3,681, 4,231]**（ρ=1）；12 个月在架是**口径示例**，本卡没有在售时长数据。
  - 被预算拦下的首单：③ 的 `CROWD_OUT` 是 **V2 与 V5**（不是 V1——V1 属于被推荐的组合），两条首单各 **9,480 美元**，合计 **18,960 美元**（③ 直接打印该合计并标「超预算，不可行」）。另 **V4 因 `REFUSE_EXTRAPOLATION` 不出点估计**，它省下的是「不该花却没花」的第一次铺货，不与上面相加。口径：只算首单本金，**不含**清货折价、头程运费与仓储阶梯费。
  - 不可分辨 pair 的真实量级：V5 vs V3 差 **8,890 美元/月**（③ 打印）仍在 ρ=1 档重叠 → `NOT_DISTINGUISHABLE`；V5 vs V2 只差 **1,389** 且在 ρ=0.25/0.50 重叠。**「差得多」不等于「处处可分」**——原来引用的那个更小差额只在 ρ=1 折算后出现，③ 从未打印过它。
  - **未验证项**：客群可及规模 `POOL` 与渗透率 `PENETRATION` 是本卡夹具常量，接真实面板后绝对金额会变；但可分辨性判定、`REFUSE_EXTRAPOLATION` 与自蚀基线比较**不依赖这两个常量的绝对值**，只依赖其相对结构。上述三项收益的证据等级只是商业假设，未经企业数据核验，不得当作已验证效果引用。

- **实施难度**：⭐⭐⭐⭐☆（模型接口简单，一张「设计 × 客群 × 购买次数」的交易表即可；难在两件事——**设计密度**要够（论文值约 600 款才够拟合，本卡 18 条拟合就已在送礼组出现 0.0942 的地板），以及客群轴与量的口径要先固化）

- **优先级评分**：⭐⭐⭐☆☆（SP-02 品牌、产品线与渠道组合设计是 P2 实测主归属只有 2 条的薄节点，缺口真实；但它对目录只有几十条设计的母婴品牌线**未必立刻可用**，顺序应当是先补观测、再上判定）

- **评估依据**：
  - 论文侧（**论文值，非本卡实测**）：CTVAE 在 72 款留出产品上的分布匹配（Table 2 的 **256 维那一列**，四列里 CTVAE 最高的一档）0.764、同列加权 0.866，优于 TVAE 0.737 与 CTGAN 0.745；其余三列（64/128/512 维）CTVAE 为 0.745/0.758/0.761，本卡引用的不是跨列均值；案例 A1→A2 把有孩家庭占比从**起点 0.59** 推向**目标 0.47**、实际落在 **0.58**（论文原话：位移方向对但「the shift is not complete」；A1 观测 0.59/0.41，A2 观测 0.47/0.53）；C 产品瓶改袋使 60 岁段占比上升、40 岁段下降；D 产品加苹果醋风味使自用约 −11 个百分点、为他人购买约 +13 个百分点。
  - 本卡侧（③ 实测：24 条设计 / 18 条拟合 / 6 条保留）：留出 TV 误差 0.1305、交换残差 0.1860、逐客群地板 0.0090 至 0.0942、自助区间实测覆盖率 0.708、留出集毛量误差 295.3 件；五条候选里 1 条 `REFUSE_EXTRAPOLATION`、1 条 `CANNIBALISATION_DOMINANT`、3 条 `PRICE_BAND_CONFLICT`、**2 条 `CROWD_OUT`**（V2 与 V5）、**2 对 `NOT_DISTINGUISHABLE`**（本次种子；换种子为 1–2 对）。
  - 两侧合起来的支持性结论：**条件生成接口能稳定给出「客群位移方向 + 重叠 / 冲突 / 挤占三类取舍」，但不能稳定给出「某个客群份额究竟变化多少」**——把结论粒度写对，就是这张卡的全部商业价值。
