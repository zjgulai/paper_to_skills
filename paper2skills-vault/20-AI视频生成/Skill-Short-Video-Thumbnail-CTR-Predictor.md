---
title: Short-Video-Thumbnail-CTR-Predictor — 封面 CTR 预测交付的是可复核的排序与风险标记，不是单点预测值
doc_type: knowledge
module: 20-AI视频生成
topic: short-video-thumbnail-ctr-predictor
status: stable
created: 2026-07-17
updated: 2026-10-07
owner: self
source: human+ai
roadmap_phase: phase3
expert_seats:
  - AGT-030
expert_seats_source: "biz_map.role_fallback_agt（Round 39 派生：role_basis=confirmed 且 role_node 非 UNMAPPED；显式 expert_seats 优先，本批不覆盖）"
---

# Skill-Short-Video-Thumbnail-CTR-Predictor

> **依据**：交付物是**发布前对封面候选给出可复核的排序与风险标记**（残差排序 + 置信区间 + 四类判定码），不是「一张封面一个准的 CTR」。这是内容创意本地化审核与发布环节的判定规则，③ 用**夹具给定的数值特征向量**跑，不调模型、不联网，所以**不引用具体文献号**；真实运行需接视觉特征抽取器，**本卡不测抽取器本身**。
> **桥梁**: 20-AI视频生成 ↔ AD-03 内容创意本地化审核与发布（主归属）↔ CO-06 店面商品页转化与结账体验（受益方）↔ C-033 内容策划与表达 | **类型**: 业务规则型（非论文萃取）
> **反直觉来源**：行业话术把封面 CTR 预测当成「给每张封面打一个分，谁高用谁」。③ 实测这个「分」在三个地方同时失效：跨类目直接比分**必然被基线主导**（类目间基线极差 **3.4** 个百分点，是类目内封面极差 **1.69** 个百分点的 **2.01** 倍）；每臂 **5,000** 曝光的回测**证明不了排序**（预测提升与观测提升的秩相关只有 **0.1631**，**150 / 153** 对候选的 95% 区间互相重叠）；平台偏好调一档就把 Top1 的真实提升从 **1.33** pp 换成 **0.85** pp，而预测分层面只差 **0.061** pp。
> ③ 实测：同一张封面在奶瓶排第 1、在吸奶器排第 4；按绝对预测 CTR 选中的封面真实提升 **0.89** pp，按残差选中的是 **1.33** pp（即夹具真值最优），错选损失 **0.43** 个百分点、一次 **100,000** 曝光少 **434** 次点击；真实感权重 **0.60** → **0.30** 使 **22 / 153** 对候选顺序改变，判 `POLICY_SENSITIVE`；可读性两种口径让 **3 / 6** 张封面判定翻面；无类目基线的 6 行全部判 `UNKNOWN_BASELINE` 且不打分。

## ① 算法原理

这张卡要解决的问题设定是：**在发布前对多个封面候选做 CTR 预测**——视觉显著性（人脸位置、色彩对比度、文字可读性）、平台算法偏好匹配（TikTok 偏好真实感、Amazon 偏好白底）、竞品封面对比，输出排序，辅助创意决策。③ 把这套流程实现出来了，但实测的结论是：**能交付的是「排序 + 区间 + 风险标记」，交付不了「单点预测 CTR」**。三条纪律决定了这一点，而不是模型好坏。

**结论一：跨类目直接比分必错，因为基线远大于封面本身的作用。** ③ 给三个 listing 各设一个类目基线（奶瓶 **6.20%**、吸奶器 **4.10%**、婴儿床 **2.80%**），类目间基线极差 **3.4** 个百分点，而同一类目内 6 张封面造成的预测提升极差只有 **1.69** 个百分点——**基线极差是封面极差的 2.01 倍**。于是把 18 个「封面 × listing」的绝对预测 CTR 放进同一张表排序，Top3 会有 **3 / 3** 条来自基线最高的那个类目，与封面本身无关。③ 实测这样选出来的 Top1（奶瓶 / 妈妈抱娃实拍）**真实提升只有 0.89 pp**，而残差口径（预测提升，即减掉类目基线）选中的婴儿床 / 妈妈抱娃实拍真实提升 **1.33 pp**，正好等于夹具真值最优：**错选损失 0.43 个百分点**，相对最优封面的实际 CTR 低 **10.51%**，折算到一次 **100,000** 曝光的加热就是**少 434 次点击**。两个口径的 Top3 真实提升中位数分别只有 **0.89** pp 与 **1.07** pp，差 **0.18** pp。另外注意：类目内排名本身也会随类目移动——同一张妈妈抱娃实拍在奶瓶排第 **1**、在吸奶器排第 **4**、在婴儿床排第 **1**（③ 打印的排名矩阵），因为买家在吸奶器类目看封面是在数参数，不是在找人脸。所以规矩是：**跨类目比较一律用残差；绝对预测 CTR 只用来回答「这个 listing 预计能做到多少 CTR」，不用来跨类目挑创意。**

**结论二：点值不可信，只能给区间，并且要给整表一个低置信判定。** ③ 给每个候选做一次每臂 **5,000** 曝光的小流量 A/B 回测，然后比较三个量：预测提升对**夹具真值**的秩相关是 **0.5707**（模型其实排得中等偏上），但对**可观测的 A/B 结果**只剩 **0.1631**（p = **0.5178**）。原因不是模型变差，而是量级不够：单候选观测提升的标准误均值 **0.42** pp，已经大于类目内相邻候选的预测提升中位差 **0.21** pp；每臂 5,000 曝光能区分的最小提升是 **1.65** pp。③ 实测两两 95% 区间重叠的候选对 = **150 / 153**（**98.0%**），整表按判据 ρ < 0.50 打 **`LOW_CONFIDENCE_RANKING`**。最要命的是头两名：残差 Top1 与 Top2 的真实差距只有 **0.26** pp，要把它分辨出来按池内均值 CTR **4.8%** 需要每臂约 **51,372** 次曝光——**当前量级的 10.3 倍**。所以页面交付的是「区间 + 不给先后的重叠对」，而不是「Top1 就是它」。

**结论三：可读性的「度量方式」会翻结论，所以口径必须登记。** ③ 对同样 6 张封面同时跑两种口径：口径 A 只看文字面积比（落在 **0.05**–**0.20** 记 PASS），口径 B 看文字占比 × 对比度（≥ **0.05** 记 PASS）。结果是 **3 / 6** 张封面判定翻面（标 `READABILITY_FLIP`），而且两种口径的 REJECT 名单不同（A 判 **3** 张、B 判 **2** 张）：妈妈抱娃实拍文字占比 **11.0%** 在 A 下 **`PASS`**，但对比度只有 **0.34**、质量 **0.0374** < 0.05，在 B 下 **`REJECT`**（手机缩略图上那行字根本看不见）；反过来场景加大字占比 **26.0%** 被 A 判 **`REJECT`**，却因为对比度 **0.91**、质量 **0.2366** 在 B 下 **`PASS`**；多角度参数图（**22.0%** / **0.1804**）同样翻面。**这条不是「哪种口径更准」，而是「还没人就口径达成一致」**，所以判定必须带着口径名一起交付，换口径要按经营口径治理登记版本。

**结论四：平台偏好是政策参数，不是精度参数。** ③ 把 TikTok 权重表里的「真实感」从 **0.60** 调到 **0.30**（差额转给对比度），没有新增任何一条数据，结果是：残差 Top1 从「婴儿床 / 妈妈抱娃实拍」换成「吸奶器 / 竞品分屏对比」，**22 / 153** 对候选（**14.4%**）顺序改变，整表判 **`POLICY_SENSITIVE`**；妈妈抱娃实拍在奶瓶那组从第 **3** 名掉到第 **9** 名。关键是**这次换人让 Top1 的真实提升从 1.33 pp 降到 0.85 pp（下降 0.48 pp），而新权重下两名候选的预测分只差 0.061 pp**——真实差距是预测分差的 **7.8** 倍，**预测分层面完全看不出政策换了人**。换平台也一样：同一批封面在 Amazon「白底优先」政策下残差 Top1 变成吸奶器 / 白底单品（预测 **2.24** pp、真实 **0.93** pp），与 TikTok 政策（预测 **2.22** pp、真实 **1.33** pp）之间有 **113 / 153** 对（**73.9%**）顺序不同，且此时残差 Top1 已不再是真值最优。**所以调平台权重不能叫「提升模型精度」，它是一次内容政策决定，要由内容负责人签，改动记版本。**

**结论五：没有类目基线就必须拒判，不许借邻近类目的基线凑一个分。** ③ 故意留了一个新品类（尿布台）不给基线，**6** 行候选全部走 **`UNKNOWN_BASELINE`** 分支：`pred_ctr` 与 `pred_lift` 一律为空、不进打分池、不参与排序（③ 断言拒判类目不得混进 18 行打分池）。这不是保守——结论一已经量化了借基线的代价：**基线差 3.4 个百分点足以把真实提升 0.89 pp 的封面顶到第一名**。没有基线时唯一诚实的输出是「先跑出基线再来」。

**边界（务必与使用方一起读）**：③ 的特征是**夹具给定的数值向量**（realism / face / contrast / legibility / white_bg），**真实运行需接视觉特征抽取器，本卡不测抽取器本身**——上面所有数字是「拿到特征之后判定纪律」的效应量，不是任何视觉模型在真实图片上的准确率。夹具的真值由构造已知，因此 0.43 pp 的损失是**机制演示**，不等于企业里每次排期都会错选。阈值与系数（面积区间 0.05–0.20、质量下限 0.05、ρ 阈值 0.50、LIFT_SCALE 0.0200、每臂 5,000 曝光）全是**口径参数**，换品类、换平台、换流量结构都要重标；其中 white_bg 在 TikTok 权重表里取 **0.00**，意味着该特征在 TikTok 下对排序完全不起作用——政策权重置零和「这个特征没用」是两件事，得分开说。

## ② 母婴出海应用案例

**场景 A：三类目共用一个创意排期，本月只够把一张封面拿去做 TikTok 信息流加热（奶瓶 / 吸奶器 / 婴儿床）**

- **痛点**：运营把 18 个「封面 × listing」候选的预测 CTR 拉进同一张表，谁的预测 CTR 高就给谁加热。奶瓶 listing 的首图基线本来就高（**6.20%** vs 婴儿床 **2.80%**），于是这张表实际在排「哪个类目的基线高」，创意本身的好坏（类目内封面极差只有 **1.69** 个百分点）被基线（**3.4** 个百分点）压过去了。③ 实测这种排法 Top3 会有 **3 / 3** 条来自奶瓶，选中的妈妈抱娃实拍在奶瓶上真实提升只有 **0.89** pp。
- **数据要求**：每个 listing 近 90 天首图 CTR 的**类目基线**（缺失就走 `UNKNOWN_BASELINE`）；每张封面的数值特征向量（真实感 / 人脸位置 / 色彩对比度 / 文字可读性 / 白底程度，需接视觉特征抽取器）；平台权重表与类目上下文系数（这两份是**政策口径**，需内容负责人签署版本）。
- **执行方案**：跨类目挑创意一律按**残差**（预测提升 = 预测 CTR − 类目基线）排序，绝对预测 CTR 只保留来回答「这个 listing 预计能做到多少 CTR」；输出同时带上口径名与权重表版本，因为① 已经证明调一档真实感权重就能换掉第一名。
- **量化产出**：③ 实测残差口径选中婴儿床 / 妈妈抱娃实拍（真实提升 **1.33** pp，等于夹具真值最优），绝对口径选中奶瓶同一张封面（**0.89** pp）；**跨类目直接比分造成的真实 CTR 损失 = 0.43 个百分点，一次 100,000 曝光少 434 次点击**；两口径 Top3 的真实提升中位数 **0.89** pp vs **1.07** pp。另外 ③ 打印的排名矩阵显示同一张封面在奶瓶第 **1**、吸奶器第 **4**、婴儿床第 **1**——所以「这张封面好不好」这个问题必须带类目才能回答。
- **业务价值**：把「本月加热哪张封面」从看绝对分改成看残差，交付物是一条能复算的排序加口径签名；避免一次把预算投给真实表现更差的创意（点击损失已量化，金额需 PDP 转化率与客单价，见 ⑤ 未验证项）。

**场景 B：吸奶器 listing 封面改版做小流量回测，同时尿布台新品类首发（区间、口径与拒判）**

- **痛点**：改版前想用数据证明「新封面更好」，于是给每个候选做了每臂 **5,000** 曝光的回测，把观测提升直接当结论写进改版说明。③ 实测这样得到的排序**证明不了任何东西**：预测提升与观测提升的秩相关只有 **0.1631**（p = **0.5178**），两两 95% 区间重叠的候选对 **150 / 153**（**98.0%**），单候选观测提升的标准误均值 **0.42** pp 大于类目内相邻候选的预测提升中位差 **0.21** pp；残差 Top1 与 Top2 的真实差距只有 **0.26** pp，要分辨它需要每臂约 **51,372** 次曝光（当前量级的 **10.3** 倍）。第二件事同时发生：文字可读性的两种口径让 **3 / 6** 张封面判定翻面——妈妈抱娃实拍在面积口径下 `PASS`（占比 **11.0%**），在「占比 × 对比度」口径下 `REJECT`（质量 **0.0374** < 门槛 **0.05**）。第三件事：尿布台是新品类，没有 90 天基线，直接借吸奶器的基线就会复现场景 A 那个 0.43 个百分点的错选。
- **数据要求**：每臂曝光量与点击数（含可比性声明：够不够分辨，③ 用标准误与 1.65 pp 的最小可区分提升判）；封面的 `text_area` 与 `text_contrast` 两个独立特征（而不是一个合成后的「可读性分」）；类目基线表覆盖到的 listing，覆盖不到的一律标注缺失。
- **量化产出**：③ 实测整表判 **`LOW_CONFIDENCE_RANKING`**（判据 ρ < **0.50**），每臂 5,000 曝光下能区分的最小提升为 **1.65** pp；可读性翻面 **3 / 6** 张，且两种口径的 `REJECT` 名单不同（A **3** 张、B **2** 张）；尿布台 **6** 行全部 **`UNKNOWN_BASELINE`**、不打分、不进排序池。
- **业务价值**：改版说明里写的是「区间 + 还需要每臂约 51,372 次曝光才够分辨头两名」，而不是「新封面 CTR 更高」；可读性判定带口径名，避免两个团队各自判一遍拿到互斥名单；新品类明确停在「先跑基线」这一步，不产出看着正常的分数。

## ③ 代码模板

```python
# -*- coding: utf-8 -*-
"""封面 CTR 预测: 排序之前先问三件事 -- 和谁比 / 点值能不能信 / 口径是谁定的.

特征全部是夹具给定的数值向量 (realism / face / contrast / legibility / white_bg).
真实运行需要接视觉特征抽取器, 本模板不测抽取器本身, 只测拿到特征之后的判定纪律.

夹具里同时存在三套数, 分别回答三个不同的问题:
  true_lift = 事后才知道的真实创意提升 (由夹具构造, 模型看不见这组权重)
  pred_lift = 模型给出的预测创意提升 (政策权重 x 类目上下文 x 特征)
  ab_lift   = 小流量 A/B 回测观测到的提升 (由 true_lift 做二项抽样, 带噪声)
"""

import math

import numpy as np
import pandas as pd
from scipy.stats import norm, spearmanr

# ---------------- 参数 ----------------
SEED = 20261007
LIFT_SCALE = 0.0200        # 预测: 加权特征 -> 创意提升 (CTR 绝对值) 的换算系数
TRUTH_SCALE = 0.0180       # 夹具真值口径的换算系数 (模型不知道这组数)
AB_PER_ARM = 5000          # 回测每臂曝光量
RHO_LOW = 0.50             # 秩相关低于此值 -> 整表判 LOW_CONFIDENCE_RANKING
AREA_MIN, AREA_MAX = 0.05, 0.20   # 可读性口径 A: 文字面积比落在区间内
MASS_MIN = 0.050                  # 可读性口径 B: 文字占比 x 对比度 不低于下限
POLICY_REALISM = 0.60             # TikTok 权重表里 "真实感" 的政策权重
POLICY_REALISM_ALT = 0.30         # 调档后的政策权重
PROMO_IMPULSES = 100000    # 一次信息流加热的曝光量 (把排序错误折成点击损失)

FEATS = ["realism", "face", "contrast", "legibility", "white_bg"]

CATEGORY_CN = {
    "baby_bottle": "奶瓶",
    "breast_pump": "吸奶器",
    "crib": "婴儿床",
    "diaper_changer": "尿布台",
}

# 类目基线 CTR: 近 90 天该 listing 首图 点击/曝光 的中位数 (夹具取值)
BASELINE = {
    "baby_bottle": 0.0620,
    "breast_pump": 0.0410,
    "crib": 0.0280,
    # diaper_changer 故意缺失 -> 新品类无基线, 走拒判分支
}

# 6 张候选封面风格的数值特征 (0-1), 由夹具给定
DESIGNS = {
    "D1_白底单品": {
        "realism": 0.10, "face": 0.05, "contrast": 0.55, "legibility": 0.85, "white_bg": 0.95,
        "text_area": 0.06, "text_contrast": 0.95},
    "D2_妈妈抱娃实拍": {
        "realism": 0.92, "face": 0.80, "contrast": 0.45, "legibility": 0.12, "white_bg": 0.05,
        "text_area": 0.11, "text_contrast": 0.34},
    "D3_场景加大字": {
        "realism": 0.62, "face": 0.30, "contrast": 0.70, "legibility": 0.55, "white_bg": 0.10,
        "text_area": 0.26, "text_contrast": 0.91},
    "D4_多角度参数图": {
        "realism": 0.20, "face": 0.05, "contrast": 0.62, "legibility": 0.90, "white_bg": 0.55,
        "text_area": 0.22, "text_contrast": 0.82},
    "D5_竞品分屏对比": {
        "realism": 0.35, "face": 0.20, "contrast": 0.88, "legibility": 0.65, "white_bg": 0.15,
        "text_area": 0.15, "text_contrast": 0.62},
    "D6_极简留白": {
        "realism": 0.25, "face": 0.00, "contrast": 0.40, "legibility": 0.72, "white_bg": 0.80,
        "text_area": 0.03, "text_contrast": 0.75},
}

# 平台权重: 政策参数, 每套加和为 1 (TikTok 偏好真实感, Amazon 偏好白底)
PLATFORM_W = {
    "tiktok": {"realism": POLICY_REALISM, "face": 0.15, "contrast": 0.15, "legibility": 0.10, "white_bg": 0.00},
    "amazon": {"realism": 0.05, "face": 0.10, "contrast": 0.15, "legibility": 0.15, "white_bg": 0.55},
}

# 类目上下文系数: 同一张封面在不同类目里各特征的放大倍率
# (买家在该类目看封面时在找什么: 奶瓶看规格与干净, 吸奶器看参数, 婴儿床看真实房间里的大小)
CTX = {
    "baby_bottle": {"realism": 0.75, "face": 1.20, "contrast": 0.95, "legibility": 1.00, "white_bg": 1.30},
    "breast_pump": {"realism": 0.30, "face": 0.60, "contrast": 1.60, "legibility": 2.60, "white_bg": 1.25},
    "crib":        {"realism": 1.60, "face": 1.15, "contrast": 1.15, "legibility": 0.75, "white_bg": 0.35},
}

# 夹具真值: 事后才知道的 "哪些特征真的重要" (模型不可见这组数)
TRUTH_W = {
    "baby_bottle": {"realism": 0.10, "face": 0.20, "contrast": 0.25, "legibility": 0.30, "white_bg": 0.15},
    "breast_pump": {"realism": 0.15, "face": 0.10, "contrast": 0.20, "legibility": 0.35, "white_bg": 0.20},
    "crib":        {"realism": 0.40, "face": 0.25, "contrast": 0.15, "legibility": 0.05, "white_bg": 0.15},
}

# 模型完全没有的特征项 (创意里的情绪共鸣), 只存在于真值里
UNSEEN = {"D1_白底单品": -0.0018, "D2_妈妈抱娃实拍": 0.0016, "D3_场景加大字": 0.0022,
          "D4_多角度参数图": 0.0004, "D5_竞品分屏对比": -0.0006, "D6_极简留白": -0.0012}


def pct(x, d=2):
    """百分点读数: 把 CTR 绝对值折成百分点, 统一在这里四舍五入, 避免正文与输出不一致."""
    return round(100.0 * x, d)


def pred_lift(cat, dsgn, weights):
    """预测的创意提升 = 相对类目基线的残差, CTR 绝对值."""
    f = DESIGNS[dsgn]
    return LIFT_SCALE * sum(weights[k] * CTX[cat][k] * f[k] for k in FEATS)


def true_lift(cat, dsgn):
    """夹具真值提升 (事后才知道)."""
    f = DESIGNS[dsgn]
    return TRUTH_SCALE * sum(TRUTH_W[cat][k] * f[k] for k in FEATS) + UNSEEN[dsgn]


def build_pool(weights):
    """候选池: 类目 x 封面. 没有类目基线的行标 UNKNOWN_BASELINE 且不打分."""
    rows = []
    for cat in CATEGORY_CN:
        base = BASELINE.get(cat)
        for dsgn in DESIGNS:
            if base is None or cat not in CTX:
                rows.append({"category": cat, "design": dsgn, "baseline": None,
                             "pred_lift": None, "pred_ctr": None, "true_lift": None,
                             "status": "UNKNOWN_BASELINE"})
                continue
            pl = pred_lift(cat, dsgn, weights)
            rows.append({"category": cat, "design": dsgn, "baseline": base,
                         "pred_lift": pl, "pred_ctr": base + pl, "true_lift": true_lift(cat, dsgn),
                         "status": "SCORED"})
    df = pd.DataFrame(rows)
    scored = df[df["status"] == "SCORED"].reset_index(drop=True)
    refused = df[df["status"] != "SCORED"].reset_index(drop=True)
    return scored, refused


def ab_observed(pool, seed=SEED):
    """每个候选做一次小流量 A/B 回测: 对照臂 = 类目基线, 实验臂 = 基线 + 真值提升."""
    rng = np.random.default_rng(seed)
    p_c_list = [r.baseline for r in pool.itertuples()]
    p_t_list = [r.baseline + r.true_lift for r in pool.itertuples()]
    clicks_c = [int(rng.binomial(AB_PER_ARM, p)) for p in p_c_list]
    clicks_t = [int(rng.binomial(AB_PER_ARM, p)) for p in p_t_list]
    out = pool.copy()
    out["ab_lift"] = [ct / AB_PER_ARM - cc / AB_PER_ARM for ct, cc in zip(clicks_t, clicks_c)]
    out["ab_se"] = [math.sqrt(pt * (1 - pt) / AB_PER_ARM + pc * (1 - pc) / AB_PER_ARM)
                    for pt, pc in zip(p_t_list, p_c_list)]
    z = float(norm.ppf(0.975))
    out["ab_lo"] = out["ab_lift"] - z * out["ab_se"]
    out["ab_hi"] = out["ab_lift"] + z * out["ab_se"]
    return out


def readability(f):
    """两种可读性口径同时给, 不做调和, 不取平均."""
    area = f["text_area"]
    mass = area * f["text_contrast"]
    a_ok = AREA_MIN <= area <= AREA_MAX
    b_ok = mass >= MASS_MIN
    return {"area_pct": pct(area, 1), "contrast": round(f["text_contrast"], 2), "mass": round(mass, 4),
            "verdict_area": "PASS" if a_ok else "REJECT",
            "verdict_mass": "PASS" if b_ok else "REJECT",
            "flip": "READABILITY_FLIP" if a_ok != b_ok else "SAME"}


def rank_map(df):
    """给候选池按预测提升排出全池名次 (1 = 最好)."""
    srt = df.sort_values(["pred_lift", "category", "design"], ascending=[False, True, True]).reset_index(drop=True)
    return {f"{r.category}|{r.design}": i + 1 for i, r in srt.iterrows()}


def order_changes(rank_a, rank_b):
    """两个排序之间顺序发生改变的候选对数, 以及总对数."""
    keys = sorted(rank_a, key=lambda k: rank_a[k])
    pairs = [(keys[i], keys[j]) for i in range(len(keys)) for j in range(i + 1, len(keys))]
    changed = [(a, b) for a, b in pairs if (rank_a[a] - rank_a[b]) * (rank_b[a] - rank_b[b]) < 0]
    return len(changed), len(pairs), changed


def overlapping_pairs(df):
    """A/B 提升 95% 区间两两重叠的候选对数."""
    rows = df.to_dict("records")
    pairs = [(rows[i], rows[j]) for i in range(len(rows)) for j in range(i + 1, len(rows))]
    ov = [(a, b) for a, b in pairs if not (a["ab_hi"] < b["ab_lo"] or b["ab_hi"] < a["ab_lo"])]
    return len(ov), len(pairs)


# ================= 主流程 =================
pool, refused = build_pool(PLATFORM_W["tiktok"])
cat_max = pool.groupby("category")["pred_lift"].max()
cat_min = pool.groupby("category")["pred_lift"].min()

print("=== 0. 口径声明 ===")
print("特征来源: 夹具给定的数值向量 (realism/face/contrast/legibility/white_bg)")
print("真实运行需接视觉特征抽取器, 本卡不测抽取器本身, 只测拿到特征之后的判定纪律")
print(f"候选池 = {len(pool)} 行 (3 个有基线类目 x 6 张封面); 另有 {len(refused)} 行无类目基线被拒判")
print("类目基线 CTR: " + ", ".join("%s %.2f%%" % (CATEGORY_CN[c], pct(BASELINE[c])) for c in BASELINE))
base_gap = max(BASELINE.values()) - min(BASELINE.values())
within_range = float((cat_max - cat_min).max())
lift_gap = float(cat_max.max() - cat_min.min())
print(f"类目间基线极差 = {pct(base_gap)} 个百分点")
print(f"类目内封面预测提升极差 (最宽的类目) = {pct(within_range)} 个百分点")
print(f"基线极差是类目内封面极差的 {round(base_gap / within_range, 2)} 倍 -> 直接跨类目比分必然被基线主导")
print(f"全池预测提升极差 (跨类目) = {pct(lift_gap)} 个百分点")
print(f"口径参数: LIFT_SCALE = {LIFT_SCALE:.4f}, TRUTH_SCALE = {TRUTH_SCALE:.4f}, RHO_LOW = {RHO_LOW:.2f}, "
      f"面积区间 = {AREA_MIN:.2f}-{AREA_MAX:.2f}, 质量下限 = {MASS_MIN:.2f}, 回测每臂 = {AB_PER_ARM:,} 曝光")
for pf in PLATFORM_W:
    print(f"{pf} 政策权重表: " + ", ".join("%s %.2f" % (k, PLATFORM_W[pf][k]) for k in FEATS))

# ---- 一: 同一张封面换个类目排名就变 ----
print("\n=== 一. 同一张封面在不同类目的类目内排名 (TikTok 权重) ===")
tmp = pool.copy()
tmp["rank_in_cat"] = tmp.groupby("category")["pred_lift"].rank(ascending=False, method="min").astype(int)
piv = tmp.pivot(index="design", columns="category", values="rank_in_cat")[list(CATEGORY_CN)[:3]]
piv.columns = [CATEGORY_CN[c] for c in piv.columns]
print(piv.to_string())
spread = piv.max(axis=1) - piv.min(axis=1)
worst_design = spread.idxmax()
rank_bottle = int(piv.loc[worst_design].iloc[0])
rank_pump = int(piv.loc[worst_design].iloc[1])
rank_crib = int(piv.loc[worst_design].iloc[2])
print(f"排名跨度最大的封面 = {worst_design}: 类目内排名 {piv.loc[worst_design].tolist()}, 跨度 {int(spread.max())} 位")
print(f"同一张 {worst_design}: 在 奶瓶 排第 {rank_bottle}, 在 吸奶器 排第 {rank_pump}, 在 婴儿床 排第 {rank_crib}")

# ---- 二: 跨类目直接比分必错 ----
print("\n=== 二. 跨类目排序: 绝对预测 CTR vs 减类目基线的残差 ===")
by_abs = pool.sort_values(["pred_ctr", "design"], ascending=[False, True]).reset_index(drop=True)
by_res = pool.sort_values(["pred_lift", "design"], ascending=[False, True]).reset_index(drop=True)
print("按绝对预测 CTR 的 Top3 (每行 CTR 里都含自己的类目基线):")
print(by_abs[["category", "design", "baseline", "pred_ctr", "pred_lift", "true_lift"]].head(3).to_string(index=False))
print("按残差 (= 预测提升) 的 Top3:")
print(by_res[["category", "design", "baseline", "pred_lift", "true_lift"]].head(3).to_string(index=False))

abs_pick = by_abs.iloc[0]
res_pick = by_res.iloc[0]
true_best = pool.loc[pool["true_lift"].idxmax()]
loss = float(true_best["true_lift"] - abs_pick["true_lift"])
rel_loss = loss / float(true_best["baseline"] + true_best["true_lift"])
top_cat = max(BASELINE, key=BASELINE.get)
n_top_cat = int((by_abs.head(3)["category"] == top_cat).sum())
med_true_abs = float(by_abs.head(3)["true_lift"].median())
med_true_res = float(by_res.head(3)["true_lift"].median())
print(f"绝对口径选中: {CATEGORY_CN[abs_pick['category']]} / {abs_pick['design']}, 真实提升 {pct(abs_pick['true_lift'])} pp")
print(f"残差口径选中: {CATEGORY_CN[res_pick['category']]} / {res_pick['design']}, 真实提升 {pct(res_pick['true_lift'])} pp")
print(f"夹具真值最优: {CATEGORY_CN[true_best['category']]} / {true_best['design']}, 真实提升 {pct(true_best['true_lift'])} pp")
print(f"错选造成的真实 CTR 损失 = {pct(loss)} 个百分点, 相对最优封面实际 CTR 低 {pct(rel_loss)}%")
print(f"折算到一次 {PROMO_IMPULSES:,} 曝光的加热: 少 {int(round(loss * PROMO_IMPULSES))} 次点击")
print(f"绝对口径 Top3 来自基线最高类目({CATEGORY_CN[top_cat]})的条数 = {n_top_cat} / 3")
print(f"Top3 的真实提升中位数: 绝对口径 {pct(med_true_abs)} pp vs 残差口径 {pct(med_true_res)} pp")

assert abs_pick["category"] != res_pick["category"], "绝对口径与残差口径应选出不同类目的封面"
assert res_pick["design"] == true_best["design"] and res_pick["category"] == true_best["category"], \
    "残差口径的 Top1 应与夹具真值最优一致"
assert loss > 0, "跨类目直接比分应造成正的绝对损失"
assert n_top_cat == 3, "绝对口径 Top3 应全部来自基线最高的类目 (这才是混淆的来源)"
assert med_true_res > med_true_abs, "残差口径 Top3 的真实提升中位数应高于绝对口径"
assert rank_bottle == 1 and rank_pump == 4, "同一张封面应在一个类目排第 1, 在另一个类目排第 4"

# ---- 三: 点值不可信, 只能给区间 ----
print("\n=== 三. 预测提升 vs A/B 观测提升 (回测每臂 %d 曝光) ===" % AB_PER_ARM)
ab = ab_observed(pool)
rho, pval = spearmanr(ab["pred_lift"], ab["ab_lift"])
rho = float(rho)
ov_pairs, all_pairs = overlapping_pairs(ab)
adj_gap = pool.groupby("category")["pred_lift"].apply(lambda s: float(s.sort_values().diff().dropna().median()))
med_adj = float(adj_gap.median())
se_mean = float(ab["ab_se"].mean())
verdict_rank = "LOW_CONFIDENCE_RANKING" if rho < RHO_LOW else "USABLE_RANKING"
rho_true = float(spearmanr(ab["pred_lift"], ab["true_lift"]).statistic)
print(f"Spearman rho (预测提升 vs 夹具真值提升) = {round(rho_true, 4)} <- 模型对真值排得中等偏上")
print(f"Spearman rho (预测提升 vs A/B 观测提升, n = {len(ab)}) = {round(rho, 4)}, p = {float(pval):.4g}")
print(f"单候选观测提升的标准误均值 = {pct(se_mean)} pp, 类目内相邻候选的预测提升中位差 = {pct(med_adj)} pp")
print(f"两两 95% 区间重叠的候选对 = {ov_pairs} / {all_pairs} 对 ({pct(ov_pairs / all_pairs, 1)}%)")
print(f"排序判定 = {verdict_rank} (判据: rho < {RHO_LOW:.2f})")
print(f"每臂 {AB_PER_ARM:,} 曝光下可区分的最小提升 (95%, 双臂) = {pct(2 * 1.96 * se_mean)} pp")
top2 = by_res.head(2)
gap_pp = float(top2["true_lift"].iloc[0] - top2["true_lift"].iloc[1])
p_pool = float(np.mean([r.baseline + r.true_lift / 2.0 for r in pool.itertuples()]))
need_n = int(math.ceil(2 * 1.96 ** 2 * p_pool * (1 - p_pool) / max(gap_pp, 1e-9) ** 2))
print(f"要分辨残差 Top1 与 Top2 的真实差距 {pct(gap_pp)} pp (池内均值 CTR {pct(p_pool)}%), "
      f"双侧 95% 需每臂约 {need_n:,} 次曝光 = 当前的 {round(need_n / AB_PER_ARM, 1)} 倍")

assert rho_true > rho, "模型对真值的排序能力应明显好于可观测数据能证明的程度"
assert rho < RHO_LOW, "该夹具下预测提升与 A/B 观测提升的秩相关应低于阈值"
assert verdict_rank == "LOW_CONFIDENCE_RANKING", "秩相关低于阈值必须判 LOW_CONFIDENCE_RANKING"
assert ov_pairs > 0, "应存在区间无法区分的候选对"
assert se_mean > med_adj, "观测噪声标准误应大于类目内相邻候选的预测差距"
assert need_n > AB_PER_ARM, "当前回测量级应不足以分辨头两名候选"

# ---- 四: 可读性的度量方式会翻结论 ----
print("\n=== 四. 可读性: 面积口径 vs 占比 x 对比度口径 ===")
read_df = pd.DataFrame([{"design": d, **readability(DESIGNS[d])} for d in DESIGNS])
print(read_df.to_string(index=False))
flips = read_df[read_df["flip"] == "READABILITY_FLIP"]
print(f"判定翻面的封面数 = {len(flips)} / {len(read_df)} 张")
for r in flips.itertuples():
    print(f"  {r.design}: 面积口径 {r.verdict_area} (文字占比 {r.area_pct}%) / "
          f"占比x对比度口径 {r.verdict_mass} (质量 {r.mass:.4f}, 门槛 {MASS_MIN})")
print(f"口径 A 的 REJECT 数 = {int((read_df['verdict_area'] == 'REJECT').sum())}, "
      f"口径 B 的 REJECT 数 = {int((read_df['verdict_mass'] == 'REJECT').sum())}")

d2v = read_df[read_df["design"] == "D2_妈妈抱娃实拍"].iloc[0]
d3v = read_df[read_df["design"] == "D3_场景加大字"].iloc[0]
assert len(flips) == 3, "两种可读性口径应恰好让 3 张封面翻面"
assert d2v["verdict_area"] == "PASS" and d2v["verdict_mass"] == "REJECT", \
    "D2 应在面积口径 PASS / 占比x对比度口径 REJECT"
assert d3v["verdict_area"] == "REJECT" and d3v["verdict_mass"] == "PASS", \
    "D3 应在面积口径 REJECT / 占比x对比度口径 PASS"
assert len(read_df) == 6, "可读性核对应覆盖全部 6 张封面"

# ---- 五: 平台偏好是政策参数, 不是精度 ----
print("\n=== 五 A. 把真实感权重从 %.2f 调到 %.2f (差额转给对比度) ===" % (POLICY_REALISM, POLICY_REALISM_ALT))
w_alt = dict(PLATFORM_W["tiktok"])
w_alt["realism"] = POLICY_REALISM_ALT
w_alt["contrast"] = round(w_alt["contrast"] + (POLICY_REALISM - POLICY_REALISM_ALT), 4)
print(f"调整后权重表 = {w_alt}, 加和 = {round(sum(w_alt.values()), 4)}")
pool_alt, _ = build_pool(w_alt)
rank_base = rank_map(pool)
rank_alt = rank_map(pool_alt)
changed_a, total_pairs, _ = order_changes(rank_base, rank_alt)
old_top = sorted(rank_base, key=lambda k: rank_base[k])[0]
new_top = sorted(rank_alt, key=lambda k: rank_alt[k])[0]
top1_changed = old_top != new_top
verdict_policy = "POLICY_SENSITIVE" if (top1_changed or changed_a / total_pairs >= 0.15) else "POLICY_STABLE"
print(f"残差 Top1: {old_top} -> {new_top} (是否改变 = {top1_changed})")
print(f"顺序改变的候选对 = {changed_a} / {total_pairs} 对 ({pct(changed_a / total_pairs, 1)}%)")
print(f"权重敏感性判定 = {verdict_policy}")
for k in sorted([k for k in rank_base if k.endswith("D2_妈妈抱娃实拍")], key=lambda k: rank_base[k]):
    print(f"  {k}: 名次 {rank_base[k]} -> {rank_alt[k]}")
alt_top_row = pool_alt.sort_values(["pred_lift", "design"], ascending=[False, True]).reset_index(drop=True).iloc[0]
alt_top_best = bool(alt_top_row["design"] == true_best["design"] and alt_top_row["category"] == true_best["category"])
alt_row_same = float(pool_alt[(pool_alt["category"] == res_pick["category"])
                              & (pool_alt["design"] == res_pick["design"])]["pred_lift"].iloc[0])
alt_margin = float(alt_top_row["pred_lift"]) - alt_row_same
true_delta = float(res_pick["true_lift"]) - float(alt_top_row["true_lift"])
print(f"调档前 Top1 = {CATEGORY_CN[res_pick['category']]} / {res_pick['design']}: "
      f"预测提升 {pct(res_pick['pred_lift'], 3)} pp, 真实提升 {pct(res_pick['true_lift'])} pp")
print(f"调档后 Top1 = {CATEGORY_CN[alt_top_row['category']]} / {alt_top_row['design']}: "
      f"预测提升 {pct(alt_top_row['pred_lift'], 3)} pp, 真实提升 {pct(alt_top_row['true_lift'])} pp")
print(f"同一行 (调档前 Top1) 在新权重下的预测提升 = {pct(alt_row_same, 3)} pp, "
      f"新权重全池最高分 = {pct(alt_top_row['pred_lift'], 3)} pp, 分差仅 {pct(alt_margin, 3)} pp")
print(f"纯粹改政策参数导致 Top1 的真实提升下降 {pct(true_delta)} pp, 全程没有新增一条数据; "
      f"真实差距是预测分差的 {round(true_delta / alt_margin, 1)} 倍")
print(f"调档后 Top1 是否仍是夹具真值最优 = {alt_top_best} (政策换了人, 预测分层面看不出来)")
print("这一步没有新增任何数据, 只改了一个政策参数 -> 它改变的是谁排第一, 不是模型准不准")

assert abs(sum(w_alt.values()) - 1.0) < 1e-9, "政策权重表必须加和为 1"
assert changed_a > 0, "真实感权重调档应至少改变一对候选的相对顺序"
assert verdict_policy == "POLICY_SENSITIVE", "该调档幅度下排序应判为政策敏感"
assert true_delta > 0.003, "改政策参数应能在不新增数据的前提下改变 Top1 的真实提升"
assert alt_row_same < float(alt_top_row["pred_lift"]), "调档后原 Top1 应被别的候选超过"
assert true_delta > 5 * alt_margin, "真实提升差应远大于换人时的预测分差 (预测分看不出来)"

print("\n=== 五 B. 换一个平台政策 (TikTok 真实感 vs Amazon 白底) ===")
pool_amz, _ = build_pool(PLATFORM_W["amazon"])
amz_top = pool_amz.sort_values(["pred_lift", "design"], ascending=[False, True]).reset_index(drop=True).iloc[0]
amz_true_best = pool_amz.loc[pool_amz["true_lift"].idxmax()]
changed_b, _, _ = order_changes(rank_base, rank_map(pool_amz))
amz_is_true_best = (amz_top["design"] == amz_true_best["design"]) and (amz_top["category"] == amz_true_best["category"])
print(f"TikTok 政策下的残差 Top1 = {CATEGORY_CN[res_pick['category']]} / {res_pick['design']} "
      f"(预测提升 {pct(res_pick['pred_lift'])} pp, 真实 {pct(res_pick['true_lift'])} pp)")
print(f"Amazon 政策下的残差 Top1 = {CATEGORY_CN[amz_top['category']]} / {amz_top['design']} "
      f"(预测提升 {pct(amz_top['pred_lift'])} pp, 真实 {pct(amz_top['true_lift'])} pp)")
print(f"两套平台政策之间顺序改变的候选对 = {changed_b} / {total_pairs} 对 ({pct(changed_b / total_pairs, 1)}%)")
print(f"Amazon 口径的残差 Top1 是否仍是夹具真值最优 = {amz_is_true_best}")
print(f"  池内真值最优 = {CATEGORY_CN[amz_true_best['category']]} / {amz_true_best['design']}, "
      f"真实提升 {pct(amz_true_best['true_lift'])} pp, 比 Amazon 口径 Top1 高 "
      f"{pct(float(amz_true_best['true_lift']) - float(amz_top['true_lift']))} pp")

assert amz_top["design"] != res_pick["design"], "平台政策不同应选出不同的封面"
assert not amz_is_true_best, "换平台政策后残差口径的 Top1 不再等于真值最优 (残差只解决和谁比)"

# ---- 六: 无基线必须拒判 ----
print("\n=== 六. 新品类无类目基线 -> 拒判 ===")
print(f"被拒判的行数 = {len(refused)}, 状态集合 = {sorted(set(refused['status']))}")
print(refused[["category", "design", "baseline", "pred_ctr", "status"]].to_string(index=False))
print(f"拒判分支覆盖的类目 = {sorted(set(CATEGORY_CN[c] for c in refused['category']))}")
assert len(refused) == 6, "无基线类目下 6 张封面应全部进入拒判分支"
assert set(refused["status"]) == {"UNKNOWN_BASELINE"}, "无基线行必须判 UNKNOWN_BASELINE"
assert refused["pred_ctr"].isna().all() and refused["pred_lift"].isna().all(), \
    "UNKNOWN_BASELINE 行不得给出分数"
assert not refused["category"].isin(pool["category"]).any(), "拒判类目不得混进打分池"

# ---- 交付面 ----
print("\n=== 交付面汇总 (残差排序 + 区间 + 风险标记) ===")
final = ab.sort_values(["pred_lift", "design"], ascending=[False, True]).head(5).copy()
final = final.assign(
    category=final["category"].map(CATEGORY_CN),
    baseline_pct=final["baseline"].apply(lambda x: pct(x)),
    pred_lift_pp=final["pred_lift"].apply(lambda x: pct(x, 3)),
    ab_lift_pp=final["ab_lift"].apply(lambda x: pct(x, 3)),
    ab_ci_pp=final.apply(lambda r: "[%+.2f, %+.2f]" % (pct(r["ab_lo"]), pct(r["ab_hi"])), axis=1),
    rank_verdict=verdict_rank,
)
print(final[["category", "design", "baseline_pct", "pred_lift_pp", "ab_lift_pp", "ab_ci_pp",
             "rank_verdict", "status"]].to_string(index=False))
print(f"排序口径 = 减类目基线的残差 | 判定标记 = {verdict_rank} / {verdict_policy} / UNKNOWN_BASELINE / "
      f"READABILITY_FLIP ({len(flips)} 张)")
print("交付的是排序 + 区间 + 风险标记, 不是单点预测 CTR; 无基线与口径翻面的条目一律不静默给分")

print("\n=== ROI 口径 (只给算式与输入, 不折算金额) ===")
done_exposure = len(pool) * 2 * AB_PER_ARM
observe_rows = 5
idle_rows = len(pool) - observe_rows
print(f"本批已跑实验量 = {len(pool)} 行 x 2 臂 x {AB_PER_ARM:,} 曝光 = {done_exposure:,} 次曝光, "
      f"仍无法区分 {ov_pairs} / {all_pairs} 对")
print(f"若只给交付面前 {observe_rows} 名补到可分辨量级, 其余 {idle_rows} 行停在观察位: "
      f"可避免的无效实验 = {idle_rows} 行 x 2 臂 x {AB_PER_ARM:,} 曝光 = {idle_rows * 2 * AB_PER_ARM:,} 次曝光")
print(f"错选的点击口径 = {int(round(loss * PROMO_IMPULSES))} 次点击 / 每 {PROMO_IMPULSES:,} 曝光; "
      f"金额需 PDP 转化率与客单价, 本卡未验证不填数")
print(f"真值最优封面的实际 CTR = {pct(float(true_best['baseline'] + true_best['true_lift']))}% "
      f"(基线 {pct(true_best['baseline'])}% + 真实提升 {pct(true_best['true_lift'])} pp)")

print("\n[✓] Skill-Short-Video-Thumbnail-CTR-Predictor 测试通过")
```

## ④ 技能关联

- **前置**：[[Skill-Product-3D-Visualization-AR-Preview]]——婴儿床这类大件需要真实房间里的尺度感，它决定 `realism` 与 `face` 特征能不能拿到；③ 已声明特征由夹具给定，抽取器不在本卡测试范围内。
- **延伸**：[[Skill-Ad-Creative-Personalization-Bandit]]——本卡交付的是**发布前的先验排序 + 区间**，③ 实测每臂 5,000 曝光分辨不了 0.26 pp 的差距，所以真要收敛得靠在线分配曝光的那一步。
- **可组合**：[[Skill-Creative-Fatigue-Detection]]——封面进入衰退期后重新回到候选池，此时必须重取类目基线，否则残差口径失效。
- **可组合**：[[Skill-Video-Compliance-Pre-Screen]]——③ 的可读性闸门只管「看不看得清」，封面文字**能不能出现**由合规闸门判，且结论不可跨市场复用。
- **可组合**：[[Skill-TikTok-Live-Real-Time-CVR-Prediction]]——同为 TikTok 侧的先验预测，但那条量的是直播实时 CVR，与本卡的静态封面 CTR 不是同一个对象，分数不可混用。

## ⑤ 商业价值评估

- **ROI 算式（不折算成固定金额，本库惯例：夹具数字不冒充企业实测）**
  - 口径：每月 1 次跨类目创意排期，每次候选池 18 行（3 个有基线类目 × 6 张封面）；一次信息流加热按 100,000 曝光计。
  - **选错封面的代价（本卡的主价值项，是风险规避不是省工时）**：① 结论一实测按绝对预测 CTR 选与按残差选相差 **0.43** 个百分点真实提升 → 少 **434** 次点击 / 每 100,000 曝光。折成钱的算式 = `434 × PDP 转化率 × 客单价`，两个系数均需企业数据，**本卡未验证，不填数**。
  - **省下的无效回测量**：③ 实测要分辨残差 Top1 与 Top2 的 **0.26** pp 差距需每臂约 **51,372** 次曝光，而每臂 5,000 时 **150 / 153** 对的区间重叠。按「只给值得分辨的 5 个候选排够量级、其余 13 个停在观察位」的口径，可避免的实验占用 = `13 行 × 2 臂 × 5,000 曝光 = 130,000 次曝光 / 批`（口径：这是**不必再跑的分辨不出结论的实验量**，不是收入）。
  - **省下的复核工时**：判定码一次性把三类条目分流（`UNKNOWN_BASELINE` 6 行不打分、`READABILITY_FLIP` 3 张需带口径送人工、其余进排序），人工只看名单不做全量看图。工时金额取决于每封面复核时长单价，**本卡未验证**。
- **未验证项**：① 特征是**夹具给定的数值向量**，视觉特征抽取器的准确率与偏差**未测**，本卡不为其背书；② 真值由构造已知，**0.43 pp 损失是机制演示**，不等于企业每次排期都会错选，真实错选频率需从历史改版记录回算；③ 全部阈值与系数（面积区间 0.05–0.20、质量下限 0.05、ρ 阈值 0.50、LIFT_SCALE 0.0200、TRUTH_SCALE 0.0180、每臂 5,000 曝光）都是**口径参数**，换品类/平台/流量结构必须重标；④ 平台权重（TikTok 真实感 0.60、Amazon 白底 0.55）是**政策参数不是事实**，③ 实测仅把真实感调到 0.30 就让 Top1 的真实提升下降 **0.48** pp 而预测分只差 **0.061** pp，所以任何调档都要与内容负责人一起签署版本；⑤ 点击到 GMV 的链路（PDP 转化率、客单价、退货率）未验证，CO-06 侧收益不做估算。
- **实施难度**：⭐⭐⭐（判定逻辑只用 numpy / pandas / scipy；真正的成本在**类目基线表**——每个 listing 要有近 90 天首图 CTR 基线，以及**特征抽取器**接入与两套可读性口径的登记）
- **优先级**：⭐⭐⭐⭐（它挡的是「把预算投给真实表现更差的创意」这类一次性、可量化的错；② 场景 A 的 434 次点击 / 10 万曝光是可直接复算的口径，且与 C-033 现有发布前审核动作同批落地）
- **依据**：卡内 ③ 实测——跨类目直接比分损失 **0.43** 个百分点（绝对口径 Top3 **3 / 3** 来自基线最高类目）、同一张封面在奶瓶第 **1** 吸奶器第 **4**、每臂 5,000 曝光下秩相关 **0.1631** 与 **150 / 153** 对区间重叠、真实感 **0.60** → **0.30** 使 **22 / 153** 对顺序改变、可读性两口径翻面 **3 / 6** 张、无基线 **6** 行判 `UNKNOWN_BASELINE`
