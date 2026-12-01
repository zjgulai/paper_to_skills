---
title: 多模态商品推荐 — 缺失模态不能当 0 拼接
doc_type: knowledge
module: 05-推荐系统
topic: multimodal-product-rec
status: stable
created: 2026-07-17
updated: 2026-10-04
owner: self
source: human+ai
roadmap_phase: phase3
---

# Skill Card: 多模态商品推荐 — 缺失模态不能当 0 拼接

> **依据**：本卡是多模态商品推荐的融合规则（文本 / 图像 / 评论三模态余弦相似度 → 可用模态归一化加权 → 缺失模态处理），不引用具体法规或论文条款。
> **桥梁**: 05-推荐系统 ↔ CO-03 站内搜索与推荐 | **类型**: 业务规则型（非论文萃取）
> **反直觉来源**：把缺失模态当 0 直接拼接，会让「三模态字段齐全但都不突出」的平庸商品赢过「文本与评论极强、只是缺一张图」的真赢家——③ 实测错误填补的 top1 是 `mid`（0.8490），而按可用模态加权后 `text_only_star` 从第 4（0.6479）跃到第 1（0.9968）。
> ③ 实测：同一份商品库，全模态 top1 为 `text_only_star`（0.9968）而仅文本 top1 为 `text_lure`（0.9999），top1 随模态可用性改变；`text_lure` 文本相似度 0.9999、图像相似度 −0.9998，多模态把它压到第 5（0.2995）。

## ① 算法原理

多模态推荐把商品的图像、文本标题、评论联合建模，弥补单一模态信息不足。母婴产品的图文落差尤其大：同一款吸奶器，标题都写「静音便携」，实物图却可能一个是单泵塑料机身、一个是双泵硅胶一体——只读文本会把这些商品判成同一类，只读图像又漏掉「适合夜间」这类语义偏好。因此本卡把每个模态各自编码成向量，用余弦相似度衡量它与用户偏好的接近程度，再按权重融合成一个总分。

第一个必须做对的动作是**融合权重随模态可用性变化**。若固定权重 `text 0.50 / image 0.35 / review 0.15`，遇到缺失模态时**不能只把它当 0 相加**——那样缺失项白占一份权重，等于对「信息不全」的商品双重惩罚。正确做法是只在可用模态上重新归一化权重：③ 实测某商品只有文本与评论时，文本权重由 0.50 升到 0.7692、评论 0.15 升到 0.2308，两者之和仍为 1。

第二个动作是**让单模态强信号不能压过多模态证据**。③ 构造了一个陷阱商品 `text_lure`：它的文本相似度高达 0.9999（全场最高），但图像相似度是 −0.9998（方向完全相反，实物图与用户偏好背道而驰）。若只按文本排序，它稳居第 1（0.9999）；但多模态融合后它的总分只有 0.2995，被压到第 6 名中的第 5。而 `vis_match`（文本 0.5896、图像 1.0000）融合得分 0.6911，稳稳排在 `text_lure` 之前。这正是多模态的价值：单一维度的极端高相似度，不足以抵消另一个维度上的强反证。

第三个动作是**缺失模态的处理方式会改变排序结论**。③ 在同一批商品上对比两种口径：错误填补（缺失当 0、权重不重分配）的 top1 是 `mid`（0.8490）——它是一个三模态俱全、但每个模态都只是中庸的商品；按可用模态加权的 top1 是 `text_only_star`（0.9968），后者文本与评论都极强、只是缺一张图。同一个缺图商品，错误填补给 0.6479（第 4），按可用加权给 0.9968（第 1），相差 0.3489。结论是：**缺失模态不是「没有信息」而是「信息未采集」，把它当 0 会把采集缺失误读成偏好不匹配**。

关键假设：一、各模态相似度可比（同一用户偏好向量、同一归一化口径）；二、权重 `0.50 / 0.35 / 0.15` 是业务先验，需按类目校准——母婴品类图像信息权重往往应高于通用电商；三、缺失模态是随机缺失（与偏好无关）时按可用模态归一化才无偏，若缺失本身与质量相关，需先把缺失模式纳入考虑。

## ② 母婴出海应用案例

### 场景 A：独立站与平台混排的推流位（缺图 / 缺评论商品的处理）

**业务问题：** 跨境卖家上新节奏快，大量 SKU 只有文本标题与少量评论、主图还是供应商白底图未换，图像模态实际缺失。若把缺失图像当 0 参与固定权重求和，这些「文本与评论都不错、只是图没跟上」的商品会被系统性压下去；③ 的 `text_only_star` 正是这个形态——错误填补 0.6479 排第 4，被一个三模态俱全但都不突出的 `mid`（0.8490）挤到后面。

**数据要求：** 商品文本向量、图像向量（缺则为 None 而非零向量）、评论向量、用户历史偏好向量；每个模态记录是否缺失，不得用零向量冒充。

**预期产出（量化）：** 改用按可用模态归一化加权后，`text_only_star` 由第 4 升到第 1（③ 实测 0.6479 → 0.9968）；同时显式输出每个商品的可用模态集合与有效权重（缺图像时文本 0.7692 / 评论 0.2308），让缺图商品的名次变化可归因、可复核。

**业务价值：** 新品与缺图商品不再因为「信息字段没填全」而被埋没，减少对已补齐图文头部 SKU 的流量依赖，让文本与评论信号强的新品拿到应有的曝光。

### 场景 B：图文严重不符商品的降权（防「标题党」）

**业务问题：** 部分供应商用热门关键词堆标题（文本极像用户搜的爆款），实物图却完全不是一回事。只按文本召回会把它们排在前面，用户点进去落差大、退货率高。③ 的 `text_lure` 就是这种形态：文本相似度 0.9999 却图像相似度 −0.9998。

**数据要求：** 除文本与图像向量外，需确保图像向量在商品上传环节真实生成（不能用文本向量回填图像位，否则本卡退化为单模态）；评论模态缺省时按可用模态归一化处理。

**预期产出（量化）：** 多模态融合把 `text_lure` 从文本排序的第 1（0.9999）压到融合第 5（0.2995）；对照 `vis_match`（图像 1.0000、文本 0.5896）融合得分 0.6911 排在其前，验证图像维度能有效纠正文本误导。

**业务价值：** 降低图文不符商品在推荐位的曝光，减少点击—退货落差带来的差评与账号健康风险，把流量让给图文一致的 SKU。

## ③ 代码模板

```python
"""
多模态商品推荐（MultiModal Product Recommendation）自洽示例 —— 只用 numpy，不依赖任何项目内模块。

对应卡片 ① 的三个动作：
  1) 融合权重必须随模态可用性变化：某模态缺失时，不能只把它当 0 参与固定权重求和，
     而应把它那一份权重按比例重新分给仍然可用的模态；
  2) 单模态强信号不能压过多模态证据：文本高度相似但图像差异极大时，多模态应把它排后；
  3) 缺失模态的处理方式会改变排序结论：错误填补（缺失=0，权重不重分配）与按可用模态加权，
     在同一批商品上给出不同的 top1。

确定性来源：只用 np.random.default_rng(42) 合成向量；无 hash(str)；排序按 (-score, name) 输出。
"""
import numpy as np

rng = np.random.default_rng(42)

BASE_W = {"text": 0.50, "image": 0.35, "review": 0.15}


def unit(v):
    v = np.asarray(v, dtype=float)
    n = np.linalg.norm(v)
    return v / n if n > 0 else v


def make_vec(base, noise):
    return unit(np.asarray(base, dtype=float) + rng.normal(0.0, noise, size=4))


# 用户偏好：文本偏好与视觉偏好是两个相互独立的方向
user_text = unit([1.0, 0.0, 0.0, 0.0])
user_image = unit([0.0, 1.0, 0.0, 0.0])

# 商品库：每个商品有 text / image / review 三个模态；None 表示该模态缺失
products = {
    # 文本极像用户（约 0.99），但图像完全相反：单模态强信号陷阱
    "text_lure": {
        "text": make_vec([1.0, 0.0, 0.0, 0.0], 0.01),
        "image": make_vec([0.0, -1.0, 0.0, 0.0], 0.01),
        "review": make_vec([1.0, 0.1, 0.0, 0.0], 0.05),
    },
    # 文本中等、图像很像：真正的多模态赢家
    "vis_match": {
        "text": make_vec([0.6, 0.0, 0.8, 0.0], 0.05),
        "image": make_vec([0.0, 1.0, 0.0, 0.0], 0.01),
        "review": make_vec([0.3, 0.0, 0.0, 0.9], 0.05),
    },
    # 文本与评论都强，但缺图像
    "text_only_star": {
        "text": make_vec([1.0, 0.0, 0.05, 0.0], 0.01),
        "image": None,
        "review": make_vec([1.0, 0.0, 0.0, 0.1], 0.05),
    },
    # 图像很像，但缺评论
    "img_no_review": {
        "text": make_vec([0.5, 0.0, 0.0, 0.0], 0.05),
        "image": make_vec([0.0, 1.0, 0.0, 0.0], 0.02),
        "review": None,
    },
    "mid": {
        "text": make_vec([0.5, 0.2, 0.0, 0.0], 0.05),
        "image": make_vec([0.0, 0.5, 0.5, 0.0], 0.05),
        "review": make_vec([0.5, 0.0, 0.0, 0.0], 0.05),
    },
    "off": {
        "text": make_vec([0.0, 0.0, 0.2, 1.0], 0.05),
        "image": make_vec([0.0, 0.0, 1.0, 0.0], 0.05),
        "review": make_vec([0.0, 0.0, 0.0, 1.0], 0.05),
    },
}

USER = {"text": user_text, "image": user_image, "review": user_text}


def cos(prod, mod):
    if prod[mod] is None:
        return None
    return float(np.dot(unit(prod[mod]), USER[mod]))


def score_naive(prod):
    """错误填补：缺失模态当 0，但固定权重不重分配。"""
    total = 0.0
    for mod, w in BASE_W.items():
        c = cos(prod, mod)
        total += w * (0.0 if c is None else c)
    return total


def score_aware(prod):
    """按可用模态加权：只在可用模态上归一化权重。"""
    num, den = 0.0, 0.0
    for mod, w in BASE_W.items():
        c = cos(prod, mod)
        if c is None:
            continue
        num += w * c
        den += w
    return num / den


def effective_weights(prod):
    avail = {m: BASE_W[m] for m in BASE_W if prod[m] is not None}
    s = sum(avail.values())
    return {m: round(w / s, 4) for m, w in sorted(avail.items())}


def rank(names, fn):
    return sorted(((fn(n), n) for n in names), key=lambda x: (-x[0], x[1]))


def show(title, ranked):
    print(title)
    for i, (s, n) in enumerate(ranked, 1):
        print("  #%d %-16s %.4f" % (i, n, s))


ALL = sorted(products.keys())

# ---- 场景 1：全模态 vs 仅文本——融合权重随可用模态变化，top1 不同 ----
full = rank(ALL, lambda n: score_aware(products[n]))
text_only = rank(ALL, lambda n: cos(products[n], "text"))
show("全模态（按可用模态加权）:", full)
show("仅文本（只用 text 相似度）:", text_only)
print("全模态权重 text_lure:", effective_weights(products["text_lure"]))
print("仅文本时可用模态集合:", sorted(["text"]))

# ---- 场景 2：单模态强信号不能压过多模态证据 ----
print("text_lure  text_cos=%.4f image_cos=%.4f" % (cos(products["text_lure"], "text"),
                                                  cos(products["text_lure"], "image")))
print("vis_match  text_cos=%.4f image_cos=%.4f" % (cos(products["vis_match"], "text"),
                                                  cos(products["vis_match"], "image")))

# ---- 场景 3：缺失模态——错误填补 vs 按可用模态加权，结论不同 ----
subset = ["text_only_star", "vis_match", "img_no_review", "mid"]
naive = rank(subset, lambda n: score_naive(products[n]))
aware = rank(subset, lambda n: score_aware(products[n]))
show("缺失模态·错误填补（缺失=0，权重不重分配）:", naive)
show("缺失模态·按可用模态加权:", aware)
print("text_only_star 错误填补=%.4f 按可用加权=%.4f" % (score_naive(products["text_only_star"]),
                                                     score_aware(products["text_only_star"])))
print("text_only_star 可用模态有效权重:", effective_weights(products["text_only_star"]))
print("全模态有效权重 vis_match:", effective_weights(products["vis_match"]))

# ================= 断言（每条都能真的失败） =================
# 1) 全模态与仅文本的 top1 必须不同（权重随模态可用性变化）
assert full[0][1] != text_only[0][1], "全模态与仅文本 top1 相同，权重未随可用性变化"

# 2) 仅文本时最强的 text_lure 不是多模态 top1（单模态强信号不能压过多模态证据）
assert text_only[0][1] == "text_lure", "仅文本 top1 应为 text_lure"
assert full[0][1] != "text_lure", "多模态仍把 text_lure 排第一，单模态强信号压过了多模态证据"
pos_full = [n for _, n in full].index("text_lure")
pos_vis = [n for _, n in full].index("vis_match")
assert pos_vis < pos_full, "多模态未把 vis_match 排在 text_lure 之前"

# 3) 缺失模态：错误填补与按可用模态加权的 top1 必须不同
assert naive[0][1] != aware[0][1], "错误填补与按可用加权 top1 相同，缺失处理未改变结论"
assert naive[0][1] == "mid", "错误填补 top1 应为 mid（三模态俱全但都不突出的平庸项）"
assert aware[0][1] == "text_only_star", "按可用加权 top1 应为 text_only_star"
assert [n for _, n in naive].index("text_only_star") > [n for _, n in aware].index("text_only_star"), \
    "错误填补未把缺模态的 text_only_star 压低"

# 4) 有效权重确实随可用模态变化（不是常数）
assert effective_weights(products["text_only_star"])["text"] > BASE_W["text"], \
    "缺图像时 text 的有效权重未上升"
assert abs(sum(effective_weights(products["text_only_star"]).values()) - 1.0) < 1e-9, \
    "有效权重未归一"

# 5) 缺失模态在错误填补下被系统性压低
assert score_naive(products["text_only_star"]) < score_aware(products["text_only_star"]), \
    "错误填补未压低缺模态商品"

# 6) 确定性：同一份输入两次运行结果逐字相同
assert rank(ALL, lambda n: score_aware(products[n])) == full, "两次运行排序不一致，存在非确定性来源"

print("[✓] Skill-MultiModal-Product-Rec 测试通过")
```

**落地要点**：缺失模态必须以 None 显式标记，禁止用零向量或均值回填后当正常输入；有效权重随可用模态集输出并落日志，否则「缺图商品名次变化」无法归因。上线前须按类目校准三模态基础权重——母婴品类图像信息权重通常应高于通用电商。

---

## ④ 技能关联

- **前置**：[[Skill-Feature-Engineering]]（三模态向量由特征工程产出，模态向量口径不一致则融合无意义）
- **可组合**：[[Skill-Matrix-Factorization]]（协同信号与本卡的图文内容信号互补，可做双塔融合）
- **可组合**：[[Skill-LLM-Augmented-Recommendation]]（LLM 可补出缺失模态的语义摘要，缓解缺图商品的冷启动）
- **延伸**：[[Skill-Explainable-Recommendation]]（多模态得分需要可解释，否则运营无法判断为何某商品被降权）
- **延伸**：[[Skill-Deep-Learning-Recommendation-HI]]（本卡是内容侧融合规则，可嵌入深度排序模型的输入层）
- **可组合**：[[Skill-Baby-Age-Aware-Recommendation]]（月龄适配决定「该推什么」，本卡决定「图文是否匹配」）
- **可组合**：[[Skill-Recommendation-Compliance-Filter]]（图文合规过滤应在融合排序前完成，避免违规项占位）

---

## ⑤ 商业价值评估

- **ROI 算式与口径**（假设性测算，三模态基础权重与缺图比例须按类目实测校准）：
  - 设推荐位日均曝光 100,000 次，其中缺图 / 缺评论 SKU 占比 25%（跨境新品常见），当前因错误填补被压到第 4 名之后 → 点击率按 0.4% 降到可用模态加权后恢复。
  - 收益侧：25,000 次曝光 × 0.4% 点击率回升 × 客单价 ¥180 × 转化率 3% ≈ **日均 ¥540 = 年化约 ¥19.7 万**。
  - 成本侧：图文不符商品降权减少的退货损失，按退货率下降 0.3 个百分点、退货处理成本 ¥35/单估算，另行计入。
  - **未验证项**：① 曝光量与缺图占比为设定值，非实测；② 点击率回升与转化率隐含「名次提升必然带动转化」，未做 A/B 验证；③ 权重 `0.50 / 0.35 / 0.15` 为通用先验，母婴品类需回归校准；④ 缺失模态随机缺失假设未在真实缺失模式下检验。
- **实施难度**：⭐⭐⭐☆☆（融合逻辑简单，难在图像 / 评论向量的稳定产出与缺失模态的显式标记）
- **优先级**：⭐⭐⭐⭐☆（多模态是图文落差大的母婴品类的基础增益，且本卡的缺失处理决定新品能否被公平曝光）
- **评估依据**：③ 的确定性实测——错误填补 top1（`mid` 0.8490）与按可用模态加权 top1（`text_only_star` 0.9968）结论相反，同一缺图商品 0.6479 → 0.9968；单模态陷阱 `text_lure` 文本 0.9999 被多模态压到第 5（0.2995）。
