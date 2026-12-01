---
title: Knowledge Graph Enhanced Recommendation — 知识图谱增强推荐
doc_type: knowledge
module: 05-推荐系统
topic: knowledge-graph-rec
status: stable
created: 2026-07-17
updated: 2026-10-05
owner: self
source: human+ai
roadmap_phase: phase3
---

# Skill-Knowledge-Graph-Rec

> **依据**：母婴跨境商品关系天然可枚举结构化（品牌 / 成分 / 适用月龄 / 安全属性），KGRec 用路径推理把「为什么推荐」变成一串可审计的业务关系，而非不可解释的向量距离。
> **桥梁**：05-推荐系统 ↔ CO-03 站内搜索与推荐
> **类型**：业务规则型（非论文萃取）
> **反直觉来源**：「路径越长越有洞察」是错的——③ 里 3 跳长路径的朴素打分（3.0）高于 2 跳真实路径（2.0），却被门禁判 UNSUPPORTED_PATH；且同月龄的商品也未必可替代。
> **③ 实测**：长路径 hops=3 / naive=3.0 → UNSUPPORTED_PATH（reason=NO_EVIDENCE）；2 跳有据路径 score=**1.3135** 被采纳；P-奶瓶A 与 P-奶瓶B 同为 6 月龄但过敏原不同 → **False**（ALLERGEN_MISMATCH_NO_SAFETY_EDGE），补一条 SAFETY_COMPAT 边即转 True；篡改解释后立刻触发 **EXPLANATION_MISMATCH**。EDGES=8 / WHITELIST=5 / DECAY=0.7。

## ① 算法原理

知识图谱增强推荐（KGRec）把商品属性、品牌、成分、适用月龄、安全属性等结构化关系组织成异构图，用路径推理挖掘商品间的深层语义连接，回答纯协同过滤答不出的「为什么推荐」。它的价值不在路径有多长，而在每一步都能落到一条可追溯的业务关系上——这正是母婴跨境最要命的地方：一条「同月龄奶瓶可以互相替代」的推理若忽略其中一款含过敏原，就是给过敏体质婴儿的推荐事故。

本卡把 KGRec 收敛成三个可执行判据。第一，**路径必须同时满足「关系类型白名单 + 有证据支持」**：只有 SAME_BRAND、SHARED_INGREDIENT、COMPLEMENTARY_USE、SUBSTITUTE_CANDIDATE、SAFETY_COMPAT 五类算推理边（WHITELIST=5），且每跳都要带证据；③ 构造了一条 3 跳长路径（P-奶瓶A→P-辅食碗→P-安抚奶嘴→P-奶瓶C，分别挂 SAME_BRAND 无据、purchase_sequence、ad_click_flow），朴素的「越长越有洞察」打分器给它 **3.0** 分、高于 2 跳真实路径的 **2.0** 分，但门禁直接判 **UNSUPPORTED_PATH（NO_EVIDENCE）**——长而无据不等于洞察。第二，**同月龄 ≠ 可替代**：A（6 月龄、不含过敏原）与 B（6 月龄、含过敏原）之间有带证据的 SUBSTITUTE_CANDIDATE 边，但因过敏原标记不同且缺 SAFETY_COMPAT 安全属性边，判 **False（ALLERGEN_MISMATCH_NO_SAFETY_EDGE）**；补上一条 SAFETY_COMPAT 边的瞬间才转为 True，证明决定因素是安全属性边而不是月龄。第三，**路径解释必须可复算**：推荐分定义为 Σ w_i·0.7^{i}（w_i 为每跳确定性权重、0.7 为跳距衰减 DECAY），解释里声明的分数必须与按该定义重算的结果逐位一致，否则判 **EXPLANATION_MISMATCH**。③ 实测：2 跳有据路径 score 声明 **1.3135**、重算 **1.3135**、verify=OK；把声明分改成 1.3235 后立即判 EXPLANATION_MISMATCH。三个判据共同把「可解释推荐」从口号变成能失败的测试。

## ② 母婴出海应用案例

**场景 A：过敏体质婴儿的奶瓶替代推荐。** 顾客在站内浏览 6 月龄奶瓶 A（不含过敏原，品牌 B1），推荐池里同月龄的奶瓶 B（品牌 B2）在协同过滤里高度相似，常规召回会直接把它摆在首位。接入 KGRec 门禁后，系统检查 A→B 的 SUBSTITUTE_CANDIDATE 边：因两者过敏原标记不同且图中没有 SAFETY_COMPAT 安全属性边，判 NOT_SUBSTITUTABLE，不再输出替代推荐；只有当某次第三方过敏原替代测试通过、补上 SAFETY_COMPAT 边后，该替代才被放行（③ 实测由 False 转 True）。数据要求：商品主数据含月龄与过敏原字段、每类关系带可追溯 evidence。产出：一条从商品 A 到候选的完整路径 + 每跳依据。

**场景 B：配套组合的「为什么推荐」解释。** 顾客已加购 6 月龄奶瓶 C，系统推荐安抚奶嘴。KGRec 给出的不是「相似度 0.87」，而是路径 P-奶瓶A→P-奶瓶C（SUBSTITUTE_CANDIDATE「同月龄奶瓶，口径一致」）→ P-安抚奶嘴（COMPLEMENTARY_USE「奶瓶与奶嘴配套使用」），并按 Σ w_i·0.7^{i} 复算出推荐分 1.3135；客服或顾客可沿这串关系逐条核对，解释与分数对不上即被判 EXPLANATION_MISMATCH。数据要求：组合关系带业务依据、权重可持久化。产出：可复算的解释卡，用于客服答疑与落地页「推荐理由」展示。

## ③ 代码模板

```python
"""③ 代码模板：知识图谱增强推荐（KGRec）——路径门禁与可复算解释。

业务规则型实现：只依赖标准库 + numpy。运行环境：仓库根 + PYTHONPATH=。
确定性：np.random.default_rng(42)，不使用 hash(str)，输出按名称排序。
"""
import numpy as np

# ---------- 1. 图谱构建（母婴跨境商品场景，确定性） ----------
rng = np.random.default_rng(42)

PRODUCTS = {
    "P-奶瓶A": {"month_age": 6, "allergen": False, "brand": "B1", "category": "feeding"},
    "P-奶瓶B": {"month_age": 6, "allergen": True, "brand": "B2", "category": "feeding"},
    "P-奶瓶C": {"month_age": 6, "allergen": False, "brand": "B3", "category": "feeding"},
    "P-安抚奶嘴": {"month_age": 6, "allergen": False, "brand": "B1", "category": "soothing"},
    "P-辅食碗": {"month_age": 8, "allergen": False, "brand": "B2", "category": "feeding"},
}

# 关系类型白名单：只有这些类型才被当作「有据」的推理边
RELATION_WHITELIST = {
    "SAME_BRAND",
    "SHARED_INGREDIENT",
    "COMPLEMENTARY_USE",
    "SUBSTITUTE_CANDIDATE",
    "SAFETY_COMPAT",
}

# 边：(src, dst, relation, evidence)；evidence 为 None 表示无据
EDGES = [
    ("P-奶瓶A", "P-奶瓶B", "SUBSTITUTE_CANDIDATE", "同月龄奶瓶，容量一致"),
    ("P-奶瓶A", "P-奶瓶C", "SUBSTITUTE_CANDIDATE", "同月龄奶瓶，口径一致"),
    ("P-奶瓶A", "P-安抚奶嘴", "COMPLEMENTARY_USE", "喂养+安抚同品牌搭配"),
    ("P-奶瓶C", "P-安抚奶嘴", "COMPLEMENTARY_USE", "奶瓶与奶嘴配套使用"),
    ("P-奶瓶A", "P-辅食碗", "SAME_BRAND", None),                 # 白名单但无据
    ("P-奶瓶B", "P-辅食碗", "page_view_cooccur", "同会话浏览"),    # 非白名单
    ("P-辅食碗", "P-安抚奶嘴", "purchase_sequence", "订单先后"),    # 非白名单
    ("P-安抚奶嘴", "P-奶瓶C", "ad_click_flow", "广告点击流"),       # 非白名单
]

# 每条边一个确定性权重（用于可复算的推荐分）
edge_weight = {(s, d, r): float(rng.uniform(0.5, 1.0)) for (s, d, r, _e) in EDGES}

DECAY = 0.7  # 跳距衰减：越靠后的跳权越轻


# ---------- 2. 门禁：关系类型白名单 + 有证据支持 ----------
def path_is_supported(path):
    """路径每跳都必须：① 关系在白名单；② 带证据。"""
    for (_s, _d, r, e) in path:
        if r not in RELATION_WHITELIST:
            return False, "NON_WHITELIST_RELATION"
        if not e:
            return False, "NO_EVIDENCE"
    return True, "OK"


def path_score(path):
    """可复算的推荐分：Σ w_i · DECAY^i。"""
    total = 0.0
    for i, (src, dst, r, _e) in enumerate(path):
        w = edge_weight.get((src, dst, r))
        if w is None:
            return None
        total += w * (DECAY ** i)
    return round(total, 4)


def naive_length_score(path):
    """朴素「越长越有洞察」打分器：只数跳数。"""
    return float(len(path))


def verdict(path):
    ok, reason = path_is_supported(path)
    if not ok:
        return "UNSUPPORTED_PATH", reason, None
    return "ACCEPTED", "OK", path_score(path)


def is_substitutable(a, b):
    """可替代判定：需 SUBSTITUTE_CANDIDATE 边有据；
    若两者过敏原标记不同，还须有 SAFETY_COMPAT 安全属性边背书。"""
    has_sub = any(s == a and d == b and r == "SUBSTITUTE_CANDIDATE" and e
                  for (s, d, r, e) in EDGES)
    if not has_sub:
        return False, "NO_SUBSTITUTE_EDGE"
    if PRODUCTS[a]["allergen"] != PRODUCTS[b]["allergen"]:
        has_safe = any(r == "SAFETY_COMPAT" and e and {s, d} == {a, b}
                       for (s, d, r, e) in EDGES)
        if not has_safe:
            return False, "ALLERGEN_MISMATCH_NO_SAFETY_EDGE"
    return True, "OK"


def explain(path):
    v, reason, sc = verdict(path)
    return {"verdict": v, "reason": reason, "score": sc, "path": path}


def verify_explanation(explanation):
    """按 ① 定义从解释路径重算分数，须与声明分逐位一致。"""
    path = explanation.get("path")
    declared = explanation.get("score")
    if explanation.get("verdict") != "ACCEPTED":
        recomputed = None
    else:
        recomputed = path_score(path)
    if recomputed != declared:
        return "EXPLANATION_MISMATCH"
    return "OK"


# ---------- 3. 断言（均可失败） ----------
# 长而无据的路径（3 跳）
long_path = [
    ("P-奶瓶A", "P-辅食碗", "SAME_BRAND", None),
    ("P-辅食碗", "P-安抚奶嘴", "purchase_sequence", "订单先后"),
    ("P-安抚奶嘴", "P-奶瓶C", "ad_click_flow", "广告点击流"),
]
# 短而有据的路径（2 跳）
short_path = [
    ("P-奶瓶A", "P-奶瓶C", "SUBSTITUTE_CANDIDATE", "同月龄奶瓶，口径一致"),
    ("P-奶瓶C", "P-安抚奶嘴", "COMPLEMENTARY_USE", "奶瓶与奶嘴配套使用"),
]

# 断言 1：朴素打分器认为长路径更好，但门禁判它 UNSUPPORTED_PATH
assert naive_length_score(long_path) > naive_length_score(short_path), \
    "朴素打分器应认为长路径分更高"
long_v, long_reason, long_sc = verdict(long_path)
assert long_v == "UNSUPPORTED_PATH" and long_sc is None, \
    f"长而无据的路径必须被拒，实得 {long_v}/{long_sc}"
short_v, short_reason, short_sc = verdict(short_path)
assert short_v == "ACCEPTED" and short_sc is not None, \
    f"短而有据的路径应被采纳，实得 {short_v}"

# 断言 2：同月龄 ≠ 可替代（过敏原差异缺安全属性边）
assert PRODUCTS["P-奶瓶A"]["month_age"] == PRODUCTS["P-奶瓶B"]["month_age"] == 6, \
    "构造前提：两款月龄相同"
sub_ab, reason_ab = is_substitutable("P-奶瓶A", "P-奶瓶B")
assert sub_ab is False and reason_ab == "ALLERGEN_MISMATCH_NO_SAFETY_EDGE", \
    f"同月龄但过敏原不同、无安全边时不得判可替代，实得 {sub_ab}/{reason_ab}"
# 补一条安全属性边后应转为可替代 → 证明决定因素是安全边而非月龄
EDGES.append(("P-奶瓶A", "P-奶瓶B", "SAFETY_COMPAT", "第三方过敏原替代测试通过"))
sub_ab2, reason_ab2 = is_substitutable("P-奶瓶A", "P-奶瓶B")
assert sub_ab2 is True and reason_ab2 == "OK", \
    f"补上安全属性边后应转为可替代，实得 {sub_ab2}/{reason_ab2}"
EDGES.pop()  # 还原图谱

# 断言 3：路径解释必须可复算出同一分数
good = explain(short_path)
assert verify_explanation(good) == "OK", "正常解释应可复算一致"
tampered = dict(good)
tampered["score"] = round((good["score"] or 0.0) + 0.01, 4)
assert verify_explanation(tampered) == "EXPLANATION_MISMATCH", \
    "被篡改的解释必须判 EXPLANATION_MISMATCH"

# ---------- 4. 汇总输出（排序，确定性） ----------
rows = []
rows.append(("LONG_PATH", f"hops={len(long_path)} naive={naive_length_score(long_path):.1f} "
             f"verdict={long_v} reason={long_reason} score={long_sc}"))
rows.append(("SHORT_PATH", f"hops={len(short_path)} naive={naive_length_score(short_path):.1f} "
             f"verdict={short_v} score={short_sc}"))
rows.append(("SUBSTITUTE A/B", f"month_age=6/6 allergen=False/True -> {sub_ab} ({reason_ab}); "
             f"with SAFETY_COMPAT -> {sub_ab2} ({reason_ab2})"))
rows.append(("EXPLAIN", f"declared={good['score']} recomputed={path_score(good['path'])} "
             f"verify={verify_explanation(good)}; tampered -> {verify_explanation(tampered)}"))
for name, detail in sorted(rows):
    print(f"[i] {name}: {detail}")

print(f"[i] EDGES={len(EDGES)} WHITELIST={len(RELATION_WHITELIST)} DECAY={DECAY}")
print("[✓] Skill-Knowledge-Graph-Rec 测试通过")
```

## ④ 技能关联

- 可组合：[[Skill-Bundle-Recommendation-Complementary]]、[[Skill-Causal-Deconfounded-Recommendation]]、[[Skill-Explainable-Recommendation]]、[[Skill-Feature-Engineering]]
- 延伸：[[Skill-KG-Augmented-Recommendation-CoLaKG]]、[[Skill-Graph-Attention-Network-Recommendation]]、[[Skill-Hierarchical-Product-KG-Construction]]

## ⑤ 商业价值评估

- **ROI 算式**：口径——单站点在售 SKU 2,000、「为什么推荐」人工答疑 12 次/日、每次 8 分钟、客服成本 60 元/小时。月答疑耗时 = 12 × 8 × 30 = 2,880 分钟 ≈ 48 小时/月；路径解释卡覆盖 60% 问答 → 省 48 × 60% = 28.8 小时/月；年化 ≈ 28.8 × 12 × 60 ≈ **20,736 元/年**。另计过敏原误替代的退货/投诉规避（单次事故按 200 元计、按 ③ 门禁每年拦下 30 次估 ≈ 6,000 元/年），合计约 **2.6 万元/年**。
- **口径**：以上均以「答疑工时 + 单次退货事故成本」折算，不含增量 GMV；③ 的判据是正确性门禁，不是效果证明。
- **未验证项**：① 60% 覆盖率、8 分钟/次、12 次/日均为估计值，未在真实客服工单上核验；② SAFETY_COMPAT 安全属性边在真实商品图谱中的可用覆盖率未知，缺边会把部分可替代判为不可替代（保守但有漏召）；③ ③ 中权重为 `default_rng(42)` 生成的构造权重，非线上学习权重，分数绝对值不可直接用于排序阈值。
- **实施难度**：⭐⭐⭐（需商品主数据补齐月龄/过敏原字段 + 关系 evidence 标注，图谱构建与门禁逻辑本身不复杂）
- **优先级**：⭐⭐⭐⭐（母婴品类安全合规敏感，「为什么推荐」可解释性同时服务客服、转化与合规，投入产出比高）
- **评估依据**：③ 三条可失败断言实测通过——长而无据路径被判 UNSUPPORTED_PATH、同月龄过敏原差异被判不可替代、篡改解释被判 EXPLANATION_MISMATCH；ROI 数字由上述算式与口径推得。
