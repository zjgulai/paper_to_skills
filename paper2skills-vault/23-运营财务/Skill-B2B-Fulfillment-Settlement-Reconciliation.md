---
title: B2B Fulfillment Settlement Reconciliation — B2B 履约结算对账：订单→发货→行项目匹配→核销
doc_type: knowledge
module: 23-运营财务
topic: b2b-fulfillment-settlement-reconciliation
status: stable
created: 2026-12-18
updated: 2026-12-18
owner: self
source: arxiv:2001.00288
roadmap_phase: phase4
expert_seats:
  - AGT-025
  - AGT-040
---

# Skill Card: B2B Fulfillment Settlement Reconciliation — B2B 履约结算对账

> **论文**：Online Similarity Learning with Feedback for Invoice Line Item Matching (IBM Research AI + ELTE, arXiv 2020-01-02 / v2 2020-02-14)
> **arXiv**：2001.00288 | **桥梁**: 23-运营财务 ↔ 04-供应链 ↔ 19-风控反欺诈 | **画布机制**: `C-036 经营经济性评估 / 结算对账` | **席位**: `AGT-025`(联商), `AGT-040`(清账)
> **反直觉来源**：发票行匹配不是字符串匹配问题——论文 Table 4 里 character-level Siamese 在 invoice 数据集 precision 只有 0.13，远低于朴素 cosine 0.73；而两条业务员改选反馈的在线排序学习（SLFR 0.77）就能压过所有离线基线。缺的是相对偏好标注，不是模型容量。
> **业务桥**：母婴 B2B 批发/分销月结时发票行写法（`24MM` vs `24M M`、整箱 vs 分 SKU）与订单发货行对不上，人工逐行核对既贵又把应收变成「按开票全额入账」，真实差异无人认领。

## ① 算法原理

### 核心思想

实证锚点：真实 invoice 数据集（train 370 / test 184 / 3649 特征）上 SLFR 平均 precision 0.77，高于 cosine 0.73、Li 0.65、DKPro 0.52，Siamese 只有 0.13；词面差异更大的 Flipkart 目录上 0.86 对 cosine 0.28（Table 4）。编码同样反直觉：tf-idf 字符 n-gram 0.77 优于 Infersent 与 USE 句向量各 0.62（Table 3），通用句向量把 OCR 噪声与 OOV 抹平了。流程：词法归一化（`739mL ≡ 0.739L`）→ 模糊召回 top-K 交给业务员 → 把接受/改选转成在线相似度学习，precision 随反馈样本累积上升（20 次随机置换的 online average）。

### 数学直觉

相似度取双线性 `f_W(s_i,s_j)=s_iᵀ W s_j`，特征为字符 n-gram；反馈只提供偏序，所以损失是间隔违例 `ℓ=max(0, score(s,s_i)−score(s,s_j)+1)`，被动-攻击回写 `W ← W + τU`，`τ=min(C, ℓ/‖U‖²)`：排对不动权重，排错按违例幅度回写并被 C 截断。绝对 match/no-match 走分类相似度（SLFC）。核销判定不采信概率分：命中行归并后仍须过数量与金额硬门。

### 关键假设与迁移

- 一发票行对多 PO 行的层级失配（论文 Table 5「Edible oil 5 lt」对三种油）靠类目父子补救（§5 Algorithm 2），相似度学不出来。
- 业务员的改选动作必须被 ERP/对账台记录；论文场景是 P2P 采购付款，不含跨境汇率与平台费，本卡业务数值为自建口径。

## ② 母婴出海应用案例

### 场景1：分销客户月度 EDB 发票行匹配与核销

- **业务问题**：美国分销商 EDB 发票行写 `FLANGE 24M M`，我方发货行是 `BREASTPUMP FLANGE 24MM`，人工按 Excel 逐行核对；实际错发的 21mm 因词面近似被判成匹配，多付且应收虚高。
- **预期产出**：发票行核销后才进应收账龄，输出三态差异队列 AUTO_MATCHED / TOLERANCE_REVIEW / VETO_HOLD 与原因位（词面、数量、金额），催收与坏账只针对未核销差异，B2B 应收不再按开票全额虚高入账。
- **三轨验证**：成本是每轮 2 条反馈的回写而非重训；合规上差异台账逐条可复核；风险是低置信匹配仍越权自动核销，故 VETO_HOLD 强制 L4 财务放行。

### 场景2：整箱开票与分 SKU 发货的类目归并

- **业务问题**：客户按 `FORMULA MIX 2400G` 一行开票，我方发货是 1 段 800G + 2 段 1600G 两行，按行直对会判短装、扣错应收并触发客户争议。
- **预期产出**：父类目归并子行后再过数量/金额双硬门，给出归并证据链与残余差异，可直接复用到拒付抗辩包。
- **三轨验证**：成本是类目父子表维护；合规上避免 1 段/2 段被错并；风险是父行吸收全部子行金额，故 sibling 类目不相容须硬断言阻断。

## ③ 代码模板

```python
"""B2B 履约结算对账：反馈驱动行项目匹配 + 类目归并 + 金额硬门（机制 arXiv:2001.00288 §3/§5）"""
import re

UNITS = {"ML": 0.001, "L": 1.0, "MG": 0.001, "G": 1.0}
HEADS = {"FLANGE", "FORMULA", "FORMULA1", "FORMULA2", "WIPES", "BOTTLE"}
PARENTS = {"FORMULA": {"FORMULA1", "FORMULA2"}}          # 父类目覆盖子 SKU（论文 Table 5 层级失配补救）
def norm(text):
    """词法归一化：去标点但保留小数点 + 大写 + 体积/质量换算，739mL ≡ 0.739L"""
    out = []
    for tok in re.sub(r"[,;()/]", " ", text).upper().split():
        m = re.fullmatch(r"(\d+(?:\.\d+)?)(ML|MG|L|G)", tok)
        out.append(f"{float(m.group(1)) * UNITS[m.group(2)]:g}{m.group(2)[-1]}" if m else tok)
    return " ".join(out)
def grams(text):
    s = norm(text)                                       # 字符 n-gram，论文用 n=2..5 的 tf-idf
    return {s[i:i + k] for k in (2, 3, 4) for i in range(len(s) - k + 1)}
def compatible(inv, po):
    hi = {t for t in norm(inv).split() if t in HEADS}
    hp = {t for t in norm(po).split() if t in HEADS}
    if not hi or not hp or hi & hp:
        return True
    return any((p in hi and kids & hp) or (p in hp and kids & hi) for p, kids in PARENTS.items())
def sim(inv, po, w):
    if not compatible(inv, po):
        return 0.0                                       # 词头冲突直接 0 分（论文 noun-phrase 门）
    return round(sum(w.get(g, 1.0) for g in sorted(grams(inv) & grams(po))), 4)
def feedback(inv, better, worse, w, C=0.3):
    """SLFR 排序反馈：仅当 better 未严格高于 worse 时做 PA 更新（对角近似论文的矩阵 W）"""
    loss = sim(inv, worse, w) - sim(inv, better, w) + 1.0
    if loss <= 0.0:
        return 0.0                                       # 已排对：passive 分支不写权重
    xb, xw = grams(better) & grams(inv), grams(worse) & grams(inv)
    u = {g: 1.0 for g in xb - xw}; u.update({g: -1.0 for g in xw - xb})
    if not u:
        return 0.0                                       # 词面不可分 → 交给金额硬门
    tau = min(C, loss / len(u))                          # τ = min(C, ℓ/‖U‖²)
    for g, d in u.items(): w[g] = round(w.get(g, 1.0) + tau * d, 6)
    return tau
def settle(inv_line, po_lines, w, tol_pct=0.01, tol_abs=15.0):
    """inv_line=(文本, 数量, 金额)；命中 PO 先按类目归并，再过数量/金额双硬门"""
    hit = [p for p in po_lines if sim(inv_line[0], p[0], w) > 0.0]
    if not hit:
        return ("UNMATCHED", 0.0)
    qty, exp = sum(p[1] for p in hit), round(sum(p[1] * p[2] for p in hit), 2)
    if inv_line[1] > qty:
        return ("VETO_HOLD", round(inv_line[1] - qty, 2))
    diff = round(inv_line[2] - exp, 2)
    if abs(diff) > tol_abs and abs(diff) > tol_pct * max(exp, 1e-9):
        return ("VETO_HOLD", diff)                       # 超额开票：不进自动核销
    return ("AUTO_MATCHED" if abs(diff) < 0.01 else "TOLERANCE_REVIEW", diff)
INV = "ELE BREASTPUMP FLANGE 24MM SILICONE"
RIGHT = "FLANGE 24M M ELE BREAST PUMP SILICONE"          # 供应商写法不同，同款 24mm
WRONG = "ELE BREASTPUMP FLANGE 21MM SILICONE"            # 只差一个强度位，实际错发 21mm
assert norm("TRES 739mL, CD KER") == norm("TRES 0.739L CD KER") == "TRES 0.739L CD KER"
assert sim("TRES 739mL CD KER Smooth", "TRES 0.739L CD KER Smth", {}) == 58.0   # 论文 §1 词面失配例：n-gram 仍可召回
assert compatible("BABY WIPES 80CT", "BABY BOTTLE 240ML") is False and sim("BABY WIPES 80CT", "BABY BOTTLE 240ML", {}) == 0.0
assert compatible("FORMULA1 800G", "FORMULA2 800G") is False            # 1 段/2 段不得并成一行
top = lambda cs, w: sorted(cs, key=lambda c: (-sim(INV, c, w), c))[0]
w = {}
assert top([RIGHT, WRONG], w) == WRONG                   # 零反馈：模糊基线把错发行排在前
assert feedback(INV, RIGHT, WRONG, dict(w)) == 0.3       # 首轮回写步长被上限 C 截断
for _ in range(2): feedback(INV, RIGHT, WRONG, w)
assert top([RIGHT, WRONG], w) == RIGHT                   # 两条人工反馈后排序翻转
before = dict(w); assert feedback(INV, INV, WRONG, w) == 0.0 and w == before   # 已排对不再动权重
assert feedback("FLANGE 24MM", "FLANGE 24MM SILICONE", "FLANGE 24MM BLUE", {}) == 0.0
POOL = [("FORMULA1 800G TIN", 800, 5.0), ("FORMULA2 1600G TIN", 1600, 3.0)]
assert settle(("FORMULA MIX 2400G", 2400, 8800.0), POOL, w) == ("AUTO_MATCHED", 0.0)
assert settle(("FORMULA MIX 2400G", 2400, 8800.0), POOL[:1], w) == ("VETO_HOLD", 1600)
assert settle(("FORMULA MIX 2400G", 2400, 8812.0), POOL, w) == ("TOLERANCE_REVIEW", 12.0) and settle(("FORMULA MIX 2400G", 2400, 8850.0), POOL, w) == ("TOLERANCE_REVIEW", 50.0)   # 12 走绝对容差、50 走 1% 相对容差
assert settle(("FORMULA MIX 2400G", 2400, 9400.0), POOL, w) == ("VETO_HOLD", 600.0)
assert settle(("BABY WIPES 80CT", 80, 320.0), POOL, w) == ("UNMATCHED", 0.0)
print(f"fuzzy_first=WRONG learned_first=RIGHT rounds=2 tau=0.3 simR={sim(INV, RIGHT, w)} simW={sim(INV, WRONG, w)}")
print("[✓] B2B履约结算对账模板测试通过")
```

## ④ 技能关联

- **前置/可组合**：[[Skill-Three-Way-Invoice-Settlement-Matching]] 给 PO/GRN/发票三单骨架与硬容差否决，本卡补上行项目语义匹配与反馈学习，把「对不上」拆成词面/数量/金额三类原因位；[[Skill-Vendor-Duplicate-Invoice-Anomaly-Guard]] 在匹配前拦重复发票行，否则同一发货行会被核销两次。
- **延伸技能**：[[Skill-Accounts-Receivable-Intelligence]]、[[Skill-B2B-Dunning-Sequence-Escalation-Cadence]] 用核销结果定应收账龄基数、以未清差异驱动催收节奏（催收有卡、履约对账无卡即本卡补位）；[[Skill-Chargeback-Dispute-Evidence-Scoring]]、[[Skill-Financial-Evidence-Graph-Reconciliation-Trace]] 承接三态判定与归并证据。

## ⑤ 商业价值评估

- **ROI 预估（业务假设，非生产事实）**：B2B/分销月结按 5k–50k 发票行/月估，人工逐行核对 0.5–1 分钟/行 → 40–80 人时/月；反馈驱动匹配 + 硬门自动化后预计回收 60–80% 核对工时，并挽回 0.3–1.0% 回款额中因错并/漏对造成的应收失真与超付（均为业务假设量级，非论文指标外推）。
- **实施难度**：⭐⭐⭐⭐☆；算法只是在线权重回写，成本在发票/发货行结构化落库、类目父子表与改选动作埋点。
- **优先级**：⭐⭐⭐⭐☆；B2B 应收占比高、月结客户多的品牌优先，纯平台结算先走 [[Skill-Settlement-Reconciliation-Rule-Sink-Audit]]。
