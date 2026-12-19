---
title: Falsification-Gate-Refutation-Ensemble — 证伪门禁·反驳集成
doc_type: knowledge
module: 01-因果推断
topic: falsification-gate-refutation-ensemble
status: stable
created: 2026-12-17
updated: 2026-12-17
owner: self
source: arxiv:2605.01579
expert_seats:
  - AGT-005
  - AGT-007
  - AGT-029
  - AGT-030
roadmap_phase: phase4
---

# Skill Card: Falsification-Gate-Refutation-Ensemble — 证伪门禁·反驳集成

> **论文**：Minimum Specification Perturbation: Robustness as Distance-to-Falsification in Causal Inference (arXiv v2, 2026-09-29)
> **arXiv**：2605.01579 | **桥梁**：01-因果推断 ↔ 15-营销投放分析 ↔ 16-智能体工程 | **画布机制**：`C-038 经营实验与效果评估` | **席位**：`AGT-005`, `AGT-007`, `AGT-029`, `AGT-030`
> **反直觉来源**：结论"看起来稳"不等于"经得起证伪"。LaLonde 重分析里 12 个可采纳配置中 8 个仍支持负结论，但 baseline 距失去支持只差 1 个协变量决策（τ̂ 从 −$3,807 变 $879、CI 含 0 ⇒ MSPnull=1）；两个共享 baseline、E-value 同为 2.212/1.813 的声明景观，MSP pair 却是 (1,∞) 与 (∞,∞)——分散度和隐藏偏倚都看不出这条正交脆弱轴。
> **业务桥**：母婴出海的促销/广告/定价因果结论不是算完 uplift 就放量，而是先过一道证伪门禁——把 DoWhy 四类 refuter（扰动数据/处理/图）与 MSP（扰动"分析决策"这条正交轴）合成 FalsificationPacket，输出 gate verdict / witnesses / followup 三字段。既有 Sensitivity-Analysis-Causal / Rosenbaum 卡给的是敏感性数值，本卡给的是放行判定。

---

## ① 算法原理

**实证锚点**：Toy example（Table 1, §1）正效应声明、baseline=(basic, OLS) 的 CI=[100,600]；只把协变量改 full 即 CI=[−40,200] 含 0 ⇒ MSPnull=1，改 estimator+covariates 才 CI=[−300,−30] 全负 ⇒ MSPrev=2；取小者 MSPdir=1 就是"距证伪还差几个分析决策"。

MSP 固定数据，只在分析者预先声明的决策空间 S（estimator / covariates / form / trimming…）上按"与 baseline 不同的决策数"计单位代价，搜索最近的失效规格：CI 含 0（null contact，Nnull）或区间整体翻到对侧（reversal，Nrev），报告对 (MSPnull, MSPrev)，取方向性最小值 MSPdir=min。三个失效态互斥——有限 null 接触 / overshoot（MSPnull=∞ 但 reversal 有限）/ (∞,∞) 全域支持——只报 null 距离无法区分后两者，故必须成对报告。门禁规则：MSPdir ≥ 2 判"在距离二上稳健"（baseline 一步内没有配置让 L(s)≤0），Table 13 实测该规则 FPR=0.000、TPR(τ=1.5)=1.000。随后按轴类型路由最近见证：ordered→找首个失支持点，nested→拆最小失效组件，categorical→结构化对比。竞争假设这一步不是打分排序：refuter 面板给出的是"哪条轴失效"的清单，③ 代码把面板与 MSP 见证放进同一列表按示意严重度升序排，`hypothesis_rank` 首位（即数值最小、最不严重的一项）只作当前主假设线索；0.33/0.77/0.84/0.91 是示意的轴权重，不是论文量纲，跨轴不可比。

**红线（S-01）**：通过门禁 ≠ 决定正确。MSPdir≥2 只说明"声明空间内一步邻域没有失支持配置"，论文原话是 "a stringent robustness certificate, not a general classifier"（L2251）——它是稳健性证书，不是推断保证；τ=0.7 中等效应下该规则实测无功效。

实测锚点：LaLonde 重分析里两个共享 baseline、E-value 同为 2.212／1.813 的声明景观，MSP pair 却是 (1,∞) 与 (∞,∞)——分散度和隐藏偏倚都看不出 MSP 这条正交脆弱轴。

## ② 母婴出海应用案例

### 场景1：促销/优惠券增量结论的放量门禁

- **业务问题**：某段体乳优惠券 uplift 模型显示 ROI 为正，14 个规格里 11 个同号；但结论能否扛住"换协变量集 / 换 estimator"这两个分析决策？
- **预期产出**：FalsificationPacket 三字段——`gate_verdict`（MSPdir≥2 才放行预算放大）、`witnesses`（MSP pair、最近见证落在哪条轴，如 covariate 集、失效的 refuter 名录）、`followup`（反例、替代解释、边界条件、处置记录四键；反例与处置记录在模板里是 LLM/人工插槽）。
- **三轨验证**：成本是规格网格复用既有 fit、无新模型；合规上把"依据"落盘可审计（对齐附录 Broader impacts（未编号节）与 §3 的预先声明要求）；风险是声明空间被人为写窄刷高 MSP（论文附录 Broader impacts（未编号节）负用），须把 declaration 一起归档。

### 场景2：广告归因 ROAS 结论的反驳集成

- **业务问题**：跨渠道归因给出"Google Ads→PDP 增量贡献"的正结论，需与 placebo treatment / random common cause / data subset / unobserved confounder 四类 refuter 一起过门禁，再决定调价。
- **预期产出**：MSP（分析决策轴）与 DoWhy refuter（数据/处理/图轴）双向背离检测（对齐 Table 3、Table 10 正交性），输出"哪条轴失效"的面板清单（面板内不做跨轴可比的失效距离），作为 AGT 席位自动执行 ROI 决策的资格门。
- **三轨验证**：成本是 refuter 与规格枚举可并行、Apple M2 无 GPU、core runner <1 小时；合规上区分诊断量与推断（pointwise 读数是诊断非推断）；风险是 MSPdir≥2 规则对 τ=0.7 中等效应无功效，弱效应需降级人工复核。

## ③ 代码模板

```python
# MSP 证伪门禁 — 仅标准库、确定性。锚定 arXiv:2605.01579 Table 1 玩具例（d=+1 正效应声明）。
INF = float("inf")
BASE = ("basic", "OLS")                     # 声明的 baseline 规格（covariates, estimator）
D = +1                                       # 声明方向 +1=正效应
# (covariates, estimator, CI_low, CI_high) —— Table 1 假设 CI
SPECS = [
    ("basic", "OLS", 100, 600),     # baseline，支持
    ("full",  "OLS", -40, 200),     # 仅改协变量 -> 含 0
    ("basic", "IPW", 80, 500),      # 仅改 estimator -> 支持
    ("full",  "IPW", -300, -30),    # 两者都改 -> 翻负
]
AXIS = {"covariates": 0, "estimator": 1}    # 声明轴 -> 规格位

def is_base(s):                              # SPECS 元素是四元组，baseline 按 (covariates, estimator) 前缀匹配
    return s[:2] == BASE

def cost(s):                                 # 单位代价 = 与 baseline 不同的决策数
    return sum(1 for k in AXIS.values() if s[k] != BASE[k])

def state(lo, hi, d=D):                      # 三态互斥：CI 含 0 = null；同号且在声明对侧 = rev；其余 = support
    if lo <= 0 <= hi: return "null"          # support 判据按方向：d=+1 需 lo>0，d=-1 需 hi<0
    if d > 0: return "support" if lo > 0 else "rev"
    return "rev" if lo > 0 else "support"    # d=-1 且整段翻正 -> 反向失效

def msp_pair(specs=SPECS):
    dn = dc = INF; wn = wc = None
    for s in specs:
        lab = state(s[2], s[3])
        if is_base(s):
            if lab != "support":
                return 0, 0, 0, BASE, BASE    # 不支持的 baseline：MSPdir=0（式 1 设计）
            continue
        c = cost(s)
        if lab == "null" and c < dn: dn, wn = c, s[:2]      # witness = 改动的决策元组
        if lab == "rev"  and c < dc: dc, wc = c, s[:2]
    return dn, dc, min(dn, dc), wn, wc

def refuter_ensemble():                       # DoWhy 风格四类 refuter（扰动数据/处理/图），独立于 MSP 轴
    # 每项返回 (名称, 是否通过, 严重度)；0.33/0.77/0.84/0.91 是示意的轴权重，不是论文量纲，跨轴不可比。
    return [("placebo_treatment", True, 0.91), ("random_common_cause", True, 0.84),
            ("data_subset", False, 0.33), ("unobserved_confounder", True, 0.77)]

msp_null, msp_rev, msp_dir, w_null, w_rev = msp_pair()
robust = msp_dir >= 2                          # 门禁规则 Table 13：distance-two 稳健判据
changed_axes = [a for a, k in AXIS.items() if w_null[k] != BASE[k]] if w_null else []
# 竞争假设面板 = refuter 清单 + MSP 见证，按示意严重度升序排；首位是最不严重的一项，只作当前主假设线索。
hypothesis_rank = sorted(refuter_ensemble() + [("msp_spec_axis", not robust, 1 / msp_dir if msp_dir < INF else INF)],
              key=lambda r: r[2])
# followup = LLM 反例生成插槽：模板不接 LLM，反例/处置记录留占位，替代解释/边界条件由论文机制推导。
followup = {"反例": "占位：由 LLM/人工按论文 §5 structured follow-up 生成与声明冲突的反例",
            "替代解释": [r[0] for r in hypothesis_rank],
            "边界条件": f"声明轴 {list(AXIS)}；MSPdir≥2 只覆盖 baseline 一步邻域，不是推断保证",
            "处置记录": "占位：登记 verdict 后的放量/降级动作与责任人，连 declaration 一起归档"}
packet = {"gate_verdict": "reject" if not robust else "pass",
          "witnesses": {"msp_pair": (msp_null, msp_rev), "msp_dir": msp_dir, "nearest_null": w_null,
                        "nearest_rev": w_rev, "load_bearing_axes": changed_axes,
                        "refuter_failed": [r[0] for r in refuter_ensemble() if not r[1]]},
          "followup": followup}

assert (msp_null, msp_rev, msp_dir) == (1, 2, 1), "MSP pair 应复现 Table 1 (1,2,1)"
assert robust is False and packet["gate_verdict"] == "reject", "MSPdir=1 不应通过 distance-two 门禁"
assert changed_axes == ["covariates"] and packet["witnesses"]["nearest_null"] == ("full", "OLS"), "最近见证应锁定协变量轴"
assert (state(-100, 600, -1), state(-600, -100, -1), state(30, 300, -1)) == ("null", "support", "rev"), "d=-1 三态应镜像 d=+1"
assert msp_pair([("basic", "OLS", -40, 200)])[:3] == (0, 0, 0), "baseline 自身失支持时 MSPdir 应为 0"
assert set(packet) == {"gate_verdict", "witnesses", "followup"} and len(followup) == 4, "Packet 应是 gate/witnesses/followup 三字段"
print("msp_pair=", (msp_null, msp_rev), "msp_dir=", msp_dir, "gate=", packet["gate_verdict"])
print("witness=", packet["witnesses"]["nearest_null"], "load_bearing=", changed_axes,
      "failed_refuters=", packet["witnesses"]["refuter_failed"], "top_hypothesis=", hypothesis_rank[0][0])
print("[✓] 证伪门禁·反驳集成测试通过")
```

## ④ 技能关联

- **不同扰动轴/正交**：[[Skill-Sensitivity-Analysis-Causal]]：隐藏偏倚敏感性给数值（E-value/Γ），MSP 扰动"分析决策"且可双向背离（Table 10 同 E-value、MSP 不同）。
- **数值→判定互补**：[[Skill-Sensitivity-Analysis-Rosenbaum]]：Rosenbaum 匹配敏感性阈值，本卡把阈值换成可判定的 MSPdir≥2 门禁并落盘 FalsificationPacket。
- **可组合上游**：[[Skill-Uplift-Modeling]]：促销/优惠券 uplift 结论先经本卡证伪门禁再放量。
- **不确定性配套**：[[Skill-Conformal-ROI-Prediction]]：共形给区间可信度，MSP 给"距失效几步"，两者共同支撑 ROI 决策资格。

## ⑤ 商业价值评估

- **ROI 预估（业务假设，非生产事实）**：一次误放量或误调价的超额损失按 10–25 万元量级估算；门禁复用既有规格网格、无新模型拟合、Apple M2 无 GPU 即 <1 小时，主要成本在把分析决策空间预先声明并落盘。以"20 次争议因果决策 × 拦截 1–2 次一步脆弱结论"为口径，示例年化避免误判损失约 20–40 万元（N／阈值／单次损失均为业务假设）。
- **实施难度**：⭐⭐⭐☆☆；核心逻辑短，难点在声明空间的诚实构造与审计落盘（防附录 Broader impacts（未编号节）记录的负用刷高 MSP），非算法本身。
- **优先级**：⭐⭐⭐⭐⭐；凡把因果结论直接接到预算、定价、放量等自动执行的 AGT 席位（005/007/029/030）优先，先过门禁再授权。
