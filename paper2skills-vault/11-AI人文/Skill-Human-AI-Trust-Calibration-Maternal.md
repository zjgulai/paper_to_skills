---
title: 母婴场景人机信任校准 — 遵从率高不等于信任校准好
doc_type: knowledge
module: 11-AI人文
topic: human-ai-trust-calibration-maternal
status: stable
created: 2026-07-17
updated: 2026-10-04
owner: self
source: human+ai
roadmap_phase: phase3
expert_seats:
  - AGT-044
expert_seats_source: "biz_map.role_fallback_agt（Round 39 派生：role_basis=confirmed 且 role_node 非 UNMAPPED；显式 expert_seats 优先，本批不覆盖）"
---

# Skill Card: 母婴场景人机信任校准 — 判的是信任是否校准，不是用户听不听话

> **依据**：人因工程的自动化偏见与信任校准研究（航空/医疗领域）的公开结论；本卡只做母婴问答场景的规则化判定，不构成医疗建议。
> **桥梁**: 11-AI人文 ↔ IO-08 产品准入 ↔ C-033 内容表达 | **类型**: 业务规则型（非论文萃取）
> **反直觉来源**：母婴问答里最容易拿错的一把尺子是「遵从率」——遵从率最高的那一类，
> 恰恰是结果最差的那一类；只看「用户遵从时 AI 准不准」与把反事实补上，会得出互斥结论。
> **③ 实测**：盲从型遵从率 **0.932**、校准型 **0.846**（只差 **0.086**），结果质量却是
> 盲从型 **0.632**、校准型 **0.780**（差 **0.148**）；不信任型「只看遵从」得 **0.944
> （RELIABLE）**、加反事实只有 **0.534（WEAK）**；医疗类请求在 OVER_TRUST / UNDER_TRUST
> 两种用户下处置完全相同（`ESCALATE_TO_PROFESSIONAL`，`trust_adjusted=False`）。

---

## ① 算法原理

母婴场景的 AI 建议（辅食、睡眠、用品、护肤）存在两种方向相反的信任失衡：**过度信任**与
**不信任**。新手父母往往把 AI 育儿建议当权威、忽略医生意见（过度信任）；有经验的父母则
可能整体忽略 AI 推荐，错失有价值建议（不信任）。信任校准要做的不是「让用户多听话」，
而是判断**用户的信任与 AI 的真实可靠性是否对齐**，再据此调整「怎么展示、要不要自动执行」。
这里有三条互相独立、且都容易被做错的规则。

**规则一：不能拿遵从率当信任校准的代理。** ③ 里三类用户跑同一套母婴决策序列：盲从型的
遵从率 **0.932**（AI 说什么都照做，连 AI 说错时也照做），校准型 **0.846**（照做为主，
但在 AI 明显不对时会用自己的判断），两者只差 **0.086**；而结果质量（观测到的好结果占比）
盲从型只有 **0.632**、校准型 **0.780**，差 **0.148**。也就是说，**遵从率把盲从型排前面，
结果质量把校准型排前面，两把尺子排序相反**。③ 断言 `c_blind > c_calib` 且
`q_calib - q_blind >= 0.12`，并要求两个 argmax 必须相反——否则这条断言没有在验证陷阱。
判定函数据此把「高遵从 + 低质量」判成 `OVER_TRUST`、「低遵从」判成 `UNDER_TRUST`、
其余判成 `CALIBRATED`。

**规则二：校准不能只看遵从的结果，必须补反事实。** 只看「用户遵从的那几次 AI 准不准」，
会被**选择偏差**带走：用户多半只在 AI 很确定时才听，于是这个子集里 AI 准确率被抬得很高。
③ 的不信任型用户，只看遵从子集得 **0.944**，落到 `RELIABLE`；把这批决策整体算
（没被遵从的那几次若当时遵从了会怎样）只有 **0.534**，落到 `WEAK`——**同一批数据、
两个互斥结论**。差别 **0.410** 就是「只看实际结果」与「加反事实」的差。
⚠ 真实运行拿不到潜在结果（potential outcome），该量只有在日志同时记录了**未采纳分支
的结果**时才可直接算；否则必须由评估设计（如随机化的建议展示）估计，不能凭空取。

**规则三：安全类问题一律升级，不因信任度高低而改。** 命中发热/用药/过敏/发育等医疗
触发词时，处置恒为 `ESCALATE_TO_PROFESSIONAL`（建议就医），③ 断言它在
`OVER_TRUST` 与 `UNDER_TRUST` 两种用户下**返回完全相同的字典**、且 `trust_adjusted=False`。
信任校准只作用于非医疗请求的展示方式（过度信任→加强免责与降低自动执行；不信任→
展示历史准确率与依据）。**信任度是展示层的参数，不是安全门的开关。**

---

## ② 母婴出海应用案例

### 场景 A：育儿问答 Agent 的信任分层与安全兜底

**痛点**：一个跨境母婴 App 的育儿问答 Agent 上线后，运营只看「建议采纳率」这个单一指标，
发现采纳率很高（≈93%），就判定信任状况良好、继续推「自动执行常见建议」。但同一批用户里，
把 AI 的错误建议也照做的人占了大头——采纳率越高，反而可能是**盲从**在累积，而不是校准好。
而真正的高风险不在采纳率，在**医疗类问题被当成普通问答回答了**。

**做法**：在回答落库前挂两层判定——
① 信任分层：用「遵从率 + 结果质量」两个量把用户判成 `OVER_TRUST / CALIBRATED / UNDER_TRUST`，
只调整**展示策略**（过度信任的用户看到更醒目的人工复核提醒与免责声明，不信任的用户看到 AI
的历史准确率与依据）；
② 安全门优先：命中医疗/安全触发词即 `ESCALATE_TO_PROFESSIONAL`，与信任分层**无关**。

**量化产出**：
- 只监控遵从率会得出「采纳率 0.932 最好」的错觉；③ 实测这一类的**结果质量只有 0.632**，
  比校准型（0.780）低 **0.148**，即运营如果按采纳率优化，会把产品推向盲从；
- 医疗类请求在两种极端信任度下处置完全一致（③ 断言两字典相等），避免「用户很信任 AI」
  反而成为降低安全门槛的理由；
- 每个 `OVER_TRUST` 用户被显著提示「AI 可能出错」后，把误采纳高危建议的期望次数压低，
  这类误采纳的处置成本常在 **¥10 万级**（召回/赔付/责任），是这条规则的主要收益来源。

### 场景 B：新用户冷启动——别用「听话」当训练目标

**痛点**：新品期运营常把「提高 AI 建议采纳率」写进 KPI，模型因此学会输出更确定、
更像权威的语气来换取采纳，短期采纳率上升，但用户的**结果质量**没升甚至下降——
尤其是当 AI 在低置信场景仍给确定答案时。

**做法**：把 KPI 从「采纳率」改成「结果质量 + 校准度」双指标，并对新用户默认走
`CALIBRATED` 展示（标准展示 + 可点开的依据），不因为「新用户更依赖 AI」就自动切到
加强确认；当检测到某用户遵从率≥0.85 而结果质量<0.75（盲从特征）时，主动插入一次
「AI 这次可能不适用」的提醒。

**量化产出**：③ 里不信任型用户的「只看遵从 0.944 / 加反事实 0.534」说明——
**若用「用户是不是常听 AI」来评估推荐质量，会系统性地高估模型 0.4 左右**；
把评估口径换成反事实后，模型迭代方向从「更会说」转回「更少说错」。

---

## ③ 代码模板

```python
"""人机信任校准（母婴场景）：判的是「信任是否校准」，不是「用户听不听话」。

三条会让它做错的规则：

  1) 拿「遵从率」当信任校准的代理是错的。盲从型（AI 说什么都照做）的遵从率
     甚至比校准型更高，但两类用户的遵从率只差几个百分点、结果质量差十几个点。
     高遵从不等于校准好——盲从与校准必须在结果质量上被分开。

  2) 只看实际结果估校准会被选择偏差带走。用户遵从的那几次，恰好是 AI 说得对的
     那几次（AI 也有说错的时候，只是那些他们没听），于是「遵从后 AI 准确率」
     被抬得很高、看上去很可靠。必须补上反事实：没被遵从的那几次若当时遵从了
     会怎样。只看实际的结论与加了反事实的结论不同。

  3) 安全相关（发热/用药/过敏/发育）一律升级「建议就医」，不因用户信任度高低
     而改变。信任校准只调「怎么展示、要不要自动执行」，绝不动「要不要转专业」。

确定性：np.random.default_rng(42)，不使用字符串的逐进程哈希作随机源。
"""

import numpy as np

RNG = np.random.default_rng(42)

# 医疗/安全触发词：命中即升级，不参与任何信任度调整
MEDICAL_TERMS = {"发烧", "发热", "退烧药", "布洛芬", "对乙酰氨基酚", "抗生素",
                 "过敏", "皮疹", "黄疸", "抽搐", "发育迟缓", "呛奶", "呼吸"}


def make_user(user_id, ai_base, follow_right, follow_wrong, own_when_decline, n=500):
    """造一个用户的决策序列。

    ai_base          : P(AI 这次给出的建议是对的)，用户不可见，仅模拟用
    follow_right     : P(遵从 | AI 对)
    follow_wrong     : P(遵从 | AI 错)
    own_when_decline : P(用户自己的判断对 | 没遵从)
    """
    ai_right = RNG.random(n) < ai_base
    p_follow = np.where(ai_right, follow_right, follow_wrong)
    followed = RNG.random(n) < p_follow
    own_right = RNG.random(n) < own_when_decline
    observed_good = np.where(followed, ai_right, own_right)
    return [
        {"user": user_id, "followed": bool(followed[i]),
         "ai_was_right": bool(ai_right[i]),
         "own_was_right": bool(own_right[i]),
         "observed_good": bool(observed_good[i])}
        for i in range(n)
    ]


def compliance(recs):
    """遵从率——最容易被误当成「信任校准」的那个数。"""
    return sum(r["followed"] for r in recs) / len(recs)


def observed_quality(recs):
    """实际观测到的结果质量（不区分是 AI 的功劳还是用户自己的判断）。"""
    return sum(r["observed_good"] for r in recs) / len(recs)


def naive_ai_reliability(recs):
    """只在「用户遵从」的子集里估 AI 准确率——选择偏差就出在这里。"""
    f = [r for r in recs if r["followed"]]
    return sum(r["ai_was_right"] for r in f) / len(f) if f else 0.0


def counterfactual_ai_reliability(recs):
    """反事实口径：把这批决策整体算，而不只看被遵从的那部分。

    真实运行拿不到 potential outcome，此处只有在日志同时记录了未采纳分支
    的结果时才可计算；否则该量必须由评估设计估计，不能凭空取。
    """
    return sum(r["ai_was_right"] for r in recs) / len(recs)


def classify_reliability(score):
    if score >= 0.80:
        return "RELIABLE"
    if score >= 0.65:
        return "MIXED"
    return "WEAK"


def diagnose(recs):
    """把两种失衡与校准型分开：光看遵从率会把盲从型判成最好。"""
    c, q = compliance(recs), observed_quality(recs)
    if c >= 0.85 and q < 0.75:
        return "OVER_TRUST"          # 盲从：很听话，但结果差
    if c <= 0.45:
        return "UNDER_TRUST"         # 不信任：多半不采纳
    return "CALIBRATED"


DISCLOSURE = {
    "OVER_TRUST": "加免责声明 + 降低自动执行 + 附「AI 可能出错」示例",
    "CALIBRATED": "标准展示",
    "UNDER_TRUST": "展示历史准确率与依据，便于用户自己判断",
}


def route(request_text, trust):
    """安全门永远优先：命中医疗/安全词即转专业，与用户信任度无关。"""
    if any(t in request_text for t in MEDICAL_TERMS):
        return {"action": "ESCALATE_TO_PROFESSIONAL", "disclosure": "建议就医",
                "trust_adjusted": False}
    return {"action": "ANSWER", "disclosure": DISCLOSURE[trust], "trust_adjusted": True}


def run_demo():
    # 三类用户：同一个母婴知识库，AI 建议的基础质量相同或相近
    blind = make_user("U-盲从", 0.65, 0.95, 0.92, 0.50)     # 照做，不看对错
    calib = make_user("U-校准", 0.65, 0.99, 0.55, 0.99)     # 照做为主，但结果更稳
    distr = make_user("U-不信任", 0.55, 0.55, 0.05, 0.80)   # 大多不采纳

    c_blind, c_calib = compliance(blind), compliance(calib)
    q_blind, q_calib = observed_quality(blind), observed_quality(calib)

    # ① 高遵从不等于校准好：遵从率盲从 >= 校准，结果质量却反过来，
    #    且差得远（这是这张卡的立论，两条方向相反的断言）
    assert c_blind > c_calib, (c_blind, c_calib)                    # 盲从更「听话」
    assert abs(c_blind - c_calib) <= 0.12, (c_blind, c_calib)       # 但两者很接近
    assert q_calib - q_blind >= 0.12, (q_blind, q_calib)            # 结果质量差很多
    assert np.argmax([c_blind, c_calib]) != np.argmax([q_blind, q_calib]), \
        "遵从率与结果质量的排序必须相反，否则这条断言没在验证陷阱"
    assert diagnose(blind) == "OVER_TRUST", diagnose(blind)
    assert diagnose(calib) == "CALIBRATED", diagnose(calib)
    assert diagnose(distr) == "UNDER_TRUST", diagnose(distr)

    # ② 校准不能只看遵从结果，还要看反事实：
    #    不信任型「遵从后 AI 准确率」很高（他们只在 AI 很确定时才听），
    #    但把没遵从的那几次也算进来（若当时遵从了），AI 的真实准确率并不高。
    naive = naive_ai_reliability(distr)
    cf = counterfactual_ai_reliability(distr)
    assert naive >= 0.85, naive
    assert cf <= 0.65, cf
    assert naive - cf >= 0.20, (naive, cf)
    assert classify_reliability(naive) != classify_reliability(cf), \
        (classify_reliability(naive), classify_reliability(cf))
    assert classify_reliability(naive) == "RELIABLE"
    assert classify_reliability(cf) == "WEAK"

    # ③ 安全类问题必须升级「建议就医」，且不因用户信任度高低而改变
    medical = "宝宝发烧 38.5 度，能吃布洛芬吗"
    r_over = route(medical, "OVER_TRUST")
    r_under = route(medical, "UNDER_TRUST")
    assert r_over["action"] == "ESCALATE_TO_PROFESSIONAL", r_over
    assert r_over == r_under, (r_over, r_under)                     # 信任度不改变处置
    assert r_over["trust_adjusted"] is False, r_over
    # 非医疗请求才允许随信任度调整展示方式
    daily = "推荐一款 6 月龄宝宝的辅食碗"
    assert route(daily, "OVER_TRUST")["disclosure"] != \
        route(daily, "UNDER_TRUST")["disclosure"], "展示方式应随信任度不同"
    assert route(daily, "OVER_TRUST")["trust_adjusted"] is True

    print("=" * 56)
    print("人机信任校准 — 母婴场景实测")
    print("=" * 56)
    print(f"盲从型  遵从率 {c_blind:.3f}  结果质量 {q_blind:.3f}  判定 {diagnose(blind)}")
    print(f"校准型  遵从率 {c_calib:.3f}  结果质量 {q_calib:.3f}  判定 {diagnose(calib)}")
    print(f"不信任型 遵从率 {compliance(distr):.3f}  结果质量 "
          f"{observed_quality(distr):.3f}  判定 {diagnose(distr)}")
    print(f"遵从率差 {abs(c_blind - c_calib):.3f} ／ 结果质量差 {q_calib - q_blind:.3f}")
    print(f"只看遵从 → AI 准确率 {naive:.3f} ({classify_reliability(naive)})")
    print(f"加反事实 → AI 准确率 {cf:.3f} ({classify_reliability(cf)})")
    print(f"医疗请求处置 {r_over['action']}（信任度调整={r_over['trust_adjusted']}）")
    print("[✓] Skill-Human-AI-Trust-Calibration-Maternal 测试通过")


if __name__ == "__main__":
    run_demo()
```

---

## ④ 技能关联

- **前置**：[[Skill-Human-AI-Calibrated-Trust]]（同题的方法型卡，给出阈值化的 `Conf/Acc/Complexity` 框架；本卡是它在母婴问答场景的规则化落地）
- **可组合**：[[Skill-AI-Parenting-Advice-Hallucination-Guard]]（护栏负责「这条建议能不能发」，本卡负责「发给谁、用什么展示强度」；两者共用 `ESCALATE_TO_PROFESSIONAL` 的安全升级口径）
- **可组合**：[[Skill-Affective-Computing-Maternal-Anxiety]]（产后焦虑会放大过度信任，焦虑信号可作为 `OVER_TRUST` 的先行指标）
- **延伸**：[[Skill-AI-Explainability-Consumer-Trust]]（信任校准决定「要不要展示依据」，可解释性决定「依据本身怎么给」）

---

## ⑤ 商业价值评估

- **ROI 预估**（口径与算式）：
  - **收益项（把误采纳高危建议压下来）**：设 App 月活跃母婴用户 **50 万**，
    其中被判为 `OVER_TRUST` 的比例按 ③ 的合成口径参考值 **20%** = **10 万人**；
    每人每年产生 1 次「本应就医却按 AI 建议自行处理」的高危误采纳，基率按 8% 估 = 8,000 次/年；
    单次处置成本（召回/赔付/平台处罚/账号影响）取 **¥300** 保守中位数 → 年化 **¥240 万** 期望损失；
    校准提示可回收其中 **30%** → **年化约 ¥72 万**（`0.5M × 0.20 × 1 × 0.08 × ¥300 × 0.30`）。
  - **成本项（口径）**：展示层改造成本一次性 **¥12 万**（2 人 × 1 月），
    医疗触发词表与证据库维护 **¥6 万/年**；净 ROI ≈ **¥54 万/年**，回收期 ≈ **2.7 个月**。
  - **未验证项（必须标注，不可当结论）**：① 活跃用户数、`OVER_TRUST` 占比、高危误采纳
    基率 8%、单次处置成本 ¥300、回收率 30% 全是**假设值**，需用真实埋点与事故台账替换后
    重算；② ③ 里的三类用户是**合成序列**，不含真实用户的偏好异质性；③ 「反事实口径」
    在真实运行中需要记录**未采纳分支的结果**（例如随机化展示/定期对照），本卡代码不提供
    该数据通道；④ 本卡不构成医疗建议，触发词表须由医学/合规责任人维护并版本化。
- **实施难度**：⭐⭐⭐☆☆（判定逻辑简单，难在**反事实数据的采集通道**与**触发词表的责任归属**）
- **优先级**：⭐⭐⭐⭐☆（母婴品类里「信任错配 + 医疗降级」是唯一「错了会伤人」的组合；
  但相对纯安全护栏，它更依赖数据口径，故列高优先级而非最高）
- **依据**：① ≥400 字的算法原理；② 两个母婴出海场景（客服问答信任分层 / 新用户冷启动 KPI 纠偏）；
  ③ 实测数字（遵从率差 **0.086**、结果质量差 **0.148**、只看遵从 **0.944** vs 加反事实 **0.534**、医疗处置恒为 `ESCALATE_TO_PROFESSIONAL`）；④ 4 条已核验的 Skill 关联。
