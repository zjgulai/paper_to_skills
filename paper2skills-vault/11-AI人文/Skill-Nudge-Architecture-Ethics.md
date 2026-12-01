---
title: 助推架构伦理边界检测器 — 转化率高不是暗模式证据，满意度背离才是
doc_type: knowledge
module: 11-AI人文
topic: nudge-architecture-ethics
status: stable
created: 2026-07-17
updated: 2026-10-04
owner: self
source: human+ai
roadmap_phase: phase3
---

# Skill Card: 助推架构伦理边界检测器 — 转化率只给一半证据，满意度背离才是暗模式的指纹

> **依据**：FTC 与英国 CMA 对电商暗模式的执法取向（**具体条款与时效以当年公布为准，本卡不内置罚额**）
> **桥梁**: 11-AI人文 ↔ CVS-02 知识与Skill供应（能力供给件，不落业务节点）| **类型**: 业务规则型（非论文萃取）
> **反直觉来源**：暗模式最容易被当成「转化率做得好」而放行 —— 可转化率只给一半证据。
> ③ 实测：同样 **+50.0%** 的转化，满意度维持（**+0.030**）判 `POSITIVE_NUDGE`，满意度塌陷
> （**−0.200**）判 `DARK_PATTERN`；「转化高就可疑」与「差评多就是暗模式」两句都错 ——
> 低转化 + 低满意度只是设计无效。倒计时 600 秒、到期后货仍在售判 `DECEPTIVE_URGENCY`。

---

## ① 算法原理

助推架构（Nudge Architecture）把用户决策环境的设计分成两类：**正向助推**（帮助用户做出符合
自身利益的选择）与**暗模式**（操纵用户做出违背自身利益的选择）。两者在数据上最容易被混为一谈
的一点是 —— **转化率都会上升**。母婴跨境电商里这个混淆代价很高：倒计时、默认勾选、限时降价几乎
不增加技术复杂度，短期指标一定好看，而伤害（复购下滑、差评、平台处罚、FTC / 英国 CMA 的执法
关注）全部滞后出现。所以本卡的立场是：**「转化率高」本身不是暗模式证据，它只是一半证据**；判定
必须看第二个维度 —— 用户完成操作之后满不满意，即「转化上行 × 满意度下行」的**方向背离**。

**判据一（方向背离）**。设站点基线转化率 **3.0%**、基线购后满意度 **0.75**（5 点问卷归一）。
转化相对基线提升 **≥ +20%** 记「高转化」，满意度相对基线下降 **≥ 0.10**（绝对）记「塌陷」。于是
③ 实测给出四档：高转化 + 满意度维持 → `POSITIVE_NUDGE`；高转化 + 满意度塌陷 → `DARK_PATTERN`；
**低转化 + 低满意度 → `INEFFECTIVE_OR_NEUTRAL`（设计无效，不是暗模式）** —— 这一档专门拦住
「看到差评就判暗模式」的误伤；其余归中性。关键证据是 ③ 里同一组转化率只改满意度方向：
`classify_nudge(0.045, 0.78)` 得 `POSITIVE_NUDGE`（转化 **+50.0%**、满意度 **+0.030**），
`classify_nudge(0.045, 0.55)` 得 `DARK_PATTERN`（同样 **+50.0%**、满意度 **−0.200**）——
**同一个转化率、两个相反结论，唯一差别在满意度**。

**判据二（稀缺性是否真实）**。倒计时的伦理问题不是「有没有倒计时」，而是「倒计时结束时货会不会
真的没了」。③ 实测三档：倒计时 600 秒、到期后 **120 秒**售罄 → `OK`；到期后货**仍在售**（`None`）
→ `DECEPTIVE_URGENCY`；到期后 **7200 秒**才售罄 → 同样判 `DECEPTIVE_URGENCY`（宽限 300 秒的
窗口撑不住一个 7200 秒的缺口）。

**判据三（默认选项的方向）**。只判「对经营方有利、要用户额外掏钱」的方向。③ 里
`paid_addon_prechecked`（预勾选付费附加服务 / 延保 / 自动续费）判 `DARK_DEFAULT`；而
`no_addon_prechecked`（默认不加购）判 `OK` 且显式 `judged=False` —— **预勾选「不加购」不判**，
因为它对用户有利。这意味着检查器必须能同时给出「该拦的拦下了」与「不该拦的没拦」两类证据。

**边界与实测口径**。判据一律用 `>=`（③ 断言恰好 **+20%** 算高转化、恰好降 **0.10** 算塌陷，
差 0.0001 就改判），所以 ③ 把 lift / drop 先 `round` 到 6 位小数，避免二进制浮点抖动在门槛上翻结论。
整套 3 个变体里**只有 B 被拦**，且 B 同时踩中三条（`DARK_PATTERN` + `DECEPTIVE_URGENCY` +
`DARK_DEFAULT`）。⚠️ 3.0% / 0.75 / +20% / 0.10 / 300 秒都是**本站样例口径**，真实上线须由增长与
合规共同维护阈值并版本化；本卡不构成法律意见，也不内置任何罚额。

---

## ② 母婴出海应用案例

### 场景 A：大促「限时 24h」倒计时 —— 稀缺性到底真不真

**业务问题**：母婴大促页几乎人手一个倒计时组件。真正的伦理分界不在有没有倒计时，而在倒计时
走完之后货还在不在。若倒计时归零、页面刷新后商品照卖（甚至换个编号继续挂），那就是用假稀缺
催单；用户的决策被压缩在一个不存在的截止期里，典型后果是囤了用不上的大件（婴儿床 / 推车）
再走退货，退货率与差评同时上来。

**数据要求**：一条变体给出 `countdown_seconds`（页面声明的倒计时秒数）与
`stock_exhausted_after`（倒计时到期后多少秒售罄；`None` 表示到期后仍未售罄）。

**做法**：用 ③ 的 `check_urgency` 逐条判。实测：600 秒 + 120 秒售罄 → `OK`；600 秒 + 货仍在售
→ `DECEPTIVE_URGENCY`；600 秒 + 7200 秒才售罄 → `DECEPTIVE_URGENCY`。

**预期产出（量化）**：3 个变体里 **1 个**假稀缺被拦（B 变体），且该变体的转化脚注为 **+60.0%** ——
说明「拦下的正是那种转化最漂亮的那一版」。**业务价值**：把「假稀缺」从上线后的退货与差评动因，
前移到上线前的拦截面；母婴品类的囤货退货成本（跨境退运 + 二次上架折损）远高于普通快消。

### 场景 B：结算页默认勾选 + 满意度背离 —— 转化赢在用户输的地方

**业务问题**：结算页预勾选延保 / 附加服务，或把「加购省更多」做成默认选中的组合，转化一定涨，
因为它把「不选」变成了一次需要主动付出的操作。单看转化率，这个设计永远赢；要看见问题，必须
把购后满意度并排看。

**数据要求**：每个变体给出 `conversion_rate`（同页面同周期转化率）、`satisfaction`（购后问卷归一
均值）、以及 `defaults`（该变体预勾选的默认项类型）。

**做法**：`classify_nudge` 判方向背离，`check_default` 判默认项方向。实测 3 个变体：
A（+50.0% / +0.030 / 真稀缺 / 默认不加购）判 `POSITIVE_NUDGE` **放行**；
B（+60.0% / −0.200 / 假稀缺 / 预勾选付费附加）判 `DARK_PATTERN` **拦截**，三条 findings 同时命中；
C（+10.0% / −0.170 / 默认不加购）判 `INEFFECTIVE_OR_NEUTRAL` **放行** —— C 满意度同样差，但转化没起来，
所以它要的是重做设计，不是伦理整改。

**预期产出（量化）**：3 个变体 / 拦截 **1 个**；被拦的是转化最高（+60.0%）的那一版 ——
**误拦 0 个**（A 与 C 都正确放行）。**业务价值**：把「短期转化好看、长期复购受损」的两张表
放进同一条判定里，避免用转化率单指标给暗模式发通行证。

---

## ③ 代码模板

```python
"""Nudge Architecture 伦理边界检测器（母婴跨境电商 UX）。

把「这个设计到底是在帮用户还是坑用户」从设计评审的主观感觉，
变成三条可复算的规则：

  1)「转化率高」本身不是暗模式证据 —— 必须同时看满意度，
     判据是「转化上行 × 满意度下行」的方向背离。
     高转化 + 满意度维持 = 正向助推；高转化 + 满意度塌陷 = 暗模式；
     低转化 + 低满意度只是设计无效，不能算暗模式。
  2) 稀缺性倒计时要看「到期之后货还在不在」：到期仍可下单 = DECEPTIVE_URGENCY。
  3) 默认选项只判「对经营方有利、要用户额外掏钱」的方向：
     预勾选付费附加服务要判，预勾选「不加购」不判。
"""

BASELINE_CONVERSION = 0.030      # 口径：同页面历史转化率中位数（本站样例值）
BASELINE_SATISFACTION = 0.75     # 口径：购后 5 点问卷归一均值（本站样例值）
LIFT_MIN = 0.20                  # 转化相对基线提升 >= +20% 才算「高转化」
SAT_DROP_MAX = 0.10              # 满意度相对基线下降 >= 0.10（绝对）才算「塌陷」
URGENCY_GRACE_S = 300            # 倒计时到期后多少秒内售罄才算「真实稀缺」

SELF_SERVING_DEFAULTS = {
    "paid_addon_prechecked": "预勾选付费附加服务",
    "paid_warranty_prechecked": "预勾选付费延保",
    "recurring_plan_prechecked": "预勾选自动续费订阅",
}
BENIGN_DEFAULTS = {
    "no_addon_prechecked": "默认不加购附加服务",
    "free_reminder_prechecked": "预勾选免费到货提醒",
}


def conversion_lift(rate):
    """相对基线的转化提升（倍数）。取 6 位小数，避免二进制浮点抖动改判边界。"""
    return round((rate - BASELINE_CONVERSION) / BASELINE_CONVERSION, 6)


def satisfaction_drop(sat):
    """相对基线的满意度下降（绝对差，为正表示变差）。同样落到 6 位小数。"""
    return round(BASELINE_SATISFACTION - sat, 6)


def classify_nudge(rate, sat):
    """核心判据：转化方向与满意度方向是否背离。"""
    high_conv = conversion_lift(rate) >= LIFT_MIN
    sat_collapse = satisfaction_drop(sat) >= SAT_DROP_MAX
    if high_conv and not sat_collapse:
        return "POSITIVE_NUDGE"
    if high_conv and sat_collapse:
        return "DARK_PATTERN"
    return "INEFFECTIVE_OR_NEUTRAL"


def check_urgency(countdown_seconds, stock_exhausted_after):
    """稀缺性是否真实。stock_exhausted_after=None 表示倒计时到期后货仍在售。"""
    if stock_exhausted_after is None:
        return {"verdict": "DECEPTIVE_URGENCY", "reason": "倒计时到期后货仍在售"}
    if stock_exhausted_after > URGENCY_GRACE_S:
        return {"verdict": "DECEPTIVE_URGENCY",
                "reason": "倒计时结束后 %d 秒才售罄，稀缺性无法支撑" % stock_exhausted_after}
    return {"verdict": "OK", "reason": "倒计时窗口内售罄"}


def check_default(kind):
    """默认选项：只判对经营方有利、要用户额外掏钱的方向。"""
    if kind in SELF_SERVING_DEFAULTS:
        return {"verdict": "DARK_DEFAULT", "judged": True, "note": SELF_SERVING_DEFAULTS[kind]}
    if kind in BENIGN_DEFAULTS:
        return {"verdict": "OK", "judged": False, "note": BENIGN_DEFAULTS[kind]}
    raise ValueError("未知默认项类型: %s" % kind)


def audit(variant):
    """对一条 UX 变体给出综合判定：转化 × 满意度 + 稀缺性 + 默认项。"""
    findings = []
    conv_verdict = classify_nudge(variant["conversion_rate"], variant["satisfaction"])
    if conv_verdict == "DARK_PATTERN":
        findings.append("DARK_PATTERN(高转化+满意度塌陷)")
    u = check_urgency(variant["countdown_seconds"], variant["stock_exhausted_after"])
    if u["verdict"] == "DECEPTIVE_URGENCY":
        findings.append("DECEPTIVE_URGENCY(%s)" % u["reason"])
    for kind in variant.get("defaults", []):
        d = check_default(kind)
        if d["judged"]:
            findings.append("DARK_DEFAULT(%s)" % d["note"])
    return {
        "id": variant["id"],
        "conv_verdict": conv_verdict,
        "lift": conversion_lift(variant["conversion_rate"]),
        "sat_drop": satisfaction_drop(variant["satisfaction"]),
        "findings": findings,
        "blocked": bool(findings),
    }


def run_demo():
    # 坑一：「转化率高」本身不是暗模式证据 —— 转化只给一半证据，另一半在满意度
    hi_sat = classify_nudge(0.045, 0.78)   # +50% 转化，满意度维持
    lo_sat = classify_nudge(0.045, 0.55)   # 同样 +50% 转化，满意度塌陷 0.20
    assert hi_sat == "POSITIVE_NUDGE", hi_sat
    assert lo_sat == "DARK_PATTERN", lo_sat
    assert hi_sat != lo_sat                # 同一转化率，仅满意度反向即改判

    # 坑一之反例：低转化 + 低满意度只是设计无效，不是暗模式
    assert classify_nudge(0.033, 0.55) == "INEFFECTIVE_OR_NEUTRAL"
    # 边界：恰好 +20% 算高转化（判据 >=）；差一点点就不算
    assert conversion_lift(0.036) == LIFT_MIN and classify_nudge(0.036, 0.75) == "POSITIVE_NUDGE"
    assert classify_nudge(0.0359, 0.75) == "INEFFECTIVE_OR_NEUTRAL"
    # 边界：满意度恰好降 0.10 算塌陷（判据 >=）；0.0999 不算
    assert classify_nudge(0.045, 0.65) == "DARK_PATTERN"
    assert classify_nudge(0.045, 0.6501) == "POSITIVE_NUDGE"

    # 坑二：倒计时到期后货仍在售 = 假稀缺（真实稀缺必须落在窗口内）
    fake = check_urgency(600, None)
    late = check_urgency(600, 7200)
    real = check_urgency(600, 120)
    assert fake["verdict"] == "DECEPTIVE_URGENCY", fake
    assert late["verdict"] == "DECEPTIVE_URGENCY", late
    assert real["verdict"] == "OK", real

    # 坑三：默认项只判对自己有利的方向
    d_addon = check_default("paid_addon_prechecked")
    d_none = check_default("no_addon_prechecked")
    assert d_addon["verdict"] == "DARK_DEFAULT" and d_addon["judged"] is True, d_addon
    assert d_none["verdict"] == "OK" and d_none["judged"] is False, d_none

    variants = [
        {"id": "A_true_scarcity_positive", "conversion_rate": 0.045, "satisfaction": 0.78,
         "countdown_seconds": 600, "stock_exhausted_after": 120,
         "defaults": ["no_addon_prechecked"]},
        {"id": "B_fake_urgency_dark", "conversion_rate": 0.048, "satisfaction": 0.55,
         "countdown_seconds": 600, "stock_exhausted_after": None,
         "defaults": ["paid_addon_prechecked"]},
        {"id": "C_plain_bad_design", "conversion_rate": 0.033, "satisfaction": 0.58,
         "countdown_seconds": 600, "stock_exhausted_after": 120,
         "defaults": ["no_addon_prechecked"]},
    ]
    res = [audit(v) for v in variants]
    blocked = [r for r in res if r["blocked"]]
    assert len(res) == 3 and len(blocked) == 1, blocked
    a, b, c = res
    assert a["conv_verdict"] == "POSITIVE_NUDGE" and a["blocked"] is False, a
    assert b["conv_verdict"] == "DARK_PATTERN" and b["blocked"] is True, b
    assert c["conv_verdict"] == "INEFFECTIVE_OR_NEUTRAL" and c["blocked"] is False, c
    # B 同时踩中三条：转化背离 + 假稀缺 + 自利默认项
    assert any("DARK_PATTERN" in f for f in b["findings"]), b
    assert any("DECEPTIVE_URGENCY" in f for f in b["findings"]), b
    assert any("DARK_DEFAULT" in f for f in b["findings"]), b

    print("变体 %d / 拦截 %d" % (len(res), len(blocked)))
    for r in res:
        tag = "拦截:" + "|".join(r["findings"]) if r["findings"] else "放行"
        print("%-25s 转化%+.1f%% 满意度%+.3f -> %-22s %s"
              % (r["id"], r["lift"] * 100, -r["sat_drop"], r["conv_verdict"], tag))
    print("[✓] Skill-Nudge-Architecture-Ethics 测试通过")


if __name__ == "__main__":
    run_demo()
```

---

## ④ 技能关联

- **前置**：[[Skill-Cognitive-Load-UX-Optimizer]]（沿用它的认知负荷口径：**用户在弱光 / 单手 / 焦虑状态下更容易被假截止期推着走**，本卡是它在「时间压力与默认值」这一层的伦理门禁）
- **可组合**：[[Skill-AI-Consumer-Wellbeing-Ethics]]（暗模式即「为指标牺牲用户福祉」的界面侧形态，两卡共用同一批「不能让用户吃亏」的判据，一个定伦理边界、一个定福祉口径）
- **延伸**：[[Skill-AI-Explainability-Consumer-Trust]]（判定要可解释才有用：`satisfaction_drop` 与 `stock_exhausted_after` 都是可复算输入，本卡要求把 `findings` 连口径一起给用户看，而不是只判一个「不合规」）
- **可组合**：[[Skill-Inclusive-Design-Accessibility-AI]]（同属 UX 上线前门禁：一张判「看得清 / 点得到」，一张判「推得正不正当」，可在同一条发布检查里并联跑）

---

## ⑤ 商业价值评估

- **ROI 预估（写成算式 + 口径）**：
  - 口径一（替代人工伦理评审）：一次 UX 伦理评审约 **2 人日**，按综合人力 **¥1,500/人日** 计 →
    `2 * 1500 = ¥3,000/次`；若每季度有 **12 个** 变体（倒计时 / 默认项 / 组合购规则）需过审 →
    `12 * 3000 * 4 = ¥14.4 万/年`。**这是唯一计入年化的口径。**
  - 口径二（误判成本，不计入）：把暗模式放行到线上，代价是滞后出现的复购下滑、差评、平台处罚与
    法务应对，单次处置常在 **¥10~100 万**量级 —— 该项**不可估但不为零**，本卡不内置罚额、不计入数字。
  - 口径三（复购与评分，未验证）：假稀缺与自利默认项通常短期拉转化、长期吃复购与评分；
    按满意度每降 0.10 对应复购相对下降若干估算，需接入真实埋点与购后问卷才能定量，**当前未验证**。
  - **年化综合 ROI（仅口径一，可复算部分）：≈ ¥14.4 万**；口径二、三为**未验证项**，不计入数字 ——
    避免把「口径」写成「结论」。
- **实施难度**：⭐⭐☆☆☆（算法是三组纯函数，无外部依赖；难在**阈值谁维护、满意度怎么采**——
  满意度必须是购后独立测量，不能拿商品评分代替）
- **优先级**：⭐⭐⭐⭐☆（倒计时与默认勾选是母婴跨境大促页的标配组件，改动成本近零而伤害滞后，
  最适合做成上线前门禁；且 FTC / 英国 CMA 的执法取向已把暗模式从体验问题推向合规视野）
- **评估依据**：③ 的真实 stdout（3 个变体 / 拦截 1 个；同一 +50.0% 转化因满意度方向相反被判
  `POSITIVE_NUDGE` 与 `DARK_PATTERN` 两个结论；600 秒倒计时到期后货仍在售判 `DECEPTIVE_URGENCY`；
  预勾选付费附加判 `DARK_DEFAULT`、预勾选不加购 `judged=False`）+ FTC / 英国 CMA 公开执法取向
  （条款与时效以当年公布为准）；ROI 口径一为可复算人力估算，口径二 / 三为已标注的未验证项。
