---
doc_type: skill-card
module: 06-增长模型
topic: 月龄分层会员活动与私域激活
title: Skill-Tiered-Member-Campaign-Lifecycle-Activation
domain: 06-增长模型
expert_seats: ["AGT-039"]
tags: [member-campaign, uplift-targeting, fatigue-guardrail, baby-age-stage, crm, agt-039]
source: arxiv:2604.24533
created: 2026-12-02
roadmap_phase: phase4
---

# 月龄分层会员活动与防打扰私域激活（Tiered Member Campaign & Fatigue-Guarded Activation）

> **归属数字专家**：`AGT-039`（同行 · 用户教育与会员社区） | **画布定位**：持续经营主链 · 会员活动、月龄阶段权益触达与过度打扰防护

## ① 算法原理

母婴会员生命周期呈现强时间窗口特性（孕晚期待产 → 0~6 月纯哺喂 → 6~12 月辅食添加 → 12~36 月幼儿自主进食与出行）。传统群发式会员活动既容易把新生儿奶瓶推给两岁幼儿家长造成退订，又容易浪费折扣在自然复购人群（Sure Things）或激怒反感营销人群（Sleeping Dogs）。

参考重叠旅程分层因果增益模型 **Hierarchical Causal Uplift Modeling**（`arXiv:2604.24533`）与护栏增益定向策略，本 Skill 构建 **非儿童向营销同意台账前置门 + 月龄窗口匹配 + 净增量增益筛选 + 触达疲劳度硬上限** 活动引擎：
1. **月龄发育里程碑对齐**：仅当活动主题覆盖家庭当前婴儿月龄窗口 $[m_{\text{curr}}, m_{\text{curr}} + 1]$ 时才纳入候选池。
2. **疲劳护栏下的净增益激活**：
   $$\text{NetValue}_u = \widehat{\text{CATE}}_u \cdot \text{Margin} - \text{IncentiveCost}_u$$
   同时强制校核近 14 天累计触达次数 $N_{14\text{d}}(u) < N_{\max}$ 且退订风险概率低于红线；对高忠诚自然复购会员改发无折扣“育儿里程碑纪念互动/试用官邀约”，实现品牌温度与毛利双赢。

3. **非儿童向营销同意台账前置门（R38 补强）**：月龄窗口与净值只回答"**该不该**打"，不回答"**能不能**打"。母婴账号的主体可能是家长、也可能是孩子自己的账号，而 `mixed`（家庭向，孩子会用）在 COPPA 口径下与儿童向同判——营销同意要靠可验证家长同意（VPC），不能凭一份活动名单推定。故净值计算之前先查同意台账 $L(u)$，下面门 1–6 全过才允许进入候选池：受众声明为非儿童向（`parent` / `general`）、`marketing_opt_in` 为真、授予日存在且 $\le$ 今日、今日 $-$ 授予日 $\le$ 有效期，且本波计划通道 $\subseteq$ 同意覆盖通道。**任一条缺证据即拒判**（无记录 ≠ 已同意，过期 ≠ 曾经同意过）。
4. **$N_{14\text{d}}$ 频次闸改为自计数预算（R38 补强）**：上面第 2 条的 $N_{14\text{d}}(u) < N_{\max}$ 只比历史计数。黑五多波次里同一宝妈在邮件 / WhatsApp / 社区三个通道各自单独判定，三条都满足 $2 < 3$ 就三条都发，14 天内实际被打 5 次——疲劳护栏在自己的设计场景里失效。改为把本波计划通道数 $k(u)$ 计入预算：

   $$\text{可发} \iff N_{14\text{d}}(u) + k(u) \le N_{\max}$$

   单通道 $k(u)=1$ 时与原式等价（不改变既有判定），只在多通道并发的活动波里才咬得住。

### 前置校验顺序（R38 补强）

门序是**先合规后经济**：同意与频次排在月龄、退订风险与净值之前，净值再高也不能补上缺失的同意。

| 序 | 门 | 阻断码 | 缺证据时的判定 |
|---|---|---|---|
| 1 | 台账有记录且授予日非空 | `consent_missing` | BLOCK（无记录 ≠ 已同意） |
| 2 | 受众为非儿童向 | `child_directed_audience` | BLOCK（`mixed` / 缺声明一律按儿童定向） |
| 3 | `marketing_opt_in` 为真 | `marketing_opt_out` | BLOCK（撤回即全渠道停发，含无折扣内容） |
| 4 | 授予日 $\le$ 今日 | `consent_clock_back` | BLOCK（倒挂说明记录不可信） |
| 5 | 今日 $-$ 授予日 $\le$ 有效期 | `consent_expired` | BLOCK（过期降级为未同意） |
| 6 | 计划通道 $\subseteq$ 同意通道 | `channel_outside_consent` | BLOCK（邮件同意 ≠ WhatsApp 同意） |
| 7 | $N_{14\text{d}} + k \le N_{\max}$ | `touch_budget_exceeded` | 不发（本波多通道合并占额度） |
| 8 | 月龄窗口 / 退订风险红线 | `age_window_mismatch` / `unsub_risk_over_redline` | 不发 |
| 9 | 净值与自然复购分档 | `no_incremental_value` | 不发折扣，转里程碑内容 |

门 1–6 属**合规阻断**，必须与门 7–9 的经济抑制分开落审计台账：混进同一个 `suppressed` 名单，下一波的预算优化循环会把"没同意的人"当成"这轮没抢到位的人"重新捞出来再打一次。

### 前置校验样例（输入 → 期望输出，③ 断言兜底）

| 输入 | 期望输出 |
|---|---|
| MEM-04 净值 $0.30\times32-4=5.6 > 2.0$、月龄 6.1 在窗内，但台账无该 uid | `suppressed` + `consent_missing`（高净值不放行） |
| MEM-10 历史 $N_{14\text{d}}=2$、本波 `email + whatsapp` 两通道，$N_{\max}=3$ | `suppressed` + `touch_budget_exceeded`（旧口径 $2<3$ 会放行） |
| 同 MEM-10 字段，本波仅 `email` | `promo_invite`（$2+1=3$ 恰等上限仍发） |
| 同意授予日 = 今日 $-180$ / $-181$（有效期 180 天） | 放行 / `consent_expired` |
| `audience=mixed` 且 `marketing_opt_in=True` | `child_directed_audience`（同意存在但受众不可营销） |

## ② 母婴出海应用场景

1. **6 月龄辅食转奶里程碑专属会员周**：精准圈选即将满 5.5~6.5 个月的独立站会员家庭，推送辅食机食谱直播与学饮杯换购活动。
2. **黑五多波次邮件/WhatsApp 叠加防退订**：在促销邮件与社区打卡活动并行周，按 14 天窗口合并三通道计数拦截超 $N_{\max}$ 次的推送（每通道单独判会漏），守住域名信誉与订阅留存。
3. **高净值会员非折扣情感激活**：对高复购但价格不敏感会员发放育儿专家 AMA 入场券与新品刻字特权，节省无效礼券补贴。
4. **触达前的同意台账核对（R38 补强）**：客服在 WhatsApp 上给"疑似流失"会员发挽回消息前，先查该 uid 的营销同意台账——独立站注册用户默认只有交易类邮件同意，WhatsApp 营销往往没覆盖；孩子的 App 内账号（`mixed` 受众）更要整批停发，否则一条营销 push 就是儿童数据未同意的执法对象。

## ③ 代码模板

```python
from typing import Dict, List, Optional

# 台账声明"非儿童向"的两个取值；mixed / child_directed / 缺声明一律按儿童定向处理
NON_CHILD_AUDIENCES = {"parent", "general"}


def marketing_consent_block(
    consent: Optional[Dict[str, object]],
    channels: List[str],
    today: int,
    consent_valid_days: int = 180,
) -> Optional[str]:
    """非儿童向营销同意台账前置校验，返回阻断码；None 表示可营销触达。

    口径与 [[Skill-Privacy-COPPA-Compliance]] 一致：缺证据即拒判，不是缺证据即放行。
    """
    if not consent:
        return "consent_missing"                  # 无台账记录 ≠ 已同意
    if consent.get("audience") not in NON_CHILD_AUDIENCES:
        return "child_directed_audience"          # 儿童向/家庭向营销需 VPC，不凭活动名单放行
    if not consent.get("marketing_opt_in"):
        return "marketing_opt_out"                # 主体撤回营销同意
    granted = consent.get("granted_day")
    if granted is None:
        return "consent_missing"                  # 有记录无授予日 → 时效不可判
    if granted > today:
        return "consent_clock_back"               # 授予日在未来说明记录不可信
    if today - int(granted) > consent_valid_days:
        return "consent_expired"                  # 过期降级为未同意，不是"曾经同意过"
    if [c for c in channels if c not in set(consent.get("channels", []))]:
        return "channel_outside_consent"          # 同意有范围：邮件同意 ≠ WhatsApp 同意
    return None


def select_member_campaign_actions(
    members: List[Dict[str, object]],
    campaign_age_range: tuple,
    consent_ledger: Dict[str, Dict[str, object]],
    today: int,
    max_touches_14d: int = 3,
    max_unsub_risk: float = 0.04,
    consent_valid_days: int = 180,
) -> Dict[str, object]:
    """按营销同意台账、月龄窗口、因果增益净值与 14 天触达预算分层指派会员活动动作.

    同意与频次是**触达前置门**，先于任何价值计算：净值再高也不能补上缺失的同意。
    """
    min_m, max_m = campaign_age_range
    promo_invite: List[str] = []
    vip_content_only: List[str] = []
    suppressed: List[str] = []
    suppress_reason: Dict[str, str] = {}

    for m in members:
        uid = str(m["member_id"])
        age = float(m["baby_months"])
        channels = sorted(set(m.get("channels", ["email"])))  # 本波要打的通道，缺省单通道
        why = (marketing_consent_block(consent_ledger.get(uid), channels, today, consent_valid_days)
               or ("touch_budget_exceeded" if int(m["touches_14d"]) + len(channels) > max_touches_14d else None)
               or ("age_window_mismatch" if not (min_m <= age <= max_m) else None)
               or ("unsub_risk_over_redline" if float(m["unsub_risk"]) > max_unsub_risk else None))
        if why:
            suppressed.append(uid)
            suppress_reason[uid] = why
            continue

        net_uplift_val = float(m["cate_lift"]) * float(m["expected_margin"]) - float(m["voucher_cost"])
        if net_uplift_val > 2.0:
            promo_invite.append(uid)
        elif float(m["baseline_repurchase_prob"]) >= 0.65:
            vip_content_only.append(uid)
        else:
            suppressed.append(uid)
            suppress_reason[uid] = "no_incremental_value"

    return {
        "promo_invite": sorted(promo_invite),
        "vip_content_only": sorted(vip_content_only),
        "suppressed": sorted(suppressed),
        "suppress_reason": {k: suppress_reason[k] for k in sorted(suppress_reason)},
    }


if __name__ == "__main__":
    TODAY = 30
    OK = {"audience": "parent", "marketing_opt_in": True, "granted_day": 10,
          "channels": ["email", "whatsapp", "community"]}
    cohort = [
        {"member_id": "MEM-01", "baby_months": 6.0, "touches_14d": 1, "unsub_risk": 0.01, "cate_lift": 0.25, "expected_margin": 32.0, "voucher_cost": 4.0, "baseline_repurchase_prob": 0.30},
        {"member_id": "MEM-02", "baby_months": 6.2, "touches_14d": 1, "unsub_risk": 0.01, "cate_lift": 0.02, "expected_margin": 32.0, "voucher_cost": 4.0, "baseline_repurchase_prob": 0.80},
        {"member_id": "MEM-03", "baby_months": 18.0, "touches_14d": 4, "unsub_risk": 0.06, "cate_lift": 0.30, "expected_margin": 32.0, "voucher_cost": 4.0, "baseline_repurchase_prob": 0.20},
        {"member_id": "MEM-04", "baby_months": 6.1, "touches_14d": 1, "unsub_risk": 0.01, "cate_lift": 0.30, "expected_margin": 32.0, "voucher_cost": 4.0, "baseline_repurchase_prob": 0.20, "channels": ["email"]},
        {"member_id": "MEM-05", "baby_months": 6.1, "touches_14d": 1, "unsub_risk": 0.01, "cate_lift": 0.30, "expected_margin": 32.0, "voucher_cost": 4.0, "baseline_repurchase_prob": 0.20, "channels": ["email"]},
        {"member_id": "MEM-06", "baby_months": 6.1, "touches_14d": 1, "unsub_risk": 0.01, "cate_lift": 0.30, "expected_margin": 32.0, "voucher_cost": 4.0, "baseline_repurchase_prob": 0.20, "channels": ["email"]},
        {"member_id": "MEM-07", "baby_months": 6.1, "touches_14d": 1, "unsub_risk": 0.01, "cate_lift": 0.30, "expected_margin": 32.0, "voucher_cost": 4.0, "baseline_repurchase_prob": 0.20, "channels": ["email"]},
        {"member_id": "MEM-08", "baby_months": 6.1, "touches_14d": 1, "unsub_risk": 0.01, "cate_lift": 0.30, "expected_margin": 32.0, "voucher_cost": 4.0, "baseline_repurchase_prob": 0.20, "channels": ["email", "whatsapp"]},
        {"member_id": "MEM-09", "baby_months": 2.0, "touches_14d": 1, "unsub_risk": 0.01, "cate_lift": 0.30, "expected_margin": 32.0, "voucher_cost": 4.0, "baseline_repurchase_prob": 0.20, "channels": ["email"]},
        {"member_id": "MEM-10", "baby_months": 6.1, "touches_14d": 2, "unsub_risk": 0.01, "cate_lift": 0.30, "expected_margin": 32.0, "voucher_cost": 4.0, "baseline_repurchase_prob": 0.20, "channels": ["email", "whatsapp"]},
        {"member_id": "MEM-11", "baby_months": 22.0, "touches_14d": 0, "unsub_risk": 0.01, "cate_lift": 0.30, "expected_margin": 32.0, "voucher_cost": 4.0, "baseline_repurchase_prob": 0.20, "channels": ["email"]},
        {"member_id": "MEM-12", "baby_months": 6.1, "touches_14d": 0, "unsub_risk": 0.09, "cate_lift": 0.30, "expected_margin": 32.0, "voucher_cost": 4.0, "baseline_repurchase_prob": 0.20, "channels": ["email"]},
        {"member_id": "MEM-13", "baby_months": 6.1, "touches_14d": 0, "unsub_risk": 0.01, "cate_lift": 0.01, "expected_margin": 32.0, "voucher_cost": 4.0, "baseline_repurchase_prob": 0.20, "channels": ["email"]},
    ]
    ledger = {
        "MEM-01": OK,
        "MEM-02": {**OK, "audience": "general", "channels": ["email", "community"]},
        "MEM-03": OK,
        # MEM-04 不在台账里 —— 无记录即拒判
        "MEM-05": {**OK, "audience": "mixed"},
        "MEM-06": {**OK, "granted_day": TODAY - 200},
        "MEM-07": {**OK, "granted_day": TODAY + 11},
        "MEM-08": {**OK, "channels": ["email"]},
        "MEM-09": {**OK, "marketing_opt_in": False},
        "MEM-10": OK,
        "MEM-11": OK,
        "MEM-12": OK,
        "MEM-13": OK,
    }
    res = select_member_campaign_actions(cohort, (5.5, 7.0), ledger, TODAY)
    r = res["suppress_reason"]

    assert res["promo_invite"] == ["MEM-01"]
    assert res["vip_content_only"] == ["MEM-02"]
    assert res["suppressed"] == [f"MEM-{i:02d}" for i in range(3, 14)]
    assert len(res["suppressed"]) + len(res["promo_invite"]) + len(res["vip_content_only"]) == len(cohort)

    # 前置门：同意缺口先于价值判定，MEM-04 净值 5.6 > 2.0 也不放行
    assert r["MEM-04"] == "consent_missing" and r["MEM-05"] == "child_directed_audience"
    assert r["MEM-06"] == "consent_expired" and r["MEM-07"] == "consent_clock_back"
    assert r["MEM-08"] == "channel_outside_consent" and r["MEM-09"] == "marketing_opt_out"
    # 频次闸自计数：本波两条通道占两格预算（旧口径只看历史 2 < 3，会在黑五多通道波里放行）
    assert r["MEM-10"] == "touch_budget_exceeded" and r["MEM-03"] == "touch_budget_exceeded"
    assert r["MEM-11"] == "age_window_mismatch" and r["MEM-12"] == "unsub_risk_over_redline"
    assert r["MEM-13"] == "no_incremental_value"

    # 边界：历史 2 次 + 单通道 = 3 恰等上限仍放行；授予日恰等有效期不过期
    tight = [dict(cohort[9], channels=["email"])]
    assert select_member_campaign_actions(tight, (5.5, 7.0), ledger, TODAY)["promo_invite"] == ["MEM-10"]
    assert marketing_consent_block({**OK, "granted_day": TODAY - 180}, ["email"], TODAY) is None
    assert marketing_consent_block({**OK, "granted_day": TODAY - 181}, ["email"], TODAY) == "consent_expired"

    consent_gates = {"consent_missing", "child_directed_audience", "marketing_opt_out",
                     "consent_clock_back", "consent_expired", "channel_outside_consent"}
    blocked = sorted(u for u, v in r.items() if v in consent_gates)
    assert blocked == ["MEM-04", "MEM-05", "MEM-06", "MEM-07", "MEM-08", "MEM-09"]

    print(f"[✓] 月龄分层会员活动与防打扰激活测试通过: promo={res['promo_invite']} "
          f"vip={res['vip_content_only']} consent_blocked={blocked} freq_blocked=2")
```

**R38 补强复跑（U-4 · 席位 AGT-034 · 2026-12-18）**：卡内 ③ 代码原文抽出存 `tmp/scratch/card-code-Tiered-Member-Campaign-Lifecycle-Activation-U4.py`，`python3 -I -W error` 三跑退出码均 0、stderr 0 字节、stdout 逐字节一致（md5 `22633db02f31ec239d496d65a5f8ceb9`，末行 `[✓]`，随机盐续跑到 8 次仍是同一 md5），补做真定盐组 `PYTHONHASHSEED=1/7/42 python3 -S -W error` 各跑一次，stdout 同为该 md5。哈希口径如实记：CPython 3.12.13 既不识别 `-X hashseed=` 也不识别 `-X hash_seed=`（未知 `-X` 键静默落进 `sys._xoptions`，字符串哈希仍每进程随机），且 `-I` 隐含 `-E` 会屏蔽 `PYTHONHASHSEED`——所以带 `-X hashseed=` 的三跑实际是三个 str 哈希随机化的独立进程；钉盐必须走环境变量写法 `PYTHONHASHSEED=N python3 -S -W error script.py`（用 `-S` 替 `-I`，跳 site 但保留 env）。③ 全程无内建 `hash()`，set 只做成员判定（`NON_CHILD_AUDIENCES`、`consent_gates`）或 `sorted(set(...))` 后进输出，故六次同 md5 的结论是**输出与哈希盐无关**，不是「三颗种子一致」。**分支咬住实测（两处变异均被杀，无存活）**：① 把本波通道数从预算里摘掉（还原旧口径 `touches_14d >= max_touches_14d`）→ `python3 -I` 退出码 1、`AssertionError` 落在分桶期望断言，即黑五多通道波里"历史 2 次 + 本波 2 通道 = 4 > 3"这条旧代码会放行（同口径实测旧函数对 MEM-10 直接产出 `promo_invite=['MEM-10']`）；② 同意门整段短路（`marketing_consent_block` 恒返 `None`）→ 同样在期望断言处失败，6 条 `consent_missing / child_directed_audience / marketing_opt_out / consent_clock_back / consent_expired / channel_outside_consent` 全部落空。台账与 cohort 数值是教学 fixture，非论文 `arXiv:2604.24533` 测量值。

## ④ 技能关联

- **共创反馈回流**：[Skill-Member-Community-Feedback-CoCreation-Loop](../11-AI人文/Skill-Member-Community-Feedback-CoCreation-Loop.md)
- **反事实增量校准**：[Skill-Counterfactual-Incrementality-Holdout-Builder](../01-因果推断/Skill-Counterfactual-Incrementality-Holdout-Builder.md)
- **规则来源（R38 补强）**：[[Skill-Privacy-COPPA-Compliance]] 给出受众判定口径（`mixed` / 缺声明一律按儿童定向）与"缺证据即拒判、过期降级为未同意"的同意时效规则，是本卡门 1–6 的输入；本卡只做**触达侧**消费台账，不做同意采集与 VPC 判定。
- **执行侧对齐（R38 补强）**：[[Skill-CTrace-Runtime-GDPR-Conformance]] 把同类谓词做成运行时拦截而非事后审计；本卡的同意门若只落在选名单脚本里，客服手动群发即绕过。
- **序列侧衔接（R38 补强）**：[[Skill-Member-Lifecycle-Intervention-Sequencing]] 按 RL 序贯决定各阶段干预时机，$N_{\max}$ 预算应由它跨波统一分配——本卡只在单波内自计数，跨波累计仍需上游序列账。

## ⑤ 商业价值评估

- **把每一分会员补贴花在真正产生增量转化的月龄节点上**：避免自然复购客群白拿折扣。
- **显著压降邮件与私域退订率**：用硬性疲劳度护栏保护长期会员资产池。
- **把合规风险变成触达前的硬门（R38 补强）**：未同意的营销触达在 FTC / GDPR 侧是按条、按受影响主体计征的执法对象，母婴场景再叠儿童数据一档（一次批量群发的量级从数千元罚款到年度营收百分比区间浮动，随市场与主体数变化）；同意台账 + 频次预算留痕后，监管问询与客服投诉能直接指出"这条为什么没发"，而不是拿不出判定记录。落地成本是给每个 uid 建一份带 `audience / granted_day / channels / version` 的台账并保持与退订入口同步——同意状态必须由 CRM 主数据供给，本卡不自行推定。
