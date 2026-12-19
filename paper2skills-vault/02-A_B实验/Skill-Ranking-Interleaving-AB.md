---
title: 排序交叉实验 — 比传统 AB 更灵敏的排序系统评估
doc_type: knowledge
module: 02-A_B实验
topic: ranking-interleaving-ab
status: stable
created: 2026-07-17
updated: 2026-12-19
owner: self
source: prod-sync
roadmap_phase: phase1  # 2026-07/08/11 老卡无同族先例，按最保守 phase1 登记（R43）
---

# Skill-Ranking-Interleaving-AB

## ① 算法原理

交叉实验（Interleaving Experiment） 是评估排序系统的高灵敏度方法，由 Netflix/Spotify 等推荐场景广泛使用。核心思想：在同一次会话中，将两个排序算法（A 和 B）的结果交叉混合展示给用户，通过用户点击哪个算法的结果来判断偏好，而非传统 AB 测试的&quot;分组对比&quot;。

## ② 母婴出海应用案例

**场景 1：独立站站内搜索「按月龄召回」vs「按销量召回」的位次陷阱**

- **业务问题**：给 0–6 月龄家庭做月龄召回排序，想验证是否优于销量召回。团队混排实现里每轮固定让月龄版先插（占 1–3 位），首点绝大多数落在前 3 位，月龄版几乎场场"胜出"。③ 的 A/A 实测：两条完全相同的列表，固定先手时 naive 胜票差 theta = 0.533、z = 36.9 —— 完全是位次造成的假阳性。
- **数据源**：自建搜索服务日志（query → 曝光位次 → 点击）、GA4 `search`/`select_item` 事件、Shopify 商品元数据的适用月龄属性。
- **决策动作**：上线团队混排前加两道门控 —— 首位按会话随机（A/A 实测 theta = 0.0015、z = 0.10，假阳性消除）+ team-draft 隐含偏好计分与 first-click 计分同号才判优。8,000 次会话实测月龄版净差 +0.0462（z = 3.2），team-draft 口径 +0.0939（z = 3.7）。
- **可核对量级**：first-click 口径达 95% 置信需约 7,187 会话，team-draft 口径只需 1,743 会话（每会话产出多条隐含偏好对比，方差更低）。

**场景 2：TikTok Shop 商城「猜你喜欢」推荐位的 A/A 校准门控**

- **业务问题**：达人页与商城推荐位日均会话约 3,000–8,000，分组 A/B 的 MDE 压不到 5%；团队想用混排提灵敏度，但没先建 A/A 基线，历史 3 次"胜出"结论里有 1 次是位次偏差。
- **数据源**：抖店罗盘推荐位曝光/点击明细（含位次）、巨量千川投放日志。
- **决策动作**：每次上新排序器前用同版本自对打 8,000 会话，|z| < 1.96 才允许开正式混排；不通过则回查插队规则与首位随机化。S 级大促窗口前只允许通过 A/A 的排序器进混排队列。

**三轨验证** | 成本轨：混排器 + 首位随机化 + A/A 门控约 4 人日开发，A/A 常态跑占用 8,000 会话（约 2 天流量），月均维护 3 小时（约 900 元/月） | 合规轨：只改变同一 query 下的展示顺序，不改动价格与功效宣称，避免触发 TikTok Shop《电商经营者规范》对 manipulative ranking 与误导展示的条款；独立站侧留存实验分组与位次日志备审计，不新增个人数据采集 | 风险轨：点击代理指标与成交/复购不同向（概率 25%，判优后仍需分组 A/B 验证 GMV）；两条列表重叠度过高使决策会话不足（概率 15%，要求重叠率 ≤60% 再开）；首位随机化开关上线后未生效导致持续假阳性（概率 10%，以 A/A 的 |z| < 1.96 为硬门控）

## ③ 代码模板

```python
"""Ranking Interleaving AB（排序交叉实验 · Team-Draft 计分与首位随机化）— Python 标准库实现。

Team-Draft Interleaving：每轮两队各取 K 个未出现item（展示数量对称），但块状插入让先手队
恒占 1-3 位。两套计分口径并列：
  first-click —— 首点item所属队 +1（对位次最敏感）；
  team-draft  —— 首点队 +1，再按「被点item之上被跳过的对方item数 × 0.5」加隐含偏好分。
先跑固定先手的 A/A 量出结构性假阳性，再跑随机首位的 A/A 校验，最后 A/B 判优。
"""
import math
import random
import statistics

POSITION_ATTENTION = [1.00, 0.78, 0.64, 0.54, 0.46, 0.40, 0.35, 0.30, 0.26, 0.22, 0.19, 0.16]
ITEMS = 30
K = 3                       # team-draft 每轮每队取的item数
MAX_DEPTH = 12
IMPLIED_CREDIT = 0.5        # 被点item之上、对方每条item的隐含偏好分


def make_item_quality(seed=17):
    """商品点击吸引力 p_item（母婴 listing 站内搜索的近似点击倾向）。"""
    rng = random.Random(seed)
    return [round(min(max(rng.gauss(0.11, 0.05), 0.02), 0.30), 4) for _ in range(ITEMS)]


def make_ranking(quality, noise, seed):
    """排序 = 真实吸引力 + 排序器噪声；噪声越大排序越差。"""
    rng = random.Random(seed)
    scored = sorted(((quality[i] + rng.gauss(0.0, noise), i) for i in range(len(quality))),
                    key=lambda t: (-t[0], t[1]))
    return [i for _, i in scored]


def team_draft_interleave(rank_a, rank_b, a_first):
    """两队轮流各取 K 个未出现item，返回 [(item, 队伍), ...]；a_first 决定谁占 1-3 位。"""
    teams = (0, 1) if a_first else (1, 0)
    ranks = (rank_a, rank_b)
    listing, seen, ptr = [], set(), [0, 0]
    while len(listing) < MAX_DEPTH and ptr[0] < len(rank_a) and ptr[1] < len(rank_b):
        for team in teams:
            taken = 0
            while taken < K and ptr[team] < len(ranks[team]):
                item = ranks[team][ptr[team]]
                ptr[team] += 1
                if item not in seen:
                    seen.add(item)
                    listing.append((item, team))
                    taken += 1
    return listing


def run_sessions(quality, rank_a, rank_b, sessions, seed, randomize_head=False):
    """每会话产出一条点击记录 (首点队, 该点之上两队各自条数)；无点击会话记 None。"""
    rng = random.Random(seed)
    events = []
    for _ in range(sessions):
        a_first = rng.random() < 0.5 if randomize_head else True
        listing = team_draft_interleave(rank_a, rank_b, a_first)
        for pos, (item, team) in enumerate(listing):
            if rng.random() < quality[item] * POSITION_ATTENTION[min(pos, MAX_DEPTH - 1)]:
                above = [sum(1 for _, t in listing[:pos] if t == q) for q in (0, 1)]
                events.append((team, above))
                break
        else:
            events.append(None)
    return events


def score_events(events):
    """并列两套口径的胜率差 theta 与 z。"""
    clicked = [e for e in events if e is not None]
    n = len(clicked)
    wins = [sum(1 for team, _ in clicked if team == t) for t in (0, 1)]
    theta_first = (wins[0] - wins[1]) / n
    z_first = (wins[0] - wins[1]) / math.sqrt(n)
    diffs = []
    for team, above in clicked:
        other = 1 - team
        # 隐含偏好：被点item胜过它之上被跳过的对方item，加分归被点队
        credit = 1.0 + IMPLIED_CREDIT * above[other]
        diffs.append(credit if team == 0 else -credit)
    mean = statistics.mean(diffs)
    se = statistics.stdev(diffs) / math.sqrt(n) if n > 1 else float("inf")
    return {"n": n, "wins": wins, "theta_first": theta_first, "z_first": z_first,
            "theta_draft": mean, "z_draft": mean / se if se else 0.0}


def main() -> None:
    quality = make_item_quality()
    rank_good = make_ranking(quality, noise=0.008, seed=111)   # 新排序模型（队 0）
    rank_bad = make_ranking(quality, noise=0.045, seed=222)    # 线上基线（队 1）
    sessions = 8000

    aa_fixed = score_events(run_sessions(quality, rank_good, rank_good, sessions, seed=333))
    aa_rand = score_events(run_sessions(quality, rank_good, rank_good, sessions, seed=555,
                                       randomize_head=True))
    ab = score_events(run_sessions(quality, rank_good, rank_bad, sessions, seed=444,
                                   randomize_head=True))
    need_first = math.ceil((2 * 1.96 / abs(ab["theta_first"])) ** 2)
    need_draft = math.ceil((2 * 1.96 / abs(ab["theta_draft"])) ** 2) if ab["theta_draft"] else float("inf")

    assert aa_fixed["z_first"] > 5 and aa_fixed["theta_first"] > 0.3, "固定先手的 A/A 应显著假阳性"
    assert abs(aa_rand["z_first"]) < 1.96 and abs(aa_rand["z_draft"]) < 1.96, "随机首位的 A/A 两口径均不应显著"
    assert ab["z_first"] > 1.96 and ab["z_draft"] > 1.96, "A/B 两口径均应显著"
    assert ab["theta_first"] > 0 and ab["theta_draft"] > 0, "两口径应同向指向 good 列表"
    assert need_first < sessions and need_draft < sessions

    print({"AA_fixed_head": {"theta_first": round(aa_fixed["theta_first"], 4), "z_first": round(aa_fixed["z_first"], 1),
                             "theta_draft": round(aa_fixed["theta_draft"], 4), "z_draft": round(aa_fixed["z_draft"], 1)},
           "AA_random_head": {"theta_first": round(aa_rand["theta_first"], 4), "z_first": round(aa_rand["z_first"], 2),
                              "theta_draft": round(aa_rand["theta_draft"], 4), "z_draft": round(aa_rand["z_draft"], 2)},
           "AB_random_head": {"wins_good_vs_bad": ab["wins"], "theta_first": round(ab["theta_first"], 4),
                              "z_first": round(ab["z_first"], 1), "theta_draft": round(ab["theta_draft"], 4),
                              "z_draft": round(ab["z_draft"], 1)}})
    print(f"固定先手 A/A 假阳性 z={aa_fixed['z_first']:.0f} → 随机首位后 z={aa_rand['z_first']:.2f}；"
          f"A/B 净差 first-click {ab['theta_first']:+.4f} / team-draft {ab['theta_draft']:+.4f}，"
          f"达 95% 置信需 {need_first:,} / {need_draft:,} 会话")
    print("[✓] Skill-Ranking-Interleaving-AB 测试通过")


if __name__ == "__main__":
    main()
```

## ④ 技能关联

- **前置（prerequisite）**：[[Skill-Power-Analysis-Sample-Size]] — 混排的灵敏度优势要用样本量对比说明
- **可组合（combinable）**：[[Skill-Position-Bias-Debiasing-Rec]] — 靠点击判优必须先消除位次偏差

## ⑤ 商业价值评估

- **ROI 预估**：省的是流量与误判。③ 实测 team-draft 口径把达显著所需会话从 7,187 降到 1,743（**样本效率 4.1 倍**），按日均 4,000 次搜索会话折算，一轮排序判优占用的流量天从 1.8 天降到 0.44 天（-76%）；同时避免位次假阳性导致的错误全量上线，单轮误上线按点击率相对损失 2%、月 GMV $120K 折算为 $2.4K/月，一季度才发现即 $7.2K（约 5.1 万元）。ROI 区间 **省约 3/4 实验流量 + 规避 $0.7 万–2.9 万/季度的误上线损失**
- **实施难度**：⭐⭐⭐（需会话内位次随机化打点 + 两套计分开关，无需新增埋点字段之外的基建）
- **优先级**：**高** — 固定先手的假阳性 z=36.9 足以把噪声排序推成全量，属于会直接造成损失的实验设计缺陷，应优先于新指标补齐
- **评估依据**：全部数字出自 ③ 同一份 8,000 会话模拟：theta_first = 0.0462 → need_first 7,187；theta_draft = 0.0939 → need_draft 1,743；比值即流量节省倍数，未额外放大
