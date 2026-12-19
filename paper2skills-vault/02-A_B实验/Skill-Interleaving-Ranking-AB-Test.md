---
title: Interleaving for Ranking AB Test — 排序系统的交叉实验（比传统 AB 更灵敏）
doc_type: knowledge
module: 02-A_B实验
topic: interleaving-ranking-ab-test
status: stable
created: 2026-07-17
updated: 2026-12-19
owner: self
source: prod-sync
roadmap_phase: phase1  # 2026-07/08/11 老卡无同族先例，按最保守 phase1 登记（R43）
---

# Skill-Interleaving-Ranking-AB-Test

## ① 算法原理

交叉实验（Interleaving） 是评估排序/推荐系统优劣的高灵敏度在线实验方法，由 Netflix、Amazon、Spotify 等广泛应用。核心思想：将两个候选排序列表合并展示给同一用户，通过用户点击行为直接推断哪个列表更好，而非比较两组不同用户的平均行为。

## ② 母婴出海应用案例

**场景 1：独立站首页「为你推荐」信息流排序改版（月龄匹配新 LTR）**

- **业务问题**：新排序把"宝宝月龄匹配度"加进 LTR 特征，想验证是否优于线上基线。月 20 万搜索会话的独立站做传统分组 A/B，两组各要近 4,000 人才够显著，占满流量又要跑两周，期间大促排期被锁死。
- **数据源**：自建推荐服务曝光日志（模块 → 位次 → SKU → 点击）、GA4 `select_item` 事件、商品主数据（月龄段/品类）。
- **决策动作**：4,000 次混排会话即得 theta = 0.0381（新排序 832 胜 / 基线 771 胜），同效应下分组 A/B 需 3,967 人/组（合计 7,934）→ **混排省 3.0 倍流量**；判优通过后按 10% 灰度全量。
- **可核对量级**：首点平均落在第 2.9 位，说明 10 位窗口足够；达 95% 置信只需约 2,653 会话，按日均 1,300 次首页会话计，2 天出结论。

**场景 2：TikTok Shop 达人页商品卡排序**

- **业务问题**：挂车页 SKU 排序日均会话仅约 3,000，分组 A/B 的 MDE 压不到 5%，改版决策长期挂起。
- **数据源**：抖店罗盘商品卡曝光/点击明细 + 巨量千川投放日志。
- **决策动作**：用混排在小流量下先判排序方向，再用分组 A/B 验证 GMV 指标（混排只判点击偏好，不判转化）。

**三轨验证** | 成本轨：需在搜索服务里加混排器与来源打标（曝光日志多两列），后端 3 人日一次性投入，月均维护 2 小时（约 600 元/月） | 合规轨：混排只改变展示顺序、不采集新增个人信息，符合《个人信息保护法》告知-同意范围；但同一用户看到混合列表，需避免"个性化标签外泄"，展示层不带竞品比价信息 | 风险轨：点击偏好≠成交与复购（概率 30%，须用分组 A/B 二次确认 GMV）；混排改变了用户看到的价格组合，若两列表价差大会引入公平性投诉（概率 10%，限制价格带内混排）；曝光打标缺失使归因丢失（概率 12%，日志校验后再算 theta）

## ③ 代码模板

```python
"""Interleaving for Ranking AB Test（排序交叉实验）— Python 标准库实现。

Balanced interleaving：两条排序列表交替取item（跳过重复）直到用户首次点击，
点击记到该 item 来源列表头上；theta 与 z 值给出判优结论与所需样本量，
并与传统分组 A/B（比较两组点击率）所需流量对比。
"""
import math
import random
import statistics

POSITION_ATTENTION = [1.00, 0.62, 0.45, 0.34, 0.27, 0.22, 0.18, 0.15, 0.13, 0.11]
ITEMS = 24


def make_item_quality(seed=7):
    """商品点击吸引力 p_item：婴儿辅食/奶粉/用品 listing 的近似点击倾向。"""
    rng = random.Random(seed)
    return [round(min(max(rng.gauss(0.10, 0.055), 0.015), 0.30), 4) for _ in range(ITEMS)]


def make_ranking(quality, noise, seed):
    """排序 = 真实吸引力 + 排序器噪声；噪声大的排序器更差。"""
    rng = random.Random(seed)
    scored = [(quality[i] + rng.gauss(0.0, noise), i) for i in range(len(quality))]
    scored.sort(key=lambda t: (-t[0], t[1]))
    return [i for _, i in scored]


def balanced_interleave(rank_a, rank_b, first_a, max_depth=10):
    """交替取两条列表的下一个未出现item；first_a 决定首位归属（会话内随机）。"""
    out, seen = [], set()
    ia = ib = 0
    turn = 0 if first_a else 1
    while len(out) < max_depth and (ia < len(rank_a) or ib < len(rank_b)):
        src = rank_a if turn == 0 else rank_b
        ptr = [ia, ib]
        while ptr[turn] < len(src) and src[ptr[turn]] in seen:
            ptr[turn] += 1
        if ptr[turn] < len(src):
            seen.add(src[ptr[turn]])
            out.append((src[ptr[turn]], turn))
            ptr[turn] += 1
        else:
            turn = 1 - turn
            continue
        ia, ib = ptr
        turn = 1 - turn
    return out


def run_interleaving(quality, rank_a, rank_b, sessions, seed):
    rng = random.Random(seed)
    clicks = [0, 0]
    depth_used = []
    for _ in range(sessions):
        listing = balanced_interleave(rank_a, rank_b, rng.random() < 0.5)
        for pos, (item, src) in enumerate(listing):
            if rng.random() < quality[item] * POSITION_ATTENTION[min(pos, len(POSITION_ATTENTION) - 1)]:
                clicks[src] += 1
                depth_used.append(pos + 1)
                break
    n_decisive = clicks[0] + clicks[1]
    theta = (clicks[0] - clicks[1]) / n_decisive if n_decisive else 0.0
    z = (clicks[0] - clicks[1]) / math.sqrt(n_decisive) if n_decisive else 0.0
    return {"clicks": clicks, "sessions": sessions, "n_decisive": n_decisive,
            "theta": theta, "z": z, "first_click_pos": statistics.mean(depth_used)}


def run_classic_ab(quality, rank_a, rank_b, users_per_arm, seed):
    """传统分组 A/B：整屏展示一条列表，比较两组的点击率（有任何点击的比例）。"""
    rng = random.Random(seed)
    hits = []
    for rank in (rank_a, rank_b):
        hit = 0
        for _ in range(users_per_arm):
            clicked = False
            for pos, item in enumerate(rank[:len(POSITION_ATTENTION)]):
                if rng.random() < quality[item] * POSITION_ATTENTION[pos]:
                    clicked = True
                    break
            hit += 1 if clicked else 0
        hits.append(hit / users_per_arm)
    p_pool = (hits[0] + hits[1]) / 2
    se = math.sqrt(2 * p_pool * (1 - p_pool) / users_per_arm) if 0 < p_pool < 1 else 0.0
    return {"ctr_a": hits[0], "ctr_b": hits[1], "z": (hits[0] - hits[1]) / se if se else 0.0}


def sessions_for_z(theta, target_z=1.96):
    return math.ceil((target_z / abs(theta)) ** 2) if theta else float("inf")


def users_for_z(diff, p_pool, target_z=1.96):
    return math.ceil(2 * target_z ** 2 * p_pool * (1 - p_pool) / diff ** 2) if diff else float("inf")


def main() -> None:
    quality = make_item_quality()
    rank_a = make_ranking(quality, noise=0.010, seed=101)   # 新排序模型
    rank_b = make_ranking(quality, noise=0.035, seed=202)   # 线上基线
    inter = run_interleaving(quality, rank_a, rank_b, sessions=4000, seed=303)
    ab = run_classic_ab(quality, rank_a, rank_b, users_per_arm=20000, seed=404)

    need_inter = sessions_for_z(inter["theta"])
    need_ab = users_for_z(abs(ab["ctr_a"] - ab["ctr_b"]), (ab["ctr_a"] + ab["ctr_b"]) / 2)
    winner = "A(新排序)" if inter["clicks"][0] > inter["clicks"][1] else "B(基线)"

    assert inter["z"] != 0.0
    assert (inter["clicks"][0] > inter["clicks"][1]) == (ab["ctr_a"] > ab["ctr_b"]), "两种实验应给出同一胜者"
    assert need_inter < need_ab, "混排应比分组 A/B 更省流量"
    assert 1 <= inter["first_click_pos"] <= 10 and inter["n_decisive"] > 0

    print({"interleaving": {"clicks_A": inter["clicks"][0], "clicks_B": inter["clicks"][1],
                            "theta": round(inter["theta"], 4), "z": round(inter["z"], 2),
                            "first_click_pos": round(inter["first_click_pos"], 2), "sessions_needed": need_inter}})
    print({"classic_ab": {"ctr_A": round(ab["ctr_a"], 4), "ctr_B": round(ab["ctr_b"], 4),
                          "z": round(ab["z"], 2), "users_needed_per_arm": need_ab}})
    ab_total = need_ab * 2
    print(f"胜者 {winner}；混排需 {need_inter:,} 会话，分组 A/B 需 {need_ab:,} 人/组（合计 {ab_total:,}）"
          f" → 混排省流量 {ab_total / need_inter:.1f} 倍")
    print("[✓] Skill-Interleaving-Ranking-AB-Test 测试通过")


if __name__ == "__main__":
    main()
```

## ④ 技能关联

- **前置（prerequisite）**：[[Skill-AB-Experimental-Design]] — 懂分组 AB 才知混排为何省流量
- **延伸（extends）**：[[Skill-NeuralNDCG-Learning-to-Rank]] — 混排比较的正是 LTR 产出的排序

## ⑤ 商业价值评估

- **ROI 预估**：③ 实测新排序把模块点击率从 0.3828 提到 0.4043（+2.15pp，相对 +5.6%）。按点击→下单转化 3.2%、客单 $32 折算：月 6 万会话档年化 +$1.58 万，月 20 万会话档年化 +$5.28 万（约 11–38 万元）。实验侧另省 3.0 倍流量，把判优周期从 2 周压到 2 天。**影响区间 $1.6 万–5.3 万/年 GMV**
- **实施难度**：⭐⭐⭐（需混排器 + 曝光来源打标，无需新建实验平台）
- **优先级**：**高** — 小流量场景（日均会话 <5,000）下传统分组 AB 测不出排序差异，混排是唯一可行路径
- **评估依据**：③ 中混排 4,000 会话得 theta 0.0381、达显著需 2,653 会话，分组 A/B 需 3,967 人/组（合计 7,934），两者指向同一胜者；GMV 区间由同一 CTR 差按会话量两档线性外推，未做翻倍放大
