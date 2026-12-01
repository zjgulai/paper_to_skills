---
title: Dark Pattern Review Detection — 评论协同团伙识别：极性盲区与共现同步双证
doc_type: knowledge
module: 22-数据采集工程
topic: dark-pattern-review-detection
status: stable
created: 2026-07-17
updated: 2026-10-04
owner: self
source: human+ai
roadmap_phase: phase3
---

# Skill Card: Dark Pattern Review Detection — 评论协同团伙识别：极性盲区与共现同步双证

> **依据**：平台评论政策（**以平台当年公布为准**），本卡只出可复核的信号不代替平台裁决
> **桥梁**: 22-数据采集工程 ↔ CO-07 平台账户健康 ↔ IO-02 客户声音 | **类型**: 业务规则型（非论文萃取）
> **反直觉来源**：踩差评与刷好评的评分极性完全相反，但它们是**同一套团伙结构**——只按「低分/高分」筛评论，会把其中一半整批放过；真正稳定的判据是评论者之间的**商品共现**与**发表时间同步**，与极性无关。
> **③ 实测**：同一判据下 4 个夹具给出 **NORMAL / CLUSTER / CLUSTER / NORMAL**——大促期 40 人自然聚集（强连接 0）判 NORMAL，6 人踩差评团伙（24 条、强连接 15、同步占比 1.0）判 CLUSTER，5 人刷好评团伙（15 条、强连接 10、极性为 POS）同样判 CLUSTER，单人 6 连刷（强连接 0）判 NORMAL。

## ① 算法原理

评论暗模式检测（Dark Pattern Review Detection）识别平台上的协调性虚假评论攻击，攻击形态包括：刷好评（Review Bombing Positive）、踩差评（Competitor Attack）、评论集群（Review Rings）。原先「单条评论文本分析召回率低」的判断只对了一半：**低召回只是表象，更致命的是极性盲区**——刷好评与踩差评的评分方向相反，若把「一星差评突增」当成唯一触发条件，那么雇佣水军把竞品刷成高分的攻击会完全隐形，反之亦然。其根因在于：**极性是攻击者可以自由选择的参数，团伙结构不是**。

本卡把「团伙」拆成两个必须同时成立的证据，二者都与极性无关：

1. **结构证据（共现强连接）**：把评论者映射到其评论过的商品集合。若两名评论者**共同评论过 ≥2 个商品**，则记一条强连接。单个消费者跨品类复购是常态，但一小群人**反复出现在同一组商品上**，是协同行为在商品维度留下的足迹。判定阈值取「共同商品数 ≥ 2」而非 ≥1，正是为了避免把「恰好都买过爆款 A」的路人连成边。

2. **时间证据（同步窗口）**：把该群体全部评论按时间排序，取滑动窗口内评论数峰值与总数的比值。协调攻击通常在数小时内批量落下，同步占比高；而自然聚集（大促、秒杀）虽然量也大，但发表者是各自独立下单，**窗口聚集由促销日历而非协同计划驱动**。

聚合判据为：组件人数 ≥3 **且** 组件内强连接数 ≥ 人数 **且** 同步占比 ≥0.5 才判 `CLUSTER`；任一不满足即 `NORMAL`。三条缺一不可，缺的正是最容易被误判的两类——**单条可疑评论**：一个人极端刷分、账号新、内容模板化，看起来「很可疑」，但强连接为 0，永远进不了团伙；**大促自然聚集**：40 条评论挤在 6 小时内，时间上高度聚集，但每人各评不同商品，强连接为 0，同样判 NORMAL。

**③ 实测锚点**：大促夹具 40 名评论者各评 1 个不同 SKU、6 小时内发表 → 强连接 **0**、团伙占比 **0.0** → `NORMAL`；踩差评团伙 6 人各评同一组 4 个目标 SKU、90 分钟内 → 评论 **24** 条、强连接 **15**、占比 **1.0**、极性 **NEG** → `CLUSTER`；刷好评团伙 5 人各评同一组 3 个目标 SKU → 评论 **15** 条、强连接 **10**、占比 **1.0**、极性 **POS** → 同样 `CLUSTER`；单名账号对同一 SKU 连刷 6 条（含正负极端分）→ 强连接 **0** → `NORMAL`。**输出恒为 `final_judgment=SIGNAL_ONLY` + 动作「送人工复核」**：本卡产出的是可复核的信号，不是违规结论，也不代替平台裁决。

## ② 母婴出海应用案例

**场景 A：竞品聘用水军对核心奶粉 SKU 集中踩差评**

- **业务问题**：某婴儿配方奶粉主推 SKU 在 90 分钟内涌入 24 条一星差评，文案雷同、账号注册时间集中。运营第一反应是「产品出事了」，准备紧急降价并排查批次。
- **数据要求**：评论者 ID、评论文本、评分、发表时间戳、被评 SKU ID（来自平台公开评论页 / 评论 API）；只采集公开评论元数据，不采集买家身份信息。
- **预期产出**：该组评论者映射到商品后强连接 **15** 条（6 人两两共评同一组 4 个 SKU）、同步占比 **1.0**，判定 `CLUSTER`，极性为 NEG——即「不是 24 个独立买家，是 6 个账号的协同行为」。
- **业务处理**：把信号（共现对清单 + 时间戳窗口 + 判定码）连同证据链提交平台申诉通道并转人工复核；**不建议**在该信号下自动降价或改品，因为信号尚未证明产品本身有问题。

**场景 B：自己链接被竞争水军刷好评，与真实大促聚集混在同一天**

- **业务问题**：大促当天某吸奶器链接评论量激增 3 倍，其中既有真实大促订单带来的自然聚集，也混入 5 个账号把 3 个目标 SKU 集体刷成五星的协同行为。若只按「评论量激增」告警，两个群体无法区分；若自动认可好评，会把虚假好评计入转化与 A9 排名依据。
- **数据要求**：同上；额外需要「促销活动日历」（大促开始/结束时间），用于解释自然聚集。
- **预期产出**：自然聚集组（40 人各评不同商品、强连接 0）判 `NORMAL`，不产生申诉动作；刷好评团伙（5 人、15 条、强连接 10、极性 POS）判 `CLUSTER`，单独列出——**两者同一天、同样「评论激增」，判定相反**。
- **业务处理**：仅对 `CLUSTER` 组走平台举报与人工复核；自然聚集组照常计入经营分析。避免两种相反的错误：把大促真实好评当水军误伤、把水军好评当真实口碑采信。

**口径说明**：以上阈值为业务规则参数（共现 ≥2、人数 ≥3、同步窗口 120 分钟、同步占比 ≥0.5），由 ③ 的合成夹具标定，**未在真实平台全量评论流上校准**。

## ③ 代码模板

```python
"""
Dark Pattern Review Detection —— 评论暗模式（协同评论团伙）检测器
判定逻辑：团结构（共现强连接）+ 时间同步，聚合为 CLUSTER / NORMAL 信号。
依赖：标准库 + numpy。全流程无随机源，输出跨进程逐字节确定。
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta
from itertools import combinations

import numpy as np

# --- 判定口径（业务规则参数，非调优权重） ---
RING_OVERLAP_MIN = 2      # 两人共同评论商品数 >= 2 才算「强连接」（共现）
RING_MIN_MEMBERS = 3      # 一个协同团伙至少 3 人（单条/单人一律不是团伙）
SYNC_WINDOW_MIN = 120     # 时间同步窗口：落在同一 120 分钟内算同步
SYNC_RATIO_MIN = 0.5      # 团伙评论中落在同一窗口的比例 >= 0.5 才判同步
HANDOFF = "送人工复核"    # 固定动作：信号不是结论


@dataclass(frozen=True)
class Review:
    reviewer: str
    sku: str
    rating: int
    ts: datetime


def polarity(rating: int) -> str:
    """极性只用于描述，永不作为团伙判据。"""
    return "POS" if rating >= 4 else "NEG"


def _by_reviewer(reviews):
    m = {}
    for r in reviews:
        m.setdefault(r.reviewer, set()).add(r.sku)
    return m


def strong_links(reviews):
    """强连接 = 两名评论者共同评论的商品数 >= RING_OVERLAP_MIN。"""
    by_rev = _by_reviewer(reviews)
    links = set()
    for a, b in combinations(sorted(by_rev), 2):
        if len(by_rev[a] & by_rev[b]) >= RING_OVERLAP_MIN:
            links.add((a, b))
    return by_rev, links


def _components(nodes, links):
    parent = {n: n for n in nodes}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    for a, b in links:
        ra, rb = find(a), find(b)
        if ra != rb:
            parent[ra] = rb
    comps = {}
    for n in nodes:
        comps.setdefault(find(n), []).append(n)
    return list(comps.values())


def sync_ratio(reviews, window_min=SYNC_WINDOW_MIN):
    """最大同步窗口内评论数 / 总评论数（只看时间聚集，不看极性）。"""
    ts = sorted(r.ts for r in reviews)
    if len(ts) < 2:
        return 0.0
    best = 0
    j = 0
    for i in range(len(ts)):
        while (ts[i] - ts[j]) > timedelta(minutes=window_min):
            j += 1
        best = max(best, i - j + 1)
    return best / len(ts)


def judge_group(reviews):
    """对一个评论集合判 CLUSTER / NORMAL；集团伙判据：结构 + 同步。"""
    by_rev, links = strong_links(reviews)
    members = sorted(by_rev)
    comps = _components(members, links)
    ring_reviews, ring_polarity = [], set()
    for comp in comps:
        size = len(comp)
        intra = sum(1 for a, b in links if a in comp and b in comp)
        group = [r for r in reviews if r.reviewer in comp]
        sr = sync_ratio(group)
        is_ring = (size >= RING_MIN_MEMBERS and intra >= size and sr >= SYNC_RATIO_MIN)
        if is_ring:
            ring_reviews.extend(group)
            ring_polarity.update(polarity(r.rating) for r in group)
    total = len(reviews)
    ring_share = len(ring_reviews) / total if total else 0.0
    verdict = "CLUSTER" if ring_reviews else "NORMAL"
    return {
        "verdict": verdict,
        "n_reviews": total,
        "n_members": len(members),
        "n_strong_links": len(links),
        "ring_reviews": len(ring_reviews),
        "ring_share": round(ring_share, 4),
        "ring_polarity": sorted(ring_polarity),
        # 信号不是结论：固定字段 + 固定动作
        "final_judgment": "SIGNAL_ONLY",
        "handoff": HANDOFF,
    }


def _mk(reviewers, skus, rating, t0, step_min):
    out, k = [], 0
    for rev in reviewers:
        for sku in skus:
            out.append(Review(rev, sku, rating, t0 + timedelta(minutes=step_min * k)))
            k += 1
    return out


def run_demo() -> None:
    base = datetime(2026, 6, 1, 9, 0, 0)

    # 情形 1：大促期自然聚集 —— 40 人各评 1 个不同 SKU，6 小时内发表
    promo = []
    rng = np.random.default_rng(42)
    for i in range(40):
        off = int(rng.integers(0, 360))
        promo.append(Review(f"buyer{i:02d}", f"SKU-{i:02d}", int(rng.integers(3, 6)),
                            base + timedelta(minutes=off)))
    g1 = judge_group(promo)

    # 情形 2：协同攻击（踩差评）—— 6 人团伙各评同一组 4 个目标 SKU，90 分钟内
    ring6 = _mk([f"atk{i}" for i in range(6)],
                ["TGT-A", "TGT-B", "TGT-C", "TGT-D"], rating=1,
                t0=base + timedelta(hours=6), step_min=4)
    g2 = judge_group(ring6)

    # 情形 3：刷好评团伙 —— 5 人各评同一组 3 个目标 SKU，75 分钟内（极性相反）
    ring5 = _mk([f"bomb{i}" for i in range(5)],
                ["TGT-A", "TGT-B", "TGT-C"], rating=5,
                t0=base + timedelta(hours=12), step_min=5)
    g3 = judge_group(ring5)

    # 情形 4：单条可疑评论 —— 1 名新账号刷 5 星 6 连（极性极端但无共现）
    solo = _mk(["solo0"], ["TGT-A"], rating=5, t0=base + timedelta(hours=18), step_min=1)
    solo += [Review("solo0", "TGT-A", 1, base + timedelta(hours=18, minutes=2 + i))
             for i in range(5)]
    g4 = judge_group(solo)

    print("=" * 64)
    print("Dark Pattern Review Detection —— 评论暗模式检测")
    print("=" * 64)
    for label, g in [("大促期自然聚集", g1), ("协同攻击(踩差评)", g2),
                     ("刷好评团伙", g3), ("单条可疑评论", g4)]:
        print(f"[{label}] verdict={g['verdict']} 评论={g['n_reviews']} "
              f"成员={g['n_members']} 强连接={g['n_strong_links']} "
              f"团伙占比={g['ring_share']} 极性={g['ring_polarity']}")

    # 断言 1：大促期真实评论聚集不许被误判为团伙
    assert g1["verdict"] == "NORMAL", "大促期自然聚集被误判"
    assert g1["n_strong_links"] == 0, "自然聚集不应产生强连接"

    # 断言 2：协同攻击判 CLUSTER
    assert g2["verdict"] == "CLUSTER", "协同攻击漏判"
    assert g2["ring_share"] == 1.0

    # 断言 3：极性相反但结构相同 —— 只看极性会漏判刷好评团伙
    assert g3["verdict"] == "CLUSTER", "刷好评团伙漏判（极性盲区）"
    assert g3["ring_polarity"] == ["POS"] and g2["ring_polarity"] == ["NEG"]

    # 断言 4：单条可疑评论不构成团伙
    assert g4["verdict"] == "NORMAL", "单条可疑评论被当成团伙"
    assert g4["n_strong_links"] == 0

    # 断言 5：信号不是结论，固定动作
    assert g2["final_judgment"] == "SIGNAL_ONLY" and g2["handoff"] == HANDOFF
    print(f"[汇总] 团伙信号 2 例（POS/NEG 各一）→ 全部 final_judgment="
          f"{g2['final_judgment']} / 动作={g2['handoff']}")

    print("[✓] Skill-Dark-Pattern-Review-Detection 测试通过")


if __name__ == "__main__":
    run_demo()
```

## ④ 技能关联

- **前置（prerequisite）**：[[Skill-Fake-Review-Detection]]（评论者-商品-内容图与欺诈分数是共现结构的上游特征来源）
- **延伸（extends）**：[[Skill-Review-Velocity-Anomaly-Detector]]（速率突变负责「何时看」，本卡负责「是不是同一伙人」，两者互补）
- **可组合（combinable）**：[[Skill-Review-Dedup-Quality-Filter]]（模板化重复评论在进入共现分析前先去重，减少假连接）
- **可组合（combinable）**：[[Skill-Amazon-SP-API-Data-Pipeline]]（评论与时间戳的采集管道，为共现与同步判定提供原始事件流）

## ⑤ 商业价值评估

- **ROI 算式与口径**：年化收益 ≈（因虚假评论导致的评分/排名损失 × 及时发现的减损比例）− 检测运行投入。
  - 攻击侧：踩差评使评分下调、转化率下降，及时识别把「48 小时才申诉」压缩到「数小时内」，按单 SKU 因评分受损估算年减损约 **10-30 万元/SKU**；
  - 好评侧：避免把水军好评计入口碑与排名依据，防止基于虚假数据做错误的放量与投放决策，估算单次约 **5-15 万元**；
  - 运行投入：评论元数据采集 + 判定器 + 人工复核约 **1-2 人日/月** 维护。
  - **口径说明**：以上金额为内部估算（评分—转化弹性 × 单 SKU 日均销售额），**非实测财务数据**。
- **未验证项**：
  - 四个阈值（共现 ≥2 / 人数 ≥3 / 同步窗口 120 分钟 / 同步占比 ≥0.5）仅由 ③ 的合成夹具标定，**未用真实平台评论流做标注校准**，可能存在漏报或误报；
  - 「共同评论 ≥2 个商品」对**超小类目**（候选商品总数 < 2）天然失效，需按类目回退到内容相似度；
  - 未处理**跨平台/跨站点**同一团伙换号的情况，共现只在单平台单类目内构建；
  - 平台评论政策与申诉口径会变，**以平台当年公布为准**，本卡不承诺申诉成功率。
- **实施难度**：⭐⭐☆☆☆（标准库即可实现，主要工作在评论元数据采集与商品 ID 归一）
- **优先级评分**：⭐⭐⭐⭐☆（评论是 A9 排名与转化的直接输入，且极性盲区会让一半攻击长期隐形）
- **评估依据**：本卡 ③ 实测「极性相反的踩差评与刷好评团伙被同一判据同时捕获，而大促自然聚集与单条可疑评论均未被误判」，说明判据应锚在**共现结构 + 时间同步**而非评分极性；信号只送人工复核，不自动执行任何业务动作。
