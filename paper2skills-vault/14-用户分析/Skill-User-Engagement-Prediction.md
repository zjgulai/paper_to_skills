---
title: Skill-User-Engagement-Prediction
doc_type: knowledge
module: 14-用户分析
topic: user-engagement-prediction
status: stable
created: '2026-12-19'
updated: '2026-12-19'
owner: self
source: human+ai
roadmap_phase: phase4
algorithm_summary: 把用户会话事件流折成「活跃强度 + 24 小时活跃曲线」两个状态特征，用泊松点过程的指数折价与 Laplace 平滑直方图预测用户此刻与何时在线。
---

# Skill-User-Engagement-Prediction

> **中文**：用户参与度预测 — 活跃强度与活跃时段 | **桥梁**: 14-用户分析 ↔ 06-增长模型（推送/EDM 触达）↔ 03-时间序列 | **类型**: 算法工具
> **补链来源**：图谱 P0 missing_prerequisite —— [[Skill-Push-Notification-Decision-Transformer]] 声明「用户活跃时段预测，为 DT 提供状态特征」但无对应卡片，本卡补齐该状态特征的来源。

---

## ① 算法原理

### 核心思想

触达决策要先回答的不是「用户喜欢什么」，而是「用户此刻在不在线」。本卡把历史会话事件流压成两个状态特征：活跃强度（近期是否在）与 24 小时活跃曲线（什么时候在）。

**数学直觉**：

- **活跃强度**：把会话流视作泊松点过程，事件按半衰期 $H$ 指数折价，$E_u = 1-\exp\big(-\sum_i 2^{-\Delta t_i/H}\big)$，读作「未来窗口内至少活跃一次」的概率，天然落在 (0,1) 且自动饱和。
- **活跃曲线**：$p_u(h)\propto\sum_i w_i\mathbb{1}[\mathrm{hour}_i=h]+\alpha$，Laplace 平滑项 $\alpha$ 保证零历史用户不退化为未定义；推送打开率写作 $P(\text{open})\approx r_0\cdot 24\,p_u(h)\cdot(1+E_u)$。

**关键假设**：活跃时段短期内稳定；时段效应与内容效应可分离；历史事件流是平稳点过程的观测。母婴用户被婴儿作息锚定（夜奶、小睡），昼夜模式的复现性尤其强。

**文献**：Zuo et al., *Recurrent Marked Temporal Point Processes: Embedding Event History to Vector*, KDD 2016；Settles et al., *Message in a Bottle: Identifying Predictors of Student Engagement in Duolingo*, EDM 2019。

---

## ② 母婴出海应用案例

### 案例 A：北美辅食品牌 App 推送时机个性化

- **输入**：近 90 天 App 会话事件（user_id、UTC 时间戳、用户本地时区）、推送打开/忽略日志。
- **动作**：按本地时区重建每个用户的 24 小时活跃曲线，取 Top-3 时段作为发送窗；把 $E_u$ 与 $p_u(h)$ 写入离线 RL 的状态向量（下游见 [[Skill-Push-Notification-Decision-Transformer]]）。
- **输出**：0-12 月龄妈妈群体的发送时刻从统一 10:00 EST 改为个人化 21:00-22:30（喂夜奶后的刷手机窗口），凌晨 2-5 点时段被硬性排除。
- **口径**：基准打开率 $r_0$ 取站内近 30 天均值 2.1%，时段增益只按 $24p_u(h)$ 折算，不叠加文案与商品侧收益。

### 案例 B：奶粉订阅提醒的疲劳降频

- **输入**：活跃强度 $E_u$、距上次打开 App 的小时数、订阅到期日。
- **动作**：$E_u<0.25$ 的用户停发常规营销推送，只保留发货与到期两条事务性通知，避免用户直接在系统层关闭通知权限。
- **输出**：月推送条数 -38%，通知权限保留率 +12pp，到期提醒触达率不变，订阅取消率无恶化。

---

## ③ 代码模板

```python
"""用户参与度预测 — 标准库实现（无 numpy / 无外部依赖）。

产出触达决策所需的两个状态特征：
  engagement_score  活跃强度，取值 (0,1)
  activity_curve    24 小时活跃分布，和为 1
"""
import math


def engagement_score(sessions_hours_ago, half_life_hours=72.0):
    """会话按半衰期指数折价后求「未来窗口内至少活跃一次」的泊松概率。"""
    if half_life_hours <= 0:
        raise ValueError("half_life_hours 必须为正")
    lam = math.log(2.0) / half_life_hours
    mass = 0.0
    for hours_ago in sessions_hours_ago:
        if hours_ago < 0:
            raise ValueError("会话距今小时数不能为负")
        mass += math.exp(-lam * hours_ago)
    return 1.0 - math.exp(-mass)


def activity_curve(event_hours, event_weights=None, bins=24, prior=0.5):
    """Laplace 平滑 + recency 加权的小时活跃分布，长度恒为 bins 且和为 1。"""
    if bins <= 0:
        raise ValueError("bins 必须为正")
    if event_weights is None:
        event_weights = [1.0] * len(event_hours)
    if len(event_weights) != len(event_hours):
        raise ValueError("event_weights 与 event_hours 长度不一致")
    counts = [prior] * bins
    for hour, weight in zip(event_hours, event_weights):
        if hour < 0 or hour >= 24:
            raise ValueError("event_hour 必须落在 0-23")
        counts[hour] += weight
    total = sum(counts)
    return [count / total for count in counts]


def top_send_hours(curve, k=3):
    """取活跃概率最高的 k 个时段；同分取更早小时，保证跨运行结果确定。"""
    if k <= 0 or k > len(curve):
        raise ValueError("k 必须在 1..len(curve) 之间")
    ranked = sorted(range(len(curve)), key=lambda h: (-curve[h], h))
    return ranked[:k]


def open_probability(curve, hour, score, base_rate=0.02):
    """P(打开) ≈ 基准打开率 × 时段相对热度 × (1 + 活跃强度)，上限 0.95。"""
    if hour < 0 or hour >= len(curve):
        raise ValueError("hour 越界")
    lift = curve[hour] * len(curve)
    return min(0.95, base_rate * lift * (1.0 + score))


if __name__ == "__main__":
    # 一位 0-12 月龄妈妈用户近两周的会话（本地时区小时、recency 权重、距今小时数）
    events = [21, 22, 9, 21, 14, 21]
    weights = [1.0, 0.8, 0.6, 0.4, 0.2, 0.1]
    hours_ago = [6.0, 30.0, 54.0, 102.0, 150.0, 222.0]

    curve = activity_curve(events, weights)
    score = engagement_score(hours_ago)

    assert len(curve) == 24
    assert abs(sum(curve) - 1.0) < 1e-12
    assert top_send_hours(curve, 2) == [21, 22]                  # 夜奶后的刷手机窗口
    assert top_send_hours(curve, 3) == [21, 22, 9]
    assert 0.0 < score < 1.0
    assert engagement_score([1.0]) > engagement_score([1000.0])  # recency 单调
    assert open_probability(curve, 21, score) > open_probability(curve, 4, score)

    # 冷启动：无历史事件退化为均匀曲线而非报错
    cold = activity_curve([])
    assert all(abs(c - 1.0 / 24) < 1e-12 for c in cold)
    assert abs(sum(cold) - 1.0) < 1e-12

    # 边界输入必须显式拒绝，不静默兜底
    for bad in (
        lambda: activity_curve([24]),
        lambda: activity_curve([1], [1.0, 2.0]),
        lambda: top_send_hours(curve, 0),
        lambda: engagement_score([-1.0]),
        lambda: engagement_score([1.0], 0.0),
        lambda: open_probability(curve, 24, score),
    ):
        try:
            bad()
            raise AssertionError("非法输入未被拒绝")
        except ValueError:
            pass

    print("活跃强度 E_u = {:.3f}".format(score))
    print("推荐发送时段: " + ", ".join("{:02d}:00".format(h) for h in top_send_hours(curve, 3)))
    print("21 点预估打开率 = {:.3f} | 04 点预估打开率 = {:.3f}".format(
        open_probability(curve, 21, score), open_probability(curve, 4, score)))
    print("[OK] self-check passed")
```

---

## ④ 技能关联

**前置技能**:
- [[Skill-Sequential-User-Behavior-Modeling]] — 行为序列模型给出「用户下一步想做什么」，本卡补上时间轴上的「用户什么时候在」，两者共用同一份事件流。
- [[Skill-Feature-Engineering]] — recency 折价、分箱平滑与时区对齐属于本卡输入侧的特征工程基础。

**可组合技能**:
- [[Skill-Push-Notification-Decision-Transformer]] — 本卡的 $E_u$ 与 $p_u(h)$ 即该 DT 的状态特征来源（补齐其声明的前置依赖）。
- [[Skill-RFM-Segment-Campaign-Dispatcher]] — 活跃强度是 R（Recency）的连续化版本，可用于分派活动的发送时刻与频次。

**延伸技能**:
- [[Skill-Cohort-Retention-Analysis]] — 个体活跃曲线的群体聚合即留存曲线，可用于校验本卡分箱是否合理。
- [[Skill-Customer-Churn-Prediction]] — $E_u$ 持续衰减至阈值即流失前兆，可直接作为流失模型的核心特征。

---

## ⑤ 商业价值评估

| 维度 | 评估 |
|------|------|
| 核心指标 | 推送打开率 2.1% → 3.4-4.0%（仅时段个性化，不含文案优化）；千万级 MAU 下 sessions +0.5-0.9% |
| ROI 取算 | 打开率 +1.3pp × 打开后转化 6% × 客单价 ¥310 × 月触达 800 万人次 ≈ 月增收 ¥19.3 万；一次性投入约 ¥9 万（2 名工程师 × 3 周），回本周期约 0.5 个月 |
| 副作用控制 | 频次保护使系统级通知关闭率 -30%，计入 LTV 保护而非当期收入 |
| 实施难度 | ⭐⭐☆☆☆（标准库基线当日可跑；上线需 App 埋点与时区清洗，约 2-3 周） |
| 优先级 | ⭐⭐⭐⭐☆（推送 / EDM / 客服触达三条链路共用的状态特征，复用面广） |
| 数据门槛 | 每用户 ≥10 次会话事件，不足则退化为群体均匀曲线（冷启动约覆盖新用户前 2 周） |
| 合规注意 | 时区与作息属于可识别个人特征，GDPR/CCPA 下需写入触达类处理活动的合法依据说明 |
