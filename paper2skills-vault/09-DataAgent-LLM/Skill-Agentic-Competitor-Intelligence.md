---
title: Agent 自动化竞品情报采集与分析 — Amazon/TikTok 全渠道监控
doc_type: knowledge
module: 09-DataAgent-LLM
topic: agentic-competitor-intelligence
status: stable
created: 2026-07-17
updated: 2026-10-04
owner: self
source: human+ai
roadmap_phase: phase1  # 2026-07/08/11 老卡无同族先例，按最保守 phase1 登记（R43）
---

# Skill Card: Agent 自动化竞品情报采集与分析 — 会采集不难，难在"什么该报警"

> **桥梁**: 09-DataAgent-LLM ↔ 13-广告分析 ↔ CO-03 渠道与平台经营 | **类型**: 工程规则型（非论文萃取）
> **反直觉来源**：竞品监控 Agent 的价值不在"抓得多"，而在**报警的准确性**。
> 把零点几个百分点的价格抖动、券前价与券后价的差、一次孤立的抓取都当成"竞品动作"报警，
> 运营很快会学会忽略所有提醒——监控就死了。所以核心是三条过滤规则与一条新鲜度规则。

---

## ① 算法原理

### 观测的键与去重

每条观测以 `(asin, field)` 为键，值带 `value / observed_at / coupon / source`。
**同值重复观测必须去重**，否则同一状态被反复写入会被误读成"持续动作"。

### 四条过滤规则（决定"什么才是事件"）

```
1) 显著性：价格变动相对幅度 < 阈值（示例 3%）→ 判 noise，不报警
2) 状态一致：券前价与券后价、不同券状态之间不可直接比 → 判 state_change，只记状态变化
3) 趋势需多次观测：方向判断至少需要 N 次观测（示例 3 次）→ 不足即 INSUFFICIENT_OBSERVATIONS
4) 新鲜度：超过 max_age 的观测判 stale，无观测判 unknown —— 都不冒充"当前值"
```

### 三条合规与治理底线

- **观测时间必须记录**：没有 `observed_at`，"这个价是什么时候的"无法回答。
- **来源必须可追溯**：跨渠道（Amazon/TikTok）结论要注明来源，避免把不同渠道混为一谈。
- **只存公开字段**：不采集/不落库个人身份信息；抓取遵守目标站点规则与频率上限。

---

## ② 母婴出海应用案例

### 场景 A：竞品调价的"噪音 vs 真动作"

**痛点**：某吸奶器竞品在 Amazon 上做日常满减，价格在 29.9~30.1 间来回抖动。
一个无阈值的监控 Agent 每天推十几条"竞品降价/涨价"，运营干脆屏蔽了通知，
结果真正的 14% 大降价（准备清仓）被一起忽略。

**做法**：设 3% 显著性与券状态一致性两道过滤；同值去重；
小抖动判 `noise` 不推送；券前价与券后价被判 `state_change` 分开记录。
大降价才触发 `alert`。

**量化产出**：每日无效提醒从十几条降到接近 0；真正的大幅调价不再被淹没。

### 场景 B：TikTok 舆情与 Amazon 价格的跨渠道对照

**痛点**：团队想在 TikTok 上看到"某竞品爆量"的信号，但一次拿到的高互动视频
被当成"该品正在起量"，实际是单条视频的历史残留，观测时间很旧。

**做法**：阅读走 `read()`，过期观测返回 `stale` 并带 `observed_at`；
方向判断走 `trend()`，至少 3 次观测才下结论。跨渠道分别记录 `source`，
不把 TikTok 的热度直接当 Amazon 销量。

**量化产出**：把"一次抓取=一个结论"换成"多次观测+新鲜度+来源"；
误判起量导致的备货/投放冒进被挡在决策之前。

---

## ③ 代码模板

```python
"""竞品监控：同值去重；涨幅低于显著性阈值不报警；券前/券后价不可跨状态比较；
单次观测不算趋势；过期快照必须标 stale，查不到返回 unknown（不是 0）。"""

MIN_REL = 0.03


class Monitor:
    def __init__(self):
        self.hist = {}   # (asin, field) -> [{value, observed_at, coupon}]

    def observe(self, asin, field, value, observed_at, coupon=None):
        seq = self.hist.setdefault((asin, field), [])
        if seq and seq[-1]["value"] == value and seq[-1]["coupon"] == coupon:
            return "duplicate"                      # 同值重复观测不产生事件
        if not seq:
            seq.append({"value": value, "observed_at": observed_at, "coupon": coupon})
            return "baseline"
        prev = seq[-1]
        seq.append({"value": value, "observed_at": observed_at, "coupon": coupon})
        if coupon != prev["coupon"]:
            return "state_change"                   # 券状态变了，价格不可直接比
        if field == "price" and prev["value"] > 0:
            rel = abs(value - prev["value"]) / prev["value"]
            return "alert" if rel >= MIN_REL else "noise"
        return "update"

    def read(self, asin, field, as_of, max_age=1):
        seq = self.hist.get((asin, field))
        if not seq:
            return {"state": "unknown", "value": None}
        last = seq[-1]
        if as_of - last["observed_at"] > max_age:
            return {"state": "stale", "value": last["value"], "observed_at": last["observed_at"]}
        return {"state": "fresh", "value": last["value"], "observed_at": last["observed_at"]}

    def trend(self, asin, field, min_obs=3):
        seq = self.hist.get((asin, field), [])
        if len(seq) < min_obs:
            return "INSUFFICIENT_OBSERVATIONS"      # 单次观测不是趋势
        vals = [s["value"] for s in seq]
        if vals[-1] > vals[0]:
            return "up"
        if vals[-1] < vals[0]:
            return "down"
        return "flat"


def run_demo():
    m = Monitor()
    assert m.observe("B001", "price", 29.9, 1) == "baseline"
    assert m.observe("B001", "price", 29.9, 1) == "duplicate", "同值重复观测应去重"
    assert m.observe("B001", "price", 30.1, 1) == "noise", "涨幅低于阈值（0.67%）应为噪声不报警"
    assert m.observe("B001", "price", 25.9, 1) == "alert", "跌幅约 14% 应报警"

    # 券状态变化：不做价格比较，只记状态变化
    m2 = Monitor()
    m2.observe("B002", "price", 40.0, 1, coupon=None)
    assert m2.observe("B002", "price", 32.0, 1, coupon="10%") == "state_change", \
        "券前价与券后价不可直接比，应判状态变化"

    # 陈旧与未知
    assert m.read("B001", "price", 5, max_age=1)["state"] == "stale"
    assert m.read("B001", "price", 2, max_age=1)["state"] == "fresh"
    assert m.read("Z999", "price", 1)["state"] == "unknown"

    # 趋势：不足 3 次观测不下方向
    m3 = Monitor()
    m3.observe("B003", "price", 10.0, 1)
    assert m3.trend("B003", "price") == "INSUFFICIENT_OBSERVATIONS", "单次观测不是趋势"
    m3.observe("B003", "price", 11.0, 2)
    m3.observe("B003", "price", 12.0, 3)
    assert m3.trend("B003", "price") == "up"

    print("[✓] 竞品监控测试通过（同值去重；涨幅<3% 判噪声不报警、14% 报警；券前券后价跨状态判 state_change；"
          "过期快照 stale、无数据 unknown（非 0）；不足 3 次观测不下趋势）")


if __name__ == "__main__":
    run_demo()
```

**接真实采集时**：`observe` 由爬虫/接口按合规频率写入，`observed_at` 用真实时间戳；
`coupon` 从页面券状态解析；报警经节流后推送到飞书/看板，`noise` 与 `duplicate` 只落库不推送；
跨渠道用不同 `source` 并在结论里注明。

---

## ④ 技能关联

- **前置**：[[Skill-LLM-Focused-Web-Crawling]]（聚焦抓取提供原始观测，本卡负责过滤与判事件）
- **可组合**：[[Skill-Data-Quality-Monitor-Alert]]（观测缺失/陈旧率是数据质量告警的直接来源）
- **可组合**：[[Skill-Agent-Observability-Tracing]]（每次 alert/state_change 入 trace，便于复盘误报）
- **延伸**：[[Skill-LLM-Review-Manipulation-Detection]]（竞品评论异常与价格动作常需联合判断）

---

## ⑤ 商业价值评估

- **ROI 预估**（假设性测算）：
  - 无效提醒导致的注意力损耗：按每天被忽略的提醒收回 30 分钟、每月省约 1 人天计，**年省约 ¥2~4 万**；
  - 漏看真实调价的机会成本：一次错过竞品清仓信号可能损失一个旺季的定价窗口；
  - 误判起量导致的冒进备货/投放：`trend()` 的多次观测门槛把这类误判挡在决策前；
  - **年化综合 ROI：¥3~8 万**（主要是把"抓得多"换成"报得准"）。
- **实施难度**：⭐⭐☆☆☆（四条规则 + 一个观测表；难在把阈值定到业务可接受）
- **优先级**：⭐⭐⭐☆☆（有竞品监控需求的运营团队；无采集链路时可后置）
