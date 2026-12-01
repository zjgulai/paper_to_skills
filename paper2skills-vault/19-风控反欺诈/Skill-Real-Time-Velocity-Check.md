---
title: Skill-Real-Time-Velocity-Check — 实时速度特征风控
doc_type: knowledge
module: 19-风控反欺诈
topic: real-time-velocity-check
status: stable
created: 2026-08-09
updated: 2026-08-09
owner: self
source: Velocity Rules for Real-Time Fraud Prevention
roadmap_phase: phase2
---

# Skill Card: Skill-Real-Time-Velocity-Check

> **论文**：Real-Time Fraud Detection with Sliding Window Features | **年份**：2021
> **领域**：19-风控反欺诈 | **类型**: 实时规则风控

## ① 算法原理
速度特征风控关心“短时间内动作是否异常密集”。常见特征是 $v_{k,t}=\sum_{i=t-w}^{t}\mathbf{1}(event_i=k)$，即在滑动窗口 $w$ 内统计同设备、同地址、同卡 bin 的事件次数，再与阈值规则或简单模型结合。它源于支付反欺诈，迁移到母婴跨境后尤其适合识别“同一团伙 10 分钟内批量下单奶粉礼包、批量领券、批量发评价”的高频攻击。关键假设：事件流时间戳准确、实时链路低延迟。

## ② 母婴出海应用案例
**场景：限时大促中的批量领券和试单攻击**

- **业务问题**：婴儿湿巾大促开始后，多个账号在 8 分钟内用相同地址片区连续下单、立刻退款，传统日级报表根本看不到。
- **数据要求**：订单、优惠券领取、支付尝试、地址 hash、设备指纹、分钟级时间戳。
- **预期产出**：实时输出速度特征并触发“拦截 / 二次验证 / 延迟审核”，优先保护高风险促销活动。
- **业务价值**：把攻击拦截在发货前，减少营销预算浪费和仓配空转，适合大促场景。

**三轨验证**
- **成本验证**：规则引擎加 Redis/内存窗口即可起步，月均成本约 1000-2000 元。
- **合规验证**：只处理交易事件元数据，不涉及额外敏感画像；规则需进入风控策略台可审计。
- **风险验证**：热门促销会天然放大正常请求量，阈值不分活动场景会误伤正常宝妈抢购用户。

## ③ 代码模板
```python
from collections import defaultdict, deque


class VelocityChecker:
    def __init__(self, window_seconds: int, threshold: int):
        self.window_seconds = window_seconds
        self.threshold = threshold
        self.events = defaultdict(deque)

    def add_event(self, key: str, ts: int) -> int:
        queue = self.events[key]
        queue.append(ts)
        while queue and ts - queue[0] > self.window_seconds:
            queue.popleft()
        return len(queue)


def main() -> None:
    checker = VelocityChecker(window_seconds=600, threshold=4)
    address_key = "addr_hash_1"
    counts = [checker.add_event(address_key, ts) for ts in [0, 60, 120, 220, 340]]
    risk_flag = counts[-1] >= checker.threshold
    assert counts[-1] == 5
    assert risk_flag is True
    checker.add_event(address_key, 1400)
    late_count = checker.add_event(address_key, 1500)
    assert late_count < 4
    print({"burst_counts": counts, "late_count": late_count})
    print("[✓] 实时速度特征风控测试通过")


if __name__ == "__main__":
    main()
```

## ④ 技能关联
- 前置：[[Skill-Transaction-Anomaly-Detection]]
- 前置：[[Skill-Fraud-Signal-Collection]]
- 延伸：[[Skill-Cross-Border-Payment-Fraud-Detection]]

## ⑤ 商业价值评估
- ROI预估：大促期间若提前拦截 60% 的批量试单和羊毛党攻击，年化可减少 20-35 万元优惠券与物流损失。
- 实施难度：⭐⭐☆☆☆
- 优先级：⭐⭐⭐⭐⭐
- 评估依据：实现简单、对实时攻击最敏感，是风控体系里极高性价比的一层。
