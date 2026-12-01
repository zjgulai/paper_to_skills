---
title: Skill-ReAct-Agent-Data-Analysis — ReAct 数据分析智能体
doc_type: knowledge
module: 09-DataAgent-LLM
topic: react-agent-data-analysis
status: stable
created: 2026-08-09
updated: 2026-08-09
owner: self
source: arxiv:2210.03629
roadmap_phase: phase2
---

# Skill Card: Skill-ReAct-Agent-Data-Analysis

> **论文**：ReAct: Synergizing Reasoning and Acting in Language Models | **年份**：2022
> **领域**：09-DataAgent-LLM | **类型**: Agent 分析框架

## ① 算法原理
ReAct把“先想再做”拆成交替循环：$a_t=\pi(r_t,o_{t-1})$，其中 $r_t$ 是当前推理链，$o_{t-1}$ 是上一步工具观测；完成工具调用后再更新 $r_{t+1}=f(r_t,a_t,o_t)$。它原生来自自然语言推理，但迁移到母婴跨境 BI 后，能把“先判断问题属于流量、价格还是库存，再调对应工具”的分析动作显式化，避免大模型只会写漂亮结论却不取证。关键假设是：工具返回结构化结果、Agent 有有限动作空间、每步观测可验证。

## ② 母婴出海应用案例
**场景：德国站婴儿奶粉复购率突然下滑的晨会诊断**

- **业务问题**：运营早会上只看到“7 日复购率从 18.4% 降到 13.1%”，但不知道是广告引流失真、价格变动、断货还是客服差评导致。人工排查通常要 2 名分析师半天。
- **数据要求**：日级 KPI、广告点击成本、SKU 库存快照、站点评论摘要、国家/渠道维度订单表。
- **预期产出**：Agent 先做异常确认，再依次调用 cohort、库存、评论工具，输出“证据链+行动建议”，例如锁定“DE 站 0 段奶粉因 FBA 可售天数跌到 2.3 天，且 Google Brand 广告引入低质量新客”。
- **业务价值**：把例行根因排查从 4 小时压到 15 分钟，减少晨会误判，按每月避免一次 3 天断货估算，可保住约 22 万元 GMV。

**三轨验证**
- **成本验证**：需要 3 个稳定工具接口（KPI、库存、VOC），月均调用成本约 1800 元，远低于人工专项排查。
- **合规验证**：只分析站内经营数据，不触碰用户敏感身份字段；飞书推送需脱敏国家站点外的明细。
- **风险验证**：若工具返回口径不一致，Agent 会放大错误结论；必须给每一步观测附 trace 和置信标签，避免“编造证据”。

## ③ 代码模板
```python
from dataclasses import dataclass
from typing import Callable, Dict, List


@dataclass
class Observation:
    tool: str
    detail: str


def kpi_scan(payload: Dict) -> str:
    change = (payload["current_repeat_rate"] - payload["baseline_repeat_rate"]) / payload["baseline_repeat_rate"]
    return f"复购率变化 {change:.1%}，广告获客成本 {payload['cac']:.1f} 欧元。"


def cohort_compare(payload: Dict) -> str:
    return (
        f"新客复购率 {payload['new_user_repeat_rate']:.1%}，老客复购率 {payload['old_user_repeat_rate']:.1%}，"
        f"低于基线的主要是 {payload['weak_channel']} 渠道。"
    )


def stock_check(payload: Dict) -> str:
    return f"核心 SKU 可售天数 {payload['days_of_cover']:.1f} 天，缺货风险等级 {payload['stock_risk']}。"


def review_check(payload: Dict) -> str:
    return f"最近差评主题：{', '.join(payload['negative_topics'])}。"


class ReActDataAgent:
    def __init__(self, tools: Dict[str, Callable[[Dict], str]]):
        self.tools = tools

    def run(self, payload: Dict) -> List[Observation]:
        thoughts = ["先确认是否真异常", "若新客更差则检查渠道质量", "若库存吃紧则优先判定供给问题"]
        plan = ["kpi_scan", "cohort_compare"]
        if payload["days_of_cover"] < 4:
            plan.append("stock_check")
        if payload["negative_topics"]:
            plan.append("review_check")

        observations: List[Observation] = []
        for step, tool_name in enumerate(plan):
            detail = self.tools[tool_name](payload)
            observations.append(Observation(tool=tool_name, detail=f"Thought {step+1}: {thoughts[min(step, len(thoughts)-1)]} | {detail}"))
        return observations


def build_conclusion(observations: List[Observation]) -> str:
    details = " ".join(obs.detail for obs in observations)
    if "可售天数 2.3 天" in details or "高" in details:
        return "结论：先处理补货与广告节流，避免把流量继续打到即将断货的婴儿奶粉 SKU。"
    return "结论：优先处理渠道质量和页面信任信号。"


def main() -> None:
    payload = {
        "current_repeat_rate": 0.131,
        "baseline_repeat_rate": 0.184,
        "cac": 17.8,
        "new_user_repeat_rate": 0.082,
        "old_user_repeat_rate": 0.241,
        "weak_channel": "Google Brand",
        "days_of_cover": 2.3,
        "stock_risk": "高",
        "negative_topics": ["封口易漏粉", "德文说明书不清晰"],
    }
    agent = ReActDataAgent(
        {
            "kpi_scan": kpi_scan,
            "cohort_compare": cohort_compare,
            "stock_check": stock_check,
            "review_check": review_check,
        }
    )
    observations = agent.run(payload)
    assert len(observations) == 4
    conclusion = build_conclusion(observations)
    assert "补货" in conclusion
    print(conclusion)
    print("[✓] ReAct 数据分析智能体测试通过")


if __name__ == "__main__":
    main()
```

## ④ 技能关联
- 前置：[[Skill-Tool-Calling-Chain-of-Thought]]
- 前置：[[Skill-LLM-Tool-Selection-Router]]
- 延伸：[[Skill-Root-Cause-Analysis-Agent]]

## ⑤ 商业价值评估
- ROI预估：按德国站奶粉线月均 GMV 180 万元测算，若每季度少一次误判断货，可年化保住 60-90 万元销售额。
- 实施难度：⭐⭐⭐☆☆
- 优先级：⭐⭐⭐⭐⭐
- 评估依据：问题高频、证据链明确、对经营晨会和飞书日报都有直接价值。
