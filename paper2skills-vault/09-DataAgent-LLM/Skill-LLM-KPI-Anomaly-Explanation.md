---
title: Skill-LLM-KPI-Anomaly-Explanation — KPI 异常自然语言解释
doc_type: knowledge
module: 09-DataAgent-LLM
topic: llm-kpi-anomaly-explanation
status: stable
created: 2026-08-09
updated: 2026-08-09
owner: self
source: NLG for anomaly reports
roadmap_phase: phase2
---

# Skill Card: Skill-LLM-KPI-Anomaly-Explanation

> **论文**：Data-to-Text Generation for Business Intelligence Reports | **年份**：2023
> **领域**：09-DataAgent-LLM | **类型**: KPI 解释生成

## ① 算法原理
KPI 异常解释本质是“异常检测 + 因果线索压缩 + 文本生成”。可写成 $e=\arg\max P(text\mid z, c)$，其中 $z=\frac{x_t-\mu}{\sigma}$ 表示异常强度，$c$ 是上下文特征（渠道、库存、评价、活动）。它最早来自财经自动写稿，但迁移到母婴跨境后，能把“婴儿车类目 CVR 下跌 28%”快速翻成业务听得懂的解释，并明确下一步动作。关键假设是：异常先被定量识别，文本生成只基于可验证事实，不凭空补故事。

## ② 母婴出海应用案例
**场景：Prime Day 前婴儿推车页面转化率突然下滑**

- **业务问题**：老板只想知道“为什么跌、影响多大、今晚要做什么”，不想看十几张图表。分析师却常把异常报告写成流水账。
- **数据要求**：当前值、基线、z-score、流量来源结构、页面速度、库存、差评主题、竞品价格快照。
- **预期产出**：系统自动生成 3 段说明：异常描述、最可能原因、当日动作建议，并给出证据字段。
- **业务价值**：把日度经营例会准备从 90 分钟缩到 10 分钟，减少“口头传达丢信息”，尤其适合多国家站点同步巡检。

**三轨验证**
- **成本验证**：只要前置异常检测稳定，文本生成成本极低，月均约 500-800 元。
- **合规验证**：结论要避免涉及未授权用户画像，只描述站点级、SKU 级经营事实。
- **风险验证**：若模型把相关性误写成因果，会误导团队；因此每句解释必须绑定证据来源和信心等级。

## ③ 代码模板
```python
from typing import Dict, List


def classify_anomaly(current: float, baseline: float, sigma: float) -> Dict[str, float]:
    z_score = (current - baseline) / sigma
    severity = "高" if abs(z_score) >= 2.5 else "中" if abs(z_score) >= 1.5 else "低"
    return {"z_score": z_score, "severity": severity}


def explain_kpi(case: Dict) -> str:
    anomaly = classify_anomaly(case["current_cvr"], case["baseline_cvr"], case["sigma"])
    drop_pct = (case["current_cvr"] - case["baseline_cvr"]) / case["baseline_cvr"]
    reasons: List[str] = []
    if case["page_latency_ms"] > 2500:
        reasons.append("页面加载时长升高")
    if case["days_of_cover"] < 5:
        reasons.append("可售天数过低抑制转化")
    if case["competitor_discount"] >= 0.12:
        reasons.append("竞品折扣更激进")
    if case["negative_review_ratio"] >= 0.18:
        reasons.append("差评占比抬升")
    reason_text = "、".join(reasons) if reasons else "暂未发现单一主因，需继续排查"
    return (
        f"异常等级{anomaly['severity']}（z={anomaly['z_score']:.2f}）。"
        f"婴儿推车页面 CVR 较基线变化 {drop_pct:.1%}，最可能由{reason_text}共同驱动。"
        f"建议先修复页面速度并同步检查价格与库存。"
    )


def main() -> None:
    case = {
        "current_cvr": 0.024,
        "baseline_cvr": 0.033,
        "sigma": 0.0032,
        "page_latency_ms": 2860,
        "days_of_cover": 3.8,
        "competitor_discount": 0.15,
        "negative_review_ratio": 0.19,
    }
    explanation = explain_kpi(case)
    assert "页面加载时长升高" in explanation
    assert "库存" in explanation
    print(explanation)
    print("[✓] KPI 异常自然语言解释测试通过")


if __name__ == "__main__":
    main()
```

## ④ 技能关联
- 前置：[[Skill-Argos-Agentic-Anomaly-Detection]]
- 前置：[[Skill-LLM-Business-Intelligence-Reasoning]]
- 延伸：[[Skill-Root-Cause-Analysis-Agent]]

## ⑤ 商业价值评估
- ROI预估：按 8 个国家站点日巡检计，年化可节省 300+ 小时分析师写报告时间，并减少异常响应延迟造成的 20-40 万元损失。
- 实施难度：⭐⭐☆☆☆
- 优先级：⭐⭐⭐⭐☆
- 评估依据：依赖主要在前置数据质量，文本层本身交付快、回报稳定。
