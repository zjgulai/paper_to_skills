---
title: LLM-Financial-Anomaly-Root-Cause-Analysis
doc_type: knowledge
module: 23-运营财务
topic: llm-powered-financial-anomaly-root-cause-analysis
status: stable
created: 2026-08-07
updated: 2026-08-07
owner: self
source: human+ai
roadmap_phase: phase2
expert_seats:
  - AGT-003
expert_seats_source: "biz_map.role_fallback_agt（Round 39 派生：role_basis=confirmed 且 role_node 非 UNMAPPED；显式 expert_seats 优先，本批不覆盖）"
---

# Skill Card: LLM 驱动的财务异常根因归因

> **论文**：LLM-Powered Root Cause Analysis for Financial Anomaly Detection in E-commerce Operations（2025）

## ① 算法原理

三层流水线：Layer 1 = 统计异常检测（IsolationForest/Prophet 残差）识别"有没有异常"；Layer 2 = 规则库组织业务证据判断"最可能为什么"；Layer 3 = LLM Chain-of-Thought 生成可读根因报告和行动建议。相比单纯的统计模型，这种架构把异常检测从"一个红点"升级成"可执行诊断报告"。**跨学科迁移**：把医疗诊断的"症状→分层推理→处方"流程迁移到电商运营财务。关键假设：统计基线稳定；规则库覆盖主要业务关联；LLM 推理需要有原始证据锚定。

## ② 母婴出海应用案例

**场景A：FBA 费用突增根因分析**
- 业务问题：周度 P&L 显示 FBA fulfilment fee 突然上涨 38%，需快速区分平台调价/尺寸分层上移/包装变更/listing 合并
- 数据要求：FBA 费用时序、oversize 占比、体积重量、入仓区域、退货回流率
- 预期产出：根因排序与验证建议，单次排查由 2-4 小时缩到 20-30 分钟
- 业务价值：财务分析师手工排查时间减少约 70%

**三轨验证**：
- **成本**：减少人工交叉查报表时间，单次约 3-6 人天实施
- **合规**：基于内部财务和经营数据，不涉及用户隐私
- **风险**：若基础数据口径错误，LLM 会把错误事实讲得很合理，必须先做字段校验和口径锁定

**场景B：广告 ACOS 恶化自动诊断**
- 业务问题：部分 SKU 广告 ACOS 持续走差，无法快速区分是 CPC 变贵/CVR 下滑/流量结构变差
- 数据要求：广告花费、销售额、CPC、CVR、CTR、自然单占比、库存状态、campaign 维度
- 预期产出：主因-次因-建议动作三段式报告，异常发现提前 3-7 天
- 业务价值：按月广告费 80 万元规模，年化可减少 20-50 万元低效支出

**三轨验证**：
- **成本**：适合批量 campaign 自动巡检，显著降低资深投手人肉复盘成本
- **合规**：广告与销售指标，不触碰敏感数据
- **风险**：建议把模型结论作为"诊断建议"而非自动执行，避免错误暂停核心广告

## ③ 代码模板

```python
from __future__ import annotations
from dataclasses import dataclass
from statistics import mean
from typing import Dict, List

@dataclass
class AnomalySignal:
    metric: str; baseline: float; current: float; ratio: float; is_anomaly: bool

class StatisticalAnomalyDetector:
    def detect(self, metric: str, history: List[float]) -> AnomalySignal:
        baseline = mean(history[:-1])
        current = history[-1]
        ratio = (current - baseline) / baseline if baseline else 0.0
        return AnomalySignal(metric=metric, baseline=round(baseline,2),
                             current=round(current,2), ratio=round(ratio,4),
                             is_anomaly=ratio > 0.30)

class RuleBasedAttributor:
    def attribute(self, evidence: Dict[str, float]) -> List[str]:
        reasons = []
        if evidence.get("fba_fee_change", 0) > 0.25 and evidence.get("oversize_share_change", 0) > 0.15:
            reasons.append("FBA尺寸分段上移，导致单件履约费提升")
        if evidence.get("acos_change", 0) > 0.20 and evidence.get("cvr_change", 0) < 0:
            reasons.append("广告效率恶化，点击转化变差推高 ACOS")
        if evidence.get("refund_rate_change", 0) > 0.03:
            reasons.append("退款率上升，利润被售后损失侵蚀")
        if not reasons:
            reasons.append("未匹配到强规则，建议人工复核")
        return reasons

class ReportGenerator:
    def generate(self, signal: AnomalySignal, reasons: List[str]) -> str:
        actions = {
            "FBA尺寸分段上移，导致单件履约费提升": "复核包装尺寸、申诉错误分层，检查 oversized SKU 占比。",
            "广告效率恶化，点击转化变差推高 ACOS": "下钻关键词，暂停高花费低转化词，排查详情页转化。",
            "退款率上升，利润被售后损失侵蚀": "复核退货原因，修正文案与客服话术。",
        }
        action = actions.get(reasons[0], "拉取更细粒度报表做二次分析。")
        return (f"检测到 {signal.metric} 异常：当前值 {signal.current}，"
                f"基线 {signal.baseline}，变化 {signal.ratio:.1%}。\n"
                f"最可能根因：{reasons[0]}\n建议动作：{action}")

if __name__ == "__main__":
    detector = StatisticalAnomalyDetector()
    attributor = RuleBasedAttributor()
    generator = ReportGenerator()
    signal = detector.detect("FBA Fee", [1200, 1250, 1180, 1220, 2950])
    evidence = {"fba_fee_change": 0.31, "oversize_share_change": 0.22,
                "acos_change": 0.08, "cvr_change": 0.01, "refund_rate_change": 0.01}
    reasons = attributor.attribute(evidence)
    report = generator.generate(signal, reasons)
    print(report)
    assert signal.is_anomaly is True
    assert "FBA尺寸分段上移" in reasons[0]
    print("[✓] 财务异常根因归因测试通过")
```

## ④ 技能关联

- 前置技能：[[Skill-SKU-Level-PL-Dashboard]]、[[Skill-ProRCA-Business-Analysis]]
- 延伸技能：跨域财务根因追踪、广告效率自动复盘
- 可组合：[[Skill-ROAS-Budget-Optimization]]、[[Skill-MAS-Ecommerce-Ops-Automation]]

## ⑤ 商业价值评估

- ROI预估：财务/广告异常排查人工时间压缩约 70%，年化减少 20-50 万元低效费用
- 实施难度：⭐⭐⭐☆☆
- 优先级评分：⭐⭐⭐⭐☆
- 评估依据：投放规模大、SKU 多、财务复盘压力重的团队优先级高
