---
title: SemanticDQ-Semantic-Aware-Data-Quality-Monitoring
doc_type: knowledge
module: 22-数据采集工程
topic: semanticdq-semantic-aware-data-quality-monitoring
status: stable
created: 2026-08-07
updated: 2026-08-07
owner: self
source: human+ai
roadmap_phase: phase2
expert_seats:
  - AGT-045
expert_seats_source: "biz_map.role_fallback_agt（Round 39 派生：role_basis=confirmed 且 role_node 非 UNMAPPED；显式 expert_seats 优先，本批不覆盖）"
---

# Skill Card: SemanticDQ — 语义感知数据质量监控

> **论文**：SemanticDQ: Semantic-Aware Data Quality Monitoring with LLM Rule Generation（2025）

## ① 算法原理

传统 DQ 只检查字段类型和范围，SemanticDQ 让 LLM 结合 schema 业务语义自动生成语义层面规则（如"退货率不能超过 100%"、"广告花费为 0 时不应有 attributed sales"），误报减少 60%。流程：LLM 分析 schema + 业务描述 → 生成 DQ 规则 SQL → 执行引擎跑批 → 异常报告。**跨学科迁移**：把编程语言的类型推断和数据库的约束验证，升级为 LLM 驱动的业务语义理解层。关键假设：schema 描述足够清晰；LLM 生成的规则需要人工审核一轮后再自动化执行。

## ② 母婴出海应用案例

**场景A：Amazon 报表数据质量自动巡检**
- 业务问题：日销售/广告/退货/库存报表来源多、拼接链路长，经常出现口径错位或数值异常
- 典型规则：`return_rate` 在 0-1 之间；`ad_sales > 0` 时 `ad_clicks` 不应长期为 0；`inventory_on_hand < 0` 异常
- 预期产出：每日异常报告，报表异常提前到看板上线前发现
- 业务价值：减少分析师每天手动核表 1-2 小时

**三轨验证**：
- **成本**：仅增加规则生成与执行模块，不改变报表主链路
- **合规**：对内部数据做质量校验，无额外隐私风险
- **风险**：若规则过度保守会增加误报，需建立"规则审核+误报反馈"闭环

**场景B：Listing 数据完整性监控**
- 业务问题：商品标题/五点/材质/适用月龄/尺寸/合规说明字段缺漏或冲突，影响搜索与转化
- 典型规则：婴儿适龄字段不得缺失；`material=organic cotton` 时应存在认证说明；尺寸与重量需逻辑一致
- 预期产出：上架前自动门禁，减少脏数据进入前台页面
- 业务价值：降低因字段缺失导致的曝光浪费和错误决策

**三轨验证**：
- **成本**：可作为上架前自动 QA，减少人工审核
- **合规**：顺带兜住部分合规文案缺失问题
- **风险**：规则过多影响发布效率，建议按 P0/P1/P2 分层

## ③ 代码模板

```python
from __future__ import annotations
from dataclasses import dataclass
from typing import Dict, List

@dataclass
class DQRule:
    field: str; rule_name: str; description: str

class SemanticRuleGenerator:
    def generate(self, schema_description: Dict[str, str]) -> List[DQRule]:
        rules: List[DQRule] = []
        for field, desc in schema_description.items():
            lower = desc.lower()
            if "日期" in desc or "date" in lower:
                rules.append(DQRule(field, "not_future_date", f"{field} 不能晚于当前日期"))
            if "率" in desc or "rate" in lower:
                rules.append(DQRule(field, "between_0_1", f"{field} 必须在 0 到 1 之间"))
            if "价格" in desc or "price" in lower or "金额" in desc:
                rules.append(DQRule(field, "non_negative", f"{field} 不能为负数"))
            if "库存" in desc:
                rules.append(DQRule(field, "non_negative", f"{field} 不能为负库存"))
        return rules

class RuleExecutor:
    TODAY = 20260807
    def validate_row(self, row: Dict[str, float], rules: List[DQRule]) -> List[str]:
        issues: List[str] = []
        for rule in rules:
            value = row.get(rule.field)
            if value is None:
                issues.append(f"{rule.field}: 缺失")
                continue
            if rule.rule_name == "between_0_1" and not (0 <= value <= 1):
                issues.append(f"{rule.field}: 超出 0-1 范围, value={value}")
            elif rule.rule_name == "non_negative" and value < 0:
                issues.append(f"{rule.field}: 出现负值, value={value}")
            elif rule.rule_name == "not_future_date" and value > self.TODAY:
                issues.append(f"{rule.field}: 日期在未来, value={value}")
        return issues

if __name__ == "__main__":
    schema = {"birth_date": "宝宝出生日期", "return_rate": "退货率",
               "unit_price": "商品价格", "inventory_on_hand": "可售库存"}
    rows = [
        {"birth_date": 20250701, "return_rate": 0.08, "unit_price": 39.9, "inventory_on_hand": 120},
        {"birth_date": 20270801, "return_rate": 1.20, "unit_price": 39.9, "inventory_on_hand": -5},
    ]
    gen = SemanticRuleGenerator()
    exe = RuleExecutor()
    rules = gen.generate(schema)
    issues_row2 = []
    for i, row in enumerate(rows, 1):
        issues = exe.validate_row(row, rules)
        print(f"Row {i}: {'通过' if not issues else '异常 -> ' + '; '.join(issues)}")
        if i == 2:
            issues_row2 = issues
    assert any("birth_date" in x for x in issues_row2)
    assert any("return_rate" in x for x in issues_row2)
    assert any("inventory_on_hand" in x for x in issues_row2)
    print("[✓] SemanticDQ 语义质检测试通过")
```

## ④ 技能关联

- 前置技能：[[Skill-VOC-Supply-Chain-Signal-Bridge]]、[[Skill-Automated-Causal-Discovery]]
- 延伸技能：数据合约监控、Schema 漂移检测
- 可组合：[[Skill-SKU-Level-PL-Dashboard]]、[[Skill-ProRCA-Business-Analysis]]

## ⑤ 商业价值评估

- ROI预估：语义型数据错误漏检减少 50-60%，年化价值约 8-20 万元
- 实施难度：⭐⭐⭐☆☆
- 优先级评分：⭐⭐⭐⭐☆
- 评估依据：数据链路长、报表多源、Listing 更新频繁的团队应优先部署
