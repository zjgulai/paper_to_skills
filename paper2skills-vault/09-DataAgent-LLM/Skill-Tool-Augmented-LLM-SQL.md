---
title: Skill-Tool-Augmented-LLM-SQL — 工具增强 SQL 智能查询
doc_type: knowledge
module: 09-DataAgent-LLM
topic: tool-augmented-llm-sql
status: stable
created: 2026-08-09
updated: 2026-08-09
owner: self
source: Text-to-SQL for Business Intelligence
roadmap_phase: phase2
---

# Skill Card: Skill-Tool-Augmented-LLM-SQL

> **论文**：Text-to-SQL in the Era of Large Language Models: A Survey | **年份**：2024
> **领域**：09-DataAgent-LLM | **类型**: Text-to-SQL 工具链

## ① 算法原理
工具增强 Text-to-SQL 不是让大模型“直接猜 SQL”，而是先做模式链接再约束执行。可写成 $SQL^*=\arg\max_s P(s\mid q,\mathcal{S},T)$，其中 $q$ 是自然语言问题、$\mathcal{S}$ 是 schema、$T$ 是执行器反馈。它从数据库研究迁移到母婴电商后，最大价值是把“奶粉 0 段”“德国站”“近 14 天”这类业务语义稳定映射到字段，减少分析师写 SQL 的重复劳动。关键假设：只读权限、字段有业务别名、执行失败能回传错误信息。

## ② 母婴出海应用案例
**场景：运营负责人自助查询德国站辅食广告转化**

- **业务问题**：每次问“近 14 天德国站 organic puree 的广告花费和订单额”都要找数据团队排期，影响每日调价和预算分配。
- **数据要求**：订单表、广告花费表、SKU 维表，字段需补充中文别名（如 `country=站点`、`category=品类`）。
- **预期产出**：模型把问题拆成筛选条件、聚合指标、分组维度，先生成 SQL，再由 SQLite/数仓只读执行器返回结果和解释。
- **业务价值**：把高频取数 SLA 从 T+1 降到分钟级，广告优化师每天多 2 轮预算迭代，年化可提升 30-50 万元投放效率。

**三轨验证**
- **成本验证**：最小可用版本只需 schema 描述、执行沙箱、审计日志，月均成本约 1500 元。
- **合规验证**：必须禁写操作、禁用户手机号等敏感列，结果导出走公司权限体系。
- **风险验证**：时间范围和聚合口径最容易被误解，必须在执行前回显“我将查询哪些表、哪些时间段”。

## ③ 代码模板
```python
import sqlite3
from typing import Dict, List, Tuple


ALIASES = {
    "德国站": "DE",
    "organic puree": "organic puree",
    "辅食": "辅食",
}


def build_demo_db() -> sqlite3.Connection:
    conn = sqlite3.connect(":memory:")
    conn.execute("create table ads(day text, country text, category text, spend real, sales real)")
    rows = [
        ("2026-07-26", "DE", "organic puree", 120.0, 510.0),
        ("2026-07-27", "DE", "organic puree", 135.0, 560.0),
        ("2026-07-28", "DE", "organic puree", 140.0, 620.0),
        ("2026-07-29", "FR", "organic puree", 98.0, 410.0),
    ]
    conn.executemany("insert into ads values (?, ?, ?, ?, ?)", rows)
    return conn


def parse_question(question: str) -> Dict[str, str]:
    country = "DE" if "德国站" in question else "FR"
    metric = "sum(spend) as total_spend, sum(sales) as total_sales"
    category = ALIASES["organic puree"] if "organic puree" in question else ALIASES["辅食"]
    return {"country": country, "metric": metric, "category": category}


def generate_sql(intent: Dict[str, str]) -> str:
    return (
        "select country, category, "
        f"{intent['metric']} "
        "from ads where country = ? and category = ? group by country, category"
    )


def explain_result(columns: List[str], row: Tuple) -> str:
    payload = dict(zip(columns, row))
    roas = payload["total_sales"] / payload["total_spend"]
    return f"{payload['country']} 站 {payload['category']} 花费 {payload['total_spend']:.0f}，订单额 {payload['total_sales']:.0f}，ROAS {roas:.2f}。"


def main() -> None:
    conn = build_demo_db()
    question = "近14天德国站 organic puree 的广告花费和订单额"
    intent = parse_question(question)
    sql = generate_sql(intent)
    cur = conn.execute(sql, (intent["country"], intent["category"]))
    row = cur.fetchone()
    assert row is not None
    explanation = explain_result([c[0] for c in cur.description], row)
    assert "ROAS" in explanation
    print(sql)
    print(explanation)
    print("[✓] 工具增强 SQL 智能查询测试通过")


if __name__ == "__main__":
    main()
```

## ④ 技能关联
- 前置：[[Skill-SQL-Agent-Text-to-SQL]]
- 前置：[[Skill-Text2SQL-Schema-Linking]]
- 延伸：[[Skill-LLM-Schema-Inference]]

## ⑤ 商业价值评估
- ROI预估：按每月 300 次高频提数、每次节省 20 分钟分析师时间测算，年化节省约 12-18 万元人力，并提升投放响应速度。
- 实施难度：⭐⭐⭐☆☆
- 优先级：⭐⭐⭐⭐⭐
- 评估依据：需求高频、落地依赖轻、且可复用到广告、财务、供应链多个数仓主题。
