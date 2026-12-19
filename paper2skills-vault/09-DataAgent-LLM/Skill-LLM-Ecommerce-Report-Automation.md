---
title: LLM 驱动电商经营报表自动生成 — 日报/周报零代码落地
doc_type: knowledge
module: 09-DataAgent-LLM
topic: llm-ecommerce-report-automation
status: stable
created: 2026-07-17
updated: 2026-10-04
owner: self
source: human+ai
roadmap_phase: phase1  # 2026-07/08/11 老卡无同族先例，按最保守 phase1 登记（R43）
---

# Skill Card: LLM 驱动电商经营报表自动生成 — 报表的可信度来自"数字对得回源"

> **桥梁**: 09-DataAgent-LLM ↔ 23-运营财务 ↔ SP-05 经营复盘 | **类型**: 业务规则型（非论文萃取）
> **反直觉来源**：让 LLM 写经营报表，最容易"翻车"的不是文笔，而是**数字**：
> 缺一天数据就静默按 0 累加、拿不完整的周期去和完整周期比、
> 叙述里凭空冒出一个数据块里根本没有的数。所以规则的核心是
> **对回源 + 缺口显式 + 周期一致 + 叙述禁幻觉**，而不是"叙述写得多漂亮"。

---

## ① 算法原理

### 三阶段流水线（每一步都有硬约束）

```
结构化：daily 明细 → 汇总 GMV/订单/AOV；只汇总"存在"的日期
校验：   缺失日期 → gaps（标 gap，绝不填 0）；有 gap → partial=True
叙述：   LLM 生成解读，但叙述中的每个数字必须能在数据块中找到
```

### 四条规则

1. **缺失不填 0**。缺的那天就是缺，进 `gaps` 并标 `partial=True`；
   静默按 0 累加会让日报凭空少一截收入，且读者无从分辨。
2. **部分周期必须标注**。`partial=True` 的周期不得直接与完整周期做同比/环比，
   否则"本周少一天"会被读成"本周下滑"。
3. **口径带版本**。报表携带 `kpi_version`；口径改了以后，跨期比较需注明版本，
   否则同一个"转化率"前后不是一回事。
4. **叙述禁幻觉**。LLM 生成的每句话里的数字，必须能在数据块（GMV/订单/AOV…）中找到；
   找不到即判不可回源并拦下重写，不允许凭空造数。

### 为什么"对回源"是底线

报表是决策输入。一个文笔流畅但某处数字对不回的日报，比一张粗糙但处处可核对的表格危险得多——
前者让人相信它，后者不会。

---

## ② 母婴出海应用案例

### 场景 A：节假日缺数导致的"假下滑"

**痛点**：某 Amazon 站点的广告数据在周日延迟入库。日报 Agent 把周日当 0 计入，
周报显示"本周 GMV 环比下降 14%"，团队据此加了投放。
实际只是少了一天的数据。

**做法**：`build_report` 把缺失的周日列进 `gaps` 并标 `partial=True`；
周报在展示时注明"缺 1 天，勿直接环比"，或等数据补齐后再出。

**量化产出**：把"缺数=下滑"换成"缺数=待补"；避免基于口径缺口的错误加投。

### 场景 B：LLM 叙述里的"凭空数字"

**痛点**：某周报正文写"转化率提升到 5.8%"，但数据块里根本没有 5.8% 这个数，
它是 LLM 顺着上下文"顺"出来的。运营据此调整了主图，一周后才发现没有依据。

**做法**：`ground_narrative` 校验叙述里的每个数字都能在数据块找到；
不可回源的数字（如 9999、5.8）直接拦下并让模型重写，只在能对回源时才放行。

**量化产出**：把"读起来合理"换成"数字对得回源"；凭空数字导致的误动作归零。

---

## ③ 代码模板

```python
"""电商报表自动生成：数字必须能对回源；缺失日期标 gap 不得静默填 0；部分周期必须标注；
KPI 口径带版本；叙述里出现的数字必须能在数据块中找到（防幻觉）。"""

import re


class ReportError(Exception):
    pass


def build_report(daily, expected_days, kpi_definition_version):
    """daily: {date: {"gmv": x, "orders": n}}；expected_days: 该周期应有的日期集合。"""
    if not expected_days:
        raise ReportError("周期未定义，拒出报表")
    gaps = sorted(d for d in expected_days if d not in daily)
    present = sorted(d for d in expected_days if d in daily)
    gmv = round(sum(daily[d]["gmv"] for d in present), 2)
    orders = sum(daily[d]["orders"] for d in present)
    return {"gmv": gmv, "orders": orders, "days_present": len(present),
            "days_expected": len(expected_days), "gaps": gaps, "partial": bool(gaps),
            "kpi_version": kpi_definition_version,
            "aov": round(gmv / orders, 2) if orders else None}


def ground_narrative(narrative, numbers):
    """叙述里出现的数字必须能在数据块（numbers）中找到；否则判为不可回源。"""
    allowed = {round(float(n), 6) for n in numbers}
    for tok in re.findall(r"\d+(?:\.\d+)?", narrative):
        if round(float(tok), 6) not in allowed:
            return {"ok": False, "ungrounded": tok}
    return {"ok": True}


def run_demo():
    daily = {"2026-10-01": {"gmv": 1000.0, "orders": 20},
             "2026-10-02": {"gmv": 1200.0, "orders": 24}}
    days = {"2026-10-0%d" % i for i in range(1, 4)}    # 应含 3 天，实际缺 2026-10-03

    r = build_report(daily, days, kpi_definition_version="v2")
    assert r["partial"] is True and r["gaps"] == ["2026-10-03"], "缺失日期必须标 gap，不得填 0"
    assert r["days_present"] == 2 and r["days_expected"] == 3
    assert r["gmv"] == 2200.0 and r["orders"] == 44 and r["aov"] == 50.0
    assert r["kpi_version"] == "v2"

    # 完整周期：不标 partial
    r2 = build_report(daily, {"2026-10-01", "2026-10-02"}, kpi_definition_version="v2")
    assert r2["partial"] is False and r2["gaps"] == []

    # 周期未定义 → 拒出报表
    try:
        build_report(daily, set(), kpi_definition_version="v2")
        raise AssertionError("周期未定义必须拒出报表")
    except ReportError:
        pass

    # 叙述里的数字必须可回源（防幻觉）
    nums = [r["gmv"], r["orders"], r["aov"]]
    assert ground_narrative("本周期 GMV 2200，订单 44 单", nums)["ok"] is True
    bad = ground_narrative("本周期 GMV 9999", nums)
    assert bad["ok"] is False and bad["ungrounded"] == "9999", "叙述里凭空数字必须被拦"

    print("[✓] 电商报表自动化测试通过（缺失日期标 gap 不填 0；部分周期标 partial；周期未定义拒出；"
          "GMV/订单/AOV 对回源；叙述中不可回源的数字被拦下）")


if __name__ == "__main__":
    run_demo()
```

**接真实数仓时**：`daily` 由 ETL 落库后按日期读取，`expected_days` 用日历生成；
`ground_narrative` 接在 LLM 生成之后，拦截不可回源的数字并触发重写；
报表头部固定输出 `kpi_version` 与 `gaps/partial`，供下游决定是否可比。

---

## ④ 技能关联

- **前置**：[[Skill-Agentic-ETL-Data-Pipeline]]（数据供给与落库，本卡在其上做汇总与叙述）
- **可组合**：[[Skill-Cross-System-Data-Reconciliation]]（对账保证分源数字一致，本卡的"对回源"依赖它）
- **可组合**：[[Skill-LLM-KPI-Anomaly-Explanation]]（异常解释是本卡之上的一层，须建立在可回源数字上）
- **延伸**：[[Skill-LLM-Business-Intelligence-Reasoning]]（在可信报表上加推理与建议）

---

## ⑤ 商业价值评估

- **ROI 预估**（假设性测算）：
  - 报表撰写人力：按每天 1 小时、每月 22 个工作日计，**年省约 ¥2.5~5 万人力**；
  - 缺口误判导致的错误动作：一次基于"假下滑"的加投常达千元级，`gaps/partial` 把它挡下；
  - 幻觉数字导致的返工：`ground_narrative` 在发布前拦下，避免基于错数的整轮动作；
  - **年化综合 ROI：¥4~9 万**（主要是把"看起来合理"换成"处处对得回源"）。
- **实施难度**：⭐⭐☆☆☆（三阶段流水线 + 两个校验；难在让叙述层"不许造数"成为硬门）
- **优先级**：⭐⭐⭐⭐☆（任何每天/每周出经营报表的场景都直接受益）
