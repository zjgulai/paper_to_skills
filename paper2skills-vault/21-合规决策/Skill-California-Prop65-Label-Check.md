---
title: 加州65号提案标签合规 — 母婴产品化学物质自动检查
doc_type: knowledge
module: 21-合规决策
topic: california-prop65-label-check
status: stable
created: 2026-07-17
updated: 2026-10-02
owner: self
source: human+ai
roadmap_phase: phase3
expert_seats:
  - AGT-044
expert_seats_source: "biz_map.role_fallback_agt（Round 39 派生：role_basis=confirmed 且 role_node 非 UNMAPPED；显式 expert_seats 优先，本批不覆盖）"
---

# Skill Card: California Prop 65 Label Check — 把警告义务做成可判定的状态机

> **依据**：加州《安全饮用水和有毒物质执行法》（Proposition 65）及 2018 年 Safe Harbor 警告格式修订；
> 物质清单与安全港水平以 **OEHHA 当前公布值**为准（本卡不内置任何法定阈值数字）
> | **桥梁**: 21-合规决策 ↔ IO-08 产品准入 ↔ CO-02 商品刊登 | **类型**: 业务规则型（非论文萃取）
> **反直觉来源**：**"没有安全港水平"不是"安全"，而是"不许自动放行"**。
> OEHHA 对部分已列物质未发布 NSRL/MADL，此时任何可检出量都可能触发警告义务；
> 把它当 0 阈值直接判 PASS 是把法律风险写进了代码。

---

## ① 算法原理

### 核心思想

Prop 65 的要求可以拆成一句可判定的话：**产品是否含有加州清单上的物质，且该物质的日暴露量是否超过安全港水平**。
所以这不是模型问题，是**状态机 + 数据新鲜度**问题：

```
物质是否在清单 ─┬─ 否 → NOT_LISTED（无警告义务）
               └─ 是 → 是否有安全港水平（NSRL / MADL）
                        ├─ 无 → 可检出即 REVIEW_NO_NSRL（转法律评估，禁止自动放行）
                        └─ 有 → 暴露量 ≤ 阈值？
                                ├─ 是 → PASS
                                └─ 否 → WARN_REQUIRED（生成法定格式警告语）
横切守卫：阈值表超过 STALE_DAYS 天未更新 → 一切结论降级为 STALE_SOURCE，拒判
```

### 三个会把风险直接写进系统的实现陷阱

1. **无阈值 ≠ 无风险**。缺失 NSRL 的已列物质必须走人工，不能把 `None` 当 `0` 也不能当 `∞`。
2. **单件合格 ≠ 累积合格**。同一家庭同时使用奶瓶、辅食碗、钙片时，同一物质（典型是铅、镉）的日暴露要**相加**。
   逐 SKU 审通过的产品组合，累积占比可以超过 1.0（本卡 ③ 实测：两件各 0.6/0.7 倍安全港 → 累积 1.30）。
3. **清单会过期**。Prop 65 清单与阈值是动态更新的；判定必须携带"表版本日期"，
   超过维护窗口就 **fail closed**（全部转人工），否则系统在用一个已经不合法的阈值表放行商品。

### 输出必须是可执行的标签，不是"高风险/低风险"

`WARN_REQUIRED` 时直接产出 2018 Safe Harbor 网络产品格式警告语，
点名**触发警告的那几种物质**（不是全成分表），并带 P65Warnings 链接，可直接进刊登字段。

---

## ② 母婴出海应用案例

### 场景 A：上新批量预审（奶瓶/辅食碗/钙片/磨牙棒）

**痛点**：美国站上架前合规靠人工查清单，一个 SKU 平均 25 分钟，漏审率高；
更糟的是"平台没下架就以为没事"，直到律师函才补警告语。

**做法**：把检测报告里的物质含量（µg/单位）+ 建议使用频次换算成**日暴露量**，
进本卡状态机；`PASS` 直接放行、`WARNING_REQUIRED` 自动生成警告语写入 Listing 字段、
`REVIEW_NO_NSRL` / `STALE_SOURCE` 转合规人工队列并阻断上架。

**量化产出**：
- 审核从人工逐条查表变成**机器全量判定 + 少数转人工**，单 SKU 预审从 25 分钟降到分钟级；
- 警告语直接进刊登字段，消除"判定正确但标签没落地"的执行缺口；
- 阈值表新鲜度成为可监控指标（表过期当天全量转人工，而不是继续放行）。

### 场景 B：跨 SKU 累积暴露审查（同一婴儿家庭）

**痛点**：每个 SKU 单独审都合格，但真实使用是"奶瓶 + 米粉 + 钙片"同日叠加，
铅/镉这类**同一物质在多产品上重复出现**的情形没人管，一旦出事是全线召回。

**做法**：按品类组合（喂养器具 / 辅食 / 营养补充）建立"同日使用集"，
把同一物质在各产品上的安全港占比累加，超 1.0 的组合整体转人工评估并给出替换建议（换供应商原料或调整宣称）。

**量化产出**：把"单件合规但组合超标"从**不可见**变成可查清单，为采购换料提供明确对象而非事后救火。

---

## ③ 代码模板

```python
import datetime as dt

HAZARD_PHRASE = {
    "carcinogen": "cancer",
    "reprotoxin": "birth defects or other reproductive harm",
    "both": "cancer and birth defects or other reproductive harm",
}
STALE_DAYS = 90


def decide(exposure_ug_day, rule, as_of, table_updated):
    """单个「物质 × 产品」的警告判定。返回状态而不是布尔值——法律上"没阈值"不等于"安全"。"""
    if (as_of - table_updated).days > STALE_DAYS:
        return "STALE_SOURCE", None
    if not rule.get("listed", False):
        return "NOT_LISTED", None
    limit = rule.get("nsrl_ug_day")
    if limit is None:
        return ("REVIEW_NO_NSRL", None) if exposure_ug_day > 0 else ("PASS", None)
    if exposure_ug_day > limit:
        return "WARN_REQUIRED", exposure_ug_day / limit
    return "PASS", exposure_ug_day / limit


def build_warning(chemicals, hazard, url="www.P65Warnings.ca.gov"):
    """2018 Safe Harbor 网络产品警告格式（只点名触发警告的物质，不是全成分表）。"""
    named = ", ".join(chemicals)
    return (f"WARNING: This product can expose you to chemicals including {named}, "
            f"which is known to the State of California to cause {HAZARD_PHRASE[hazard]}. "
            f"For more information go to {url}.")


def evaluate(products, table, as_of):
    """按产品汇总判定，并把"同一家庭共享物质"的累积暴露单独算出来。"""
    table_updated = dt.date.fromisoformat(table["updated"])
    out = {}
    for sku, items in products.items():
        rows = []
        for chem in items:
            rule = table["chemicals"].get(chem["name"], {"listed": False})
            status, ratio = decide(chem["exposure_ug_day"], rule, as_of, table_updated)
            rows.append({"chemical": chem["name"], "status": status,
                         "ratio": round(ratio, 3) if ratio is not None else None,
                         "hazard": rule.get("hazard")})
        flagged = [r for r in rows if r["status"] == "WARN_REQUIRED"]
        blocked = [r for r in rows if r["status"] in ("REVIEW_NO_NSRL", "STALE_SOURCE")]
        verdict = ("BLOCKED_REVIEW" if blocked else
                   "WARNING_REQUIRED" if flagged else "CLEAN")
        out[sku] = {"verdict": verdict, "rows": rows,
                    "warning": build_warning([r["chemical"] for r in flagged],
                                             flagged[0]["hazard"] or "both") if flagged else None}
    cumulative = {}
    for r in out.values():
        for row in r["rows"]:
            if row["ratio"] is None:
                continue                       # 无阈值/未列物质不参与累积计算，另走人工
            cumulative[row["chemical"]] = cumulative.get(row["chemical"], 0.0) + row["ratio"]
    return out, cumulative


def run_demo():
    # 表内数值全部是**测试夹具**，只为验证状态机逻辑；合规判定必须加载 OEHHA 当前公布值
    table = {
        "updated": "2026-09-20",
        "chemicals": {
            "Lead":       {"listed": True, "hazard": "reprotoxin", "nsrl_ug_day": 0.5},
            "Cadmium":    {"listed": True, "hazard": "carcinogen", "nsrl_ug_day": 4.99},
            "Acrylamide": {"listed": True, "hazard": "carcinogen", "nsrl_ug_day": 0.12},
            "DEHP":       {"listed": True, "hazard": "both", "nsrl_ug_day": None},
            "Silica":     {"listed": False, "hazard": None, "nsrl_ug_day": None},
        },
    }
    as_of = dt.date(2026, 10, 2)
    products = {
        "SKU-bottle":  [{"name": "Lead", "exposure_ug_day": 0.30}, {"name": "Silica", "exposure_ug_day": 90.0}],
        "SKU-formula": [{"name": "Lead", "exposure_ug_day": 0.35}, {"name": "Cadmium", "exposure_ug_day": 1.20}],
        "SKU-teether": [{"name": "DEHP", "exposure_ug_day": 0.02}],
        "SKU-powder":  [{"name": "Acrylamide", "exposure_ug_day": 0.20}],
    }
    res, cum = evaluate(products, table, as_of)
    assert res["SKU-bottle"]["verdict"] == "CLEAN", "单件低于阈值应判合格"
    assert res["SKU-teether"]["verdict"] == "BLOCKED_REVIEW", "无安全港水平的已列物质不得自动放行"
    assert res["SKU-powder"]["verdict"] == "WARNING_REQUIRED"
    assert "Acrylamide" in res["SKU-powder"]["warning"]
    assert "known to the State of California" in res["SKU-powder"]["warning"]
    assert res["SKU-formula"]["verdict"] == "CLEAN"
    lead = [r for r in res["SKU-bottle"]["rows"] if r["chemical"] == "Lead"][0]["ratio"] + \
           [r for r in res["SKU-formula"]["rows"] if r["chemical"] == "Lead"][0]["ratio"]
    assert lead > 1.0, f"两件各自合格但累积超阈值：{lead:.2f}"
    stale, _ = evaluate(products, {**table, "updated": "2026-01-01"}, as_of)
    assert all(v["verdict"] == "BLOCKED_REVIEW" for v in stale.values()), "阈值表过期必须整体拒判"
    not_listed = [r for r in res["SKU-bottle"]["rows"] if r["chemical"] == "Silica"][0]["status"]
    assert not_listed == "NOT_LISTED", "不在清单的物质不应产生警告义务"
    print(f"[✓] Prop 65 标签判定测试通过（4 SKU：{sum(1 for v in res.values() if v['verdict']=='CLEAN')} 合格 / "
          f"{sum(1 for v in res.values() if v['verdict']=='WARNING_REQUIRED')} 需警告 / "
          f"{sum(1 for v in res.values() if v['verdict']=='BLOCKED_REVIEW')} 转人工；"
          f"铅两件单件占比累加 {lead:.2f}＝累积超阈值；表过期后 {len(res)} 个 SKU 全部拒判）")


if __name__ == "__main__":
    run_demo()
```

**接真实数据时只需替换 `table`**：从 OEHHA 清单 + 内部检测报告生成
`{物质: {listed, hazard, nsrl_ug_day}}`，并把 `updated` 写成实际拉取日期；
判定逻辑与 fail-closed 守卫不用改。

---

## ④ 技能关联

- **前置**：[[Skill-Multi-Market-Compliance-Matrix-Ontology]]（先有多市场合规矩阵，本卡是加州这一格的落地判定）
- **延伸**：[[Skill-Regulatory-Graph-Compliance-Monitor]]（清单/阈值变更监测就是本卡 `table.updated` 的来源）
- **可组合**：[[Skill-Infant-Formula-FDA-Compliance-Checker]]（同一 SKU 同时过 FDA 成分与加州警告两道门）
- **可组合**：[[Skill-Product-Safety-Testing-Requirements]]（检测项目清单决定本卡能拿到哪些物质的暴露量）

---

## ⑤ 商业价值评估

- **ROI 预估**（假设性测算，未经企业数据核验）：
  - 单 SKU 上架前合规预审从人工 25 分钟降到分钟级；按 500 SKU/季、合规人力 ¥300/小时计，**年省约 ¥10 万**；
  - 真正价值在**误放行成本**：一条 Prop 65 律师函的和解与整改常在数万到数十万美元量级，
    状态机把"无阈值"和"表过期"两类静默放行堵住，是风险敞口下降而不是效率提升；
  - 跨 SKU 累积审查让"换原料"有明确对象，避免整条产品线事后召回；
  - **年化综合 ROI：¥10~25 万**（不含合规事故避免值）
- **实施难度**：⭐⭐☆☆☆（无需模型；难点是把清单/阈值表做成带版本日期的可拉取数据源，以及把"同日使用集"定义清楚）
- **优先级**：⭐⭐⭐⭐☆（美国站母婴类目的硬门槛，且 fail-closed 设计直接影响法律责任归属）
