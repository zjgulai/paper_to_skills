---
title: REACH Chemical Compliance — 母婴产品 SVHC 浓度判定与 SCIP 通报
doc_type: knowledge
module: 21-合规决策
topic: reach-chemical-compliance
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

# Skill Card: REACH/SVHC 判定 — 浓度要按均质材料算，按整件算就是静默放行

> **依据**： Regulation (EC) No 1907/2006（REACH）；SVHC Candidate List 由 ECHA 维护并定期更新，
> 物品中 SVHC 质量占比超过 **0.1% (w/w)** 触发信息传递与 ECHA SCIP 通报义务；浓度基准是**均质材料**
> （homogeneous material），不是整件产品重量。
> **清单与阈值必须由合规 owner 注入并记录版本日期，本卡不内置任何物质条目**
> | **桥梁**: 21-合规决策 ↔ IO-08 产品准入合规 ↔ SA-10 关务 | **类型**: 业务规则型（非论文萃取）
> **反直觉来源**：同一件产品里，**"整件算"与"按均质材料算"会差三个数量级**。
> ③ 实测：0.5g 刻度油墨里的 1.2mg 镉盐，按均质材料是 **0.240%**（超阈值要通报），
> 按整件 154.5g 算是 **0.0008%**（阈值之下，直接放行）。同一个件，两种算法两个结论。

---

## ① 算法原理

### 判定顺序

```
候选清单是否新鲜？ 否 → STALE_LIST（整体拒判，不做结论）
     ↓ 是
逐部件（均质材料）算浓度 w/w：
   物质不在 SVHC 清单  → 该物质不参与判定
   清单里没有该物质    → UNKNOWN → 整件转人工（不得默认合规）
   浓度 > 0.1%         → DECLARE（信息传递 + SCIP 通报义务）
   浓度 ≤ 0.1%         → BELOW_THRESHOLD
整件结论 = MANUAL_REVIEW_UNKNOWN > NOTIFICATION_REQUIRED > COMPLIANT
```

### 三条最容易踩的错

| 错法 | 后果 | 本卡做法 |
|---|---|---|
| 用整件重量算浓度 | 小重量部件（油墨、涂层、密封圈）被稀释掉，**系统性漏报** | 按部件/均质材料分母算，③ 用同一份数据把两种算法差出来 |
| 清单没这个物质就当合规 | 新列入的偶氮染料、 pigment 类直接漏判 | `UNKNOWN` 单独成状态并转人工 |
| 用半年前的清单跑今天的判定 | 候选清单一年更新两次，判定依据已失效 | 超 `stale_days` 整体 `STALE_LIST`，输出**清单版本号**供追溯 |

### 输出

逐部件判定表（物质、浓度、依据 = `homogeneous_material`、是否 SCIP 可报）、
整件状态、通报清单（物质 + EC 号 + 浓度 + 所在部件）。通报字段要能直接喂给下游模板，
不是给人一段结论文字。

### 边界（要写清楚，别夸）

本卡只覆盖**物品内 SVHC 浓度**这条线。REACH 还有注册/许可/限制（如偶氮染料限量、多环芳烃限制）
与化妆品、食品接触材料的**单独法规**，不在本卡范围；不要用本卡结论替代这些判定。

---

## ② 母婴出海应用案例

### 场景 A：新品上架前的化学物质预审（硅胶/软胶/印刷件重点）

**痛点**：欧代要求提供 SVHC 声明，工厂给的检测报告是"整件合格"；
刻度油墨、印刷图案这类小重量部件没人单独测，出事后追溯发现浓度其实早超阈值。

**做法**：BOM 里按**均质材料**登记各部件重量与物质含量（mg），逐部件算浓度；
未知物质（如具体颜料型号）一律转人工补测，整件结论区分 `COMPLIANT / NOTIFICATION_REQUIRED / MANUAL_REVIEW_UNKNOWN`。

**量化产出**：③ 实测 0.5g 油墨判定为超阈值（0.240%），同一物质按整件稀释后仅 0.0008%；
漏报风险变成可检出的结构性问题。通报字段（物质、EC 号、部件）可直接生成给下游/欧代。

### 场景 B：候选清单更新后的存量 SKU 复评

**痛点**：ECHA 每半年更新候选清单，去年合规的今天可能超阈值，但复评靠人记。

**做法**：判定结果携带清单版本（③ 断言 `list_version`），
版本一变更即对存量 SKU 全量重跑；超过维护窗口直接 `STALE_LIST` 拒判，
宁可让上架暂停一天，也不要用过期清单给结论。

**量化产出**：从"清单更新后无人复评"变成"版本变更即触发复评"，
避免下架/召回发生在通报义务逾期之后。

---

## ③ 代码模板

```python
import datetime as dt


def concentration(mass_substance_mg, mass_material_g):
    """SVHC 浓度按均质材料重量算 w/w，不按整件重量——按整件会系统性低估浓度。"""
    if mass_material_g <= 0:
        raise ValueError("均质材料重量必须为正，否则浓度无定义")
    return (mass_substance_mg / 1000.0) / mass_material_g * 100.0


def assess(article, svhc, as_of, list_updated, threshold=0.1, stale_days=180):
    """逐部件判定 + 整件结论。未知物质与过期清单一律转人工（fail closed）。"""
    if (as_of - list_updated).days > stale_days:
        return {"status": "STALE_LIST", "parts": [], "declared": []}
    parts, declared, unknown = [], [], []
    for p in article["parts"]:
        for sub, mg in p["contents"].items():
            if sub not in svhc:
                unknown.append({"part": p["part"], "substance": sub})
                continue
            c = concentration(mg, p["material_g"])
            state = "DECLARE" if c > threshold else "BELOW_THRESHOLD"
            parts.append({"part": p["part"], "substance": sub, "conc_pct": round(c, 4), "state": state,
                          "basis": "homogeneous_material", "reportable": svhc[sub]["scip"]})
            if state == "DECLARE":
                declared.append({"substance": sub, "conc_pct": round(c, 4), "ec_no": svhc[sub]["ec_no"],
                                 "part": p["part"]})
    status = ("MANUAL_REVIEW_UNKNOWN" if unknown else
              "NOTIFICATION_REQUIRED" if declared else "COMPLIANT")
    return {"status": status, "parts": parts, "declared": declared, "unknown": unknown,
            "list_version": svhc.get("_version")}


def whole_article_shortcut(article):
    """错误示范：按整件重量算浓度（很多系统的第一版就是这么写的）。"""
    total = sum(p["material_g"] for p in article["parts"])
    out = {}
    for p in article["parts"]:
        for sub, mg in p["contents"].items():
            out[sub] = out.get(sub, 0.0) + concentration(mg, total)
    return out


PARTS = [
    {"part": "杯体硅胶", "material_g": 120.0, "contents": {"Lead": 80.0}},
    {"part": "手柄 PP", "material_g": 30.0, "contents": {"Lead": 25.0}},
    {"part": "刻度油墨", "material_g": 0.5, "contents": {"Cadmium chloride": 1.2}},
    {"part": "密封圈", "material_g": 4.0, "contents": {"Pigment Yellow 83": 0.2}},
]
SVHC = {"_version": "26th", "Lead": {"ec_no": "231-106-7", "scip": True},
        "Cadmium chloride": {"ec_no": "233-266-9", "scip": True}}
KNOWN = {"sku": "SKU-silicone-cup", "parts": [p for p in PARTS if "Pigment Yellow 83" not in p["contents"]]}


def run_demo():
    as_of, updated = dt.date(2026, 10, 2), dt.date(2026, 6, 20)
    r = assess({"sku": "SKU-silicone-cup", "parts": PARTS}, SVHC, as_of, updated)
    assert r["status"] == "MANUAL_REVIEW_UNKNOWN" and r["unknown"][0]["substance"] == "Pigment Yellow 83", r
    per_mat = {p["part"]: p["conc_pct"] for p in r["parts"]}
    assert 0.2 < per_mat["刻度油墨"] < 0.3 and per_mat["杯体硅胶"] < 0.1, f"同一物质在不同材料里浓度不同：{per_mat}"

    r2 = assess(KNOWN, SVHC, as_of, updated)
    assert r2["status"] == "NOTIFICATION_REQUIRED"
    assert {d["substance"] for d in r2["declared"]} == {"Cadmium chloride"}
    assert all(p["basis"] == "homogeneous_material" for p in r2["parts"]), "判定依据必须写明按均质材料计算"

    shortcut = whole_article_shortcut({"parts": PARTS})
    assert shortcut["Cadmium chloride"] < 0.1 < per_mat["刻度油墨"], \
        f"按整件算会把超阈值油墨稀释到阈值以下：{shortcut['Cadmium chloride']:.4f}% —— 这就是静默放行"

    r3 = assess(KNOWN, SVHC, as_of, dt.date(2025, 1, 10))
    assert r3["status"] == "STALE_LIST", "候选清单每半年更新，过期表必须整体拒判"
    assert r2["list_version"] == "26th", "结论必须带清单版本，否则无法事后追溯依据"

    try:
        concentration(1.0, 0.0)
        raise AssertionError("材料重量为 0 必须报错")
    except ValueError:
        pass
    print(f"[✓] REACH/SVHC 判定测试通过（按均质材料：油墨 {per_mat['刻度油墨']:.3f}% 超阈需通报、"
          f"杯体 {per_mat['杯体硅胶']:.3f}% 在阈下；按整件算油墨被稀释到 "
          f"{shortcut['Cadmium chloride']:.4f}% → 会静默放行；未知物质转人工、清单过期整体拒判；"
          f"结论带清单版本 {r2['list_version']}）")


if __name__ == "__main__":
    run_demo()
```

**接真实数据时**：`svhc` 由 ECHA 候选清单导出（含版本与更新日期），
BOM 侧要能给出**每个均质材料的重量与该材料内物质含量**——
检测报告若只给"整件"数据，本卡的判定就无法成立，这是数据要求不是算法问题。

---

## ④ 技能关联

- **前置**：[[Skill-Multi-Market-Compliance-Matrix-Ontology]]（先确定哪些市场触发 REACH 义务）
- **可组合**：[[Skill-California-Prop65-Label-Check]]（同一份化学物质台账，服务两套完全不同的义务）
- **可组合**：[[Skill-Baby-Food-Allergen-Label-Validator]]（食品接触与入口类目要同时过两套标签口径）
- **延伸**：[[Skill-Product-Safety-Testing-Requirements]]（未知物质与超限部件的补测清单由本卡输出）

---

## ⑤ 商业价值评估

- **ROI 预估**（假设性测算）：
  - 小重量部件漏报是本类目最典型的静默风险（涂层、油墨、印花），
    一次欧盟通报义务逾期可能触发下架 + 召回，成本常在 **四到六位数欧元**；
  - 清单版本化 + 过期拒判，把"用旧清单给结论"从制度上堵住；
  - 通报字段自动生成，减少欧代沟通往返（每次 1~2 人日）；
  - **年化综合 ROI：¥8~25 万**（以规避通报逾期与召回为主，不含品牌影响）
- **实施难度**：⭐⭐⭐⭐☆（算法很薄，重活在 BOM 侧拿到**均质材料级**的重量与含量数据）
- **优先级**：⭐⭐⭐⭐☆（欧盟母婴类目的硬门槛；拿不到均质材料数据时，先做数据采集而不是上判定）
