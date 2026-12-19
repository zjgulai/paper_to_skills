---
title: 危险品运输分类 — 交付物是"单证 + 标记 + 限制"三件，不是一个 UN 号
doc_type: knowledge
module: 21-合规决策
topic: dangerous-goods-transport-classification
status: stable
created: 2026-07-17
updated: 2026-10-02
owner: self
source: human+ai
roadmap_phase: phase3
expert_seats:
  - AGT-019
expert_seats_source: "biz_map.role_fallback_agt（Round 39 派生：role_basis=confirmed 且 role_node 非 UNMAPPED；显式 expert_seats 优先，本批不覆盖）"
---

# Skill Card: DG 分类 — 98Wh 与 101Wh 之间隔着一次退运

> **桥梁**: 21-合规决策 ↔ SA-10 关务决策 ↔ SA-08 清关执行 | **类型**: 业务规则型（非论文萃取）
> **反直觉来源**：多数人把危险品判断做成"有没有锂电池"的二元题，
> 但真正的约束是**分档**：锂离子按 **20Wh / 100Wh** 两道坎决定 Section II / IB / IA，
> 而 Section 又决定**标签、单证和每包装件上限**。
> ③ 实测：同一款电动推车，98Wh 时是 Section IB、每包装件上限 20；
> 只把规格写成 **101Wh**，Section 跳到 IA、上限掉到 8——
> **同一张 12 件装箱单在 98Wh 合规、在 101Wh 直接违规**，差别只有 3Wh。
> 更常见的错法是把 101Wh 按"锂电池"三个字统一处理：既不报错也不改装箱，货到机场才退。

---

## ① 算法原理

### 分类结论的交付物是**单证 + 标记 + 限制**三件，不是一个 UN 号

```
0) 规则版次过期 → STALE_RULES：不出结论（IATA/IMDG 每年 1 月、11 月换版）
1) 电池状态 damaged/defective/recalled + 航空 → FORBIDDEN_AIR（海运另判）
2) 危险属性归集：锂电 / 锂金属 / 液体（闪点）/ 气溶胶（推进剂易燃性）/ 磁性
   多属性 → 主项 + **副危险性分别申报**，合并成一个 UN 号就是申报错误
3) 锂电分档（决定性一步）：
      装在设备里：Wh ≤ 20 → Section II；20 < Wh ≤ 100 → IB；>100 → IA
      单独运输：另有 Section 与"荷电量 ≤30%"义务
      单块 > 160Wh → 航空禁运（只能陆运/海运或按例外核准）
   UN 号随"是否在设备内"变化：UN3480/3481（离子）、UN3090/3091（金属）
4) 每包装件上限按 Section 取值 → 超量 QTY_EXCEEDED（这是最常在货代现场才发现的）
5) 备用电池须与主机**分票申报**，不得并入同一包装件数量上限
6) 气溶胶：class 2.1（易燃推进剂）/2.2 分别判；航空单件容量上限 + 客机禁运
7) 磁性物质：只在航空拦（IATA 2.3 磁性测试），陆运不该误拦
```

### 三种"没数据"必须拒判，不能默认放行

| 缺口 | 输出 | 为什么不能默认 |
|---|---|---|
| 有 `battery_config` 但没有 Wh/g | `UNKNOWN_SPEC` | 按"小电池"放行 = 把 IB/IA 的标签与单证义务整体抹掉 |
| 规则表版次过期 | `STALE_RULES` | 用旧版分档出结论，责任仍在发货人 |
| 闪点缺失且非香水类 | `UNKNOWN_SPEC`（回填） | 普通货物结论建立在"不易燃"这个未经证实的前提上 |

**③ 实测锚点**：同一款推车 98Wh 属 Section IB（每包装件上限 20）；只把规格写成 101Wh 就跳到 Section IA（上限 8）——**同一张 12 件装箱单由合规变违规**，差别只有 3Wh。5Wh 走 Section II 免 Class 9 标签但仍受数量上限约束；单独运输的 150Wh 追加「荷电量 ≤30%」这条独立义务；备用电池必须与主机分票。

⚠️ ③ 里的阈值（20/100/160Wh、350ml、每包装件上限）是**测试夹具**。
真实运行必须加载当期 IATA DGR / IMDG 版次并由关务责任人签署，本卡只固化判定结构与拒判分支。

---

## ② 母婴出海应用案例

### 场景 A：电动推车 + 备用电池的组合装

**痛点**：一款骑行推车配 100Wh 主机电池和一块 96Wh 备用电池，运营按"含锂电池产品"统一申报，
一个包装件放 12 台，货到航司仓被退。

**做法**：主机与备品分别跑分类（③ 的 `spare_battery` 分支强制分票），
按 Wh 落到 Section，再用手上真实的每包装件上限校验装箱数；超量直接判 `QTY_EXCEEDED` 并给出应拆件数。

**量化产出**：
- 退运一次的直接成本（往返拖车 + 仓储 + 延误）通常在 **¥1.5~4 万/票**，还连带错过大促入仓窗口；
- 分类结论同时产出**单证清单**（38.3 测试概要、DGD/声明）与**标记清单**，货代不再靠邮件来回问；
- 规格缺失被显式判为 `UNKNOWN_SPEC` 后，采购回规格的动作可追溯，不再"先发了再说"。

### 场景 B：驱蚊喷雾与婴儿护肤品的液体/气溶胶判定

**痛点**：气溶胶驱蚊喷雾 400ml 走空运，被按"日用品"发货。

**做法**：气溶胶按推进剂易燃性分 2.1/2.2，并查航空单件容量上限；
③ 实测 400ml 判 `QTY_EXCEEDED`、200ml 判为 class 2.1 并追加"客机禁运、须货机"的限制。

**量化产出**：把"能不能飞"从承运商现场判断前移到发货前判断，避免整批改船期（海运比空运多 18~25 天）。

---

## ③ 代码模板

```python
"""危险品（锂电池/液体/气溶胶）运输分类：规则引擎 + 缺规格即拒判，不按"小电池"默认放行。"""

AIR_FORBIDDEN_STATE = ("damaged", "defective", "recalled")


def _num(v):
    return None if v is None else float(v)


def classify(sku, rules, mode):
    """mode: air / sea / road。返回分类 + 单证 + 标记 + 限制。"""
    out = {"sku": sku["id"], "mode": mode, "un": None, "proper": None, "class": None,
            "docs": [], "marks": [], "restrictions": [], "notes": []}
    if rules.get("stale"):
        return {**out, "status": "STALE_RULES", "note": "IATA/IMDG 版次过期，不得出分类结论"}

    wh, li_g = _num(sku.get("li_ion_wh")), _num(sku.get("li_metal_g"))
    state = (sku.get("battery_state") or "normal").lower()
    if state in AIR_FORBIDDEN_STATE and mode == "air":
        out["status"] = "FORBIDDEN_AIR"
        out["restrictions"].append(f"{state} 电池禁止航空运输（须走陆运/退回或销毁流程）")
        return out

    hits = []
    # 「声明了电池配置但没给规格」本身就是必须拦下的形态，不能因为读不到 Wh 就当没电池
    if wh is not None or li_g is not None or sku.get("battery_config"):
        hits.append("lithium")
    vol = _num(sku.get("volume_ml"))
    if sku.get("is_aerosol"):
        hits.append("aerosol")
    elif sku.get("is_liquid") and vol and vol > 0:
        hits.append("liquid")
    if sku.get("magnetic") and mode == "air":
        out["notes"].append("磁性物质：需满足 IATA 磁性测试（2.3 节），未测不得交运")
    if not hits:
        out["status"] = "NOT_DG"
        return out
    if len(hits) > 1:
        # 多危险属性必须分别列名，合并成"一个 UN 号"是申报错误
        out["notes"].append("多危险属性：需按副危险性（subsidiary risk）分别申报，不能只报主项")

    if "lithium" in hits:
        return _lithium(sku, out, rules, mode, wh, li_g, vol, hits)
    return _liquid_aerosol(sku, out, rules, mode, vol, hits)


def _lithium(sku, out, rules, mode, wh, li_g, vol, hits):
    contained = sku.get("battery_config") == "in_equipment"        # 装在设备里 / 单独运输
    spare = bool(sku.get("spare_battery"))                          # 备用电池要单独分票
    if wh is None and li_g is None:
        out["status"] = "UNKNOWN_SPEC"
        out["note"] = "有电池但未给 Wh/g：不得按'小电池'放行，须回采购取规格书"
        return out
    if wh is not None and wh >= rules["wh_forbidden_threshold"]:
        out["status"] = "AIR_FORBIDDEN_OVER"
        out["restrictions"].append(f"单块 {wh}Wh 超航空上限 {rules['wh_forbidden_threshold']}Wh：只能陆运/海运或按例外核准")
        return out
    if wh is not None:
        section, label, instr = _li_ion_tier(wh, contained, mode, rules)
    else:
        section, label, instr = _li_metal_tier(li_g, contained, mode, rules)
    out.update({
        "un": ("UN3481" if contained else "UN3480") if wh is not None else ("UN3091" if contained else "UN3090"),
        "proper": "锂离子电池（含锂离子电池组）" if wh is not None else "锂金属电池（含锂金属电池组）",
        "class": "9", "packing_instruction": instr, "section": section,
        "docs": ["测试概要（UN 38.3 摘要）", "电池声明"],
        "marks": (["Class 9 危险性标签"] if label else []),
    })
    if mode == "sea" and wh is not None and wh > rules["sea_not_restricted_wh"]:
        out["docs"].insert(0, "DGD（海运危险货物申报单）")
    if mode == "air" and wh is not None and not contained and wh > rules["sea_not_restricted_wh"]:
        out["restrictions"].append("单独运输的锂离子设备：荷电量 ≤30% 方可交运（IATA 规定）")
    if spare:
        out["restrictions"].append("备用电池须与主机分票申报，不得并入同一包装件数量上限")
    per_pkg = rules["cells_per_package_limit"].get(section, 9999)
    if int(sku.get("qty_per_package", 1)) > per_pkg:
        out["status"] = "QTY_EXCEEDED"
        out["restrictions"].append(f"每包装件 {sku['qty_per_package']} 超 {section} 上限 {per_pkg}")
        return out
    if vol and sku.get("is_liquid"):
        out["notes"].append("同时含液体内容物：需另判液体项（本卡把主项给电池，液体作副危险性待补）")
    out["status"] = "CLASSIFIED"
    return out


def _li_ion_tier(wh, contained, mode, rules):
    """Section 决定"是否几乎不受限"：20Wh / 100Wh 是两道坎，不是"有没有锂电"。"""
    if contained and wh <= rules["wh_ia"]:
        return "II", False, "966/967 Section II"
    if contained and wh <= rules["wh_ib"]:
        return "IB", True, "966/967 Section IB"
    if not contained and wh <= rules["wh_ia"]:
        return "II", False, "965/968 Section IB/II"
    return "IA", True, "965/966 Section IA"


def _li_metal_tier(g, contained, mode, rules):
    if g <= rules["li_metal_ia"]:
        return ("II" if contained else "IB"), False, "969/970 Section II"
    return "I", True, "969/970 Section I"


def _liquid_aerosol(sku, out, rules, mode, vol, hits):
    if "aerosol" in hits:
        flammable = sku.get("flammable_propellant")
        out.update({"un": "UN1950",
                    "proper": "气溶胶喷雾器", "class": "2.1" if flammable else "2.2",
                    "docs": ["测试概要", "成分说明（推进剂种类）"], "marks": ["2.1/2.2 标签"],
                    "packing_instruction": "Y214 (air)" if mode == "air" else "P211 (sea)"})
        if mode == "air" and vol and vol > rules["aerosol_air_max_ml"]:
            out["status"] = "QTY_EXCEEDED"
            out["restrictions"].append(f"航空单件 {vol}ml 超 {rules['aerosol_air_max_ml']}ml 上限")
            return out
        if mode == "air" and flammable:
            out["restrictions"].append("含易燃推进剂的气溶胶：客机禁运，须货机且受总量限制")
        out["status"] = "CLASSIFIED"
        return out
    flam = sku.get("flash_point_c") is not None and float(sku["flash_point_c"]) <= 60
    if flam and mode == "air" and vol and vol > rules["flammable_liquid_air_max_ml"]:
        out["status"] = "QTY_EXCEEDED"
        out["restrictions"].append(f"易燃液体航空单件 {vol}ml 超限")
        return out
    out.update({"un": "UN1266" if sku.get("is_cosmetic_perfume") else None,
                "proper": "香水含易燃液体" if sku.get("is_cosmetic_perfume") else "液体内容物（待判定）",
                "class": "3" if flam else None,
                "docs": ["SDS/闪点报告"] if flam else [], "marks": ["3 类标签"] if flam else [],
                "packing_instruction": "Y203 (air)" if flam and mode == "air" else "—",
                "status": "CLASSIFIED" if (flam or out["un"]) else "UNKNOWN_SPEC"})
    if not flam and not sku.get("is_cosmetic_perfume"):
        out["note"] = "非易燃且无 UN 号线索：按普通货物处理，但闪点缺失要回填"
    return out


def run_demo():
    rules = {"stale": False, "wh_ia": 20.0, "wh_ib": 100.0, "li_metal_ia": 1.0,
             "sea_not_restricted_wh": 100.0, "wh_forbidden_threshold": 160.0,
             "aerosol_air_max_ml": 350.0, "flammable_liquid_air_max_ml": 500.0,
             "cells_per_package_limit": {"IA": 8, "IB": 20, "II": 100}}
    scooter = {"id": "EP-01", "battery_config": "in_equipment", "li_ion_wh": 98.0, "qty_per_package": 4}
    r = classify(scooter, rules, "air")
    assert r["status"] == "CLASSIFIED" and r["un"] == "UN3481" and r["class"] == "9", r
    assert r["section"] == "IB" and "Class 9 危险性标签" in r["marks"], "98Wh 已越过 20Wh，不是小电池例外"
    assert "测试概要（UN 38.3 摘要）" in r["docs"]

    plus = {**scooter, "li_ion_wh": 101.0}
    r2 = classify(plus, rules, "air")
    assert r2["section"] == "IA" and r2["packing_instruction"] == "965/966 Section IA", r2
    assert r2["status"] == "CLASSIFIED" and "UN3481" == r2["un"]
    # 规格只差 3Wh，每包装件上限从 20 掉到 8：同一张装箱单在 98Wh 合规、101Wh 违规
    tight = {**plus, "qty_per_package": 12}
    r3 = classify(tight, rules, "air")
    assert r3["status"] == "QTY_EXCEEDED", r3
    assert classify({**scooter, "qty_per_package": 12}, rules, "air")["status"] == "CLASSIFIED"

    tiny = {"id": "TF-02", "battery_config": "in_equipment", "li_ion_wh": 5.0, "qty_per_package": 60}
    r4 = classify(tiny, rules, "air")
    assert r4["section"] == "II" and "Class 9 危险性标签" not in r4["marks"], \
        "Section II 免 Class 9 标签，但每包装件数量上限仍在管"
    assert r4["status"] == "CLASSIFIED"

    loose = {**rules, "cells_per_package_limit": {**rules["cells_per_package_limit"], "II": 20}}
    assert classify(tiny, loose, "air")["status"] == "QTY_EXCEEDED", "把小电池上限设 999 是常见错：仍受 Section 上限约束"

    standalone = {"id": "PB-03", "battery_config": "standalone", "li_ion_wh": 150.0, "qty_per_package": 2}
    r5 = classify(standalone, rules, "air")
    assert r5["un"] == "UN3480" and r5["section"] == "IA", r5
    assert any("≤30%" in x for x in r5["restrictions"]), "单独运输的大容量锂离子电池要控荷电量，这是独立义务"

    spare = {"id": "ST-04", "battery_config": "in_equipment", "li_ion_wh": 90.0,
             "spare_battery": True, "qty_per_package": 10}
    assert any("分票" in x for x in classify(spare, rules, "air")["restrictions"]), "备用电池须与主机分票"

    unknown = {"id": "UK-05", "battery_config": "in_equipment", "qty_per_package": 10}
    assert classify(unknown, rules, "air")["status"] == "UNKNOWN_SPEC", "缺 Wh 不得按小电池放行"
    damaged = {**scooter, "battery_state": "damaged"}
    assert classify(damaged, rules, "air")["status"] == "FORBIDDEN_AIR"
    assert classify(damaged, rules, "sea")["status"] == "CLASSIFIED", "禁的是航空，海运另按 IMDG 判断"
    assert classify(scooter, {**rules, "stale": True}, "air")["status"] == "STALE_RULES", "规程版次过期拒出结论"

    aero = {"id": "AS-06", "is_aerosol": True, "flammable_propellant": True, "volume_ml": 400.0}
    ra = classify(aero, rules, "air")
    assert ra["status"] == "QTY_EXCEEDED", ra
    assert classify({**aero, "volume_ml": 200.0}, rules, "air")["class"] == "2.1"
    assert any("货机" in x for x in classify({**aero, "volume_ml": 200.0}, rules, "air")["restrictions"]), \
        "易燃推进剂客机禁运：2.1/2.2 的差别不能省"

    multi = {"id": "MC-07", "battery_config": "in_equipment", "li_ion_wh": 30.0,
             "is_liquid": True, "volume_ml": 120.0}
    rm = classify(multi, rules, "air")
    assert rm["status"] == "CLASSIFIED" and any("副危险性" in n for n in rm["notes"]), rm
    assert any("液体" in n for n in rm["notes"])

    mag = {"id": "MG-08", "magnetic": True, "qty_per_package": 1}
    assert any("磁性" in n for n in classify(mag, rules, "air")["notes"])
    assert classify(mag, rules, "road")["status"] == "NOT_DG", "磁性限制是航空专属，陆运不该误拦"

    print(f"[✓] 危险品分类测试通过（{scooter['li_ion_wh']}Wh＝UN3481/Section IB 需 Class9 标签；"
          f"{plus['li_ion_wh']}Wh 跳到 Section IA，每包装件上限 {rules['cells_per_package_limit']['IB']}→"
          f"{rules['cells_per_package_limit']['IA']}，同一张 12 件装箱单由合规变违规；"
          f"{tiny['li_ion_wh']}Wh＝Section II 免标签但仍受数量上限；单独运输 150Wh 追加载电 ≤30% 义务；"
          f"备用电池强制分票；缺 Wh/版次过期/损坏电池一律拒判；含易燃推进剂气溶胶客机禁运且 400ml 超上限；"
          f"电池+液体按副危险性分别申报；磁性只在航空拦）")


if __name__ == "__main__":
    run_demo()
```

---

## ④ 技能关联

- **前置**：[[Skill-HTS-Agentic-Tariff-Classification]]（HS 归类与 DG 归类是两套独立管制口径，都要在订舱前定稿）
- **可组合**：[[Skill-Cost-Plus-Dynamic-Tariff-Pricing]]（危险品只能走货机/海运，运输方式一变到岸成本就变）
- **可组合**：[[Skill-Carrier-Selection-ML]]（承运商可选集合受 DG 分类硬约束，先分类再优化）
- **可组合**：[[Skill-California-Prop65-Label-Check]]（同一批化学物质台账既服务警示义务也服务运输判定）
- **延伸**：[[Skill-Privacy-COPPA-Compliance]]（同属"缺证据即拒判"的发布门禁家族）

---

## ⑤ 商业价值评估

- **ROI 预估**：
  - 退运/改港一次 **¥1.5~4 万/票**，母婴带电品类（推车、监视器、吸奶器电机）一年 4~8 票的可避损失即 **¥8~25 万**；
  - 错过大促入仓窗口的机会成本更高（按单 SKU 大促周 GMV 20~40 万估，一次误判的期望损失就在 **¥5~15 万**）；
  - 分类结论同时给单证与标记清单，货代来回确认从每 SKU 3~5 轮压到 1 轮，年省人工 **¥3~5 万**；
  - **年化综合 ROI：¥12~40 万**（不含航司罚则与申报不实的合规风险）
- **实施难度**：⭐⭐⭐⭐☆（规则本身可编码，难在**每个 SKU 的 Wh/闪点/推进剂属性要有人对数据负责**，以及每年两次版次更新要有 owner）
- **优先级**：⭐⭐⭐⭐⭐（这是"发不出去"级别的前置门禁，排在所有时效与成本优化之前）
