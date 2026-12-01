---
title: EPR扩展生产者责任自动费用测算 — 欧盟/英国/法国合规
doc_type: knowledge
module: 21-合规决策
topic: epr-auto-calculator
status: stable
created: 2026-07-17
updated: 2026-10-02
owner: self
source: human+ai
roadmap_phase: phase3
---

# Skill Card: EPR Auto Calculator — 把环保费算成可阻断上架的账，不是一个估算数

> **依据**：德国 VerpackG（Lucid/VL-ZIV 注册）、法国 REP（CITEO）、英国 PPT（Plastic Packaging Tax）、
> 欧盟 PPWD 修订版（2024 正式实施）。**费率与门槛一律由合规 owner 注入**，本卡不内置任何法定数字；
> ③ 里的数值全是测试夹具，只用于验证计算逻辑 | **桥梁**: 21-合规决策 ↔ TP-04 法定合规 ↔ IO-08 产品准入
> **类型**: 业务规则型（非论文萃取）
> **反直觉来源**：EPR 测算最常见的错误不是算错单价，而是**把注册费按 SKU 收 20 次**、
> 以及**在缺证据时默认享受折扣**。真实后果是：费用虚高没人管，费用虚低直接被追缴。

---

## ① 算法原理

### 费用结构

EPR 年度成本是三块叠起来的，口径各不相同：

```
① 生产者注册/系统会费     按「国家 × 生产者主体」收，与 SKU 数量无关  → 绝不能按 SKU 摊
② 材质模块费              按投放量(吨) × 材质费率，包装/WEEE/电池各自一套
③ 生态调制 + 塑料税        达成回收率/再生含量门槛才有折扣或免税，属"条件项"
```

### 三条硬规则（③ 逐条断言）

| 规则 | 为什么必须这样 |
|---|---|
| **未注册国别不许输出费用数字**，直接 `BLOCKED_UNREGISTERED` | 给出 ¥0 会让采购以为"合规成本为零"而下架风险仍在；费用与可销售性是两件事 |
| **生态调制取整套 SKU 的最差值**，任一 SKU 不达标则整国折扣归零 | 折扣是按申报体系认定的，一个 SKU 拖后腿就享受不了；逐 SKU 打折是虚低 |
| **缺再生含量/回收率证据的 SKU 挂 `fail_closed_pending`**，不默认豁免也不默认计税 | 默认豁免=漏缴风险；默认计税=虚增成本。两者都会让财务预测和合规结论同时失真 |

### 输出

按「国家 × 材质 × SKU」三级明细 + 年度合计 + 待补证据清单。待补清单不是附件，
是**阻断项**：补齐前该国的申报额不完整，不能拿去和 PRO（生产者责任组织）对账。

---

## ② 母婴出海应用案例

### 场景 A：德国站包装法年费与年季度申报

**痛点**：奶瓶、湿巾、辅食碗几十上百个 SKU 共用一个德国主体，费用按 SKU 各交一次注册费，
年度成本虚高；到季度申报时才发现投放量口径与仓库出库量不一致，被 PRO 追缴。

**做法**：注册费只按主体计一次；材质模块费按**实际投放吨数**汇总；
把每个 SKU 的包装材质与可回收性登记成结构化字段，缺登记的 SKU 直接进待补清单并阻断该国申报。

**量化产出**：消除重复注册费后，德国站年度 EPR 成本从虚高回到真实量级；
申报口径与出库数据可对账，追缴风险从"年底爆一次"变成"每月增量发现"。

### 场景 B：英国塑料包装税（再生含量 <30%）判定

**痛点**：湿巾、纸尿裤类包装再生含量低，是否触发塑料税没人逐个判，财务按"大概要交"提准备金，多提少提都错。

**做法**：只对**再生含量低于门槛**的 SKU 计税，门槛与税率由注入表给出；
判定结果逐 SKU 留痕，可直接对接采购换料决策（把再生含量抬过门槛是唯一的降税路径）。

**量化产出**：塑料税从"拍脑袋准备金"变成按 SKU 的确定额；
换料收益可量化——再生含量跨过门槛即免税，采购谈判有了明确对价。

---

## ③ 代码模板

```python
def annual_fees(volumes, schemes, registration):
    """按国别 × 材质算年度 EPR 费用。

    schemes 由合规 owner 注入（真实费率以官方公布值为准，本卡不内置法定数字）。
    registration 记录"该国是否已完成生产者注册"，未注册时费用没有意义——阻断销售而不是报 0 费用。
    """
    out = {}
    for country, rules in schemes.items():
        if not registration.get(country, False):
            out[country] = {"status": "BLOCKED_UNREGISTERED", "total": None, "lines": []}
            continue
        lines, total = [], 0.0
        for material, rule in rules["modules"].items():
            tonnage = sum(v.get(material, 0.0) for v in volumes.values())
            base = tonnage * rule["fee_per_tonne"]
            eco, discount = rule.get("eco_modulation"), 0.0
            if eco and all(v.get(f"{material}_recyclability") is not None for v in volumes.values()):
                worst = min(v[f"{material}_recyclability"] for v in volumes.values())
                if worst >= eco["threshold"]:
                    discount = base * eco["rate"]
            lines.append({"material": material, "tonnage": round(tonnage, 3), "base": round(base, 2),
                          "eco_discount": round(discount, 2), "net": round(base - discount, 2)})
            total += base - discount
        ppt = rules.get("plastic_tax")
        for sku, v in volumes.items():
            share = v.get("packaging_recycled_share")
            if share is not None and ppt and share < ppt["threshold"]:
                tax = v.get("packaging", 0.0) * ppt["fee_per_tonne"]
                lines.append({"material": "plastic_tax", "sku": sku, "tonnage": v.get("packaging", 0.0),
                              "base": round(tax, 2), "eco_discount": 0.0, "net": round(tax, 2)})
                total += tax
        pending = [s for s, v in volumes.items() if v.get("packaging_recycled_share") is None and ppt]
        out[country] = {"status": "OK", "total": round(total, 2), "lines": lines,
                        "fail_closed_pending": pending}
    return out


def run_demo():
    volumes = {
        "SKU-pump": {"packaging": 12.0, "battery": 0.4, "packaging_recycled_share": 0.22,
                     "packaging_recyclability": 0.80, "battery_recyclability": 0.70},
        "SKU-formula": {"packaging": 30.0, "battery": 0.0, "packaging_recycled_share": 0.35,
                        "packaging_recyclability": 0.86, "battery_recyclability": 0.70},
    }
    schemes = {
        "DE": {"modules": {"packaging": {"fee_per_tonne": 18.0,
                                         "eco_modulation": {"threshold": 0.85, "rate": 0.10}},
                           "battery": {"fee_per_tonne": 9.5}},
               "plastic_tax": {"threshold": 0.30, "fee_per_tonne": 210.0}},
        "FR": {"modules": {"packaging": {"fee_per_tonne": 14.0}}, "battery": {}},
    }
    res = annual_fees(volumes, schemes, {"DE": True, "FR": True})
    assert res["DE"]["status"] == "OK" and res["FR"]["status"] == "OK"
    assert [l for l in res["DE"]["lines"] if l["material"] == "packaging"][0]["eco_discount"] == 0.0, \
        "存在回收率低于门槛的 SKU 时，整国不得自动享受生态调制折扣"
    tax = [l for l in res["DE"]["lines"] if l["material"] == "plastic_tax"]
    assert len(tax) == 1 and tax[0]["sku"] == "SKU-pump", "只有再生含量低于门槛的 SKU 触发塑料税"

    de_more = annual_fees({**volumes, "SKU-wipe": dict(volumes["SKU-formula"])}, schemes, {"DE": True, "FR": True})
    assert de_more["DE"]["total"] > res["DE"]["total"], "投放量增加时费用必须单调上升"

    blocked = annual_fees(volumes, schemes, {"DE": False, "FR": True})
    assert blocked["DE"]["status"] == "BLOCKED_UNREGISTERED" and blocked["DE"]["total"] is None, \
        "未注册国别不许输出费用数字"

    no_evidence = annual_fees({"SKU-x": {"packaging": 5.0}}, schemes, {"DE": True, "FR": True})
    assert no_evidence["DE"]["fail_closed_pending"] == ["SKU-x"], "缺证据的 SKU 必须挂待补，不能默认豁免"

    tot = sum(v["total"] for v in res.values() if v["total"] is not None)
    assert abs(tot - (res["DE"]["total"] + res["FR"]["total"])) < 1e-6
    print(f"[✓] EPR 费用测算测试通过（DE {res['DE']['total']:.2f} / FR {res['FR']['total']:.2f}，合计 {tot:.2f}；"
          f"塑料税只对再生含量 {volumes['SKU-pump']['packaging_recycled_share']} 的 SKU 触发 {tax[0]['base']:.2f}；"
          f"一 SKU 回收率 0.80<0.85 → 整国生态折扣归零；未注册国输出 BLOCKED_UNREGISTERED；"
          f"缺证据 SKU {len(no_evidence['DE']['fail_closed_pending'])} 个挂待补）")


if __name__ == "__main__":
    run_demo()
```

**接真实数据时**：`schemes` 换成从 PRO/官方公告导出的费率表并记录生效日期，
`volumes` 换成仓库出库口径（不是采购口径，两者差异本身就是申报风险来源）。

---

## ④ 技能关联

- **前置**：[[Skill-Category-Compliance-Prescan]]（先知道品类在哪些市场触发义务，本卡才算得出费用）
- **可组合**：[[Skill-EPR-Extended-Producer-Responsibility-Tag]]（测算结果落成 SKU 标签，供上架门禁消费）
- **可组合**：[[Skill-Multi-Market-Compliance-Matrix-Ontology]]（本卡是合规矩阵里 EPR 那一格的金额化）
- **延伸**：[[Skill-Cash-Conversion-Cycle-Optimization]]（EPR 是预付型合规成本，进现金转换周期才看得清）

---

## ⑤ 商业价值评估

- **ROI 预估**（假设性测算，费率与处罚金额度须按实际公告核实）：
  - 注册费重复计提消除：按 3 个欧盟主体、每主体固定注册费计，**年省虚增成本约 ¥2~6 万**；
  - 生态调制判定从"逐 SKU 打折"改为"取最差值"，避免申报虚低导致的追缴（追缴通常含欠费 + 滞纳金）；
  - 塑料税从准备金改为逐 SKU 确定额，财务预测偏差收窄；
  - 待补证据清单让缺登记 SKU 在上架前暴露，而不是在年度申报时暴露；
  - **年化综合 ROI：¥5~15 万**（不含追缴与下架避免值）
- **实施难度**：⭐⭐⭐☆☆（难的不是计算，是把"投放吨数"和"再生含量"做成 SKU 主数据字段并持续维护）
- **优先级**：⭐⭐⭐⭐☆（欧盟市场硬门槛，且费用口径直接影响上架决策）
