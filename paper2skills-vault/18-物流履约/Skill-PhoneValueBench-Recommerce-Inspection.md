---
title: PhoneValue-Bench Recommerce Inspection — 退货再售的定价命门：照片质检评分卡双真值
doc_type: knowledge
module: 18-物流履约
topic: phonevaluebench-recommerce-inspection
status: stable
created: 2026-12-08
updated: 2026-12-08
owner: self
source: arXiv:2611.00791
roadmap_phase: phase4
expert_seats:
  - AGT-020
---

# Skill Card: PhoneValue-Bench — 84.1 vs 69.9：扁平化看图为什么估不准退货残值

> **论文**：PhoneValue-Bench: A Dual-Ground-Truth Scorecard Benchmark for Smartphone Recommerce Inspection (2026)
> **arXiv**：2611.00791 | **画布机制**: `C-029 订单履约编排` | **席位**: `AGT-020`
> **反直觉来源**：远程回收定价（卖家照片+诊断截图→到货前锁定回购价）是再售运营的核心任务，但现有多模态资源只关注缺陷定位、目录属性或屏幕阅读——**没人做「面向赔付的评分卡」**。更反直觉的是架构结论：把所有照片塞进一个 prompt 的扁平化 VLM 最高仅 69.9 分，而按输入契约结构化的 ValueAgent 达 84.1 分（CardScore）——**无序照片袋必须有声明式输入契约，否则信息自相踩踏**。规模：PhoneValue-Corpus 21,550 订单/278,748 图像弱训练，PV-Rank 335 质量门控榜单。
> **业务桥**：仓储履约与退货处置席（AGT-020 行舟）的退货再售链闭环——FraudBench 防假凭证、PhoneValue 定真残值，退货处置从「成本中心」转向「残值回收运营」。

---

## ① 算法原理

### 核心思想

再售质检评分需要双真值：外观成色（cosmetic）与功能状态（operational）分开判定——外观好功能差与功能好外观差的残值逻辑完全不同。扁平化多图 prompt 让模型自己争宠，结构化输入契约（声明每张图的角色）使评分可审计。弱标注大样本+精标小榜单的双层数据设计。

### 关键机制

- **双真值评分卡**：外观×功能分账——混为一谈则定价失真。
- **输入契约**：照片必须声明角色（正面/背面/屏幕/诊断），无序袋装即信息踩踏。
- **弱训+精榜**：21,550 弱标注训练、335 精标审计排名。

### 关键数字

ValueAgent 84.1 vs 最强扁平 VLM 69.9（CardScore）；21,550 订单/278,748 图像/335 精榜单。

---

## ② 母婴出海应用案例

**AGT-020 行舟的退货残值三定**：母婴退货二次销售率直接影响净利润——童装退货 25%+ 的类目里，残值评估能力就是利润。第一定，**成色-功能双账**——退货质检必须分两条线：外观线（污渍/磨损/包装完整度）决定能否按「like new」再售，功能线（电子类通电/安全座椅卡扣/奶瓶消毒）决定能否再售——**混一条线评分的结果是高估外观好功能差品、低估外观差功能好品**；第二定，**退货入库拍照契约**——仓库质检拍照必须按声明式契约：固定机位清单（整体/标签/磨损点/功能测试瞬间），每张照片带角色标签入档——没有契约的照片集在争议仲裁与残值审计时等于没有证据；第三定，**残值分级再售路由**——按双账评分路由：AA（外观功能俱佳）→新品渠道重上架、AB（外观差功能好）→开箱品/outlet 渠道折价、B（功能受损）→配件拆解或报废——路由决策留档可审计，残值回收率纳入履约周报。

---

## ③ 代码模板

```python
"""退货残值：双账评分、拍照契约、分级路由"""

def dual_score(inspection: dict) -> dict:
    """外观×功能双真值分账"""
    cos, func = inspection.get("cosmetic"), inspection.get("operational")
    if cos is None or func is None:
        return {"valid": False, "rule": "双真值缺一不可——混一条线=双向失真"}
    grade = ("A" if cos >= 8 else "B") + ("A" if func >= 8 else "B" if func >= 5 else "C")
    return {"valid": True, "grade": grade,
            "rule": "外观好功能差与功能好外观差的残值逻辑完全不同"}

PHOTO_CONTRACT = ["overall", "label", "wear_point", "function_test"]

def photo_contract_check(photos: dict) -> dict:
    """拍照必须声明式契约"""
    missing = [r for r in PHOTO_CONTRACT if r not in photos]
    return {"complete": not missing, "missing": missing,
            "rule": "没有契约的照片集在仲裁与审计时=没有证据"}

def resale_route(grade: str) -> dict:
    """残值分级路由"""
    routes = {"AA": "新品渠道重上架", "AB": "开箱品/outlet 折价", "BA": "开箱品/outlet 折价"}
    route = routes.get(grade, "配件拆解或报废")
    return {"grade": grade, "route": route,
            "rule": "路由决策留档可审计——残值回收率进履约周报"}

# 场景 1：双账
d = dual_score({"cosmetic": 9, "operational": 8})
assert d["grade"] == "AA"
assert not dual_score({"cosmetic": 9})["valid"]

# 场景 2：契约
p = photo_contract_check({"overall": 1, "label": 1})
assert not p["complete"] and len(p["missing"]) == 2

# 场景 3：路由
r = resale_route("AB")
assert "outlet" in r["route"]
assert resale_route("BC")["route"] == "配件拆解或报废"
print(f"[✓] 残值三定：双账分级（{d['grade']}）、拍照契约、路由 {r['route']}")
```


---

## ④ 技能关联

- 退货链上游：[Skill-FraudBench-Refund-Evidence-Fake-Detection](Skill-FraudBench-Refund-Evidence-Fake-Detection.md)——防假凭证与定真残值的退货处置双闸
- 退货成本联动：[Skill-ReturnCostSharing-Policy-Advertising](../17-价格优化/Skill-ReturnCostSharing-Policy-Advertising.md)——残值回收率改变退货成本分担的实际承担
- 证据冲突同族：[Skill-EviBench-Missing-Conflicting-Evidence](../22-数据采集工程/Skill-EviBench-Missing-Conflicting-Evidence.md)——输入契约在多模态证据的跨域同构

---

## ⑤ 商业价值评估

| 维度 | 评估 |
|---|---|
| 落地难度 | 中——拍照契约与分级路由需仓内 SOP 改造 |
| 效果杠杆 | 高——高退货类目残值回收率每提升 10pp 直接进净利润 |
| 风险点 | 双账评分的人员培训一致性（需抽检校准） |
| 母婴适配 | 童装高退货+安全座椅等高残值耐用品，适配度最高级 |
