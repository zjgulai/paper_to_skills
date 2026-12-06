---
title: Repurchase Rationale Evidence — 复购推荐的第二张牌：排序之外的理由证据评测
doc_type: knowledge
module: 06-增长模型
topic: repurchaserationale-evidence-nextbasket
status: stable
created: 2026-12-08
updated: 2026-12-08
owner: self
source: arXiv:2608.30333
roadmap_phase: phase4
expert_seats:
  - AGT-034
---

# Skill Card: Repurchase Rationales — 「为什么是现在再买」说不出理由的复购提醒就是骚扰

> **论文**：Beyond Ranking Accuracy: Evaluating LLM-Cited Feature Rationales for Next Basket Repurchase Recommendation (Walmart Global Tech, 2026)
> **arXiv**：2608.30333 | **画布机制**: `C-033 留存与复购` | **席位**: `AGT-034`
> **反直觉来源**：复购推荐被普遍当作纯排序任务——按购买历史给已购商品重排序。但沃尔玛团队指出生产环境里排序准确率只是推荐质量的一个组件：**顾客还需要「为什么是现在」的简明证据**。更关键的发现是评测方法——LLM 给出的理由（rationales）不能只看读起来顺不顺，必须用**结果锚定（outcome-grounded）检验**：被引用的特征是否真的与复购结果相关。读起来合理但无预测力的理由是玄学营销。
> **业务桥**：CRM 与复购席（AGT-034 续缘）的复购运营升级——复购提醒从「该买了」升级为「该买了，因为……」，且理由必须过证据检验。

---

## ① 算法原理

### 核心思想

next-basket 复购推荐双问题：(1) 现成 LLM 能否用时间/频率等特征直接做复购评分（相对个人频次与监督排序器）；(2) LLM 引用的理由特征是否有结果锚定的排序质量。核心区分：理由的「表面合理性」与「结果锚定的预测力」是两回事——前者骗过人，后者才驱动转化。

### 关键机制

- **理由证据组件**：复购场景中「为什么是现在」是转化的独立组件。
- **结果锚定检验**：被引用特征必须与真实复购结果相关，非仅语言通顺。
- **时间推理**：消耗周期/季节/购买间隔是复购的核心时间特征。

### 关键数字

沃尔玛生产场景研究；LLM 评分 vs 个人频次 vs 监督排序的三方对比。

---

## ② 母婴出海应用案例

**AGT-034 续缘的复购理由三验**：母婴是复购理由最结构化的品类——奶粉按消耗周期、纸尿裤按月龄段、洗护按用量。第一验，**理由证据强制**——每条复购触达（短信/邮件/push）必须携带具体理由：「您的奶粉按 24 天消耗周期应于本周见底」而非「该囤奶粉了」——没有理由的复购提醒按骚扰论处，进触达黑名单审计；第二验，**理由-结果回测**——理由模板每月回测：带消耗周期理由 vs 无理由 vs 泛理由（「好物回购」）三组的转化率分账——**读起来合理但转化无差异的理由模板下线**（结果锚定一票否决）；第三验，**时间特征资产化**——每个复购型 SKU 登记消耗周期分布（p25/p50/p75）：奶粉 800g 约 20-28 天、纸尿裤按月龄段用量表——触达时机按个体购买日+SKU 消耗分布计算而非固定 30 天群发。

---

## ③ 代码模板

```python
"""复购理由三验：理由强制、结果回测、时间特征资产化"""

def rationale_gate(message: dict) -> dict:
    """无理由触达=骚扰"""
    if not message.get("rationale"):
        return {"approved": False, "rule": "没有理由的复购提醒按骚扰论处"}
    r = message["rationale"]
    specific = any(k in r for k in ["天", "周期", "月龄", "用量"])
    return {"approved": specific,
            "rule": "「该囤了」不是理由——必须携带具体消耗证据" if not specific else "pass"}

def rationale_ab_verdict(results: dict) -> dict:
    """结果锚定一票否决"""
    specific = results.get("specific_reason", 0)
    generic = results.get("generic_reason", 0)
    if specific <= generic * 1.05:
        return {"verdict": "下线重写", "rule": "读起来合理但转化无差异=玄学营销"}
    return {"verdict": "保留", "lift": round(specific / max(generic, 0.001) - 1, 2)}

def consumption_timing(purchase_day: int, sku_dist: dict) -> dict:
    """按消耗分布计算触达时机"""
    p50 = sku_dist.get("p50_days", 30)
    return {"touch_day": purchase_day + int(p50 * 0.85),
            "rule": "触底前 15% 窗口触达——固定 30 天群发是懒惰"}

# 场景 1：理由门禁
assert not rationale_gate({"rationale": "该囤奶粉了"})["approved"]
assert rationale_gate({"rationale": "按 24 天消耗周期应于本周见底"})["approved"]

# 场景 2：结果回测
v = rationale_ab_verdict({"specific_reason": 0.08, "generic_reason": 0.05})
assert v["verdict"] == "保留" and v["lift"] == 0.6
assert rationale_ab_verdict({"specific_reason": 0.05, "generic_reason": 0.05})["verdict"] == "下线重写"

# 场景 3：时机
t = consumption_timing(100, {"p50_days": 24})
assert t["touch_day"] == 100 + 20
print(f"[✓] 复购三验：理由门禁、结果锚定（lift {v['lift']:.0%}）、消耗时机第 {t['touch_day']} 天")
```


---

## ④ 技能关联

- 同席模板配对：[Skill-CRMAgent-MultiAgent-Message-Template](Skill-CRMAgent-MultiAgent-Message-Template.md)——理由证据进模板生成门禁
- 同席效果测量：[Skill-Agentic-Messaging-Retention-Effect-Measure](Skill-Agentic-Messaging-Retention-Effect-Measure.md)——理由 A/B 的伤害指标分账
- 搭配组合联动：[Skill-BasketCompletion-Product-Interaction](../17-价格优化/Skill-BasketCompletion-Product-Interaction.md)——复购篮与任务篮的推荐分路

---

## ⑤ 商业价值评估

| 维度 | 评估 |
|---|---|
| 落地难度 | 低——理由门禁与回测是运营纪律 |
| 效果杠杆 | 中高——复购品类触达转化差异可达 1.5 倍+ |
| 风险点 | 消耗周期分布需按 SKU 实测积累 |
| 母婴适配 | 消耗型标品（奶粉/纸尿裤）理由最结构化，适配度最高 |
