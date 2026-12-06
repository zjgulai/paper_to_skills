---
title: Basket Completion Product Interaction — 搭配推荐的胜负手：互补与替代的情境依赖判别
doc_type: knowledge
module: 17-价格优化
topic: basket-completion-product-interaction
status: stable
created: 2026-12-08
updated: 2026-12-08
owner: self
source: arXiv:2612.01323
roadmap_phase: phase4
expert_seats:
  - AGT-026
---

# Skill Card: Basket Completion — 同一盒鸡蛋，煎蛋饼时是互补、单吃时是替代

> **论文**：Revisiting Self-Attention via Tailored Late-Interaction for Basket Completion: Modeling Product Interactions (2026)
> **arXiv**：2612.01323 | **画布机制**: `C-035 定价与促销` | **席位**: `AGT-026`
> **反直觉来源**：商品间关系不是固定的——论文的例子：鸡蛋与蘑菇在顾客想做 omelet 时是互补品，在其他情境下可能是替代或无关。**搭配推荐的最大错误来源是把「经常同购」当「互补」**，而真实驱动是购物意图下的角色分工。self-attention 的 late-interaction 改造正是为捕捉这种情境依赖的交互。
> **业务桥**：定价促销与商品组合席（AGT-026 衡价）的组合运营升级——bundle 设计与搭配推荐必须回到「顾客任务中的角色」而非共购频次。

---

## ① 算法原理

### 核心思想

basket completion 给定购物篮已有商品推荐补充品。传统表示学习把商品交互静态化；论文指出交互是情境依赖的——同一对商品在不同意图下角色反转。tailored late-interaction 的自注意力结构在保留商品个体语义的同时建模篮内角色分配。

### 关键机制

- **情境依赖交互**：互补/替代/无关随购物意图切换。
- **篮内角色**：同一商品在不同篮子里承担不同任务角色。
- **late-interaction**：先各自编码再交互，避免早期混合丢失个体语义。

### 关键数字

鸡蛋+蘑菇的互补/替代反转案例（论文核心例）。

---

## ② 母婴出海应用案例

**AGT-026 衡价的组合运营三条军规**：第一，**共购≠互补审计**——拉取店铺 Top 共购对，人工标注真互补（纸尿裤+湿巾=换尿布任务双件）vs 伪互补（两包同款纸尿裤=囤货重复购买），后者做 bundle 只会 cannibalize 毛利；第二，**任务篮设计**——bundle 按育儿任务组织（「出门喂哺篮」「安睡整夜篮」「洗护沐浴篮」）而非按品类邻近，任务内商品互为角色、跨任务商品是替代；第三，**搭配推荐意图分路**——购物车已有纸尿裤时推荐湿巾/护臀膏（任务补全）而非另一款纸尿裤（替代引发比价流失）；促销位的「买了又买」模块与「搭配购」模块必须分逻辑，混用等于用替代逻辑做互补推荐。

---

## ③ 代码模板

```python
"""组合运营：共购真伪审计、任务篮校验、推荐意图分路"""

def copurchase_audit(pairs: list) -> dict:
    """共购≠互补：囤货重复购买是伪互补"""
    true_comp, pseudo = [], []
    for p in pairs:
        if p.get("same_product_different_pack") or p.get("stockpile_pattern"):
            pseudo.append(p["name"])
        else:
            true_comp.append(p["name"])
    return {"true_complements": true_comp, "pseudo_complements": pseudo,
            "rule": "伪互补做 bundle=cannibalize 毛利"}

def task_basket_validate(basket_items: list, task: str) -> dict:
    """任务篮校验：篮内商品必须共担同一育儿任务"""
    task_items = {"安睡整夜": {"纸尿裤", "睡袋", "安抚巾", "白噪音机"},
                  "出门喂哺": {"保温杯", "便携奶粉盒", "奶瓶", "湿巾"}}
    valid = task_items.get(task, set())
    off_task = [i for i in basket_items if i not in valid]
    return {"off_task": off_task, "valid": not off_task,
            "rule": "按任务组织而非品类邻近"}

def recommendation_router(cart_items: list) -> dict:
    """意图分路：任务补全 vs 替代比价"""
    if "纸尿裤" in cart_items:
        return {"recommend": ["湿巾", "护臀膏"], "logic": "任务补全",
                "forbidden": "另一款纸尿裤——替代逻辑引发比价流失"}
    return {"recommend": [], "logic": "default"}

# 场景 1：真伪互补
a = copurchase_audit([{"name": "纸尿裤+湿巾"}, {"name": "纸尿裤×2", "same_product_different_pack": True}])
assert a["pseudo_complements"] == ["纸尿裤×2"] and a["true_complements"] == ["纸尿裤+湿巾"]

# 场景 2：任务篮
t = task_basket_validate(["纸尿裤", "睡袋", "安抚巾"], "安睡整夜")
assert t["valid"]
assert not task_basket_validate(["纸尿裤", "奶瓶"], "安睡整夜")["valid"]

# 场景 3：分路
r = recommendation_router(["纸尿裤"])
assert r["recommend"] == ["湿巾", "护臀膏"] and "比价" in r["forbidden"]
print(f"[✓] 组合运营：真伪互补审计、任务篮校验、{r['logic']}分路")
```


---

## ④ 技能关联

- 同席三态配对：[Skill-CausalPricingGov-ActWaitExperiment](Skill-CausalPricingGov-ActWaitExperiment.md)——组合调整同样过三态证据门
- 促销机制同族：[Skill-AIGP-LongTerm-Value-Pricing-Alignment](../06-增长模型/Skill-AIGP-LongTerm-Value-Pricing-Alignment.md)——bundle 定价的长期价值对齐
- 搜索上游：[Skill-SAMD2Q-Listing-Search-Demand-Alignment](../25-搜索流量工程/Skill-SAMD2Q-Listing-Search-Demand-Alignment.md)——任务型搜索词（「安睡整夜」）是组合需求信号

---

## ⑤ 商业价值评估

| 维度 | 评估 |
|---|---|
| 落地难度 | 低——审计与推荐分路是运营规则 |
| 效果杠杆 | 中高——真互补 bundle 提升客单且不蚕食毛利 |
| 风险点 | 任务本体维护成本（按 Top 任务分层） |
| 母婴适配 | 育儿任务结构化程度最高的品类之一，适配度最高级 |
