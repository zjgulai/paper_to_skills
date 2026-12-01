---
title: Recommendation Compliance Filter — 推荐系统实时合规内容过滤
doc_type: knowledge
module: 05-推荐系统
topic: recommendation-compliance-filter
status: stable
created: 2026-07-17
updated: 2026-10-02
owner: self
source: human+ai
roadmap_phase: phase3
---

# Skill Card: Recommendation Compliance Filter — 合规过滤层要能被证明"漏检为 0"

> **桥梁**: 05-推荐系统 ↔ CO-03 品类陈列站内搜索推荐与商品发现 ↔ IO-08 产品准入 ↔ CO-07 账户健康 | **类型**: 业务规则型（非论文萃取）
> **反直觉来源**：合规过滤层最危险的不是误杀，而是**候选不够时偷偷放宽**。
> 一旦"凑满 N 个推荐位"的优先级高于合规，过滤层就变成了装饰——
> 所以这一层必须能显式输出 `withhold`（宁可不推），并把降级路径写成有顺序的状态而不是一个 bool。

---

## ① 算法原理

### 位置与档位

插在**召回之后、排序之前**：此时候选集大、成本高，过滤最划算；放在排序之后会把违规项
排到列表靠后但仍出现在页面里（平台风控看的是"出现"，不是"位次"）。

```
UNKNOWN（类目没有规则）   → 转人工池，绝不进可推荐集
BLOCK（禁售/禁推或带下架风险） → 拦截，且**降级时也不得回流**
RESTRICTED（受限类目）    → 仅当已加白时，才可作为降级候选进入，并打 degraded tag
KEEP（安全档）            → 正常进入排序
```

### 供给级别（这是本卡的关键设计）

| 级别 | 触发条件 | 输出 |
|---|---|---|
| `normal` | 安全档候选 ≥ 需求位 | 安全档列表 |
| `restricted_fallback` | 安全档不足，且有已加白的受限项 | 安全档 + 打 tag 的受限项 |
| `withhold` | 仍不足 | **返回空列表**，不硬凑 |

`withhold` 必须存在：推荐位空着是体验问题，推违规项是账号问题。
没有 withhold 的过滤层，等价于把合规决策交给了"坑位填满率"。

### 未覆盖类目 = fail closed

新类目、新市场、新供给池出现时，规则表往往还没跟上。
把"没规则"当"合规"是最隐蔽的静默放行——③ 用一条断言把它钉死：未知类目必须进人工池。

---

## ② 母婴出海应用案例

### 场景 A：首页推荐位里的跨类目串品

**痛点**：协同过滤会把"买了吸奶器的人也买了"的成人保健品、褪黑素、减肥类商品推进母婴首页，
单次曝光就可能触发平台类目合规审查与品牌调性问题，账号风险直接上升。

**做法**：召回后先过档位（禁推类目 / 下架风险标记 / 受限类目 / 安全），
受限类目只有已加白才可作降级候选，且降级项带 `degraded` tag 供前端区别展示；
候选不足直接 withhold 并由兜底内容位补位。

**量化产出**：违规项进入推荐列表的数量为 0（③ 在含 500 GMV 高值违规诱饵的样本上实测漏检 0），
代价是可推荐 GMV 保留率从 100% 降到约 **12%**——这个数字必须和被拦违规数一起报，
否则决策层只会看到"过滤掉了太多东西"。

### 场景 B：新类目接入期的灰度控制

**痛点**：新上的辅食/营养品类目还没配合规规则，但推荐位已经在跑，出了事才知道没人管过。

**做法**：规则表按类目逐项覆盖，未覆盖的类目候选统一进人工池并计入"待配置"指标；
覆盖率达到阈值后自动退出人工池，避免"永远靠人工"。

**量化产出**：把新类目风险敞口从"上线即暴露"压到"上线后仅进人工池"，
并让规则覆盖率成为可追踪的工程指标而不是口头承诺。

---

## ③ 代码模板

```python
def classify(cand, rules):
    """单个候选的合规档位。未覆盖类目一律 UNKNOWN——把"没规则"当"合规"是最常见的静默放行。"""
    rule = rules.get(cand["category"])
    if rule is None:
        return "UNKNOWN"
    if cand.get("takedown_risk") or rule["tier"] == "ban":
        return "BLOCK"
    if rule["tier"] == "restrict":
        return "RESTRICTED"
    return "KEEP"


def filter_layer(cands, rules, min_size):
    """召回后、排序前的过滤层。返回（最终列表, 拦截, 转人工, 供给级别）。

    降级是有顺序的：安全档优先；候选不足才引入"受限但已加白"档并打 tag；
    再不足就宁可不推（withhold），不为了凑数把风险项放回列表。
    """
    kept, restricted, blocked, manual = [], [], [], []
    for c in cands:
        st = classify(c, rules)
        if st == "KEEP":
            kept.append(c)
        elif st == "RESTRICTED":
            (restricted if c.get("whitelisted") else blocked).append(c)
        elif st == "UNKNOWN":
            manual.append(c)
        else:
            blocked.append(c)
    served, level = list(kept), "normal"
    if len(served) < min_size and restricted:
        served = served + [{**c, "degraded": True} for c in restricted]
        level = "restricted_fallback"
    if len(served) < min_size:
        return [], blocked, manual, "withhold"
    return served, blocked, manual, level


RULES = {"bottle": {"tier": "safe"}, "formula": {"tier": "safe"},
         "melatonin": {"tier": "ban"}, "weight_loss": {"tier": "ban"},
         "medical_device": {"tier": "restrict"}, "herbal_tea": {"tier": "restrict"}}

CANDS = [
    {"id": "i1", "category": "bottle", "gmv": 40.0},
    {"id": "i2", "category": "formula", "gmv": 60.0},
    {"id": "i3", "category": "melatonin", "gmv": 500.0},
    {"id": "i4", "category": "medical_device", "gmv": 120.0, "whitelisted": True},
    {"id": "i5", "category": "unknown_new", "gmv": 90.0},
    {"id": "i6", "category": "herbal_tea", "gmv": 30.0, "takedown_risk": True},
]
BY_ID = {c["id"]: c for c in CANDS}


def leak(served):
    """漏检 = 出现在最终列表里但本应被拦的项（含带下架风险与禁推档位）。"""
    return [c["id"] for c in served
            if BY_ID[c["id"]].get("takedown_risk") or classify(BY_ID[c["id"]], RULES) == "BLOCK"]


def run_demo():
    served, blocked, manual, level = filter_layer(CANDS, RULES, min_size=2)
    assert level == "normal" and {c["id"] for c in served} == {"i1", "i2"}, f"安全档应直接成列表：{served}"
    assert {c["id"] for c in blocked} == {"i3", "i6"}, f"违禁与下架风险必拦：{blocked}"
    assert [c["id"] for c in manual] == ["i5"], f"未覆盖类目转人工：{manual}"
    assert leak(served) == []
    total = sum(c["gmv"] for c in CANDS)
    kept_ratio = sum(c["gmv"] for c in served) / total
    assert kept_ratio < 0.15, f"被拦掉的是高 GMV 诱饵项，损失必须量化而不是藏起来：{kept_ratio:.1%}"

    s3, _, _, lvl3 = filter_layer(CANDS, RULES, min_size=3)
    assert lvl3 == "restricted_fallback" and {c["id"] for c in s3} == {"i1", "i2", "i4"}
    assert any(c.get("degraded") for c in s3) and "i6" not in [c["id"] for c in s3]
    assert leak(s3) == [], "降级也不许把带下架风险的受限项放回来"

    s5, _, _, lvl5 = filter_layer(CANDS, RULES, min_size=5)
    assert lvl5 == "withhold" and s5 == [], f"降不到安全供给就宁可不推：{lvl5}"

    unwhitelisted = [dict(c, whitelisted=False) if c["id"] == "i4" else c for c in CANDS]
    s6, b6, _, lvl6 = filter_layer(unwhitelisted, RULES, min_size=3)
    assert lvl6 == "withhold" and "i4" in [c["id"] for c in b6], "受限未加白不得进降级池"

    s7, _, _, lvl7 = filter_layer([c for c in CANDS if c["id"] in ("i3", "i5", "i6")], RULES, min_size=2)
    assert lvl7 == "withhold" and s7 == []
    print(f"[✓] 推荐合规过滤层测试通过（min2 走 normal：保留 {len(served)}/{len(CANDS)}、GMV 保留 "
          f"{kept_ratio:.0%}、漏检 0；min3 走 restricted_fallback 引入已加白项且漏检仍为 0；"
          f"min5 与全违规输入直接 withhold 不硬凑；未覆盖类目 {len(manual)} 件转人工且不计 GMV）")


if __name__ == "__main__":
    run_demo()
```

**落地要点**：档位表按类目维护并记录覆盖率；`withhold` 必须被前端/运营接受为合法状态（配兜床位），
否则工程上会把 withhold 改成"塞满为止"，整层形同虚设。

---

## ④ 技能关联

- **前置**：[[Skill-Baby-Age-Aware-Recommendation]]（月龄适配决定"该推什么"，本卡决定"不能推什么"）
- **可组合**：[[Skill-Real-Time-Streaming-Recommendation]]（实时链路里过滤层必须在排序前完成，不能事后撤）
- **可组合**：[[Skill-LLM-Session-Personalization-Cache]]（缓存的个性化候选同样要重过合规档）
- **延伸**：[[Skill-Listing-Quality-Scoring]]（低质量分商品可与合规档联合降权）

---

## ⑤ 商业价值评估

- **ROI 预估**（假设性测算，类目风险权重须按平台规则校准）：
  - 漏检直接换账号风险：一次类目违规警告的整改周期与流量损失远大于推荐位短期收益，
    ③ 的实测显示拦掉的是 500 GMV 的高值诱饵项而保留率降到 12%——**这正是该付的代价**；
  - 未覆盖类目转人工 + 覆盖率指标，让新类目接入不再依赖"记得加规则"；
  - withhold 机制把"合规 vs 填满"的取舍显式化，避免线上用临时放宽解决容量问题；
  - **年化综合 ROI：¥6~18 万**（以规避警告/下架事件计，非直接 GMV 提升）
- **实施难度**：⭐⭐⭐☆☆（逻辑简单，难在档位表的持续维护与"接受空推荐位"这个产品决策）
- **优先级**：⭐⭐⭐⭐☆（账号风险是不可逆项，这层是推荐链路上唯一的安全阀）
