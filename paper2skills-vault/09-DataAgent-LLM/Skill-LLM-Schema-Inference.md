---
title: 电商 API 结构契约推断 — required 取样本交集，数组要展开全部元素
doc_type: knowledge
module: 09-DataAgent-LLM
topic: api-schema-inference-drift
status: stable
created: 2026-07-17
updated: 2026-10-02
owner: self
source: human+ai
roadmap_phase: phase3
---

# Skill Card: API 结构契约推断 — 把"字段悄悄变了"变成版本与阻断决策

> **桥梁**: 09-DataAgent-LLM ↔ C-040 经营口径与对象关系治理 ↔ IO-07 商品主数据 | **类型**: 数据工程规则型（非论文萃取）
> **反直觉来源**：从样本推 schema 的准确性瓶颈**不是类型识别，而是"必填"和"数组元素"两处的采样口径**。
> ③ 实测：3 份样本里 `msrp` 出现在 2 份、`rating` 只出现在 1 份，
> 若按"见过即有"生成契约，下游会把 `rating` 当必填，一次正常抖动就变成整批解析失败；
> 而 `variants` 数组里 `stock` 只出现在 4 个元素中的 3 个、`promo` 只在 1 个——
> **只看 `array[0]` 的推断实现会直接漏字段**，等真实数据到位才发现契约不完整。

---

## ① 算法原理

### 分层：先确定性统计，再让模型命名

| 层 | 干什么 | 可验证性 |
|---|---|---|
| L1 统计推断（本卡 ③） | 从样本得字段树、类型、`present_in`、`required`、`nullable`、数组元素并集 | 完全确定性，可回放了同一样本集重跑 |
| L2 模型建议 | 给字段起业务名、猜格式（日期/URL/币种）、生成中文描述 | **只作为注释**，不进契约 |
| L3 契约与漂移 | 用同一套 `validate()` 校验新报文，按差异分级决定放行或阻断 | 差异逐条可定位到路径 |

把 L2 的输出当 L1 用（例如让模型直接判"这个字段可选"）是这类系统最常见的失控点：
不可复现、无法回归。

### 推断规则

```
required   = 该字段在**全部**样本里出现（记 present_in，如 2/3、1/4）
nullable   = 观测到过 null；null 与任一类型并存不算类型冲突
类型冲突   = 非空类型 >1 种 → type=mixed 并记 observed，绝不静默并成 string
数组       = 展开**所有**样本的所有元素建对象契约；元素混有非对象 → ARRAY_HETEROGENEOUS
值域       = 多样本只见到一个值 → 记 enum_candidate + SINGLE_VALUE_OBSERVED，不记 enum
深度       > MAX_DEPTH → DEPTH_CONFLICT（截断并报错，而不是递归炸栈）
空样本     → REFUSE_EMPTY_SAMPLE：没有样本就没有契约，空数组不等于"全字段可选"
顶层非对象 → REFUSE_NON_OBJECT
```

### 漂移分级（决定能不能自动放行）

| 差异 | 代码 | 分级 |
|---|---|---|
| 新增字段 | `NEW_FIELD` | MINOR，自动放行并登记 |
| 候选值域外取值 | `ENUM_CANDIDATE_MISS` | MINOR（候选未验证，所以是新增取值不是违规） |
| 类型变化 / 缺必填 / 数组异构 / 超深 | `BREAKING` 四项 | **MAJOR，人工确认后才改全局契约** |
| 想下线的字段是必填 | `propose_drop → BLOCKED` | 阻断：只有观测上可选的字段才可能下线 |

---

## ② 母婴出海应用案例

### 场景 A：竞品价格 API 频繁改字段

**痛点**：第三方商品接口一个月改两次字段（新增 `fulfillment`、把 `price` 从数字改成 `"59.9"` 字符串、
把 `msrp` 去掉），下游报表在无人通知的情况下静默出错。

**做法**：接入时先取 3~5 份真实响应推契约（③ 实测 `msrp` 判 2/3 可选、`rating` 判 1/3 可选、
`variants` 展开 4 个元素才识别出 `promo`）；此后每日对采样报文跑 `validate()` + `classify()`：
MINOR 自动改小版本并通知，MAJOR 阻断该源写入并生成待确认清单。

**量化产出**：
- 字段变更从"下游报表错了才回溯"变成**当天分级告警**，定位成本从小时级降到分钟级；
- `price` 变字符串这类破坏性变更被判 MAJOR 阻断，避免把 `"59.9"` 当数字聚合后算出错误的价格带；
- 必填字段（`asin`）缺失时单独报 `MISSING_REQUIRED`，而不是被默认值掩盖成"数据变好了"。

### 场景 B：多来源商品主数据的口径对齐

**痛点**：Amazon SP-API、TikTok Shop、独立站三套字段名不同，人工写映射表，改一次漏一处。

**做法**：每套源各推一份契约，再把三份契约的差异（字段有无、类型、必填）作为映射评审的输入；
映射表变更走同一套 MAJOR 确认流程，保留所用契约版本。

**量化产出**：映射评审从"读代码猜字段"变成**契约差分**，新增一个数据源的接入评审工时下降约一半。

---

## ③ 代码模板


```python
"""从 API 响应样本推断结构，并区分「观测事实」与「必须人工确认的假设」。"""

MAX_DEPTH = 12
BREAKING = ("TYPE_CONFLICT", "MISSING_REQUIRED", "DEPTH_CONFLICT", "ARRAY_HETEROGENEOUS")


def _type_of(v):
    if v is None:
        return "null"
    if isinstance(v, bool):
        return "boolean"
    if isinstance(v, (int, float)):
        return "number"
    if isinstance(v, str):
        return "string"
    if isinstance(v, list):
        return "array"
    if isinstance(v, dict):
        return "object"
    return "unknown"


def infer(samples):
    if not samples:
        return {"status": "REFUSE_EMPTY_SAMPLE", "note": "无样本不出契约，空数组不是「全字段可选」"}
    if any(not isinstance(s, dict) for s in samples):
        return {"status": "REFUSE_NON_OBJECT", "note": "顶层非对象时 required 交集没有意义"}
    report = {"notes": [], "conflicts": []}
    schema = _infer_obj(samples, [], 0, report)
    return {"status": "OK", "n_samples": len(samples), "schema": schema,
            "notes": report["notes"], "conflicts": report["conflicts"]}


def _infer_obj(samples, path, depth, report):
    if depth > MAX_DEPTH:
        report["conflicts"].append({"path": "/".join(path) or "$", "code": "DEPTH_CONFLICT"})
        return {"type": "object", "depth_limited": True}
    key_sets = [set(s.keys()) for s in samples]
    props = {}
    for key in sorted(set().union(*key_sets)):
        vals = [s[key] for s in samples if key in s]
        child = _infer_val(vals, path + [key], depth + 1, report)
        child["present_in"] = f"{len(vals)}/{len(samples)}"
        child["required"] = len(vals) == len(samples)
        if not child["required"]:
            report["notes"].append({"path": "/".join(path + [key]), "code": "OPTIONAL_SEEN_ONCE"})
        props[key] = child
    return {"type": "object", "properties": props}


def _infer_val(vals, path, depth, report):
    kinds = {_type_of(v) for v in vals}
    non_null = kinds - {"null"}
    node = {"nullable": "null" in kinds}
    if len(non_null) > 1:
        report["conflicts"].append({"path": "/".join(path), "code": "TYPE_CONFLICT",
                                    "observed": sorted(kinds)})
        node.update({"type": "mixed", "observed": sorted(kinds)})
        return node
    kind = non_null.pop() if non_null else "null"
    node["type"] = kind
    if kind == "object":
        inner = _infer_obj([v for v in vals if isinstance(v, dict)], path, depth, report)
        node.update(inner)
        return node
    if kind == "array":
        elems = [e for v in vals if isinstance(v, list) for e in v]   # 只看 [0] 会漏字段
        node["n_elements"] = len(elems)
        if not elems:
            report["notes"].append({"path": "/".join(path), "code": "ARRAY_ITEMS_UNOBSERVED"})
            node["items"] = {"type": "unknown"}
            return node
        if any(not isinstance(e, dict) for e in elems):
            report["conflicts"].append({"path": "/".join(path), "code": "ARRAY_HETEROGENEOUS"})
            node["items"] = {"type": "mixed"}
            return node
        child = _infer_obj(elems, path + ["[]"], depth, report)
        child["present_in"] = f"{len(elems)}/{len(elems)}"
        node["items"] = child
        return node
    if kind == "string" and len(vals) > 1 and len(set(vals)) == 1:
        # 观测到单值只说明「这批样本只有一个值」，写成已验证 enum 会把新取值判成非法
        node["enum_candidate"] = sorted(set(vals))
        report["notes"].append({"path": "/".join(path), "code": "SINGLE_VALUE_OBSERVED"})
    return node


def validate(payload, schema, path=()):
    diffs = []
    t = _type_of(payload)
    if t == "null" and schema.get("nullable"):
        return diffs
    if schema.get("type") in ("mixed", "unknown"):
        return diffs
    if schema.get("type") != t:
        diffs.append({"path": "/".join(path) or "$", "code": "TYPE_CONFLICT",
                      "expected": schema.get("type"), "observed": t})
        return diffs
    if t == "object":
        props = schema.get("properties", {})
        for key in payload:
            if key not in props:
                diffs.append({"path": "/".join(path + (key,)), "code": "NEW_FIELD"})
        for key, sub in props.items():
            if key not in payload:
                if sub.get("required"):
                    diffs.append({"path": "/".join(path + (key,)), "code": "MISSING_REQUIRED"})
            else:
                diffs.extend(validate(payload[key], sub, path + (key,)))
    elif t == "array":
        items = schema.get("items")
        if not items or items.get("type") in ("unknown", "mixed"):
            return diffs
        for i, elem in enumerate(payload):
            diffs.extend(validate(elem, items, path + (f"{i}",)))
    elif t == "string" and "enum_candidate" in schema and payload not in schema["enum_candidate"]:
        diffs.append({"path": "/".join(path) or "$", "code": "ENUM_CANDIDATE_MISS",
                      "observed": payload, "candidate": schema["enum_candidate"]})
    return diffs


def classify(diffs):
    """小版本可以自动放行；大版本必须人工确认后才改变全局契约。"""
    hard = [d for d in diffs if d["code"] in BREAKING]
    return ("MAJOR", hard) if hard else ("MINOR", diffs)


def propose_drop(schema_state, proposed):
    """只有观测上可选的字段才可能下线；必填字段下线是破坏性变更。"""
    if schema_state["status"] != "OK":
        return {"status": "REFUSE"}
    props = schema_state["schema"]["properties"]
    blockers = sorted(k for k in proposed if props.get(k, {}).get("required"))
    return {"status": "OK" if not blockers else "BLOCKED",
            "droppable": sorted(set(proposed) - set(blockers)), "blockers": blockers}


def run_demo():
    samples = [
        {"asin": "B0A", "price": 59.9, "title": "吸奶器", "msrp": 79.9, "currency": "USD",
         "variants": [{"sku": "S1", "stock": 12}]},
        {"asin": "B0B", "price": 25.0, "title": "暖奶器", "currency": "USD", "rating": 4.2,
         "variants": [{"sku": "S2", "stock": 0}, {"sku": "S3", "promo": True}]},
        {"asin": "B0C", "price": 88.5, "title": "消毒锅", "msrp": None, "currency": "USD",
         "variants": [{"sku": "S4", "stock": 5}]},
    ]
    res = infer(samples)
    assert res["status"] == "OK" and res["n_samples"] == 3, res
    props = res["schema"]["properties"]
    assert props["asin"]["required"] and props["msrp"]["required"] is False
    assert props["msrp"]["present_in"] == "2/3" and props["msrp"]["nullable"], props["msrp"]
    assert props["rating"]["present_in"] == "1/3", "单样本字段必须记可选"
    assert props["currency"].get("enum_candidate") == ["USD"], "单值只能记候选，不能记已验证 enum"
    assert [n for n in res["notes"] if n["code"] == "SINGLE_VALUE_OBSERVED"], res["notes"]

    var = props["variants"]
    assert var["type"] == "array" and var["n_elements"] == 4, var
    vprops = var["items"]["properties"]
    assert vprops["stock"]["required"] is False, "stock 只出现在 3/4 个元素，按元素集合判可选"
    assert vprops["promo"]["present_in"] == "1/4", vprops["promo"]
    assert vprops["sku"]["required"], "sku 在全部 4 个元素出现才是必填"
    assert "ARRAY_HETEROGENEOUS" not in {c["code"] for c in res["conflicts"]}

    assert infer([])["status"] == "REFUSE_EMPTY_SAMPLE"
    assert infer([{"a": 1}, ["not a dict"]])["status"] == "REFUSE_NON_OBJECT"

    d = validate({"asin": "B0D", "price": 10.0, "title": "x", "msrp": 1.0, "currency": "EUR",
                  "rating": 1.0, "variants": [], "fulfillment": "FBA"}, res["schema"])
    kinds = {x["code"] for x in d}
    assert kinds == {"NEW_FIELD", "ENUM_CANDIDATE_MISS"}, d
    assert classify(d)[0] == "MINOR", "新字段与候选外取值是增量，不该锁死消费者"

    broken = validate({"asin": "B0E", "price": "10.0", "title": "x", "currency": "USD",
                       "msrp": None, "rating": 4.0, "variants": []}, res["schema"])
    assert {x["code"] for x in broken} == {"TYPE_CONFLICT"}, broken
    assert classify(broken)[0] == "MAJOR", "price 变字符串必须人工确认，不能让全局契约静默漂移"

    missing = validate({"asin": "B0F", "price": 1.0, "currency": "USD", "msrp": 2.0,
                        "rating": 4.0, "variants": []}, res["schema"])
    assert {x["code"] for x in missing} == {"MISSING_REQUIRED"}, "title 必填，缺失要报而不是补默认值"

    nullable = validate({"asin": "B0G", "price": 1.0, "title": "x", "currency": "USD",
                         "msrp": None, "variants": []}, res["schema"])
    assert nullable == [], f"已观测到 null 的字段再给 null 不算破坏：{nullable}"

    hetero = infer([{"tags": [{"a": 1}]}, {"tags": ["plain-string"]}])
    assert "ARRAY_HETEROGENEOUS" in {c["code"] for c in hetero["conflicts"]}, hetero["conflicts"]

    deep = {"a": {}}
    cur = deep["a"]
    for _ in range(MAX_DEPTH + 3):
        cur["b"] = {}
        cur = cur["b"]
    dres = infer([deep])
    assert "DEPTH_CONFLICT" in {c["code"] for c in dres["conflicts"]}, "超深嵌套要截断报错，不能递归炸栈"

    mixed = infer([{"stock": 1}, {"stock": "out_of_stock"}])
    assert "TYPE_CONFLICT" in {c["code"] for c in mixed["conflicts"]}, "int 与字符串并存必须报冲突，不能悄悄并成 string"
    assert mixed["schema"]["properties"]["stock"]["type"] == "mixed"
    assert validate({"stock": "out_of_stock"}, mixed["schema"]) == [], "mixed 字段已声明不确定性，不再重复报"

    assert propose_drop(res, {"msrp"})["droppable"] == ["msrp"]
    blocked = propose_drop(res, {"asin", "msrp"})
    assert blocked["status"] == "BLOCKED" and blocked["blockers"] == ["asin"], blocked

    print(f"[✓] API schema 推断测试通过（{res['n_samples']} 份样本 → msrp/rating 按出现率 "
          f"{props['msrp']['present_in']}、{props['rating']['present_in']} 记可选；数组展开 {var['n_elements']} "
          f"个元素才看到 promo，sku 4/4 才判必填；currency 只记 enum_candidate；新字段+候选外取值判 MINOR，"
          f"price 变字符串判 MAJOR，缺必填报 MISSING_REQUIRED；已观测 null 不误判类型、超深报 DEPTH_CONFLICT、"
          f"数组元素异构报冲突；空样本拒出契约；必填字段不允许静默下线）")


if __name__ == "__main__":
    run_demo()
```

---

## ④ 技能关联

- **前置**：[[Skill-Advertising-API-Unified-Schema]]（广告侧已有统一 schema 的设计口径，本卡补"从样本推契约 + 漂移分级"这一环）
- **可组合**：[[Skill-Agentic-ETL-Data-Pipeline]]（ETL 拿到本卡的 MAJOR 清单才决定阻断还是降级写入）
- **可组合**：[[Skill-Multimodal-Table-Understanding]]（非 API 来源的表格资料走同一套"观测事实 vs 模型建议"分层）
- **延伸**：[[Skill-Knowledge-Base-Version-Control]]（契约版本与消费者 pin 的关系，按同一套破坏性变更规则治理）

---

## ⑤ 商业价值评估

- **ROI 预估**：
  - 字段变更从"报表出错才回溯"变成当天分级告警：一次静默错数的排查成本约 4~8 人时，
    按 3 个外部数据源、每月 2 次变更估，年省 **¥5~9 万**；
  - 破坏性变更（类型/必填）阻断写入，避免错误价格带、错误库存口径进入经营报表后引发决策损失；
  - 新数据源接入评审用契约差分代替人工读字段，接入工时下降约 50%；
  - **年化综合 ROI：¥8~15 万**
- **实施难度**：⭐⭐☆☆☆（推断与校验是确定性代码；成本在于给每个源持续采样、以及 MAJOR 变更的人工确认流程要真跑起来）
- **优先级**：⭐⭐⭐⭐☆（属于 C-040 口径治理的执行层工具：不做它，所有下游指标都在裸奔）

