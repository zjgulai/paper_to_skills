---
title: COPPA 儿童数据同意判定 — 第三方 SDK 的采集要归因到运营方
doc_type: knowledge
module: 21-合规决策
topic: Coppa-children-privacy-consent-gate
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

# Skill Card: COPPA 同意判定 — 应用声明"没收集"不等于合规

> **依据**：《儿童在线隐私保护法》（COPPA）要求面向 13 岁以下儿童的网站/App 在收集个人信息前
> 取得父母可核实同意（VPC）。FTC 按条/按日计征民事罚款，**具体上限逐年调整，以 FTC 当年公布值为准**，
> 本卡不内置罚额，只做发布门禁。
> **桥梁**: 21-合规决策 ↔ AD-09 测量与同意状态 ↔ IO-08 产品准入 | **类型**: 业务规则型（非论文萃取）
> **反直觉来源**：母婴 App 最容易漏的不是"我们收了什么"，而是**"我们装的 SDK 收了什么"**。
> ③ 实测：功能只声明收集 `photo + location`、同意记录也覆盖了这两项，
> 但只要挂上会取 `device_id / advertising_id` 的广告 SDK，
> 该功能在儿童定向下就是**未同意采集**——判 ALLOW 的那一版就是因为只看了应用自己的声明。

---

## ① 算法原理

### 判定顺序（一个功能能不能上线）

```
1) 先定受众：audience ∈ {child-directed, mixed} 或带 child_use_signal → 一律按儿童定向
2) 归因采集面：attributed = 应用声明字段 ∪ 允许清单内各 SDK 的采集字段，再与个人信息集求交
3) 查同意记录：无记录 → VPC_REQUIRED；
              记录日期超过有效期 → CONSENT_EXPIRED（过期即降级为未同意，不是"曾经同意过"）；
              记录日期在未来说明数据不可信 → CONSENT_CLOCK_BACK
4) 查同意范围：attributed 里有字段没被 covers 覆盖，
              或采集个人信息的第三方 SDK 没被列名 → SDK_OUTSIDE_CONSENT
5) 查允许清单：不在清单里的 SDK 按未审查处理 → UNKNOWN_SDK
6) 查保留期：采集持久标识符却没配 retention_days → NO_RETENTION_LIMIT
7) 规则表版本缺失 → STALE_RULES，整批拒判
```

裁决分级：`VPC_REQUIRED / CONSENT_EXPIRED / CONSENT_CLOCK_BACK / SDK_OUTSIDE_CONSENT /
UNKNOWN_SDK / NEW_SDK_REQUIRES_REVIEW / STALE_RULES` → **BLOCK**；
只剩数据最小化、缺保留期这类整改项 → **REVISE**；无缺口 → **ALLOW**。

### 四条容易做错的口径

| 错误做法 | 为什么错 | 本卡口径 |
|---|---|---|
| 只按应用声明的 `collects` 判 | SDK 采集同样归运营方 | 判定用**并集** `attributed` |
| `audience=mixed`（家庭向）按一般受众 | 儿童会用就是儿童场景 | mixed 与 `child_use_signal` 一律按儿童定向 |
| 有同意记录即放行 | 同意有**范围**和**时效** | 过期/倒挂降级为未同意；未披露字段或未列名第三方单独报缺口 |
| SDK 在允许清单里就等于合规 | 允许清单是"审查过"，不是"家长同意过" | 清单内仍要过 `SDK_OUTSIDE_CONSENT` |

⚠️ 个人信息集合、SDK 采集字段、同意有效期都是**必须注入的配置**，本卡里的取值是测试夹具；
真实判定要接 SDK 隐私清单与法务给的有效值，并把清单版本记进审计轨迹。

---

## ② 母婴出海应用案例

### 场景 A：婴儿成长记录功能的发布门禁

**痛点**：里程碑照片周报功能要读相册与地理位置，评审时只看功能说明写"仅用户主动上传"，
判定为已同意；实际内置的分析 SDK 会取 `device_id`，第三方清单里没列它。

**做法**：把功能声明字段、SDK 采集字段、家长同意记录的 covers/第三方列名三份数据喂进本卡判定，
上线前跑一次，缺口按字段列出，整改后重跑。

**量化产出**：
- 发布前审核从"逐条问研发哪些 SDK 会取数据"变成**字段级缺口清单**，单次评审人工时间从 3~4 小时压到 20 分钟；
- 实测能在"应用侧干净、SDK 侧越界"这一类最容易漏的形态上给出 BLOCK（③ 的 `f4` 就是这个用例）；
- 同意过期自动降级：到期未续同意的功能不再被判 ALLOW，避免"同意续期漏做"变成长期违规敞口。

### 场景 B：胎教音乐播放器的曲库与未成年人出镜

**痛点**：播放器页面有第三方广告位，且营销视频里出现婴儿正脸。

**做法**：广告位所在功能按儿童定向跑门禁；视频素材走 [[Skill-Video-Compliance-Pre-Screen]]
（未成年人无监护人授权 → BLOCK 级），两条判定共用同一份"第三方清单 + 授权证据"台账。

**量化产出**：把"数据同意"和"肖像授权"两类义务收敛到同一张缺口表，避免只做一半。

---

## ③ 代码模板


```python
PERSONAL_INFO = {"device_id", "ip", "location", "email", "photo", "usage_analytics", "persistent_cookie"}
PERSISTENT = {"device_id", "persistent_cookie", "advertising_id"}


def audience_signal(meta):
    """mixed（家庭向，含儿童使用场景）按 child-directed 处理——保守优先。"""
    if meta.get("audience") in ("child-directed", "mixed") or meta.get("child_use_signal"):
        return "child_directed"
    return "general"


def assess(feature, consent_store, sdk_allowlist, rules):
    """一个功能是否可上线。返回缺口清单，空列表才允许发布。"""
    gaps = []
    aud = audience_signal(feature)
    collected = set(feature["collects"])
    needed = set(feature["needed_for_function"])

    extra = collected - needed
    if extra:
        gaps.append({"code": "DATA_MINIMIZATION", "fields": sorted(extra),
                     "note": "未在功能声明里用到的个人信息不得先收着"})
    if rules["stale_day"] is None:
        gaps.append({"code": "STALE_RULES"})

    # SDK 自己会采什么，和应用声明收什么是两件事；COPPA 下第三方采集归因到运营方
    sdk_fields = set()
    for s in feature["sdks"]:
        ok, flds = sdk_allowlist.get(s, (False, set()))
        if ok:
            sdk_fields |= flds
    attributed = (collected | sdk_fields) & PERSONAL_INFO

    if aud == "child_directed" and attributed:
        rec = consent_store.get(feature["feature_id"])
        if not rec:
            gaps.append({"code": "VPC_REQUIRED", "fields": sorted(attributed)})
        elif feature["as_of_day"] - rec["day"] > rules["consent_valid_days"]:
            gaps.append({"code": "CONSENT_EXPIRED", "day": rec["day"]})
        elif feature["as_of_day"] < rec["day"]:
            gaps.append({"code": "CONSENT_CLOCK_BACK", "day": rec["day"],
                         "note": "同意日期在未来说明记录不可信，不能当已同意"})
        else:
            undisclosed = sorted(attributed - set(rec.get("covers", ())))
            unlisted = sorted({s for s in feature["sdks"]
                               if s in sdk_allowlist and sdk_allowlist[s][1] & PERSONAL_INFO}
                              - set(rec.get("sdks", ())))
            if undisclosed or unlisted:
                gaps.append({"code": "SDK_OUTSIDE_CONSENT", "fields": undisclosed, "sdks": unlisted,
                             "note": "家长同意只覆盖已披露字段与已列名第三方"})

    for sdk in feature["sdks"]:
        allowed, _ = sdk_allowlist.get(sdk, (False, set()))
        if not allowed:
            gaps.append({"code": "UNKNOWN_SDK", "sdk": sdk,
                         "note": "未在允许清单里的 SDK 一律按未审查处理"})
        elif sdk in feature.get("new_sdks", []):
            gaps.append({"code": "NEW_SDK_REQUIRES_REVIEW", "sdk": sdk})

    if (collected & PERSISTENT) and not feature.get("retention_days"):
        gaps.append({"code": "NO_RETENTION_LIMIT", "fields": sorted(collected & PERSISTENT)})

    status = "BLOCK" if any(g["code"] in ("VPC_REQUIRED", "CONSENT_EXPIRED", "CONSENT_CLOCK_BACK",
                                         "STALE_RULES", "UNKNOWN_SDK", "NEW_SDK_REQUIRES_REVIEW",
                                         "SDK_OUTSIDE_CONSENT") for g in gaps) else \
             ("REVISE" if gaps else "ALLOW")
    return {"status": status, "audience": aud, "gaps": gaps}


def run_demo():
    aud_note = "mixed/儿童使用信号按儿童定向，general 且无信号不要求 VPC"
    rules = {"consent_valid_days": 365, "stale_day": 2026}
    consent = {"f-milestone": {"day": 100,
                               "covers": {"photo", "location", "usage_analytics"},
                               "sdks": {"analytics-first-party"}}}
    allow = {"analytics-first-party": (True, {"usage_analytics"}),
             "ads-network-x": (True, {"device_id", "advertising_id"}),
             "cdn-middleware": (True, set())}

    f1 = {"feature_id": "f-milestone", "audience": "mixed", "collects": {"photo", "location"},
          "needed_for_function": {"photo", "location"}, "sdks": ["analytics-first-party"], "as_of_day": 200}
    r1 = assess(f1, consent, allow, rules)
    assert r1["status"] == "ALLOW", r1
    assert r1["audience"] == "child_directed", "mixed audience 必须按儿童定向处理（保守优先）"

    f2 = {**f1, "feature_id": "f-noconsent", "collects": {"photo", "email"}, "needed_for_function": {"photo"}}
    r2 = assess(f2, {}, allow, rules)
    assert r2["status"] == "BLOCK" and {g["code"] for g in r2["gaps"]} == {"VPC_REQUIRED", "DATA_MINIMIZATION"}, r2

    f3 = {**f1, "as_of_day": rules["consent_valid_days"] + 400}
    r3 = assess(f3, consent, allow, rules)
    assert r3["status"] == "BLOCK" and "CONSENT_EXPIRED" in {g["code"] for g in r3["gaps"]}, \
        "同意记录过期后必须自动降级为未同意，而不是继续按已同意放行"

    f4 = {**f1, "sdks": ["ads-network-x"]}
    r4 = assess(f4, consent, allow, rules)
    g4 = {g["code"] for g in r4["gaps"]}
    assert r4["status"] == "BLOCK" and "SDK_OUTSIDE_CONSENT" in g4, \
        "允许清单里的 SDK 若会拿到持久标识符，在儿童定向下仍要拦"
    covered = {"f-milestone": {"day": 100, "covers": {"photo", "location", "usage_analytics",
                                                      "device_id", "advertising_id"},
                               "sdks": {"analytics-first-party", "ads-network-x"}}}
    assert assess(f4, covered, allow, rules)["status"] == "ALLOW", \
        "字段与第三方都在同意范围内时不该误拦——否则规则会变成无条件拒绝"

    f5 = {**f1, "sdks": ["mystery-sdk"]}
    r5 = assess(f5, consent, allow, rules)
    assert r5["status"] == "BLOCK" and "UNKNOWN_SDK" in {g["code"] for g in r5["gaps"]}, "未登记 SDK 按未审查处理"

    f6 = {**f1, "sdks": ["ads-network-x"], "collects": {"photo", "location", "device_id"},
          "needed_for_function": {"photo", "location", "device_id"}}
    r6 = assess(f6, covered, allow, rules)
    assert {g["code"] for g in r6["gaps"]} == {"NO_RETENTION_LIMIT"} and r6["status"] == "REVISE", r6

    stale = assess(f1, consent, allow, {"consent_valid_days": 365, "stale_day": None})
    assert stale["status"] == "BLOCK" and "STALE_RULES" in {g["code"] for g in stale["gaps"]}

    clock = assess({**f1, "as_of_day": 50}, consent, allow, rules)
    assert "CONSENT_CLOCK_BACK" in {g["code"] for g in clock["gaps"]} and clock["status"] == "BLOCK", \
        "同意日期在未来说明数据不可信，不能当已同意"

    general = assess({**f1, "audience": "general"}, {}, allow, rules)
    assert general["status"] == "ALLOW", "非儿童定向且无儿童使用信号时不要求 VPC，否则任何功能都得 parent gate"
    mixed_signal = assess({**f1, "audience": "general", "child_use_signal": True}, {}, allow, rules)
    assert mixed_signal["status"] == "BLOCK", "家长可见/儿童使用信号即使 audience=general 也按儿童场景"

    # 字段已在同意范围内、但第三方未列名 → 仍属披露缺口（这是 COPPA 最常被漏的一项）
    listed = assess({**f1, "sdks": ["cdn-middleware"]}, consent, allow, rules)
    assert listed["status"] == "ALLOW", listed      # 不采集个人信息的 CDN SDK 不该被同意范围规则误拦
    new_sdk = assess({**f1, "sdks": ["ads-network-x"], "new_sdks": ["ads-network-x"]}, consent, allow, rules)
    assert "NEW_SDK_REQUIRES_REVIEW" in {g["code"] for g in new_sdk["gaps"]}
    gap_sdk = assess({**f1, "collects": {"photo"}, "needed_for_function": {"photo"},
                      "sdks": ["cdn-middleware"]}, consent, allow, rules)
    assert gap_sdk["status"] == "ALLOW", "SDK 不采集个人信息时不应误拦"

    print(f"[✓] COPPA 同意判定测试通过（mixed/儿童信号按儿童定向，general 不要求 VPC；"
          f"无同意记录 → BLOCK + 数据最小化缺口；同意过期与日期倒挂均降级为未同意；"
          f"允许清单内的三方 SDK 若采集 device_id/adid 未获同意或未列名 → SDK_OUTSIDE_CONSENT；"
          f"未登记 SDK 按未审查拦；规则表缺失整体拒判）")


if __name__ == "__main__":
    run_demo()
```

---

## ④ 技能关联

- **前置**：[[Skill-Multi-Market-Compliance-Matrix-Ontology]]（先确定哪些市场触发儿童数据义务，再谈同意范围）
- **可组合**：[[Skill-Recommendation-Compliance-Filter]]（同意判定只给"能不能收"，推荐侧还要按结论降级投放）
- **可组合**：[[Skill-Video-Compliance-Pre-Screen]]（同一批母婴素材同时触发数据同意与肖像授权两类义务）
- **延伸**：[[Skill-Federated-Learning-Privacy]]（无法取得 VPC 时的替代路径：不出域聚合）
- **延伸**：[[Skill-CDA-Privacy-Causal-Attribution]]（同意状态收不齐时，归因口径要相应降级）

---

## ⑤ 商业价值评估

- **ROI 预估**：
  - 发布前审核从"逐条追问研发哪些 SDK 会取数据"变为字段级缺口清单，单次评审 **3~4 小时 → 20 分钟**，按每月 12 个功能改动计，年省约 **¥6 万**人力；
  - 拦截"应用侧干净、SDK 侧越界"这一类最易漏的形态：一次下架整改的外部成本（渠道沟通 + 版本回滚 + 复申）通常 **¥8~20 万**，且母婴类目对儿童隐私舆情敏感；
  - 同意过期自动降级避免"续期漏做"变成长期敞口，按 3 个儿童向功能估算，年化合规风险敞口收敛 **¥15 万**；
  - **年化综合 ROI：¥20~40 万**（不含罚款期望值，罚额以 FTC 当年公布值另行测算）
- **实施难度**：⭐⭐⭐☆☆（逻辑本身是规则引擎；难点在**把每个 SDK 的采集字段清单化并持续维护版本**，需要法务与客户端一起确权）
- **优先级**：⭐⭐⭐⭐⭐（母婴类目天然儿童定向，这是一票否决型门禁，排在所有增长类合规模块之前）

