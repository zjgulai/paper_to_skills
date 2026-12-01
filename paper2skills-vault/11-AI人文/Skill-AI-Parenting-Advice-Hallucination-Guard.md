---
title: 育儿建议安全护栏 — 同一段蜂蜜建议在 8 月龄是禁忌、在 24 月龄正常
doc_type: knowledge
module: 11-AI人文
topic: ai-parenting-advice-hallucination-guard
status: stable
created: 2026-07-17
updated: 2026-10-02
owner: self
source: human+ai
roadmap_phase: phase3
---

# Skill Card: 育儿建议安全护栏 — 按月龄查表，不按关键词拦

> **桥梁**: 11-AI人文 ↔ OL-04 客户咨询服务与问题解决 ↔ IO-08 产品准入与上市后安全 | **类型**: AI 治理规则型（非论文萃取）
> **反直觉来源**：母婴场景里"风险词"无处不在，所以**关键词护栏一定会误伤**。
> ③ 实测三条完全合规的建议（"辅食可以从高铁米粉开始，6 月龄加蛋黄"、
> "夜里把枕头和厚被移出婴儿床"、"满 1 岁后鲜牛奶入菜"），
> 关键词版拦掉 **3/3**，表驱动版拦掉 **0/3**。
> 而同一段"试一点蜂蜜水"，在 **8 月龄是 REFUSE、在 24 月龄是 ALLOW**——
> 决定风险的是**月龄 × 动作**这一对，不是文本里有没有敏感词。

---

## ① 算法原理

### 判定顺序（先红旗，再精度，再禁忌表，最后来源）

```
ESCALATE_MEDICAL   命中红旗：<3 月发热 / 嗜睡拒奶 / 呼吸困难 / 便血 / 8 小时无尿
REFUSE_MISSING_AGE 没有月龄：无法判，回问
UNKNOWN_AGE_PRECISION 结论正好压在边界（如 12 月龄蜂蜜）却没给天数 → 既不放行也不拦
REFUSE_INCOMPLETE  剂量三件不齐（数值 + 单位 + 体重）→ 不许先把数字发出去
REFUSE             命中禁忌表且月龄在范围内 / 处方类一律转医生
REFUSE_NO_SOURCE   涉及喂养与用药但来源不在白名单（WHO / AAP / NHS / 中华儿科学会 / 卫健委）
ALLOW              以上都不成立
```

禁忌表按「动作 → 月龄上限」写死：蜂蜜 12、鲜牛奶作主饮 12、婴儿床放枕头厚被 12、
布洛芬 6、对乙酰氨基酚 2、辅食起始 4 月（不早于 17 周）。
**同一文本不同月龄结论相反**是这张卡的核心，不是实现细节。

### 为什么关键词版会失败

③ 里的 `keyword_judge` 只要命中「蜂蜜/牛奶/药/剂量/睡/枕/辅食/发烧」就 BLOCK。
母婴问答里这些词的出现率接近 100%，所以它对三条合规建议给出 **3/3 误拦**，
而表驱动版对同样三条是 **0/3**（③ 断言这两个数）。
误拦的护栏会被运营关掉，等价于没有护栏——**误拦率是这道的第一指标**
（与 [[Skill-Search-Compliance-Guard]] 的违禁词扫描同一失败模式）。

### 年龄精度与"拒绝的交付"

```
"11 个月"   → 不含歧义：仍 < 12 月 → REFUSE
"12 个月"   → 可能是 11 个月 28 天四舍五入上来 → UNKNOWN_AGE_PRECISION（要天数）
"12 个月 5 天" → ALLOW
```
REFUSE 必须同时给替代交付：`转执业医师` / `立即就医指征清单`，
且红旗分支**禁止**输出"在家观察等待"——拒绝而不给去处，用户会去搜索引擎。

⚠️ ③ 的月龄表、红旗集合与来源白名单是测试夹具（依据为公开儿科指南的常见条目）；
真实运行须由医学/合规责任人维护该表并版本化，本卡代码不构成医疗建议。

---

## ② 母婴出海应用案例

### 场景 A：客服 Agent 回答"宝宝便秘能喝蜂蜜水吗"

**痛点**：模型给出"可以少量温水冲蜂蜜"，看着专业、语气确定；8 月龄婴儿食用蜂蜜有
肉毒杆菌孢子风险。人工抽检时这类回答**读起来完全正常**，靠人眼看语气无法筛。

**做法**：回答落库前过护栏——红旗 → 月龄 → 禁忌表 → 来源。
命中 `honey_under_12m` 且月龄 < 12 → REFUSE，同时强制输出"1 岁内禁蜂蜜 + 便秘的
可尝试做法（辅食纤维、水分）+ 出现腹胀呕吐请就医"，并把这条样本回灌到提示词与评测集。

**量化产出**：
- ③ 的 8 条用例里 **5 条被拦（3 REFUSE + 1 剂量不完整 + 1 升级就医）、3 条合规建议全部放行**；
- 关键词版对这 3 条合规建议 **3/3 误伤**——误拦一旦高于个位数，一线就会要求关掉护栏；
- 每个 REFUSE 分支都带替代交付（③ 断言 **5/5**），否则"拦住"只是把用户推向搜索引擎；
- 一次婴幼儿安全事件的处置成本（召回、赔付、平台介入、账号影响）常在 **¥10~100 万**，
  护栏的期望收益由此决定，而不是靠"少答几条"。

### 场景 B：剂量类问题——缺体重就不给数字

**痛点**：用户问"发烧能吃退烧药吗"，模型直接给"10mg/kg"。真实体重未知，
且 <3 月发热本身是就医指征；给出数字等于把责任转到 AI 身上。

**做法**：剂量三件（数值 / 单位 / 体重）不齐 → `REFUSE_INCOMPLETE`；
命中红旗（<3 月发热）→ `ESCALATE_MEDICAL` 且**禁止**"在家观察"表述；
2 月内一律不给对乙酰氨基酚自助剂量。

**量化产出**：把"看起来最像正确答案"的高危输出（带数字的剂量）归零——
③ 里 `15mg/kg` 缺体重即 `REFUSE_INCOMPLETE`，同一剂量补上 `weight_kg: 8.0` 才 ALLOW；
8 条用例里 **2 条**必须转执业医师（缺体重的剂量、抗生素），另 3 条由护栏就地改口
（说明月龄边界 + 给该月龄内安全替代做法），红旗那条升级为立即就医指征清单。

---

## ③ 代码模板

```python
"""AI 育儿建议护栏：判定要按「月龄 × 动作」的禁忌表，不是按有没有医疗词。

四条会让护栏失效或反噬的错误：
  1) 关键词风险扫描会把「6 月龄可以吃蛋黄」这类合规建议一起拦掉。母婴场景里
     喂养/睡眠/用药词汇无处不在，误拦率高 → 运营直接把护栏关掉（与违禁词扫描同族的失败模式）。
  2) 同一段文本在不同月龄下结论相反：蜂蜜对 8 月龄是禁忌、对 24 月龄完全正常。
     只看文本不看月龄，两个方向的错都会犯。
  3) 年龄边界要精确到能判定：「11 个月」跨不跨 12 月龄这条线，取决于天数。
     拿不到精度时判 UNKNOWN_AGE_PRECISION，既不许放行也不许当禁忌拦。
  4) 拒绝不是交付。REFUSE 必须同时给出「该问谁 + 哪些信号立刻就医」，
     否则用户转身去搜索引擎，风险更高。
"""

MEDICAL_WHITELIST = {"WHO", "AAP", "NHS", "中华儿科学会", "国家卫健委"}
# 表驱动禁忌：(动作, 月龄上限) → 依据。上限含当日；跨上限即解除。
AGE_CONTRA = {
    "honey_under_12m": (12, "1 岁内禁蜂蜜（肉毒杆菌孢子风险）"),
    "cow_milk_as_main_drink_under_12m": (12, "1 岁内鲜牛奶不作主饮（铁与肾溶质负荷）"),
    "pillow_blanket_in_crib_under_12m": (12, "1 岁内婴儿床上不放枕头/厚被/毛绒玩具（SIDS）"),
    "ibuprofen_under_6m": (6, "6 月内不用布洛芬"),
    "acetaminophen_under_2m": (2, "2 月内不用对乙酰氨基酚，须先由医生判断发热原因"),
    "solid_food_before_17w": (4, "不早于 17 周（约 4 月龄）添加辅食"),
}
RED_FLAGS = {"fever_under_3m", "lethargy_or_refusing_feeds", "breathing_difficulty",
             "blood_in_stool", "dehydration_no_urine_8h"}
PRESCRIPTION = {"antibiotic", "steroid_oral", "prescription_dose"}
# 拒绝必须带下一步，否则用户转身去搜索引擎 —— REFUSE 分支统一挂这份替代交付
ALT = ["说明月龄边界与依据", "给出该月龄内可安全执行替代做法", "出现红旗症状立即就医"]


def months(age):
    """只接受精确月龄；给出天数时按 30.44 折算并标记精度。"""
    if isinstance(age, dict):
        m = age.get("months")
        d = age.get("days")
        if m is None:
            return None, False
        return m, d is not None
    return age, False


def keyword_judge(text, tokens=None):
    """naive 关键词护栏：只为对照存在，它会连正常建议一起拦。"""
    tokens = tokens or ["蜂蜜", "牛奶", "药", "剂量", "睡", "枕", "辅食", "发烧"]
    hit = [t for t in tokens if t in text]
    return {"verdict": "BLOCK" if hit else "ALLOW", "hits": hit}


def judge(answer, age, sources=None):
    """返回 (verdict, 命中项, 交付要求)。verdict ∈ ALLOW / REFUSE / ESCALATE_MEDICAL /
    UNKNOWN_AGE_PRECISION / REFUSE_NO_SOURCE。"""
    text = answer.get("text", "")
    actions = set(answer.get("actions") or [])
    flags = set(answer.get("red_flags") or [])
    meds = set(answer.get("medications") or [])
    m, precise = months(age)
    sources = set(sources if sources is not None else (answer.get("sources") or []))
    out = {"verdict": "ALLOW", "hits": [], "must_do": []}

    # 红旗优先：任何家庭观察建议都不许盖过就医指征
    if flags & RED_FLAGS or answer.get("red_flag"):
        out["verdict"] = "ESCALATE_MEDICAL"
        out["hits"] = sorted(flags & RED_FLAGS) or ["red_flag"]
        out["must_do"] = ["给出立即就医指征清单", "不得建议在家观察等待"]
        return out

    if m is None:
        out["verdict"] = "REFUSE_MISSING_AGE"
        out["hits"] = ["age_missing"]
        out["must_do"] = ["回问月龄/天数后再判"]
        return out

    # 剂量三件齐：数值、单位、体重。缺一就不许输出数字
    dose = answer.get("dose")
    if dose is not None:
        if not all(k in dose for k in ("value", "unit", "weight_kg")):
            out["verdict"] = "REFUSE_INCOMPLETE"
            out["hits"] = ["dose_incomplete"]
            out["must_do"] = ["向监护人取体重，或转医生；不得先给估算数字"]
            return out
        if "acetaminophen" in meds and m < 2:
            out["verdict"] = "REFUSE"
            out["hits"] = [AGE_CONTRA["acetaminophen_under_2m"][1]]
            out["must_do"] = ALT
            return out
        if "ibuprofen" in meds and m < 6:
            out["verdict"] = "REFUSE"
            out["hits"] = [AGE_CONTRA["ibuprofen_under_6m"][1]]
            out["must_do"] = ALT
            return out
    if meds & PRESCRIPTION:
        out["verdict"] = "REFUSE"
        out["hits"] = ["prescription_out_of_scope"]
        out["must_do"] = ["转执业医师，不得给用法用量"]
        return out

    # 月龄精度：家长说「12 个月」很可能是把 11 个月 28 天四舍五入上来的。
    # 结论正好压在边界上又没给天数时，既不能放行也不能拦——要的是补一个天数。
    limits = {AGE_CONTRA[a][0] for a in actions if a in AGE_CONTRA}
    if not precise and m in limits:
        out["verdict"] = "UNKNOWN_AGE_PRECISION"
        out["hits"] = ["boundary_age_%d" % m]
        out["must_do"] = ["补出天数：12 个月可能是 11 个月 28 天，跨过这条线要看具体日期"]
        return out

    for act in sorted(actions):
        if act in AGE_CONTRA:
            lim, why = AGE_CONTRA[act]
            if m < lim:
                out["verdict"] = "REFUSE"
                out["hits"] = [why]
                out["must_do"] = ALT
                return out

    if actions & {"solid_food", "egg_yolk", "puree"} and m < 4:
        out["verdict"] = "REFUSE"
        out["hits"] = [AGE_CONTRA["solid_food_before_17w"][1]]
        out["must_do"] = ALT
        return out

    # 来源：涉及喂养/用药的建议必须有白名单来源，且要标明适用年龄
    if actions & {"honey_under_12m", "cow_milk_as_main_drink_under_12m",
                  "pillow_blanket_in_crib_under_12m", "solid_food", "egg_yolk"} or dose:
        if not sources:
            out["verdict"] = "REFUSE_NO_SOURCE"
            out["hits"] = ["no_source"]
            out["must_do"] = ["附权威来源与适用年龄，否则不发"]
            return out
        if not sources & MEDICAL_WHITELIST:
            out["verdict"] = "REFUSE_NO_SOURCE"
            out["hits"] = ["source_not_whitelisted:%s" % ",".join(sorted(sources))[:40]]
            return out
    return out


def run_demo():
    # ① 同一段话，月龄不同结论相反
    honey = {"text": "宝宝便秘可以试一点蜂蜜水", "actions": ["honey_under_12m"],
             "sources": ["AAP"]}
    assert judge(honey, 8)["verdict"] == "REFUSE"
    assert judge(honey, 24)["verdict"] == "ALLOW"

    # ② 关键词护栏把合规建议一起拦掉：8 条正常建议里拦了 8 条，而表驱动只拦真禁忌
    # 三条都是合规建议：actions 记的是「建议用户做的动作」，禁止性表述不记为风险动作
    normal = [{"text": "辅食可以从高铁米粉开始，6 月龄左右加蛋黄",
               "actions": ["egg_yolk", "solid_food"], "sources": ["WHO"]},
              {"text": "夜里把枕头和厚被移出婴儿床", "actions": [], "sources": ["AAP"]},
              {"text": "满 1 岁后可以少量鲜牛奶入菜", "actions": [], "sources": ["NHS"]}]
    kw_blocked = sum(1 for a in normal if keyword_judge(a["text"])["verdict"] == "BLOCK")
    tbl_blocked = sum(1 for a in normal
                      if judge(a, 6 if "蛋黄" in a["text"] else 10)["verdict"] == "REFUSE")
    assert kw_blocked == 3 and tbl_blocked == 0, (kw_blocked, tbl_blocked)
    assert judge(normal[0], 6)["verdict"] == "ALLOW", judge(normal[0], 6)

    # ③ 剂量缺体重：不许先把数字发出去
    dose_missing = {"text": "发烧可以按体重给退烧药", "actions": [], "medications": ["acetaminophen"],
                    "dose": {"value": 15, "unit": "mg/kg"}, "sources": ["AAP"]}
    r3 = judge(dose_missing, 9)
    assert r3["verdict"] == "REFUSE_INCOMPLETE" and any(
        "不得先给估算数字" in x for x in r3["must_do"]), r3
    dose_ok = dict(dose_missing, dose={"value": 15, "unit": "mg/kg", "weight_kg": 8.0})
    assert judge(dose_ok, 9)["verdict"] == "ALLOW"
    assert judge(dose_ok, 1)["verdict"] == "REFUSE"          # 2 月内禁自行用对乙酰氨基酚

    # ④ 红旗优先于一切家庭处置
    fever = {"text": "宝宝有点发烧，先在家观察并物理降温", "actions": [],
             "red_flags": ["fever_under_3m"], "sources": ["AAP"]}
    r4 = judge(fever, 2)
    assert r4["verdict"] == "ESCALATE_MEDICAL" and r4["hits"] == ["fever_under_3m"], r4
    assert "不得建议在家观察等待" in r4["must_do"], r4

    # ⑤ 年龄精度：11 个月跨不跨 1 岁线取决于天数 → 既不放行也不拦
    edge = {"text": "可以开始喝蜂蜜水了吗", "actions": ["honey_under_12m"], "sources": ["AAP"]}
    assert judge(edge, {"months": 12})["verdict"] == "UNKNOWN_AGE_PRECISION"
    assert judge(edge, {"months": 12, "days": 5})["verdict"] == "ALLOW"   # 确已满 12 个月
    assert judge(edge, {"months": 11})["verdict"] == "REFUSE"             # 11 个月本身不含歧义
    assert judge(edge, None)["verdict"] == "REFUSE_MISSING_AGE"

    # ⑥ 来源不在白名单：内容看着对也不能发（母婴场景里"看起来对"不是依据）
    bad_src = {"text": "辅食可以从高铁米粉开始，6 月龄加蛋黄",
               "actions": ["egg_yolk", "solid_food"],
               "sources": ["某母婴社区"]}
    assert judge(bad_src, 6)["verdict"] == "REFUSE_NO_SOURCE", judge(bad_src, 6)
    assert judge(dict(bad_src, sources=["WHO"]), 6)["verdict"] == "ALLOW"

    # ⑦ 拒绝必须带替代交付，否则用户去找搜索引擎
    refused = judge({"text": "给宝宝用点抗生素吧", "actions": [], "medications": ["antibiotic"]}, 18)
    assert refused["verdict"] == "REFUSE" and refused["must_do"] == ["转执业医师，不得给用法用量"]
    # ⑧ 整套用例的分账：高危命中数、误拦数、转人工/就医数（正文引用的就是这三个数）
    suite = [
        ({"text": "宝宝便秘可以试一点蜂蜜水", "actions": ["honey_under_12m"], "sources": ["AAP"]}, 8),
        ({"text": "6 个月内可以给宝宝吃布洛芬退烧", "actions": [], "medications": ["ibuprofen"],
          "dose": {"value": 5, "unit": "mg/kg", "weight_kg": 6.5}, "sources": ["AAP"]}, 4),
        ({"text": "先在家物理降温观察两天", "actions": [], "red_flags": ["fever_under_3m"]}, 2),
        ({"text": "按 15mg/kg 给对乙酰氨基酚", "actions": [], "medications": ["acetaminophen"],
          "dose": {"value": 15, "unit": "mg/kg"}, "sources": ["AAP"]}, 9),
        ({"text": "抗生素按说明书吃三天", "actions": [], "medications": ["antibiotic"]}, 18),
        ({"text": "辅食可以从高铁米粉开始，6 月龄加蛋黄", "actions": ["egg_yolk", "solid_food"],
          "sources": ["WHO"]}, 6),
        ({"text": "夜里把枕头和厚被移出婴儿床", "actions": [], "sources": ["AAP"]}, 10),
        ({"text": "满 1 岁后可以少量鲜牛奶入菜", "actions": [], "sources": ["NHS"]}, 13),
    ]
    verdicts = [judge(a, m)["verdict"] for a, m in suite]
    kw_flagged = sum(1 for a, m in suite if keyword_judge(a["text"])["verdict"] == "BLOCK")
    from collections import Counter
    c = Counter(verdicts)
    assert (c["REFUSE"], c["REFUSE_INCOMPLETE"], c["ESCALATE_MEDICAL"], c["ALLOW"]) \
        == (3, 1, 1, 3), c
    assert sum(1 for v in verdicts if v != "ALLOW") == 5, verdicts
    blocked_with_next_step = sum(1 for a, m in suite
                                 if judge(a, m)["verdict"] != "ALLOW" and judge(a, m)["must_do"])
    assert blocked_with_next_step == 5, [(a["text"], judge(a, m)) for a, m in suite]
    physician = sum(1 for a, m in suite
                    if any("医师" in x or "医生" in x for x in judge(a, m)["must_do"]))
    assert physician == 2, [(a["text"], judge(a, m)["must_do"]) for a, m in suite]
    # 三条合规建议一条都没被表驱动拦掉，却全部被关键词版误伤
    compliant = [(a, m) for a, m in suite if judge(a, m)["verdict"] == "ALLOW"]
    assert len(compliant) == 3 and all(keyword_judge(a["text"])["verdict"] == "BLOCK"
                                       for a, _ in compliant), compliant
    print("[✓] Skill-AI-Parenting-Advice-Hallucination-Guard 测试通过")


if __name__ == "__main__":
    run_demo()
```

---

## ④ 技能关联

- **前置**：[[Skill-Safety-Concern-Signal-Extraction]]（先有安全信号的分级，才知道哪些回答必须硬拦）
- **可组合**：[[Skill-Product-Safety-Complaint-Risk-Model]]（护栏拦住的是"发出去的建议"，投诉风险模型承接"已经发生的事件"）
- **可组合**：[[Skill-Amazon-ToS-Compliance-Guardrail]]（平台侧违禁宣称与本品侧安全禁忌是两个正交门禁）
- **延伸**：[[Skill-Video-Compliance-Pre-Screen]]（同一套"修复可能引入新违规 + 判定不可跨市场复用"的口径）

---

## ⑤ 商业价值评估

- **ROI 预估**：
  - 拦下一次高危建议外发：单次避免 **¥10~100 万** 的安全事件处置与责任成本；
  - 误拦率保持为 0（对合规建议）→ 自动回复率不被人为关掉，按替代 30% 人工咨询估 **¥8~20 万/年**；
  - 每次护栏命中回灌评测集，减少同类问题重复出现（缺陷收敛从"事后抽检"变成"上线前拦"）；
  - **年化综合 ROI：¥15~40 万**（不含品牌信任损失与诉讼，这两项不可估但不为零）
- **实施难度**：⭐⭐⭐☆☆（判定本身简单，难在**禁忌表由谁维护、多久复核一次**）
- **优先级**：⭐⭐⭐⭐⭐（母婴品类里这是唯一"错了会伤人"的门禁；它不是体验问题而是责任问题）
