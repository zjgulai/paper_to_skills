---
title: 数字健康屏幕时间提醒门禁 — 决定判定的是「月龄 × 内容类型」，不是总时长
doc_type: knowledge
module: 11-AI人文
topic: digital-wellbeing-screen-time
status: stable
created: 2026-07-17
updated: 2026-10-04
owner: self
source: human+ai
roadmap_phase: phase3
---

# Skill Card: 数字健康屏幕时间提醒门禁 — 按月龄 × 内容类型判，不按总时长判

> **依据**：AAP（美国儿科学会）屏幕时间建议——18 月龄以下避免屏幕媒体（真人视频通话除外），2-5 岁每天高质量节目不超过 1 小时；**具体上限随指南版本变化，以最新版为准**，本卡不内置罚则、只做提醒门禁
> **桥梁**: 11-AI人文 ↔ AD-03 内容表达 ↔ IO-08 产品准入 | **类型**: 业务规则型（非论文萃取）
> **反直觉来源**：判定不能只看「今天用了多少分钟」。**真人实时视频通话不计入、录播动画要计**——同一份日志（40 分钟通话 + 20 分钟动画）在 12 月龄判 EXCEEDS、在 30 月龄判 OK。
> **③ 实测**：阈值相等不判超限（60 分 == 60 上限 → OK）；把通话混进总数会把 30 月龄的 OK 误判成超限（混算总分 80 > 60）；「约 1 岁半」这类精度不明一律 UNKNOWN_AGE，不硬套 18 月龄阈值。

---

## ① 算法原理（≥400 字；把 ③ 关键实测数字写进正文）

屏幕时间门禁最容易出错的地方，是把它当成一个「今天用了多少分钟」的计数题。只要这么理解，就会出现两类
互相矛盾的错：一类**误拦**——家长和奶奶开了 40 分钟视频通话，被平台提醒「今日屏幕时间已超」；一类**漏拦**——
一份 30 分钟录播动画被算进「总时长没超」，可孩子才 12 月龄。这张卡的核心结论是：**决定判定的不是总时长，
而是「月龄 × 内容类型」这一对**。AAP 对 18 月龄以下的口径是「避免屏幕媒体，**视频通话除外**」——
真人实时视频通话是人际互动，它的分钟数**不计入**；而录播动画、点播视频、互动游戏、教育类 App 都要计入。
③ 里同一份日志（40 分钟通话 + 20 分钟动画）在 12 月龄计入 20 分钟、在 30 月龄也计入 20 分钟，
但上限不同：12 月龄上限 0 → **EXCEEDS**，30 月龄上限 60 → **OK**。同一份数据、不同月龄，结论相反。

第二条是**阈值边界**。2-5 岁每天不超过 1 小时（60 分钟），判据必须是**严格大于**：③ 实测看 60 分钟动画
恰好等于上限 → **OK**（不判超限），看 61 分钟才 **EXCEEDS**。用 `>=` 会把完全合规的用户误伤，
而误伤的门禁会被运营直接关掉，等价于没有门禁。第三条是**月龄精度**。家长说「约 1 岁半」，这句话可能落在
17 或 19 月龄两侧——17 在「18 月龄以下」带内（上限 0），19 在「18-24 月龄」带内（须高质量 + 共同观看），
两侧结论不同。拿不到精确月龄时必须判 **UNKNOWN_AGE**、回问天数，**不能硬套某个阈值**。
④ 18-24 月龄是过渡带，AAP 未给数字上限，本卡按「须为高质量节目且由看护人共同观看」处理——
③ 实测 20 月龄单独看 10 分钟普通动画判 **EXCEEDS**，同样的 25 分钟教育类 App 只要 `co_viewed` 且
`high_quality` 就判 **OK**。⑤ 超过 5 岁（>60 月龄）不在本卡覆盖带内，判 **OUT_OF_SCOPE** 转人工，
不硬判。整套 7 条用例的分账是 **3 EXCEEDS / 4 OK**（③ 断言），每个 EXCEEDS 都带上下一步
（发提醒 + 推荐线下活动替代），**只拦不给去处**比不拦更糟。

⚠️ ③ 的月龄带、上限与内容类型判定是测试夹具（依据为公开儿科指南的常见条目）；
真实运行须由医学/合规责任人维护该表并版本化，本卡代码不构成医疗建议。

---

## ② 母婴出海应用案例

### 场景 A：亲子 App / 儿童平板的「今日屏幕时间」提醒

**痛点**：产品按「App 前台时长」统计，把和远方爷爷奶奶的**视频通话**也计入；一位 14 月龄宝宝的家长
因为每天 40 分钟通话不断收到「已超建议时长」提醒，直接把提醒关掉——此后真正需要关注的录播动画时长
也一起失去了拦截。另一侧，产品对录播动画与视频通话用同一个总分，于是 30 月龄（上限 60）的家庭
只要当天通话多，就被误报超限。

**做法**：按内容类型分流——`live_video_call` 走单独计数且**不计入**；`recorded_animation` / `vod` /
`game` / `educational_app` 计入。再按月龄取上限：<18 月龄为 0，18-24 月龄走「高质量 + 共同观看」门，
24-60 月龄为 60。判定用严格大于，恰好等于上限放行。

**量化产出**：
- ③ 实测同一份日志（40 分钟通话 + 20 分钟动画）在 12 月龄判 **EXCEEDS**、30 月龄判 **OK**——
  说明「按总时长判」在这一条上必错；
- 把通话混进总数（50 分钟通话 + 30 分钟动画）会把 30 月龄的 **OK** 误判成超限：混算总分 **80 > 60**，
  而正确计入只有 30；这类误报正是家长关掉提醒的原因；
- 阈值边界实测：30 月龄看 60 分钟 → **OK**，看 61 分钟 → **EXCEEDS**（用 `>=` 会误伤前者）；
- 7 条用例分账 **3 EXCEEDS / 4 OK**，3 条 EXCEEDS 全部带「发提醒 + 推荐线下活动替代」的下一步。

### 场景 B：面向家长的合规说明与内容推荐

**痛点**：平台要在详情页/弹窗里对家长说明「为什么建议这么做」，如果口径写的是「每天别超过 X 分钟」，
就把 AAP 的「月龄分层 + 通话豁免」讲成了错的简化版；一旦被职业家长（儿科医生/育儿博主）指出，
品牌信任损失远大于功能收益。

**做法**：说明文案直接引用判定带的原文（`18 月龄以下避免屏幕媒体，真人视频通话除外` /
`2-5 岁每天高质量节目不超过 1 小时，且共同观看`），并显式标注指南版本 `AAP 2016 media-use policy
（以最新版为准）`；「约 1 岁半」这类输入一律回问精确月龄，不在说明里给一刀切数字。

**量化产出**：把口径错误（按总时长）改为按「月龄 × 内容类型」后，③ 实测误报从 2 条翻面用例
（场景 A 的两条混算日志）归零；同时 18-24 月龄过渡带的「高质量 + 共同观看」软要求可被 ③ 断言
（20 月龄单独看 10 分钟普通动画 = EXCEEDS，25 分钟共看高质量教育 App = OK），比「一刀切禁止」更可执行。

---

## ③ 代码模板

```python
"""数字健康屏幕时间门禁：判定看「月龄 × 内容类型」，不看总时长。

四个会让门禁判错的坑：
  1) 真人实时视频通话与录播内容不是一类。AAP 对 18 月龄以下「避免屏幕媒体、视频通话除外」；
     把通话并进总时长算，用户只是和奶奶视频也会被误拦。
  2) 同一份日志在不同月龄下结论相反：40 分钟通话 + 20 分钟动画，
     12 月龄（上限 0）判 EXCEEDS，30 月龄（上限 60）判 OK。年龄必须先定，再谈内容。
  3) 恰好等于上限不算超限：30 月龄看 60 分钟 == 60 上限 -> OK。
     用 >= 判定会把合规用户误伤，被误伤的门禁会被关掉。
  4) 月龄精度不明（家长说「约 1 岁半」）时不能硬套 18 月龄阈值，
     要判 UNKNOWN_AGE，回问精确月龄/天数。
"""

# 判定顺序：精度 -> 范围 -> 月龄带 -> 内容类型 -> 阈值。先把通话剔出去，再比阈值。
LIVE_CALL = "live_video_call"          # 真人实时视频通话：不计入
COUNTED_KINDS = {                      # 计入的内容类型
    "recorded_animation",              # 录播动画
    "vod",                             # 点播视频
    "game",                            # 互动游戏
    "educational_app",                 # 教育类 App
}
# AAP 口径：<18 月龄避免屏幕媒体（通话除外）；2-5 岁每天高质量节目 <= 1 小时。
# 18-24 月龄未给数字上限，本卡按「须高质量 + 看护人共同观看」处理，不设分钟阈值。
BANDS = [
    (0, 18, 0, "under18", "18 月龄以下避免屏幕媒体，真人视频通话除外"),
    (18, 24, None, "18to24", "18-24 月龄如引入，须为高质量节目且由看护人共同观看"),
    (24, 60, 60, "2to5", "2-5 岁每天高质量节目不超过 1 小时，且共同观看"),
]
GUIDELINE_REV = "AAP 2016 media-use policy（以最新版为准）"


def parse_age(age):
    """返回 (月龄, 是否精确)。int = 精确月龄；dict 需带 months，exact 缺省视为不精确。"""
    if isinstance(age, int):
        return age, True
    if isinstance(age, dict):
        return age.get("months"), bool(age.get("exact", False))
    return None, False


def band_of(months):
    for lo, hi, limit, tag, why in BANDS:
        if lo <= months < hi:
            return limit, tag, why
    if months >= 60:
        return None, "over5", "超出 AAP 2-5 岁建议范围，本卡不判（转人工/儿科咨询）"
    return None, "unknown_band", "月龄不在指南覆盖范围"


def counted_minutes(sessions):
    """只合计「计入」的内容；真人实时视频通话被剔除。"""
    return sum(s["minutes"] for s in sessions if s["kind"] != LIVE_CALL)


def naive_total_minutes(sessions):
    """对照用：把所有分钟数相加（含视频通话）。这是错的算法。"""
    return sum(s["minutes"] for s in sessions)


def judge(age, sessions):
    """返回判定。verdict ∈ OK / EXCEEDS / UNKNOWN_AGE / OUT_OF_SCOPE。"""
    months, precise = parse_age(age)
    out = {"verdict": "OK", "band": None, "counted_minutes": 0,
           "call_minutes": 0, "limit": None, "must_do": []}
    if months is None or not precise:
        out["verdict"] = "UNKNOWN_AGE"
        out["must_do"] = ["回问精确月龄或天数：约 1 岁半可能落在 17 或 19 月龄两侧"]
        return out
    limit, tag, why = band_of(months)
    out["band"] = tag
    out["counted_minutes"] = counted_minutes(sessions)
    out["call_minutes"] = sum(s["minutes"] for s in sessions if s["kind"] == LIVE_CALL)
    out["limit"] = limit
    if tag in ("over5", "unknown_band"):
        out["verdict"] = "OUT_OF_SCOPE"
        out["must_do"] = [why]
        return out
    if tag == "18to24":
        counted = [s for s in sessions if s["kind"] != LIVE_CALL]
        qualified = all(s.get("co_viewed") and s.get("high_quality") for s in counted)
        over = out["counted_minutes"] > 0 and not qualified
    else:
        # 关键：用严格大于，恰好等于上限不判超限
        over = out["counted_minutes"] > limit
    if over:
        out["verdict"] = "EXCEEDS"
        out["must_do"] = ["发出使用时长提醒", "建议线下活动替代", why]
    else:
        noted = [s for s in sessions if s["kind"] != LIVE_CALL
                 and not (s.get("co_viewed") and s.get("high_quality"))]
        if tag == "2to5" and noted:
            out["must_do"] = ["提示共同观看与高质量节目（不拦）"]
    return out


def run_demo():
    # ① 同一份使用日志，月龄不同 -> 结论相反（这是这张卡的核心）
    log = [{"kind": "live_video_call", "minutes": 40},
           {"kind": "recorded_animation", "minutes": 20}]
    assert judge(12, log)["verdict"] == "EXCEEDS"     # <18 月龄：只有动画计入，上限 0
    assert judge(30, log)["verdict"] == "OK"          # 2-5 岁：20 <= 60
    r = judge(12, log)
    assert r["counted_minutes"] == 20 and r["call_minutes"] == 40, r

    # ② 把视频通话混进总数，会把 30 月龄的 OK 误判成超限
    mixed = [{"kind": "live_video_call", "minutes": 50},
             {"kind": "recorded_animation", "minutes": 30}]
    assert judge(30, mixed)["verdict"] == "OK"        # 只算 30 <= 60
    assert naive_total_minutes(mixed) == 80 > 60      # 错误算法会判超限

    # ③ 恰好等于上限不判超限（用 > 不用 >=）
    at_limit = [{"kind": "recorded_animation", "minutes": 60}]
    assert judge(30, at_limit)["verdict"] == "OK", judge(30, at_limit)
    assert judge(30, [{"kind": "recorded_animation", "minutes": 61}])["verdict"] == "EXCEEDS"

    # ④ 18 月龄以下：只有真人视频通话不计入
    call_only = [{"kind": "live_video_call", "minutes": 45}]
    assert judge(12, call_only)["verdict"] == "OK"
    assert naive_total_minutes(call_only) == 45 > 0   # 混算会把通话误拦

    # ⑤ 月龄精度不明 -> UNKNOWN_AGE，不硬套阈值
    assert judge({"months": 18, "exact": False}, log)["verdict"] == "UNKNOWN_AGE"
    assert judge(None, log)["verdict"] == "UNKNOWN_AGE"

    # ⑥ 18-24 月龄过渡带：须高质量 + 共同观看
    solo = [{"kind": "recorded_animation", "minutes": 10}]
    assert judge(20, solo)["verdict"] == "EXCEEDS"
    coview = [{"kind": "educational_app", "minutes": 25,
               "co_viewed": True, "high_quality": True}]
    assert judge(20, coview)["verdict"] == "OK"

    # ⑦ 超出指南范围（>5 岁）不硬判
    assert judge(72, at_limit)["verdict"] == "OUT_OF_SCOPE"

    # ⑧ 分账：同一批日志里超限 / 放行的条数（正文引用的就是这些数）
    suite = [
        (12, [{"kind": "recorded_animation", "minutes": 20}]),
        (30, [{"kind": "recorded_animation", "minutes": 60}]),
        (30, [{"kind": "live_video_call", "minutes": 50},
              {"kind": "recorded_animation", "minutes": 30}]),
        (12, [{"kind": "live_video_call", "minutes": 45}]),
        (20, [{"kind": "recorded_animation", "minutes": 10}]),
        (20, [{"kind": "educational_app", "minutes": 25,
               "co_viewed": True, "high_quality": True}]),
        (36, [{"kind": "recorded_animation", "minutes": 61}]),
    ]
    from collections import Counter
    c = Counter(judge(a, s)["verdict"] for a, s in suite)
    assert (c["EXCEEDS"], c["OK"]) == (3, 4), c
    assert sum(1 for a, s in suite if judge(a, s)["verdict"] == "EXCEEDS"
               and judge(a, s)["must_do"]) == 3
    # 两条混算日志：naive 总分超上限，而正确判定为 OK -> 混算会翻面
    flips = [s for a, s in (suite[2], suite[3])]
    assert all(judge(a, s)["verdict"] == "OK" for a, s in (suite[2], suite[3]))
    assert all(naive_total_minutes(s) > 0
               and judge(a, s)["limit"] is not None
               and naive_total_minutes(s) > judge(a, s)["limit"]
               for a, s in (suite[2], suite[3])), flips
    print("同一日志(通话40+动画20): 12月龄=%s / 30月龄=%s"
          % (judge(12, log)["verdict"], judge(30, log)["verdict"]))
    print("上限边界: 30月龄看60分钟=%s / 看61分钟=%s"
          % (judge(30, at_limit)["verdict"],
             judge(30, [{"kind": "recorded_animation", "minutes": 61}])["verdict"]))
    print("混算翻面: %d 条（naive 总分超上限而正确判定为 OK）" % len(flips))
    print("7 条用例分账: EXCEEDS=%d OK=%d" % (c["EXCEEDS"], c["OK"]))
    print("[✓] Skill-Digital-Wellbeing-Screen-Time-Model 测试通过")


if __name__ == "__main__":
    run_demo()
```

---

## ④ 技能关联

- **前置**：[[Skill-Baby-Age-Aware-Recommendation]]（先把月龄定下来再谈内容——本卡所有分支都要求精确月龄）
- **可组合**：[[Skill-AI-Parenting-Advice-Hallucination-Guard]]（同域同族的规则型护栏，判定同样按「月龄 × 动作」而非关键词/总量）
- **延伸**：[[Skill-Cognitive-Load-UX-Optimizer]]（使用时长之外，界面复杂度是数字健康的第二个维度）
- **可组合**：[[Skill-AI-Consumer-Wellbeing-Ethics]]（屏幕时间门禁是消费者福祉伦理在产品侧的一个可执行落点）

---

## ⑤ 商业价值评估

- **ROI 预估**：
  - 降低误拦：按总时长判会误报通话型家庭（③ 实测 2 条混算日志翻面），改用「月龄 × 内容类型」后误报归零
    → 提醒功能不被家长关掉，按替代 1 名运营人均 30% 工时估 **¥3~6 万/年**；
  - 降低口碑与监管风险：16 个站点中 8 个有儿童隐私/数字健康相关要求（COPPA、UK Age Appropriate Design 等），
    一次口径错误被职业家长公开指出的事件处置成本按 **¥20~80 万** 计；
  - 内容侧顺带收益：18-24 月龄「高质量 + 共同观看」门可直接驱动教育类内容推荐，提升该带内容渗透
    （③ 实测 25 分钟共看高质量教育 App 判 OK），按渗透 +5% × 该带月活估 **¥5~15 万/年**；
  - **年化综合 ROI：¥10~30 万**（口径：以公开儿科指南条目为判据的规则门禁，非效果证明；
    不含品牌信任损失与监管罚款，这两项不可估但不为零）。
- **未验证项**：① 上限数字随 AAP 指南版本变化，本卡用的是 2016 版口径，**未核对最新版**；
  ② 「高质量节目」「共同观看」在真实产品里由谁标注、何种粒度，尚未定义；
  ③ 误拦→关提醒的因果链（场景 A）是机制推断，**未经 A/B 实测**；
  ④ 8 个站点的儿童数字健康要求只做了数量估计，未逐站点核对法条。
- **实施难度**：⭐⭐☆☆☆（判定逻辑简单；难点在**月龄带的指南版本由谁维护、高质量内容标签谁定义**）
- **优先级**：⭐⭐⭐⭐☆（面向家长的合规说明是母婴品类的信任底线；不是增长功能，但错了会被公开指出）
- **评估依据**：AAP 屏幕时间建议（18 月龄以下避免屏幕媒体、视频通话除外；2-5 岁每天高质量节目不超过 1 小时）；
  ③ 代码实测的分账数字（同一日志 12 月龄 EXCEEDS / 30 月龄 OK、混算 80 > 60、60 == 60 放行）。
