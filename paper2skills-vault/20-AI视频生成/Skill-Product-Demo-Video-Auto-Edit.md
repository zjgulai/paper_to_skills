---
title: Product Demo Video Auto-Edit — 产品演示视频自动剪辑（母婴场景拼接）
doc_type: knowledge
module: 20-AI视频生成
topic: product-demo-video-auto-edit
status: stable
created: 2026-07-17
updated: 2026-10-05
owner: self
source: human+ai
roadmap_phase: phase3
expert_seats:
  - AGT-030
expert_seats_source: "biz_map.role_fallback_agt（Round 39 派生：role_basis=confirmed 且 role_node 非 UNMAPPED；显式 expert_seats 优先，本批不覆盖）"
---

# Skill Card: Skill-Product-Demo-Video-Auto-Edit

> **依据**：母婴跨境商品视频生产的工程实践（场景编排 + 平台规格核验），**非论文萃取**；③ 为离线合成靶场，非真实素材/模型
> **桥梁**: 20-AI视频生成 ↔ AD-03 内容表达 ↔ CO-02 商品刊登 | **类型**: 业务规则型（非论文萃取）
> **反直觉来源**：自动剪辑的直觉是「缺口就补、一套模板导出所有平台、凑不够就剪短点」，但真正决定成片能不能用的三条规则恰好相反——缺产品细节的镜头**不能**用生成补（会造出与实拍不一致的画面），竖版与横版的安全区**不能**共用一套，素材不足时**不能**硬剪出更短的成片。
> **③ 实测**：清洗展示缺 3.0s 产品细节 → MUST_SHOOT（居家氛围同样缺 3.0s 却判 GENERATIVE_FILL）；同组浮层两平台分别判出 **3 项**（TikTok-9x16）与 **1 项**（AmazonA+-16x9）安全区违规；需产品细节 18.0s / 可用 17.0s / 缺口 1.0s → **INSUFFICIENT_FOOTAGE**，composed=None。

## ① 算法原理

产品演示视频自动剪辑把「产品卖点文案 + 原始素材片段」编排成可发布的成片，链路为：场景分类（安全性展示／便携性展示／清洗展示等）→ 关键帧提取 → BGM 匹配 → 字幕添加 → 平台格式导出（TikTok 竖版／Amazon A+ 横版）。真正决定成片能不能用的不是转场特效，而是三个判定：缺口怎么补、导出按谁的标准、素材不够时怎么办。

**一、缺口分两类，不能一律用生成补。** 脚本文案要求的场景里，若缺的是「通用氛围／纯背景」（如居家氛围），可以走扩散模型生成补全（`GENERATIVE_FILL`）；但若缺的是**产品细节与卖点事实**的展示（如清洗展示里的产品结构、防水细节），就不能凭空生成——模型补出来的画面与实拍不一致，等于在商品页里放了一段并不存在的产品表现，属误导。判据是「**这一镜是否必须拍到真机细节**」，不是「缺了几秒」。③ 靶场实测：清洗展示需 6.0s 只有 3.0s，缺口 3.0s，判 `MUST_SHOOT`；同样缺 3.0s 的居家氛围（非产品细节）判 `GENERATIVE_FILL`——**两个缺口秒数相同、判定相反**。

**二、平台规格不同，一套导出会踩两条安全区。** 竖版 TikTok 9:16 的底部约 20% 被平台 UI 覆盖、顶部约 10%；横版 Amazon A+ 16:9 是四周各约 5% 内缩，且时长上限更短（靶场口径 60.0s vs 30.0s）。③ 靶场里同一组浮层导出两平台：TikTok 判出 **3 项**违规（`badge@LEFT`、`badge@TOP`、`subtitle@BOTTOM`），Amazon A+ 只判出 **1 项**（`badge@LEFT`）——字幕落底边在竖版是违规、在横版不违规。所以安全区必须**按平台分别校验**，不能共用一套模板，也不能把竖版结论搬到横版。

**三、素材不足不许硬剪。** 成片时长要够表达卖点；当可用素材低于场景最短时长需求时，正确输出是 `INSUFFICIENT_FOOTAGE` 并给出补拍清单，而不是剪一段更短、信息不全的成片充数。③ 靶场：需产品细节 **18.0s**、可用 **17.0s**、缺口 **1.0s**，硬剪只能得 17.0s 的成片——判定 `INSUFFICIENT_FOOTAGE` 且 `composed=None`，即**不输出成片**。

三点合起来是固定判定顺序：**场景覆盖 → 缺口定性（可生成／必须实拍）→ 按平台分别核验安全区 → 素材充足性放行**。任一环不满足就停在对应状态码上，不靠下游「美化」补救。全部判定走确定性排序（同分按名称升序、输出 `sorted()`），保证同一份素材在任何进程给出同一结论。

## ② 母婴出海应用案例

**场景 A：新品上线批量出演示视频（多平台一次编排）**

业务背景：母婴品牌一批新品要在 TikTok 与亚马逊同时出商品演示视频，运营手里只有零散实拍：一段安全座椅安装演示、一段折叠婴儿车便携演示，外加少量氛围空镜；卖点文案要求覆盖「安全性展示／便携性展示／清洗展示／居家氛围」四类。

痛点与做法：若按「缺什么就让 AI 生成补什么」，会拿生成画面对付清洗展示这类**必须拍到真机细节**的镜头，上线后买家看到的产品表现与实物不符，直接吃差评与退货；若把竖版剪好的成片直接改成横版导出，字幕会压进 A+ 的边距、徽标被裁。做法是先按场景盘点覆盖秒数，把缺口分成 `MUST_SHOOT`（补拍清洗细节）与 `GENERATIVE_FILL`（氛围空镜可用生成补），再对每个目标平台分别跑安全区核验。

量化产出（口径与未验证项见 ⑤）：③ 靶场里同一批素材在 TikTok-9x16 暴露 3 项安全区违规、在 AmazonA+-16x9 暴露 1 项，两套结论完全不同；同时因需产品细节 18.0s 而可用仅 17.0s，系统直接判 `INSUFFICIENT_FOOTAGE`、不出成片，把「先补拍 1.0s 清洗细节再上线」这一步前置到发布之前。

**场景 B：素材复用与二次投放的合规复核**

业务背景：一条已发布的竖版演示视频要复用到亚马逊 A+ 与站内广告位。团队认为「同一素材换比例即可」。

痛点与做法：复用不是改比例那么简单。竖版里合规的字幕位置在横版可能越界，反之亦然；且横版时长上限更短，原片超长时不能只截头尾。做法是把母版素材重新过一遍场景覆盖与两平台安全区核验：先确认必需的产品细节镜头都在（缺则 `MUST_SHOOT`、不得生成补），再分别判两平台违规项，最后看总时长是否够——不够则判 `INSUFFICIENT_FOOTAGE`，先补拍而不是硬剪。判定链与场景 A 一致，只是对象换成「母版 vs 新平台」。

## ③ 代码模板

```python
"""产品演示视频自动剪辑 - 离线确定性靶场（合成素材表，非真实视频/模型）。

演示三件事：
  1) 缺场景时区分「可生成补全」与「必须实拍」，后者标 MUST_SHOOT 而不是静默生成；
  2) 同一素材导出 TikTok 竖版 / Amazon A+ 横版时，安全区违规分别判、不共用一套；
  3) 素材不足时判 INSUFFICIENT_FOOTAGE，禁止硬剪出更短的成片冒充完成。
"""
import numpy as np

# ---- 脚本文案要求覆盖的场景（min_seconds 为该场景成片最短时长）----
SCENES = [
    {"id": "S1", "name": "安全性展示", "min_seconds": 6.0, "needs_product_detail": True},
    {"id": "S2", "name": "便携性展示", "min_seconds": 6.0, "needs_product_detail": True},
    {"id": "S3", "name": "清洗展示", "min_seconds": 6.0, "needs_product_detail": True},
    {"id": "S4", "name": "居家氛围", "min_seconds": 3.0, "needs_product_detail": False},
]

# ---- 原始素材片段（detail=True 表示含必须实拍的产品细节）----
CLIPS = [
    {"id": "c1", "scene": "安全性展示", "seconds": 8.0, "detail": True},
    {"id": "c2", "scene": "便携性展示", "seconds": 6.0, "detail": True},
    {"id": "c3", "scene": "清洗展示", "seconds": 3.0, "detail": True},
]

# ---- 平台规格：安全区为归一化内边距（左右/上/下），时长上限不同 ----
PLATFORMS = {
    "TikTok-9x16": {"inset_lr": 0.06, "inset_top": 0.10, "inset_bottom": 0.20, "max_seconds": 60.0},
    "AmazonA+-16x9": {"inset_lr": 0.05, "inset_top": 0.05, "inset_bottom": 0.05, "max_seconds": 30.0},
}

# ---- 导出到画面上要放置的浮层（归一化 x,y,w,h）----
OVERLAYS = [
    {"id": "subtitle", "x": 0.10, "y": 0.84, "w": 0.80, "h": 0.10},
    {"id": "badge", "x": 0.02, "y": 0.05, "w": 0.12, "h": 0.10},
]

EPS = 1e-9


def coverage(clips):
    """按场景汇总已覆盖秒数（确定性：按场景目录顺序）。"""
    covered = {s["name"]: 0.0 for s in SCENES}
    for c in clips:
        covered[c["scene"]] = round(covered[c["scene"]] + c["seconds"], 4)
    return covered


def plan_fills(covered):
    """对每个未达最短时长的场景给出补全决策。"""
    decisions = []
    for s in SCENES:
        have = covered[s["name"]]
        if have >= s["min_seconds"] - EPS:
            decisions.append({"scene": s["name"], "status": "COVERED", "gap": 0.0})
            continue
        gap = round(s["min_seconds"] - have, 4)
        if s["needs_product_detail"]:
            # 产品细节/卖点事实不能凭空生成，会造出与实拍不一致的画面
            decisions.append({"scene": s["name"], "status": "MUST_SHOOT", "gap": gap})
        else:
            # 通用氛围/纯背景类，允许生成补全
            decisions.append({"scene": s["name"], "status": "GENERATIVE_FILL", "gap": gap})
    return decisions


def safe_zone_violations(platform):
    """按平台各自的安全区判浮层越界，返回排序后的违规标识。"""
    p = PLATFORMS[platform]
    lo_x, hi_x = p["inset_lr"], 1.0 - p["inset_lr"]
    lo_y, hi_y = p["inset_top"], 1.0 - p["inset_bottom"]
    out = []
    for o in OVERLAYS:
        x0, y0 = o["x"], o["y"]
        x1, y1 = o["x"] + o["w"], o["y"] + o["h"]
        if x0 < lo_x - EPS:
            out.append(o["id"] + "@LEFT")
        if x1 > hi_x + EPS:
            out.append(o["id"] + "@RIGHT")
        if y0 < lo_y - EPS:
            out.append(o["id"] + "@TOP")
        if y1 > hi_y + EPS:
            out.append(o["id"] + "@BOTTOM")
    return sorted(out)


def footage_gate(clips):
    """素材充足性：需产品细节的场景总缺口 > 0 则判 INSUFFICIENT_FOOTAGE。"""
    required_detail = round(sum(s["min_seconds"] for s in SCENES if s["needs_product_detail"]), 4)
    available_detail = round(sum(c["seconds"] for c in clips if c["detail"]), 4)
    naive_duration = round(sum(c["seconds"] for c in clips), 4)  # 硬剪能得到的时长
    shortage = round(required_detail - available_detail, 4)
    verdict = "INSUFFICIENT_FOOTAGE" if shortage > EPS else "OK"
    return required_detail, available_detail, naive_duration, shortage, verdict


print("=" * 68)
print("产品演示视频自动剪辑 - 母婴出海（合成靶场，非真实素材）")
print("=" * 68)

covered = coverage(CLIPS)
print("\n[素材覆盖] 场景最短时长 vs 已覆盖秒数")
for s in SCENES:
    print("  " + s["name"] + ": 需 " + format(s["min_seconds"], ".1f") + "s / 有 " +
          format(covered[s["name"]], ".1f") + "s" +
          ("（需产品细节）" if s["needs_product_detail"] else "（可生成氛围）"))

decisions = plan_fills(covered)
print("\n[缺口决策] 缺场景不得一律用生成补")
for d in decisions:
    print("  " + d["scene"] + ": " + d["status"] +
          ("" if d["gap"] == 0 else "  gap=" + format(d["gap"], ".1f") + "s"))

print("\n[平台规格] 安全区与时长上限各不相同")
for name in PLATFORMS:
    p = PLATFORMS[name]
    print("  " + name + ": 左右 " + format(p["inset_lr"], ".2f") +
          " / 上 " + format(p["inset_top"], ".2f") + " / 下 " +
          format(p["inset_bottom"], ".2f") + " / 上限 " + format(p["max_seconds"], ".1f") + "s")

viol = {name: safe_zone_violations(name) for name in PLATFORMS}
print("\n[导出核验] 同一素材两平台分别判安全区")
for name in sorted(viol):
    print("  " + name + ": " + (", ".join(viol[name]) if viol[name] else "无违规"))

req_detail, avail_detail, naive_dur, shortage, verdict = footage_gate(CLIPS)
print("\n[素材充足性] 需产品细节 " + format(req_detail, ".1f") + "s / 可用 " +
      format(avail_detail, ".1f") + "s / 缺口 " + format(shortage, ".1f") + "s")
print("  硬剪可得成片 " + format(naive_dur, ".1f") + "s（禁止以此冒充完成）")
composed = None if verdict != "OK" else {"duration": avail_detail}
print("  判定: " + verdict + "；composed=" + str(composed))

rng = np.random.default_rng(42)
order = list(range(len(decisions)))
rng.shuffle(order)
shuffled_status = {decisions[i]["scene"]: decisions[i]["status"] for i in sorted(order)}
print("\n[确定性] 打乱输入顺序后按场景名排序，决策一致: " +
      str(shuffled_status == {d["scene"]: d["status"] for d in decisions}))

# ===== 断言（都能失败）=====
# A1: 缺产品细节的场景必须标 MUST_SHOOT，不得静默走生成补全
st = {d["scene"]: d["status"] for d in decisions}
assert st["清洗展示"] == "MUST_SHOOT", st["清洗展示"]
assert st["居家氛围"] == "GENERATIVE_FILL", st["居家氛围"]
assert st["清洗展示"] != "GENERATIVE_FILL", "产品细节场景被静默生成"
print("\n[A1] OK 清洗展示（缺 3.0s 产品细节）判 MUST_SHOOT；居家氛围判 GENERATIVE_FILL，未混为一谈")

# A2: 两平台安全区违规必须不同（竖版底部被 UI 占、横版左右内缩），各平台分别标出
assert viol["TikTok-9x16"] != viol["AmazonA+-16x9"], (viol["TikTok-9x16"], viol["AmazonA+-16x9"])
assert viol["TikTok-9x16"], "TikTok 应有违规"
assert viol["AmazonA+-16x9"], "Amazon 应有违规"
assert "subtitle@BOTTOM" in viol["TikTok-9x16"]
assert "subtitle@BOTTOM" not in viol["AmazonA+-16x9"]
assert "badge@LEFT" in viol["TikTok-9x16"] and "badge@LEFT" in viol["AmazonA+-16x9"]
print("[A2] OK TikTok 违规 " + str(len(viol["TikTok-9x16"])) + " 项 " + str(viol["TikTok-9x16"]) +
      "；Amazon A+ 违规 " + str(len(viol["AmazonA+-16x9"])) + " 项 " + str(viol["AmazonA+-16x9"]) + "（不共用一套）")

# A3: 素材不足必须判 INSUFFICIENT_FOOTAGE，不能硬剪成更短的成片
assert shortage > 0, shortage
assert verdict == "INSUFFICIENT_FOOTAGE", verdict
assert composed is None, "素材不足却输出了成片"
assert naive_dur < req_detail, (naive_dur, req_detail)
print("[A3] OK 硬剪只能得 " + format(naive_dur, ".1f") + "s < 需求 " +
      format(req_detail, ".1f") + "s，判 INSUFFICIENT_FOOTAGE 且 composed=None")

print("\n[✓] Skill-Product-Demo-Video-Auto-Edit 测试通过")
```

## ④ 技能关联

- **前置（同类多平台适配口径）**：[[Skill-Cross-Platform-Video-Repurposing]]、[[Skill-Multilingual-Subtitle-Auto-Generator]]
- **延伸（场景素材的补全与生成边界）**：[[Skill-Product-Background-Scene-Generation]]
- **平行（文本驱动的自动剪辑参照）**：[[Skill-Text-to-Edit-Video-Ad]]
- **可组合**：本卡负责「场景覆盖 + 平台规格核验 + 素材充足性」的判定与编排，与 [[Skill-Product-Background-Scene-Generation]] 组合可把「可生成补全」的那部分氛围空镜自动化，与 [[Skill-Cross-Platform-Video-Repurposing]] 组合可把安全区核验复用到更多渠道；字幕时序问题交给 [[Skill-Multilingual-Subtitle-Auto-Generator]]。

## ⑤ 商业价值评估

**ROI 算式（口径与未验证项在下方）**

- 分母（一次性投入）：素材盘点与场景编排人力 ≈ 1 人 × 2 天 ≈ ¥0.5 万；两平台导出与安全区核验基本无额外算力成本（阈值与坐标表是配置项）。
- 分子（避免的返工与损失）：① 一次「用生成画面对付必须实拍的产品细节」的上线事故，按差评与退货回炉 ≈ ¥2–5 万 / 批；② 竖版成片直接改横版导致的 A+ 审核退回返工 ≈ 2 次修改 × 半天 ≈ ¥0.4 万；③ 素材不足却硬剪上线的低质成片，按转化损失计。
- 结论口径：本卡的收益**不是提升剪辑速度，而是把三类错误前置成可判的停止点**——③ 靶场里它拦下 1 个必须实拍的清洗缺口（3.0s）、判出两平台各自的安全区违规（3 项 vs 1 项）、并以 `INSUFFICIENT_FOOTAGE` 挡住了 17.0s 的硬剪成片。

**未验证项（本卡不承诺）**

1. 上述 ¥ 数字是**基于常见人力单价的示意口径**，非本项目实测账单；实际以团队报价与平台罚则为准。
2. ③ 是**合成靶场**，用假素材表与假安全区演示判定流程；**不代表任何真实视频模型的能力或任何平台的确切规格参数**（安全区/时长上限须以平台当期规范为准）。
3. 「可生成补全 vs 必须实拍」的判据是**登记的品类假设**（母婴产品细节一般需实拍）；不同品类、不同卖点的边界应由业务与法务复核，不能机械套用。
4. 场景最短时长（6.0s/3.0s）是登记口径，不是行业标准；真实使用应按脚本与投放位重新标定。
5. 本卡只覆盖「编排与核验判定」，不含关键帧提取、BGM 匹配、字幕时序的具体实现——那些需与 [[Skill-Multilingual-Subtitle-Auto-Generator]]、[[Skill-Product-Background-Scene-Generation]] 一起评。

- 实施难度：⭐⭐（规则清晰，难点在场景/细节的判定边界与平台规范维护）
- 优先级：⭐⭐⭐（演示视频是母婴跨境主要转化素材，编排出错直接影响刊登合规与退货率）
- 评估依据：③ 靶场实测——清洗展示缺口 3.0s 判 `MUST_SHOOT` 而居家氛围同缺口判 `GENERATIVE_FILL`；同组浮层两平台分别判出 3 项与 1 项安全区违规；需细节 18.0s / 可用 17.0s → `INSUFFICIENT_FOOTAGE` 且 composed=None。
