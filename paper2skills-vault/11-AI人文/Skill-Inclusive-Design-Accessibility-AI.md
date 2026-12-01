---
title: 包容性设计无障碍检查器 — 纯红文案看着醒目，对比度其实只有 4.0
doc_type: knowledge
module: 11-AI人文
topic: inclusive-design-accessibility
status: stable
created: 2026-07-17
updated: 2026-10-04
owner: self
source: human+ai
roadmap_phase: phase3
---

# Skill Card: 包容性设计无障碍检查器 — 按 WCAG 相对亮度真算，不凭颜色深浅

> **依据**：WCAG 2.1 AA（具体阈值以 W3C 规范为准，本卡只做检查器不做认证）
> **桥梁**: 11-AI人文 ↔ AD-03 内容表达 ↔ IO-08 产品准入 | **类型**: 业务规则型（非论文萃取）
> **反直觉来源**：无障碍里最容易做错的一步是「用眼睛判对比度」。③ 实测：纯红 `#FF0000` 白底
> 只有 **3.998**；灰色 `#767676` 恰好过线 **4.542**，而只差 1/255 的 `#777777` 是 **4.478** 不达标 ——
> 两个颜色肉眼分不出来，结论却相反。同一个 24px 购物车图标，加 10px padding 后总点击区
> **44px 合规**，加 4px 就是 32px 不达标：**44 量的是含 padding 的总尺寸，不是图标本身**。

---

## ① 算法原理

核心是把「看起来够清晰」换成三条**可复算**的判据，让界面无障碍从设计评审的主观感觉，
变成上线前能自动拦截的规则（母婴跨境移动端场景尤其极端：单手抱娃、夜间喂奶弱光、焦虑状态）。

### 判据一：对比度必须按 WCAG 相对亮度公式真算

每个通道先线性化：`c_lin = ((c/255+0.055)/1.055)^2.4`（`c/255 <= 0.03928` 时退回 `c/255/12.92`），
再加权 `L = 0.2126*R + 0.7152*G + 0.0722*B`，对比率 `= (L_亮+0.05)/(L_暗+0.05)`。
AA 要求：正文 **4.5:1**、大字 **3:1**（大字指 ≥24px，或 ≥18.66px 的粗体）。

**关键陷阱**：颜色看起来深、或者看着差得远，都**不作数**。③ 实测给出两个方向的证据 ——
`#FF0000` 纯红在白底上只有 **3.998**（醒目不等于够对比），14px 正文判不达标；同一抹红
改成 20px 粗体后门槛降到 3.0，3.998 就合规，**结论取决于字号而不是颜色**。反向的真证据是
`#767676`（**4.542**，恰好过线）与 `#777777`（**4.478**，不达标）—— 两者每个通道只差 1/255，
肉眼几乎分不出，结论却相反。这就是「必须真算、不能凭感觉」最硬的一条。

### 判据二：点击目标 44x44 是含 padding 的总尺寸

44px 指**可点击区域**的边长，不是图标的视觉尺寸。③ 实测：24px 视觉图标 + 10px padding
`= 44`，**恰好合规**；同样 24px 图标 + 4px padding `= 32`，不达标。所以「图标太小」
不能直接判失败 —— 先看它周围有没有把热区补到 44。

### 判据三：正文最小字号 + 单手可达区（拇指热区）

正文 floor 取 16px（caption / label 放宽到 12px），③ 里 11px 的法务文案判不达标。
拇指热区取视口高度的 **40%–95%** 竖带：单手场景下屏幕顶部最难够到，③ 里 `y=0.10`
的搜索框与 `y=0.15` 的关闭按钮都判不可达。

### 边界与实测口径

**恰好 4.5 判达标**（判据是 `>=`）：③ 断言 `passes_aa(4.5, 4.5)` 为真、`4.4999` 为假。
整套 checkout fixture 共 **8 个元素、5 个不合格**，问题分布 **CONTRAST 2 / TARGET 1 / FONT 1 / REACH 2**。
其中购物车图标（24px 视觉尺寸）被直觉判「太小」，实测含 padding 后 44px 合规；而纯红价格
（看着醒目）实测 3.998 不达标 —— **两个方向的误判都存在**，所以检查器要同时给出「该拦的拦下了」
与「不该拦的没拦」两类证据。⚠️ 阈值与 fixture 是测试夹具（依据为 WCAG 2.1 AA 公开条款）；
真实上线须由设计 / 合规模块维护阈值并版本化，本卡代码不构成无障碍认证。

---

## ② 母婴出海应用案例

### 场景 A：夜间喂奶弱光下单的商详页 —— 对比度与字号

**业务问题**：新手父母常在凌晨弱光下、半睡状态单手翻商详页。浅灰辅助文案（规格、产地、
认证号）在设计稿的亮屏预览里「看着清楚」，一到真实弱光环境就糊成一片；而平台与市场
（欧盟 EAA、美国 ADA 相关诉讼）正把无障碍变成**上架准入**问题，不是体验优化。

**数据要求**：每个文本元素给出前景色、背景色、字号、是否粗体（前 4 项即可判对比度）；
页面级给出视口高度。

**做法**：用 ③ 的 `check_contrast` 逐元素算对比率，正文 <4.5、大字 <3 直接标红。
实测：`#767676` 灰字 **4.542 通过**、`#777777` **4.478 不通过**、纯红价格 **3.998 不通过** ——
同为「看起来还行的颜色」，判据把它们分成两档。

**预期产出（量化）**：8 个元素里 **2 个对比度不合格**（纯红价格 3.998、边界灰 4.478）。
**业务价值**：把「弱光看不清」从上线后的差评 / 退货动因，前移到上线前的拦截面；
一次因可读性差导致的商详跳出，乘以母婴品类的大促流量，是直接被漏掉的 GMV。

### 场景 B：单手抱娃时的加购与关闭按钮 —— 点击目标与拇指热区

**业务问题**：一手抱婴儿时，拇指够不到屏幕顶部，误触与「点不中」同时发生；把关闭按钮做成
24px 小图标、紧贴屏幕顶部，是移动端最常见的两处硬伤。

**数据要求**：每个可交互元素给出视觉尺寸、padding、以及中心点的纵向位置（像素 + 视口高）。

**做法**：`check_target` 用 `视觉尺寸 + 2*padding` 判 44；`check_thumb_reach` 判是否落在
40%–95% 竖带。

**预期产出（量化）**：③ 实测 24px 购物车图标 + 10px padding = **44 合规**（直觉会误判太小），
24px 关闭按钮 + 4px = **32 不达标**；`y=0.10` 的搜索框落在热区之外。
**业务价值**：把「单手可用」纳入加购 / 结算链路的门禁，直接关系移动端转化率 ——
母婴跨境的成交高峰多发生在非办公时段的家庭场景，可达性损失会成比例地吃掉转化。

---

## ③ 代码模板

```python
"""WCAG 2.1 AA 界面检查器（母婴跨境移动端）。

三条最容易把「看起来达标」当成「真的达标」的规则：
  1) 对比度必须按 WCAG 相对亮度公式真算，不能凭"颜色看起来够深"。
  2) 点击目标 44x44 是**含 padding 的总尺寸**；24px 的视觉图标 + 10px padding 也可能合规。
  3) 恰好 4.5 是达标（判据是 >=），不许把卡在门槛上的判成不达标。
"""


def _channel_lin(c):
    c = c / 255.0
    return c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4


def _hex_rgb(h):
    h = h.lstrip("#")
    return int(h[0:2], 16), int(h[2:4], 16), int(h[4:6], 16)


def rel_luminance(rgb_hex):
    r, g, b = _hex_rgb(rgb_hex)
    return 0.2126 * _channel_lin(r) + 0.7152 * _channel_lin(g) + 0.0722 * _channel_lin(b)


def contrast_ratio(fg, bg):
    l1, l2 = rel_luminance(fg), rel_luminance(bg)
    hi, lo = max(l1, l2), min(l1, l2)
    return (hi + 0.05) / (lo + 0.05)


def is_large_text(font_px, bold):
    # WCAG 大字：>=24px，或 >=14pt 粗体（约 18.66px）
    return font_px >= 24 or (bold and font_px >= 18.66)


def passes_aa(ratio, need):
    return ratio >= need  # 恰好 4.5 / 3.0 都算达标


def check_contrast(fg, bg, font_px, bold=False):
    need = 3.0 if is_large_text(font_px, bold) else 4.5
    ratio = contrast_ratio(fg, bg)
    return {"ratio": round(ratio, 3), "need": need, "pass": passes_aa(ratio, need)}


def check_target(visual_px, pad_px):
    total = visual_px + 2 * pad_px
    return {"total": total, "pass": min(total, total) >= 44}


def check_font(font_px, is_body=True):
    floor = 16 if is_body else 12
    return {"font_px": font_px, "floor": floor, "pass": font_px >= floor}


def check_thumb_reach(center_y, viewport_h):
    y = center_y / viewport_h
    return {"y_frac": round(y, 3), "pass": 0.40 <= y <= 0.95}


def inspect(elements):
    results = []
    for e in elements:
        issues = []
        c = check_contrast(e["fg"], e["bg"], e["font_px"], e.get("bold", False))
        if not c["pass"]:
            issues.append("CONTRAST %.2f<%.1f" % (c["ratio"], c["need"]))
        t = check_target(e["icon_px"], e.get("pad_px", 0))
        if not t["pass"]:
            issues.append("TARGET %d<44" % t["total"])
        f = check_font(e["font_px"], e.get("is_body", True))
        if not f["pass"]:
            issues.append("FONT %d<%d" % (f["font_px"], f["floor"]))
        r = check_thumb_reach(e["center_y"], e.get("viewport_h", 800))
        if not r["pass"]:
            issues.append("REACH y=%.2f" % r["y_frac"])
        results.append({"id": e["id"], "ratio": c["ratio"], "issues": issues,
                        "pass": not issues})
    return results


def run_demo():
    # 陷阱一：颜色看起来差得远，对比度却不达标 —— 纯红 #FF0000 在纯白上的对比率只有 4.0
    red_on_white = contrast_ratio("#FF0000", "#FFFFFF")
    assert red_on_white < 4.5, red_on_white
    assert abs(red_on_white - 3.998) < 0.01, red_on_white
    # 同一抹红当大号粗体时门槛降到 3.0，4.0 就合规 —— 结论取决于字号，不取决于颜色
    assert check_contrast("#FF0000", "#FFFFFF", 14, bold=False)["pass"] is False
    assert check_contrast("#FF0000", "#FFFFFF", 20, bold=True)["pass"] is True

    # 陷阱二：RGB 距离只差 1/255，一个达标一个不达标 —— 凭肉眼分不出来，必须真算
    r_76 = contrast_ratio("#767676", "#FFFFFF")
    r_77 = contrast_ratio("#777777", "#FFFFFF")
    assert r_76 >= 4.5 and r_77 < 4.5, (r_76, r_77)
    assert abs(r_76 - 4.54) < 0.01 and abs(r_77 - 4.48) < 0.01, (r_76, r_77)

    # 陷阱三：恰好 4.5 是达标（判据 >=），不许判不达标
    assert passes_aa(4.5, 4.5) is True
    assert passes_aa(4.4999, 4.5) is False

    # 陷阱四：44x44 是含 padding 的总尺寸 —— 24px 图标 + 10px padding = 44，合规
    assert check_target(24, 10)["pass"] is True
    assert check_target(24, 4)["pass"] is False

    fixture = [
        {"id": "cta_buy_now", "fg": "#FFFFFF", "bg": "#B5323E", "font_px": 16, "is_body": False,
         "bold": True, "icon_px": 200, "pad_px": 12, "center_y": 640},
        {"id": "price_tag", "fg": "#FF0000", "bg": "#FFFFFF", "font_px": 14, "is_body": False,
         "bold": False, "icon_px": 60, "pad_px": 8, "center_y": 480},
        {"id": "grey_caption", "fg": "#767676", "bg": "#FFFFFF", "font_px": 13, "is_body": False,
         "bold": False, "icon_px": 40, "pad_px": 4, "center_y": 500},
        {"id": "grey_borderline", "fg": "#777777", "bg": "#FFFFFF", "font_px": 13, "is_body": False,
         "bold": False, "icon_px": 40, "pad_px": 4, "center_y": 520},
        {"id": "icon_cart_tap", "fg": "#0C0C0C", "bg": "#F6F6F6", "font_px": 16, "is_body": False,
         "bold": False, "icon_px": 24, "pad_px": 10, "center_y": 660},
        {"id": "icon_close_tap", "fg": "#0C0C0C", "bg": "#F6F6F6", "font_px": 16, "is_body": False,
         "bold": False, "icon_px": 24, "pad_px": 4, "center_y": 120},
        {"id": "legal_note", "fg": "#333333", "bg": "#FFFFFF", "font_px": 11, "is_body": True,
         "bold": False, "icon_px": 40, "pad_px": 6, "center_y": 560},
        {"id": "top_search", "fg": "#0C0C0C", "bg": "#F6F6F6", "font_px": 16, "is_body": False,
         "bold": False, "icon_px": 120, "pad_px": 12, "center_y": 80},
    ]
    res = inspect(fixture)
    failed = [r for r in res if not r["pass"]]
    assert len(res) == 8, len(res)
    assert len(failed) == 5, failed
    # 被误认为达标的元素：购物车图标（24px 看起来太小于 44，但加上 padding 恰好合格）
    cart = next(r for r in res if r["id"] == "icon_cart_tap")
    assert cart["pass"] is True, cart
    # 纯红价格文案看起来醒目，实测对比度不达标：这就是"看着够深其实不够"的那一类
    price = next(r for r in res if r["id"] == "price_tag")
    assert price["pass"] is False and any("CONTRAST" in i for i in price["issues"]), price
    # 深玫红品牌按钮：底色深，白字实测达标
    cta = next(r for r in res if r["id"] == "cta_buy_now")
    assert cta["pass"] is True, cta
    # 灰底浅灰字与几乎同色的 #777777 结论相反，证明"凭肉眼"会误判
    g76 = next(r for r in res if r["id"] == "grey_caption")
    g77 = next(r for r in res if r["id"] == "grey_borderline")
    assert g76["pass"] is True and g77["pass"] is False, (g76, g77)
    issues_all = sorted(i.split()[0] for r in failed for i in r["issues"])
    from collections import Counter
    assert Counter(issues_all) == Counter(
        {"CONTRAST": 2, "TARGET": 1, "FONT": 1, "REACH": 2}), Counter(issues_all)
    print("元素 %d / 不合格 %d" % (len(res), len(failed)))
    print("checkout 整页对比度：[grey#767676 %.3f 通过] [grey#777777 %.3f 不通过] "
          "[red#FF0000 %.3f 不通过]" % (r_76, r_77, red_on_white))
    print("[✓] Skill-Inclusive-Design-Accessibility-AI 测试通过")


if __name__ == "__main__":
    run_demo()
```

---

## ④ 技能关联

- **前置**：[[Skill-Cognitive-Load-UX-Optimizer]]（沿用它的认知负荷口径：弱光 + 单手 + 焦虑会同时抬高界面负担，无障碍检查器是它在「看得清 / 点得到」这一层的落地门禁）
- **可组合**：[[Skill-Cross-Cultural-Content-Adaptation]]（同一套「判定不可跨市场复用」的口径：US 过审的对比度与字号，进入 DE / JP 后要按当地规范重新核，不能照抄）
- **延伸**：[[Skill-AI-Consumer-Wellbeing-Ethics]]（无障碍是「对弱势用户可用」的界面侧交付，与 AI 福祉伦理共用同一批「不能让特定人群吃亏」的判据）
- **可组合**：[[Skill-AI-Ethics-Fairness-Audit]]（可访问性缺口按人群分布不均时即公平性证据：老花 / 低视力用户的对比度损失会被公平性审计当成一组受保护特征）

---

## ⑤ 商业价值评估

- **ROI 预估（写成算式 + 口径）**：
  - 口径一（避免上线后返工）：一次商详页无障碍返工 = 设计 + 前端 + 回归约 **3 人日**，按综合人力 **¥1,500/人日** 计 → `3 * 1500 = ¥4,500/次`；若每季度因对比度 / 点击目标被判不合格的页面按 10 次估 → `10 * 4500 * 4 ≈ ¥18 万/年`。
  - 口径二（准入与合规风险）：欧盟 EAA 与美国 ADA 相关主张已把无障碍纳入上架与诉讼视野，一次渠道下架 / 法务应对的处置成本常在 **¥10~100 万**量级 —— 该项**不可估但不为零**，本卡不把它计入上面的年化数字。
  - 口径三（转化）：把「单手可达 + 弱光可读」纳入结算链路门禁，减少因点不中 / 看不清造成的跳出；按移动端转化相对提升 1%~2% 估，需接入真实埋点才能定量，**当前未验证**。
  - **年化综合 ROI（仅口径一，可验证部分）：≈ ¥18 万**；口径二、三为**未验证项**（前者缺真实法务成本，后者缺埋点数据），不计入数字，避免把「口径」变成「结论」。
- **实施难度**：⭐⭐☆☆☆（算法本身是四个纯函数；难在**阈值由谁维护、多久随规范版本复核一次**）
- **优先级**：⭐⭐⭐⭐☆（它同时服务体验与准入两条线，且可在 CI 里当门禁自动跑；在母婴跨境里，用户处于单手 / 弱光 / 焦虑状态的比例远高于通用电商）
- **评估依据**：③ 的真实 stdout（8 个元素 / 5 个不合格；`#767676` 4.542 通过、`#777777` 4.478 不通过、纯红 3.998 不通过）+ WCAG 2.1 AA 公开阈值；ROI 口径一为可复算人力估算，口径二 / 三为已标注的未验证项。
