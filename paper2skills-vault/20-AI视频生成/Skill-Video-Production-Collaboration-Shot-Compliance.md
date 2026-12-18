---
doc_type: skill-card
module: 20-AI视频生成
topic: 视频制作协作与母婴镜头合规审查
title: Skill-Video-Production-Collaboration-Shot-Compliance
domain: 20-AI视频生成
expert_seats: ["AGT-031"]
tags: [video-production, shot-verification, brand-safety, compliance, c-053, agt-031]
source: arxiv:2610.33377
created: 2026-12-02
roadmap_phase: phase4
---

# 视频制作协作与母婴镜头合规审查（Video Production & Shot Compliance）

> **归属数字专家**：`AGT-031`（绘影 · 视觉视频与素材生产） | **画布定位**：`C-053` 共用制作支持 · 视觉简报、视频分镜协作与母婴镜头安全合规

## ① 算法原理

母婴类目视频广告（TikTok / Meta / Amazon A+ 视频）极易因单个镜头违规而整条拒审或封号，例如：婴儿床内出现松软枕头/毛毯（违反安全睡眠规范）、汽车安全座椅安全带扭曲未扣紧、或字幕口播出现夸大疗效宣称。

参考镜头级视频广告验证基准 **AdShot**（`arXiv:2610.33377`）与跨模态合规审查框架，本 Skill 将视频生产协作拆解为 **镜头清单（Shot List）契约 + 跨模态合规门禁**：
1. **分镜时长与结构完整度**：校验开篇 3 秒钩子（Hook）、核心功能演示镜头、安全使用示范与结尾 CTA 时长是否落在平台节奏窗口内。
2. **镜头级儿童安全与跨模态校验**：逐镜头核查画面场景标签、字幕文本与口播关键词是否触发母婴安全红线（如无监护涉水、不安全睡姿、未扣安全带）。
3. **按需制作协作回传**：仅在结构与合规全绿后放行成片交付至投放席位。

## ② 母婴出海应用场景

1. **安全座椅与婴儿床广告上线前逐镜头安全预审**：自动拦截“婴儿床内堆放毛绒玩具”或“安全带搭扣位置过低”等高危画面，避免广告拒审与品牌安全事故。
2. **15s / 30s 多版本剪辑节奏校验**：确保长视频剪辑为 15 秒短视频投放变体时，核心卖点与安全免责字幕未被误裁。
3. **内部拍摄与外部达人成片统一验收**：按同一套分镜清单和合规门禁验收素材，减少返工重拍成本。

## ③ 代码模板

```python
from typing import Dict, List


def audit_video_shots_compliance(
    shots: List[Dict[str, object]],
    prohibited_visual_tags: List[str],
    prohibited_audio_phrases: List[str],
    max_total_sec: float = 35.0,
) -> Dict[str, object]:
    """逐镜头核验视频分镜时长、卖点覆盖与母婴安全跨模态合规."""
    total_sec = round(sum(float(s["duration_sec"]) for s in shots), 2)
    has_hook = any(s.get("role") == "hook" and float(s["duration_sec"]) <= 3.5 for s in shots)
    has_demo = any(s.get("role") == "demo" for s in shots)

    violations: List[str] = []
    if total_sec > max_total_sec:
        violations.append("DURATION_EXCEEDED")
    if not has_hook:
        violations.append("MISSING_3S_HOOK")
    if not has_demo:
        violations.append("MISSING_PRODUCT_DEMO")

    for s in shots:
        sid = s["shot_id"]
        vtags = {str(t).lower() for t in s.get("visual_tags", [])}
        for bad in prohibited_visual_tags:
            if bad.lower() in vtags:
                violations.append(f"{sid}:VISUAL:{bad}")
        audio = str(s.get("subtitle_or_audio", "")).lower()
        for phrase in prohibited_audio_phrases:
            if phrase.lower() in audio:
                violations.append(f"{sid}:AUDIO:{phrase}")

    return {
        "total_sec": total_sec,
        "violations": sorted(violations),
        "decision": "APPROVE_VIDEO_RENDER" if not violations else "REJECT_RESHOOT_OR_EDIT",
    }


if __name__ == "__main__":
    proh_v = ["loose_blanket_in_crib", "unbuckled_harness"]
    proh_a = ["100% prevents sids", "medical cure"]

    good_shots = [
        {"shot_id": "S1", "role": "hook", "duration_sec": 2.5, "visual_tags": ["parent_holding_baby"], "subtitle_or_audio": "Night feeding made calm"},
        {"shot_id": "S2", "role": "demo", "duration_sec": 12.0, "visual_tags": ["accurate_temp_display"], "subtitle_or_audio": "Heats to 37C in minutes"},
    ]
    ok = audit_video_shots_compliance(good_shots, proh_v, proh_a)
    assert ok["decision"] == "APPROVE_VIDEO_RENDER"

    bad_shots = good_shots + [
        {"shot_id": "S3", "role": "broll", "duration_sec": 4.0, "visual_tags": ["loose_blanket_in_crib"], "subtitle_or_audio": "Sleep worry-free"}
    ]
    bad = audit_video_shots_compliance(bad_shots, proh_v, proh_a)
    assert bad["decision"] == "REJECT_RESHOOT_OR_EDIT"
    assert "S3:VISUAL:loose_blanket_in_crib" in bad["violations"]
    print(f"[✓] 视频制作协作与母婴镜头合规测试通过: ok={ok['total_sec']}s bad={bad['violations']}")
```

## ④ 技能关联

- **术语与字幕规范**：[Skill-Cross-Market-Terminology-Localization-Governance](../11-AI人文/Skill-Cross-Market-Terminology-Localization-Governance.md)
- **投放预算协同**：[Skill-Amazon-Channel-Action-Portfolio-Review](../25-搜索流量工程/Skill-Amazon-Channel-Action-Portfolio-Review.md)

## ⑤ 商业价值评估

- **避免广告账户因儿童安全镜头被封禁**：把母婴类目特有的安全睡眠与乘车规范前置到分镜验收。
- **降低视频返工成本**：在剪辑合成前发现缺失 3 秒钩子或时长超标，提升投放素材产出效率。
