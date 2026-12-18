---
title: 视频上架前合规预审 — 三通道独立检测，修完一刀必须整片重筛
doc_type: knowledge
module: 20-AI视频生成
topic: video-compliance-prescreen
status: stable
created: 2026-07-17
updated: 2026-10-02
owner: self
source: human+ai
roadmap_phase: phase3
expert_seats:
  - AGT-030
expert_seats_source: "biz_map.role_fallback_agt（Round 39 派生：role_basis=confirmed 且 role_node 非 UNMAPPED；显式 expert_seats 优先，本批不覆盖）"
---

# Skill Card: 视频合规预审 — "改完就能上"是这条链路最贵的错觉

> **桥梁**: 20-AI视频生成 ↔ AD-03 内容审核与发布 ↔ IO-08 宣称与证据 | **类型**: 业务规则型（非论文萃取）
> **反直觉来源**：违规项不是相互独立的清单，**修复动作会改变其他通道的结果**。
> ③ 实测两条：
> ① 把 3 秒处含违禁宣称的分镜剪掉，违规从 5 项降到 4 项，但音乐授权过期与未成年人出镜**一项都没解**；
> ② 用"消音"解掉过期音乐授权，口播随之丢失，于是**新增**一条 `SUBTITLE_MISSING`。
> 所以预审的输出必须是"可定位清单 + 重筛"，而不是"删掉违规条目即可发布"。
> 另一条：US 判 PASS 的同一份成片，在 DE 仍是 REVISE（DE 规则要求字幕）——**判定不可跨市场复用**。

---

## ① 算法原理

### 三条独立通道 + 一个裁决

```
通道 A 文本：ASR/字幕逐段扫  ①违禁宣称词 → BANNED_CLAIM(3)
                            ②功效宣称但无证据位 → CLAIM_NEEDS_EVIDENCE(2)
通道 B 画面：③非本品牌的竞品 Logo 且无授权 → THIRD_PARTY_LOGO(2)
                            ④出现未成年人且无监护人授权 → MINOR_NO_RELEASE(3)
通道 C 音频：⑤音乐授权 expired → MUSIC_EXPIRED(3)；状态未知 → MUSIC_UNKNOWN(3)
市场附加：该市场要求字幕而素材没有 → SUBTITLE_MISSING(2)；
          消音后口播丢失，字幕从"市场要求"变成"技术必需"

裁决：任一 severity=3 → BLOCK；只有 severity=2 → REVISE；无违规 → PASS
输出按 (严重度倒序, 时间戳升序) 排序，给可直接派单的定位清单
```

### 三个 fail-closed 分支（默认不能放行）

| 情形 | 输出 | 为什么 |
|---|---|---|
| 市场未在规则表配置 | `UNKNOWN_MARKET`（severity 3） | 没有规则就不存在"合规"这个结论 |
| 规则表版本过期 | `STALE_RULES`（severity 3） | 用旧清单扫新素材＝静默放行 |
| 宣称证据位缺失 | 判 REVISE 而非 PASS | 功效宣称要的是证据，不是"没说违禁词" |

⚠️ ③ 的违禁词表、健康宣称词、字幕要求、有效期都是**测试夹具**；
真实运行须注入平台政策与各市场法规的当前版本，并把版本号随判定结果一起归档。

---

## ② 母婴出海应用案例

### 场景 A：批量短视频的发布前门禁

**痛点**：内容团队每周产 40~60 条短视频，人工审核只在发布前扫一遍标题与口播文案，
画面里的竞品 Logo、BGM 版权、宝宝正脸三类问题多在上线后被平台判违规，返工更贵。

**做法**：素材产出后先跑三通道预审，输出带时间戳的违规清单（③ 实测首轮 5 项、其中 3 项 BLOCK 级），
按"剪段/换曲/移除 Logo/补授权/补字幕"逐项整改，**每改一刀重筛一次**，全部 severity=3 清零后进入 REVISE 队列补证据。

**量化产出**：
- 违规定位从"整片退回重写"变成**秒级定位**（时间戳 + 通道 + 命中词），单条平均返工量按 ③ 的链路可压缩到 4 个定点修改；
- BLOCK 级问题在上线前拦截，避免平台判违规导致的限流与账号健康分损失；
- 与 [[Skill-Multi-Market-Ad-Copy-Compliance]] 共用"最严市场先判"的口径后，多市场排期不再重复返工。

### 场景 B：一条素材投多个市场

**痛点**：同一条英文素材直投 US/DE，US 过审后团队默认 DE 也能过。

**做法**：市场维度参数化（字幕要求、违禁词、宣称口径），对同一素材逐市场出裁决；
③ 实测同一片子在 US 补证据位后 PASS，在 DE 仍 REVISE（缺字幕），补字幕后才 PASS。

**量化产出**：把"一个市场过审"与"全市场过审"分开记账，避免以偏概全的排期承诺。

---

## ③ 代码模板


```python
SEVERITY = {"block": 3, "revise": 2, "note": 1}


def screen(video, rules, market, as_of):
    """多模态预审：字幕/口播、画面、音乐三条独立通道，任一 block 即整片不可上架。"""
    spec = rules["markets"].get(market)
    if spec is None:
        return [{"code": "UNKNOWN_MARKET", "severity": 3, "at": 0.0}]
    if as_of - rules["updated_day"] > rules["stale_days"]:
        return [{"code": "STALE_RULES", "severity": 3, "at": 0.0}]
    out = []
    for seg in video["transcript"]:
        for term in spec["banned_claims"]:
            if term in seg["text"]:
                out.append({"code": "BANNED_CLAIM", "severity": 3, "at": seg["at"], "term": term})
    for seg in video["transcript"]:
        if any(h in seg["text"] for h in spec["health_claims"]) and not video.get("evidence_backed"):
            out.append({"code": "CLAIM_NEEDS_EVIDENCE", "severity": 2, "at": seg["at"], "term": "health_claim"})
    for logo in video.get("logos", []):
        if logo["brand"] != video["brand"] and not logo.get("licensed_endorsement"):
            out.append({"code": "THIRD_PARTY_LOGO", "severity": 2, "at": logo["at"], "term": logo["brand"]})
    for person in video.get("minors", []):
        if not video.get("guardian_release"):
            out.append({"code": "MINOR_NO_RELEASE", "severity": 3, "at": person["at"], "term": "minor"})
    music = video.get("music", {})
    if music.get("license") == "expired":
        out.append({"code": "MUSIC_EXPIRED", "severity": 3, "at": music.get("from", 0.0), "term": music["track"]})
    elif music.get("license") not in ("cleared", "owned", "none"):
        out.append({"code": "MUSIC_UNKNOWN", "severity": 3, "at": music.get("from", 0.0), "term": "unknown"})
    if spec.get("requires_subtitle") or video.get("muted"):
        # 消音后口播丢失，字幕从「市场要求」变成「技术必需」
        if not video.get("subtitles"):
            out.append({"code": "SUBTITLE_MISSING", "severity": 2, "at": 0.0, "term": "subtitle"})
    return sorted(out, key=lambda v: (-v["severity"], v["at"]))


def verdict(findings):
    if not findings:
        return "PASS"
    return "BLOCK" if findings[0]["severity"] >= 3 else "REVISE"


def apply_fix(video, fix):
    """修复动作会改变其他通道的结果——必须重筛，不能只把违规条目删掉。"""
    v = {k: (list(x) if isinstance(x, list) else x) for k, x in video.items()}
    if fix["kind"] == "cut_segment":
        v["transcript"] = [s for s in v["transcript"] if s["at"] != fix["at"]]
        v["minors"] = [m for m in v.get("minors", []) if m["at"] != fix["at"]]
    elif fix["kind"] == "mute_audio":
        v["music"] = {"license": "none", "from": fix["at"], "track": "muted"}
        v["muted"] = True
    elif fix["kind"] == "replace_music":
        v["music"] = {"license": "cleared", "from": fix["at"], "track": fix["track"]}
    elif fix["kind"] == "add_release":
        v["guardian_release"] = True
    elif fix["kind"] == "add_subtitle":
        v["subtitles"] = True
    elif fix["kind"] == "remove_logo":
        v["logos"] = [l for l in v.get("logos", []) if l["brand"] != fix["brand"]]
    elif fix["kind"] == "license_logo":
        v["logos"] = [({**l, "licensed_endorsement": True} if l["brand"] == fix["brand"] else l)
                      for l in v.get("logos", [])]
    return v


def run_demo():
    rules = {"updated_day": 10, "stale_days": 30,
             "markets": {"US": {"banned_claims": ["cures"], "health_claims": ["抗菌", "助眠"],
                                "requires_subtitle": False},
                         "DE": {"banned_claims": ["cures", " klinisch bewiesen"], "health_claims": ["助眠"],
                                "requires_subtitle": True}}}
    video = {"brand": "Momcozy", "evidence_backed": False, "subtitles": False,
             "transcript": [{"at": 3.0, "text": "这款消毒锅 cures colic"}, {"at": 12.0, "text": "助眠更安心"}],
             "logos": [{"at": 5.0, "brand": "Medela", "licensed_endorsement": False}],
             "minors": [{"at": 20.0}],
             "music": {"license": "expired", "from": 0.0, "track": "trending-audio-77"}}
    f = screen(video, rules, "US", 20)
    assert verdict(f) == "BLOCK"
    codes = [x["code"] for x in f]
    assert {"MUSIC_EXPIRED", "BANNED_CLAIM", "MINOR_NO_RELEASE", "THIRD_PARTY_LOGO",
            "CLAIM_NEEDS_EVIDENCE"} == set(codes), codes
    # 同严重度内按时间戳升序：音乐从 0 秒起就未授权，比 3 秒的违禁宣称更该先修
    top = [x for x in f if x["severity"] == 3]
    assert len(top) == 3 and [x["at"] for x in top] == sorted(x["at"] for x in top), top
    assert f == sorted(f, key=lambda v: (-v["severity"], v["at"])), "违规必须按严重度+时间戳排序，给可定位清单"

    v2 = apply_fix(video, {"kind": "cut_segment", "at": 3.0})
    assert "BANNED_CLAIM" not in [x["code"] for x in screen(v2, rules, "US", 20)]
    v3 = apply_fix(v2, {"kind": "replace_music", "at": 0.0, "track": "licensed-loop-1"})
    assert "MUSIC_EXPIRED" not in [x["code"] for x in screen(v3, rules, "US", 20)]
    v4 = apply_fix(v3, {"kind": "add_release"})
    mid = [x["code"] for x in screen(v4, rules, "US", 20)]
    assert verdict(screen(v4, rules, "US", 20)) == "REVISE" and set(mid) == {
        "THIRD_PARTY_LOGO", "CLAIM_NEEDS_EVIDENCE"}, mid
    v5 = apply_fix(v4, {"kind": "remove_logo", "brand": "Medela"})
    v6 = {**v5, "evidence_backed": True}
    assert screen(v6, rules, "US", 20) == [], screen(v6, rules, "US", 20)
    assert verdict(screen(v6, rules, "DE", 20)) == "REVISE", "同一片子在 DE 仍缺字幕，PASS 不可跨市场复用"
    v7 = apply_fix(v6, {"kind": "add_subtitle"})
    assert screen(v7, rules, "DE", 20) == [], screen(v7, rules, "DE", 20)

    # 修复会引入新违规：消音确实解掉音乐授权，但口播随之丢失 → 必须重筛而不是删条目
    m = screen(apply_fix(video, {"kind": "mute_audio", "at": 0.0}), rules, "US", 20)
    assert {x["code"] for x in m} >= {"SUBTITLE_MISSING", "BANNED_CLAIM"}, m

    assert screen(v6, rules, "JP", 20)[0]["code"] == "UNKNOWN_MARKET", "未配置市场必须拒判"
    assert screen(v6, rules, "US", 200)[0]["code"] == "STALE_RULES", "规则表过期整体拒判"

    print(f"[✓] 视频合规预审测试通过（US 首轮 {len(codes)} 项、3 项 BLOCK 级；逐刀修复后**重筛**："
          f"剪段去违禁宣称、换曲解音乐授权、监护人授权书清未成年人项、移除竞品 Logo、补证据位后 US PASS；"
          f"同一片子在 DE 仍判 REVISE（缺字幕）→ 补字幕后才 PASS，判定不跨市场复用；"
          f"消音路径实测会引入 SUBTITLE_MISSING 新违规；未配置市场与规则表过期一律拒判）")


if __name__ == "__main__":
    run_demo()
```

---

## ④ 技能关联

- **前置**：[[Skill-Multi-Market-Ad-Copy-Compliance]]（先有各市场宣称口径表，视频文本通道才有规则可用）
- **可组合**：[[Skill-Brand-Safety-Video-Content-Filter]]（品牌安全过滤管"能不能出现在这个语境"，本卡管"这条素材能不能上架"）
- **可组合**：[[Skill-California-Prop65-Label-Check]]（口播提到材质安全时，警示义务判定要与素材宣称同步）
- **延伸**：[[Skill-Cross-Platform-Video-Repurposing]]（过审版本再做多平台裁剪复用，避免每个平台各判一次口径漂移）

---

## ⑤ 商业价值评估

- **ROI 预估**：
  - 预审把违规从"上线后被平台判"提前到"上线前定位到秒"，单条返工成本按 40 分钟制作 + 24 小时排期损失估，
    每周 50 条素材、命中违规率 15% 计，年省制作与排期浪费约 **¥8~14 万**；
  - 避免一次平台违规导致的限流/下架，母婴类目单账号流量损失通常在 **¥3~10 万/月**；
  - "重筛"纪律避免消音/剪段引入的新违规被漏掉，这类二次返工在批量投放里是主要隐性成本；
  - **年化综合 ROI：¥10~20 万**
- **实施难度**：⭐⭐⭐☆☆（文本通道容易；画面 Logo/未成年人检测与音乐指纹需要模型或外部服务，规则表版本治理是长期成本）
- **优先级**：⭐⭐⭐⭐☆（内容投放量越大，这道门禁的边际价值越高；未配置市场一律拒判决定了它必须先于多市场排期落地）

