---
title: 跨平台用户 ID 统一 — Amazon/TikTok/独立站身份解析
doc_type: knowledge
module: 22-数据采集工程
topic: cross-platform-user-identity
status: deprecated
created: 2026-07-17
updated: 2026-07-17
owner: self
source: prod-sync
expert_seats:
  - AGT-046
expert_seats_source: "biz_map.role_fallback_agt（Round 39 派生：role_basis=confirmed 且 role_node 非 UNMAPPED；显式 expert_seats 优先，本批不覆盖）"
roadmap_phase: phase4
---

# Skill-Cross-Platform-User-Identity

> **R42 存根处置**：本卡为 prod-sync 空壳，主题已由同题正式卡 [[Skill-Cross-Platform-User-Identity-Resolution]] 实测覆盖（同域，卡名相似度/①节实质双重核验）；覆盖判定与站点引用一律以正式卡为准，本卡仅留档不单独计入领域能力（2026-12-19）。

## ① 算法原理

跨平台用户身份统一（Identity Resolution）解决多平台数据孤岛下的同人识别问题：Amazon 买家、TikTok 观众、独立站注册用户可能是同一个人，但使用不同 ID 体系。

## ② 母婴出海应用案例

见生产站点完整内容。

## ③ 代码模板

```python
# 代码模板见生产站点 Skill 详情页
# https://skills.lute-tlz-dddd.top/skills/Skill-Cross-Platform-User-Identity.html
print("[✓] Skill-Cross-Platform-User-Identity 已从生产站点同步")
```

## ④ 技能关联

- [[Skill-HGNN-Cross-Device-Matching]] — 同问题族：跨设备同人识别的异构图匹配方法
- [[Skill-Clickstream-Persona-Pipeline]] — 延伸：统一身份后点击流才可按人聚合为 Persona

## ⑤ 商业价值评估

- ROI预估：见生产站点
- 实施难度：⭐⭐⭐
- 优先级评分：⭐⭐⭐
- 评估依据：从生产站点同步，详见 https://skills.lute-tlz-dddd.top/skills/Skill-Cross-Platform-User-Identity.html
