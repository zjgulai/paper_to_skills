---
title: ADR-2026-12-01 第六轮围绕 3+50 数字专家与画布全景落地决策
date: 2026-12-01
status: Accepted
deciders: 用户 + Antigravity
---

# ADR-2026-12-01（Round 6）：围绕 3+50 数字专家与画布全景落地决策

## 上下文
`sanbao-identity-boundaries.html` 画布定义了 `C-010/011/050/051/053` 治理与能力网络及 `MGT-001..003` + `AGT-001..050` 共 53 位数字专家，其中 12 位专家在专属 Skill 归属上仍为 0，且站点尚无以 53 位数字专家为一级分类的全景视图。

## 决策
1. **10 张新卡直击 `MGT-001..003` 与 7 位零覆盖 `AGT` 专家**，严守 HR-5（`AGT-013` 走 `cvs` 避开域外 `IO-05`）。
2. **保持 59 业务节点门禁兼容，新增 `/experts/` 3+50 全景分类页**：不推倒 `biz_nodes_catalog.yaml`，而是在 `build_playbook.py` 增加 `/experts/index.html`，将 53 位数字专家与全库 Skill 及画布节点打通展示。
3. **全门禁通过后同步上线**：`1,420` 页 + `/experts/` 线上可访问验收。
