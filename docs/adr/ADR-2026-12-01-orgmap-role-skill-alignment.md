---
title: ADR-2026-12-01 3+50 组织职责边界与 paper2skills Skill 体系对齐决策
date: 2026-12-01
status: Accepted
deciders: 用户 + Antigravity
---

# ADR-2026-12-01：3+50 组织职责边界与 paper2skills Skill 体系对齐决策

## 上下文 (Context)
`native.sagegogo.com` 的 3+50 组织模型定义了 `MGT-001..003` 与 `AGT-001..050` 共 53 个席位的职责使命、交付物、指标与禁止越权边界；而 `paper_to_skills` 当前拥有 1,360 张 Skill 卡与 59 个业务节点，存在 8 个零主卡空节点、6 个薄节点以及 16 个主导节点主卡为 0 的 `AGT` 岗位。同时，项目在 2026-10-01 曾因纯 A 池（业务节点）arXiv 检索精度过低（~10%）而冻结启发式调参。

## 决策 (Decisions)

1. **覆盖范围与 HR-5 边界锁定**：
   本次查漏补缺聚焦 6 个在编空/薄业务节点（`SP-02`、`SP-03`、`CO-01`、`CO-08`、`TP-01/03`、`OL-09`）与 4 个零主卡治理/平台/服务岗位（`AGT-002`、`AGT-005`、`AGT-036/038`、`AGT-049/050`），共 10 个新选题。严格遵守 `HR-5`，不将 `IO-05`、`OL-07` 纳入 arXiv 选题；对已有大量辅卡的 `CO-10`（辅 38）和 `TP-07`（辅 15）优先做辅卡收拢评估。
2. **双轨文献与源头路由**：
   停止对 B2B/财务/渠道业务节点硬跑纯 arXiv 启发式检索。采用双轨路由：ML/因果/MAS/安全护栏类走 arXiv + 顶会论文；B2B 报价、渠道本地化、三单匹配、拒付争议类走 INFORMS/SSRN/IS 期刊 + 开源工程规范，并强制卡片 frontmatter 标注真实 `source:`，禁止伪造占位号。
3. **冻结 59 节点目录，采用单向岗位绑定与卡内红线**：
   不扩充 `biz_nodes_catalog.yaml` 的 59 个业务节点或新增正式角色节点。新卡沿用 `skill_biz_map.schema.yaml` 的 `bvs`/`cvs`（`CVS-03/04/05`）契约，并在卡片 ②/④ 显式写入对应 `AGT-XXX` 的权责边界与 L4 人工审批红线；与 `native.sagegogo.com` 保持单向引用，不耦合线上运行时。
4. **两批推进与全门禁验收**：
   先在本轮落地 `方案文档`、`to-spec`、`to-ticket` 与本 `ADR`；后续分 Batch A（5 张 `bvs`）与 Batch B（5 张 `cvs`/客服/治理）执行完整 4 步流水线，每张卡须通过 `verify_reproducibility.py`（3×`PYTHONHASHSEED` + `[✓]`）与 `validate_taxonomy_assets.py` PASS 门禁后再重建发布。

## 后果 (Consequences)
- **正面影响**：直接填补 `AGT-001/002/005/024/025/036/038/040/049/050` 的核心能力空白；避免重蹈 2026-10-01 A 池低精度检索覆辙；不破坏既有 59 节点与 1,348 条业务轴真值表稳定性。
- **权衡与缓解**：Track 2 工程规范/运筹期刊卡在 PDF 自动解析上不如 arXiv 统一，缓解方式是在 `TKT-01`/`TKT-04` 人工核验真实 DOI/URL 并确保 ③ 可运行参考代码完全自包含、可复现。
