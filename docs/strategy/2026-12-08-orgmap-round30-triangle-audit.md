---
title: Round 30 三角闭环质量验收审计（首 pass）——绑定覆盖率与闭环缺口双层报告
doc_type: analysis
module: orgmap
topic: round30-triangle-audit
status: stable
created: 2026-12-08
updated: 2026-12-08
owner: self
source: ai
---

# 三角闭环验收审计（首 pass，关键词粗分类口径）

## 第一层发现：席位绑定覆盖率本身不合格（阻塞性）

**856/1638 卡（52%）在 biz_map 中无 role_fallback_agt 绑定**——老卡大量建于 expert_seats 约定之前。
在绑定缺失状态下，「席位几卡」的官方口径（frontmatter 显式绑定）对半数图谱不可计算。
**闭环验收的前置工序是绑定回填**，否则一切席位级结论都只是半壁江山的叙事。

## 第二层发现：已绑定 782 卡的三角闭环（关键词粗分类）

口径：M=测量（bench/eval/audit/monitor/detect/评估/审计…）、E=执行（optim/forecast/pricing/design/pipeline/优化/预测/定价…）、G=治理（guardrail/compliance/risk/policy/gate/护栏/合规/治理…）。

- 52 个席位（含 MGT×3）中**三角闭环仅 18 席（35%）**
- 缺口 34 席，高频缺口模式：
  - **缺 G 治理**：AGT-007（20 卡 0G）、AGT-020（21 卡 0G）、AGT-047（69 卡 0G）——大卡数席反而治理真空
  - **缺 E 执行**：AGT-005（7 卡 6M0E）——测量扎堆无执行
  - **三无席位**：AGT-011/MGT-002 等绑定卡极少且功能未命中

## 方法学警示（诚实声明）

1. 关键词粗分类有误判：卡名不含功能词不代表功能缺失（如 OrgAIUsage 实证卡本质是测量但未命中关键词时会被漏计）——结论应按「缺口线索」而非「判决」使用
2. 绑定口径下 R28 升席的 AGT-029 在 biz 仅 1 卡（另 2 卡是老卡未回填绑定）——**回填前席位卡数不可跨口径比较**
3. 未抽样人工复核——下轮应对缺口席逐席人工判读 3 张代表卡校准

## 行动建议（优先级排序）

1. **P0 绑定回填**：856 张未绑定卡批量回填（可用 frontmatter expert_seats 自动抽取+人工抽检）
2. **P1 缺 G 补链**：AGT-007/020/047 三个大卡数席的治理卡定向检索（影响面最大）
3. **P2 人工校准**：对 18 个「闭环」席位抽样复核是否真闭环（功能卡之间是否引用咬合而非孤立）


---

# P0 回填后复核（全量口径，2026-12-08）

## 回填事实

- 权威映射不是一对一的 `C-xxx → AGT`：`biz_nodes_catalog.yaml` 才是业务轴真值源，机械映射键是 `biz_primary → lead_agt`；同一 `role_node` 可覆盖多个业务节点与多个 lead 席位（例如 C-029 对应 AGT-014/015/017/018/019/020）。
- 本批回填 855 张，加先前 1 张试回填，共 856 张：848 张按 `biz_primary → lead_agt` 机械 JOIN；7 张 CVS 卡按既有绑定分布与 seat-node crosswalk 的直接复用语义回填（`C-051 → AGT-048`、`C-040 → AGT-045`）。
- 回填后 `role_fallback_agt` 覆盖 **1638/1638（100%）**，覆盖 52 个 AGT/MGT 席位；`git diff` 为 856 行纯插入，无整文件重排。
- 备份：`tmp/biz-backup-r30-backfill-prebatch.yaml`。

## 口径修正（必须保留的诚实声明）

`role_fallback_agt` 补齐并不等价于发现 856 张卡此前在 `/experts/` 页面不可见：`experts_view.py` 本来就会通过 `biz_primary → lead_agt` 把 BVS 卡归集到席位。此次回填的真实价值是**审计字段完整化**，使“按 role_fallback_agt 统计”的席位口径不再只覆盖半壁图谱；它不是身份任命，也不能替代 frontmatter 显式 `expert_seats` 的人工语义绑定。

## 全量关键词粗分类结果

沿用首 pass 的 M/E/G 关键词粗口径（只作缺口线索，不作判决）：

- 53 个席位（AGT×50 + MGT×3）中，三角都有命中者 **41 席**；仍有缺口 **12 席**。
- 缺口席位：AGT-002、AGT-007、AGT-010、AGT-012、AGT-015、AGT-016、AGT-018、AGT-025、AGT-038、AGT-039、AGT-047、MGT-002。
- AGT-010 当前 0 张 fallback 绑定卡；AGT-012/MGT-002/MGT-003 各仅 2 张，低于 ≥3 卡口径。
- 缺 G 治理仍是高频模式：AGT-007、AGT-010、AGT-012、AGT-015、AGT-016、AGT-018、AGT-025、AGT-038、AGT-047、MGT-002。
- 缺 E 执行：AGT-010、AGT-038、AGT-039；缺 M 测量：AGT-002、AGT-010。

## 下一步判读顺序

1. 先处理 AGT-010 零绑定与 AGT-012/MGT-002/MGT-003 低卡数，这是覆盖问题，不是关键词误判问题。
2. 对 AGT-016/018/025/038/039/047 做逐席 3 卡人工判读，区分“真缺治理/执行”与“关键词未命中”。
3. 只有在人工判读确认真缺口后，才进入定向补链检索；不能用本表直接生成选题。
