# Round 8：`3+50` 单卡席位全面清零（全矩阵 `prim >= 2`）与画布筛选交互方案

- **日期**：2026-12-02
- **基线**：`skill_pages = 1430`（`c4bf597`），`53` 个数字专家席位已实现 `0` 零主归属，尚余 `10` 个 `prim=1` 单卡席位。
- **目标**：新增 10 张非重复 Skill 卡片（`1430 -> 1440`），使全部 `53` 席数字专家达到 `prim >= 2`，并在 `/experts/index.html` 顶部增加画布主链/共用机制轻量筛选栏。

## 1. Round 8 10 张新卡清单
| # | Skill ID | 域目录 | 绑定席位 (`expert_seats`) | 画布/机制锚点 |
|---|---|---|---|---|
| 1 | `Skill-Strategic-Stop-Kill-Decision-Criteria` | `06-增长模型` | `["MGT-001"]` | `C-010` 战略停止评估与沉没成本止损 |
| 2 | `Skill-Governance-Cadence-Constraint-Boundary-Engine` | `21-合规决策` | `["MGT-003"]` | `C-010` 管理节拍运行与约束边界判定 |
| 3 | `Skill-User-Journey-Friction-Industrial-Design-Brief` | `07-NLP-VOC` | `["AGT-010"]` | 新品链 · 使用旅程摩擦测绘与工业设计简报 |
| 4 | `Skill-Hardware-Engineering-Requirement-Tolerance-Review` | `04-供应链` | `["AGT-011"]` | 新品链 · 工程需求审查与公差/跌落边界 |
| 5 | `Skill-EVT-DVT-PVT-Stage-Gate-Verification` | `16-智能体工程` | `["AGT-013"]` | `C-054` 验证 · EVT/DVT/PVT 阶段验证门禁 |
| 6 | `Skill-Amazon-Channel-Action-Portfolio-Review` | `25-搜索流量工程` | `["AGT-021"]` | 持续链 · Amazon 渠道经营行动组合与复盘 |
| 7 | `Skill-Cross-Market-Terminology-Localization-Governance` | `11-AI人文` | `["AGT-028"]` | 新市场链 · 跨市场术语库治理与合规语境校准 |
| 8 | `Skill-Video-Production-Collaboration-Shot-Compliance` | `20-AI视频生成` | `["AGT-031"]` | `C-053` 制作支持 · 视频协作与母婴镜头合规 |
| 9 | `Skill-Complaint-Clustering-Quality-Feedback-Loop` | `14-用户分析` | `["AGT-038"]` | 持续链 · 跨渠道客诉聚类与质量改进追踪 |
| 10 | `Skill-Member-Community-Feedback-CoCreation-Loop` | `11-AI人文` | `["AGT-039"]` | 持续链 · 会员活动与用户反馈驱动产品共创 |
