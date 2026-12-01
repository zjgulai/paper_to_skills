# Round 7：`3+50` 数字专家零/薄弱席位与三宝画布机制闭环方案

- **日期**：2026-12-01
- **基线**：`skill_pages = 1420`（`01182ff`），`53` 个数字专家席位（`MGT-001..003` + `AGT-001..050`）
- **目标**：新增 10 张非重复 Skill 卡片（`1420 -> 1430`），彻底清零 `AGT` 0 主归属席位，补齐 1~2 主归属薄弱席位与画布共用机制（`C-010/011/016/017/050/051/053`），并在 `/experts/index.html` 为每个席位增加画布链路标签。

## 1. 缺口审计结论
1. **0 主归属（`UniqP=0`）席位（2 席）**：
   - `AGT-010`（映物 · 工业设计与用户体验：`prim=0, cont=23`）
   - `AGT-011`（砺器 · 硬件结构与材料工程：`prim=0, cont=7`）
2. **1~2 主归属（`UniqP<=2`）薄弱席位**：
   - `AGT-002`（枢衡 · 场景自主编排与异常协调：`UniqP=1, UniqAll=1`）
   - `AGT-012`（灵枢 · 软件算法与应用生态：`UniqP=1, UniqAll=3`）
   - `AGT-050`（门卫 · 信息安全与权限：`UniqP=1`）
   - `AGT-036`（安心 · 售前服务与购买指导：`UniqP=1`）
   - `AGT-004`（知人 · 组织能力与人事行政：`UniqP=2`）
   - `AGT-005`（守衡 · 内控审计与独立复核：`UniqP=2`）
   - `AGT-009`（定形 · 产品定义与商业立项：`UniqP=2`，`IO-04` 受 `HR-5` 约束须走 `cvs`）
3. **画布共用机制**：`C-050/C-051`（经验候选与正式知识隔离晋升）、`C-016`（方法描述不授予行动权限）、`C-017`（人/Agent 承接资格审查）。

## 2. Round 7 10 张新卡清单
| # | Skill ID | 域目录 | 绑定席位 (`expert_seats`) | 画布/机制锚点 |
|---|---|---|---|---|
| 1 | `Skill-Industrial-Design-Ergonomic-Usability-Validation` | `07-NLP-VOC` | `["AGT-010"]` | 使用旅程、人体工学与可用性验证 |
| 2 | `Skill-DFM-BOM-Material-Reliability-Analysis` | `04-供应链` | `["AGT-011"]` | BOM、材料可靠性与可制造性分析 |
| 3 | `Skill-Product-Definition-Business-Case-Gate` | `06-增长模型` | `["AGT-009"]` | 产品需求定义与商业立项门禁（`cvs`） |
| 4 | `Skill-Embedded-Firmware-Algorithm-Benchmarking` | `16-智能体工程` | `["AGT-012"]` | 端侧固件算法评估与 OTA 生态 |
| 5 | `Skill-Dynamic-Workflow-Triage-Freeze-Recovery` | `10-MAS` | `["AGT-002"]` | 需求分诊、依赖协调与异常冻结恢复 |
| 6 | `Skill-Role-Competency-Agent-Qualification-Audit` | `11-AI人文` | `["AGT-004"]` | `C-017` 人/Agent 承接胜任力审计 |
| 7 | `Skill-Conflict-Of-Interest-Sampling-Audit` | `21-合规决策` | `["AGT-005"]` | 抽样审计、证据复核与利益冲突检查 |
| 8 | `Skill-PreSales-Need-Discovery-Guided-Selection` | `05-推荐系统` | `["AGT-036"]` | 母婴售前需求识别与选购指导 |
| 9 | `Skill-Least-Privilege-Action-Authorization-Gate` | `19-风控反欺诈` | `["AGT-050"]` | `C-016` 方法描述不授予行动权限 |
| 10 | `Skill-Experience-Candidate-Evidence-Promotion` | `08-知识图谱` | `["AGT-048", "MGT-002"]` | `C-050 / C-051` 经营经验候选隔离晋升 |
