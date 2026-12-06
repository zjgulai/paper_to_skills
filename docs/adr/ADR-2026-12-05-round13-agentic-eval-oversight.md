---
title: ADR Round 13 选择 Agent 评估验证与人机监督方向
doc_type: architecture
module: orgmap
topic: agentic-evaluation-verification-oversight
status: approved
created: 2026-12-05
updated: 2026-12-05
owner: self
source: human+ai
---

# ADR-2026-12-05：Round 13 选题方向决策

## 状态

已批准（用户门禁选项 4：跳过 board，本会话直接执行）。

## 背景

Round 11 补画布机制深度，Round 12 补知识库构建上游。两轮后库存 1480 张，但按显式正文引用审计：

- `oversight`/`rubric` 主题词全库 0 张；`verifier` 可靠性、LLM-as-judge 元评估、handoff 各 1 张。
- 画布机制 `C-017 承接资格`（2 张）与 `C-054 阶段验证`（5 张）仍是全库最薄节点。
- 席位 `AGT-005 守衡`（内控审计）仅 5 张主属卡。
- 本项目自身的卡片验证流水线使用 LLM 裁判；裁判可靠性是元能力缺口。

## 决策

Round 13 主题为「Agent 评估·验证·人机监督前沿萃取」，10 张卡覆盖四个子层：

1. **评估场**：EnterpriseSim（事务完整性）、SecondChance（错误恢复）、HandsOffBench（自治完成资格）
2. **风险决策**：Risk-Aware Abstention（弃权/验证/证据新鲜度）
3. **验证器与裁判可靠性**：Verification Transport、Scale-Direction Bias、CSJE、Agent-as-a-Verifier
4. **人机监督**：Calibration Is Not Control（干预价值路由）、CUA Oversight Strategies（时机-权限-注意力对齐）

## 备选方案与否决理由

- **世界模型与仿真决策**（库存 17 张）：有价值但不服务最薄的 C-017/C-054 机制，留待后续轮次。
- **上下文工程深水区**（库存 8 张）：与 Round 12 记忆方向重叠度高，边际收益低。
- **RLVR/PRM 训练前沿**：偏模型训练而非业务组织机制，不符合本项目「组织机制迁移」萃取口径。
- **纯立场文**（如 AI Agents Push Humans Out of the Loop）：无可执行机制，不满足证据门槛。

## 后果

- `C-017` 预计 2 → 5+，`C-054` 预计 5 → 10+；`AGT-005` 主属卡显著增厚。
- 沿用内嵌代码口径，不创建独立 `paper2skills-code` 包。
- 本地闭环；不 commit、不 push、不 deploy。
