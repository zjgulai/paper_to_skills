---
title: Round 19 选题方案——终局零绑定席清零（AGT-001/023/030）+ 五席加固
doc_type: analysis
module: paper-to-skills
topic: orgmap-round19-final-zero-seats
status: review
created: 2026-12-07
updated: 2026-12-07
owner: self
source: human+ai
---

# Round 19 选题方案：终局零绑定席清零 + 五席加固

## 基线实测（1540 卡）

- 画布实为 AGT-001..050 + MGT-001..003（3+50 席）。**R18 汇报中 AGT-051/052/053 为测量脚本 range(1,54) 幻影席，非真实席位**——本轮起测量口径修正为 range(1,51)。
- 真实零绑定席（卡片 frontmatter `expert_seats` 显式绑定 = 0）仅 3 个：
  - **AGT-001 衡远** 经营目标与资源统筹：GMV 目标→业务优先级与资源方案；经营目标拆解·资源情景比较·月度经营复盘
  - **AGT-023 自航** 独立站经营与转化：漏斗诊断·站点运营·转化优化
  - **AGT-030 叙事** 内容与创意策划：内容策划·创意简报·内容实验
- 1 卡薄弱席 11 个：AGT-007/016/019/020/024/029/034/043/044/046/047

## 10 卡清单（去重 CLEAN；SimPersona 2605.14205 已有卡弃用，E-Commerce Bench 2608.30730 已有卡弃用）

| # | arXiv | 主题 | 席位 |
|---|-------|------|------|
| 1 | 2609.37658 | EnterpriseBench：企业级战略推理 benchmark，咨询案例/啤酒游戏/企业数字孪生三交互场景 | AGT-001 破零 |
| 2 | 2606.10044 | Business World Model：业务世界模型，自然语言经营目标→确定性仿真引擎，churn 案例收入约束下达标推荐 | AGT-001/003 |
| 3 | 2602.01443 | SimGym：流量接地合成买家离线 A/B，真实 UI 变更 DML 验证，实验周期数周→1 小时内 | AGT-023 破零 |
| 4 | 2607.28956 | MerchantBench：365 天订单级商家经营仿真（98843 真实商品、26 工具），最强 LLM 仅达人类 27.3% 净资产 | AGT-023/021 |
| 5 | 2611.32012 | Marketing-Bench：首个开源营销 benchmark，判别（品牌异常）+生成任务，五支柱含 brand voice | AGT-030 破零 |
| 6 | 2610.25208 | BrandEval：危机传播双轨 benchmark，BrandPolis 多 agent 沙盒信任-风险轨迹压力测试 | AGT-030/029 |
| 7 | 2607.08960 | Eluna：仓储 SOP 生产部署，DAG 渐进披露+不对称 episodic 蒸馏，94% 专家一致性 | AGT-020 加固 |
| 8 | 2610.02363 | ArrivalBench：管道对抗性重放（迟到/重复/乱序/重试），单次认证 86-100% 中 7-79.2% 静默错误 | AGT-046 加固 |
| 9 | 2602.12631 | InventoryBench Human-LLM-OR：人机互补库存决策 | AGT-016 加固 |
| 10 | 2604.04604 | AI Agents Under EU Law：欧盟法下 agent 合规义务 | AGT-044/043 加固 |

## 结构逻辑

- 三破零席各 2 卡成链：AGT-001「评估+规划执行」、AGT-023「转化实验+长程经营」、AGT-030「内容评估+危机传播」
- 加固覆盖履约/数据/补货/合规四薄弱席
- 本轮后预期：50 席全部 ≥1 显式绑定，薄弱席从 11 降至 6

## 备选池（R20 候选）

UserArena 2610.30932、Agent A/B 2504.09723、StoreBench 2610.10942、Crisis-Bench 2601.05570、MindFuse 2512.04112、TaskWeave 2606.01199、E-GEO 2511.20867、pricing+advertising 2610.09985
