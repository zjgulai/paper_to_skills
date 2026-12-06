---
title: Round 20 选题方案——五单薄席加固清零（AGT-007/019/024/034/047）
doc_type: analysis
module: paper-to-skills
topic: orgmap-round20-thin-seat-reinforce
status: review
created: 2026-12-08
updated: 2026-12-08
owner: self
source: human+ai
---

# Round 20 选题方案：五单薄席加固清零

## 基线实测（1550 卡，已上线）

测量口径：卡片 frontmatter `expert_seats` 显式绑定，复用 `experts_view._extract_expert_seats_from_md` 官方解析逻辑。

- 显式零绑定席：**已全部清零**（R19 达成，50/50 席 ≥1 卡）
- 1 卡单薄席 5 个（本轮目标）：
  - **AGT-007 望野** 市场竞争与机会研究（现有：Commercial-Deep-Research-Cognitive-Synthesis）
  - **AGT-019 通途** 跨境物流与关务（现有：SupChain-SOP-Orchestration-Fidelity-Gate）
  - **AGT-024 拓域** 其他平台与新市场经营（现有：Crossborder-Shop-Arena-Long-Horizon-Eval）
  - **AGT-034 续缘** CRM 留存与复购（现有：Agentic-CRM-Longitudinal-RCT-Curation）
  - **AGT-047 接桥** 系统集成与业务工具（现有：Enterprise-Corpus-Skill-Navigation-Compiler）
- 多数席位已有 2 张显式卡——本轮目标：5 单薄席各 +2 卡，全员 ≥2 卡

## 10 卡清单（arXiv id 与标题去重 CLEAN）

| # | arXiv | 主题 | 席位·链位 |
|---|-------|------|-----------|
| 1 | 2612.05544 | MarketingSynth：合成受众的接地与校准——多少人类数据、何种人类数据才能保真模拟 | AGT-007·测量 |
| 2 | 2609.28388 | OranSim：社媒 campaign 发布前消费者响应仿真 | AGT-007·执行 |
| 3 | 2611.41315 | 最小信息共享下多 agent 供应链中断早期预警 | AGT-019·执行 |
| 4 | 2611.23613 | MANGO Arena：中断供应链中四公司 serial chain LLM agent 评测 | AGT-019·评估 |
| 5 | 2610.10942 | StoreBench：live-commerce 环境，评测+训练自主经营 agent（备选池清偿） | AGT-024·评估 |
| 6 | 2611.36894 | MAS4BE：LLM 多 agent 沙盒模拟 B2B 电商生态（会员/广告销售资源分配） | AGT-024·执行 |
| 7 | 2507.08325 | CRMAgent：电商私域 CRM 消息模板多 agent 生成 | AGT-034·执行 |
| 8 | 2512.17462 | 代理化消息个性化对行为与留存的效应（金融 App 案例） | AGT-034·测量 |
| 9 | 2610.34679 | AT-AT：从 agent 轨迹自动优化工具描述与脚手架 | AGT-047·执行 |
| 10 | 2610.22688 | 执行引导的大型工具库按需选用（explore separately, adopt selectively） | AGT-047·架构 |

## 选题决策记录

- 2604.08621 查重命中：该论文即 AGT-034 现有卡（Agentic-CRM-Longitudinal-RCT-Curation）源论文，弃用
- 备选池 UserArena 2610.30932（购物用户仿真）与 EGI-BENCH 2610.27234（企业能力评测套件）留作 Round 21 候选
- 关务/HS-code 方向三轮检索零命中（arXiv 2026 无论文），AGT-019 以「运输中断不确定性」为主线成链，关务侧写继续空缺记入 ADR

## 结构逻辑

每席「评估/测量 + 执行/架构」双卡成链：

- AGT-007：先校准合成受众保真度（测量），再用仿真做发布前决策（执行）——测量是执行的前置门禁
- AGT-019：中断环境评测（评估）+ 最小共享信息早期预警（执行）——先知能不能，再谈防不防
- AGT-024：live-commerce 经营评测（评估）+ B2B 生态沙盘推演（执行）——新市场进入前先沙盘
- AGT-034：模板生成（执行）+ 留存效应测量（测量）——生成必须配效应闸门，防骚扰式营销
- AGT-047：工具库按需选用（架构）+ 轨迹驱动工具优化（执行）——先选对工具，再把工具磨利

## 复用既有经验（R16-19 教训清单）

1. 写卡用 write 工具，不用 shell heredoc（静默截断）
2. biz_map 同步前先备份；dict 结构；evidence_refs 从卡片正文程序切片逐字锚定
3. 引用路径一律 find 实测，禁凭记忆
4. role_node 仅可从 role_nodes_confirmed 20 节点选取：C-018/021/023/025/026/027/028/029/030/031/033/034/035/036/037/038/039/040/044/051
5. arXiv 抓取串行 + UA header 防 429
6. 关键数字全文核验防张冠李戴
