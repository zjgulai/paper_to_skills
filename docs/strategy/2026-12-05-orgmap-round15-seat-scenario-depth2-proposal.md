---
title: Round 15 席位业务场景纵深萃取 II 方案（薄席清零）
doc_type: knowledge
module: orgmap
topic: seat-scenario-depth2-extraction
status: review
created: 2026-12-05
updated: 2026-12-05
owner: self
source: human+ai
---

# Round 15 方案：席位业务场景纵深萃取 II（薄席清零）

## 选题依据

- 沿用 Round 14 方法：Career_map 53 席名册为地图，全文关键词+显式 expert_seats 绑定双口径实测 1500 卡。
- 实测结论：AGT-008 新品孵化 13 命中 0 绑定、AGT-018 生产质量 17/0、AGT-039 用户社区 13/3 为极薄；AGT-037 售后、AGT-033 达人、AGT-034 CRM、AGT-043 法务命中虚高但绑定 0；AGT-003 经营分析 29、AGT-025 B2B 31 薄。Round 14 递延账：AGT-042 税务、AGT-007 竞争情报、AGT-025 B2B。
- AGT-010/011/012（工业设计/硬件/软件算法）命中 3-4 全场最低，但属物理工程域，检索确认无合格 agent 论文，诚实放弃不进选题。
- 本轮继续 L2 纵深：制造质量、新品孵化、B2B 各双卡成链（诊断→方法 / 评审门→多样性红线 / 策略进化→合规红线）；三个递延席位一次还清。
- 用户确认执行方式：选项 4（跳过 board 本会话直接执行）；不 commit/push/deploy。

## 10 卡清单（16 候选全部去重 CLEAN）

| # | Skill ID | arXiv | 域 | 席位/角色 | 核心证据 |
|---|---|---|---|---|---|
| 1 | Skill-Manufacturing-Causal-Diagnostic-Copilot | 2603.29755 | 04-供应链 | AGT-018, C-026, fallback AGT-018 | CausalPulse：工业级神经符号多 agent 因果诊断 copilot，Bosch 工厂真实部署；统一异常检测/因果发现/根因推理；成功率 98.0%/98.73%（公开+私有数据集）；端到端 50-60s，近线性扩展 R²=0.97；人在环设计 |
| 2 | Skill-DMAIC-Plan-Judge-Industrial-Anomaly-Detection | 2606.04599 | 04-供应链 | AGT-018, C-026, fallback AGT-018 | DMAIC-IAD：DMAIC 质量管理框架启发「Plan First, Judge Later」；异构参考蒸馏为标准 SOP 再生成策略；预训练 execution-free judge 免运行试错排序候选策略；四模态平均超 baseline 37.76% |
| 3 | Skill-Product-Concept-Multiagent-Review-Gate | 2603.05980 | 10-MAS | AGT-008/009, C-026, fallback AGT-008 | 新产品概念评估 MAS：8 个领域专家虚拟 agent（研发/营销等）+RAG/实时搜索取证；技术可行性+市场可行性二维结构化辩论；专业评审数据微调；显示器概念案例中与高级行业专家排名一致 |
| 4 | Skill-Idea-Diversity-Hedge-Portfolio-Scaling | 2607.27553 | 06-增长模型 | AGT-008, C-026, fallback AGT-008 | Terwiesch/Ulrich 等八研究实证：LLM 创意平均质量高于人类（购买意向），进 top10% 概率 7 倍；但 idea 级新颖度与集合多样性系统性偏低（跨全部先验研究一致）；修复=跨厂商 pooling+CoT+异质 persona/约束注入+广泛探索 agent，近零边际成本 scaling 逼近人类创意空间覆盖 |
| 5 | Skill-B2B-Multisession-Sales-Strategy-Evolution | 2611.01695 | 06-增长模型 | AGT-025, C-026, fallback AGT-025 | SPAR：B2B 多会话销售策略建模为可检验假设，无参数更新自进化；内环 episodic memory 适配单商户，外环因果归因+假设驱动演化共享 playbook；1688 平台 20 万+商户真实 A/B：转化 +15.8%、高意向 +35.8%、专家评分 4.62/5；1,642 真实对话标注数据集 |
| 6 | Skill-Sales-Rule-to-Action-Compliance-Gap-Gate | 2610.34185 | 19-风控反欺诈 | AGT-025/027, C-026, fallback AGT-027 | R2A-Sales：policy-atom 对照 benchmark，同一规则原子配对静态探针+多轮销售场景；code-owned ledger 核验已提交工具效果， unsupported claim 不得分；2,016 对、21,888 runs 审计：静态合规 K=89.9-99.1% 但行动合规 A 仅 3.0-17.3%，差距 G=80.4-92.5pp——商业压力下规则背诵不等于行动合规 |
| 7 | Skill-Complaint-Handling-Information-Asymmetry-Harness | 2610.24733 | 07-NLP-VOC | AGT-037, C-026, fallback AGT-037 | ServiceBench：首个客诉处理 benchmark，2,500 场景×184 客诉类×5 服务行业；APCS 信息不对称渐进仿真（客服不知全部事实须主动探询）；程序/交互/分配正义三维评估；能力强模型也挣扎：缺主动取证与会话引导，倾向过早赔偿；SFT+DPO 后小模型可追平大模型 |
| 8 | Skill-Enterprise-Analytics-Asset-Flywheel | 2607.11019 | 09-DataAgent-LLM | AGT-003, C-026, fallback AGT-003 | QwenPaw-Data 技术报告：企业数据分析 agent 把语义/方法/执行/演化作为一阶系统关切；DataBridge（元数据+知识+trace 图可信语义接地）/Skill-Hub（专家方法论沉淀为可复用可验证 skill）/Host（artifact 中心可控运行时）；阿里内部 BI 部署，开放分析满意度远超通用 agent；资产飞轮持续沉积 |
| 9 | Skill-VAT-Agent-Decomposition-Controlled-Sweep | 2608.23395 | 21-合规决策 | AGT-042, C-026, fallback AGT-042 | 跨境 VAT 判定（reverse charge）agent 分解粒度对照实验：固定活动面只变子任务分配，1-5 worker 配置+S0 单 agent 对照，确定性规则引擎 oracle；4,400 runs 预注册 falsification：中间配置 0.830 领先端点 0.720/0.770 但预算对照区间含零；可用性故障各粒度可吸收，但单条 schema 合规幻觉记录击穿所有配置并逆转排序——碎片化配置受创最重 |
| 10 | Skill-Commercial-Deep-Research-Cognitive-Synthesis | 2601.04879 | 09-DataAgent-LLM | AGT-007, C-026, fallback AGT-007 | Mind2Report：认知 deep research agent 模拟商业分析师；细粒度商业意图探测建结构化大纲→递归探索 web 源蒸馏验证证据入研究记忆（保 context 效率）→记忆与大纲共演化→迭代合成；QRC-Eval 200 真实商业任务+质量/可靠性/覆盖三维评估，持续超领先专有与开源 DRA |

## 诚实放弃与递延
- AGT-010/011/012 物理工程席：无合格 agent 论文，放弃。
- AGT-033 达人、AGT-034 CRM、AGT-043 法务、AGT-013 产品验证、AGT-028 本地化：证据已备（InfluMatch/CRM纵向RCT/PatentAgentBench/Agile V/LILT）入备选池，下一轮优先。

## 备选池（主选全文不达标时按序替换）
1. InfluMatch 2607.05968（AGT-033）
2. CRM 11 个月纵向 RCT 2604.08621（AGT-034）
3. PatentAgentBench 2610.35031（AGT-043）
4. TaxPraBen 2604.08948（AGT-042 备选）
5. MBA-Bench 2608.11616（AGT-008 备选）

## 映射口径
- lane: cvs, value_stream: CVS-02, role_node 优先 C-026，label_source: llm, confidence 0.9, adjudicated_by 会话内裁决（3+50 Round 15）, adjudicated_at 2026-12-05
- evidence_refs 必须逐字摘自卡片正文（HR4）；关键实验数字必须写入 ① 正文而非仅 blockquote（CARD-ANCHORS）
- ps_override 句式：「<角色>面临「<问题>」——<方案>」，不写编造收益百分比

## 执行管线（复用 Round 14）
1. 下载 PDF+pdftotext 全文+arxiv-meta 到 papers/<域>/<arxiv-id>/
2. 10 卡五段式，③ python 逐卡实跑输出 [✓]
3. 证据包 notes/extract/claim-ledger/bundle-manifest
4. verify_reproducibility.py 10/10（三种 PYTHONHASHSEED）+ verification_report
5. claim ledger validator 10/10 PASS
6. 追加 skill_biz_map.yaml +10 / skill_ps_override.yaml +10
7. build_taxonomy_baseline.py --force; make build; validate_taxonomy_assets.py; make lint; pytest 三目录全量
8. 写 spec/ticket/ADR，ticket 勾稽
