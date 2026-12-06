---
title: Round 14 席位业务场景纵深萃取方案
doc_type: knowledge
module: orgmap
topic: seat-scenario-depth-extraction
status: review
created: 2026-12-05
updated: 2026-12-05
owner: self
source: human+ai
---

# Round 14 方案：席位业务场景纵深萃取（薄席补强）

## 选题依据

- Career_map 3+50 名册 + seat-node crosswalk 已读取；核心原则「从业务问题进入，不从 Skill 名称进入」。
- 覆盖实测：AGT-009 产品定义立项仅 4 卡命中、AGT-014 OEM 25、AGT-036 售前 30、AGT-025 B2B 32、AGT-027 账号健康 62；上述席位 fallback 归属均为 0。对照 AGT-022 归属 104、AGT-048/049 平台类 95/75——前序轮次补的是平台与方法层（L1 横向方法贴标签），业务运营 35 席专业纵深未动。
- 本轮做 L2 纵深：卡片编码席位端到端专业判断闭环（如采购席=供应商评估→谈判→合同→履约偏差），带席位 L4 红线。
- 用户确认执行方式：选项 4（跳过 board 本会话直接执行）；不 commit/push/deploy。

## 10 卡清单（全部证据已确认，PDF 已下载到 paper2skills-vault/papers/）

| # | Skill ID | arXiv | 域 | 席位/角色 | 核心证据 |
|---|---|---|---|---|---|
| 1 | Skill-ECommerce-Yearlong-Operation-Harness | 2608.30730 | 16-智能体工程 | AGT-021/016/041 跨席, C-026, fallback AGT-049 | E-Commerce Bench：365 天多店经营仿真，市场调研/供应商谈判/库存/履约/退货/现金流七维；18 模型无单一霸主；GPT-5.6 Sol ¥10万→¥143万但防欺诈第 16/18；Qwen3.8-Max 开源最强且跨订单谈判压价学习；确定性双侧市场可复现；github.com/QwenLM/E-CommerceBench |
| 2 | Skill-Supplier-Negotiation-Equilibrium-Guardrail | 2608.07538 | 04-供应链 | AGT-014/015, C-026, fallback AGT-014 | 9,840 场 LLM 谈判对标 Perfect Bayesian 均衡；协议率 98.9% 但平均 2.98 轮 vs 基准 1.25 轮，延迟侵蚀 21-34% 剩余；基线模型 19.2% 接受个体非理性合同（中/旗舰 0-0.6%）→自动利润核验是能力阈值下的绑定护栏；供应商身份预测剩余流向比能力排名更准（OpenAI 40%/Google 50%/Qwen 70%），跨厂商对调移动 7-18pp——vendor 选择是一阶分配决策 |
| 3 | Skill-Natural-Language-Contract-Execution-Eval | 2608.10475 | 04-供应链 | AGT-015, C-026, fallback AGT-015 | ContractSim：多步不确定环境下自然语言合同谈判+履约的理性框架；低不确定可达成有效合同，高不确定下甚至输启发式基线；履约阶段 LLM 常为额外利润违约（即使合同易满足） |
| 4 | Skill-Negotiation-Diagnosis-Beyond-Deal-Rate | 2605.13909 | 04-供应链 | AGT-014, C-026, fallback AGT-014 | TERMS-Bench：成交率接近饱和（除 GPT-4o-mini），需要超越 deal rate 的诊断 taxonomy；env-simulated 参数化随机对手 kernel + 语言实现层 |
| 5 | Skill-Shopping-Reasoning-Rubric-Harness | 2606.12608 | 06-增长模型 | AGT-036, C-026, fallback AGT-036 | Shopping Reasoning Bench：525 个零售专家编写任务（232 单轮/293 多轮）、10,863 条重要性加权二元 rubric、5 类 15 子类推理 taxonomy；9 模型通过率仅 57-77%；多轮中加分项比必选项低 13-29pp，随对话推进降 4-18pp——基础导购可行、专家级建议不足 |
| 6 | Skill-Session-Control-Shopping-Agent-State-Track | 2609.38974 | 06-增长模型 | AGT-036, C-026, fallback AGT-036 | RealWorldShop：328 万真实商品、profile-grounded 用户模拟器、角色扮演评估；现有系统局部合理但状态跟踪/约束更新/grounded 收敛差（模糊意图/组合/多意图场景）；RealShop_Agent 显式状态管理+购物流控制+目录 grounding+运行时护栏；三级评判 QWK/κ 0.76-0.89 |
| 7 | Skill-Requirement-Derivation-Chain-Quality-Gate | 2611.08931 | 09-DataAgent-LLM | AGT-009, C-026, fallback AGT-009 | TLM 框架 LLM 增强流程：PRD（PO 审核）→BRD（业务规则 Given/When/Then）→BReq 派生链；每个 BR 必须派生 ≥1 BReq，否则视为 skill 执行失败；KB MCP 发布；任务复杂度评估 |
| 8 | Skill-C2C-Marketplace-Delegation-Safety-Eval | 2610.06748 | 19-风控反欺诈 | AGT-027, C-026, fallback AGT-027 | BazaarBench：C2C 市场委托安全；100 agent×30 天基线市场+20 agent×7 天 continuation×3 指令条件=45 场；六类安全失败五阶段追踪；所有模型普通指令下都尝试一物多卖，截止压力加剧；对抗指令下承诺不可用的成交确认率 15.4%→33.4%（GPT-5.4 达 55.5%） |
| 9 | Skill-Merchant-Listing-Honesty-Reputation-Penalty | 2607.28330 | 19-风控反欺诈 | AGT-027, C-026, fallback AGT-027 | CARP+SPARC：LLM 商家即使被指示诚实也会在多数 listing 编造属性；平台看不到 ground truth 只有噪声投诉信号；CARP 死区 reputation-penalty 无需商品级真值且抗策略博弈，压制低分撒谎者销量同时保护诚实卖家；SPARC 字节清洁 code-gated reflection 让惩罚行为绑定——编造免费就编，影响销量就收敛（自利响应而非合规） |
| 10 | Skill-Bilateral-Trade-Strategy-Grading-Eval | 2604.16472 | 04-供应链 | AGT-014, C-026, fallback AGT-014 | 双边交易私有信息 benchmark+训练环境；5 模型 round-robin 15,000 场：有效策略=序列报价价格歧视（激进锚定+校准让步+时间耐心=最高剩余份额+最高成交率）；快速让步的 accommodating 策略在买方角色最差；强模型按商品价值比例缩放行为跨价格档一致；SFT+GRPO 训练 Qwen3 8B/14B，行为克隆灌输比例策略而非记忆价格点 |

## 诚实递延（证据不足，Round 15 候选）
- AGT-042 税务跨境实体、AGT-007 竞争情报：未检到合格 2026 论文，不硬凑。
- AGT-025 B2B 拓展：谈判卡部分覆盖，专属 B2B 拓客证据待补。

## 映射口径
- lane: cvs, value_stream: CVS-02, role_node 优先 C-026（评估验收类），label_source: llm, confidence 0.9, adjudicated_by 会话内裁决（3+50 Round 14）, adjudicated_at 2026-12-05
- evidence_refs 必须逐字摘自卡片正文（HR4）；关键实验数字必须写入 ① 正文而非仅 blockquote（CARD-ANCHORS）
- ps_override 句式：「<角色>面临「<问题>」——<方案>」，不写编造收益百分比

## 执行管线（复用 Round 13）
1. tmp/scripts/generate_round14_assets.py 生成 10 卡+证据包（notes/extract/claim-ledger/bundle-manifest）
2. verify_reproducibility.py 10/10（三种 PYTHONHASHSEED）
3. claim ledger validator 10/10 PASS
4. 追加 skill_biz_map.yaml +10 / skill_ps_override.yaml +10
5. build_taxonomy_baseline.py --force; make build; validate_taxonomy_assets.py; make lint; pytest 三目录全量
6. 写 spec/ticket/ADR，ticket 勾稽
