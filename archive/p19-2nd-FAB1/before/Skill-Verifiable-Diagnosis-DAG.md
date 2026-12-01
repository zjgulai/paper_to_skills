---
title: Verifiable Diagnosis DAG — 可验证业务诊断图
doc_type: knowledge
module: 16-智能体工程
topic: verifiable-diagnosis-dag
status: reviewed
created: 2026-08-15
updated: 2026-08-15
owner: self
source: arxiv:2608.02163
candidate_id: p2s-2608.02163-verifiable-diagnosis-dag-v1
---

# Skill-Verifiable-Diagnosis-DAG

## ① 算法原理

把业务问题拆成两类原子节点：证据节点负责取得可追踪事实，分析节点只在所有上游节点完全验证后运行。每个节点带独立 checkpoint；缺失证据记 0 分并阻断下游。权重从 DAG 叶节点等权出发，逆拓扑平均传给父节点后归一化：`score=Σ w(v)·s(v)`。支撑更多下游结论的证据获得更高结构权重。关键假设是依赖图无环、checkpoint 可客观判断、来源质量另有审查；通过只代表“可交人工复核”，不代表可以执行。

## ② 母婴出海应用案例

### 场景 A：婴儿监控器转化下降诊断

- **业务问题**：转化率下降时，团队容易从评论、广告或价格中的单一信号直接跳到改价/改 Listing，无法说明缺了哪些证据。
- **数据要求**：带查询与时间窗的 CVR/流量数据、结构化退货原因、可追踪评论样本、目标市场与当前政策来源。
- **DAG 输出**：commerce/customer/market 三类证据节点；root-cause 分析节点；带 owner、可逆性与人工批准要求的 review plan。
- **失败关闭**：退货原因覆盖不足时，即使调用方把“根因成立”标成 true，root-cause 和 review plan 仍为 blocked。
- **量化方式**：影子试点记录每案准备分钟数、返工次数、unsupported claim 数和证据缺口关闭率。示例计算 `120 × (20-12) / 60 = 16` 小时/月仅是容量假设，不是已观察收益。

### 场景 B：婴幼儿产品安全事件分诊

- **业务问题**：召回、投诉或法规更新出现后，需要区分“已证实事件”“跨来源推断”和“待补材料”，防止把风险信号直接写成确定结论。
- **数据要求**：官方事件记录、SKU/市场映射、投诉与退货样本、测试报告索引、数据观测时间。
- **预期产出**：证据节点完成度、被阻断的分析节点、最高权重缺口、人工复核清单；不输出自动下架或通知动作。
- **量化方式**：比较基线流程与 DAG 流程的 median time-to-review、错误确定性陈述数、二次补证轮次。任何降幅在完成预注册 shadow pilot 前均为 `BUSINESS_ASSUMPTION`。

## ③ 代码模板

**代码路径**：`paper2skills-code/llm_agent_engineering/verifiable_diagnosis_dag/`

```python
from verifiable_diagnosis_dag import (
    build_baby_monitor_diagnosis_dag,
    demo_checkpoint_results,
)

dag = build_baby_monitor_diagnosis_dag()
checkpoint_results = demo_checkpoint_results()  # 仅合成示例
checkpoint_results["return_reason_coverage"] = False

result = dag.evaluate(checkpoint_results)
print(result.as_dict())
assert result.status == "blocked_missing_evidence"
assert result.recommended_action == "collect_evidence"
print("[✓] Verifiable Diagnosis DAG 测试通过")
```

验证命令：

```bash
PYTHONPATH=paper2skills-code/llm_agent_engineering \
  python3 -m unittest verifiable_diagnosis_dag.test_model -v
```

本地结果：8/8 通过。覆盖 DAG 环/未知依赖/重复 ID、论文权重公式、缺证据阻断、输入边界、确定性输出与收敛条件。实现只使用 Python 标准库，不调用 provider、网络或生产数据。

## ④ 技能关联

**前置技能**

- [[Skill-DAG-Task-Decomposition-Planning]]：先把复杂问题拆成原子步骤，再用本 Skill 为每步补证据与 checkpoint。
- [[Skill-FActScore-Claim-Verification-Pipeline]]：为 checkpoint 的事实支持检查提供声明级验证方法。

**可组合技能**

- [[Skill-Co-Evolutionary-Skill-Verification]]：把 DAG 的验证结果接入候选 Skill 的演进门禁。
- [[Skill-Decision-Audit-Trail-Ontology]]：把节点、依赖、证据等级和人工决定写入可查询审计轨迹。
- [[Skill-Skill-Dependency-Path-Planner]]：在知识图谱层识别前置 Skill 缺口，本 Skill 再把具体业务证据依赖显式化。

**延伸技能**

- [[Skill-Agent-Decision-Confidence-Threshold]]：未来可把 DAG 完整度作为置信门的一项输入；低分仍只能转人工。
- [[Skill-Agent-Safety-Guardrails]]：在未来授权执行层阻断不可逆动作，不能由本 Skill 的诊断分数替代。

## ⑤ 商业价值评估

- **价值机制**：减少“结论先行—补证据—再返工”，把缺口暴露提前到诊断计划阶段；结构权重帮助 reviewer 优先关闭会阻断多条下游结论的证据。
- **ROI 公式**：`月净收益 = 案例数 × (基线准备分钟 - DAG准备分钟) / 60 × 人时成本 - 月维护成本`。当前没有真实参数；示例数字只能用于试点容量规划。
- **验收指标**：median preparation time、rework count、unsupported-claim count、evidence-gap closure rate、human override rate；必须同时报告质量指标，不能只报节省时间。
- **实施难度**：⭐⭐⭐☆☆。确定性 DAG 内核已可运行；真实接入需要来源目录、数据契约、reviewer 校准与访问控制。
- **优先级**：⭐⭐⭐⭐☆。它直接补齐“业务问题 → 证据计划 → 数据缺口 → 人工复核”的中间层，但生产价值仍需 shadow pilot。
- **证据状态**：论文方法为 L1，本地测试为 L2，合成案例为 LO-S；效率/ROI 是 L0 假设，生产效果为 UNKNOWN。不得把任一层升级为线上可用或已产生商业收益。
