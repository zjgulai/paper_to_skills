---
doc_type: skill-card
module: 21-合规决策
topic: 内控抽样审计与利益冲突独立复核
title: Skill-Conflict-Of-Interest-Sampling-Audit
domain: 21-合规决策
expert_seats: ["AGT-005"]
tags: [internal-audit, sampling, conflict-of-interest, governance, agt-005]
source: arxiv:2604.06116
created: 2026-12-01
roadmap_phase: phase4
---

# 内控抽样审计与利益冲突独立复核（Conflict-of-Interest & Statistical Sampling Audit）

> **归属数字专家**：`AGT-005`（守衡 · 内控审计与独立复核） | **画布定位**：`C-010` 经营治理 · 抽样审计、证据复核与利益冲突回避检查

## ① 算法原理

在自驱动多智能体与跨境业务运营中，最大的治理风险之一是 **自证清白（Self-Authored Verification）**：执行方与复核方共享同一利益主体、同一数据源或同一提示链路。参考有限总体序贯审计抽样（`arXiv:2604.06116`）与独立分级审计协议，本 Skill 将独立复核分为两道硬门禁：

1. **三维度利益冲突（COI）隔离检查**：
   - 执行人/执行 Agent 与复核人/复核 Agent 不得为同一主体（$E_{\text{exec}} \cap E_{\text{audit}} = \emptyset$）；
   - 不得由被审计业务线的直属受益方签发最终放行；
   - 证据链必须来自原始单据或只读账本，而非执行方自述摘要。
2. **有限总体超几何抽样界限**：给定总体规模 $N$、可容忍错报率 $p_{\text{tol}}$ 与置信水平 $1-\alpha$，计算最小确定性抽样量 $n = \min\{N, \lceil \frac{\ln \alpha}{\ln(1 - p_{\text{tol}})} \rceil\}$，一旦样本发现错报数 $k > k_{\max}$，立即升级为全量复核（`ESCALATE_FULL_AUDIT`）。

## ② 母婴出海应用场景

1. **大额达人佣金与广告返点抽样复核**：按独立抽样样本量抽取达人结算单据，核对合同、转化归因与银行回单，同时校核复核席位与投放执行席位严格分离。
2. **供应链 OEM 涨价与报废核销独立审计**：防止采购或仓储执行方自审自批异常核销单，确保高风险阈值单据由独立治理席位抽查。
3. **AI 策略自优化回测防自涉审查**：校验策略评估脚本与策略生成席位是否存在共用记忆或同源偏差。

## ③ 代码模板

```python
import math
from typing import Dict, List


def required_sample_size(population_size: int, tolerable_error_rate: float = 0.05, alpha: float = 0.05) -> int:
    """计算有限总体统计抽样的最小样本量."""
    if population_size <= 0:
        return 0
    raw = math.ceil(math.log(alpha) / math.log(1.0 - tolerable_error_rate))
    return min(population_size, max(1, raw))


def run_independent_sampling_audit(
    population_size: int,
    executor_id: str,
    auditor_id: str,
    shared_approval_chain: bool,
    sampled_errors: int,
    tolerable_error_rate: float = 0.05,
    max_allowed_sample_errors: int = 0,
) -> Dict[str, object]:
    """执行利益冲突检查与抽样审计判定."""
    coi_flags: List[str] = []
    if executor_id == auditor_id:
        coi_flags.append("SAME_ENTITY_SELF_AUDIT")
    if shared_approval_chain:
        coi_flags.append("SHARED_BENEFICIARY_CHAIN")

    min_n = required_sample_size(population_size, tolerable_error_rate=tolerable_error_rate)
    if coi_flags:
        verdict = "INVALID_INDEPENDENCE_REASSIGN"
    elif sampled_errors > max_allowed_sample_errors:
        verdict = "ESCALATE_FULL_AUDIT"
    else:
        verdict = "AUDIT_PASS"

    return {
        "min_sample_size": min_n,
        "coi_flags": sorted(coi_flags),
        "sampled_errors": sampled_errors,
        "verdict": verdict,
    }


if __name__ == "__main__":
    ok = run_independent_sampling_audit(
        population_size=500, executor_id="AGT-033", auditor_id="AGT-005",
        shared_approval_chain=False, sampled_errors=0,
    )
    assert ok["verdict"] == "AUDIT_PASS" and ok["min_sample_size"] == 59

    coi = run_independent_sampling_audit(
        population_size=500, executor_id="AGT-033", auditor_id="AGT-033",
        shared_approval_chain=True, sampled_errors=0,
    )
    assert coi["verdict"] == "INVALID_INDEPENDENCE_REASSIGN"
    assert len(coi["coi_flags"]) == 2
    print(f"[✓] 内控抽样审计与利益冲突复核测试通过: min_n={ok['min_sample_size']} coi={coi['coi_flags']}")
```

## ④ 技能关联

- **承接资格**：[Skill-Role-Competency-Agent-Qualification-Audit](../11-AI人文/Skill-Role-Competency-Agent-Qualification-Audit.md)
- **经验防伪晋升**：[Skill-Experience-Candidate-Evidence-Promotion](../08-知识图谱/Skill-Experience-Candidate-Evidence-Promotion.md)

## ⑤ 商业价值评估

- **以低抽样成本覆盖全量治理风险**：用数学确定的最小样本量替代盲目全检或拍脑袋抽查，平衡内控成本与漏检风险。
- **守住组织独立性底线**：把利益冲突与“自审自批”做成结构化拦截，直接支撑 `MGT-003` 与 `AGT-005` 的治理职责。
