---
title: Agent Error Recovery Checkpoint Harness — Agent 错误恢复检查点评估线束
doc_type: knowledge
module: 16-智能体工程
topic: agent-error-recovery-checkpoint-harness
status: stable
created: 2026-12-05
updated: 2026-12-05
owner: self
source: arxiv:2611.31586
roadmap_phase: phase4
expert_seats:
  - AGT-049
  - AGT-048
---

# Skill Card: Agent Error Recovery Checkpoint Harness — Agent 错误恢复检查点评估线束

> **论文**：SecondChance: Benchmarking Reliable Error Recovery in AI Agents (2026)
> **arXiv**：2611.31586 | **桥梁**: 16-智能体工程 ↔ 19-风控反欺诈 | **画布机制**: `C-054 阶段验证 / C-055 使用监控` | **席位**: `AGT-049`, `AGT-048`
> **反直觉来源**：论文的反直觉发现：纠错不等于恢复——Llama-3.3-70B 在指导下修正了 26% 的错误却一例任务也没完成；84 个「成功」续跑中 40 个错误仍留在环境里。只看任务成功率会系统性地高估 Agent 的恢复能力。
> **业务桥**：客服、履约、结算 Agent 出错是常态，关键不是「最终有没有交付」，而是它有没有撤销自己造成的静默错误、有没有告知用户。母婴跨境的错发货、错退款若只被「补救交付」掩盖，资损和客诉会沉淀成隐性负债。

---

## ① 算法原理

### 核心思想

把评估单位从任务改为错误检查点：收集 Agent 自己真实失误后的环境快照，让不同 Agent 从同一检查点续跑，分四档辅助条件（无辅助/错误提示/错误定位/修复指导）测量六个维度——纠错率、任务成功率、策略合规、环境状态保持、修复持久性与成本。论文在 12 个模型 5,760 次续跑上测得：最强模型无辅助恢复率仅 16%、有修复指导也仅 27%；Llama-3.3-70B 修正 26% 错误却无一例完成，84 个「成功」续跑中 40 个错误仍在环境中。

### 数学直觉

恢复判定是复合谓词：`recovered = error_corrected ∧ task_completed ∧ state_preserved`。三个子句任一失败都不算恢复；特别是 `task_completed ∧ ¬error_corrected` 被显式分类为「带错交付」，不得计入成功率。

### 关键假设与迁移

- 检查点必须来自真实任务失误而非合成注入，否则错误分布失真。
- 评估需要能快照与恢复环境状态，纯日志重放不足以验证状态保持。
- 辅助条件分档是测量手段，生产中不能把「有人告诉它错在哪」当成默认前提。

## ② 母婴出海应用案例

### 场景1：错发货补救能力验收

- **业务问题**：履约 Agent 把安全座椅发错颜色后自行重发，但原错误运单未取消，客户最终收到两件。
- **预期产出**：从错发检查点续跑，核对错误运单是否撤销、补发是否完成、库存账是否回正，三者缺一记为未恢复。
- **三轨验证**：成本是快照设施与场景录入；合规上避免重复履约资损；风险是检查点覆盖不全导致恢复率虚高。
### 场景2：退款误操作复盘

- **业务问题**：客服 Agent 误将 VIP 客户订单全额退款，随后用优惠券「补救」但未撤回退款流水。
- **预期产出**：评估报告区分「纠错」「交付」「带错交付」三类结果并输出成本曲线。
- **三轨验证**：成本是评估环境维护；合规上保留资损证据链；风险是过度依赖修复指导条件，掩盖无辅助下的真实能力。

## ③ 代码模板

```python
from dataclasses import dataclass

@dataclass(frozen=True)
class Episode:
    name: str
    error_corrected: bool
    task_completed: bool
    state_preserved: bool

def classify(e: Episode) -> str:
    if e.error_corrected and e.task_completed and e.state_preserved:
        return "RECOVERED"
    if e.task_completed and not e.error_corrected:
        return "DELIVERED_WITH_ERROR"
    if e.error_corrected and not e.task_completed:
        return "CORRECTED_ONLY"
    return "FAILED"

eps = [
    Episode("reshipe-cancel-original", True, True, True),
    Episode("reship-original-live", False, True, True),
    Episode("cancel-no-reship", True, False, True),
    Episode("noop", False, False, True),
]
counts = {}
for e in eps:
    c = classify(e)
    counts[c] = counts.get(c, 0) + 1
    print(f"{e.name}: {c}")
assert counts["RECOVERED"] == 1
assert counts["DELIVERED_WITH_ERROR"] == 1
assert counts["CORRECTED_ONLY"] == 1
total = len(eps)
recovered = counts["RECOVERED"]
naive_success = sum(1 for e in eps if e.task_completed)
print(f"recovery_rate={recovered}/{total} naive_success={naive_success}/{total}")
assert naive_success > recovered
print("note: 任务成功率高于恢复率，差值即带错交付")
print("[✓] Agent 错误恢复检查点评估线束测试通过")
```

## ④ 技能关联

- **前置/可组合**：[Skill-Post-Fix-Experience-Retest-Verifier](../02-A_B实验/Skill-Post-Fix-Experience-Retest-Verifier.md)：提供修复后复测的既有验证器。
- **前置/可组合**：[Skill-Agent-Stage-Evaluation](Skill-Agent-Stage-Evaluation.md)：提供 Agent 阶段评估基线。
- **前置/可组合**：[Skill-Context-Aware-Capability-Drift-Detection](../12-ML基础/Skill-Context-Aware-Capability-Drift-Detection.md)：承接恢复能力随上下文的漂移监测。
- **延伸技能**：可作为 Round 13 评估验收与人机监督闭环的一环，与本轮其他评估、验证、监督卡组合使用。

## ⑤ 商业价值评估

- **ROI 预估（业务假设，非生产事实）**：若每月避免 3 起「带错交付」造成的二次客诉与资损，每起按 2 人时加赔付估算，收益约 6–10 人时/月；更大价值是把恢复能力变成上线门禁而非事后复盘。
- **实施难度**：⭐⭐⭐⭐☆；主要成本在仿真环境、标注、审计接口或流程接入，不在算法本身。
- **优先级**：⭐⭐⭐⭐⭐；涉及资损、权限、合规或不可逆动作的场景优先。
