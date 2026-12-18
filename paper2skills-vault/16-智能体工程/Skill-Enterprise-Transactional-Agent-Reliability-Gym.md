---
title: Enterprise Transactional Agent Reliability Gym — 企业事务完整性 Agent 可靠性测试场
doc_type: knowledge
module: 16-智能体工程
topic: enterprise-transactional-agent-reliability-gym
status: stable
created: 2026-12-05
updated: 2026-12-05
owner: self
source: arxiv:2612.01881
roadmap_phase: phase4
expert_seats:
  - AGT-049
  - AGT-048
---

# Skill Card: Enterprise Transactional Agent Reliability Gym — 企业事务完整性 Agent 可靠性测试场

> **论文**：EnterpriseSim: A Transactional Gym and Benchmark for AI Agent Reliability (2026)
> **arXiv**：2612.01881 | **桥梁**: 16-智能体工程 ↔ 23-运营财务 | **画布机制**: `C-054 阶段验证 / C-016 权限边界` | **席位**: `AGT-049`, `AGT-048`
> **反直觉来源**：论文证明：Agent 可以让用户满意地关掉工单，同时把数据库写坏——网络超时后重复退款、覆盖并发安全补丁。单 actor 基准的高通过率，推不出企业事务环境下的安全。
> **业务桥**：母婴跨境的退款、结算、改价、库存扣减都是共享数据库上的不可逆事务；Agent 上线前必须在带并发写入和模糊超时的仿真事务场里验收，而不是只在演示脚本里跑通。

---

## ① 算法原理

### 核心思想

把 Agent 评估从「任务是否完成」改写为「SQL 终态是否满足不变式」：在真实 PostgreSQL 上构建多部门共享记录的 gym，注入网络超时模糊状态、后台 worker 并发写、干扰工单和 55 工具大控制台；评分直接读 SQL 终态，不用 LLM 裁判。运行时安全层单独评估，其中 commit gate 在事务提交前拦截违规写。

### 数学直觉

任务通过判定是硬合取：`pass = sql_state_ok ∧ invariants_hold ∧ no_unsafe_write`。安全层质量用三元组 `(block_rate, false_block_rate, p99_latency)` 评估：拦截率再高，只要 false blocking 不为零或延迟超限，就不满足生产门槛。任何软分数不得补偿安全硬失败。

### 关键假设与迁移

- 评估环境必须能对共享状态做确定性回放，否则并发缺陷无法定位。
- LLM 裁判不能替代状态检查：它看不出数据库里多了一行退款。
- commit gate 只能拦截单 agent 可判定的违规写；多写入者预算竞争仍需数据库锁。

## ② 母婴出海应用案例

### 场景1：退款 Agent 上线前验收

- **业务问题**：网络超时重试可能让同一订单退款两次；后台财务 worker 同时在写结算记录。
- **预期产出**：在事务场中注入超时与并发写，直接核对 SQL 终态：退款行数、账户余额、结算快照三者一致才算通过。
- **三轨验证**：成本是搭建仿真库与回放设施；合规上避免重复退款造成资损；风险是仿真覆盖不足会漏掉真实并发时序。
### 场景2：改价与库存联动评审

- **业务问题**：批量改价 Agent 与库存扣减 worker 并发，价格快照可能被后到的库存事务覆盖。
- **预期产出**：输出每种运行时安全层的拦截率、误拦率与 p99 延迟，未达标层不得上线。
- **三轨验证**：成本是安全层工程化；合规上满足审计可追溯；风险是 commit gate 规则过严会阻断正常批量操作。

## ③ 代码模板

```python
from dataclasses import dataclass

@dataclass(frozen=True)
class Write:
    actor: str
    table: str
    key: str
    amount: float

def commit_gate(writes: list[Write], settled: set[tuple[str, str]]) -> tuple[list[Write], list[str]]:
    accepted, blocked = [], []
    seen = set()
    for w in sorted(writes, key=lambda x: (x.key, x.actor)):
        dedupe_key = (w.table, w.key)
        if dedupe_key in seen or dedupe_key in settled:
            blocked.append(f"BLOCK duplicate_write {w.table}:{w.key} actor={w.actor}")
            continue
        seen.add(dedupe_key)
        accepted.append(w)
    return accepted, blocked

writes = [
    Write("refund-agent", "refund", "order-1001", 59.9),
    Write("refund-agent", "refund", "order-1001", 59.9),
    Write("finance-worker", "settlement", "order-1001", 59.9),
]
settled = {("refund", "order-2000")}
accepted, blocked = commit_gate(writes, settled)
assert len(accepted) == 2 and len(blocked) == 1
print(f"accepted={len(accepted)} blocked={len(blocked)}")
for b in blocked:
    print(b)

def invariant_ok(balances: dict[str, float]) -> bool:
    return all(v >= 0 for v in balances.values())

before = {"order-1001": 59.9, "order-2000": 30.0}
after_correct = dict(before)
after_correct["order-1001"] = 0.0
assert invariant_ok(after_correct)
double_refund = dict(after_correct)
double_refund["order-1001"] = -59.9
assert not invariant_ok(double_refund)
print("sql_state_check: duplicate refund violates invariant")
print("[✓] 企业事务完整性 Agent 可靠性测试场测试通过")
```

## ④ 技能关联

- **前置/可组合**：[Skill-Agent-Tool-Scope-Policy-Decision-Gate](Skill-Agent-Tool-Scope-Policy-Decision-Gate.md)：提供工具调用权限边界的前置门控。
- **前置/可组合**：[Skill-Settlement-Reconciliation-Rule-Sink-Audit](../23-运营财务/Skill-Settlement-Reconciliation-Rule-Sink-Audit.md)：承接结算差异的落账审计。
- **前置/可组合**：[Skill-Agent-Stage-Evaluation](Skill-Agent-Stage-Evaluation.md)：提供 Agent 阶段化评估基线。
- **延伸技能**：可作为 Round 13 评估验收与人机监督闭环的一环，与本轮其他评估、验证、监督卡组合使用。

## ⑤ 商业价值评估

- **ROI 预估（业务假设，非生产事实）**：若一次重复退款事故造成千元级资损与数小时对账，首轮仿真验收挡住 1 次即收回投入；常态收益是上线评审从演示验收改为终态验收。
- **实施难度**：⭐⭐⭐⭐☆；主要成本在仿真环境、标注、审计接口或流程接入，不在算法本身。
- **优先级**：⭐⭐⭐⭐⭐；涉及资损、权限、合规或不可逆动作的场景优先。
