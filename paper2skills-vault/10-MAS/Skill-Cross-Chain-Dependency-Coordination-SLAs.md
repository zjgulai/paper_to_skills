---
doc_type: skill-card
module: 10-MAS
topic: 跨主链依赖协调与SLA契约传播
title: Skill-Cross-Chain-Dependency-Coordination-SLAs
domain: 10-MAS
expert_seats: ["AGT-002"]
tags: [dependency-coordination, sla-propagation, dag-scheduling, orchestration, agt-002]
source: literature-review
created: 2026-12-02
roadmap_phase: phase4
---

# 跨主链依赖协调与 SLA 截止期传播（Cross-Chain Dependency Coordination & SLA Propagation）

> **归属数字专家**：`AGT-002`（枢衡 · 场景自主编排与异常协调） | **画布定位**：`C-010 / C-011` 共同能力 · 依赖协调、DAG 截止期反向传播与阻塞解耦

## ① 算法原理

在三宝经营网络中，一次“欧洲黑五新品首发”往往横跨新品链（认证与大货入库）、新市场链（小语种本地化与 VAT 税号）和持续链（广告素材与 Listing 埋词）。若只约定最终上线日 $D_{\text{E2E}}$，而不做 **有向无环图（DAG）截止期反向传播（Deadline Back-Propagation）**，上游微小的 3 天延误就会在汇合节点引发雪崩式阻塞。

参考多智能体 DAG 依赖协调与多级截止期分解模型，本 Skill 对跨席位任务图 $\mathcal{G}=(\mathcal{V}, \mathcal{E})$ 执行确定性时序与就绪契约协调：
1. **最晚完成时间（LFT）反向传播**：
   $$\text{LFT}_u = \min_{(u, v) \in \mathcal{E}} \left(\text{LFT}_v - d_v\right), \quad \text{Slack}_u = \text{LFT}_u - \text{EFT}_u$$
   自动识别零松弛（$\text{Slack}_u \le 0$）的跨席位阻塞边（Blocking Handoffs）。
2. **输入契约就绪校验（Readiness Gate）**：下游席位启动前强制核验上游交付物状态；若上游延迟侵蚀下游 SLA，自动触发局部并行拆解（如先用工程样机拍非特写背景素材）或升级协调。

## ② 母婴出海应用场景

1. **新品首发跨 6 席位上市倒排协同**：将大促截单日反向分解为 `AGT-044`（CE/CPC 证书签发）、`AGT-019`（头程截关）、`AGT-028`（德法文案定稿）与 `AGT-031`（A+ 视频成片）的子 SLA，提前暴露零松弛卡点。
2. **大促价格调整与广告、客服前置同步**：改价动作生效前协调促销码互斥检查与售前话术同步，杜绝“前台已降价、客服仍按原价答复”。
3. **循环依赖死锁检测**：拦截“等包装定稿才能审合规、等合规审完才能定包装尺寸”的逻辑死锁，强制切分为两阶段解耦交付。

## ③ 代码模板

```python
from typing import Dict, List, Tuple


def coordinate_dag_deadlines(
    tasks: Dict[str, float],
    edges: List[Tuple[str, str]],
    e2e_deadline_day: float,
) -> Dict[str, object]:
    """在跨席位依赖 DAG 上计算最早/最晚完成时间、松弛度与阻塞边."""
    preds: Dict[str, List[str]] = {k: [] for k in tasks}
    succs: Dict[str, List[str]] = {k: [] for k in tasks}
    in_deg: Dict[str, int] = {k: 0 for k in tasks}
    for u, v in edges:
        succs[u].append(v)
        preds[v].append(u)
        in_deg[v] += 1

    topo: List[str] = []
    ready = sorted([k for k, d in in_deg.items() if d == 0])
    while ready:
        n = ready.pop(0)
        topo.append(n)
        for nxt in sorted(succs[n]):
            in_deg[nxt] -= 1
            if in_deg[nxt] == 0:
                ready.append(nxt)
                ready.sort()

    if len(topo) != len(tasks):
        return {"status": "CYCLE_DEADLOCK_DETECTED", "critical_nodes": [], "slack": {}}

    eft: Dict[str, float] = {}
    for n in topo:
        start = max((eft[p] for p in preds[n]), default=0.0)
        eft[n] = round(start + tasks[n], 2)

    lft: Dict[str, float] = {}
    for n in reversed(topo):
        if not succs[n]:
            lft[n] = e2e_deadline_day
        else:
            lft[n] = round(min(lft[s] - tasks[s] for s in succs[n]), 2)

    slack = {k: round(lft[k] - eft[k], 2) for k in sorted(tasks)}
    critical = [k for k in topo if slack[k] <= 0.0]
    status = "SLA_FEASIBLE" if max(eft.values()) <= e2e_deadline_day else "SLA_BREACH_ESCALATE"
    return {"status": status, "critical_nodes": critical, "slack": slack}


if __name__ == "__main__":
    durations = {"CERT": 10.0, "FREIGHT": 12.0, "LOCALE": 5.0, "LAUNCH": 2.0}
    deps = [("CERT", "FREIGHT"), ("CERT", "LOCALE"), ("FREIGHT", "LAUNCH"), ("LOCALE", "LAUNCH")]
    ok = coordinate_dag_deadlines(durations, deps, e2e_deadline_day=24.0)
    assert ok["status"] == "SLA_FEASIBLE" and ok["critical_nodes"] == ["CERT", "FREIGHT", "LAUNCH"]
    assert ok["slack"]["LOCALE"] == 7.0

    deadlock = coordinate_dag_deadlines({"A": 2.0, "B": 3.0}, [("A", "B"), ("B", "A")], 10.0)
    assert deadlock["status"] == "CYCLE_DEADLOCK_DETECTED"
    print(f"[✓] 跨主链依赖协调与 SLA 传播测试通过: crit={ok['critical_nodes']} dl={deadlock['status']}")
```

## ④ 技能关联

- **能力匹配路由**：[Skill-Dynamic-Capability-Matching-Expert-Routing](Skill-Dynamic-Capability-Matching-Expert-Routing.md)
- **异常检查点冻结**：[Skill-Dynamic-Workflow-Triage-Freeze-Recovery](Skill-Dynamic-Workflow-Triage-Freeze-Recovery.md)

## ⑤ 商业价值评估

- **消灭跨团队交接灰色地带**：把总截止日分解为每个席位清晰的最晚交付红线与可调配松弛时间。
- **提前化解逻辑死锁与关键路径延期**：避免大促前夜才发现前置合规或物流卡壳。
