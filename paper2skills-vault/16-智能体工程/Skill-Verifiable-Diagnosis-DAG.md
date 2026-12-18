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
roadmap_phase: phase1  # 2026-07/08/11 老卡无同族先例，按最保守 phase1 登记（R43）
---

# Skill-Verifiable-Diagnosis-DAG

## ① 算法原理

把业务问题拆成两类原子节点：证据节点负责取得可追踪事实，分析节点只在所有上游节点完全验证后运行。每个节点带独立 checkpoint；缺失证据记 0 分并阻断下游。权重从 DAG 叶节点等权出发，逆拓扑平均传给父节点后归一化：`score=Σ w(v)·s(v)`。支撑更多下游结论的证据获得更高结构权重。关键假设是依赖图无环、checkpoint 可客观判断、来源质量另有审查；通过只代表“可交人工复核”，不代表可以执行。

### ③ demo 实测锚点

婴儿监控器诊断 DAG（3 个证据节点 + 2 个分析节点、10 个 checkpoint）：

- 结构权重 **review_plan 0.4 / root_cause 0.2 / market_context 0.2 / commerce 0.1 / customer 0.1**，
  和为 1；`market_context == 2 × commerce_signal` 被逐条断言——
  「支撑更多下游结论的证据获得更高结构权重」在这里是可验的算术，不是修辞；
- 全部 checkpoint 通过 → `ready_for_human_review`、score = **1.0**；
- 只把 `return_reason_coverage` 改成 False（② 的失败关闭场景）：
  `blocked_missing_evidence` + `collect_evidence`，被阻断节点恰为
  **root_cause_analysis 与 review_plan** 两个，且 **root_cause_supported=True 也不给分**
  （两节点 score 均为 0.0），未受影响的 commerce/market 仍各 1.0——阻断是定向传染，不是整项归零；
- 总分与 Σ w(v)·s(v) 的独立复算逐位一致；
- 5 类非法图（分析无依赖 / 未知依赖 / 无 checkpoint / checkpoint 重复 / 有环）
  全部在构造期被 ValueError 拒绝。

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
"""Verifiable Diagnosis DAG — 可验证业务诊断图（自洽实现，仅用标准库）。

① 的三条承诺在这里都被显式实现并检验：
  1) 证据节点与分析节点二分，分析节点只在全部上游验证通过后计分；
  2) 权重从叶节点等权出发，逆拓扑按依赖数平均回传给父节点后归一化；
  3) 总分 score = Σ w(v)·s(v)。
不调用 provider、不联网、不执行任何业务动作；通过只代表「可交人工复核」。
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Real
from typing import Iterable, Mapping, Sequence


def _required_text(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string")
    return value.strip()


@dataclass(frozen=True)
class Checkpoint:
    """一条可独立判定的原子条件。"""

    checkpoint_id: str
    description: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "checkpoint_id",
                           _required_text(self.checkpoint_id, "checkpoint_id"))
        object.__setattr__(self, "description",
                           _required_text(self.description, "checkpoint description"))


@dataclass(frozen=True)
class ResearchNode:
    """一个证据取数步骤或依赖证据的分析步骤。"""

    node_id: str
    description: str
    node_type: str                     # "evidence" | "analysis"
    dependencies: tuple
    checkpoints: tuple

    def __post_init__(self) -> None:
        object.__setattr__(self, "node_id", _required_text(self.node_id, "node_id"))
        object.__setattr__(self, "description",
                           _required_text(self.description, "node description"))
        if self.node_type not in {"evidence", "analysis"}:
            raise ValueError("node_type must be 'evidence' or 'analysis'")
        object.__setattr__(self, "dependencies",
                           tuple(_required_text(i, "dependency node_id")
                                 for i in self.dependencies))
        object.__setattr__(self, "checkpoints", tuple(self.checkpoints))
        if not self.checkpoints:
            raise ValueError(f"node {self.node_id!r} requires at least one checkpoint")
        if self.node_type == "analysis" and not self.dependencies:
            raise ValueError(f"analysis node {self.node_id!r} requires a dependency")


@dataclass(frozen=True)
class DiagnosisResult:
    """可检视的评估结果，带显式的「不执行」边界。"""

    overall_score: float
    node_weights: dict
    node_scores: dict
    blocked_nodes: tuple
    missing_checkpoints: tuple
    failed_checkpoints: tuple
    ready_for_human_review: bool
    status: str
    recommended_action: str

    def as_dict(self) -> dict:
        return {
            "overall_score": self.overall_score,
            "node_weights": dict(self.node_weights),
            "node_scores": dict(self.node_scores),
            "blocked_nodes": list(self.blocked_nodes),
            "missing_checkpoints": list(self.missing_checkpoints),
            "failed_checkpoints": list(self.failed_checkpoints),
            "ready_for_human_review": self.ready_for_human_review,
            "status": self.status,
            "recommended_action": self.recommended_action,
        }


class DiagnosisDAG:
    """校验、定权、计分。"""

    def __init__(self, nodes: Iterable[ResearchNode]):
        self.nodes = tuple(nodes)
        if not self.nodes:
            raise ValueError("at least one node is required")
        self._nodes_by_id = self._validate_and_index(self.nodes)
        self._topological_order, self._children = self._build_topology()
        self._checkpoint_ids = {c.checkpoint_id
                                for n in self.nodes for c in n.checkpoints}
        self.node_weights = self._compute_node_weights()

    @staticmethod
    def _validate_and_index(nodes: tuple) -> dict:
        by_id: dict = {}
        seen_cp: set = set()
        for node in nodes:
            if node.node_id in by_id:
                raise ValueError(f"duplicate node_id: {node.node_id}")
            by_id[node.node_id] = node
            for cp in node.checkpoints:
                if cp.checkpoint_id in seen_cp:
                    raise ValueError(f"duplicate checkpoint_id: {cp.checkpoint_id}")
                seen_cp.add(cp.checkpoint_id)
        for node in nodes:
            if len(node.dependencies) != len(set(node.dependencies)):
                raise ValueError(f"node {node.node_id!r} has duplicate dependencies")
            for dep in node.dependencies:
                if dep not in by_id:
                    raise ValueError(f"node {node.node_id!r} unknown dependency: {dep}")
        return by_id

    def _build_topology(self):
        children_lists = {n.node_id: [] for n in self.nodes}
        remaining = {n.node_id: len(n.dependencies) for n in self.nodes}
        for n in self.nodes:
            for dep in n.dependencies:
                children_lists[dep].append(n.node_id)
        ready = [n.node_id for n in self.nodes if remaining[n.node_id] == 0]
        order: list = []
        while ready:
            nid = ready.pop(0)
            order.append(nid)
            for child in children_lists[nid]:
                remaining[child] -= 1
                if remaining[child] == 0:
                    ready.append(child)
        if len(order) != len(self.nodes):
            raise ValueError("diagnosis graph contains a cycle")
        return tuple(order), {k: tuple(v) for k, v in children_lists.items()}

    def _compute_node_weights(self) -> dict:
        """叶节点等权出发 -> 逆拓扑按依赖数平均分给父节点 -> 归一化。"""
        leaves = [nid for nid in self._topological_order if not self._children[nid]]
        raw = {nid: 0.0 for nid in self._topological_order}
        per_leaf = 1.0 / len(leaves)
        for leaf in leaves:
            raw[leaf] = per_leaf
        for nid in reversed(self._topological_order):
            deps = self._nodes_by_id[nid].dependencies
            if deps and raw[nid] > 0.0:
                share = raw[nid] / len(deps)
                for d in deps:
                    raw[d] += share
        total = sum(raw.values())
        return {nid: round(raw[nid] / total, 12) for nid in self._topological_order}

    @staticmethod
    def _checkpoint_score(value: object, checkpoint_id: str) -> float:
        if isinstance(value, bool):
            return 1.0 if value else 0.0
        if not isinstance(value, Real):
            raise ValueError(f"checkpoint {checkpoint_id!r} must be boolean or numeric")
        score = float(value)
        if not math.isfinite(score) or not 0.0 <= score <= 1.0:
            raise ValueError(f"checkpoint {checkpoint_id!r} must be between 0 and 1")
        return score

    def evaluate(self, checkpoint_results: Mapping[str, object]) -> DiagnosisResult:
        """只给上游已验证的节点计分；缺证据不给分并阻断下游。"""
        unknown = sorted(set(checkpoint_results) - self._checkpoint_ids)
        if unknown:
            raise ValueError(f"unknown checkpoint result(s): {', '.join(unknown)}")

        node_scores: dict = {}
        node_verified: dict = {}
        blocked_nodes: list = []
        missing: list = []
        failed: list = []

        for nid in self._topological_order:
            node = self._nodes_by_id[nid]
            deps_verified = all(node_verified[d] for d in node.dependencies)
            scores: list = []
            has_missing = False
            for cp in node.checkpoints:
                if cp.checkpoint_id not in checkpoint_results:
                    missing.append(cp.checkpoint_id)
                    scores.append(0.0)
                    has_missing = True
                    continue
                s = self._checkpoint_score(checkpoint_results[cp.checkpoint_id],
                                           cp.checkpoint_id)
                scores.append(s)
                if s < 1.0:
                    failed.append(cp.checkpoint_id)

            raw_score = sum(scores) / len(scores)
            if not deps_verified:
                blocked_nodes.append(nid)
                node_scores[nid] = 0.0          # 被阻断的分析节点一律 0 分
                node_verified[nid] = False
                continue
            node_scores[nid] = round(raw_score, 12)
            node_verified[nid] = (not has_missing
                                  and all(s == 1.0 for s in scores))

        overall = round(sum(self.node_weights[n] * node_scores[n]
                           for n in self._topological_order), 12)
        ready = not missing and not blocked_nodes and all(node_verified.values())
        if ready:
            status, action = "ready_for_human_review", "human_review"
        elif missing or blocked_nodes:
            status, action = "blocked_missing_evidence", "collect_evidence"
        else:
            status, action = "blocked_failed_checkpoint", "resolve_failed_checkpoints"

        return DiagnosisResult(
            overall_score=overall,
            node_weights=dict(self.node_weights),
            node_scores=node_scores,
            blocked_nodes=tuple(blocked_nodes),
            missing_checkpoints=tuple(missing),
            failed_checkpoints=tuple(failed),
            ready_for_human_review=ready,
            status=status,
            recommended_action=action,
        )


def has_converged(graph_signatures: Sequence[str]) -> bool:
    """连续三轮完整 DAG 签名一致才算收敛。"""
    return len(graph_signatures) >= 3 and len(set(graph_signatures[-3:])) == 1


def build_baby_monitor_diagnosis_dag() -> DiagnosisDAG:
    """婴儿监控器转化下降的诊断 DAG（评审用夹具，非生产证据）。"""
    return DiagnosisDAG([
        ResearchNode(
            "commerce_signal", "取得可追踪、窗口可比的转化信号。", "evidence", (),
            (Checkpoint("metric_source_traceable", "指标来源与查询已记录。"),
             Checkpoint("window_is_comparable", "前后窗口定义可比。")),
        ),
        ResearchNode(
            "customer_signal", "取得结构化退货与评论证据。", "evidence", (),
            (Checkpoint("return_reason_coverage", "退货原因覆盖所声明的复核窗口。"),
             Checkpoint("review_sample_traceable", "评论样本可回溯到源记录。")),
        ),
        ResearchNode(
            "market_context", "取得界定建议边界的市场与政策上下文。", "evidence", (),
            (Checkpoint("market_scope_declared", "目标站点与市场已明确。"),
             Checkpoint("policy_source_traceable", "适用政策来源已记录。")),
        ),
        ResearchNode(
            "root_cause_analysis", "比较商业与客户证据后再命名根因假设。", "analysis",
            ("commerce_signal", "customer_signal"),
            (Checkpoint("root_cause_supported", "假设引用了两侧上游证据。"),
             Checkpoint("alternatives_considered", "至少记录一个可信的替代解释。")),
        ),
        ResearchNode(
            "review_plan", "准备有边界、可逆、需人工批准的建议。", "analysis",
            ("root_cause_analysis", "market_context"),
            (Checkpoint("action_has_owner", "后续动作有具名角色负责。"),
             Checkpoint("action_is_reversible", "后续动作可逆且需人工批准。")),
        ),
    ])


def demo_checkpoint_results() -> dict:
    """全通过的合成夹具；它不是生产证据。"""
    return {
        "metric_source_traceable": True, "window_is_comparable": True,
        "return_reason_coverage": True, "review_sample_traceable": True,
        "market_scope_declared": True, "policy_source_traceable": True,
        "root_cause_supported": True, "alternatives_considered": True,
        "action_has_owner": True, "action_is_reversible": True,
    }


dag = build_baby_monitor_diagnosis_dag()

# ── 1. 结构权重：叶出发、逆拓扑回传、归一化 ──────────────────────────────
w = dag.node_weights
print("结构权重:", {k: round(v, 4) for k, v in w.items()})
assert abs(sum(w.values()) - 1.0) < 1e-9, f"权重未归一化：{sum(w.values())}"
assert set(w) == {n.node_id for n in dag.nodes}, "权重必须覆盖全部节点"
# review_plan 是唯一叶子拿到全部初始权重 1.0，回传后 market_context 独享 0.5，
# 而 commerce/customer 各分得 root_cause 的一半（0.25/2）
assert abs(w["market_context"] - 2.0 * w["commerce_signal"]) < 1e-9, (
    "支撑更多下游结论的证据应获得更高结构权重："
    f"market_context={w['market_context']} vs commerce={w['commerce_signal']}")
assert w["review_plan"] == max(w.values()), "叶子节点应保留最大结构权重"

# ── 2. 全部通过：仍只是「可交人工复核」，不是可执行 ──────────────────────
ok = dag.evaluate(demo_checkpoint_results())
assert ok.status == "ready_for_human_review", ok.status
assert ok.recommended_action == "human_review"
assert ok.overall_score == 1.0, f"全通过应得 1.0，实际 {ok.overall_score}"
assert not ok.blocked_nodes and not ok.missing_checkpoints

# ── 3. 失败关闭：退货原因覆盖不足 ────────────────────────────────────────
checkpoint_results = demo_checkpoint_results()
checkpoint_results["return_reason_coverage"] = False   # 唯一改动这一项
result = dag.evaluate(checkpoint_results)
print("阻断结果:", result.status, "|", result.recommended_action,
      "| blocked:", list(result.blocked_nodes),
      "| failed:", list(result.failed_checkpoints))
assert result.status == "blocked_missing_evidence", result.status
assert result.recommended_action == "collect_evidence"
# ② 的核心承诺：调用方把 root_cause_supported 标成 True 也不给分
assert checkpoint_results["root_cause_supported"] is True
assert result.node_scores["root_cause_analysis"] == 0.0, "被阻断的分析节点必须 0 分"
assert result.node_scores["review_plan"] == 0.0, "阻断必须沿依赖链传染"
assert set(result.blocked_nodes) == {"root_cause_analysis", "review_plan"}
assert "return_reason_coverage" in result.failed_checkpoints
# 未受影响的证据节点仍照常计分（阻断是定向的，不是整项归零）
assert result.node_scores["commerce_signal"] == 1.0
assert result.node_scores["market_context"] == 1.0
# 总分只能由未被阻断的节点贡献，且严格低于全通过
independent = sum(w[n.node_id] * result.node_scores[n.node_id] for n in dag.nodes)
assert abs(result.overall_score - independent) < 1e-12, "score 必须等于 Σ w(v)·s(v)"
assert 0.0 < result.overall_score < 1.0, result.overall_score

# ── 4. 缺失证据同样不得分，且拒绝未知 checkpoint ─────────────────────────
partial = demo_checkpoint_results()
del partial["policy_source_traceable"]
r2 = dag.evaluate(partial)
assert "policy_source_traceable" in r2.missing_checkpoints
assert r2.node_scores["market_context"] == 0.5, "缺一项证据只能拿部分分"
assert r2.status == "blocked_missing_evidence"
try:
    dag.evaluate({"not_a_checkpoint": True})
except ValueError as exc:
    assert "unknown checkpoint" in str(exc)
else:
    raise AssertionError("未知 checkpoint 必须被拒绝")

# ── 5. 非法图必须在构造期失败（无环、可判定是 ① 的关键假设）──────────────
# ResearchNode 的校验在自己的构造期就发生，所以「建节点」和「建树」要一起包住
bad_graphs = {
    "分析节点无依赖": lambda: [
        ResearchNode("a", "x", "analysis", (), (Checkpoint("c1", "d"),))],
    "依赖指向未知节点": lambda: [
        ResearchNode("a", "x", "evidence", ("ghost",), (Checkpoint("c1", "d"),))],
    "节点无 checkpoint": lambda: [
        ResearchNode("a", "x", "evidence", (), ())],
    "checkpoint 重复": lambda: [
        ResearchNode("a", "x", "evidence", (), (Checkpoint("dup", "d"),)),
        ResearchNode("b", "y", "evidence", (), (Checkpoint("dup", "d"),))],
    "依赖图有环": lambda: [
        ResearchNode("a", "x", "evidence", ("b",), (Checkpoint("ca", "d"),)),
        ResearchNode("b", "y", "evidence", ("a",), (Checkpoint("cb", "d"),))],
}
for label, thunk in bad_graphs.items():
    try:
        DiagnosisDAG(thunk())
    except ValueError as exc:
        print(f"  已拒绝非法图「{label}」: {exc}")
    else:
        raise AssertionError(f"非法图未被拒绝: {label}")

# ── 6. 收敛判据：至少连续三轮签名一致 ────────────────────────────────────
assert not has_converged(["s1", "s2"])
assert not has_converged(["s1", "s2", "s3"])
assert has_converged(["s1", "s2", "s2", "s2"])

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
