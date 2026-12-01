"""Deterministic, review-only diagnosis DAG derived from TaskEvolving.

The paper uses evidence and analysis nodes with independently verifiable
checkpoints, then propagates equal initial weight from DAG leaves back to their
parents.  This module implements that structure without an LLM, a provider, a
network call, or an action executor.  A successful result is ready for human
review; it is never an authorization to change a business system.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Real
from typing import Iterable, Literal, Mapping, Sequence


NodeType = Literal["evidence", "analysis"]


def _required_text(value: object, field: str) -> str:
    if not isinstance(value, str) or not value.strip():
        raise ValueError(f"{field} must be a non-empty string")
    return value.strip()


@dataclass(frozen=True)
class Checkpoint:
    """One atomic, independently judgeable condition."""

    checkpoint_id: str
    description: str

    def __post_init__(self) -> None:
        object.__setattr__(self, "checkpoint_id", _required_text(self.checkpoint_id, "checkpoint_id"))
        object.__setattr__(self, "description", _required_text(self.description, "checkpoint description"))


@dataclass(frozen=True)
class ResearchNode:
    """An atomic evidence-retrieval or evidence-dependent analysis step."""

    node_id: str
    description: str
    node_type: NodeType
    dependencies: tuple[str, ...]
    checkpoints: tuple[Checkpoint, ...]

    def __post_init__(self) -> None:
        object.__setattr__(self, "node_id", _required_text(self.node_id, "node_id"))
        object.__setattr__(self, "description", _required_text(self.description, "node description"))
        if self.node_type not in {"evidence", "analysis"}:
            raise ValueError("node_type must be 'evidence' or 'analysis'")
        object.__setattr__(
            self,
            "dependencies",
            tuple(_required_text(item, "dependency node_id") for item in self.dependencies),
        )
        object.__setattr__(self, "checkpoints", tuple(self.checkpoints))
        if not self.checkpoints:
            raise ValueError(f"node {self.node_id!r} requires at least one checkpoint")
        if self.node_type == "analysis" and not self.dependencies:
            raise ValueError(f"analysis node {self.node_id!r} requires at least one dependency")


@dataclass(frozen=True)
class DiagnosisResult:
    """Inspectable evaluation result with an explicit non-execution boundary."""

    overall_score: float
    node_weights: dict[str, float]
    node_scores: dict[str, float]
    blocked_nodes: tuple[str, ...]
    missing_checkpoints: tuple[str, ...]
    failed_checkpoints: tuple[str, ...]
    ready_for_human_review: bool
    status: str
    recommended_action: str

    def as_dict(self) -> dict[str, object]:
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
    """Validate, weight, and score a checkpointed diagnosis DAG."""

    def __init__(self, nodes: Iterable[ResearchNode]):
        self.nodes = tuple(nodes)
        if not self.nodes:
            raise ValueError("at least one node is required")
        self._nodes_by_id = self._validate_and_index(self.nodes)
        self._topological_order, self._children = self._build_topology()
        self._checkpoint_ids = {
            checkpoint.checkpoint_id
            for node in self.nodes
            for checkpoint in node.checkpoints
        }
        self.node_weights = self._compute_node_weights()

    @staticmethod
    def _validate_and_index(nodes: tuple[ResearchNode, ...]) -> dict[str, ResearchNode]:
        by_id: dict[str, ResearchNode] = {}
        checkpoint_ids: set[str] = set()
        for node in nodes:
            if node.node_id in by_id:
                raise ValueError(f"duplicate node_id: {node.node_id}")
            by_id[node.node_id] = node
            for checkpoint in node.checkpoints:
                if checkpoint.checkpoint_id in checkpoint_ids:
                    raise ValueError(f"duplicate checkpoint_id: {checkpoint.checkpoint_id}")
                checkpoint_ids.add(checkpoint.checkpoint_id)

        for node in nodes:
            duplicate_dependencies = len(node.dependencies) != len(set(node.dependencies))
            if duplicate_dependencies:
                raise ValueError(f"node {node.node_id!r} has duplicate dependencies")
            for dependency in node.dependencies:
                if dependency not in by_id:
                    raise ValueError(
                        f"node {node.node_id!r} has unknown dependency: {dependency}"
                    )
        return by_id

    def _build_topology(self) -> tuple[tuple[str, ...], dict[str, tuple[str, ...]]]:
        children_lists: dict[str, list[str]] = {node.node_id: [] for node in self.nodes}
        remaining_dependencies = {
            node.node_id: len(node.dependencies) for node in self.nodes
        }
        for node in self.nodes:
            for dependency in node.dependencies:
                children_lists[dependency].append(node.node_id)

        ready = [node.node_id for node in self.nodes if remaining_dependencies[node.node_id] == 0]
        order: list[str] = []
        while ready:
            node_id = ready.pop(0)
            order.append(node_id)
            for child in children_lists[node_id]:
                remaining_dependencies[child] -= 1
                if remaining_dependencies[child] == 0:
                    ready.append(child)

        if len(order) != len(self.nodes):
            raise ValueError("diagnosis graph contains a cycle")
        children = {node_id: tuple(items) for node_id, items in children_lists.items()}
        return tuple(order), children

    def _compute_node_weights(self) -> dict[str, float]:
        leaves = [node_id for node_id in self._topological_order if not self._children[node_id]]
        raw = {node_id: 0.0 for node_id in self._topological_order}
        initial_leaf_weight = 1.0 / len(leaves)
        for leaf in leaves:
            raw[leaf] = initial_leaf_weight

        for node_id in reversed(self._topological_order):
            dependencies = self._nodes_by_id[node_id].dependencies
            if dependencies and raw[node_id] > 0.0:
                share = raw[node_id] / len(dependencies)
                for dependency in dependencies:
                    raw[dependency] += share

        total = sum(raw.values())
        return {
            node_id: round(raw[node_id] / total, 12)
            for node_id in self._topological_order
        }

    @staticmethod
    def _checkpoint_score(value: object, checkpoint_id: str) -> float:
        if isinstance(value, bool):
            return 1.0 if value else 0.0
        if not isinstance(value, Real):
            raise ValueError(f"checkpoint {checkpoint_id!r} must be boolean or numeric")
        score = float(value)
        if not math.isfinite(score) or score < 0.0 or score > 1.0:
            raise ValueError(f"checkpoint {checkpoint_id!r} must be between 0 and 1")
        return score

    def evaluate(self, checkpoint_results: Mapping[str, object]) -> DiagnosisResult:
        """Evaluate only verified dependencies; missing evidence earns no credit."""

        unknown = sorted(set(checkpoint_results) - self._checkpoint_ids)
        if unknown:
            raise ValueError(f"unknown checkpoint result(s): {', '.join(unknown)}")

        node_scores: dict[str, float] = {}
        node_verified: dict[str, bool] = {}
        blocked_nodes: list[str] = []
        missing_checkpoints: list[str] = []
        failed_checkpoints: list[str] = []

        for node_id in self._topological_order:
            node = self._nodes_by_id[node_id]
            dependencies_verified = all(node_verified[dependency] for dependency in node.dependencies)
            scores: list[float] = []
            node_has_missing = False
            for checkpoint in node.checkpoints:
                if checkpoint.checkpoint_id not in checkpoint_results:
                    missing_checkpoints.append(checkpoint.checkpoint_id)
                    scores.append(0.0)
                    node_has_missing = True
                    continue
                score = self._checkpoint_score(
                    checkpoint_results[checkpoint.checkpoint_id],
                    checkpoint.checkpoint_id,
                )
                scores.append(score)
                if score < 1.0:
                    failed_checkpoints.append(checkpoint.checkpoint_id)

            raw_node_score = sum(scores) / len(scores)
            if not dependencies_verified:
                blocked_nodes.append(node_id)
                node_scores[node_id] = 0.0
                node_verified[node_id] = False
                continue

            node_scores[node_id] = round(raw_node_score, 12)
            node_verified[node_id] = (
                not node_has_missing and all(score == 1.0 for score in scores)
            )

        overall_score = round(
            sum(self.node_weights[node_id] * node_scores[node_id] for node_id in self._topological_order),
            12,
        )
        ready = not missing_checkpoints and not blocked_nodes and all(node_verified.values())
        if ready:
            status = "ready_for_human_review"
            recommended_action = "human_review"
        elif missing_checkpoints or blocked_nodes:
            status = "blocked_missing_evidence"
            recommended_action = "collect_evidence"
        else:
            status = "blocked_failed_checkpoint"
            recommended_action = "resolve_failed_checkpoints"

        return DiagnosisResult(
            overall_score=overall_score,
            node_weights=dict(self.node_weights),
            node_scores=node_scores,
            blocked_nodes=tuple(blocked_nodes),
            missing_checkpoints=tuple(missing_checkpoints),
            failed_checkpoints=tuple(failed_checkpoints),
            ready_for_human_review=ready,
            status=status,
            recommended_action=recommended_action,
        )


def has_converged(graph_signatures: Sequence[str]) -> bool:
    """Return true after three rounds whose complete DAG signatures match."""

    return len(graph_signatures) >= 3 and len(set(graph_signatures[-3:])) == 1


def build_baby_monitor_diagnosis_dag() -> DiagnosisDAG:
    """Create a review-only baby-monitor conversion diagnosis fixture."""

    return DiagnosisDAG(
        [
            ResearchNode(
                "commerce_signal",
                "Collect a traceable conversion signal over a comparable window.",
                "evidence",
                (),
                (
                    Checkpoint("metric_source_traceable", "The metric source and query are recorded."),
                    Checkpoint("window_is_comparable", "The before/after windows use comparable definitions."),
                ),
            ),
            ResearchNode(
                "customer_signal",
                "Collect structured return and review evidence.",
                "evidence",
                (),
                (
                    Checkpoint("return_reason_coverage", "Return reasons cover the declared review window."),
                    Checkpoint("review_sample_traceable", "The review sample can be traced to source records."),
                ),
            ),
            ResearchNode(
                "market_context",
                "Collect the market and policy context needed to bound a recommendation.",
                "evidence",
                (),
                (
                    Checkpoint("market_scope_declared", "Target storefronts and markets are explicit."),
                    Checkpoint("policy_source_traceable", "Applicable policy references are recorded."),
                ),
            ),
            ResearchNode(
                "root_cause_analysis",
                "Compare commerce and customer evidence before naming a root-cause hypothesis.",
                "analysis",
                ("commerce_signal", "customer_signal"),
                (
                    Checkpoint("root_cause_supported", "The hypothesis cites both upstream evidence nodes."),
                    Checkpoint("alternatives_considered", "At least one plausible alternative is documented."),
                ),
            ),
            ResearchNode(
                "review_plan",
                "Prepare a bounded, reversible recommendation for a human reviewer.",
                "analysis",
                ("root_cause_analysis", "market_context"),
                (
                    Checkpoint("action_has_owner", "The proposed follow-up has a named role owner."),
                    Checkpoint("action_is_reversible", "The proposed follow-up is reversible and needs human approval."),
                ),
            ),
        ]
    )


def demo_checkpoint_results() -> dict[str, bool]:
    """Return a synthetic all-pass fixture; it is not production evidence."""

    return {
        "metric_source_traceable": True,
        "window_is_comparable": True,
        "return_reason_coverage": True,
        "review_sample_traceable": True,
        "market_scope_declared": True,
        "policy_source_traceable": True,
        "root_cause_supported": True,
        "alternatives_considered": True,
        "action_has_owner": True,
        "action_is_reversible": True,
    }
