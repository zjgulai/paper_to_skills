"""Behavior tests for the verifiable diagnosis DAG Skill."""

from __future__ import annotations

import unittest

from .model import (
    Checkpoint,
    DiagnosisDAG,
    ResearchNode,
    build_baby_monitor_diagnosis_dag,
    demo_checkpoint_results,
    has_converged,
)


class DiagnosisDAGTests(unittest.TestCase):
    def test_reverse_leaf_weights_follow_the_paper_formula(self) -> None:
        dag = DiagnosisDAG(
            [
                ResearchNode("e1", "Evidence one", "evidence", (), (Checkpoint("c1", "C1"),)),
                ResearchNode("e2", "Evidence two", "evidence", (), (Checkpoint("c2", "C2"),)),
                ResearchNode(
                    "a1",
                    "Analysis",
                    "analysis",
                    ("e1", "e2"),
                    (Checkpoint("c3", "C3"),),
                ),
            ]
        )

        self.assertEqual(dag.node_weights, {"e1": 0.25, "e2": 0.25, "a1": 0.5})

    def test_duplicate_unknown_and_cyclic_nodes_are_rejected(self) -> None:
        duplicate = [
            ResearchNode("e1", "One", "evidence", (), (Checkpoint("c1", "C1"),)),
            ResearchNode("e1", "Two", "evidence", (), (Checkpoint("c2", "C2"),)),
        ]
        with self.assertRaisesRegex(ValueError, "duplicate node_id"):
            DiagnosisDAG(duplicate)

        unknown = [
            ResearchNode("a1", "Analysis", "analysis", ("missing",), (Checkpoint("c1", "C1"),))
        ]
        with self.assertRaisesRegex(ValueError, "unknown dependency"):
            DiagnosisDAG(unknown)

        cycle = [
            ResearchNode("a1", "A1", "analysis", ("a2",), (Checkpoint("c1", "C1"),)),
            ResearchNode("a2", "A2", "analysis", ("a1",), (Checkpoint("c2", "C2"),)),
        ]
        with self.assertRaisesRegex(ValueError, "cycle"):
            DiagnosisDAG(cycle)

    def test_checkpoint_ids_must_be_unique_and_nodes_must_be_atomic(self) -> None:
        with self.assertRaisesRegex(ValueError, "checkpoint_id"):
            DiagnosisDAG(
                [
                    ResearchNode("e1", "One", "evidence", (), (Checkpoint("same", "C1"),)),
                    ResearchNode("e2", "Two", "evidence", (), (Checkpoint("same", "C2"),)),
                ]
            )

        with self.assertRaisesRegex(ValueError, "at least one checkpoint"):
            DiagnosisDAG([ResearchNode("e1", "One", "evidence", (), ())])

    def test_analysis_is_blocked_until_all_dependencies_are_verified(self) -> None:
        dag = build_baby_monitor_diagnosis_dag()
        results = demo_checkpoint_results()
        results["return_reason_coverage"] = False
        results["root_cause_supported"] = True
        results["action_has_owner"] = True

        diagnosis = dag.evaluate(results)

        self.assertIn("root_cause_analysis", diagnosis.blocked_nodes)
        self.assertIn("review_plan", diagnosis.blocked_nodes)
        self.assertEqual(diagnosis.node_scores["root_cause_analysis"], 0.0)
        self.assertFalse(diagnosis.ready_for_human_review)
        self.assertEqual(diagnosis.status, "blocked_missing_evidence")

    def test_missing_checkpoint_is_explicit_and_cannot_receive_credit(self) -> None:
        dag = build_baby_monitor_diagnosis_dag()
        results = demo_checkpoint_results()
        del results["window_is_comparable"]

        diagnosis = dag.evaluate(results)

        self.assertEqual(diagnosis.missing_checkpoints, ("window_is_comparable",))
        self.assertLess(diagnosis.overall_score, 1.0)
        self.assertFalse(diagnosis.ready_for_human_review)

    def test_complete_business_fixture_is_deterministic_and_review_only(self) -> None:
        dag = build_baby_monitor_diagnosis_dag()

        first = dag.evaluate(demo_checkpoint_results())
        second = dag.evaluate(demo_checkpoint_results())

        self.assertEqual(first.as_dict(), second.as_dict())
        self.assertEqual(first.overall_score, 1.0)
        self.assertEqual(first.status, "ready_for_human_review")
        self.assertTrue(first.ready_for_human_review)
        self.assertEqual(first.recommended_action, "human_review")
        self.assertEqual(first.blocked_nodes, ())

    def test_checkpoint_scores_are_bounded(self) -> None:
        dag = build_baby_monitor_diagnosis_dag()
        results: dict[str, object] = {}
        results.update(demo_checkpoint_results())
        results["metric_source_traceable"] = 1.01

        with self.assertRaisesRegex(ValueError, "between 0 and 1"):
            dag.evaluate(results)

    def test_convergence_requires_three_rounds_and_two_unchanged_transitions(self) -> None:
        self.assertFalse(has_converged(["g1", "g1"]))
        self.assertFalse(has_converged(["g1", "g2", "g2"]))
        self.assertTrue(has_converged(["g1", "g2", "g2", "g2"]))
        self.assertFalse(has_converged(["g1", "g2", "g2", "g3"]))


if __name__ == "__main__":
    unittest.main()
