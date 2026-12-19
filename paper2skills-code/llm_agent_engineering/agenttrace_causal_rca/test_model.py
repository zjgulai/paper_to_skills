"""agenttrace_causal_rca 确定性测试：DAG 构建、反向 BFS 根因、无失败边界。"""
from .model import (
    CausalDAG,
    CausalDAGBuilder,
    ExecutionEvent,
    RCAEngine,
    _make_wfa_failure_scenario,
)


def _event(agent_id, ts, inputs, outputs, status="SUCCESS"):
    return ExecutionEvent(agent_id, "RETURN", ts, inputs, outputs, status)


def test_dag_add_dedupes_edges_and_terminal_failure():
    dag = CausalDAG()
    dag.add_node(_event("A", 1.0, {}, {"t": "x"}, "FAILED"))
    dag.add_node(_event("B", 2.0, {}, {}, "FAILED"))
    dag.add_edge("A", "B")
    dag.add_edge("A", "B")
    assert dag.edges["A"] == ["B"]
    assert dag.reverse_edges["B"] == ["A"]
    assert dag.get_terminal_failure() == "B"


def test_builder_links_by_token_and_timestamp_order():
    events = [
        _event("A", 1.0, {}, {"token": "T1"}),
        _event("B", 2.0, {"token": "T1"}, {}),
        _event("C", 0.5, {"token": "T1"}, {}),  # 早于 A，不应连边
    ]
    dag = CausalDAGBuilder().from_execution_log(events)
    assert dag.edges["A"] == ["B"]
    assert "C" not in dag.edges["A"]


def test_flatten_values_handles_nested_structures():
    flatten = CausalDAGBuilder._flatten_values
    assert flatten({"a": {"b": [1, None, "x"]}, "c": (2,)}) == {"1", "x", "2"}


def test_rca_engine_full_failure_path():
    dag = CausalDAGBuilder().from_execution_log(_make_wfa_failure_scenario())
    result = RCAEngine().locate_root_cause(dag)
    assert result is not None
    assert result.root_agent == "DemandForecastAgent"
    assert result.causal_path == [
        "DemandForecastAgent", "ProcurementAgent", "POOrderAgent",
    ]
    assert result.confidence == 1.0
    assert result.error_summary == "外部数据源 API 超时，无法获取历史销售数据"


def test_rca_engine_no_failures_boundary():
    dag = CausalDAGBuilder().from_execution_log([_event("A", 1.0, {}, {})])
    assert RCAEngine().locate_root_cause(dag) is None
