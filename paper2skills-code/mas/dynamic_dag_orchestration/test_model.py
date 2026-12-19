"""动态 DAG 编排确定性测试。"""
from .model import DynamicDAGEngine, DynamicDAGNode, NodeStatus


def _node(node_id, fn, dependencies=None, **kwargs):
    return DynamicDAGNode(
        node_id=node_id,
        description=node_id,
        fn=fn,
        dependencies=dependencies or [],
        **kwargs,
    )


def test_is_ready_when_all_dependencies_done():
    node = _node("b", lambda ctx: None, dependencies=["a"])
    assert not node.is_ready(set())
    assert node.is_ready({"a"})


def test_execute_dependency_chain_writes_context():
    def first(ctx):
        ctx["first"] = 1
        return 1

    def second(ctx):
        ctx["second"] = ctx["first"] + 1
        return ctx["second"]

    nodes = [_node("second", second, ["first"]), _node("first", first)]
    result = DynamicDAGEngine().execute_with_adaptation(nodes)
    assert result.success
    assert result.completed == ["first", "second"]
    assert result.context == {"first": 1, "second": 2}


def test_condition_false_skips_node_and_failure_is_recorded():
    def boom(ctx):
        raise RuntimeError("boom")

    nodes = [
        _node("skipped", lambda ctx: ctx.update(marker="bad"), condition=lambda ctx: False),
        _node("failed", boom),
    ]
    result = DynamicDAGEngine().execute_with_adaptation(nodes, {})
    assert not result.success
    assert "skipped" in result.skipped
    assert "failed" in result.failed
    assert result.context == {}
    assert nodes[0].status is NodeStatus.SKIPPED
    assert nodes[1].status is NodeStatus.FAILED


def test_empty_dag_returns_empty_success():
    result = DynamicDAGEngine().execute_with_adaptation([])
    assert result.success
    assert result.completed == []
