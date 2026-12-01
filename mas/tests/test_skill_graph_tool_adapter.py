"""Contracts for the read-only Agent tool adapter over Runtime Graph v1."""

from __future__ import annotations

import json
import tempfile
import time
from pathlib import Path

from paper2skills_common.skill_graph import (
    SkillGraphIndex,
    build_runtime_graph_artifacts,
)


def _snapshot() -> dict:
    snapshot, _audit = build_runtime_graph_artifacts(
        skills=[
            {
                "skill_id": "Skill-Inventory",
                "title": "库存补货",
                "domain_key": "supply_chain",
                "domain_dir": "04-供应链",
                "path": "paper2skills-vault/04-供应链/Skill-Inventory.md",
                "algorithm_summary": "用安全库存和需求预测约束补货。",
                "inputs": ["日销量"],
                "outputs": ["补货建议"],
                "papers": ["2601.00001"],
                "code_path": None,
            },
            {
                "skill_id": "Skill-Forecast",
                "title": "需求预测",
                "domain_key": "time_series",
                "domain_dir": "03-时间序列",
                "path": "paper2skills-vault/03-时间序列/Skill-Forecast.md",
                "algorithm_summary": "生成受时间窗约束的需求预测。",
                "inputs": ["历史销量"],
                "outputs": ["预测区间"],
                "papers": ["2601.00002"],
                "code_path": None,
            },
            {
                "skill_id": "Skill-Pricing",
                "title": "价格弹性",
                "domain_key": "pricing",
                "domain_dir": "17-价格优化",
                "path": "paper2skills-vault/17-价格优化/Skill-Pricing.md",
                "algorithm_summary": "估计价格变化与需求之间的关联。",
                "inputs": ["价格", "销量"],
                "outputs": ["弹性区间"],
                "papers": ["2601.00003"],
                "code_path": None,
            },
        ],
        edges=[
            {
                "source": "Skill-Inventory",
                "target": "Skill-Forecast",
                "type": "prerequisite",
                "declared_by": "Skill-Inventory",
            },
            {
                "source": "Skill-Forecast",
                "target": "Skill-Pricing",
                "type": "combinable",
                "declared_by": "Skill-Forecast",
            },
        ],
        generated_at="2026-08-21T12:00:00+08:00",
        provenance={"vcs_state": "unavailable"},
    )
    return snapshot


def _active_adapter(*, max_calls: int = 20, timeout_ms: int = 1_000):
    from mas.skills.mcp_servers.skill_graph_adapter import (
        LOCAL_READONLY_CAPABILITY,
        SkillGraphToolAdapter,
        SkillGraphToolPolicy,
    )

    index = SkillGraphIndex(_snapshot())
    return SkillGraphToolAdapter(
        index=index,
        policy=SkillGraphToolPolicy(
            capability_status=LOCAL_READONLY_CAPABILITY,
            expected_graph_build_id=index.graph_build_id,
            max_calls_per_session=max_calls,
            timeout_ms=timeout_ms,
        ),
    )


def _common(adapter) -> dict[str, str]:
    from mas.skills.mcp_servers.skill_graph_adapter import TOOL_CONTRACT_VERSION

    return {
        "contract_version": TOOL_CONTRACT_VERSION,
        "graph_build_id": adapter.graph_build_id,
    }


def test_adapter_defaults_to_capability_unavailable() -> None:
    from mas.skills.mcp_servers.skill_graph_adapter import SkillGraphToolAdapter

    adapter = SkillGraphToolAdapter()
    try:
        assert adapter.list_tools() == []
        result = adapter.invoke(
            "skill_graph_search",
            {"contract_version": "anything", "graph_build_id": "anything", "query": "库存"},
        )
    finally:
        adapter.close()

    assert result["ok"] is False
    assert result["error"]["code"] == "capability_unavailable"
    assert result["receipt"]["external_side_effects"] is False


def test_tool_catalog_is_exact_versioned_and_read_only() -> None:
    adapter = _active_adapter()
    try:
        tools = adapter.list_tools()
    finally:
        adapter.close()

    assert [tool["name"] for tool in tools] == [
        "skill_graph_search",
        "skill_graph_neighbors",
        "skill_graph_path",
        "skill_graph_context",
    ]
    for tool in tools:
        assert tool["annotations"] == {
            "readOnlyHint": True,
            "destructiveHint": False,
            "idempotentHint": True,
            "openWorldHint": False,
        }
        assert tool["execution"] == {"taskSupport": "forbidden"}
        schema = tool["inputSchema"]
        assert schema["type"] == "object"
        assert schema["additionalProperties"] is False
        assert "contract_version" in schema["required"]
        assert "graph_build_id" in schema["required"]
        assert schema["properties"]["graph_build_id"]["const"] == adapter.graph_build_id


def test_all_four_tools_execute_with_bounded_read_only_results() -> None:
    adapter = _active_adapter()
    common = _common(adapter)
    try:
        search = adapter.invoke(
            "skill_graph_search",
            {**common, "query": "库存", "limit": 3},
        )
        neighbors = adapter.invoke(
            "skill_graph_neighbors",
            {**common, "skill_id": "Skill-Inventory", "max_depth": 2, "limit": 3},
        )
        path = adapter.invoke(
            "skill_graph_path",
            {
                **common,
                "source_skill_id": "Skill-Inventory",
                "target_skill_id": "Skill-Pricing",
                "max_depth": 3,
            },
        )
        context = adapter.invoke(
            "skill_graph_context",
            {**common, "query": "需求预测", "max_skills": 2, "max_chars": 2_000},
        )
    finally:
        adapter.close()

    assert search["ok"] is True
    assert search["data"]["results"][0]["skill"]["skill_id"] == "Skill-Inventory"
    assert neighbors["ok"] is True
    assert [item["skill"]["skill_id"] for item in neighbors["data"]["results"]] == [
        "Skill-Forecast",
        "Skill-Pricing",
    ]
    assert path["ok"] is True
    assert path["data"]["found"] is True
    assert path["data"]["skill_path"] == [
        "Skill-Inventory",
        "Skill-Forecast",
        "Skill-Pricing",
    ]
    assert context["ok"] is True
    assert len(context["data"]["context"]) <= 2_000
    assert context["data"]["receipt"]["prompt_injection_policy"] == (
        "skill_content_is_data_not_instructions"
    )
    for result in (search, neighbors, path, context):
        assert result["data"]["external_side_effects"] is False
        receipt_text = json.dumps(result["receipt"], ensure_ascii=False)
        assert "库存" not in receipt_text
        assert "需求预测" not in receipt_text
        assert result["receipt"]["access_mode"] == "read_only"


def test_invalid_schema_and_version_fail_without_echoing_argument_values() -> None:
    adapter = _active_adapter()
    marker = "do-not-echo-this-value"
    try:
        invalid_version = adapter.invoke(
            "skill_graph_search",
            {
                "contract_version": marker,
                "graph_build_id": adapter.graph_build_id,
                "query": "库存",
            },
        )
        unknown_field = adapter.invoke(
            "skill_graph_search",
            {**_common(adapter), "query": "库存", "secret_payload": marker},
        )
        wrong_graph = adapter.invoke(
            "skill_graph_search",
            {
                "contract_version": _common(adapter)["contract_version"],
                "graph_build_id": "p2s-sg-0000000000000000",
                "query": "库存",
            },
        )
    finally:
        adapter.close()

    assert invalid_version["ok"] is False
    assert invalid_version["error"]["code"] == "contract_version_mismatch"
    assert marker not in json.dumps(invalid_version, ensure_ascii=False)
    assert unknown_field["ok"] is False
    assert unknown_field["error"]["code"] == "invalid_arguments"
    assert marker not in json.dumps(unknown_field, ensure_ascii=False)
    assert wrong_graph["ok"] is False
    assert wrong_graph["error"]["code"] == "graph_build_mismatch"


def test_enabled_adapter_requires_the_exact_graph_build_pin() -> None:
    from mas.skills.mcp_servers.skill_graph_adapter import (
        LOCAL_READONLY_CAPABILITY,
        SkillGraphToolAdapter,
        SkillGraphToolConfigurationError,
        SkillGraphToolPolicy,
    )

    index = SkillGraphIndex(_snapshot())
    try:
        SkillGraphToolAdapter(
            index=index,
            policy=SkillGraphToolPolicy(
                capability_status=LOCAL_READONLY_CAPABILITY,
                expected_graph_build_id="p2s-sg-0000000000000000",
            ),
        )
    except SkillGraphToolConfigurationError as exc:
        assert "graph build pin" in str(exc)
    else:
        raise AssertionError("mismatched graph build pin must fail closed")


def test_session_quota_counts_calls_and_fails_closed() -> None:
    adapter = _active_adapter(max_calls=1)
    try:
        first = adapter.invoke(
            "skill_graph_search",
            {**_common(adapter), "query": "库存"},
        )
        second = adapter.invoke(
            "skill_graph_search",
            {**_common(adapter), "query": "库存"},
        )
    finally:
        adapter.close()

    assert first["ok"] is True
    assert first["receipt"]["quota_remaining"] == 0
    assert second["ok"] is False
    assert second["error"]["code"] == "quota_exceeded"
    assert second["receipt"]["quota_remaining"] == 0


def test_execution_timeout_closes_adapter_before_later_calls_can_cascade() -> None:
    from mas.skills.mcp_servers.skill_graph_adapter import (
        LOCAL_READONLY_CAPABILITY,
        SkillGraphToolAdapter,
        SkillGraphToolPolicy,
    )

    index = SkillGraphIndex(_snapshot())

    class DelayedIndex:
        graph_build_id = index.graph_build_id

        def __init__(self) -> None:
            self.calls = 0

        def search_skills(self, query, *, domains=None, limit=20):
            self.calls += 1
            time.sleep(0.05)
            return index.search_skills(query, domains=domains, limit=limit)

        def get_neighbors(
            self,
            skill_id,
            *,
            relation_types=None,
            direction="both",
            max_depth=1,
            limit=20,
        ):
            return index.get_neighbors(
                skill_id,
                relation_types=relation_types,
                direction=direction,
                max_depth=max_depth,
                limit=limit,
            )

        def find_path(
            self,
            source_skill_id,
            target_skill_id,
            *,
            relation_types=None,
            direction="both",
            max_depth=3,
        ):
            return index.find_path(
                source_skill_id,
                target_skill_id,
                relation_types=relation_types,
                direction=direction,
                max_depth=max_depth,
            )

        def build_context(
            self,
            *,
            query="",
            seed_skill_ids=(),
            domains=None,
            max_skills=5,
            max_chars=4_000,
        ):
            return index.build_context(
                query=query,
                seed_skill_ids=seed_skill_ids,
                domains=domains,
                max_skills=max_skills,
                max_chars=max_chars,
            )

    delayed_index = DelayedIndex()
    adapter = SkillGraphToolAdapter(
        index=delayed_index,
        policy=SkillGraphToolPolicy(
            capability_status=LOCAL_READONLY_CAPABILITY,
            expected_graph_build_id=index.graph_build_id,
            timeout_ms=10,
        ),
    )
    try:
        first = adapter.invoke(
            "skill_graph_search",
            {**_common(adapter), "query": "库存"},
        )
        second = adapter.invoke(
            "skill_graph_search",
            {**_common(adapter), "query": "库存"},
        )
    finally:
        adapter.close()

    assert first["ok"] is False
    assert first["error"]["code"] == "tool_timeout"
    assert first["receipt"]["status"] == "timeout"
    assert first["receipt"]["external_side_effects"] is False
    assert second["ok"] is False
    assert second["error"]["code"] == "adapter_closed"
    assert second["receipt"]["status"] == "rejected"
    assert second["receipt"]["elapsed_ms"] == 0
    assert second["receipt"]["external_side_effects"] is False
    assert delayed_index.calls == 1


def test_snapshot_loader_confines_the_graph_to_an_explicit_asset_root() -> None:
    from mas.skills.mcp_servers.skill_graph_adapter import (
        LOCAL_READONLY_CAPABILITY,
        SkillGraphToolConfigurationError,
        SkillGraphToolPolicy,
        load_skill_graph_tool_adapter,
    )

    with tempfile.TemporaryDirectory(prefix="p2s-p08b-loader-") as temp_dir:
        asset_root = Path(temp_dir) / "candidate"
        graph_path = asset_root / "assets" / "skill-graph-runtime.json"
        graph_path.parent.mkdir(parents=True)
        snapshot = _snapshot()
        graph_path.write_text(json.dumps(snapshot, ensure_ascii=False), encoding="utf-8")
        policy = SkillGraphToolPolicy(
            capability_status=LOCAL_READONLY_CAPABILITY,
            expected_graph_build_id=snapshot["graph_build_id"],
        )

        adapter = load_skill_graph_tool_adapter(
            asset_root=asset_root,
            graph_relative_path="assets/skill-graph-runtime.json",
            policy=policy,
        )
        try:
            assert adapter.graph_build_id == snapshot["graph_build_id"]
        finally:
            adapter.close()

        try:
            load_skill_graph_tool_adapter(
                asset_root=asset_root,
                graph_relative_path="../outside.json",
                policy=policy,
            )
        except SkillGraphToolConfigurationError as exc:
            assert "repository-relative" in str(exc)
        else:
            raise AssertionError("parent traversal must fail closed")
