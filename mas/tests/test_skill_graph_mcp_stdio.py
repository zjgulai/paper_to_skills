"""Protocol and real-stdio contracts for the Skill Graph MCP server."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from paper2skills_common.skill_graph import SkillGraphIndex, build_runtime_graph_artifacts


ROOT = Path(__file__).resolve().parents[2]


def _snapshot() -> dict:
    snapshot, _audit = build_runtime_graph_artifacts(
        skills=[
            {
                "skill_id": "Skill-A",
                "title": "库存预测",
                "domain_key": "supply_chain",
                "domain_dir": "04-供应链",
                "path": "paper2skills-vault/04-供应链/Skill-A.md",
                "algorithm_summary": "只读检索样例。",
                "inputs": ["日销量"],
                "outputs": ["预测区间"],
                "papers": ["2601.00001"],
                "code_path": None,
            },
            {
                "skill_id": "Skill-B",
                "title": "安全库存",
                "domain_key": "supply_chain",
                "domain_dir": "04-供应链",
                "path": "paper2skills-vault/04-供应链/Skill-B.md",
                "algorithm_summary": "只读邻居样例。",
                "inputs": ["波动"],
                "outputs": ["安全库存"],
                "papers": [],
                "code_path": None,
            },
        ],
        edges=[
            {
                "source": "Skill-A",
                "target": "Skill-B",
                "type": "extension",
                "declared_by": "Skill-A",
            }
        ],
        generated_at="2026-08-21T12:00:00+08:00",
        provenance={"vcs_state": "unavailable"},
    )
    return snapshot


def _active_adapter():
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
            max_calls_per_session=20,
            timeout_ms=1_000,
        ),
    )


def _initialize(request_id: int = 1, protocol_version: str = "2025-11-25") -> dict:
    return {
        "jsonrpc": "2.0",
        "id": request_id,
        "method": "initialize",
        "params": {
            "protocolVersion": protocol_version,
            "capabilities": {},
            "clientInfo": {"name": "p0-8b-contract-client", "version": "1.0.0"},
        },
    }


def test_server_enforces_lifecycle_then_lists_exact_tools() -> None:
    from mas.skills.mcp_servers.skill_graph_mcp_stdio import (
        MCP_PROTOCOL_VERSION,
        SkillGraphMCPServer,
    )

    adapter = _active_adapter()
    server = SkillGraphMCPServer(adapter)
    try:
        premature = server.handle_message(
            {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": {}}
        )
        initialized = server.handle_message(_initialize(request_id=2))
        before_ready = server.handle_message(
            {"jsonrpc": "2.0", "id": 3, "method": "tools/list", "params": {}}
        )
        notification = server.handle_message(
            {"jsonrpc": "2.0", "method": "notifications/initialized"}
        )
        listed = server.handle_message(
            {"jsonrpc": "2.0", "id": 4, "method": "tools/list", "params": {}}
        )
    finally:
        adapter.close()

    assert premature is not None
    assert initialized is not None
    assert before_ready is not None
    assert listed is not None
    assert premature["error"]["data"]["code"] == "server_not_initialized"
    assert initialized["result"]["protocolVersion"] == MCP_PROTOCOL_VERSION
    assert initialized["result"]["capabilities"] == {"tools": {"listChanged": False}}
    assert adapter.graph_build_id in initialized["result"]["instructions"]
    assert before_ready["error"]["data"]["code"] == "client_not_ready"
    assert notification is None
    assert [tool["name"] for tool in listed["result"]["tools"]] == [
        "skill_graph_search",
        "skill_graph_neighbors",
        "skill_graph_path",
        "skill_graph_context",
    ]


def test_tools_list_accepts_standard_mcp_meta_params() -> None:
    from mas.skills.mcp_servers.skill_graph_mcp_stdio import SkillGraphMCPServer

    adapter = _active_adapter()
    server = SkillGraphMCPServer(adapter)
    try:
        server.handle_message(_initialize())
        server.handle_message({"jsonrpc": "2.0", "method": "notifications/initialized"})
        listed = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/list",
                "params": {"_meta": {"progressToken": "p0-8e-a"}},
            }
        )
    finally:
        adapter.close()

    assert listed is not None
    assert [tool["name"] for tool in listed["result"]["tools"]] == [
        "skill_graph_search",
        "skill_graph_neighbors",
        "skill_graph_path",
        "skill_graph_context",
    ]


def test_tool_call_returns_matching_text_and_structured_content() -> None:
    from mas.skills.mcp_servers.skill_graph_adapter import TOOL_CONTRACT_VERSION
    from mas.skills.mcp_servers.skill_graph_mcp_stdio import SkillGraphMCPServer

    adapter = _active_adapter()
    server = SkillGraphMCPServer(adapter)
    try:
        server.handle_message(_initialize())
        server.handle_message({"jsonrpc": "2.0", "method": "notifications/initialized"})
        response = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "skill_graph_search",
                    "arguments": {
                        "contract_version": TOOL_CONTRACT_VERSION,
                        "graph_build_id": adapter.graph_build_id,
                        "query": "库存",
                        "limit": 2,
                    },
                },
            }
        )
    finally:
        adapter.close()

    assert response is not None
    result = response["result"]
    assert result["isError"] is False
    assert json.loads(result["content"][0]["text"]) == result["structuredContent"]
    assert result["structuredContent"]["data"]["external_side_effects"] is False


def test_tool_validation_is_a_tool_error_but_unknown_tool_is_protocol_error() -> None:
    from mas.skills.mcp_servers.skill_graph_adapter import TOOL_CONTRACT_VERSION
    from mas.skills.mcp_servers.skill_graph_mcp_stdio import SkillGraphMCPServer

    adapter = _active_adapter()
    server = SkillGraphMCPServer(adapter)
    try:
        server.handle_message(_initialize())
        server.handle_message({"jsonrpc": "2.0", "method": "notifications/initialized"})
        invalid_arguments = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 2,
                "method": "tools/call",
                "params": {
                    "name": "skill_graph_search",
                    "arguments": {
                        "contract_version": TOOL_CONTRACT_VERSION,
                        "graph_build_id": adapter.graph_build_id,
                    },
                },
            }
        )
        unknown_tool = server.handle_message(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {"name": "not_a_tool", "arguments": {}},
            }
        )
    finally:
        adapter.close()

    assert invalid_arguments is not None
    assert unknown_tool is not None
    assert invalid_arguments["result"]["isError"] is True
    assert invalid_arguments["result"]["structuredContent"]["error"]["code"] == (
        "invalid_arguments"
    )
    assert unknown_tool["error"]["code"] == -32602
    assert unknown_tool["error"]["data"]["code"] == "unknown_tool"


def test_disabled_server_advertises_no_tool_capability() -> None:
    from mas.skills.mcp_servers.skill_graph_adapter import SkillGraphToolAdapter
    from mas.skills.mcp_servers.skill_graph_mcp_stdio import SkillGraphMCPServer

    adapter = SkillGraphToolAdapter()
    server = SkillGraphMCPServer(adapter)
    try:
        initialized = server.handle_message(_initialize())
        server.handle_message({"jsonrpc": "2.0", "method": "notifications/initialized"})
        listed = server.handle_message(
            {"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}}
        )
    finally:
        adapter.close()

    assert initialized is not None
    assert listed is not None
    assert initialized["result"]["capabilities"] == {}
    assert listed["result"]["tools"] == []


def test_line_parser_rejects_non_json_and_batches_without_tracebacks() -> None:
    from mas.skills.mcp_servers.skill_graph_mcp_stdio import SkillGraphMCPServer

    adapter = _active_adapter()
    server = SkillGraphMCPServer(adapter)
    try:
        parse_error = server.handle_line(b"not-json\n")
        invalid_request = server.handle_line(b"[]\n")
    finally:
        adapter.close()

    assert parse_error is not None
    assert invalid_request is not None
    assert parse_error["error"]["code"] == -32700
    assert invalid_request["error"]["code"] == -32600
    assert "traceback" not in json.dumps([parse_error, invalid_request]).lower()


def test_real_stdio_subprocess_completes_initialize_list_and_call(tmp_path: Path) -> None:
    from mas.skills.mcp_servers.skill_graph_adapter import TOOL_CONTRACT_VERSION

    snapshot = _snapshot()
    asset_root = tmp_path / "candidate"
    graph_path = asset_root / "assets" / "skill-graph-runtime.json"
    graph_path.parent.mkdir(parents=True)
    graph_path.write_text(json.dumps(snapshot, ensure_ascii=False), encoding="utf-8")

    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT)
    process = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "mas.skills.mcp_servers.skill_graph_mcp_stdio",
            "--capability-mode",
            "local_readonly",
            "--asset-root",
            str(asset_root),
            "--graph",
            "assets/skill-graph-runtime.json",
            "--expected-graph-build-id",
            snapshot["graph_build_id"],
            "--max-calls",
            "5",
            "--timeout-ms",
            "1000",
        ],
        cwd=ROOT,
        env=env,
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
    )

    def send(message: dict) -> None:
        assert process.stdin is not None
        process.stdin.write(json.dumps(message, ensure_ascii=False, separators=(",", ":")) + "\n")
        process.stdin.flush()

    def receive() -> dict:
        assert process.stdout is not None
        line = process.stdout.readline()
        assert line, "MCP subprocess closed stdout before returning a response"
        return json.loads(line)

    try:
        send(_initialize())
        initialized = receive()
        send({"jsonrpc": "2.0", "method": "notifications/initialized"})
        send({"jsonrpc": "2.0", "id": 2, "method": "tools/list", "params": {}})
        listed = receive()
        send(
            {
                "jsonrpc": "2.0",
                "id": 3,
                "method": "tools/call",
                "params": {
                    "name": "skill_graph_search",
                    "arguments": {
                        "contract_version": TOOL_CONTRACT_VERSION,
                        "graph_build_id": snapshot["graph_build_id"],
                        "query": "库存",
                    },
                },
            }
        )
        called = receive()
        assert process.stdin is not None
        process.stdin.close()
        return_code = process.wait(timeout=5)
        assert process.stdout is not None
        assert process.stderr is not None
        remaining_stdout = process.stdout.read()
        stderr = process.stderr.read()
    finally:
        if process.poll() is None:
            process.terminate()
            process.wait(timeout=5)

    assert initialized["result"]["protocolVersion"] == "2025-11-25"
    assert len(listed["result"]["tools"]) == 4
    assert called["result"]["isError"] is False
    assert return_code == 0
    assert remaining_stdout == ""
    assert stderr == ""
