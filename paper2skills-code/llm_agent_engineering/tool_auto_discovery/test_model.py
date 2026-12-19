"""工具自动发现模板测试。"""
from .model import (
    AutoDiscoveryRegistry,
    MCPSchemaReader,
    OpenAPIParser,
    ToolDefinition,
    ToolSimilarityChecker,
    ToolStatus,
)


def _tool(name: str, description: str) -> ToolDefinition:
    return ToolDefinition(name=name, description=description)


def test_openapi_parser_extracts_operations_and_parameters():
    schema = {
        "paths": {
            "/items": {
                "get": {
                    "operationId": "list_items",
                    "summary": "List all items",
                    "parameters": [
                        {"name": "limit", "required": True, "schema": {"type": "integer", "default": 10}},
                    ],
                },
                "x-ignored": {"summary": "Not an HTTP method"},
            },
            "/empty": {"post": {"description": ""}},
        }
    }
    tools = OpenAPIParser().parse(schema, source="supplier")
    assert len(tools) == 1
    tool = tools[0]
    assert (tool.name, tool.method, tool.endpoint, tool.source) == ("list_items", "GET", "/items", "supplier")
    assert [(p.name, p.param_type, p.required, p.default) for p in tool.parameters] == [
        ("limit", "integer", True, 10)
    ]


def test_openapi_parser_empty_schema():
    assert OpenAPIParser().parse({}) == []


def test_mcp_reader_skips_incomplete_tools():
    response = {
        "tools": [
            {"name": "good", "description": "Get inventory", "inputSchema": {
                "properties": {"sku": {"type": "string"}}, "required": ["sku"]}},
            {"name": "no_description", "description": ""},
            {"description": "no name"},
        ]
    }
    tools = MCPSchemaReader().parse(response, source="mcp-server")
    assert len(tools) == 1
    assert tools[0].source == "mcp-server"
    assert [(p.name, p.required) for p in tools[0].parameters] == [("sku", True)]


def test_similarity_checker_and_registry_dedup():
    checker = ToolSimilarityChecker(threshold=0.85)
    duplicate, name = checker.is_duplicate(
        _tool("new", "Get price for SKU"), [_tool("old", "Get price for SKU")]
    )
    assert (duplicate, name) == (True, "old")
    assert checker.is_duplicate(_tool("new", "Get price"), []) == (False, "")
    assert checker.is_duplicate(_tool("empty", ""), [_tool("other", "")]) == (True, "other")

    registry = AutoDiscoveryRegistry(similarity_threshold=0.85)
    assert registry.register(_tool("a", "Get price for SKU"))[0] is True
    ok, reason = registry.register(_tool("b", "Get price for SKU"))
    assert (ok, reason) == (False, "similar_to:a")
    assert registry.register(_tool("a", "Totally different operation"))[1] == "duplicate_name:a"


def test_report_result_and_health_check():
    registry = AutoDiscoveryRegistry()
    registry.register(_tool("tool", "query inventory"))
    for _ in range(3):
        registry.report_result("tool", success=False, latency_ms=1000.0)
    tool = registry.get_tool("tool")
    assert tool.status == ToolStatus.PAUSED
    assert tool.consecutive_failures == 3
    assert registry.get_active_tools() == []

    registry.health_check("tool", ping_success=True)
    assert tool.status == ToolStatus.ACTIVE
    assert tool.consecutive_failures == 0

    registry.report_result("tool", success=True, latency_ms=200.0)
    # success_rate 按累计调用次数计算（3 次失败 + 1 次成功）。
    assert tool.success_rate == 0.25
    # 延迟按每次上报做 EMA，4 次上报后必然落在 200 与 1000 之间。
    assert 200.0 < tool.latency_ms < 1000.0
    # 边界：未注册工具上报不改变状态。
    registry.report_result("missing", success=True, latency_ms=1.0)
    assert registry.get_tool("missing") is None
