#!/usr/bin/env python3
"""Verify the generated P0-6G static surface before packaging or activation."""

from __future__ import annotations

import argparse
import json
from pathlib import Path


EXPECTED_BUILD = {"skill_pages": 1373, "domains": 25, "edges": 15337}
CORE_FILES = (
    "index.html",
    "capabilities.html",
    "chat.html",
    "agents.html",
    "agent-report.html",
    "pricing.html",
    "settings.html",
    "privacy.html",
    "assets/capabilities.json",
    "assets/capability-gate.js",
    "assets/chat-page.js",
    "build-report.json",
)


def require(condition: bool, label: str, failures: list[str]) -> None:
    if not condition:
        failures.append(label)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--truth", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    root = args.root.resolve()
    failures: list[str] = []
    require(root.is_dir(), "static_root_missing", failures)
    if failures:
        raise SystemExit(failures[0])

    files = sorted(path for path in root.rglob("*") if path.is_file())
    symlinks = sorted(path.relative_to(root).as_posix() for path in root.rglob("*") if path.is_symlink())
    appledouble = sorted(path.relative_to(root).as_posix() for path in files if path.name.startswith("._"))
    credential_files = sorted(
        path.relative_to(root).as_posix()
        for path in files
        if path.suffix.lower() in {".pem", ".key", ".p12", ".pfx"}
    )
    missing = [name for name in CORE_FILES if not (root / name).is_file()]
    require(not symlinks, "symlink_not_allowed", failures)
    require(not appledouble, "appledouble_not_allowed", failures)
    require(not credential_files, "credential_file_not_allowed", failures)
    require(not missing, "required_file_missing", failures)

    build = json.loads((root / "build-report.json").read_text(encoding="utf-8"))
    observed_build = {key: build.get(key) for key in EXPECTED_BUILD}
    require(observed_build == EXPECTED_BUILD, "build_report_mismatch", failures)
    require(
        build.get("static_reference_contract")
        == {
            "playbook_targets": 37,
            "handbook_references": 1112,
            "solution_skill_references": 194,
        },
        "static_reference_contract_mismatch",
        failures,
    )

    truth = json.loads(args.truth.read_text(encoding="utf-8"))
    static_truth = json.loads((root / "assets/capabilities.json").read_text(encoding="utf-8"))
    require(static_truth == truth, "static_truth_drift", failures)
    require(static_truth.get("default_role") == "visitor", "default_role_not_visitor", failures)
    require(static_truth.get("capabilities", {}).get("chat_analysis", {}).get("status") == "unavailable", "chat_not_closed", failures)
    require(static_truth.get("capabilities", {}).get("agent_analysis", {}).get("status") == "unavailable", "agent_not_closed", failures)

    pages = {name: (root / name).read_text(encoding="utf-8") for name in CORE_FILES if name.endswith((".html", ".js"))}
    capabilities = pages["capabilities.html"]
    chat = pages["chat.html"]
    agents = pages["agents.html"]
    reports = pages["agent-report.html"]
    pricing = pages["pricing.html"]
    settings = pages["settings.html"]
    core_joined = "\n".join(pages.values())

    for required in ("能力与权限说明", "访客", "飞书登录用户", "企业试点用户", "assets/capability-gate.js"):
        require(required in capabilities, f"capabilities_missing:{required}", failures)
    require("fetch(" not in chat, "chat_has_network_send", failures)
    require("/api/chat" not in chat, "chat_has_api_route", failures)
    require("不会提交" in chat and chat.count(" disabled") >= 2, "chat_not_visibly_closed", failures)
    require("fetch(" not in agents, "agents_has_network_send", failures)
    require("runAgent(" not in agents, "agents_has_run_function", failures)
    require("/api/agent" not in agents, "agents_has_api_route", failures)
    require("pushToFeishu" not in agents, "agents_has_feishu_side_effect", failures)
    require(agents.count("modal-run-btn") == 26, "agent_count_mismatch", failures)
    require(agents.count("modal-run-btn' id=") == 26 and agents.count("modal-run-btn' id=") <= agents.count(" disabled"), "agent_buttons_not_closed", failures)
    require("/api/agent" not in reports, "report_has_agent_execution", failures)
    require("pushToFeishu" not in reports, "report_has_feishu_side_effect", failures)
    require("capability_unavailable" in reports, "report_missing_closed_state", failures)
    for required in ("当前没有自助付款", "公开体验", "企业诊断试点"):
        require(required in pricing, f"pricing_missing:{required}", failures)
    for forbidden in ("¥299/月", "¥2,980", "SLA 保障", "立即付款"):
        require(forbidden not in pricing, f"pricing_forbidden:{forbidden}", failures)
    require("仅企业试点可保存" in settings, "settings_missing_pilot_gate", failures)
    require("api.deepseek.com" not in core_joined, "direct_provider_reference", failures)

    receipt = {
        "status": "PASS" if not failures else "FAIL",
        "root": str(root),
        "file_count": len(files),
        "build_report": observed_build,
        "required_files": list(CORE_FILES),
        "missing_files": missing,
        "symlinks": symlinks,
        "appledouble": appledouble,
        "credential_files": credential_files,
        "agent_catalog_count": 26,
        "chat_network_send_absent": "fetch(" not in chat and "/api/chat" not in chat,
        "agent_network_send_absent": "fetch(" not in agents and "/api/agent" not in agents,
        "direct_provider_reference_absent": "api.deepseek.com" not in core_joined,
        "failures": failures,
    }
    args.output.write_text(json.dumps(receipt, ensure_ascii=False, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(receipt, ensure_ascii=False, sort_keys=True), flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
