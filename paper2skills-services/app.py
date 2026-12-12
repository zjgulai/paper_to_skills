"""
paper2skills 站点 API
- GET  /healthz                容器健康探针
- GET  /api/capabilities       角色化能力真值（前端 capability-gate 的唯一运行时依赖）
- POST /api/mas/run            触发 MAS 工作流（真值 unavailable 时失败关闭）
- GET  /api/mas/run/{run_id}   查询 MAS 工作流状态
- POST /api/mas/approve/{run_id} HITL 审批
- POST /api/mas/reject/{run_id}  HITL 拒绝
- GET  /api/mas/workflows      列出工作流与待审批项
"""
import os, json, threading, uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any
from fastapi import FastAPI, Request, BackgroundTasks
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel
from portal_identity import (
    IDENTITY_MODE as IDENTITY_MODE_PORTAL_ASSERTION,
    request_capability_role as request_portal_capability_role,
)
from portal_identity_v2 import (
    IDENTITY_MODE as IDENTITY_MODE_PORTAL_ASSERTION_V2,
    request_capability_role as request_portal_capability_role_v2,
)

app = FastAPI()

_DEFAULT_SITE_URL = os.environ.get("SITE_URL", "https://skill.sagegogo.com").rstrip("/")
_EXTRA_ORIGINS = [
    o.strip()
    for o in os.environ.get("P2S_CORS_ORIGINS", "").split(",")
    if o.strip()
]
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        _DEFAULT_SITE_URL,
        "https://skill.sagegogo.com",
        "http://localhost:8765",
        "http://127.0.0.1:8765",
        "http://127.0.0.1:8092",
        *_EXTRA_ORIGINS,
    ],
    allow_origin_regex=r"http://localhost:.*",
    allow_methods=["GET", "POST", "DELETE"],
    allow_headers=["Content-Type"],
)

CAPABILITY_TRUTH_PATH = Path(
    os.environ.get("P2S_CAPABILITY_TRUTH_PATH", str(Path(__file__).with_name("capabilities.json")))
)

IDENTITY_MODE_VISITOR_ONLY = "visitor_only"


def identity_mode() -> str:
    """Return a supported identity mode, defaulting to the fail-closed mode."""
    configured = os.environ.get("P2S_IDENTITY_MODE", IDENTITY_MODE_VISITOR_ONLY).strip().lower()
    if configured in {IDENTITY_MODE_PORTAL_ASSERTION, IDENTITY_MODE_PORTAL_ASSERTION_V2}:
        return configured
    return IDENTITY_MODE_VISITOR_ONLY


def request_capability_role(request: Request) -> dict:
    """Resolve only the minimum identity context needed for capability gating."""
    if identity_mode() == IDENTITY_MODE_PORTAL_ASSERTION_V2:
        return request_portal_capability_role_v2(request)
    if identity_mode() == IDENTITY_MODE_PORTAL_ASSERTION:
        return request_portal_capability_role(request)
    return {
        "role": "visitor",
        "authenticated": False,
        "identity_mode": identity_mode(),
    }


REQUIRED_TRUTH_KEYS = ("schema_version", "updated_at", "default_role", "roles", "capabilities")


def _load_capability_truth() -> dict[str, Any]:
    """Load the shared product capability truth; fail closed on invalid input."""
    try:
        data = json.loads(CAPABILITY_TRUTH_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError("capability_truth_unavailable") from exc
    if not isinstance(data, dict) or any(key not in data for key in REQUIRED_TRUTH_KEYS):
        raise RuntimeError("capability_truth_invalid")
    if not isinstance(data["roles"], dict) or not isinstance(data["capabilities"], dict):
        raise RuntimeError("capability_truth_invalid")
    # An empty catalog would silently mark every surface unavailable while still
    # answering 200, so it is treated as a broken truth source rather than a truth.
    if not data["capabilities"] or data["default_role"] not in data["roles"]:
        raise RuntimeError("capability_truth_incomplete")
    for capability_id, item in data["capabilities"].items():
        if not isinstance(item, dict):
            raise RuntimeError(f"capability_truth_invalid_entry:{capability_id}")
        if item.get("status") not in {"available", "pilot_only", "unavailable"}:
            raise RuntimeError(f"capability_truth_invalid_status:{capability_id}")
        if not isinstance(item.get("allowed_roles"), list):
            raise RuntimeError(f"capability_truth_invalid_roles:{capability_id}")
    return data


def _capability_unavailable_response(capability_id: str) -> JSONResponse:
    try:
        item = _load_capability_truth()["capabilities"][capability_id]
        reason = item.get("reason", "该能力当前不可用。")
    except (RuntimeError, KeyError):
        reason = "能力真值源不可用；请求已按失败关闭处理。"
    return JSONResponse(
        {
            "error": "capability_unavailable",
            "capability_id": capability_id,
            "status": "unavailable",
            "message": reason,
            "capabilities_url": "/agents.html",
        },
        status_code=503,
    )


def _runtime_capability_enabled(capability_id: str) -> bool:
    try:
        return _load_capability_truth()["capabilities"][capability_id]["status"] != "unavailable"
    except (RuntimeError, KeyError):
        return False


@app.get("/healthz")
async def healthz():
    """Lightweight container health probe (does not disclose secrets or bypass gates)."""
    return {"status": "ok", "service": "p2s-api", "identity_mode": identity_mode()}


@app.get("/api/capabilities")
async def capabilities(request: Request):
    """Return role-aware product truth without inferring unavailable delivery."""
    try:
        truth = _load_capability_truth()
    except RuntimeError:
        return JSONResponse(
            {
                "error": "capability_truth_unavailable",
                "message": "能力真值源不可用；所有非静态交互应按失败关闭处理。",
            },
            status_code=503,
        )
    identity = request_capability_role(request)
    role = identity["role"]
    resolved: dict[str, Any] = {}
    for capability_id, raw in truth["capabilities"].items():
        item = dict(raw)
        role_allowed = role in item.get("allowed_roles", [])
        action_enabled = item.get("status") != "unavailable" and role_allowed
        item.update(
            {
                "capability_id": capability_id,
                "role_allowed": role_allowed,
                "action_enabled": action_enabled,
                "effective_status": (
                    item["status"] if action_enabled else "unavailable"
                ),
            }
        )
        resolved[capability_id] = item
    return {
        "schema_version": truth["schema_version"],
        "updated_at": truth["updated_at"],
        "current_role": role,
        "current_role_label": truth["roles"][role]["label"],
        "authenticated": identity["authenticated"],
        "identity_mode": identity.get("identity_mode", identity_mode()),
        "identity_contract": {
            "visitor_only": "portal_visitor_fail_closed",
            "portal_assertion_v1": "portal_assertion_v1_local_candidate",
            "portal_assertion_v2": "portal_assertion_v2_isolated_candidate",
        }.get(identity.get("identity_mode", identity_mode()), "portal_visitor_fail_closed"),
        "roles": truth["roles"],
        "capabilities": resolved,
    }


# ── MAS 工作流 ───────────────────────────────────────────────────────────────

MAS_ROOT = os.environ.get("MAS_ROOT", "/opt/paper2skills/mas")
_mas_instance = None
_mas_lock = threading.Lock()
_mas_runs: dict = {}


def _get_mas():
    global _mas_instance
    if _mas_instance is not None:
        return _mas_instance
    with _mas_lock:
        if _mas_instance is not None:
            return _mas_instance
        import sys
        mas_parent = os.path.dirname(MAS_ROOT)
        if mas_parent not in sys.path:
            sys.path.insert(0, mas_parent)
        try:
            from mas.main import MAS
            _mas_instance = MAS()
        except Exception:
            _mas_instance = None
    return _mas_instance


def _run_mas_background(run_id: str, workflow_type: str, payload: dict, operator_id: str):
    _mas_runs[run_id]["status"] = "running"
    mas = _get_mas()
    if mas is None:
        _mas_runs[run_id].update({"status": "failed", "error": "MAS not available on this server"})
        return
    try:
        result = mas.trigger(
            workflow_type=workflow_type,
            payload=payload,
            operator_id=operator_id,
            workflow_id=run_id,
        )
        pending = result.get("pending_approval")
        if pending:
            _mas_runs[run_id].update({
                "status": "hitl_required",
                "result": result,
                "hitl_actions": ["approve", "reject"],
                "pending_approval": pending,
            })
        else:
            _mas_runs[run_id].update({"status": "completed", "result": result})
    except Exception as e:
        _mas_runs[run_id].update({"status": "failed", "error": str(e)})


class MASRunRequest(BaseModel):
    workflow_type: str
    payload: dict = {}
    operator_id: str = "anonymous"
    session_key: str = ""


@app.post("/api/mas/run")
async def mas_run(body: MASRunRequest, background: BackgroundTasks):
    if not _runtime_capability_enabled("mas_execution"):
        return _capability_unavailable_response("mas_execution")
    mas = _get_mas()
    if mas is None:
        return JSONResponse({"error": "MAS not available"}, status_code=503)
    if body.workflow_type not in mas.available_workflows():
        return JSONResponse(
            {"error": "unknown_workflow", "available": mas.available_workflows()},
            status_code=400,
        )
    run_id = f"wf-{body.workflow_type}-{uuid.uuid4().hex[:8]}"
    _mas_runs[run_id] = {
        "run_id": run_id,
        "status": "pending",
        "workflow_type": body.workflow_type,
        "operator_id": body.operator_id,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "result": None,
        "error": None,
    }
    background.add_task(
        _run_mas_background, run_id, body.workflow_type, body.payload, body.operator_id
    )
    return {"run_id": run_id, "status": "pending", "workflow_type": body.workflow_type}


@app.get("/api/mas/run/{run_id}")
async def mas_run_status(run_id: str):
    if not _runtime_capability_enabled("mas_execution"):
        return _capability_unavailable_response("mas_execution")
    if run_id not in _mas_runs:
        return JSONResponse({"error": "not_found", "run_id": run_id}, status_code=404)
    run = _mas_runs[run_id]
    out = {k: v for k, v in run.items() if k != "result"}
    if run["status"] in ("completed", "failed", "hitl_required"):
        out["result"] = run.get("result")
    return out


class MASApprovalRequest(BaseModel):
    note: str = ""


@app.post("/api/mas/approve/{run_id}")
async def mas_approve(run_id: str, body: MASApprovalRequest):
    if not _runtime_capability_enabled("mas_execution"):
        return _capability_unavailable_response("mas_execution")
    mas = _get_mas()
    if mas is None:
        return JSONResponse({"error": "MAS not available"}, status_code=503)
    if run_id not in _mas_runs:
        return JSONResponse({"error": "not_found"}, status_code=404)
    result = mas.resume(run_id, "approve", body.note)
    if result is None:
        return JSONResponse({"error": "resume_failed"}, status_code=400)
    _mas_runs[run_id].update({"status": "completed", "result": result})
    return {"run_id": run_id, "status": "completed"}


@app.post("/api/mas/reject/{run_id}")
async def mas_reject(run_id: str, body: MASApprovalRequest):
    if not _runtime_capability_enabled("mas_execution"):
        return _capability_unavailable_response("mas_execution")
    mas = _get_mas()
    if mas is None:
        return JSONResponse({"error": "MAS not available"}, status_code=503)
    if run_id not in _mas_runs:
        return JSONResponse({"error": "not_found"}, status_code=404)
    result = mas.resume(run_id, "reject", body.note)
    if result is None:
        return JSONResponse({"error": "resume_failed"}, status_code=400)
    _mas_runs[run_id].update({"status": "rejected", "result": result})
    return {"run_id": run_id, "status": "rejected"}


@app.get("/api/mas/workflows")
async def mas_workflows():
    if not _runtime_capability_enabled("mas_execution"):
        return _capability_unavailable_response("mas_execution")
    mas = _get_mas()
    if mas is None:
        return JSONResponse({"error": "MAS not available"}, status_code=503)
    return {
        "workflows": mas.available_workflows(),
        "runtime_modes": mas.runtime_modes,
        "pending_approvals": mas.list_pending_approvals(),
    }


if __name__ == "__main__":

    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8765)
