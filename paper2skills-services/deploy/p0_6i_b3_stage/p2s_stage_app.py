"""Expose the isolated worker PID only in the B3 stage process."""

import os

from app import app


@app.middleware("http")
async def stage_worker_evidence(request, call_next):
    response = await call_next(request)
    response.headers["X-P2S-Stage-Worker-Pid"] = str(os.getpid())
    response.headers["X-P2S-Evidence-Scope"] = "p0-6i-b3-stage-only"
    return response
