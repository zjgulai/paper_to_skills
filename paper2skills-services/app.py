"""
paper2skills 能力与诊断服务
- GET  /api/capabilities     角色化能力真值
- POST /api/feishu-callback  当前失败关闭；待签名与副作用审计
- POST /api/feishu-event     当前失败关闭；待事件验签与租户绑定
- POST /api/daily-inspect    cron 触发每日巡检
- POST /api/diagnosis        证据绑定的业务诊断契约（缺数/冲突/失败时降级）
- POST /api/diagnosis/{id}/confirm 记录人工边界确认（不等于结论审批）
- POST /api/reports          保存 Agent 运行报告
- GET  /api/reports          查询 Agent 运行报告（按 session_key）
- DELETE /api/reports/{id}   删除单条报告
- GET  /api/v1/skills/search 搜索 Skill（REST API，需 API Key）
- GET  /api/v1/skills/{id}   获取 Skill 详情
- POST /api/mas/run          触发 MAS 工作流
- GET  /api/mas/run/{run_id} 查询 MAS 工作流状态
- POST /api/mas/approve/{run_id} HITL 审批
- POST /api/mas/reject/{run_id}  HITL 拒绝
"""
import os, json, requests, time, secrets
import sqlite3, uuid, re, asyncio, threading
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Literal
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError
from fastapi import FastAPI, Request, BackgroundTasks, Query, Header
from fastapi.responses import JSONResponse
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel, Field, field_validator, model_validator
from feishu_oauth import auth_callback as _auth_callback
from feishu_oauth import auth_login as _auth_login
from feishu_oauth import auth_logout as _auth_logout
from feishu_oauth import auth_me as _auth_me
from feishu_oauth import delete_current_user as _delete_current_user
from feishu_oauth import identity_mode as _identity_mode
from feishu_oauth import request_capability_role as _request_capability_role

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

DB_PATH = os.environ.get("P2S_DB_PATH", "/opt/paper2skills/service/reports.db")
REPORT_RETENTION_DAYS = int(os.environ.get("P2S_REPORT_RETENTION_DAYS", "30"))
DIAGNOSIS_RETENTION_DAYS = int(os.environ.get("P2S_DIAGNOSIS_RETENTION_DAYS", "30"))
RETENTION_MUTATION_ENABLED = os.environ.get(
    "P2S_RETENTION_MUTATION_ENABLED", "0"
).strip().lower() in {"1", "true", "yes"}
CAPABILITY_TRUTH_PATH = Path(
    os.environ.get("P2S_CAPABILITY_TRUTH_PATH", str(Path(__file__).with_name("capabilities.json")))
)


def _load_capability_truth() -> dict[str, Any]:
    """Load the shared product capability truth; fail closed on invalid input."""
    try:
        data = json.loads(CAPABILITY_TRUTH_PATH.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise RuntimeError("capability_truth_unavailable") from exc
    if not isinstance(data.get("roles"), dict) or not isinstance(data.get("capabilities"), dict):
        raise RuntimeError("capability_truth_invalid")
    for capability_id, item in data["capabilities"].items():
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
            "capabilities_url": "/capabilities.html",
        },
        status_code=503,
    )


def _runtime_capability_enabled(capability_id: str) -> bool:
    try:
        return _load_capability_truth()["capabilities"][capability_id]["status"] != "unavailable"
    except (RuntimeError, KeyError):
        return False


def _init_db():
    Path(DB_PATH).parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS agent_reports (
                id TEXT PRIMARY KEY,
                session_key TEXT NOT NULL,
                agent_id TEXT NOT NULL,
                agent_name TEXT NOT NULL,
                inputs TEXT NOT NULL,
                result TEXT NOT NULL,
                created_at TEXT NOT NULL,
                metadata TEXT
            )
        """)
        conn.execute("""
            CREATE INDEX IF NOT EXISTS idx_session
            ON agent_reports(session_key, created_at DESC)
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS users (
                feishu_id TEXT PRIMARY KEY,
                name TEXT,
                org TEXT,
                tier TEXT DEFAULT 'free',
                created_at TEXT,
                last_seen TEXT,
                usage_count INTEGER DEFAULT 0
            )
        """)
        conn.execute("""
            CREATE TABLE IF NOT EXISTS diagnosis_runs (
                diagnosis_id TEXT PRIMARY KEY,
                status TEXT NOT NULL,
                contract_version TEXT NOT NULL,
                created_at TEXT NOT NULL,
                boundary_confirmed_at TEXT,
                reviewer_role TEXT
            )
        """)
        conn.commit()


def _purge_expired_records() -> dict[str, int]:
    """Apply server-side retention without reading or logging record content."""
    if not RETENTION_MUTATION_ENABLED:
        return {"reports": 0, "diagnoses": 0, "usage": 0}
    now = datetime.now(timezone.utc)
    report_cutoff = (now - timedelta(days=max(1, REPORT_RETENTION_DAYS))).isoformat()
    diagnosis_cutoff = (now - timedelta(days=max(1, DIAGNOSIS_RETENTION_DAYS))).isoformat()
    with sqlite3.connect(DB_PATH) as conn:
        reports = conn.execute(
            "DELETE FROM agent_reports WHERE created_at < ?",
            (report_cutoff,),
        ).rowcount
        diagnoses = conn.execute(
            "DELETE FROM diagnosis_runs WHERE created_at < ?",
            (diagnosis_cutoff,),
        ).rowcount
        # Usage is month-scoped; only the current month is needed for enforcement.
        usage = conn.execute(
            "DELETE FROM session_usage WHERE month < ?",
            (now.strftime("%Y-%m"),),
        ).rowcount if conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='session_usage'"
        ).fetchone() else 0
        conn.commit()
    return {"reports": reports, "diagnoses": diagnoses, "usage": usage}


_init_db()
_purge_expired_records()

DEEPSEEK_API_KEY = os.environ.get("DEEPSEEK_API_KEY", "")
FEISHU_WEBHOOK   = os.environ.get("FEISHU_WEBHOOK_URL", "")
DS_URL           = "https://api.deepseek.com/chat/completions"

AGENT_PROMPTS = {
    "agent-supply-sentinel":   "你是供应链分析专家。根据数据给出风险评级、DOS分析、断货概率、补货建议、紧急行动。每项用【】标题，禁止模糊表达。",
    "agent-pricing-advisor":   "你是定价顾问。给出定价诊断、竞争价格带、最优定价区间、执行路径、ROI影响。每项用【】标题。",
    "agent-pnl-analyzer":      "你是P&L分析师。拆解利润瀑布、亏损根因TOP3、行业对标、提利优先级。每项用【】标题。",
    "agent-ad-attribution":    "你是广告归因分析师。给出健康评分、ROAS拆解、预算浪费、优化行动、重分配方案。每项用【】标题。",
    "agent-competitor-radar":  "你是竞品情报分析师。给出竞争格局、定价策略、差评规律、市场空白、切入建议。每项用【】标题。",
    "agent-listing-doctor":    "你是Listing优化专家。给出评分、Title诊断+重写、Bullet诊断、关键词缺口、预期效果。每项用【】标题。",
    "agent-voc-decoder":       "你是VOC分析师。给出情感分布、痛点TOP5、用户期待、竞品信号、迭代建议。每项用【】标题。",
    "agent-cs-triage":         "你是客服分诊专家。给出工单分类、高风险识别、根因TOP3、回复模板、预防建议。每项用【】标题。",
    "agent-account-guardian":  "你是账号风险专家。给出健康评分、违规风险点、封号概率、48h行动、长期方案。每项用【】标题。",
    "agent-brand-guardian":    "你是品牌合规专家。给出评分、违禁词清单、风险等级、合规改写、上架可行性。每项用【】标题。",
    "agent-product-radar":     "你是选品分析师。给出机会评分/GO-NOGO、市场规模、竞争强度、利润空间、首批建议。每项用【】标题。",
    "agent-festival-replenishment": "你是大促补货专家。给出需求预测、安全库存、资金评估、物流时间线、清仓预案。每项用【】标题。",
}


# ── Evidence-bound diagnosis contract ───────────────────────────────────────

DIAGNOSIS_CONTRACT_VERSION = "2026-08-13.v1"
DIAGNOSIS_CALCULATION_VERSION = "diagnosis-contract-v1"


class DiagnosisTimeWindow(BaseModel):
    start_at: datetime | None = None
    end_at: datetime | None = None
    timezone: str = Field(default="Asia/Shanghai", min_length=1, max_length=64)

    @field_validator("timezone")
    @classmethod
    def validate_timezone(cls, value: str) -> str:
        try:
            ZoneInfo(value)
        except (ZoneInfoNotFoundError, ValueError):
            raise ValueError("timezone must be a valid IANA timezone") from None
        return value

    @model_validator(mode="after")
    def require_unique_naive_wall_times(self) -> "DiagnosisTimeWindow":
        zone = ZoneInfo(self.timezone)
        for field_name in ("start_at", "end_at"):
            value = getattr(self, field_name)
            if value is None or value.tzinfo is not None:
                continue
            utc_candidates: set[datetime] = set()
            for fold in (0, 1):
                candidate = value.replace(tzinfo=zone, fold=fold)
                utc_candidate = candidate.astimezone(timezone.utc)
                round_trip = utc_candidate.astimezone(zone).replace(tzinfo=None)
                if round_trip == value:
                    utc_candidates.add(utc_candidate)
            if len(utc_candidates) != 1:
                raise ValueError(
                    f"{field_name} is ambiguous or nonexistent in timezone; provide an explicit UTC offset"
                )
        return self


class DiagnosisMetric(BaseModel):
    metric_id: str = Field(min_length=1, max_length=80)
    name: str = Field(min_length=1, max_length=120)
    value: Any = None
    unit: str = Field(default="", max_length=32)
    source_ids: list[str] = Field(default_factory=list)


class DiagnosisSkuScope(BaseModel):
    mode: Literal["not_provided", "all", "list", "category"] = "not_provided"
    sku_ids: list[str] = Field(default_factory=list)
    category: str = Field(default="", max_length=120)


class DiagnosisDataAuthorization(BaseModel):
    mode: Literal["preview", "local_only", "enterprise_connected"] = "preview"
    source_ids: list[str] = Field(default_factory=list)
    consent_confirmed: bool = False
    retention_days: int = Field(default=0, ge=0, le=3650)


class DiagnosisSource(BaseModel):
    source_id: str = Field(min_length=1, max_length=120)
    source_type: Literal[
        "user_input",
        "business_data",
        "platform_export",
        "official_api",
        "external_public",
    ]
    title: str = Field(min_length=1, max_length=240)
    collected_at: datetime
    calculation_version: str = Field(default="raw-v1", min_length=1, max_length=120)
    applicable_boundary: str = Field(min_length=1, max_length=500)
    claim_key: str = Field(default="", max_length=120)
    claim_value: Any = None


class DiagnosisRequest(BaseModel):
    problem: str = Field(min_length=18, max_length=2000)
    time_window: DiagnosisTimeWindow = Field(default_factory=DiagnosisTimeWindow)
    platforms: list[Literal["amazon", "tiktok", "dtc", "other"]] = Field(
        min_length=1,
        max_length=8,
    )
    metrics: list[DiagnosisMetric] = Field(default_factory=list, max_length=100)
    sku_scope: DiagnosisSkuScope = Field(default_factory=DiagnosisSkuScope)
    currency: str | None = Field(default=None, min_length=3, max_length=3)
    data_authorization: DiagnosisDataAuthorization = Field(
        default_factory=DiagnosisDataAuthorization
    )
    sources: list[DiagnosisSource] = Field(default_factory=list, max_length=200)
    analysis_mode: Literal["preview", "enterprise"] = "preview"


class EvidenceBoundStatement(BaseModel):
    statement_id: str
    statement_type: Literal["fact", "external_evidence", "model_inference"]
    statement: str
    source_ids: list[str]
    collected_at: datetime
    calculation_version: str
    applicable_boundary: str
    confidence: Literal["confirmed", "provisional", "unconfirmed"]


class MissingDataItem(BaseModel):
    field: str
    reason: str
    required_action: str
    blocks: list[str] = Field(default_factory=list)


class DiagnosisConfidenceBasis(BaseModel):
    level: Literal["unconfirmed", "low", "medium", "high"]
    rationale: str
    supporting_source_ids: list[str] = Field(default_factory=list)
    calculation_version: str


class DiagnosisHumanReview(BaseModel):
    required: bool = True
    status: Literal["not_started", "boundary_confirmed", "approved", "rejected"] = "not_started"
    reviewer_role: str | None = None
    reviewed_at: datetime | None = None


class DiagnosisResponse(BaseModel):
    contract_version: str
    diagnosis_id: str
    generated_at: datetime
    status: Literal["needs_data", "review_required", "unable_to_confirm", "confirmed"]
    summary: str
    sources: list[DiagnosisSource]
    facts: list[EvidenceBoundStatement]
    external_evidence: list[EvidenceBoundStatement]
    model_inferences: list[EvidenceBoundStatement]
    missing_data: list[MissingDataItem]
    confidence_basis: DiagnosisConfidenceBasis
    human_review: DiagnosisHumanReview
    applicable_boundaries: list[str]
    next_actions: list[str]
    degradation_reasons: list[str] = Field(default_factory=list)


class DiagnosisConfirmationRequest(BaseModel):
    boundary_accepted: bool
    reviewer_role: Literal[
        "anonymous_preview",
        "business_owner",
        "analyst",
        "legal",
        "security",
    ] = "anonymous_preview"


def _source_conflicts(sources: list[DiagnosisSource]) -> list[str]:
    """Return claim keys with contradictory non-empty values."""
    values: dict[str, set[str]] = {}
    for source in sources:
        if not source.claim_key or source.claim_value is None:
            continue
        normalized = json.dumps(source.claim_value, ensure_ascii=False, sort_keys=True)
        values.setdefault(source.claim_key, set()).add(normalized)
    return sorted(key for key, claim_values in values.items() if len(claim_values) > 1)


def _utc_sort_key(value: datetime, assumed_timezone: str = "UTC") -> datetime:
    if value.tzinfo is None:
        value = value.replace(tzinfo=ZoneInfo(assumed_timezone))
    return value.astimezone(timezone.utc)


def _build_diagnosis_response(
    body: DiagnosisRequest,
    *,
    forced_degradation: str | None = None,
) -> DiagnosisResponse:
    """Build a conservative response: facts are bound; root cause stays unconfirmed."""
    generated_at = datetime.now(timezone.utc)
    diagnosis_id = f"diag-{uuid.uuid4().hex}"
    synthetic_sources = [
        DiagnosisSource(
            source_id="request:problem",
            source_type="user_input",
            title="用户提交的业务问题",
            collected_at=generated_at,
            calculation_version="request-capture-v1",
            applicable_boundary="仅代表用户陈述，尚未被平台数据或外部证据独立验证。",
        ),
        DiagnosisSource(
            source_id="request:platforms",
            source_type="user_input",
            title="用户选择的平台范围",
            collected_at=generated_at,
            calculation_version="request-capture-v1",
            applicable_boundary="仅用于限定诊断范围，不证明平台上的实际业务表现。",
        ),
    ]
    submitted_source_ids = [source.source_id for source in body.sources]
    duplicate_source_ids = sorted({
        source_id
        for source_id in submitted_source_ids
        if submitted_source_ids.count(source_id) > 1
    })
    reserved_source_ids = sorted(
        {"request:problem", "request:platforms"}.intersection(submitted_source_ids)
    )
    sources = synthetic_sources + body.sources
    source_ids = {source.source_id for source in sources}

    facts = [
        EvidenceBoundStatement(
            statement_id="fact-request-problem",
            statement_type="fact",
            statement=f"用户报告的业务问题：{body.problem}",
            source_ids=["request:problem"],
            collected_at=generated_at,
            calculation_version="request-capture-v1",
            applicable_boundary="这是待核验的用户陈述，不是已确认的业务根因。",
            confidence="provisional",
        ),
        EvidenceBoundStatement(
            statement_id="fact-request-platforms",
            statement_type="fact",
            statement="诊断范围包含：" + "、".join(body.platforms),
            source_ids=["request:platforms"],
            collected_at=generated_at,
            calculation_version="request-capture-v1",
            applicable_boundary="仅适用于本次选择的平台，不外推到其他站点或渠道。",
            confidence="provisional",
        ),
    ]

    missing_data: list[MissingDataItem] = []
    if body.time_window.start_at is None or body.time_window.end_at is None:
        missing_data.append(MissingDataItem(
            field="time_window",
            reason="缺少完整的开始与结束时间。",
            required_action="提供指标对应的开始时间、结束时间和时区。",
            blocks=["趋势判断", "同期或环比比较"],
        ))
    elif _utc_sort_key(
        body.time_window.start_at,
        body.time_window.timezone,
    ) >= _utc_sort_key(
        body.time_window.end_at,
        body.time_window.timezone,
    ):
        missing_data.append(MissingDataItem(
            field="time_window",
            reason="开始时间必须早于结束时间。",
            required_action="修正时间窗后重新提交。",
            blocks=["全部时序结论"],
        ))

    if not body.metrics:
        missing_data.append(MissingDataItem(
            field="metrics",
            reason="没有提供可复核的指标值。",
            required_action="至少提供一个指标、单位和对应来源 ID。",
            blocks=["变化幅度", "根因优先级", "影响量化"],
        ))
    else:
        for metric in body.metrics:
            unresolved = [item for item in metric.source_ids if item not in source_ids]
            if metric.value is None or not metric.source_ids or unresolved:
                reason = "指标缺少数值或来源 ID。"
                if unresolved:
                    reason = "指标引用了未登记的来源 ID：" + "、".join(unresolved)
                missing_data.append(MissingDataItem(
                    field=f"metrics.{metric.metric_id}",
                    reason=reason,
                    required_action="补齐指标值，并登记可追溯的数据来源。",
                    blocks=[f"{metric.name}相关结论"],
                ))
                continue
            facts.append(EvidenceBoundStatement(
                statement_id=f"fact-metric-{metric.metric_id}",
                statement_type="fact",
                statement=f"已提交指标 {metric.name}：{metric.value}{metric.unit}",
                source_ids=metric.source_ids,
                collected_at=max(
                    (
                        source.collected_at
                        for source in sources
                        if source.source_id in metric.source_ids
                    ),
                    key=_utc_sort_key,
                ),
                calculation_version=DIAGNOSIS_CALCULATION_VERSION,
                applicable_boundary="仅在所提交时间窗、SKU 范围和来源口径内成立。",
                confidence="provisional",
            ))

    if body.sku_scope.mode == "not_provided":
        missing_data.append(MissingDataItem(
            field="sku_scope",
            reason="未定义分析覆盖的 SKU 或类目范围。",
            required_action="选择全部 SKU、SKU 清单或明确类目。",
            blocks=["结论适用范围", "行动对象"],
        ))
    elif body.sku_scope.mode == "list" and not body.sku_scope.sku_ids:
        missing_data.append(MissingDataItem(
            field="sku_scope.sku_ids",
            reason="SKU 清单模式下未提供 SKU ID。",
            required_action="提供至少一个 SKU ID。",
            blocks=["SKU 级诊断"],
        ))
    elif body.sku_scope.mode == "category" and not body.sku_scope.category:
        missing_data.append(MissingDataItem(
            field="sku_scope.category",
            reason="类目模式下未提供类目名称。",
            required_action="提供明确类目名称。",
            blocks=["类目级诊断"],
        ))

    currency = (body.currency or "").upper()
    if not re.fullmatch(r"[A-Z]{3}", currency):
        missing_data.append(MissingDataItem(
            field="currency",
            reason="未提供三位 ISO 币种代码。",
            required_action="提供例如 USD、CNY 或 EUR 的币种代码。",
            blocks=["金额比较", "ROI 与成本计算"],
        ))

    authorized_source_ids = set(body.data_authorization.source_ids)
    unknown_authorized = sorted(authorized_source_ids - source_ids)
    if body.analysis_mode == "enterprise" and not body.data_authorization.consent_confirmed:
        missing_data.append(MissingDataItem(
            field="data_authorization.consent_confirmed",
            reason="企业数据分析尚未确认授权。",
            required_action="由有权限的业务负责人确认数据范围和保留周期。",
            blocks=["企业数据读取", "正式诊断"],
        ))
    if unknown_authorized:
        missing_data.append(MissingDataItem(
            field="data_authorization.source_ids",
            reason="授权范围引用了未登记的来源 ID：" + "、".join(unknown_authorized),
            required_action="登记来源后重新确认授权范围。",
            blocks=["对应来源的数据处理"],
        ))

    conflicts = _source_conflicts(body.sources)
    degradation_reasons: list[str] = []
    if duplicate_source_ids or reserved_source_ids:
        degradation_reasons.append("source_registry_conflict")
        conflicting_ids = sorted(set(duplicate_source_ids + reserved_source_ids))
        missing_data.append(MissingDataItem(
            field="sources.source_id",
            reason="来源 ID 重复或占用了系统保留 ID：" + "、".join(conflicting_ids),
            required_action="为每个来源分配唯一且非 request: 前缀的来源 ID。",
            blocks=["来源追溯", "全部依赖冲突来源的结论"],
        ))
    if conflicts:
        degradation_reasons.append("source_conflict")
        missing_data.append(MissingDataItem(
            field="sources",
            reason="来源对同一事实给出冲突值：" + "、".join(conflicts),
            required_action="由人工复核来源口径、采集时间和优先级。",
            blocks=["冲突事实相关的全部结论"],
        ))
    if forced_degradation:
        degradation_reasons.append(forced_degradation)

    external_evidence = [
        EvidenceBoundStatement(
            statement_id=f"evidence-{source.source_id}",
            statement_type="external_evidence",
            statement=f"已登记外部证据：{source.title}",
            source_ids=[source.source_id],
            collected_at=source.collected_at,
            calculation_version=source.calculation_version,
            applicable_boundary=source.applicable_boundary,
            confidence="provisional",
        )
        for source in body.sources
        if source.source_type == "external_public"
    ]

    bound_ids = sorted({item for fact in facts for item in fact.source_ids})
    if degradation_reasons:
        status = "unable_to_confirm"
        summary = "本次诊断无法确认，未生成确定性业务结论。"
    elif missing_data:
        status = "needs_data"
        summary = "已建立证据计划，但当前数据不足，无法确认业务根因。"
    else:
        status = "review_required"
        summary = "输入与来源已完成结构化登记，结论仍需模型分析和人工复核。"

    inference = EvidenceBoundStatement(
        statement_id="inference-root-cause-status",
        statement_type="model_inference",
        statement=summary,
        source_ids=bound_ids or ["request:problem"],
        collected_at=generated_at,
        calculation_version=DIAGNOSIS_CALCULATION_VERSION,
        applicable_boundary="不构成自动决策，不允许据此自动调价、改预算、补货或发布内容。",
        confidence="unconfirmed",
    )

    next_actions = [item.required_action for item in missing_data[:4]]
    if not next_actions:
        next_actions = [
            "运行受控模型分析并保存模型版本。",
            "由业务负责人复核证据与结论边界。",
        ]

    return DiagnosisResponse(
        contract_version=DIAGNOSIS_CONTRACT_VERSION,
        diagnosis_id=diagnosis_id,
        generated_at=generated_at,
        status=status,
        summary=summary,
        sources=sources,
        facts=facts,
        external_evidence=external_evidence,
        model_inferences=[inference],
        missing_data=missing_data,
        confidence_basis=DiagnosisConfidenceBasis(
            level="unconfirmed" if status != "review_required" else "low",
            rationale=(
                "存在来源冲突或分析服务失败，不能形成置信结论。"
                if degradation_reasons
                else "当前仅登记了输入与来源；缺失项和人工复核状态共同限制结论强度。"
            ),
            supporting_source_ids=bound_ids,
            calculation_version=DIAGNOSIS_CALCULATION_VERSION,
        ),
        human_review=DiagnosisHumanReview(),
        applicable_boundaries=[
            "仅适用于提交的平台、时间窗、SKU 范围、币种和已授权来源。",
            "未完成来源核验和人工复核前，不得作为自动执行指令。",
            "预览模式不读取企业系统数据，也不向飞书自动推送。",
        ],
        next_actions=next_actions,
        degradation_reasons=degradation_reasons,
    )


def execute_diagnosis(body: DiagnosisRequest) -> DiagnosisResponse:
    """Stable seam for a future model/analytics engine and failure injection tests."""
    return _build_diagnosis_response(body)


def _unauthorized_diagnosis_sources(body: DiagnosisRequest) -> list[str]:
    protected_source_ids = {
        source.source_id
        for source in body.sources
        if source.source_type in {
            "business_data",
            "platform_export",
            "official_api",
        }
    }
    authorized_source_ids = set(body.data_authorization.source_ids)
    if not protected_source_ids:
        return []
    if not body.data_authorization.consent_confirmed:
        return sorted(protected_source_ids)
    return sorted(protected_source_ids - authorized_source_ids)


def _record_diagnosis_run(result: DiagnosisResponse) -> None:
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            """
            INSERT INTO diagnosis_runs(
                diagnosis_id, status, contract_version, created_at,
                boundary_confirmed_at, reviewer_role
            ) VALUES(?,?,?,?,NULL,NULL)
            """,
            (
                result.diagnosis_id,
                result.status,
                result.contract_version,
                result.generated_at.isoformat(),
            ),
        )
        conn.commit()


@app.get("/healthz")
async def healthz():
    """Lightweight container health probe (does not disclose secrets or bypass gates)."""
    return {"status": "ok", "service": "p2s-api", "identity_mode": _identity_mode()}


@app.post("/api/diagnosis", response_model=DiagnosisResponse)
async def create_diagnosis(body: DiagnosisRequest):
    unauthorized_source_ids = _unauthorized_diagnosis_sources(body)
    if unauthorized_source_ids:
        return JSONResponse(
            {
                "error": "data_authorization_required",
                "message": "检测到未获明确授权的企业或平台数据，未执行诊断。",
                "source_ids": unauthorized_source_ids,
                "required_action": "确认数据来源范围、处理方式和保留周期后重新提交。",
            },
            status_code=403,
        )
    try:
        result = execute_diagnosis(body)
    except (requests.exceptions.Timeout, TimeoutError):
        result = _build_diagnosis_response(body, forced_degradation="analysis_timeout")
    except Exception:
        # Do not expose upstream/model error details or synthesize a replacement answer.
        result = _build_diagnosis_response(body, forced_degradation="model_failure")
    _record_diagnosis_run(result)
    return result


@app.post("/api/diagnosis/{diagnosis_id}/confirm")
async def confirm_diagnosis_boundary(
    diagnosis_id: str,
    body: DiagnosisConfirmationRequest,
):
    if not body.boundary_accepted:
        return JSONResponse(
            {
                "error": "boundary_not_accepted",
                "message": "只有明确接受诊断边界后才能记录确认。",
            },
            status_code=400,
        )
    reviewed_at = datetime.now(timezone.utc)
    with sqlite3.connect(DB_PATH) as conn:
        cursor = conn.execute(
            """
            UPDATE diagnosis_runs
            SET boundary_confirmed_at=?, reviewer_role=?
            WHERE diagnosis_id=?
            """,
            (reviewed_at.isoformat(), body.reviewer_role, diagnosis_id),
        )
        conn.commit()
    if cursor.rowcount == 0:
        return JSONResponse(
            {"error": "diagnosis_not_found", "diagnosis_id": diagnosis_id},
            status_code=404,
        )
    return {
        "diagnosis_id": diagnosis_id,
        "human_review": DiagnosisHumanReview(
            status="boundary_confirmed",
            reviewer_role=body.reviewer_role,
            reviewed_at=reviewed_at,
        ),
        "message": "诊断边界已记录；这不等同于结论获批或自动执行授权。",
    }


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
    identity = _request_capability_role(request)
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
        "identity_mode": identity.get("identity_mode", _identity_mode()),
        "identity_contract": {
            "visitor_only": "portal_visitor_fail_closed",
            "feishu_oauth": "feishu_oauth_explicit",
            "portal_assertion_v1": "portal_assertion_v1_local_candidate",
            "portal_assertion_v2": "portal_assertion_v2_isolated_candidate",
        }.get(identity.get("identity_mode", _identity_mode()), "portal_visitor_fail_closed"),
        "roles": truth["roles"],
        "capabilities": resolved,
    }


@app.post("/api/chat")
async def unavailable_chat():
    return _capability_unavailable_response("chat_analysis")


@app.post("/api/agent")
async def unavailable_agent():
    return _capability_unavailable_response("agent_analysis")

def call_deepseek(system_prompt: str, user_content: str, max_tokens: int = 1200) -> str:
    r = requests.post(DS_URL, json={
        "model": "deepseek-chat",
        "messages": [{"role": "system", "content": system_prompt},
                     {"role": "user",   "content": user_content}],
        "max_tokens": max_tokens, "temperature": 0.5,
    }, headers={"Authorization": f"Bearer {DEEPSEEK_API_KEY}",
                "Content-Type": "application/json"}, timeout=90)
    return r.json()["choices"][0]["message"]["content"].strip()

def push_feishu_text(title: str, content: str, template: str = "blue"):
    clean = content.replace("**","").replace("##","").strip()[:2000]
    requests.post(FEISHU_WEBHOOK, json={
        "msg_type": "interactive",
        "card": {
            "header": {"title": {"tag": "plain_text", "content": title}, "template": template},
            "elements": [{"tag": "div", "text": {"tag": "plain_text", "content": clean}}]
        }
    }, timeout=10)

def push_feishu_card_with_buttons(title: str, summary: str, action_value: dict, template: str = "blue"):
    requests.post(FEISHU_WEBHOOK, json={
        "msg_type": "interactive",
        "card": {
            "header": {"title": {"tag": "plain_text", "content": title}, "template": template},
            "elements": [
                {"tag": "div", "text": {"tag": "plain_text", "content": summary}},
                {"tag": "hr"},
                {"tag": "action", "actions": [
                    {"tag": "button", "text": {"tag": "plain_text", "content": "✅ 确认执行"},
                     "type": "primary", "value": {**action_value, "action": "confirm"}},
                    {"tag": "button", "text": {"tag": "plain_text", "content": "🔗 深度分析"},
                     "type": "default", "value": {**action_value, "action": "deep_analyze"}},
                ]}
            ]
        }
    }, timeout=10)

# ── Agent Report Storage ─────────────────────────────────────────────────

class ReportIn(BaseModel):
    session_key: str = Field(min_length=16, max_length=160)
    agent_id: str = Field(min_length=1, max_length=120)
    agent_name: str = Field(min_length=1, max_length=160)
    inputs: dict = Field(default_factory=dict)
    result: str = Field(min_length=1, max_length=100_000)
    metadata: dict = Field(default_factory=dict)
    remote_sync_consent: bool = False


@app.post("/api/reports")
async def save_report(body: ReportIn):
    if not _runtime_capability_enabled("server_report_sync"):
        return _capability_unavailable_response("server_report_sync")
    if not body.remote_sync_consent:
        return JSONResponse(
            {
                "error": "remote_sync_consent_required",
                "message": "报告默认仅保存在浏览器；明确启用远端同步后才会写入服务端。",
            },
            status_code=403,
        )
    _purge_expired_records()
    report_id = str(uuid.uuid4())
    created_at = datetime.now(timezone.utc).isoformat()
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute(
            "INSERT INTO agent_reports VALUES (?,?,?,?,?,?,?,?)",
            (report_id, body.session_key, body.agent_id, body.agent_name,
             json.dumps(body.inputs, ensure_ascii=False),
             body.result, created_at,
             json.dumps(body.metadata, ensure_ascii=False))
        )
        conn.commit()
    return {"id": report_id, "created_at": created_at}


@app.get("/api/reports")
async def get_reports(session_key: str, limit: int = 20):
    _purge_expired_records()
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        rows = conn.execute(
            "SELECT * FROM agent_reports WHERE session_key=? ORDER BY created_at DESC LIMIT ?",
            (session_key, min(limit, 50))
        ).fetchall()
    return [dict(r) for r in rows]


@app.delete("/api/reports/{report_id}")
async def delete_report(report_id: str, session_key: str = Query(..., min_length=16, max_length=160)):
    with sqlite3.connect(DB_PATH) as conn:
        cursor = conn.execute(
            "DELETE FROM agent_reports WHERE id=? AND session_key=?",
            (report_id, session_key),
        )
        conn.commit()
    if cursor.rowcount == 0:
        return JSONResponse({"error": "not_found"}, status_code=404)
    return {"deleted": report_id}


class PrivacyDataDeleteRequest(BaseModel):
    session_key: str = Field(min_length=16, max_length=160)
    confirm_delete: bool = False


@app.get("/api/privacy/status")
async def privacy_status():
    return {
        "policy_version": "2026-08-13.v1",
        "report_storage_default": "browser_only",
        "report_server_retention_days": REPORT_RETENTION_DAYS,
        "diagnosis_metadata_retention_days": DIAGNOSIS_RETENTION_DAYS,
        "retention_mutation_enabled": RETENTION_MUTATION_ENABLED,
        "diagnosis_problem_persisted": False,
        "analytics_default": "disabled_until_consent",
        "processors": [
            {"name": "Google Analytics", "condition": "only_after_opt_in"},
            {"name": "Feishu", "condition": "login_or_explicit_push_or_enterprise_read"},
            {"name": "DeepSeek", "condition": "only_for_enabled_server_side_analysis_flows"},
            {"name": "jsDelivr", "condition": "skill_radar_chart_asset_only"},
        ],
    }


@app.get("/api/privacy/export")
async def export_session_data(
    session_key: str = Query(..., min_length=16, max_length=160),
):
    _purge_expired_records()
    with sqlite3.connect(DB_PATH) as conn:
        conn.row_factory = sqlite3.Row
        report_rows = conn.execute(
            "SELECT * FROM agent_reports WHERE session_key=? ORDER BY created_at DESC",
            (session_key,),
        ).fetchall()
        usage_rows = conn.execute(
            "SELECT month, count FROM session_usage WHERE session_key=? ORDER BY month DESC",
            (session_key,),
        ).fetchall() if conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='session_usage'"
        ).fetchone() else []
    reports = []
    for row in report_rows:
        item = dict(row)
        for field_name in ("inputs", "metadata"):
            try:
                item[field_name] = json.loads(item[field_name])
            except (TypeError, json.JSONDecodeError):
                item[field_name] = None
        reports.append(item)
    return {
        "exported_at": datetime.now(timezone.utc).isoformat(),
        "session_key": session_key,
        "server_reports": reports,
        "usage": [dict(row) for row in usage_rows],
        "not_included": [
            "浏览器 localStorage 数据（请在设置页本地导出）",
            "未持久化的诊断问题文本",
        ],
    }


@app.delete("/api/privacy/data")
async def delete_session_data(body: PrivacyDataDeleteRequest):
    if not body.confirm_delete:
        return JSONResponse(
            {"error": "delete_confirmation_required"},
            status_code=400,
        )
    with sqlite3.connect(DB_PATH) as conn:
        reports = conn.execute(
            "DELETE FROM agent_reports WHERE session_key=?",
            (body.session_key,),
        ).rowcount
        usage = conn.execute(
            "DELETE FROM session_usage WHERE session_key=?",
            (body.session_key,),
        ).rowcount if conn.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='session_usage'"
        ).fetchone() else 0
        conn.commit()
    return {
        "deleted": {"server_reports": reports, "usage_rows": usage},
        "message": "服务端会话数据已删除；浏览器本地数据需在当前设备单独清除。",
    }


@app.delete("/api/privacy/account")
async def delete_account(request: Request):
    return await _delete_current_user(request)


@app.get("/auth/login")
async def auth_login():
    return await _auth_login()


@app.get("/auth/callback")
async def auth_callback(code: str = "", state: str = ""):
    return await _auth_callback(code=code, state=state)


@app.get("/auth/me")
async def auth_me(request: Request):
    return await _auth_me(request)


@app.post("/auth/logout")
async def auth_logout():
    return await _auth_logout()


@app.post("/api/feishu-callback")
async def feishu_callback(request: Request, background: BackgroundTasks):
    if not _runtime_capability_enabled("feishu_automation"):
        return _capability_unavailable_response("feishu_automation")
    body = await request.json()
    action_val = body.get("action", {}).get("value", {})
    agent_id   = action_val.get("agent_id", "")
    action     = action_val.get("action", "")
    inputs_str = action_val.get("inputs_str", "")

    if action == "confirm":
        background.add_task(push_feishu_text,
            "✅ 已确认执行 — paper2skills",
            f"决策已记录。\n时间: {time.strftime('%Y/%m/%d %H:%M')}\nAgent: {agent_id}\n输入: {inputs_str[:200]}",
            "green"
        )
    elif action == "deep_analyze":
        prompt = AGENT_PROMPTS.get(agent_id, "你是跨境电商AI分析助手，给出详细深度分析。")
        background.add_task(_run_deep_analyze, agent_id, prompt, inputs_str)

    return JSONResponse({"code": 0})

async def _run_deep_analyze(agent_id: str, prompt: str, inputs_str: str):
    try:
        result = call_deepseek(prompt, f"深度分析（详细版）：\n{inputs_str}", max_tokens=1800)
        push_feishu_text(f"🔬 深度分析报告 — {agent_id}", result, "purple")
    except Exception as e:
        push_feishu_text("深度分析失败", str(e), "red")

@app.post("/api/feishu-event")
async def feishu_event(request: Request, background: BackgroundTasks):
    if not _runtime_capability_enabled("feishu_event_ingest"):
        return _capability_unavailable_response("feishu_event_ingest")
    body = await request.json()
    if body.get("type") == "url_verification":
        return {"challenge": body.get("challenge")}
    event = body.get("event", {})
    msg   = event.get("message", {})
    if msg.get("message_type") == "text":
        content = json.loads(msg.get("content", "{}")).get("text", "")
        if "feishu.cn/docx/" in content or "feishu.cn/wiki/" in content:
            background.add_task(_gen_skill_draft, content)
    return {"code": 0}

async def _gen_skill_draft(doc_url: str):
    try:
        result = call_deepseek(
            "你是 paper2skills Skill 卡片生成专家。根据飞书文档 URL 和描述，生成标准 Skill 草稿。"
            "格式：【Skill名称】【算法原理】【业务应用案例】【代码思路】【技能关联】【商业价值】",
            f"请根据这个飞书文档生成 Skill 草稿：{doc_url}\n"
            "如果无法访问文档，请根据 URL 路径中的关键词推断主题，生成合理的草稿框架。",
            max_tokens=1500
        )
        push_feishu_text("📝 Skill 草稿生成 — paper2skills", result, "wathet")
    except Exception as e:
        push_feishu_text("Skill草稿生成失败", str(e), "red")

@app.post("/api/daily-inspect")
async def daily_inspect(request: Request, background: BackgroundTasks):
    body = await request.json()
    secret = body.get("secret", "")
    expected_secret = os.environ.get("P2S_INSPECT_SECRET", "").strip()
    if not expected_secret or not secrets.compare_digest(str(secret), expected_secret):
        return JSONResponse({"error": "unauthorized"}, status_code=401)
    skus = body.get("skus", [])
    background.add_task(_run_daily_inspect, skus)
    return {"code": 0, "message": f"巡检启动，共 {len(skus)} 个SKU"}

async def _run_daily_inspect(skus: list):
    if not skus:
        push_feishu_text("📊 每日巡检 — 无数据", "未提供 SKU 数据，请检查 cron 配置。", "yellow")
        return
    alerts = []
    for sku in skus:
        dos = sku.get("dos", 999)
        acos = sku.get("acos", 0)
        name = sku.get("name", sku.get("id", "unknown"))
        if dos < 30:
            alerts.append(f"⚠️ {name}: DOS={dos}天 低于安全线30天")
        if acos > 40:
            alerts.append(f"⚠️ {name}: ACOS={acos}% 超过阈值40%")
    if not alerts:
        push_feishu_text("📊 每日巡检 — 全部正常", f"共巡检 {len(skus)} 个SKU，无异常。\n{time.strftime('%Y/%m/%d %H:%M')}", "green")
        return
    summary = f"发现 {len(alerts)} 个异常：\n" + "\n".join(alerts)
    try:
        detail = call_deepseek(
            "你是供应链和广告分析专家。根据以下异常指标，给出优先级排序和今日必须执行的3个行动。",
            summary, max_tokens=800
        )
        push_feishu_text(f"🚨 每日巡检异常 — {len(alerts)}项", summary + "\n\n" + detail, "red")
    except Exception:
        push_feishu_text(f"🚨 每日巡检异常 — {len(alerts)}项", summary, "red")


# ── REST API v1 ──────────────────────────────────────────────────────────────

SKILL_INDEX_PATH = os.environ.get(
    "P2S_SKILL_INDEX",
    "/opt/paper2skills/html/assets/skill-index.json"
)
_skill_index_cache: list[dict] = []
_skill_index_mtime: float = 0.0


def _load_skill_index() -> list[dict]:
    global _skill_index_cache, _skill_index_mtime
    try:
        mtime = os.path.getmtime(SKILL_INDEX_PATH)
        if mtime != _skill_index_mtime:
            with open(SKILL_INDEX_PATH, encoding="utf-8") as f:
                _skill_index_cache = json.load(f)
            _skill_index_mtime = mtime
    except Exception:
        pass
    return _skill_index_cache


_feishu_token_cache: dict = {"token": "", "expire_at": 0.0}


def _get_feishu_tenant_token() -> str:
    now = time.time()
    if _feishu_token_cache["token"] and now < _feishu_token_cache["expire_at"] - 300:
        return _feishu_token_cache["token"]
    app_id = os.environ.get("P2S_FEISHU_APP_ID", "")
    app_secret = os.environ.get("P2S_FEISHU_APP_SECRET", "")
    if app_id and app_secret:
        try:
            resp = requests.post(
                "https://open.feishu.cn/open-apis/auth/v3/tenant_access_token/internal",
                json={"app_id": app_id, "app_secret": app_secret},
                timeout=10,
            )
            data = resp.json()
            if data.get("code") == 0:
                token = data["tenant_access_token"]
                _feishu_token_cache.update({"token": token, "expire_at": now + data.get("expire", 7200)})
                return token
        except Exception:
            pass
    static = os.environ.get("FEISHU_TENANT_ACCESS_TOKEN", "")
    if static:
        _feishu_token_cache.update({"token": static, "expire_at": now + 7200})
        return static
    return ""


def _check_api_key(authorization: str | None) -> bool:
    if not authorization:
        return False
    parts = authorization.split(" ", 1)
    if len(parts) != 2 or parts[0].lower() != "bearer":
        return False
    key = parts[1].strip()
    configured = [
        value.strip()
        for value in (
            [os.environ.get("P2S_API_KEY", "")]
            + os.environ.get("P2S_API_KEYS", "").split(",")
        )
        if value.strip()
    ]
    return bool(configured) and any(
        secrets.compare_digest(key, expected) for expected in configured
    )


@app.get("/api/v1/skills/search")
async def v1_skills_search(
    q: str = Query(default="", description="搜索关键词"),
    domain: str = Query(default="", description="按领域过滤"),
    limit: int = Query(default=20, ge=1, le=100),
    offset: int = Query(default=0, ge=0),
    authorization: str | None = Header(default=None),
):
    if not _runtime_capability_enabled("skill_api"):
        return _capability_unavailable_response("skill_api")
    if not _check_api_key(authorization):
        return JSONResponse(
            {"error": "unauthorized", "message": "需要运营方签发的企业试点 API Key。"},
            status_code=401,
        )
    skills = _load_skill_index()
    if not skills:
        return JSONResponse({"error": "skill_index_unavailable"}, status_code=503)

    q_lower = q.lower()
    domain_lower = domain.lower()

    def _match(s: dict) -> bool:
        if domain_lower and domain_lower not in s.get("domain", "").lower():
            return False
        if not q_lower:
            return True
        title = s.get("title", "").lower()
        ps = s.get("problem_solved", "").lower()
        skill_id = s.get("id", "").lower()
        return q_lower in title or q_lower in ps or q_lower in skill_id

    matched = [s for s in skills if _match(s)]
    total = len(matched)
    page = matched[offset : offset + limit]
    return {
        "total": total,
        "offset": offset,
        "limit": limit,
        "results": page,
    }


@app.get("/api/v1/skills/{skill_id}")
async def v1_skill_detail(
    skill_id: str,
    authorization: str | None = Header(default=None),
):
    if not _runtime_capability_enabled("skill_api"):
        return _capability_unavailable_response("skill_api")
    if not _check_api_key(authorization):
        return JSONResponse(
            {"error": "unauthorized", "message": "需要运营方签发的企业试点 API Key。"},
            status_code=401,
        )
    skills = _load_skill_index()
    for s in skills:
        if s.get("id", "").lower() == skill_id.lower():
            return s
    return JSONResponse({"error": "not_found", "skill_id": skill_id}, status_code=404)


# ── 使用量追踪（Freemium）────────────────────────────────────────────────────

FREE_MONTHLY_LIMIT = int(os.environ.get("P2S_FREE_MONTHLY_LIMIT", "10"))


def _get_or_create_session_usage(session_key: str) -> dict:
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS session_usage (
                session_key TEXT NOT NULL,
                month TEXT NOT NULL,
                count INTEGER DEFAULT 0,
                PRIMARY KEY (session_key, month)
            )
        """)
        month = datetime.now(timezone.utc).strftime("%Y-%m")
        row = conn.execute(
            "SELECT count FROM session_usage WHERE session_key=? AND month=?",
            (session_key, month),
        ).fetchone()
        return {"count": row[0] if row else 0, "month": month}


def _increment_session_usage(session_key: str) -> int:
    with sqlite3.connect(DB_PATH) as conn:
        conn.execute("""
            CREATE TABLE IF NOT EXISTS session_usage (
                session_key TEXT NOT NULL,
                month TEXT NOT NULL,
                count INTEGER DEFAULT 0,
                PRIMARY KEY (session_key, month)
            )
        """)
        month = datetime.now(timezone.utc).strftime("%Y-%m")
        conn.execute("""
            INSERT INTO session_usage(session_key, month, count) VALUES(?,?,1)
            ON CONFLICT(session_key, month) DO UPDATE SET count=count+1
        """, (session_key, month))
        conn.commit()
        row = conn.execute(
            "SELECT count FROM session_usage WHERE session_key=? AND month=?",
            (session_key, month),
        ).fetchone()
        return row[0] if row else 1


class AgentRunRequest(BaseModel):
    session_key: str
    agent_id: str
    inputs: dict = {}
    skip_limit_check: bool = False


@app.post("/api/agent/check-limit")
async def agent_check_limit(body: AgentRunRequest):
    if not _runtime_capability_enabled("agent_analysis"):
        return _capability_unavailable_response("agent_analysis")
    usage = _get_or_create_session_usage(body.session_key)
    remaining = max(0, FREE_MONTHLY_LIMIT - usage["count"])
    return {
        "session_key": body.session_key,
        "monthly_used": usage["count"],
        "monthly_limit": FREE_MONTHLY_LIMIT,
        "remaining": remaining,
        "can_proceed": remaining > 0 or body.skip_limit_check,
        "upgrade_url": "/pricing.html",
    }


@app.post("/api/agent/record-usage")
async def agent_record_usage(body: AgentRunRequest):
    if not _runtime_capability_enabled("agent_analysis"):
        return _capability_unavailable_response("agent_analysis")
    new_count = _increment_session_usage(body.session_key)
    remaining = max(0, FREE_MONTHLY_LIMIT - new_count)
    if remaining == 0 and new_count > FREE_MONTHLY_LIMIT:
        return JSONResponse({
            "error": "monthly_limit_reached",
            "message": f"免费版每月 {FREE_MONTHLY_LIMIT} 次 Agent 调用已用完",
            "monthly_used": new_count,
            "monthly_limit": FREE_MONTHLY_LIMIT,
            "upgrade_url": "/pricing.html",
        }, status_code=429)
    return {
        "monthly_used": new_count,
         "monthly_limit": FREE_MONTHLY_LIMIT,
         "remaining": remaining,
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
            push_feishu_card_with_buttons(
                f"🔍 MAS 工作流待审批 — {workflow_type}",
                f"工作流 {run_id}\n预估成本: {pending.get('estimated_cost', '?')}\n操作: {operator_id}",
                {"run_id": run_id, "workflow_type": workflow_type},
                "yellow",
            )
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


# ── 飞书多维表格数据接入（Team 方案核心） ─────────────────────────────────────

# 每个 Agent 需要的字段白名单（最小权限原则）
AGENT_FIELD_SCHEMA: dict[str, list[str]] = {
    "agent-pnl-analyzer": [
        "sku_id", "sku_name", "revenue_usd", "cogs_usd", "fba_fee_usd",
        "ad_spend_usd", "return_cost_usd", "other_cost_usd", "period",
    ],
    "agent-supply-sentinel": [
        "sku_id", "asin", "fba_qty", "local_qty", "in_transit_qty",
        "avg_daily_sales_30d", "lead_time_days", "reorder_qty", "last_updated",
    ],
    "agent-ad-attribution": [
        "campaign_name", "campaign_type", "impressions", "clicks",
        "spend_usd", "attributed_sales_usd", "orders", "period",
    ],
    "agent-voc-decoder": [
        "review_id", "asin", "rating", "review_text",
        "review_date", "helpful_votes", "is_vine",
    ],
    "agent-return-analyzer": [
        "order_id", "asin", "return_reason_code", "return_reason_text",
        "return_date", "refund_amount_usd", "is_resellable",
    ],
}

# 每个 Agent 的真实数据 Prompt 模板
AGENT_DATA_PROMPTS: dict[str, str] = {
    "agent-pnl-analyzer": """你是 P&L 分析师。以下是真实 SKU 经营数据（JSON 格式）：
{data_json}

请完成：
【利润瀑布】按 收入→货品成本→FBA费→广告费→退货→净利 逐层拆解，标注每层金额和占收入比例
【净利率诊断】当前净利率 vs 母婴类目健康基准（>15%），差距量化
【漏损 TOP3】找出利润漏斗中损耗最大的 3 个环节，每个给出具体改善动作和预计改善金额
【本月行动】必须执行的 2 个优化行动，附 7 天后的预期净利变化
所有数字精确到小数点后 2 位，禁止模糊表达。""",

    "agent-supply-sentinel": """你是供应链分析专家。以下是真实库存数据（JSON 格式）：
{data_json}

请完成：
【DOS 计算】每个 SKU 的 DOS = (fba_qty + local_qty + in_transit_qty) / avg_daily_sales_30d
【断货风险评级】高风险(DOS < lead_time*1.2) / 中风险(DOS < lead_time*2) / 低风险
【紧急补货清单】需立即补货的 SKU（DOS < lead_time），给出补货量建议
【补货金额估算】按 reorder_qty × 单位成本估算资金需求
【48h 行动】按风险等级排序的今日必须执行动作
所有数字精确计算，不得使用近似值。""",

    "agent-ad-attribution": """你是广告归因分析师。以下是真实广告数据（JSON 格式）：
{data_json}

请完成：
【整体健康评分】计算总体 ROAS、ACOS、CTR、CVR、CPC
【低效 Campaign 识别】花费 > 总花费 10% 且 ACOS > 目标 150% 的 Campaign 列表
【预算浪费金额】低效 Campaign 的总花费（即可释放的预算）
【优化行动 TOP3】否词/暂停/预算转移，每个附预计节省金额
【7 天预测】优化后 ROAS 改善区间（P10/P50/P90）
所有计算必须基于提供的原始数据，不得引用行业平均值替代。""",

    "agent-voc-decoder": """你是 VOC 分析师。以下是真实评论数据（JSON 格式）：
{data_json}

请完成：
【情感分布】好评(4-5星)/中性(3星)/差评(1-2星) 各占比，Vine 评论单独标注
【痛点 TOP5】从差评和中性评论中提取最高频的 5 个用户痛点，每个附代表性原文引用
【用户期待】好评中反复出现的正向关键词，代表用户真正重视的功能
【竞品信号】评论中提到竞品的条目，提取关键对比信息
【产品迭代建议】基于痛点 TOP3 的具体改版建议，按优先级排序
直接引用评论原文作为证据，不得进行无依据的推断。""",

    "agent-return-analyzer": """你是退货根因分析师。以下是真实退货数据（JSON 格式）：
{data_json}

请完成：
【退货率计算】总退货金额 / 推算销售额，标注数据置信度
【根因分布】按 return_reason_code 聚合，计算各原因占比和金额
【高危原因识别】DEFECTIVE/NOT_AS_DESCRIBED 类问题（需立即响应）的详情
【二次销售损失】is_resellable=false 的退货金额（永久损失）
【整改方案】针对 TOP2 根因的具体改善行动，预计退货率下降幅度
所有结论必须对应数据中的真实记录，不做无数据支撑的推断。""",
}


def _format_feishu_records(records: list[dict], agent_id: str) -> list[dict]:
    """按 Agent 字段白名单过滤飞书记录，只保留必要字段"""
    allowed = set(AGENT_FIELD_SCHEMA.get(agent_id, []))
    if not allowed:
        return records
    result = []
    for rec in records:
        fields = rec.get("fields", rec)  # 兼容原始飞书格式和已展开的格式
        filtered = {k: v for k, v in fields.items() if k in allowed}
        if filtered:
            result.append(filtered)
    return result


def _compute_derived_metrics(records: list[dict], agent_id: str) -> dict:
    """为特定 Agent 预计算关键派生指标"""
    if agent_id == "agent-supply-sentinel" and records:
        risky = []
        for r in records:
            fba = float(r.get("fba_qty", 0) or 0)
            local = float(r.get("local_qty", 0) or 0)
            transit = float(r.get("in_transit_qty", 0) or 0)
            daily = float(r.get("avg_daily_sales_30d", 1) or 1)
            lt = float(r.get("lead_time_days", 14) or 14)
            dos = (fba + local + transit) / daily if daily > 0 else 999
            risk = "高" if dos < lt * 1.2 else "中" if dos < lt * 2 else "低"
            risky.append({
                "sku_id": r.get("sku_id", ""),
                "dos": round(dos, 1),
                "risk_level": risk,
                "urgent": dos < lt,
            })
        high_risk = [x for x in risky if x["risk_level"] == "高"]
        return {"dos_summary": risky, "high_risk_count": len(high_risk),
                "urgent_reorder_count": sum(1 for x in risky if x["urgent"])}

    if agent_id == "agent-ad-attribution" and records:
        total_spend = sum(float(r.get("spend_usd", 0) or 0) for r in records)
        total_sales = sum(float(r.get("attributed_sales_usd", 0) or 0) for r in records)
        total_clicks = sum(int(r.get("clicks", 0) or 0) for r in records)
        total_orders = sum(int(r.get("orders", 0) or 0) for r in records)
        return {
            "overall_roas": round(total_sales / total_spend, 2) if total_spend else 0,
            "overall_acos": round(total_spend / total_sales * 100, 1) if total_sales else 0,
            "overall_cvr": round(total_orders / total_clicks * 100, 2) if total_clicks else 0,
            "total_spend_usd": round(total_spend, 2),
            "total_attributed_sales_usd": round(total_sales, 2),
        }

    if agent_id == "agent-pnl-analyzer" and records:
        rows = []
        for r in records:
            rev = float(r.get("revenue_usd", 0) or 0)
            cogs = float(r.get("cogs_usd", 0) or 0)
            fba = float(r.get("fba_fee_usd", 0) or 0)
            ads = float(r.get("ad_spend_usd", 0) or 0)
            ret = float(r.get("return_cost_usd", 0) or 0)
            other = float(r.get("other_cost_usd", 0) or 0)
            net = rev - cogs - fba - ads - ret - other
            rows.append({
                "sku_id": r.get("sku_id", ""),
                "revenue_usd": rev,
                "net_profit_usd": round(net, 2),
                "net_margin_pct": round(net / rev * 100, 1) if rev else 0,
            })
        total_rev = sum(x["revenue_usd"] for x in rows)
        total_net = sum(x["net_profit_usd"] for x in rows)
        return {
            "sku_breakdown": rows,
            "portfolio_net_margin_pct": round(total_net / total_rev * 100, 1) if total_rev else 0,
            "total_revenue_usd": round(total_rev, 2),
            "total_net_profit_usd": round(total_net, 2),
        }

    return {}


@app.get("/api/feishu-data")
async def get_feishu_data(
    app_token: str = Query(
        ...,
        min_length=1,
        max_length=128,
        pattern=r"^[A-Za-z0-9_-]+$",
        description="飞书多维表格 app_token",
    ),
    table_id: str = Query(
        ...,
        min_length=1,
        max_length=128,
        pattern=r"^[A-Za-z0-9_-]+$",
        description="多维表格 table_id",
    ),
    agent_id: str = Query(..., description="目标 Agent ID"),
    limit: int = Query(default=100, ge=1, le=500),
    authorization: str | None = Header(default=None),
):
    """
    拉取飞书多维表格数据并格式化为指定 Agent 的输入格式。
    仅允许 AGENT_FIELD_SCHEMA 中定义的字段（最小权限）。
    返回格式化数据 + 预计算派生指标 + Agent 专属 Prompt。
    """
    if not _runtime_capability_enabled("feishu_data_read"):
        return _capability_unavailable_response("feishu_data_read")

    if not _check_api_key(authorization):
        return JSONResponse(
            {"error": "unauthorized",
             "message": "需要运营方签发的企业试点 API Key。"},
            status_code=401,
        )

    if agent_id not in AGENT_FIELD_SCHEMA:
        return JSONResponse(
            {"error": "unsupported_agent",
             "supported": list(AGENT_FIELD_SCHEMA.keys())},
            status_code=400,
        )

    tenant_token = _get_feishu_tenant_token()
    if not tenant_token:
        return JSONResponse(
            {"error": "feishu_not_configured",
             "message": "服务端未配置 FEISHU_TENANT_ACCESS_TOKEN，请联系管理员"},
            status_code=503,
        )

    url = (f"https://open.feishu.cn/open-apis/bitable/v1/apps/{app_token}"
           f"/tables/{table_id}/records")
    try:
        resp = requests.get(
            url,
            headers={"Authorization": f"Bearer {tenant_token}",
                     "Content-Type": "application/json"},
            params={"page_size": min(limit, 500)},
            timeout=15,
        )
    except requests.exceptions.Timeout:
        return JSONResponse({"error": "feishu_timeout"}, status_code=504)
    except Exception as exc:
        return JSONResponse({"error": "feishu_request_error", "detail": str(exc)},
                            status_code=502)

    if resp.status_code == 401:
        return JSONResponse(
            {"error": "feishu_auth_failed",
             "message": "飞书 Token 无效或已过期，请重新授权"},
            status_code=401,
        )
    if resp.status_code != 200:
        return JSONResponse(
            {"error": "feishu_api_error",
             "status_code": resp.status_code,
             "detail": resp.text[:500]},
            status_code=502,
        )

    raw_items = resp.json().get("data", {}).get("items", [])
    filtered = _format_feishu_records(raw_items, agent_id)
    derived = _compute_derived_metrics(filtered, agent_id)

    data_json = json.dumps(filtered, ensure_ascii=False, indent=2)
    prompt = AGENT_DATA_PROMPTS.get(agent_id, "").replace("{data_json}", data_json)

    return {
        "agent_id": agent_id,
        "record_count": len(filtered),
        "fields_allowed": AGENT_FIELD_SCHEMA[agent_id],
        "data": filtered,
        "derived_metrics": derived,
        "agent_prompt_with_data": prompt,
        "fetched_at": datetime.now(timezone.utc).isoformat(),
    }


@app.get("/api/feishu-data/schema")
async def get_feishu_schema(
    agent_id: str = Query(default="", description="指定 Agent 查看字段规范"),
):
    """返回 Agent 所需的飞书多维表格字段模板（无需鉴权，方便客户建表）"""
    if agent_id and agent_id in AGENT_FIELD_SCHEMA:
        return {
            "agent_id": agent_id,
            "required_fields": AGENT_FIELD_SCHEMA[agent_id],
            "table_template_hint": f"在飞书多维表格中创建包含以上字段的表格，授权后传入 app_token 和 table_id 即可接入 {agent_id}",
        }
    return {
        "supported_agents": list(AGENT_FIELD_SCHEMA.keys()),
        "usage": "GET /api/feishu-data/schema?agent_id=agent-pnl-analyzer",
        "all_schemas": AGENT_FIELD_SCHEMA,
    }


if __name__ == "__main__":

    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8765)
