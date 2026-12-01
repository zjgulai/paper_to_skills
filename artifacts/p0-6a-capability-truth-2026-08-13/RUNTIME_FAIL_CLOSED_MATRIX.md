# P0-6A local runtime fail-closed matrix

Local combined FastAPI + static server: `127.0.0.1:8767`.

| Request | HTTP | Result |
|---|---:|---|
| `GET /api/capabilities` | 200 | `current_role=visitor` |
| `POST /api/chat` | 503 | `capability_unavailable` |
| `POST /api/agent` | 503 | `capability_unavailable` |
| `POST /api/mas/run` | 503 | `capability_unavailable` |
| `POST /api/feishu-callback` | 503 | `capability_unavailable`; no background task |
| `POST /api/feishu-event` | 503 | `capability_unavailable`; no model/document task |
| `POST /api/daily-inspect` with empty/unconfigured secret | 401 | `unauthorized` |
| `GET /api/v1/skills/search` with arbitrary shaped `p2s_...` Key | 401 | `unauthorized` |
| `GET /api/feishu-data` with arbitrary shaped `p2s_...` Key | 401 | `unauthorized` |

API Key acceptance now requires an exact constant-time match with `P2S_API_KEY` or one entry in `P2S_API_KEYS`. No configured Key means fail closed.
