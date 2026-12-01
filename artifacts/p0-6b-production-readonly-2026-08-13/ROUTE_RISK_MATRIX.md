# P0-6B production route risk matrix

No request capable of triggering a model, MAS workflow, Feishu message, document task or inspection task was sent during this audit.

| Route | Production observation | P0-6A target | Decision |
|---|---|---|---|
| `/api/chat` | Nginx directly proxies DeepSeek after Portal authentication | local service returns 503 | BLOCK: service deployment alone cannot close it |
| `/api/agent` | Nginx directly proxies DeepSeek after Portal authentication | local service returns 503 | BLOCK: service deployment alone cannot close it |
| `/api/capabilities` | no Nginx/API route; public response 404 | role-aware truth endpoint | BLOCK: explicit route required |
| `/api/feishu-callback` | Portal bypass covers `/api/feishu*`; old backend accepts body and creates background tasks | fixed 503, no task | CRITICAL until service update |
| `/api/feishu-event` | Portal bypass; old backend accepts events and can create document/model tasks | fixed 503, no task | CRITICAL until service update |
| `/api/feishu-data` | Portal bypass; old backend accepts any shaped `p2s_...` Key | exact configured Key | CRITICAL weak authentication |
| `/api/v1/*` | Portal bypass; same shaped-Key check | exact configured Key | CRITICAL weak authentication |
| `/api/daily-inspect` | Portal bypass; secret is configured, but code accepts empty if configuration is ever absent | non-empty configured secret required | deploy hardening before future restart/config drift |
| `/api/mas/*` | Portal bypass and active workflow routes; no capability truth gate | fixed 503 | BLOCK; not live-tested because of side effects |

## Static exposure

- `agents.html`: 6 `/api/agent` references, 4 `/api/mas/run`, 4 `DEMO_DATA`, 26 “AI 真实分析” strings.
- `assets/chat-page.js`: 1 `/api/chat` request.
- 1530 production HTML pages contain `/api/feishu-callback`.
- 3 production HTML pages contain `/api/agent`.

Therefore “hide the buttons” is not an acceptable production remediation. The route layer and service must be closed before the static candidate is exposed.
