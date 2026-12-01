# P0-6A browser QA

Target: `http://127.0.0.1:8767/`  
Browser: Codex in-app browser  
Boundary: localhost only; no public domain, provider, server, SSH or Docker access.

## Verified pages

| Page | Runtime evidence | Result |
|---|---|---|
| `/capabilities.html` | Current role rendered as visitor; 12 capability rows; Chat, Agent, MAS and both Feishu automation capabilities unavailable | PASS |
| `/chat.html` | role select, web-search toggle, textarea and send button all disabled; banner explains no send/model logic | PASS |
| `/agents.html` | 26 cards; all modal inputs and run buttons disabled; no `DEMO_DATA`, `/api/agent` or `/api/mas/run` payload; modal opens for read-only inspection | PASS |
| `/settings.html` | visitor banner shown; global Key and five Agent credential groups/save buttons disabled; no usage endpoint | PASS |
| `/playbooks/pb-behavioral-pricing.html` | Feishu progress button disabled; safe labels replace AI/Agent execution claims; no `/api/feishu-callback` request in page | PASS |

Browser console error/warning logs were empty on all five verified pages.

The final rebuild after this QA only normalized JavaScript regex escaping to remove Python compile warnings; capability truth, controls and copy were unchanged. Static tests and scans were rerun after that rebuild.
