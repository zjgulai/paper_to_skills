# P0-6G browser QA

Date: 2026-08-14  
Result: **PASS within the anonymous/static boundary**

## Local candidate

The generated static candidate was served from `http://127.0.0.1:8767/` and checked with the Codex in-app browser.

| Page | Evidence | Result |
|---|---|---|
| `capabilities.html` | visitor, Feishu-login and enterprise-pilot columns rendered; unavailable capabilities clearly closed | PASS |
| `chat.html` | persona selector, prompts, network toggle, textbox and send button disabled; page says no model request will be sent | PASS |
| `agents.html` | 26 read-only capability definitions; 0 online execution entries; no analysis action | PASS |
| `pricing.html` | no self-service payment, automatic activation, fixed package, unlimited quota or SLA promise | PASS |
| `settings.html` | visitor banner shown; Feishu credentials and Team API Key inputs/save actions disabled | PASS |

The capability matrix was also visually inspected at desktop viewport. The temporary local server and browser tab were closed after the check.

## Production browser boundary

Anonymous navigation to `https://skills.lute-tlz-dddd.top/capabilities.html` redirected to the shared Portal login page with the exact page URL preserved in `next=`. No credentials, cookies or browser storage were read and no login was submitted.

This proves the anonymous Portal boundary, not signed-in or enterprise-pilot role mapping. Those identities remain a separate gate.
