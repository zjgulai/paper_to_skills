# P0-6H browser QA

Date: 2026-08-14  
Evidence: L3 production read-only  
Result: **anonymous boundary confirmed; role mapping not proven**

The existing browser session had no authenticated Portal state. No cookies, local storage, passwords or account data were inspected, and no login was submitted.

| Production URL | Visible result | Decision |
|---|---|---|
| `/` | redirected to shared login page asking for a super-administrator account | protected |
| `/capabilities.html` | redirected to the same login page | protected |
| `/agents.html` | redirected to the same login page | protected |
| `/skills/index.html` | rendered the full Skill catalog anonymously and showed “Portal 访客模式” | public |

The anonymous Skill page exposes navigation links to root, diagnosis, playbooks, agents, domains, topics and graph, but those targets redirect to login. This creates a broken visitor journey even though the direct Skill index itself is public.

The temporary browser tab was closed after semantic and visual inspection.
