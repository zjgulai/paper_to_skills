# P0-6A static promise scan

Post-build assertions:

- `capability_truth_semantic_parity=PASS`
- `chat_surface_routes=PASS`: no `/api/chat` in generated Chat page/script.
- `agent_surface_routes=PASS`: no `/api/agent`, `/api/mas/run` or `DEMO_DATA` in generated Agent/report surfaces.
- `playbook_callback=PASS`: no `/api/feishu-callback` request or `pbShareFeishu` click handler in generated Playbooks.
- No enabled-looking “向 AI 咨询”, “调用 Agent 执行” or “推送进度到飞书” CTA remains.
- Published pricing page states that there is no self-service payment, automatic activation or standard subscription; price and delivery scope require written review.
- Generated truth asset contains 3 roles and 12 capabilities.

The legacy three-tier pricing renderer remains only under the explicit private name `_render_pricing_page_unverified_archive`; the published `render_pricing_page` is the evidence-scoped surface.
