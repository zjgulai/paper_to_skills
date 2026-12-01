# P0-6C identity and role decision

Evidence grade: `L2-fixture-or-dry-run`

## Decision

The production candidate defaults to `P2S_IDENTITY_MODE=visitor_only`. Until the shared Portal provides an accepted signed identity contract, every request resolves to `visitor` even when it carries a correctly signed historical `p2s_auth` cookie with an enterprise tier.

`feishu_login` is now part of the shared capability truth and is `unavailable`. The static generator emits “Portal 访客模式” instead of an `/auth/login` link or `/auth/me` request. Login and callback routes return `503 capability_unavailable` before any Feishu token exchange.

## Fail-closed requirements

- `visitor_only` is the default and the only production candidate mode.
- An unknown `P2S_IDENTITY_MODE` falls back to `visitor_only`.
- A future `feishu_oauth` mode requires an explicit mode, persistent `JWT_SECRET`, both Feishu credentials, and an available truth entry.
- Current truth keeps the entry unavailable, so configuration presence alone cannot open the route.
- Enterprise tier remains a conceptual authorization role, not a currently reachable production identity.

## Evidence required before changing the decision

Portal integration must define trusted proxy boundaries, signed identity headers or tokens, issuer/audience, expiry, replay protection, key rotation, logout/revocation, exact tier mapping and an operator approval record. A direct Feishu OAuth alternative also requires state/nonce validation, durable signing keys, tenant binding and a reviewed tier-grant process.
