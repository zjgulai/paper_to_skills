# P0-6C shared-ingress candidate contract

Evidence grade: `L2-fixture-or-dry-run`

## Implemented locally

`paper2skills-services/deploy/build_skills_conf_candidate.py` performs a surgical transformation on an explicitly supplied `skills.conf` baseline. It requires the baseline's complete SHA-256 and refuses stale or unexpected input.

The transformer:

1. verifies the skills domain and `/etc/nginx/auth_gate.conf` include;
2. discovers the existing paper2skills service upstream from an already proxied backend route;
3. removes existing Chat, Agent and capabilities location blocks;
4. adds exact `/api/capabilities`, `/api/chat` and `/api/agent` locations to the same paper2skills upstream;
5. rejects any remaining direct `api.deepseek.com` upstream or Authorization header in those locations;
6. preserves unrelated location blocks.

Three route-contract tests passed against a sanitized production-shaped fixture, including negative cases for missing Portal gate and missing backend upstream.

## Explicitly not proven

- No fresh production baseline was read in P0-6C.
- No exact production `skills.conf` candidate was generated.
- No candidate was uploaded, installed or parsed by production Nginx.
- `nginx -t` and reload were not run.

Therefore this artifact proves the transformation contract, not production syntax or activation readiness.
