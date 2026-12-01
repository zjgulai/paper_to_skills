# P0-6B deployment delta and rollback plan

Status: plan only; none of these commands or mutations were executed.

## Static delta

An rsync checksum dry-run from local `playbook/` to production observed:

- local candidate: 1561 files / 73 MiB;
- candidate changed files: 1543;
- candidate new files: 5;
- production-only files: 1565, all macOS `._*` AppleDouble metadata;
- production-only non-AppleDouble files: 0.

The five new files are `README.md`, `capabilities.html`, `privacy.html`, `assets/capabilities.json`, and `assets/capability-gate.js`.

Using `--delete` in a live sync would delete 1565 metadata files. That deletion is not authorized by P0-6B and must be explicitly declared in a later live gate.

## Required release units

1. **Service unit**: `app.py`, `feishu_oauth.py`, `capabilities.json`.
2. **Shared-ingress unit**: only `/opt/ai-video/deploy/lighthouse/skills.conf`.
3. **Static unit**: generated `playbook/` contents under `/opt/paper2skills/html`.

Do not modify the shared main `nginx.conf`, Compose file, container definitions, networks, volumes or unrelated mounts.

## Required order

1. Create timestamped backups of the current service files, `skills.conf`, and static directory.
2. Stage all candidates outside active paths and verify hashes, Python compile/import, JSON schema and static reference contract.
3. Deploy the service and perform a separately authorized `p2s-service` restart; verify callback/event/MAS fail closed and exact-Key behavior locally on the host.
4. Patch only `skills.conf` so `/api/chat` and `/api/agent` reach the local 503 handlers and `/api/capabilities` reaches the service.
5. Run Nginx syntax validation, then perform a separately authorized shared-ingress reload. Never restart/recreate `ai_video_nginx`.
6. Only after backend and ingress are closed, sync static files in place and validate logged-in surfaces.

## Rollback sequence

- Static failure: restore the backed-up files into the existing mounted `/opt/paper2skills/html` directory; do not rename the bind-mounted directory or recreate the container.
- Nginx failure before reload: restore the single backed-up `skills.conf`; do not reload invalid configuration.
- Nginx failure after reload: restore `skills.conf`, re-run syntax validation, then reload under the same authorized incident window.
- Service failure: restore the three service files and restart only `p2s-service`.

Each rollback must be followed by host-local route checks and public HTTPS checks. Backup existence alone is not rollback evidence.

## Current blockers

- No reviewed `skills.conf` candidate exists yet.
- Portal authentication is not mapped to `visitor / feishu_user / enterprise_pilot`.
- Production Feishu OAuth and persistent JWT secret are absent; the current “飞书登录” entry cannot support the declared roles.
- Static deployment touches almost the entire generated site and needs a signed manifest plus visual smoke set.
- Service restart, shared Nginx reload and static write are live side effects requiring a separate explicit gate.
