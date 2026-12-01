# P0-6B production facts

Observed: 2026-08-13 16:08-16:20 Asia/Shanghai  
Evidence grade: `L3-production-read-only`  
Target: Tencent Cloud CVM `101.34.52.232`, `ubuntu@VM-0-16-ubuntu`

## Access and identity

- Strict host verification and `IdentitiesOnly=yes` were enforced through SSH alias `tencent-lighthouse`.
- The alias uses the dedicated paper2skills Ed25519 identity, not the shared legacy RSA key.
- No private-key content was read or emitted.

## Runtime topology

| Object | Current observation |
|---|---|
| Shared ingress | `ai_video_nginx`, Compose project `lighthouse`, service `nginx` |
| Container state | running / healthy, restart policy `unless-stopped` |
| Ports | host 80 and 443 |
| Static mount | `/opt/paper2skills/html` → `/var/www/skills`, `rw=false` |
| Route mount | `/opt/ai-video/deploy/lighthouse/skills.conf` → `/etc/nginx/skills.conf`, `rw=false` |
| API runtime | host systemd `p2s-service.service`, active / running |
| API process | Uvicorn on `0.0.0.0:8765`, working directory `/opt/paper2skills/service` |
| Static directory | 3121 files, 77 MiB |
| Disk | 70 GiB free; inode usage 17% |

The Nginx container also mounts many unrelated sites. It is a shared ingress and must never be restarted/recreated for a paper2skills release.

## Production release identity

- Production `build-report.json`: generated `2026-08-09T08:59:50`; 1373 Skills / 25 domains / 15337 edges.
- Host and public HTTPS copies have the same SHA-256: `0724df27cd0bc7c29790394f6d4d375befced09d966a500fbaae5bc9e22e56a1`.
- Production lacks all three P0-6A truth artifacts:
  - `/opt/paper2skills/html/capabilities.html`
  - `/opt/paper2skills/html/assets/capabilities.json`
  - `/opt/paper2skills/service/capabilities.json`
- Public `GET /api/capabilities` returns 404.

## Public routing

- Anonymous page requests redirect through the shared Portal login.
- `/build-report.json` is public, returns HTTP 200 and `Cache-Control: no-cache, must-revalidate`.
- TLS certificate includes `skills.lute-tlz-dddd.top` and was valid from 2026-07-09 through 2026-10-07 at observation time.

## Safe credential-presence checks

Only variable presence was checked; no value was printed.

- `P2S_INSPECT_SECRET`: present and non-empty.
- `P2S_API_KEY`: present and non-empty.
- `P2S_API_KEYS`: absent or empty.
- `JWT_SECRET`, `FEISHU_APP_ID`, `FEISHU_APP_SECRET`: absent or empty.

The current backend ignores the configured API Key value and accepts any string with the expected prefix/length. The missing OAuth/JWT configuration means the local P0-6A three-role model is not connected to the production Portal identity.
