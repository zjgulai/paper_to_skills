#!/usr/bin/env bash
set -euo pipefail

: "${P2S_LIVE_GATE:?Set P2S_LIVE_GATE=P0-6D-ROLLBACK-AUTHORIZED}"
: "${P2S_NGINX_BACKUP_FILE:?Set the exact timestamped skills.conf backup file}"
[[ "$P2S_LIVE_GATE" == "P0-6D-ROLLBACK-AUTHORIZED" ]] || { echo "rollback not authorized" >&2; exit 64; }
[[ "$P2S_NGINX_BACKUP_FILE" == /opt/paper2skills/backups/p0-6d-*/skills.conf ]] || { echo "unexpected backup path" >&2; exit 65; }
[[ -f "$P2S_NGINX_BACKUP_FILE" ]] || { echo "missing skills.conf backup" >&2; exit 66; }

sudo install -m 0644 "$P2S_NGINX_BACKUP_FILE" /opt/ai-video/deploy/lighthouse/skills.conf
docker exec ai_video_nginx nginx -t
docker exec ai_video_nginx nginx -s reload
