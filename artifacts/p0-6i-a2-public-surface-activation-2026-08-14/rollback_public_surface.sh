#!/usr/bin/env bash
set -Eeuo pipefail

: "${P2S_LIVE_GATE:?Set P2S_LIVE_GATE=P0-6I-A2-ROLLBACK-AUTHORIZED}"
: "${P2S_NGINX_BACKUP_DIR:?Set the exact P0-6I-A2 backup directory}"
[[ "$P2S_LIVE_GATE" == "P0-6I-A2-ROLLBACK-AUTHORIZED" ]] || { echo "rollback not authorized" >&2; exit 64; }
[[ "$P2S_NGINX_BACKUP_DIR" == "/opt/paper2skills/backups/p0-6i-a2-20260814T120343+0800" ]] || { echo "unexpected backup path" >&2; exit 65; }

STAGE="/opt/paper2skills/staging/p0-6i-a2-20260814T120343+0800"
ACTIVE="/opt/ai-video/deploy/lighthouse/skills.conf"
EXPECTED="0d446f0673c38caaed854392677d4be77674b2ecbf7ff78b3eba1905ed3aa162"
STARTED_AT="2026-08-11T02:06:49.371229405Z"
PORTAL_STARTED_AT="2026-08-09T00:45:57.089035264Z"
ACTIVE_INODE="479549"

[[ -f "$P2S_NGINX_BACKUP_DIR/skills.conf" && -f "$P2S_NGINX_BACKUP_DIR/BACKUP_SHA256SUMS" ]] || exit 66
(
  cd "$P2S_NGINX_BACKUP_DIR"
  sha256sum -c BACKUP_SHA256SUMS
)

sudo cp "$P2S_NGINX_BACKUP_DIR/skills.conf" "$ACTIVE"
sudo chown ubuntu:ubuntu "$ACTIVE"
sudo chmod 0644 "$ACTIVE"
[[ "$(stat -c %i "$ACTIVE")" == "$ACTIVE_INODE" ]] || exit 67
[[ "$(sha256sum "$ACTIVE" | awk '{print $1}')" == "$EXPECTED" ]] || exit 68
[[ "$(docker exec ai_video_nginx sha256sum /etc/nginx/skills.conf | awk '{print $1}')" == "$EXPECTED" ]] || exit 69
docker exec ai_video_nginx nginx -t
docker exec ai_video_nginx nginx -s reload
sleep 1
[[ "$(docker inspect -f '{{.State.StartedAt}}' ai_video_nginx)" == "$STARTED_AT" ]] || exit 70
[[ "$(docker inspect -f '{{.State.StartedAt}}' lute_portal_auth)" == "$PORTAL_STARTED_AT" ]] || exit 71
[[ "$(docker inspect -f '{{.State.Health.Status}}' ai_video_nginx)" == "healthy" ]] || exit 72
python3 -u "$STAGE/p0_6i_a2_public_smoke.py" --expect baseline --output "$STAGE/ROLLBACK_PUBLIC_SMOKE.json"
printf 'rollback_status=PASS\n'
printf 'active_skills_conf_sha256=%s\n' "$EXPECTED"
