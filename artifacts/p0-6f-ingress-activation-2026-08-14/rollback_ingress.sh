#!/usr/bin/env bash
set -Eeuo pipefail

: "${P2S_LIVE_GATE:?Set P2S_LIVE_GATE=P0-6F-ROLLBACK-AUTHORIZED}"
: "${P2S_NGINX_BACKUP_DIR:?Set the exact P0-6F backup directory}"
[[ "$P2S_LIVE_GATE" == "P0-6F-ROLLBACK-AUTHORIZED" ]] || { echo "rollback not authorized" >&2; exit 64; }
[[ "$P2S_NGINX_BACKUP_DIR" == "/opt/paper2skills/backups/p0-6f-20260814T102808+0800" ]] || { echo "unexpected backup path" >&2; exit 65; }
[[ -f "$P2S_NGINX_BACKUP_DIR/skills.conf" && -f "$P2S_NGINX_BACKUP_DIR/BACKUP_SHA256SUMS" ]] || exit 66
(
  cd "$P2S_NGINX_BACKUP_DIR"
  sha256sum -c BACKUP_SHA256SUMS
)

ACTIVE="/opt/ai-video/deploy/lighthouse/skills.conf"
EXPECTED="bd91937c8aaf8e814d6f27405d0c5d4753d289e979a7a1664bee0582159c5a62"
sudo cp "$P2S_NGINX_BACKUP_DIR/skills.conf" "$ACTIVE"
sudo chown ubuntu:ubuntu "$ACTIVE"
sudo chmod 0644 "$ACTIVE"
[[ "$(sha256sum "$ACTIVE" | awk '{print $1}')" == "$EXPECTED" ]] || exit 67
[[ "$(docker exec ai_video_nginx sha256sum /etc/nginx/skills.conf | awk '{print $1}')" == "$EXPECTED" ]] || exit 68
docker exec ai_video_nginx nginx -t
docker exec ai_video_nginx nginx -s reload
[[ "$(sha256sum "$ACTIVE" | awk '{print $1}')" == "$EXPECTED" ]] || exit 69
printf 'rollback_status=PASS\n'
