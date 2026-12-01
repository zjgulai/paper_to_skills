#!/usr/bin/env bash
set -Eeuo pipefail

: "${P2S_LIVE_GATE:?Set P2S_LIVE_GATE=P0-6F-BACKUP-AUTHORIZED}"
[[ "$P2S_LIVE_GATE" == "P0-6F-BACKUP-AUTHORIZED" ]] || { echo "backup not authorized" >&2; exit 64; }

ACTIVE="/opt/ai-video/deploy/lighthouse/skills.conf"
BACKUP_DIR="/opt/paper2skills/backups/p0-6f-20260814T102808+0800"
EXPECTED="bd91937c8aaf8e814d6f27405d0c5d4753d289e979a7a1664bee0582159c5a62"
[[ ! -e "$BACKUP_DIR" ]] || { echo "backup directory already exists" >&2; exit 65; }
[[ "$(sha256sum "$ACTIVE" | awk '{print $1}')" == "$EXPECTED" ]] || exit 66
[[ "$(docker exec ai_video_nginx sha256sum /etc/nginx/skills.conf | awk '{print $1}')" == "$EXPECTED" ]] || exit 67
systemctl is-active --quiet p2s-service.service
[[ "$(curl -sS -o /dev/null -w '%{http_code}' http://127.0.0.1:8765/api/capabilities)" == "200" ]] || exit 68
docker exec ai_video_nginx nginx -t

install -d -m 0700 /opt/paper2skills/backups "$BACKUP_DIR"
install -m 0600 "$ACTIVE" "$BACKUP_DIR/skills.conf"
(
  cd "$BACKUP_DIR"
  sha256sum skills.conf > BACKUP_SHA256SUMS
  chmod 0600 BACKUP_SHA256SUMS
  sha256sum -c BACKUP_SHA256SUMS
)
printf 'backup_dir=%s\n' "$BACKUP_DIR"
printf 'backup_status=PASS\n'
