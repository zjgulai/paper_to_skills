#!/usr/bin/env bash
set -Eeuo pipefail

: "${P2S_LIVE_GATE:?Set P2S_LIVE_GATE=P0-6F-INGRESS-ACTIVATE-AUTHORIZED}"
[[ "$P2S_LIVE_GATE" == "P0-6F-INGRESS-ACTIVATE-AUTHORIZED" ]] || { echo "activation not authorized" >&2; exit 64; }

STAGE="/opt/paper2skills/staging/p0-6f-20260814T102808+0800"
ACTIVE="/opt/ai-video/deploy/lighthouse/skills.conf"
CANDIDATE="$STAGE/skills.conf.candidate"
BACKUP="/opt/paper2skills/backups/p0-6f-20260814T102808+0800"
ROLLBACK="$STAGE/rollback_ingress.sh"
BASELINE="bd91937c8aaf8e814d6f27405d0c5d4753d289e979a7a1664bee0582159c5a62"
TARGET="0d446f0673c38caaed854392677d4be77674b2ecbf7ff78b3eba1905ed3aa162"
STARTED_AT="2026-08-11T02:06:49.371229405Z"
MUTATION_STARTED=0

on_error() {
  local status=$?
  trap - ERR
  if [[ "$MUTATION_STARTED" -eq 1 ]]; then
    echo "ingress activation failed; starting exact rollback" >&2
    if ! P2S_LIVE_GATE=P0-6F-ROLLBACK-AUTHORIZED P2S_NGINX_BACKUP_DIR="$BACKUP" "$ROLLBACK"; then
      echo "automatic ingress rollback failed" >&2
      exit 70
    fi
    echo "automatic ingress rollback completed" >&2
  fi
  exit "$status"
}
trap on_error ERR

[[ -f "$BACKUP/BACKUP_SHA256SUMS" ]] || exit 65
(
  cd "$BACKUP"
  sha256sum -c BACKUP_SHA256SUMS
)
[[ "$(sha256sum "$ACTIVE" | awk '{print $1}')" == "$BASELINE" ]] || exit 66
[[ "$(docker exec ai_video_nginx sha256sum /etc/nginx/skills.conf | awk '{print $1}')" == "$BASELINE" ]] || exit 67
[[ "$(sha256sum "$CANDIDATE" | awk '{print $1}')" == "$TARGET" ]] || exit 68
[[ "$(docker inspect -f '{{.State.StartedAt}}' ai_video_nginx)" == "$STARTED_AT" ]] || exit 69
[[ "$(docker exec ai_video_nginx cat /var/run/nginx.pid)" == "1" ]] || exit 71
systemctl is-active --quiet p2s-service.service
[[ "$(curl -sS -o /dev/null -w '%{http_code}' http://127.0.0.1:8765/api/capabilities)" == "200" ]] || exit 72

MUTATION_STARTED=1
sudo cp "$CANDIDATE" "$ACTIVE"
sudo chown ubuntu:ubuntu "$ACTIVE"
sudo chmod 0644 "$ACTIVE"
[[ "$(sha256sum "$ACTIVE" | awk '{print $1}')" == "$TARGET" ]] || exit 73
[[ "$(docker exec ai_video_nginx sha256sum /etc/nginx/skills.conf | awk '{print $1}')" == "$TARGET" ]] || exit 74
docker exec ai_video_nginx nginx -t
docker exec ai_video_nginx nginx -s reload
sleep 1
[[ "$(docker inspect -f '{{.State.StartedAt}}' ai_video_nginx)" == "$STARTED_AT" ]] || exit 75
[[ "$(docker exec ai_video_nginx cat /var/run/nginx.pid)" == "1" ]] || exit 76
[[ "$(docker inspect -f '{{.State.Health.Status}}' ai_video_nginx)" == "healthy" ]] || exit 77
python3 "$STAGE/p0_6f_public_smoke.py" --output "$STAGE/INGRESS_PUBLIC_SMOKE.json"
trap - ERR
printf 'activation_status=PASS\n'
printf 'active_skills_conf_sha256=%s\n' "$TARGET"
