#!/usr/bin/env bash
set -Eeuo pipefail

: "${P2S_LIVE_GATE:?Set P2S_LIVE_GATE=P0-6I-A2-ACTIVATE-AUTHORIZED}"
[[ "$P2S_LIVE_GATE" == "P0-6I-A2-ACTIVATE-AUTHORIZED" ]] || { echo "activation not authorized" >&2; exit 64; }

STAGE="/opt/paper2skills/staging/p0-6i-a2-20260814T120343+0800"
ACTIVE="/opt/ai-video/deploy/lighthouse/skills.conf"
CANDIDATE="$STAGE/skills.conf.candidate"
BACKUP="/opt/paper2skills/backups/p0-6i-a2-20260814T120343+0800"
ROLLBACK="$STAGE/rollback_public_surface.sh"
BASELINE="0d446f0673c38caaed854392677d4be77674b2ecbf7ff78b3eba1905ed3aa162"
TARGET="d624fe73f4ef4e5c39e68dcf2d0fe0002ab0a00313cde5b760cab0f15192877d"
ACTIVE_INODE="479549"
STARTED_AT="2026-08-11T02:06:49.371229405Z"
PORTAL_STARTED_AT="2026-08-09T00:45:57.089035264Z"
SERVICE_PID="1734095"
BUILD_SHA="4a5f01bfb83a152272c1011f69c14e84df15bd435b1465dec046d496d8cfe823"
SERVICE_SHA="1663c6f921a7df9234be27ff8a5256ec542da0b63d498d6aa20ea171af22915d"
CAPABILITIES_SHA="27caf1936c9b4b2a8995b530954f1c55807aa3f2ac16b87594483f548c6a4068"
MUTATION_STARTED=0

on_error() {
  local status=$?
  trap - ERR
  if [[ "$MUTATION_STARTED" -eq 1 ]]; then
    echo "public surface activation failed; starting exact rollback" >&2
    if ! P2S_LIVE_GATE=P0-6I-A2-ROLLBACK-AUTHORIZED P2S_NGINX_BACKUP_DIR="$BACKUP" "$ROLLBACK"; then
      echo "automatic public surface rollback failed" >&2
      exit 70
    fi
    echo "automatic public surface rollback completed" >&2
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
[[ "$(stat -c %i "$ACTIVE")" == "$ACTIVE_INODE" ]] || exit 69
[[ "$(docker inspect -f '{{.State.StartedAt}}' ai_video_nginx)" == "$STARTED_AT" ]] || exit 71
[[ "$(docker inspect -f '{{.State.StartedAt}}' lute_portal_auth)" == "$PORTAL_STARTED_AT" ]] || exit 72
[[ "$(docker exec ai_video_nginx cat /var/run/nginx.pid)" == "1" ]] || exit 73
[[ "$(systemctl show p2s-service --property=MainPID --value)" == "$SERVICE_PID" ]] || exit 74
[[ "$(systemctl show p2s-service --property=NRestarts --value)" == "0" ]] || exit 75
[[ "$(sha256sum /opt/paper2skills/html/build-report.json | awk '{print $1}')" == "$BUILD_SHA" ]] || exit 76
[[ "$(sha256sum /opt/paper2skills/service/app.py | awk '{print $1}')" == "$SERVICE_SHA" ]] || exit 77
[[ "$(sha256sum /opt/paper2skills/service/capabilities.json | awk '{print $1}')" == "$CAPABILITIES_SHA" ]] || exit 78
docker exec ai_video_nginx nginx -t
python3 -u "$STAGE/p0_6i_a2_public_smoke.py" --expect baseline --output "$STAGE/PREFLIGHT_PUBLIC_SMOKE.json"

MUTATION_STARTED=1
sudo cp "$CANDIDATE" "$ACTIVE"
sudo chown ubuntu:ubuntu "$ACTIVE"
sudo chmod 0644 "$ACTIVE"
[[ "$(stat -c %i "$ACTIVE")" == "$ACTIVE_INODE" ]] || exit 79
[[ "$(sha256sum "$ACTIVE" | awk '{print $1}')" == "$TARGET" ]] || exit 80
[[ "$(docker exec ai_video_nginx sha256sum /etc/nginx/skills.conf | awk '{print $1}')" == "$TARGET" ]] || exit 81
docker exec ai_video_nginx nginx -t
docker exec ai_video_nginx nginx -s reload
sleep 1
[[ "$(docker inspect -f '{{.State.StartedAt}}' ai_video_nginx)" == "$STARTED_AT" ]] || exit 82
[[ "$(docker inspect -f '{{.State.StartedAt}}' lute_portal_auth)" == "$PORTAL_STARTED_AT" ]] || exit 83
[[ "$(docker exec ai_video_nginx cat /var/run/nginx.pid)" == "1" ]] || exit 84
[[ "$(docker inspect -f '{{.State.Health.Status}}' ai_video_nginx)" == "healthy" ]] || exit 85
[[ "$(systemctl show p2s-service --property=MainPID --value)" == "$SERVICE_PID" ]] || exit 86
[[ "$(systemctl show p2s-service --property=NRestarts --value)" == "0" ]] || exit 87
python3 -u "$STAGE/p0_6i_a2_public_smoke.py" --expect target --output "$STAGE/ACTIVATION_PUBLIC_SMOKE.json"
[[ "$(sha256sum /opt/paper2skills/html/build-report.json | awk '{print $1}')" == "$BUILD_SHA" ]] || exit 88
[[ "$(sha256sum /opt/paper2skills/service/app.py | awk '{print $1}')" == "$SERVICE_SHA" ]] || exit 89
[[ "$(sha256sum /opt/paper2skills/service/capabilities.json | awk '{print $1}')" == "$CAPABILITIES_SHA" ]] || exit 90
trap - ERR
printf 'activation_status=PASS\n'
printf 'active_skills_conf_sha256=%s\n' "$TARGET"
