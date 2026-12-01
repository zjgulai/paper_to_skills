#!/usr/bin/env bash
set -Eeuo pipefail

: "${P2S_LIVE_GATE:?Set P2S_LIVE_GATE=P0-6G-STATIC-ACTIVATE-AUTHORIZED}"
[[ "$P2S_LIVE_GATE" == "P0-6G-STATIC-ACTIVATE-AUTHORIZED" ]] || { echo "activation not authorized" >&2; exit 64; }

STAGE="/opt/paper2skills/staging/p0-6g-20260814T105059+0800"
ACTIVE="/opt/paper2skills/html"
BACKUP="/opt/paper2skills/backups/p0-6g-20260814T105059+0800"
CANDIDATE="$STAGE/candidate-root"
ROLLBACK="$STAGE/rollback_static.sh"
BASELINE_TREE="41629057e44ed0f9df54d57a0be34d25a836a93f26ad23c63a4d5f728c7d5373"
TARGET_TREE="fb63b854f5776e38b3343826cbb4581e9707ddf01feb21356d9d738112d4b208"
TARGET_BUILD="4a5f01bfb83a152272c1011f69c14e84df15bd435b1465dec046d496d8cfe823"
SKILLS_SHA="0d446f0673c38caaed854392677d4be77674b2ecbf7ff78b3eba1905ed3aa162"
NGINX_STARTED="2026-08-11T02:06:49.371229405Z"
MUTATION_STARTED=0

on_error() {
  local status=$?
  trap - ERR
  if [[ "$MUTATION_STARTED" -eq 1 ]]; then
    echo "static activation failed; starting exact rollback" >&2
    if ! P2S_LIVE_GATE=P0-6G-ROLLBACK-AUTHORIZED P2S_STATIC_BACKUP_DIR="$BACKUP" "$ROLLBACK"; then
      echo "automatic static rollback failed" >&2
      exit 70
    fi
    echo "automatic static rollback completed" >&2
  fi
  exit "$status"
}
trap on_error ERR

(
  cd "$BACKUP"
  sha256sum -c BACKUP_SHA256SUMS
)
[[ "$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["status"])' "$STAGE/RSYNC_DRY_RUN.json")" == "PASS" ]] || exit 65
# The staging parent is deliberately private (0700), but rsync -a also copies
# source-root attributes onto the destination root. Normalize only the
# candidate root so the nginx worker can traverse the active static directory.
chmod 0755 "$CANDIDATE"
[[ "$(stat -c '%a' "$CANDIDATE")" == "755" ]] || exit 84
python3 -u "$STAGE/inventory_static_tree.py" --root "$CANDIDATE" --output "$STAGE/CANDIDATE_PREACTIVATION.json" >/dev/null
[[ "$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["tree_sha256"])' "$STAGE/CANDIDATE_PREACTIVATION.json")" == "$TARGET_TREE" ]] || exit 66
python3 -u "$STAGE/inventory_static_tree.py" --root "$ACTIVE" --output "$STAGE/ACTIVE_PREACTIVATION.json" >/dev/null
[[ "$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["tree_sha256"])' "$STAGE/ACTIVE_PREACTIVATION.json")" == "$BASELINE_TREE" ]] || exit 67
[[ "$(systemctl show p2s-service.service -p MainPID --value)" == "1734095" ]] || exit 68
[[ "$(systemctl show p2s-service.service -p NRestarts --value)" == "0" ]] || exit 69
[[ "$(docker inspect -f '{{.State.StartedAt}}' ai_video_nginx)" == "$NGINX_STARTED" ]] || exit 71
[[ "$(docker inspect -f '{{.RestartCount}}' ai_video_nginx)" == "0" ]] || exit 72
[[ "$(sha256sum /opt/ai-video/deploy/lighthouse/skills.conf | awk '{print $1}')" == "$SKILLS_SHA" ]] || exit 73

MUTATION_STARTED=1
rsync -a --delete --itemize-changes "$CANDIDATE/" "$ACTIVE/" > "$STAGE/ACTIVATION_RSYNC.txt"
[[ "$(stat -c '%a' "$ACTIVE")" == "755" ]] || exit 85
python3 -u "$STAGE/inventory_static_tree.py" --root "$ACTIVE" --output "$STAGE/STATIC_ACTIVATION_POSTFLIGHT.json" >/dev/null
[[ "$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["tree_sha256"])' "$STAGE/STATIC_ACTIVATION_POSTFLIGHT.json")" == "$TARGET_TREE" ]] || exit 74
[[ "$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["file_count"])' "$STAGE/STATIC_ACTIVATION_POSTFLIGHT.json")" == "1561" ]] || exit 75
[[ "$(sha256sum "$ACTIVE/build-report.json" | awk '{print $1}')" == "$TARGET_BUILD" ]] || exit 76
[[ "$(docker exec ai_video_nginx sha256sum /var/www/skills/build-report.json | awk '{print $1}')" == "$TARGET_BUILD" ]] || exit 77
[[ "$(docker exec ai_video_nginx sha256sum /var/www/skills/capabilities.html | awk '{print $1}')" == "a5003546e4776ec3ceaa0834cf18b52b34523b0e287bac9082af6f4e55613b6f" ]] || exit 78
python3 -u "$STAGE/p0_6g_public_smoke.py" --output "$STAGE/STATIC_PUBLIC_SMOKE.json"
[[ "$(systemctl show p2s-service.service -p MainPID --value)" == "1734095" ]] || exit 79
[[ "$(systemctl show p2s-service.service -p NRestarts --value)" == "0" ]] || exit 80
[[ "$(docker inspect -f '{{.State.StartedAt}}' ai_video_nginx)" == "$NGINX_STARTED" ]] || exit 81
[[ "$(docker inspect -f '{{.RestartCount}}' ai_video_nginx)" == "0" ]] || exit 82
[[ "$(sha256sum /opt/ai-video/deploy/lighthouse/skills.conf | awk '{print $1}')" == "$SKILLS_SHA" ]] || exit 83
trap - ERR
printf 'activation_status=PASS\nactive_tree_sha256=%s\n' "$TARGET_TREE"
