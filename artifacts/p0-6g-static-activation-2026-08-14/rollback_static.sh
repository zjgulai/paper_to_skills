#!/usr/bin/env bash
set -Eeuo pipefail

: "${P2S_LIVE_GATE:?Set P2S_LIVE_GATE=P0-6G-ROLLBACK-AUTHORIZED}"
: "${P2S_STATIC_BACKUP_DIR:?Set the exact P0-6G backup directory}"
[[ "$P2S_LIVE_GATE" == "P0-6G-ROLLBACK-AUTHORIZED" ]] || { echo "rollback not authorized" >&2; exit 64; }
[[ "$P2S_STATIC_BACKUP_DIR" == "/opt/paper2skills/backups/p0-6g-20260814T105059+0800" ]] || { echo "unexpected backup path" >&2; exit 65; }

STAGE="/opt/paper2skills/staging/p0-6g-20260814T105059+0800"
ACTIVE="/opt/paper2skills/html"
ROLLBACK_ROOT="$STAGE/rollback-root"
BASELINE_TREE="41629057e44ed0f9df54d57a0be34d25a836a93f26ad23c63a4d5f728c7d5373"
BASELINE_BUILD="0724df27cd0bc7c29790394f6d4d375befced09d966a500fbaae5bc9e22e56a1"
SKILLS_SHA="0d446f0673c38caaed854392677d4be77674b2ecbf7ff78b3eba1905ed3aa162"
NGINX_STARTED="2026-08-11T02:06:49.371229405Z"

(
  cd "$P2S_STATIC_BACKUP_DIR"
  sha256sum -c BACKUP_SHA256SUMS
)
python3 -u "$STAGE/inventory_static_tree.py" --root "$ROLLBACK_ROOT" --output "$STAGE/ROLLBACK_ROOT_RECHECK.json" >/dev/null
[[ "$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["tree_sha256"])' "$STAGE/ROLLBACK_ROOT_RECHECK.json")" == "$BASELINE_TREE" ]] || exit 66

rsync -a --delete --itemize-changes "$ROLLBACK_ROOT/" "$ACTIVE/" > "$STAGE/ROLLBACK_RSYNC.txt"
python3 -u "$STAGE/inventory_static_tree.py" --root "$ACTIVE" --output "$STAGE/ROLLBACK_POSTFLIGHT.json" >/dev/null
[[ "$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["tree_sha256"])' "$STAGE/ROLLBACK_POSTFLIGHT.json")" == "$BASELINE_TREE" ]] || exit 67
[[ "$(sha256sum "$ACTIVE/build-report.json" | awk '{print $1}')" == "$BASELINE_BUILD" ]] || exit 68
[[ "$(docker exec ai_video_nginx sha256sum /var/www/skills/build-report.json | awk '{print $1}')" == "$BASELINE_BUILD" ]] || exit 69
[[ "$(systemctl show p2s-service.service -p MainPID --value)" == "1734095" ]] || exit 70
[[ "$(systemctl show p2s-service.service -p NRestarts --value)" == "0" ]] || exit 71
[[ "$(docker inspect -f '{{.State.StartedAt}}' ai_video_nginx)" == "$NGINX_STARTED" ]] || exit 72
[[ "$(docker inspect -f '{{.RestartCount}}' ai_video_nginx)" == "0" ]] || exit 73
[[ "$(sha256sum /opt/ai-video/deploy/lighthouse/skills.conf | awk '{print $1}')" == "$SKILLS_SHA" ]] || exit 74
printf 'rollback_status=PASS\nactive_tree_sha256=%s\n' "$BASELINE_TREE"
