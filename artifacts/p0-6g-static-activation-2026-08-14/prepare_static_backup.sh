#!/usr/bin/env bash
set -Eeuo pipefail

: "${P2S_LIVE_GATE:?Set P2S_LIVE_GATE=P0-6G-BACKUP-AUTHORIZED}"
[[ "$P2S_LIVE_GATE" == "P0-6G-BACKUP-AUTHORIZED" ]] || { echo "backup not authorized" >&2; exit 64; }

STAGE="/opt/paper2skills/staging/p0-6g-20260814T105059+0800"
ACTIVE="/opt/paper2skills/html"
BACKUP="/opt/paper2skills/backups/p0-6g-20260814T105059+0800"
ROLLBACK_ROOT="$STAGE/rollback-root"
BASELINE_TREE="41629057e44ed0f9df54d57a0be34d25a836a93f26ad23c63a4d5f728c7d5373"
PACKAGE_SHA="cc668c00436fb6bdf171570109b34d522a25402ccc88ba97e13365666b28a349"
MANIFEST_SHA="12c92685bbaacecefb58ecfd0da8cb864d55810f95fbede2df285b025fb77e00"
SKILLS_SHA="0d446f0673c38caaed854392677d4be77674b2ecbf7ff78b3eba1905ed3aa162"
NGINX_STARTED="2026-08-11T02:06:49.371229405Z"

[[ ! -e "$BACKUP" ]] || { echo "backup directory already exists" >&2; exit 65; }
[[ ! -e "$ROLLBACK_ROOT" ]] || { echo "rollback root already exists" >&2; exit 66; }
[[ "$(sha256sum "$STAGE/p2s-static-p0-6g-20260814T105059+0800.tar.gz" | awk '{print $1}')" == "$PACKAGE_SHA" ]] || exit 67
[[ "$(sha256sum "$STAGE/static-release-manifest.json" | awk '{print $1}')" == "$MANIFEST_SHA" ]] || exit 68
[[ "$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["status"])' "$STAGE/STATIC_PACKAGE_VERIFICATION_REMOTE.json")" == "PASS" ]] || exit 69
[[ "$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["status"])' "$STAGE/STATIC_CANDIDATE_CONTRACT_REMOTE.json")" == "PASS" ]] || exit 70
[[ "$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["status"])' "$STAGE/RSYNC_DRY_RUN.json")" == "PASS" ]] || exit 71
[[ "$(systemctl show p2s-service.service -p MainPID --value)" == "1734095" ]] || exit 72
[[ "$(systemctl show p2s-service.service -p NRestarts --value)" == "0" ]] || exit 73
[[ "$(docker inspect -f '{{.State.StartedAt}}' ai_video_nginx)" == "$NGINX_STARTED" ]] || exit 74
[[ "$(docker inspect -f '{{.RestartCount}}' ai_video_nginx)" == "0" ]] || exit 75
[[ "$(sha256sum /opt/ai-video/deploy/lighthouse/skills.conf | awk '{print $1}')" == "$SKILLS_SHA" ]] || exit 76

python3 -u "$STAGE/inventory_static_tree.py" --root "$ACTIVE" --output "$STAGE/ACTIVE_STATIC_PREBACKUP.json" >/dev/null
[[ "$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["tree_sha256"])' "$STAGE/ACTIVE_STATIC_PREBACKUP.json")" == "$BASELINE_TREE" ]] || exit 77
[[ "$(python3 -c 'import json,sys; print(len(json.load(open(sys.argv[1]))["symlinks"]))' "$STAGE/ACTIVE_STATIC_PREBACKUP.json")" == "0" ]] || exit 78

install -d -m 0700 /opt/paper2skills/backups "$BACKUP"
tar -C "$ACTIVE" -czf "$BACKUP/static.tar.gz" .
chmod 0600 "$BACKUP/static.tar.gz"
(
  cd "$BACKUP"
  sha256sum static.tar.gz > BACKUP_SHA256SUMS
  chmod 0600 BACKUP_SHA256SUMS
  sha256sum -c BACKUP_SHA256SUMS
)
python3 -u "$STAGE/verify_backup_tar.py" --archive "$BACKUP/static.tar.gz" --output "$BACKUP/BACKUP_TAR_VERIFICATION.json" >/dev/null
chmod 0600 "$BACKUP/BACKUP_TAR_VERIFICATION.json"
[[ "$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["status"])' "$BACKUP/BACKUP_TAR_VERIFICATION.json")" == "PASS" ]] || exit 79

install -d -m 0700 "$ROLLBACK_ROOT"
tar -xzf "$BACKUP/static.tar.gz" -C "$ROLLBACK_ROOT"
python3 -u "$STAGE/inventory_static_tree.py" --root "$ROLLBACK_ROOT" --output "$STAGE/ROLLBACK_ROOT_INVENTORY.json" >/dev/null
[[ "$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["tree_sha256"])' "$STAGE/ROLLBACK_ROOT_INVENTORY.json")" == "$BASELINE_TREE" ]] || exit 80
python3 -u "$STAGE/inventory_static_tree.py" --root "$ACTIVE" --output "$STAGE/ACTIVE_STATIC_POSTBACKUP.json" >/dev/null
[[ "$(python3 -c 'import json,sys; print(json.load(open(sys.argv[1]))["tree_sha256"])' "$STAGE/ACTIVE_STATIC_POSTBACKUP.json")" == "$BASELINE_TREE" ]] || exit 81
printf 'backup_status=PASS\nbackup_dir=%s\n' "$BACKUP"
