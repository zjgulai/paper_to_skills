#!/usr/bin/env bash
set -Eeuo pipefail

: "${P2S_LIVE_GATE:?Set P2S_LIVE_GATE=P0-6I-A2-PREPARE-AUTHORIZED}"
[[ "$P2S_LIVE_GATE" == "P0-6I-A2-PREPARE-AUTHORIZED" ]] || { echo "backup preparation not authorized" >&2; exit 64; }

STAGE="/opt/paper2skills/staging/p0-6i-a2-20260814T120343+0800"
ACTIVE="/opt/ai-video/deploy/lighthouse/skills.conf"
CANDIDATE="$STAGE/skills.conf.candidate"
BACKUP="/opt/paper2skills/backups/p0-6i-a2-20260814T120343+0800"
BASELINE="0d446f0673c38caaed854392677d4be77674b2ecbf7ff78b3eba1905ed3aa162"
TARGET="d624fe73f4ef4e5c39e68dcf2d0fe0002ab0a00313cde5b760cab0f15192877d"

[[ ! -e "$BACKUP" ]] || { echo "backup path already exists" >&2; exit 65; }
[[ "$(sha256sum "$ACTIVE" | awk '{print $1}')" == "$BASELINE" ]] || exit 66
[[ "$(docker exec ai_video_nginx sha256sum /etc/nginx/skills.conf | awk '{print $1}')" == "$BASELINE" ]] || exit 67
[[ "$(sha256sum "$CANDIDATE" | awk '{print $1}')" == "$TARGET" ]] || exit 68

install -d -m 0700 "$BACKUP"
cp "$ACTIVE" "$BACKUP/skills.conf"
chmod 0600 "$BACKUP/skills.conf"
(
  cd "$BACKUP"
  sha256sum skills.conf > BACKUP_SHA256SUMS
  chmod 0600 BACKUP_SHA256SUMS
  sha256sum -c BACKUP_SHA256SUMS
)
[[ "$(sha256sum "$BACKUP/skills.conf" | awk '{print $1}')" == "$BASELINE" ]] || exit 69
printf 'backup_status=PASS\n'
printf 'backup_path=%s\n' "$BACKUP"
stat -c 'backup_mode=%a owner=%U:%G bytes=%s inode=%i' "$BACKUP/skills.conf"
