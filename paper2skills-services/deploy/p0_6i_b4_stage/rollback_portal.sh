#!/usr/bin/env bash
set -euo pipefail

: "${P2S_PORTAL_ROLLBACK_GATE:?Set P2S_PORTAL_ROLLBACK_GATE=P0-6I-B4-PORTAL-ROLLBACK-AUTHORIZED}"
: "${P2S_PORTAL_BACKUP_DIR:?Set the exact timestamped Portal backup directory}"
[[ "$P2S_PORTAL_ROLLBACK_GATE" == "P0-6I-B4-PORTAL-ROLLBACK-AUTHORIZED" ]] || { echo "Portal rollback not authorized" >&2; exit 64; }
[[ "$P2S_PORTAL_BACKUP_DIR" == /opt/paper2skills/backups/p0-6i-b4-*/portal ]] || { echo "unexpected Portal backup path" >&2; exit 65; }
[[ -d "$P2S_PORTAL_BACKUP_DIR" && ! -L "$P2S_PORTAL_BACKUP_DIR" ]] || { echo "Portal backup unavailable" >&2; exit 66; }
for name in docker-compose.prod.yml active-image-id.txt SHA256SUMS; do
  [[ -f "$P2S_PORTAL_BACKUP_DIR/$name" && ! -L "$P2S_PORTAL_BACKUP_DIR/$name" ]] || { echo "missing Portal backup: $name" >&2; exit 67; }
done
(
  cd "$P2S_PORTAL_BACKUP_DIR"
  sha256sum -c SHA256SUMS
)
P2S_PORTAL_ROLLBACK_IMAGE_ID="$(tr -d '\n' < "$P2S_PORTAL_BACKUP_DIR/active-image-id.txt")"
[[ "$P2S_PORTAL_ROLLBACK_IMAGE_ID" =~ ^sha256:[0-9a-f]{64}$ ]] || { echo "invalid Portal rollback image id" >&2; exit 68; }
docker image inspect "$P2S_PORTAL_ROLLBACK_IMAGE_ID" >/dev/null
docker tag "$P2S_PORTAL_ROLLBACK_IMAGE_ID" lighthouse-portal_auth
sudo install -o ubuntu -g ubuntu -m 0600 \
  "$P2S_PORTAL_BACKUP_DIR/docker-compose.prod.yml" \
  /opt/ai-video/deploy/lighthouse/docker-compose.prod.yml
docker compose \
  --project-directory /opt/ai-video/deploy/lighthouse \
  -f /opt/ai-video/deploy/lighthouse/docker-compose.prod.yml \
  up -d --no-deps --force-recreate portal_auth
[[ "$(docker inspect --format '{{.Image}}' lute_portal_auth)" == "$P2S_PORTAL_ROLLBACK_IMAGE_ID" ]]
docker inspect --format '{{.State.Running}}' lute_portal_auth | grep -Fx true >/dev/null
