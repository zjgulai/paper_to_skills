#!/usr/bin/env bash
set -euo pipefail

BACKUP=/opt/paper2skills/backups/p0-6i-b5-20260814T102750Z/portal
BASE=/opt/ai-video/deploy/lighthouse/docker-compose.prod.yml
EXPECTED_IMAGE=sha256:dc2d916113703f57da1cf93ba806cd482dce98f6821b70d1cb5aa036f2553c65
[[ "${P2S_B5_PORTAL_ROLLBACK_GATE:-}" == "P0-6I-B5-PORTAL-ROLLBACK-AUTHORIZED" ]] || { echo "Portal rollback not authorized" >&2; exit 64; }
[[ -d "$BACKUP" && ! -L "$BACKUP" ]] || { echo "Portal backup unavailable" >&2; exit 65; }
for name in docker-compose.prod.yml active-image-id.txt active-image.tar SHA256SUMS; do
  sudo test -f "$BACKUP/$name" || { echo "missing Portal backup: $name" >&2; exit 66; }
done
sudo sh -c "cd '$BACKUP' && sha256sum -c SHA256SUMS"
[[ "$(sudo cat "$BACKUP/active-image-id.txt" | tr -d '\n')" == "$EXPECTED_IMAGE" ]]
if ! docker image inspect "$EXPECTED_IMAGE" >/dev/null 2>&1; then
  sudo docker image load --input "$BACKUP/active-image.tar" >/dev/null
fi
docker image inspect "$EXPECTED_IMAGE" >/dev/null
sudo install -o ubuntu -g ubuntu -m 0644 "$BACKUP/docker-compose.prod.yml" "$BASE"
docker tag "$EXPECTED_IMAGE" lighthouse-portal_auth
docker compose --project-directory /opt/ai-video/deploy/lighthouse -f "$BASE" up -d --no-deps --force-recreate portal_auth
for _attempt in {1..30}; do
  if curl -fsS --max-time 2 http://127.0.0.1:8787/health >/dev/null; then break; fi
  sleep 1
done
[[ "$(docker inspect --format '{{.Image}}' lute_portal_auth)" == "$EXPECTED_IMAGE" ]]
curl -fsS --max-time 2 http://127.0.0.1:8787/health >/dev/null
printf '{"portal_rolled_back":true,"image_id":"%s"}\n' "$EXPECTED_IMAGE"
