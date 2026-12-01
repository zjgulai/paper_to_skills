#!/usr/bin/env bash
set -euo pipefail

BACKUP=/opt/paper2skills/backups/p0-6i-b5-20260814T102750Z/portal
BASE=/opt/ai-video/deploy/lighthouse/docker-compose.prod.yml
EXPECTED_ACTIVE_IMAGE=sha256:9bf798e8875e36fc332f427f16d36ac415a5b072a190058afc28f64b2a72c28a
EXPECTED_BASE_IMAGE=sha256:dc2d916113703f57da1cf93ba806cd482dce98f6821b70d1cb5aa036f2553c65
EXPECTED_ROLLBACK_SOURCE=d5ba39a919c51d0bbc92289c27cd51951f8c290ae8416e4d6b293d170e449f2c
CONTEXT=/opt/paper2skills/releases/p0-6i-b6-20260814T110445Z/portal-rollback-context
ROLLBACK_TAG=p2s-portal-auth:p0-6i-b6-exact-rollback-20260814T110445Z

[[ "${P2S_B6_PORTAL_ROLLBACK_GATE:-}" == "P0-6I-B6-PORTAL-ROLLBACK-AUTHORIZED" ]] || {
  echo "Portal B6 rollback not authorized" >&2
  exit 64
}
[[ -d "$BACKUP" && ! -L "$BACKUP" ]] || { echo "Portal backup unavailable" >&2; exit 65; }
for name in docker-compose.prod.yml active-image-id.txt active-image.tar SHA256SUMS; do
  sudo test -f "$BACKUP/$name" || { echo "missing Portal backup: $name" >&2; exit 66; }
done
sudo sh -c "cd '$BACKUP' && sha256sum -c SHA256SUMS"
[[ "$(sudo cat "$BACKUP/active-image-id.txt" | tr -d '\n')" == "$EXPECTED_BASE_IMAGE" ]]
[[ "$(docker inspect --format '{{.Image}}' lute_portal_auth)" == "$EXPECTED_ACTIVE_IMAGE" ]] || {
  echo "active Portal image drift" >&2
  exit 67
}

[[ -f "$CONTEXT/Dockerfile" && -f "$CONTEXT/portal_app.baseline.py" ]] || {
  echo "Portal exact rollback context unavailable" >&2
  exit 68
}
[[ "$(sha256sum "$CONTEXT/portal_app.baseline.py" | cut -d' ' -f1)" == "$EXPECTED_ROLLBACK_SOURCE" ]] || {
  echo "Portal baseline source drift" >&2
  exit 69
}
if ! docker image inspect "$EXPECTED_BASE_IMAGE" >/dev/null 2>&1; then
  sudo docker image load --input "$BACKUP/active-image.tar" >/dev/null
fi
docker image inspect "$EXPECTED_BASE_IMAGE" >/dev/null
docker tag "$EXPECTED_BASE_IMAGE" lighthouse-portal_auth:latest
docker build --network=none --pull=false -t "$ROLLBACK_TAG" "$CONTEXT" >&2
[[ "$(docker image inspect --format '{{index .Config.Labels "org.paper2skills.gate"}}' "$ROLLBACK_TAG")" == p0-6i-b6-exact-portal-rollback ]]
[[ "$(docker run --rm --entrypoint sha256sum "$ROLLBACK_TAG" /app/app.py | cut -d' ' -f1)" == "$EXPECTED_ROLLBACK_SOURCE" ]]
ROLLBACK_IMAGE="$(docker image inspect --format '{{.Id}}' "$ROLLBACK_TAG")"
sudo install -o ubuntu -g ubuntu -m 0644 "$BACKUP/docker-compose.prod.yml" "$BASE"
docker tag "$ROLLBACK_TAG" lighthouse-portal_auth:latest
docker compose --project-directory /opt/ai-video/deploy/lighthouse -f "$BASE" \
  up -d --no-deps --force-recreate portal_auth

# The Portal intentionally exposes 8787 only to the Docker network. Probe the
# service from inside the exact target container to avoid the B5 host-port false negative.
for _attempt in {1..30}; do
  if docker exec lute_portal_auth python -c \
    'import urllib.request; urllib.request.urlopen("http://127.0.0.1:8787/health", timeout=2).read()' \
    >/dev/null 2>&1; then
    break
  fi
  sleep 1
done
docker exec lute_portal_auth python -c \
  'import urllib.request; urllib.request.urlopen("http://127.0.0.1:8787/health", timeout=2).read()' \
  >/dev/null
for _attempt in {1..40}; do
  [[ "$(docker inspect --format '{{.State.Health.Status}}' lute_portal_auth)" == healthy ]] && break
  sleep 1
done
[[ "$(docker inspect --format '{{.Image}}' lute_portal_auth)" == "$ROLLBACK_IMAGE" ]]
[[ "$(docker inspect --format '{{.State.Running}}' lute_portal_auth)" == true ]]
[[ "$(docker inspect --format '{{.State.Health.Status}}' lute_portal_auth)" == healthy ]]
[[ "$(docker exec lute_portal_auth sha256sum /app/app.py | cut -d' ' -f1)" == "$EXPECTED_ROLLBACK_SOURCE" ]]
printf '{"portal_rolled_back":true,"health_probe_scope":"inside-container-loopback","base_image_id":"%s","rollback_image_id":"%s","source_sha256":"%s","writable_layer_baseline_restored":true}\n' \
  "$EXPECTED_BASE_IMAGE" "$ROLLBACK_IMAGE" "$EXPECTED_ROLLBACK_SOURCE"
