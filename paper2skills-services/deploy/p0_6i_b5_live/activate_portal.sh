#!/usr/bin/env bash
set -euo pipefail

RELEASE=/opt/paper2skills/releases/p0-6i-b5-20260814T102750Z
CONTEXT="$RELEASE/portal-context"
BASE=/opt/ai-video/deploy/lighthouse/docker-compose.prod.yml
OVERRIDE="$RELEASE/scripts/portal-compose.override.yml"
IDENTITY=/opt/paper2skills/identity/portal
HTPASSWD=/opt/ai-video/deploy/lighthouse/landing/.portal.htpasswd
IMAGE_TAG=p2s-portal-auth:p0-6i-b5-20260814T102750Z
PREFLIGHT_CONTAINER=p2s_b5_portal_preflight_20260814

[[ "${P2S_B5_PORTAL_ACTIVATION_GATE:-}" == "P0-6I-B5-PORTAL-ACTIVATE-AUTHORIZED" ]] || { echo "portal activation not authorized" >&2; exit 64; }
[[ -d "$CONTEXT" && ! -L "$CONTEXT" && -f "$OVERRIDE" && -f "$BASE" ]] || { echo "portal release inputs unavailable" >&2; exit 65; }
[[ "$(sha256sum "$CONTEXT/portal_app.candidate.py" | cut -d' ' -f1)" == "86313d5edeb7ad46a9a9d774d024eb5faed955ac9400f1cc5941b94804b75d04" ]] || { echo "portal source candidate drift" >&2; exit 66; }
[[ "$(sha256sum "$CONTEXT/Dockerfile" | cut -d' ' -f1)" == "882f4798f7f85a9cfc12f716958cbb31989ef3903b287e118b454c447d73bc2b" ]] || { echo "portal Dockerfile drift" >&2; exit 67; }
for name in portal-session-secret.txt portal-private-keys.json subject-keys.json role-directory.json; do
  sudo test -f "$IDENTITY/$name" || { echo "missing Portal identity material: $name" >&2; exit 68; }
done
[[ "$(docker inspect --format '{{.Image}}' lute_portal_auth)" == "sha256:dc2d916113703f57da1cf93ba806cd482dce98f6821b70d1cb5aa036f2553c65" ]] || { echo "active Portal image drift" >&2; exit 69; }
if docker container inspect "$PREFLIGHT_CONTAINER" >/dev/null 2>&1; then
  echo "preflight container name collision" >&2
  exit 70
fi

docker build --network=none --pull=false -t "$IMAGE_TAG" "$CONTEXT"
[[ "$(docker image inspect --format '{{index .Config.Labels "org.paper2skills.gate"}}' "$IMAGE_TAG")" == "p0-6i-b5-authorized-canary" ]]
[[ "$(docker run --rm --entrypoint sha256sum "$IMAGE_TAG" /app/app.py | cut -d' ' -f1)" == "86313d5edeb7ad46a9a9d774d024eb5faed955ac9400f1cc5941b94804b75d04" ]]

cleanup_preflight() {
  docker rm -f "$PREFLIGHT_CONTAINER" >/dev/null 2>&1 || true
}
trap cleanup_preflight EXIT
docker run -d --name "$PREFLIGHT_CONTAINER" \
  --network lighthouse_ai_video_net \
  --read-only --tmpfs /tmp:rw,noexec,nosuid,size=16m \
  -p 127.0.0.1:28887:8787 \
  -e PORTAL_SESSION_SECRET= \
  -e PORTAL_SESSION_SECRET_FILE=/run/p2s-identity/portal-session-secret.txt \
  -e PORTAL_IDENTITY_PRIVATE_KEYS_FILE=/run/p2s-identity/portal-private-keys.json \
  -e PORTAL_IDENTITY_SUBJECT_KEYS_FILE=/run/p2s-identity/subject-keys.json \
  -e PORTAL_IDENTITY_ROLE_DIRECTORY_FILE=/run/p2s-identity/role-directory.json \
  -v "$IDENTITY:/run/p2s-identity:ro" \
  -v "$HTPASSWD:/app/.portal.htpasswd:ro" \
  "$IMAGE_TAG" >/dev/null
for _attempt in {1..30}; do
  if curl -fsS --max-time 2 http://127.0.0.1:28887/health >/dev/null; then break; fi
  sleep 1
done
curl -fsS --max-time 2 http://127.0.0.1:28887/health >/dev/null
cleanup_preflight
trap - EXIT

docker compose \
  --project-directory /opt/ai-video/deploy/lighthouse \
  -f "$BASE" -f "$OVERRIDE" \
  config --quiet
docker compose \
  --project-directory /opt/ai-video/deploy/lighthouse \
  -f "$BASE" -f "$OVERRIDE" \
  up -d --no-deps --force-recreate portal_auth
for _attempt in {1..30}; do
  if docker exec lute_portal_auth python -c 'import urllib.request; urllib.request.urlopen("http://127.0.0.1:8787/health", timeout=2).read()' >/dev/null 2>&1; then break; fi
  sleep 1
done
docker exec lute_portal_auth python -c 'import urllib.request; urllib.request.urlopen("http://127.0.0.1:8787/health", timeout=2).read()' >/dev/null
[[ "$(docker inspect --format '{{.Image}}' lute_portal_auth)" == "$(docker image inspect --format '{{.Id}}' "$IMAGE_TAG")" ]]
[[ "$(docker inspect --format '{{.State.Running}}' lute_portal_auth)" == true ]]
[[ "$(docker inspect --format '{{.State.Health.Status}}' lute_portal_auth)" == healthy ]]
[[ "$(docker exec lute_portal_auth sha256sum /app/app.py | cut -d' ' -f1)" == "86313d5edeb7ad46a9a9d774d024eb5faed955ac9400f1cc5941b94804b75d04" ]]
[[ "$(docker inspect --format '{{range .Config.Env}}{{println .}}{{end}}' lute_portal_auth | awk -F= '$1=="PORTAL_SESSION_SECRET"{print length($2)}')" == 0 ]]
printf '{"portal_activated":true,"preflight_passed":true,"session_env_secret_removed":true,"source_sha256":"86313d5edeb7ad46a9a9d774d024eb5faed955ac9400f1cc5941b94804b75d04"}\n'
