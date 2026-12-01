#!/usr/bin/env bash
set -euo pipefail

B5_RELEASE=/opt/paper2skills/releases/p0-6i-b5-20260814T102750Z
BASE=/opt/ai-video/deploy/lighthouse/docker-compose.prod.yml
OVERRIDE="$B5_RELEASE/scripts/portal-compose.override.yml"
IDENTITY=/opt/paper2skills/identity/portal
HTPASSWD=/opt/ai-video/deploy/lighthouse/landing/.portal.htpasswd
CANDIDATE_TAG=p2s-portal-auth:p0-6i-b5-20260814T102750Z
EXPECTED_ROLLBACK_SOURCE=d5ba39a919c51d0bbc92289c27cd51951f8c290ae8416e4d6b293d170e449f2c
EXPECTED_CANDIDATE_SOURCE=86313d5edeb7ad46a9a9d774d024eb5faed955ac9400f1cc5941b94804b75d04
PREFLIGHT_CONTAINER=p2s_b6_portal_reactivate_preflight_20260814

[[ "${P2S_B6_PORTAL_REACTIVATION_GATE:-}" == "P0-6I-B6-PORTAL-REACTIVATE-AUTHORIZED" ]] || {
  echo "Portal B6 reactivation not authorized" >&2
  exit 64
}
[[ -f "$BASE" && -f "$OVERRIDE" ]] || { echo "Portal activation compose inputs unavailable" >&2; exit 65; }
[[ "$(docker exec lute_portal_auth sha256sum /app/app.py | cut -d' ' -f1)" == "$EXPECTED_ROLLBACK_SOURCE" ]] || {
  echo "active Portal rollback source drift" >&2
  exit 66
}
docker image inspect "$CANDIDATE_TAG" >/dev/null
[[ "$(docker run --rm --entrypoint sha256sum "$CANDIDATE_TAG" /app/app.py | cut -d' ' -f1)" == "$EXPECTED_CANDIDATE_SOURCE" ]]
for name in portal-session-secret.txt portal-private-keys.json subject-keys.json role-directory.json; do
  sudo test -f "$IDENTITY/$name" || { echo "missing Portal identity material: $name" >&2; exit 67; }
done
if docker container inspect "$PREFLIGHT_CONTAINER" >/dev/null 2>&1; then
  echo "preflight container name collision" >&2
  exit 68
fi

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
  "$CANDIDATE_TAG" >/dev/null
for _attempt in {1..30}; do
  if curl -fsS --max-time 2 http://127.0.0.1:28887/health >/dev/null; then break; fi
  sleep 1
done
curl -fsS --max-time 2 http://127.0.0.1:28887/health >/dev/null
cleanup_preflight
trap - EXIT

docker compose --project-directory /opt/ai-video/deploy/lighthouse -f "$BASE" -f "$OVERRIDE" config --quiet
docker compose --project-directory /opt/ai-video/deploy/lighthouse -f "$BASE" -f "$OVERRIDE" \
  up -d --no-deps --force-recreate portal_auth
for _attempt in {1..40}; do
  if docker exec lute_portal_auth python -c \
      'import urllib.request; urllib.request.urlopen("http://127.0.0.1:8787/health", timeout=2).read()' \
      >/dev/null 2>&1 \
      && [[ "$(docker inspect --format '{{.State.Health.Status}}' lute_portal_auth)" == healthy ]]; then
    break
  fi
  sleep 1
done
CANDIDATE_IMAGE="$(docker image inspect --format '{{.Id}}' "$CANDIDATE_TAG")"
[[ "$(docker inspect --format '{{.Image}}' lute_portal_auth)" == "$CANDIDATE_IMAGE" ]]
[[ "$(docker inspect --format '{{.State.Running}}' lute_portal_auth)" == true ]]
[[ "$(docker inspect --format '{{.State.Health.Status}}' lute_portal_auth)" == healthy ]]
[[ "$(docker exec lute_portal_auth sha256sum /app/app.py | cut -d' ' -f1)" == "$EXPECTED_CANDIDATE_SOURCE" ]]
[[ "$(docker inspect --format '{{range .Config.Env}}{{println .}}{{end}}' lute_portal_auth | awk -F= '$1=="PORTAL_SESSION_SECRET"{print length($2)}')" == 0 ]]
printf '{"portal_reactivated":true,"preflight_passed":true,"health_converged":true,"candidate_image_id":"%s","source_sha256":"%s"}\n' \
  "$CANDIDATE_IMAGE" "$EXPECTED_CANDIDATE_SOURCE"
