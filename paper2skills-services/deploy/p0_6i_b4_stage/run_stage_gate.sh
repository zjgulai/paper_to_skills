#!/usr/bin/env bash
set -euo pipefail

: "${P2S_B4_STAGE_GATE:?Set P2S_B4_STAGE_GATE=P0-6I-B4-STAGE-ONLY}"
: "${P2S_B4_STAGE_ROOT:?Set the exact P0-6I-B4 staging directory}"
[[ "$P2S_B4_STAGE_GATE" == "P0-6I-B4-STAGE-ONLY" ]] || { echo "stage gate not authorized" >&2; exit 64; }
[[ "$P2S_B4_STAGE_ROOT" == /opt/paper2skills/staging/p0-6i-b4-* ]] || { echo "unexpected stage root" >&2; exit 65; }
[[ -d "$P2S_B4_STAGE_ROOT" && ! -L "$P2S_B4_STAGE_ROOT" ]] || { echo "stage root unavailable" >&2; exit 66; }

P2S_B4_RUNTIME="$P2S_B4_STAGE_ROOT/runtime"
P2S_B4_LOGS="$P2S_B4_STAGE_ROOT/logs"
P2S_B4_RECEIPTS="$P2S_B4_STAGE_ROOT/receipts"
P2S_B4_HARNESS="$P2S_B4_STAGE_ROOT/harness"
P2S_B4_SERVICE="$P2S_B4_STAGE_ROOT/service"
P2S_B4_PORTAL_BUILD="$P2S_B4_STAGE_ROOT/portal-build"
P2S_B4_PORTAL_TAG="p2s-portal-auth:p0-6i-b4-20260814"
P2S_B4_PORTAL_NAME="p2s_b4_portal_20260814"
P2S_B4_NGINX_NAME="p2s_b4_nginx_20260814"
P2S_B4_PORTAL_ID=""
P2S_B4_NGINX_ID=""
P2S_B4_SERVICE_PID=""

mkdir -p "$P2S_B4_RUNTIME" "$P2S_B4_LOGS" "$P2S_B4_RECEIPTS"
chmod 700 "$P2S_B4_RUNTIME" "$P2S_B4_LOGS" "$P2S_B4_RECEIPTS"

cleanup() {
  set +e
  for pair in "$P2S_B4_NGINX_NAME:$P2S_B4_NGINX_ID" "$P2S_B4_PORTAL_NAME:$P2S_B4_PORTAL_ID"; do
    P2S_B4_NAME="${pair%%:*}"
    P2S_B4_EXPECTED="${pair#*:}"
    P2S_B4_OBSERVED="$(docker inspect --format '{{.Id}}' "$P2S_B4_NAME" 2>/dev/null)"
    if [[ -n "$P2S_B4_EXPECTED" && "$P2S_B4_OBSERVED" == "$P2S_B4_EXPECTED" ]]; then
      docker logs "$P2S_B4_NAME" >"$P2S_B4_LOGS/$P2S_B4_NAME.log" 2>&1 || true
      docker stop --time 5 "$P2S_B4_NAME" >/dev/null
      docker rm "$P2S_B4_NAME" >/dev/null 2>&1 || true
    fi
  done
  if [[ "$P2S_B4_SERVICE_PID" =~ ^[0-9]+$ ]] \
      && [[ -r "/proc/$P2S_B4_SERVICE_PID/cmdline" ]] \
      && tr '\0' ' ' <"/proc/$P2S_B4_SERVICE_PID/cmdline" | grep -Fq "$P2S_B4_STAGE_ROOT"; then
    kill "$P2S_B4_SERVICE_PID" 2>/dev/null
    for _P2S_B4_WAIT in 1 2 3 4 5; do
      kill -0 "$P2S_B4_SERVICE_PID" 2>/dev/null || break
      sleep 1
    done
  fi
  P2S_B4_IMAGE_GATE="$(docker image inspect --format '{{index .Config.Labels "org.paper2skills.gate"}}' "$P2S_B4_PORTAL_TAG" 2>/dev/null)"
  if [[ "$P2S_B4_IMAGE_GATE" == "p0-6i-b4-stage-only" ]]; then
    docker image rm "$P2S_B4_PORTAL_TAG" >/dev/null
  fi
  for name in \
    portal-private-keys.json p2s-public-keys.json subject-keys.json \
    role-directory.json portal-session-secret.txt fixture-summary.json \
    .portal.htpasswd replay.db replay.db-journal replay.db-shm replay.db-wal \
    app.db app.db-journal app.db-shm app.db-wal; do
    [[ ! -e "$P2S_B4_RUNTIME/$name" ]] || rm -f -- "$P2S_B4_RUNTIME/$name"
  done
  rmdir "$P2S_B4_RUNTIME" 2>/dev/null || true
  {
    for name in "$P2S_B4_PORTAL_NAME" "$P2S_B4_NGINX_NAME"; do
      if docker inspect "$name" >/dev/null 2>&1; then
        echo "container_${name}_removed=false"
      else
        echo "container_${name}_removed=true"
      fi
    done
    if docker image inspect "$P2S_B4_PORTAL_TAG" >/dev/null 2>&1; then
      echo "candidate_image_removed=false"
    else
      echo "candidate_image_removed=true"
    fi
    for port in 28865 28887 28082; do
      if ss -ltnH "sport = :$port" | grep -q .; then
        echo "port_${port}_free=false"
      else
        echo "port_${port}_free=true"
      fi
    done
    if [[ -d "$P2S_B4_RUNTIME" ]]; then
      echo "secret_runtime_removed=false"
    else
      echo "secret_runtime_removed=true"
    fi
  } >"$P2S_B4_RECEIPTS/cleanup.txt"
}
trap cleanup EXIT

for port in 28865 28887 28082; do
  if ss -ltnH "sport = :$port" | grep -q .; then
    echo "required stage port occupied: $port" >&2
    exit 67
  fi
done
for name in "$P2S_B4_PORTAL_NAME" "$P2S_B4_NGINX_NAME"; do
  if docker inspect "$name" >/dev/null 2>&1; then
    echo "temporary container name already exists: $name" >&2
    exit 68
  fi
done
if docker image inspect "$P2S_B4_PORTAL_TAG" >/dev/null 2>&1; then
  echo "temporary image tag already exists" >&2
  exit 69
fi

/usr/bin/python3 "$P2S_B4_HARNESS/verify_and_extract_service.py" \
  --stage-root "$P2S_B4_STAGE_ROOT"
PYTHONPATH="$P2S_B4_SERVICE" /usr/bin/python3 \
  "$P2S_B4_HARNESS/build_stage_fixtures.py" --runtime-root "$P2S_B4_RUNTIME" \
  >"$P2S_B4_RECEIPTS/fixture-build.json"

DOCKER_BUILDKIT=1 docker build --pull=false --network=none \
  --tag "$P2S_B4_PORTAL_TAG" "$P2S_B4_PORTAL_BUILD" \
  >"$P2S_B4_LOGS/portal-image-build.log" 2>&1
P2S_B4_IMAGE_ID="$(docker image inspect --format '{{.Id}}' "$P2S_B4_PORTAL_TAG")"
[[ "$(docker image inspect --format '{{index .Config.Labels "org.paper2skills.gate"}}' "$P2S_B4_PORTAL_TAG")" == "p0-6i-b4-stage-only" ]]

docker run --rm --pull=never --network none \
  --user "$(id -u):$(id -g)" \
  --volume "$P2S_B4_RUNTIME:/run/p2s" \
  --entrypoint python "$P2S_B4_PORTAL_TAG" -c \
  'from passlib.apache import HtpasswdFile; p="/run/p2s/.portal.htpasswd"; f=HtpasswdFile(new=True); [f.set_password(e, "B4Synthetic-Only!") for e in ("member@example.invalid", "pilot@example.invalid", "replay@example.invalid", "conflict@example.invalid", "unmapped@example.invalid")]; f.save(p)' \
  >/dev/null
chmod 600 "$P2S_B4_RUNTIME/.portal.htpasswd"

P2S_B4_PORTAL_ID="$(docker run --detach --pull=never \
  --name "$P2S_B4_PORTAL_NAME" --network host --read-only \
  --user "$(id -u):$(id -g)" \
  --cap-drop ALL --security-opt no-new-privileges \
  --tmpfs /tmp:rw,noexec,nosuid,size=16m \
  --volume "$P2S_B4_RUNTIME:/run/p2s:ro" \
  --env PORT=28887 \
  --env PORTAL_HTPASSWD_PATH=/run/p2s/.portal.htpasswd \
  --env PORTAL_SESSION_SECRET_FILE=/run/p2s/portal-session-secret.txt \
  --env PORTAL_IDENTITY_PRIVATE_KEYS_FILE=/run/p2s/portal-private-keys.json \
  --env PORTAL_IDENTITY_ROLE_DIRECTORY_FILE=/run/p2s/role-directory.json \
  --env PORTAL_IDENTITY_SUBJECT_KEYS_FILE=/run/p2s/subject-keys.json \
  "$P2S_B4_PORTAL_TAG")"

nohup env \
  P2S_IDENTITY_MODE=portal_assertion_v2 \
  P2S_PORTAL_PUBLIC_KEYS_FILE="$P2S_B4_RUNTIME/p2s-public-keys.json" \
  P2S_ROLE_DIRECTORY_PATH="$P2S_B4_RUNTIME/role-directory.json" \
  P2S_PORTAL_REPLAY_DB_PATH="$P2S_B4_RUNTIME/replay.db" \
  P2S_PORTAL_ASSERTION_AUDIENCE=paper2skills \
  P2S_PORTAL_ASSERTION_ISSUER=lute-portal \
  P2S_CAPABILITY_TRUTH_PATH="$P2S_B4_SERVICE/capabilities.json" \
  P2S_DB_PATH="$P2S_B4_RUNTIME/app.db" \
  P2S_RETENTION_MUTATION_ENABLED=0 \
  PYTHONPATH="$P2S_B4_HARNESS:$P2S_B4_SERVICE" \
  /home/ubuntu/.local/bin/uvicorn p2s_stage_app:app \
  --app-dir "$P2S_B4_HARNESS" --host 127.0.0.1 --port 28865 --workers 2 --no-access-log \
  >"$P2S_B4_LOGS/p2s.log" 2>&1 &
P2S_B4_SERVICE_PID="$!"

for _P2S_B4_WAIT in $(seq 1 30); do
  if curl --silent --show-error --fail http://127.0.0.1:28887/health >/dev/null \
      && curl --silent --show-error --fail http://127.0.0.1:28865/api/capabilities >/dev/null; then
    break
  fi
  sleep 1
done
curl --silent --show-error --fail http://127.0.0.1:28887/health >/dev/null
curl --silent --show-error --fail http://127.0.0.1:28865/api/capabilities >/dev/null

P2S_B4_STAGE_ROOT="$P2S_B4_STAGE_ROOT" \
  "$P2S_B4_HARNESS/run_skills_candidate_syntax.sh" \
  >"$P2S_B4_RECEIPTS/skills-nginx-syntax.txt" 2>&1

docker run --rm --pull=never --network none --read-only \
  --tmpfs /tmp:rw,noexec,nosuid,size=16m --user 101:101 \
  --volume "$P2S_B4_HARNESS/nginx.stage.conf:/etc/nginx/nginx.conf:ro" \
  --entrypoint nginx nginx:alpine -t -c /etc/nginx/nginx.conf \
  >"$P2S_B4_RECEIPTS/stage-nginx-syntax.txt" 2>&1
P2S_B4_NGINX_ID="$(docker run --detach --rm --pull=never \
  --name "$P2S_B4_NGINX_NAME" --network host --read-only \
  --tmpfs /tmp:rw,noexec,nosuid,size=16m --user 101:101 \
  --volume "$P2S_B4_HARNESS/nginx.stage.conf:/etc/nginx/nginx.conf:ro" \
  --entrypoint nginx nginx:alpine -g 'daemon off;' -c /etc/nginx/nginx.conf)"
for _P2S_B4_WAIT in $(seq 1 20); do
  if curl --silent --show-error --fail -H 'Host: skills.lute-tlz-dddd.top' \
      http://127.0.0.1:28082/health >/dev/null; then
    break
  fi
  sleep 1
done
curl --silent --show-error --fail -H 'Host: skills.lute-tlz-dddd.top' \
  http://127.0.0.1:28082/health >/dev/null

/usr/bin/python3 "$P2S_B4_HARNESS/run_runtime_matrix.py" \
  >"$P2S_B4_RECEIPTS/runtime-matrix.json"
/usr/bin/python3 "$P2S_B4_HARNESS/preflight_rollback_units.py" \
  --stage-root "$P2S_B4_STAGE_ROOT" \
  --portal-candidate-image "$P2S_B4_PORTAL_TAG" \
  >"$P2S_B4_RECEIPTS/rollback-preflight.stdout.json"

docker exec "$P2S_B4_PORTAL_NAME" python -c \
  'import cryptography, hashlib, pathlib; print("cryptography=" + cryptography.__version__); print("app_sha256=" + hashlib.sha256(pathlib.Path("/app/app.py").read_bytes()).hexdigest()); print("fastapi_runtime_required=false")' \
  >"$P2S_B4_RECEIPTS/portal-runtime.txt"
printf '%s\n' \
  "candidate_image_id=$P2S_B4_IMAGE_ID" \
  "base_image_id=sha256:dc2d916113703f57da1cf93ba806cd482dce98f6821b70d1cb5aa036f2553c65" \
  "build_network=none" \
  "synthetic_only=true" \
  "production_applied=false" \
  >"$P2S_B4_RECEIPTS/portal-image.txt"

cleanup
trap - EXIT
/usr/bin/python3 "$P2S_B4_HARNESS/capture_active_state.py" \
  --output "$P2S_B4_RECEIPTS/ACTIVE_STATE_AFTER.json"
/usr/bin/python3 "$P2S_B4_HARNESS/compare_active_state.py" \
  --before "$P2S_B4_RECEIPTS/ACTIVE_STATE_BEFORE.json" \
  --after "$P2S_B4_RECEIPTS/ACTIVE_STATE_AFTER.json" \
  --output "$P2S_B4_RECEIPTS/ZERO_DRIFT.json"

echo "P0-6I-B4 stage gate PASS"
