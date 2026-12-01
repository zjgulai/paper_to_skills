#!/usr/bin/env bash
set -euo pipefail

: "${P2S_B3_STAGE_GATE:?Set P2S_B3_STAGE_GATE=P0-6I-B3-STAGE-ONLY}"
: "${P2S_B3_STAGE_ROOT:?Set the exact P0-6I-B3 staging directory}"
[[ "$P2S_B3_STAGE_GATE" == "P0-6I-B3-STAGE-ONLY" ]] || { echo "stage gate not authorized" >&2; exit 64; }
[[ "$P2S_B3_STAGE_ROOT" == /opt/paper2skills/staging/p0-6i-b3-* ]] || { echo "unexpected stage root" >&2; exit 65; }
[[ -d "$P2S_B3_STAGE_ROOT" && ! -L "$P2S_B3_STAGE_ROOT" ]] || { echo "stage root unavailable" >&2; exit 66; }

P2S_B3_RUNTIME="$P2S_B3_STAGE_ROOT/runtime"
P2S_B3_LOGS="$P2S_B3_STAGE_ROOT/logs"
P2S_B3_RECEIPTS="$P2S_B3_STAGE_ROOT/receipts"
P2S_B3_SERVICE="$P2S_B3_STAGE_ROOT/service"
P2S_B3_PORTAL="$P2S_B3_STAGE_ROOT/portal"
P2S_B3_HARNESS="$P2S_B3_STAGE_ROOT/harness"
P2S_B3_NGINX_NAME="p2s_b3_nginx_20260814"
P2S_B3_PORTAL_PID=""
P2S_B3_SERVICE_PID=""
P2S_B3_NGINX_ID=""

mkdir -p "$P2S_B3_LOGS" "$P2S_B3_RECEIPTS"
chmod 700 "$P2S_B3_LOGS" "$P2S_B3_RECEIPTS"

cleanup() {
  set +e
  if [[ -n "$P2S_B3_NGINX_ID" ]]; then
    P2S_B3_OBSERVED_ID="$(docker inspect --format '{{.Id}}' "$P2S_B3_NGINX_NAME" 2>/dev/null)"
    if [[ "$P2S_B3_OBSERVED_ID" == "$P2S_B3_NGINX_ID" ]]; then
      docker stop --time 5 "$P2S_B3_NGINX_NAME" >/dev/null
    fi
  fi
  for P2S_B3_PID in "$P2S_B3_SERVICE_PID" "$P2S_B3_PORTAL_PID"; do
    [[ "$P2S_B3_PID" =~ ^[0-9]+$ ]] || continue
    if [[ -r "/proc/$P2S_B3_PID/cmdline" ]] && tr '\0' ' ' <"/proc/$P2S_B3_PID/cmdline" | grep -Fq "$P2S_B3_STAGE_ROOT"; then
      kill "$P2S_B3_PID" 2>/dev/null
      for _P2S_B3_WAIT in 1 2 3 4 5; do
        kill -0 "$P2S_B3_PID" 2>/dev/null || break
        sleep 1
      done
    fi
  done
  for P2S_B3_SECRET_NAME in \
    portal-private-keys.json p2s-public-keys.json subject-key.json \
    role-directory.json portal-session-secret.txt fixture-summary.json \
    replay.db replay.db-journal app.db app.db-journal; do
    [[ ! -e "$P2S_B3_RUNTIME/$P2S_B3_SECRET_NAME" ]] || rm -f -- "$P2S_B3_RUNTIME/$P2S_B3_SECRET_NAME"
  done
  rmdir "$P2S_B3_RUNTIME" 2>/dev/null || true
  {
    if docker inspect "$P2S_B3_NGINX_NAME" >/dev/null 2>&1; then
      echo "temporary_nginx_removed=false"
    else
      echo "temporary_nginx_removed=true"
    fi
    for P2S_B3_PORT in 28765 28787 28081; do
      if ss -ltnH "sport = :$P2S_B3_PORT" | grep -q .; then
        echo "port_${P2S_B3_PORT}_free=false"
      else
        echo "port_${P2S_B3_PORT}_free=true"
      fi
    done
    if [[ -d "$P2S_B3_RUNTIME" ]]; then
      echo "secret_runtime_removed=false"
    else
      echo "secret_runtime_removed=true"
    fi
  } >"$P2S_B3_RECEIPTS/cleanup.txt"
}
trap cleanup EXIT

for P2S_B3_PORT in 28765 28787 28081; do
  if ss -ltnH "sport = :$P2S_B3_PORT" | grep -q .; then
    echo "required stage port occupied: $P2S_B3_PORT" >&2
    exit 67
  fi
done
if docker inspect "$P2S_B3_NGINX_NAME" >/dev/null 2>&1; then
  echo "temporary container name already exists" >&2
  exit 68
fi

P2S_B3_CONTAINER_SET_BEFORE="$(docker ps -a --no-trunc --format '{{.ID}} {{.Names}} {{.Image}}' | sort | sha256sum | awk '{print $1}')"
printf '%s\n' "$P2S_B3_CONTAINER_SET_BEFORE" >"$P2S_B3_RECEIPTS/container-set-before.sha256"

PYTHONPATH="$P2S_B3_SERVICE:$P2S_B3_PORTAL" /usr/bin/python3 \
  "$P2S_B3_HARNESS/build_stage_fixtures.py" --runtime-root "$P2S_B3_RUNTIME" \
  >"$P2S_B3_RECEIPTS/fixture-build.json"

nohup env \
  P2S_B3_STAGE_ROOT="$P2S_B3_STAGE_ROOT" \
  P2S_B3_PORTAL_PORT=28787 \
  PYTHONPATH="$P2S_B3_SERVICE:$P2S_B3_PORTAL" \
  /usr/bin/python3 "$P2S_B3_HARNESS/portal_stage_app.py" \
  >"$P2S_B3_LOGS/portal.log" 2>&1 &
P2S_B3_PORTAL_PID="$!"

nohup env \
  P2S_B3_STAGE_ROOT="$P2S_B3_STAGE_ROOT" \
  P2S_IDENTITY_MODE=portal_assertion_v2 \
  P2S_PORTAL_PUBLIC_KEYS_FILE="$P2S_B3_RUNTIME/p2s-public-keys.json" \
  P2S_ROLE_DIRECTORY_PATH="$P2S_B3_RUNTIME/role-directory.json" \
  P2S_PORTAL_REPLAY_DB_PATH="$P2S_B3_RUNTIME/replay.db" \
  P2S_PORTAL_ASSERTION_AUDIENCE=paper2skills \
  P2S_PORTAL_ASSERTION_ISSUER=lute-portal \
  P2S_CAPABILITY_TRUTH_PATH="$P2S_B3_SERVICE/capabilities.json" \
  P2S_DB_PATH="$P2S_B3_RUNTIME/app.db" \
  P2S_RETENTION_MUTATION_ENABLED=0 \
  PYTHONPATH="$P2S_B3_HARNESS:$P2S_B3_SERVICE" \
  /home/ubuntu/.local/bin/uvicorn p2s_stage_app:app \
  --app-dir "$P2S_B3_HARNESS" --host 127.0.0.1 --port 28765 --workers 2 --no-access-log \
  >"$P2S_B3_LOGS/p2s.log" 2>&1 &
P2S_B3_SERVICE_PID="$!"

for _P2S_B3_WAIT in $(seq 1 30); do
  if curl --silent --show-error --fail http://127.0.0.1:28787/health >/dev/null \
    && curl --silent --show-error --fail http://127.0.0.1:28765/api/capabilities >/dev/null; then
    break
  fi
  sleep 1
done
curl --silent --show-error --fail http://127.0.0.1:28787/health >/dev/null
curl --silent --show-error --fail http://127.0.0.1:28765/api/capabilities >/dev/null

docker run --rm --pull=never --network none --read-only --tmpfs /tmp:rw,noexec,nosuid,size=16m \
  --user 101:101 \
  --volume "$P2S_B3_HARNESS/nginx.stage.conf:/etc/nginx/nginx.conf:ro" \
  --entrypoint nginx nginx:alpine -t -c /etc/nginx/nginx.conf \
  >"$P2S_B3_RECEIPTS/nginx-syntax.txt" 2>&1

P2S_B3_NGINX_ID="$(docker run --detach --rm --pull=never \
  --name "$P2S_B3_NGINX_NAME" --network host --read-only \
  --tmpfs /tmp:rw,noexec,nosuid,size=16m --user 101:101 \
  --volume "$P2S_B3_HARNESS/nginx.stage.conf:/etc/nginx/nginx.conf:ro" \
  --entrypoint nginx nginx:alpine -g 'daemon off;' -c /etc/nginx/nginx.conf)"

for _P2S_B3_WAIT in $(seq 1 20); do
  if curl --silent --show-error --fail -H 'Host: skills.lute-tlz-dddd.top' \
    http://127.0.0.1:28081/health >/dev/null; then
    break
  fi
  sleep 1
done
curl --silent --show-error --fail -H 'Host: skills.lute-tlz-dddd.top' \
  http://127.0.0.1:28081/health >/dev/null

P2S_B3_STAGE_ROOT="$P2S_B3_STAGE_ROOT" /usr/bin/python3 \
  "$P2S_B3_HARNESS/run_stage_matrix.py" \
  >"$P2S_B3_RECEIPTS/runtime-matrix.json"

/usr/bin/python3 - <<'PY' >"$P2S_B3_RECEIPTS/replay-store.json"
import json
import os
import sqlite3
from pathlib import Path
root = Path(os.environ["P2S_B3_STAGE_ROOT"])
with sqlite3.connect(root / "runtime/replay.db") as connection:
    count = connection.execute("SELECT count(*) FROM portal_assertion_replay").fetchone()[0]
print(json.dumps({"row_count": count, "secret_fields_read": False}))
PY

P2S_B3_CONTAINER_SET_DURING="$(docker ps -a --no-trunc --format '{{.ID}} {{.Names}} {{.Image}}' | grep -v " $P2S_B3_NGINX_NAME " | sort | sha256sum | awk '{print $1}')"
[[ "$P2S_B3_CONTAINER_SET_DURING" == "$P2S_B3_CONTAINER_SET_BEFORE" ]] || {
  echo "unrelated Docker container set drifted during gate" >&2
  exit 69
}

printf '%s\n' \
  "portal_pid=$P2S_B3_PORTAL_PID" \
  "service_master_pid=$P2S_B3_SERVICE_PID" \
  "nginx_container_id=$P2S_B3_NGINX_ID" \
  "synthetic_only=true" \
  >"$P2S_B3_RECEIPTS/runtime-units.txt"

echo "P0-6I-B3 stage matrix PASS"
