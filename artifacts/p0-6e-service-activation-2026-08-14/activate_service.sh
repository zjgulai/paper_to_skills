#!/usr/bin/env bash
set -Eeuo pipefail

: "${P2S_LIVE_GATE:?Set P2S_LIVE_GATE=P0-6E-SERVICE-ACTIVATE-AUTHORIZED}"
[[ "$P2S_LIVE_GATE" == "P0-6E-SERVICE-ACTIVATE-AUTHORIZED" ]] || { echo "activation not authorized" >&2; exit 64; }

STAGE="/opt/paper2skills/staging/p0-6e-20260814T100042+0800"
CANDIDATE="$STAGE/service-candidate"
BACKUP="/opt/paper2skills/backups/p0-6e-20260814T100042+0800"
DROP_IN="/etc/systemd/system/p2s-service.service.d/p0-6c-identity.conf"
ROLLBACK="$STAGE/rollback_service.sh"
MUTATION_STARTED=0

on_error() {
  local status=$?
  trap - ERR
  if [[ "$MUTATION_STARTED" -eq 1 ]]; then
    echo "activation failed; starting exact service rollback" >&2
    if ! P2S_LIVE_GATE=P0-6E-ROLLBACK-AUTHORIZED P2S_SERVICE_BACKUP_DIR="$BACKUP" "$ROLLBACK"; then
      echo "automatic rollback failed" >&2
      exit 70
    fi
    echo "automatic rollback completed" >&2
  fi
  exit "$status"
}
trap on_error ERR

[[ -f "$STAGE/SERVICE_PREFLIGHT.json" ]] || exit 65
[[ -f "$BACKUP/BACKUP_SHA256SUMS" ]] || exit 66
(
  cd "$BACKUP"
  sha256sum -c BACKUP_SHA256SUMS
)
[[ "$(sha256sum /opt/paper2skills/service/app.py | awk '{print $1}')" == "5ceda964f1a368ec1fe43d3f3d85ae49f2d16fd9a3295bac82b4ad0940e32900" ]] || exit 67
[[ "$(sha256sum /opt/paper2skills/service/feishu_oauth.py | awk '{print $1}')" == "4a091650a92d197c715d011ef48dc0fe7a8338b3a18a2ce11520409941688b3d" ]] || exit 68
[[ "$(sha256sum /opt/paper2skills/service/reports.db | awk '{print $1}')" == "3ee9950a405a9083a012f0f9bd94184963feb6dee4393f3a493c0cdc2f33702b" ]] || exit 69
[[ ! -e /opt/paper2skills/service/capabilities.json ]] || exit 71
sudo test ! -e "$DROP_IN" || exit 72
[[ "$(sha256sum "$CANDIDATE/app.py" | awk '{print $1}')" == "1663c6f921a7df9234be27ff8a5256ec542da0b63d498d6aa20ea171af22915d" ]] || exit 73
[[ "$(sha256sum "$CANDIDATE/capabilities.json" | awk '{print $1}')" == "27caf1936c9b4b2a8995b530954f1c55807aa3f2ac16b87594483f548c6a4068" ]] || exit 74
[[ "$(sha256sum "$CANDIDATE/feishu_oauth.py" | awk '{print $1}')" == "cab7dc89ffe40420bf2aab00cfedc73a2ee7dcc70f8bc1bf7950f1c039173790" ]] || exit 75
[[ "$(sha256sum "$CANDIDATE/p0-6c-identity.conf" | awk '{print $1}')" == "616e1c060841a900e59e97f6fdee5e7f88e34859871bed43412b8448bff7babd" ]] || exit 76
systemctl is-active --quiet p2s-service.service

MUTATION_STARTED=1
sudo install -o ubuntu -g ubuntu -m 0644 "$CANDIDATE/app.py" /opt/paper2skills/service/app.py
sudo install -o ubuntu -g ubuntu -m 0644 "$CANDIDATE/feishu_oauth.py" /opt/paper2skills/service/feishu_oauth.py
sudo install -o ubuntu -g ubuntu -m 0644 "$CANDIDATE/capabilities.json" /opt/paper2skills/service/capabilities.json
sudo install -D -o root -g root -m 0644 "$CANDIDATE/p0-6c-identity.conf" "$DROP_IN"
sudo systemctl daemon-reload
sudo systemctl restart p2s-service.service
for _attempt in 1 2 3 4 5 6 7 8 9 10; do
  if systemctl is-active --quiet p2s-service.service; then
    break
  fi
  sleep 1
done
systemctl is-active --quiet p2s-service.service
python3 "$STAGE/p0_6e_service_smoke.py" --output "$STAGE/SERVICE_SMOKE.json"
trap - ERR
printf 'activation_status=PASS\n'
printf 'backup_dir=%s\n' "$BACKUP"
