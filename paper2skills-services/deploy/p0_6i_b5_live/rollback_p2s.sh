#!/usr/bin/env bash
set -euo pipefail

BACKUP=/opt/paper2skills/backups/p0-6i-b5-20260814T102750Z/p2s
SERVICE=/opt/paper2skills/service
DROPIN_ROOT=/etc/systemd/system/p2s-service.service.d
[[ "${P2S_B5_SERVICE_ROLLBACK_GATE:-}" == "P0-6I-B5-P2S-ROLLBACK-AUTHORIZED" ]] || { echo "p2s rollback not authorized" >&2; exit 64; }
[[ -d "$BACKUP" && ! -L "$BACKUP" ]] || { echo "p2s backup unavailable" >&2; exit 65; }
sudo test -f "$BACKUP/SHA256SUMS" || { echo "p2s checksum unavailable" >&2; exit 66; }
sudo sh -c "cd '$BACKUP' && sha256sum -c SHA256SUMS"

validate_state() {
  local name="$1"
  if sudo test -f "$BACKUP/$name" && ! sudo test -e "$BACKUP/$name.absent"; then
    return 0
  fi
  if sudo test -f "$BACKUP/$name.absent" && ! sudo test -e "$BACKUP/$name"; then
    return 0
  fi
  echo "ambiguous rollback state: $name" >&2
  return 67
}

restore_service_file() {
  local name="$1"
  if sudo test -f "$BACKUP/$name"; then
    sudo install -o ubuntu -g ubuntu -m 0644 "$BACKUP/$name" "$SERVICE/$name"
  else
    sudo test ! -e "$SERVICE/$name" || sudo unlink "$SERVICE/$name"
  fi
}

restore_dropin() {
  local name="$1"
  if sudo test -f "$BACKUP/$name"; then
    sudo install -D -o root -g root -m 0644 "$BACKUP/$name" "$DROPIN_ROOT/$name"
  else
    sudo test ! -e "$DROPIN_ROOT/$name" || sudo unlink "$DROPIN_ROOT/$name"
  fi
}

for name in app.py capabilities.json feishu_oauth.py requirements.txt portal_identity.py portal_identity_v2.py portal_identity_issuer.py portal_identity_http.py p0-6c-identity.conf p0-6i-b5-identity.conf; do
  validate_state "$name"
done
sudo test -f "$BACKUP/reports.db" || { echo "reports DB backup unavailable" >&2; exit 68; }

sudo systemctl stop p2s-service.service
for name in app.py capabilities.json feishu_oauth.py requirements.txt portal_identity.py portal_identity_v2.py portal_identity_issuer.py portal_identity_http.py; do
  restore_service_file "$name"
done
sudo install -o ubuntu -g ubuntu -m 0644 "$BACKUP/reports.db" "$SERVICE/reports.db"
restore_dropin p0-6c-identity.conf
restore_dropin p0-6i-b5-identity.conf
sudo systemctl daemon-reload
sudo systemctl start p2s-service.service
for _attempt in {1..30}; do
  if curl -fsS --max-time 2 http://127.0.0.1:8765/api/capabilities >/dev/null; then break; fi
  sleep 1
done
sudo systemctl is-active --quiet p2s-service.service
curl -fsS --max-time 2 http://127.0.0.1:8765/api/capabilities >/dev/null
[[ "$(sha256sum "$SERVICE/reports.db" | cut -d' ' -f1)" == "$(sudo sha256sum "$BACKUP/reports.db" | cut -d' ' -f1)" ]]
printf '{"p2s_rolled_back":true,"reports_db_restored":true,"service_active":true}\n'
