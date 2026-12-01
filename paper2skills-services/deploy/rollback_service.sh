#!/usr/bin/env bash
set -euo pipefail

: "${P2S_LIVE_GATE:?Set P2S_LIVE_GATE=P0-6E-ROLLBACK-AUTHORIZED}"
: "${P2S_SERVICE_BACKUP_DIR:?Set the exact timestamped service backup directory}"
[[ "$P2S_LIVE_GATE" == "P0-6E-ROLLBACK-AUTHORIZED" ]] || { echo "rollback not authorized" >&2; exit 64; }
[[ "$P2S_SERVICE_BACKUP_DIR" == /opt/paper2skills/backups/p0-6e-* ]] || { echo "unexpected backup path" >&2; exit 65; }
for name in app.py feishu_oauth.py reports.db BACKUP_SHA256SUMS; do
  [[ -f "$P2S_SERVICE_BACKUP_DIR/$name" ]] || { echo "missing backup: $name" >&2; exit 66; }
done
P2S_IDENTITY_DROP_IN="/etc/systemd/system/p2s-service.service.d/p0-6c-identity.conf"
P2S_PORTAL_IDENTITY_MODULE="/opt/paper2skills/service/portal_identity.py"
P2S_PORTAL_IDENTITY_V2_MODULE="/opt/paper2skills/service/portal_identity_v2.py"

(
  cd "$P2S_SERVICE_BACKUP_DIR"
  sha256sum -c BACKUP_SHA256SUMS
)
sudo systemctl stop p2s-service.service
sudo install -o ubuntu -g ubuntu -m 0644 "$P2S_SERVICE_BACKUP_DIR/app.py" /opt/paper2skills/service/app.py
sudo install -o ubuntu -g ubuntu -m 0644 "$P2S_SERVICE_BACKUP_DIR/feishu_oauth.py" /opt/paper2skills/service/feishu_oauth.py
sudo install -o ubuntu -g ubuntu -m 0644 "$P2S_SERVICE_BACKUP_DIR/reports.db" /opt/paper2skills/service/reports.db
if [[ -f "$P2S_SERVICE_BACKUP_DIR/portal_identity.py" && ! -e "$P2S_SERVICE_BACKUP_DIR/no-existing-portal-identity.marker" ]]; then
  sudo install -o ubuntu -g ubuntu -m 0644 "$P2S_SERVICE_BACKUP_DIR/portal_identity.py" "$P2S_PORTAL_IDENTITY_MODULE"
elif [[ -f "$P2S_SERVICE_BACKUP_DIR/no-existing-portal-identity.marker" && ! -e "$P2S_SERVICE_BACKUP_DIR/portal_identity.py" ]]; then
  sudo test ! -e "$P2S_PORTAL_IDENTITY_MODULE" || sudo unlink "$P2S_PORTAL_IDENTITY_MODULE"
else
  echo "portal identity rollback state is ambiguous" >&2
  exit 67
fi
if [[ -f "$P2S_SERVICE_BACKUP_DIR/portal_identity_v2.py" && ! -e "$P2S_SERVICE_BACKUP_DIR/no-existing-portal-identity-v2.marker" ]]; then
  sudo install -o ubuntu -g ubuntu -m 0644 "$P2S_SERVICE_BACKUP_DIR/portal_identity_v2.py" "$P2S_PORTAL_IDENTITY_V2_MODULE"
elif [[ -f "$P2S_SERVICE_BACKUP_DIR/no-existing-portal-identity-v2.marker" && ! -e "$P2S_SERVICE_BACKUP_DIR/portal_identity_v2.py" ]]; then
  sudo test ! -e "$P2S_PORTAL_IDENTITY_V2_MODULE" || sudo unlink "$P2S_PORTAL_IDENTITY_V2_MODULE"
else
  echo "portal identity v2 rollback state is ambiguous" >&2
  exit 68
fi
if [[ -f "$P2S_SERVICE_BACKUP_DIR/capabilities.json" && ! -e "$P2S_SERVICE_BACKUP_DIR/no-existing-capabilities.marker" ]]; then
  sudo install -o ubuntu -g ubuntu -m 0644 "$P2S_SERVICE_BACKUP_DIR/capabilities.json" /opt/paper2skills/service/capabilities.json
elif [[ -f "$P2S_SERVICE_BACKUP_DIR/no-existing-capabilities.marker" && ! -e "$P2S_SERVICE_BACKUP_DIR/capabilities.json" ]]; then
  sudo test ! -e /opt/paper2skills/service/capabilities.json || sudo unlink /opt/paper2skills/service/capabilities.json
else
  echo "capabilities rollback state is ambiguous" >&2
  exit 69
fi
if [[ -f "$P2S_SERVICE_BACKUP_DIR/p0-6c-identity.conf" ]]; then
  sudo install -D -o root -g root -m 0644 "$P2S_SERVICE_BACKUP_DIR/p0-6c-identity.conf" "$P2S_IDENTITY_DROP_IN"
elif [[ -f "$P2S_SERVICE_BACKUP_DIR/no-existing-p0-6c-identity-drop-in.marker" ]]; then
  sudo test ! -e "$P2S_IDENTITY_DROP_IN" || sudo unlink "$P2S_IDENTITY_DROP_IN"
  sudo rmdir /etc/systemd/system/p2s-service.service.d 2>/dev/null || true
else
  echo "identity drop-in rollback state is missing" >&2
  exit 70
fi
sudo systemctl daemon-reload
sudo systemctl start p2s-service.service
sudo systemctl is-active --quiet p2s-service.service
