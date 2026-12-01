#!/usr/bin/env bash
set -euo pipefail

: "${P2S_SERVICE_ROLLBACK_GATE:?Set P2S_SERVICE_ROLLBACK_GATE=P0-6I-B4-P2S-ROLLBACK-AUTHORIZED}"
: "${P2S_SERVICE_BACKUP_DIR:?Set the exact timestamped p2s backup directory}"
[[ "$P2S_SERVICE_ROLLBACK_GATE" == "P0-6I-B4-P2S-ROLLBACK-AUTHORIZED" ]] || { echo "p2s rollback not authorized" >&2; exit 64; }
[[ "$P2S_SERVICE_BACKUP_DIR" == /opt/paper2skills/backups/p0-6i-b4-*/p2s ]] || { echo "unexpected p2s backup path" >&2; exit 65; }
[[ -d "$P2S_SERVICE_BACKUP_DIR" && ! -L "$P2S_SERVICE_BACKUP_DIR" ]] || { echo "p2s backup unavailable" >&2; exit 66; }
[[ -f "$P2S_SERVICE_BACKUP_DIR/SHA256SUMS" ]] || { echo "p2s backup checksum file missing" >&2; exit 67; }
(
  cd "$P2S_SERVICE_BACKUP_DIR"
  sha256sum -c SHA256SUMS
)

validate_restore_state() {
  local name="$1"
  if [[ -f "$P2S_SERVICE_BACKUP_DIR/$name" && ! -e "$P2S_SERVICE_BACKUP_DIR/$name.absent" ]]; then
    return 0
  elif [[ -f "$P2S_SERVICE_BACKUP_DIR/$name.absent" && ! -e "$P2S_SERVICE_BACKUP_DIR/$name" ]]; then
    return 0
  fi
  echo "ambiguous p2s rollback state: $name" >&2
  return 68
}

restore_or_remove() {
  local name="$1"
  local target="/opt/paper2skills/service/$name"
  if [[ -f "$P2S_SERVICE_BACKUP_DIR/$name" ]]; then
    sudo install -o ubuntu -g ubuntu -m 0644 "$P2S_SERVICE_BACKUP_DIR/$name" "$target"
  else
    sudo test ! -e "$target" || sudo unlink "$target"
  fi
}

for name in \
  app.py capabilities.json feishu_oauth.py requirements.txt \
  portal_identity.py portal_identity_v2.py portal_identity_issuer.py portal_identity_http.py; do
  validate_restore_state "$name"
done
P2S_DROP_IN=/etc/systemd/system/p2s-service.service.d/p0-6i-b4-identity.conf
if [[ -f "$P2S_SERVICE_BACKUP_DIR/p0-6i-b4-identity.conf" && ! -e "$P2S_SERVICE_BACKUP_DIR/p0-6i-b4-identity.conf.absent" ]]; then
  P2S_DROP_IN_BACKUP_STATE=present
elif [[ -f "$P2S_SERVICE_BACKUP_DIR/p0-6i-b4-identity.conf.absent" && ! -e "$P2S_SERVICE_BACKUP_DIR/p0-6i-b4-identity.conf" ]]; then
  P2S_DROP_IN_BACKUP_STATE=absent
else
  echo "ambiguous p2s drop-in rollback state" >&2
  exit 69
fi

sudo systemctl stop p2s-service.service
for name in \
  app.py capabilities.json feishu_oauth.py requirements.txt \
  portal_identity.py portal_identity_v2.py portal_identity_issuer.py portal_identity_http.py; do
  restore_or_remove "$name"
done
if [[ "$P2S_DROP_IN_BACKUP_STATE" == present ]]; then
  sudo install -D -o root -g root -m 0644 "$P2S_SERVICE_BACKUP_DIR/p0-6i-b4-identity.conf" "$P2S_DROP_IN"
else
  sudo test ! -e "$P2S_DROP_IN" || sudo unlink "$P2S_DROP_IN"
fi
sudo systemctl daemon-reload
sudo systemctl start p2s-service.service
sudo systemctl is-active --quiet p2s-service.service
