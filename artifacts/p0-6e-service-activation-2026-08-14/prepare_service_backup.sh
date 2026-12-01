#!/usr/bin/env bash
set -Eeuo pipefail

: "${P2S_LIVE_GATE:?Set P2S_LIVE_GATE=P0-6E-BACKUP-AUTHORIZED}"
[[ "$P2S_LIVE_GATE" == "P0-6E-BACKUP-AUTHORIZED" ]] || { echo "backup not authorized" >&2; exit 64; }

BACKUP_DIR="/opt/paper2skills/backups/p0-6e-20260814T100042+0800"
DROP_IN="/etc/systemd/system/p2s-service.service.d/p0-6c-identity.conf"
[[ ! -e "$BACKUP_DIR" ]] || { echo "backup directory already exists" >&2; exit 65; }
[[ "$(sha256sum /opt/paper2skills/service/app.py | awk '{print $1}')" == "5ceda964f1a368ec1fe43d3f3d85ae49f2d16fd9a3295bac82b4ad0940e32900" ]] || exit 66
[[ "$(sha256sum /opt/paper2skills/service/feishu_oauth.py | awk '{print $1}')" == "4a091650a92d197c715d011ef48dc0fe7a8338b3a18a2ce11520409941688b3d" ]] || exit 67
[[ "$(sha256sum /opt/paper2skills/service/reports.db | awk '{print $1}')" == "4cc3ed194e69922a6d6c46b592588565e9ff3d57a5f8cdd3f17a36a7167bef40" ]] || exit 68
[[ ! -e /opt/paper2skills/service/capabilities.json ]] || exit 69
sudo test ! -e "$DROP_IN" || exit 70
systemctl is-active --quiet p2s-service.service

install -d -m 0700 /opt/paper2skills/backups "$BACKUP_DIR"
install -m 0600 /opt/paper2skills/service/app.py "$BACKUP_DIR/app.py"
install -m 0600 /opt/paper2skills/service/feishu_oauth.py "$BACKUP_DIR/feishu_oauth.py"
install -m 0600 /dev/null "$BACKUP_DIR/no-existing-capabilities.marker"
install -m 0600 /dev/null "$BACKUP_DIR/no-existing-p0-6c-identity-drop-in.marker"
python3 - "$BACKUP_DIR/reports.db" <<'PY'
import sqlite3,sys
source=sqlite3.connect('file:/opt/paper2skills/service/reports.db?mode=ro',uri=True)
target=sqlite3.connect(sys.argv[1])
source.backup(target)
target.close(); source.close()
PY
chmod 0600 "$BACKUP_DIR/reports.db"
(
  cd "$BACKUP_DIR"
  sha256sum app.py feishu_oauth.py reports.db no-existing-capabilities.marker no-existing-p0-6c-identity-drop-in.marker > BACKUP_SHA256SUMS
  chmod 0600 BACKUP_SHA256SUMS
  sha256sum -c BACKUP_SHA256SUMS
)
printf 'backup_dir=%s\n' "$BACKUP_DIR"
printf 'backup_status=PASS\n'
