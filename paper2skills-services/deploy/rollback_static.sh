#!/usr/bin/env bash
set -euo pipefail

: "${P2S_LIVE_GATE:?Set P2S_LIVE_GATE=P0-6D-ROLLBACK-AUTHORIZED}"
: "${P2S_STATIC_BACKUP_TAR:?Set the exact timestamped static backup tar}"
[[ "$P2S_LIVE_GATE" == "P0-6D-ROLLBACK-AUTHORIZED" ]] || { echo "rollback not authorized" >&2; exit 64; }
[[ "$P2S_STATIC_BACKUP_TAR" == /opt/paper2skills/backups/p0-6d-*/static.tar.gz ]] || { echo "unexpected backup path" >&2; exit 65; }
[[ -f "$P2S_STATIC_BACKUP_TAR" ]] || { echo "missing static backup" >&2; exit 66; }
[[ -d /opt/paper2skills/html ]] || { echo "active static directory missing" >&2; exit 67; }
mkdir -p /opt/paper2skills/staging
P2S_ROLLBACK_STAGE="$(mktemp -d /opt/paper2skills/staging/p0-6d-rollback.XXXXXX)"
trap 'case "$P2S_ROLLBACK_STAGE" in /opt/paper2skills/staging/p0-6d-rollback.*) rm -rf "$P2S_ROLLBACK_STAGE" ;; esac' EXIT
tar -xzf "$P2S_STATIC_BACKUP_TAR" -C "$P2S_ROLLBACK_STAGE"
rsync -a --delete "$P2S_ROLLBACK_STAGE/" /opt/paper2skills/html/
