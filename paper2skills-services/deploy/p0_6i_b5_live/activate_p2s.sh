#!/usr/bin/env bash
set -euo pipefail

RELEASE=/opt/paper2skills/releases/p0-6i-b5-20260814T102750Z
CANDIDATE="$RELEASE/runtime/p2s-candidate"
SERVICE=/opt/paper2skills/service
DROPIN=/etc/systemd/system/p2s-service.service.d/p0-6i-b5-identity.conf
B5_DROPIN="$RELEASE/scripts/p0-6i-b5-identity.conf"
IDENTITY=/opt/paper2skills/identity/p2s

[[ "${P2S_B5_SERVICE_ACTIVATION_GATE:-}" == "P0-6I-B5-P2S-ACTIVATE-AUTHORIZED" ]] || { echo "p2s activation not authorized" >&2; exit 64; }
[[ -d "$CANDIDATE" && ! -L "$CANDIDATE" && -f "$B5_DROPIN" ]] || { echo "p2s candidate unavailable" >&2; exit 65; }
for name in p2s-public-keys.json role-directory.json; do
  [[ -f "$IDENTITY/$name" && ! -L "$IDENTITY/$name" ]] || { echo "missing p2s identity material: $name" >&2; exit 66; }
done
[[ -d "$IDENTITY/runtime" && ! -L "$IDENTITY/runtime" ]] || { echo "p2s replay runtime unavailable" >&2; exit 67; }
[[ "$(systemctl show p2s-service.service -p ActiveState --value)" == active ]]

sudo systemctl stop p2s-service.service
for name in app.py capabilities.json feishu_oauth.py requirements.txt portal_identity.py portal_identity_v2.py portal_identity_issuer.py portal_identity_http.py; do
  sudo install -o ubuntu -g ubuntu -m 0644 "$CANDIDATE/$name" "$SERVICE/$name"
done
sudo install -D -o root -g root -m 0644 "$B5_DROPIN" "$DROPIN"
sudo systemctl daemon-reload
sudo systemctl start p2s-service.service
for _attempt in {1..30}; do
  if curl -fsS --max-time 2 http://127.0.0.1:8765/api/capabilities >/dev/null; then break; fi
  sleep 1
done
sudo systemctl is-active --quiet p2s-service.service
curl -fsS --max-time 2 http://127.0.0.1:8765/api/capabilities >/dev/null
[[ "$(sha256sum "$SERVICE/app.py" | cut -d' ' -f1)" == "226e241f42dce9454a1ac3bf007c6f8dde019b600b4a7bf471e382df238f057e" ]]
[[ "$(sha256sum "$SERVICE/portal_identity_v2.py" | cut -d' ' -f1)" == "d85cea34aaf8b852477dfe0fedc330e53b5cdb65de4b8a3687c43bbf254d60fa" ]]
systemctl show p2s-service.service -p Environment --value | grep -F 'P2S_IDENTITY_MODE=portal_assertion_v2' >/dev/null
systemctl show p2s-service.service -p Environment --value | grep -F 'P2S_RETENTION_MUTATION_ENABLED=0' >/dev/null
ROLE="$(curl -fsS --max-time 2 http://127.0.0.1:8765/api/capabilities | python3 -c 'import json,sys; print(json.load(sys.stdin)["current_role"])')"
[[ "$ROLE" == visitor ]]
printf '{"p2s_activated":true,"identity_mode":"portal_assertion_v2","anonymous_role":"visitor","retention_mutation_enabled":false}\n'
