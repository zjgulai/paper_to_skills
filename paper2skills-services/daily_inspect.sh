#!/usr/bin/env bash
set -euo pipefail

: "${P2S_INSPECT_SECRET:?P2S_INSPECT_SECRET must be set in the server environment}"

# 唯一发布目标（2026-12-08 裁定）。已退役链路的域名不再接受发布，
# 服务器 /opt/paper2skills/service/ 上的旧副本不随本仓库改动而变化。
P2S_BASE_URL="${P2S_BASE_URL:-https://skill.sagegogo.com}"

SKUS_JSON="[{\"id\":\"SKU-001\",\"name\":\"硅胶婴儿餐具\",\"dos\":0,\"acos\":0}]"

PAYLOAD=$(
  P2S_INSPECT_SECRET="$P2S_INSPECT_SECRET" SKUS_JSON="$SKUS_JSON" python3 -c '
import json
import os

print(json.dumps({
    "secret": os.environ["P2S_INSPECT_SECRET"],
    "skus": json.loads(os.environ["SKUS_JSON"]),
}, ensure_ascii=False))
'
)

curl -sS --fail -X POST "${P2S_BASE_URL}/api/daily-inspect" \
  -H "Content-Type: application/json" \
  --data-binary "$PAYLOAD" >> /var/log/p2s-inspect.log 2>&1
