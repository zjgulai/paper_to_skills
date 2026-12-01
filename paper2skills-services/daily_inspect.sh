#!/usr/bin/env bash
set -euo pipefail

: "${P2S_INSPECT_SECRET:?P2S_INSPECT_SECRET must be set in the server environment}"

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

curl -sS --fail -X POST "https://skills.lute-tlz-dddd.top/api/daily-inspect" \
  -H "Content-Type: application/json" \
  --data-binary "$PAYLOAD" >> /var/log/p2s-inspect.log 2>&1
