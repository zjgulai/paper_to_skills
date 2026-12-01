#!/usr/bin/env bash
set -euo pipefail

: "${P2S_B4_STAGE_ROOT:?Set the exact B4 staging root}"
[[ "$P2S_B4_STAGE_ROOT" == /opt/paper2skills/staging/p0-6i-b4-* ]] || { echo "unexpected stage root" >&2; exit 64; }
P2S_B4_CANDIDATE="$P2S_B4_STAGE_ROOT/skills/skills.conf.candidate"
[[ -f "$P2S_B4_CANDIDATE" && ! -L "$P2S_B4_CANDIDATE" ]] || { echo "skills candidate unavailable" >&2; exit 65; }

docker run --rm --pull=never --network lighthouse_ai_video_net --read-only \
  --tmpfs /tmp:rw,noexec,nosuid,size=16m \
  --tmpfs /var/cache/nginx:rw,noexec,nosuid,size=16m \
  --tmpfs /var/run:rw,noexec,nosuid,size=4m \
  --tmpfs /var/log/nginx:rw,noexec,nosuid,size=8m \
  --volume /opt/ai-video/deploy/lighthouse/nginx.conf:/etc/nginx/nginx.conf:ro \
  --volume "$P2S_B4_CANDIDATE:/etc/nginx/skills.conf:ro" \
  --volume /opt/ai-video/deploy/lighthouse/ai_video_locations.conf:/etc/nginx/ai_video_locations.conf:ro \
  --volume /opt/ai-video/deploy/lighthouse/auth_gate.conf:/etc/nginx/auth_gate.conf:ro \
  --volume /opt/ai-video/deploy/lighthouse/proxy_params.conf:/etc/nginx/proxy_params.conf:ro \
  --volume /opt/ai-video/deploy/lighthouse/skills-secret-headers.conf:/etc/nginx/skills-secret-headers.conf:ro \
  --volume /opt/ai-video/deploy/lighthouse/plugin-hub.htpasswd:/etc/nginx/plugin-hub.htpasswd:ro \
  --volume /opt/ai-video/deploy/lighthouse/server.crt:/etc/nginx/ssl/server.crt:ro \
  --volume /opt/ai-video/deploy/lighthouse/server.key:/etc/nginx/ssl/server.key:ro \
  --volume /etc/letsencrypt:/etc/letsencrypt:ro \
  --entrypoint nginx nginx:alpine -t -c /etc/nginx/nginx.conf
