#!/usr/bin/env bash
set -euo pipefail

RELEASE=/opt/paper2skills/releases/p0-6i-b5-20260814T102750Z
CANDIDATE="$RELEASE/skills/skills.conf.candidate"
ACTIVE=/opt/ai-video/deploy/lighthouse/skills.conf

[[ "${P2S_B5_SKILLS_ACTIVATION_GATE:-}" == "P0-6I-B5-SKILLS-ACTIVATE-AUTHORIZED" ]] || { echo "skills activation not authorized" >&2; exit 64; }
[[ -f "$CANDIDATE" && ! -L "$CANDIDATE" ]] || { echo "skills candidate unavailable" >&2; exit 65; }
[[ "$(sha256sum "$CANDIDATE" | cut -d' ' -f1)" == "30bdc564a21cc3fde04a461d272fccf0eb3155178767ad70e7ac940ed8d24492" ]] || { echo "skills candidate drift" >&2; exit 66; }
ACTIVE_BEFORE_SHA="$(sha256sum "$ACTIVE" | cut -d' ' -f1)"
[[ "$ACTIVE_BEFORE_SHA" == "d624fe73f4ef4e5c39e68dcf2d0fe0002ab0a00313cde5b760cab0f15192877d" || "$ACTIVE_BEFORE_SHA" == "64f8560205330269eb10698cdace210fa9ad4c1047f6aa53dcda9b892b8f57b6" ]] || { echo "active skills predecessor drift" >&2; exit 67; }
[[ "$(docker exec ai_video_nginx sha256sum /etc/nginx/skills.conf | cut -d' ' -f1)" == "$ACTIVE_BEFORE_SHA" ]] || { echo "active skills bind mount drift" >&2; exit 68; }
# Preserve the inode of the single-file bind mount. Replacing the inode would
# make a reload keep reading the container's stale mounted file.
sudo cp "$CANDIDATE" "$ACTIVE"
sudo chown root:root "$ACTIVE"
sudo chmod 0644 "$ACTIVE"
docker exec ai_video_nginx nginx -t
docker exec ai_video_nginx nginx -s reload
[[ "$(sha256sum "$ACTIVE" | cut -d' ' -f1)" == "30bdc564a21cc3fde04a461d272fccf0eb3155178767ad70e7ac940ed8d24492" ]]
[[ "$(docker exec ai_video_nginx sha256sum /etc/nginx/skills.conf | cut -d' ' -f1)" == "30bdc564a21cc3fde04a461d272fccf0eb3155178767ad70e7ac940ed8d24492" ]]
[[ "$(docker inspect --format '{{.State.Running}}' ai_video_nginx)" == true ]]
printf '{"skills_activated":true,"host_and_container_sha_match":true,"active_sha256":"30bdc564a21cc3fde04a461d272fccf0eb3155178767ad70e7ac940ed8d24492","nginx_test_passed":true,"reload_count":1}\n'
