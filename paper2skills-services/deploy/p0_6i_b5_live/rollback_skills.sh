#!/usr/bin/env bash
set -euo pipefail

BACKUP=/opt/paper2skills/backups/p0-6i-b5-20260814T102750Z/skills
ACTIVE=/opt/ai-video/deploy/lighthouse/skills.conf
[[ "${P2S_B5_SKILLS_ROLLBACK_GATE:-}" == "P0-6I-B5-SKILLS-ROLLBACK-AUTHORIZED" ]] || { echo "skills rollback not authorized" >&2; exit 64; }
[[ -d "$BACKUP" && ! -L "$BACKUP" ]] || { echo "skills backup unavailable" >&2; exit 65; }
sudo test -f "$BACKUP/skills.conf" && sudo test -f "$BACKUP/SHA256SUMS"
sudo sh -c "cd '$BACKUP' && sha256sum -c SHA256SUMS"
# Preserve the inode of the single-file bind mount during rollback.
sudo cp "$BACKUP/skills.conf" "$ACTIVE"
sudo chown ubuntu:ubuntu "$ACTIVE"
sudo chmod 0644 "$ACTIVE"
docker exec ai_video_nginx nginx -t
docker exec ai_video_nginx nginx -s reload
[[ "$(sha256sum "$ACTIVE" | cut -d' ' -f1)" == "d624fe73f4ef4e5c39e68dcf2d0fe0002ab0a00313cde5b760cab0f15192877d" ]]
[[ "$(docker exec ai_video_nginx sha256sum /etc/nginx/skills.conf | cut -d' ' -f1)" == "d624fe73f4ef4e5c39e68dcf2d0fe0002ab0a00313cde5b760cab0f15192877d" ]]
printf '{"skills_rolled_back":true,"nginx_test_passed":true,"reload_count":1}\n'
