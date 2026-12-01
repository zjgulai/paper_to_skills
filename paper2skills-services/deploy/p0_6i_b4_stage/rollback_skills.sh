#!/usr/bin/env bash
set -euo pipefail

: "${P2S_SKILLS_ROLLBACK_GATE:?Set P2S_SKILLS_ROLLBACK_GATE=P0-6I-B4-SKILLS-ROLLBACK-AUTHORIZED}"
: "${P2S_SKILLS_BACKUP_DIR:?Set the exact timestamped skills backup directory}"
[[ "$P2S_SKILLS_ROLLBACK_GATE" == "P0-6I-B4-SKILLS-ROLLBACK-AUTHORIZED" ]] || { echo "skills rollback not authorized" >&2; exit 64; }
[[ "$P2S_SKILLS_BACKUP_DIR" == /opt/paper2skills/backups/p0-6i-b4-*/skills ]] || { echo "unexpected skills backup path" >&2; exit 65; }
[[ -d "$P2S_SKILLS_BACKUP_DIR" && ! -L "$P2S_SKILLS_BACKUP_DIR" ]] || { echo "skills backup unavailable" >&2; exit 66; }
for name in skills.conf SHA256SUMS; do
  [[ -f "$P2S_SKILLS_BACKUP_DIR/$name" && ! -L "$P2S_SKILLS_BACKUP_DIR/$name" ]] || { echo "missing skills backup: $name" >&2; exit 67; }
done
(
  cd "$P2S_SKILLS_BACKUP_DIR"
  sha256sum -c SHA256SUMS
)
sudo install -o root -g root -m 0644 \
  "$P2S_SKILLS_BACKUP_DIR/skills.conf" \
  /opt/ai-video/deploy/lighthouse/skills.conf
docker exec ai_video_nginx nginx -t
docker exec ai_video_nginx nginx -s reload
