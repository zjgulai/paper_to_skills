#!/usr/bin/env bash
# paper2skills workbench 发布脚本（81.68.192.59 / skill.sagegogo.com）。
# 由 Makefile 通过 `ssh "… bash -s"` 从本地流式执行（这样回滚点能在覆盖任何文件之前建立，
# 首次部署也不依赖服务端已有本脚本）；登录后也可以直接 `bash deploy/release_workbench.sh <子命令>`。
#
# 为什么是镜像标签而不是 html 目录备份：deploy/Dockerfile.web 里 playbook 被 COPY 进镜像，
# 站点内容随镜像走。rollback_static.sh 那条链路（tencent-lighthouse 的静态替换）才用目录 tar。
# 回滚 = compose 指回 pre-<STAMP>；若 compose/nginx 也变了，先解
# $BACKUP_DIR/deploy.pre-<STAMP>.tar.gz 覆盖 $WORK_DIR/deploy 再 up。
set -euo pipefail

WORK_DIR="${WORK_DIR:-/opt/paper2skills-workbench}"
BACKUP_DIR="${BACKUP_DIR:-/opt/paper2skills-workbench-backups}"
PKG="${PKG:-/tmp/p2s-workbench.tar.gz}"
REL_TAG="${REL_TAG:?需要 REL_TAG（不可变发布标签）}"
STAMP="${STAMP:?需要 STAMP（本次部署时间戳，回滚点按它命名）}"
WEB_IMAGE="paper2skills-web"
IMAGES=(paper2skills-api paper2skills-web)
CONTAINERS=(p2s-api p2s-web)
COMPOSE_FILE="$WORK_DIR/deploy/compose.yml"

image_id_of() { # 在跑容器实际用的镜像 ID；容器不存在时返回空
  docker inspect -f '{{.Image}}' "$1" 2>/dev/null || true
}

count_files() { find "$1" -type f 2>/dev/null | wc -l | tr -d ' '; }

case "${CMD:-${1:-}}" in
  # 覆盖之前必须先有一个「验证过真的能解出旧站点」的回滚点
  pre-tag)
    mkdir -p "$WORK_DIR/data" "$BACKUP_DIR"
    backup="$BACKUP_DIR/deploy.pre-$STAMP.tar.gz"
    if [ -e "$backup" ]; then
      echo "✗ 回滚点已存在：$backup —— 时间戳被复用，拒绝覆盖"
      exit 1
    fi
    for i in "${!CONTAINERS[@]}"; do
      id="$(image_id_of "${CONTAINERS[$i]}")"
      if [ -z "$id" ]; then
        echo ">>> ${CONTAINERS[$i]} 未在运行，无镜像可标记"
        continue
      fi
      docker tag "$id" "${IMAGES[$i]}:pre-$STAMP"
      echo "✓ ${IMAGES[$i]}:pre-$STAMP = ${id:0:19}"
    done
    if docker image inspect "$WEB_IMAGE:pre-$STAMP" >/dev/null 2>&1; then
      # 只打标签不算回滚点：必须实测能从该镜像里读出旧站点的 build-report
      old="$(docker run --rm --entrypoint cat "$WEB_IMAGE:pre-$STAMP" \
        /usr/share/nginx/html/build-report.json)" || {
        echo "✗ 回滚镜像里读不出 build-report，这个标签不能当回滚点，拒绝部署"
        exit 1
      }
      echo ">>> 旧 build-report: ${old:0:200}"
      echo "✓ 回滚点已验证（可从 $WEB_IMAGE:pre-$STAMP 解出旧站点）"
    else
      echo ">>> 首次部署：没有旧的 web 镜像，无回滚点"
    fi
    if [ -d "$WORK_DIR/deploy" ]; then
      tar -czf "$backup" -C "$WORK_DIR" deploy
      echo "✓ deploy 目录备份：$backup"
    else
      echo ">>> 无旧 deploy 目录可备份"
    fi
    ;;
  extract)
    [ -f "$PKG" ] || { echo "✗ 服务端找不到 $PKG（上传未成功？）"; exit 1; }
    # 剪枝清单必须在解包前从包里取。tar 覆盖式解包只写不删，而 Dockerfile.web 是
    # `COPY playbook /usr/share/nginx/html` 整目录进镜像，上一轮的残留文件会跟着新镜像
    # 一起上线——2026-12-11 首次发布实测漏掉 11 个已删商务页，公网仍 200。
    # 只剪 playbook/：它是唯一被整目录 COPY 的；Dockerfile.api 与 nginx.conf 都是显式
    # 单文件 COPY，解包即覆盖，残留进不了镜像。
    manifest="$(mktemp)"
    ondisk="$(mktemp)"
    # 两路都必须 LC_ALL=C 排序：comm 是归并算法，一路没排序就会错位，
    # 把包内合法文件判成残留（本地干跑实测过：manifest 未排序时 assets/new.js 被误删）
    tar -tzf "$PKG" | LC_ALL=C grep '^playbook/' | LC_ALL=C grep -v '/$' | LC_ALL=C sort > "$manifest" || true
    if [ ! -s "$manifest" ]; then
      echo "✗ 包内没有 playbook/ 文件条目，拒绝剪枝（包结构不对，不能继续）"
      rm -f "$manifest" "$ondisk"; exit 1
    fi
    tar -xzf "$PKG" -C "$WORK_DIR/" --warning=no-unknown-keyword
    rm -f "$PKG"
    find "$WORK_DIR/playbook" -name '._*' -type f -delete 2>/dev/null || true
    find "$WORK_DIR/playbook" -name '.DS_Store' -type f -delete 2>/dev/null || true
    if [ -d "$WORK_DIR/playbook" ]; then
      # 两侧都转成相对路径再比：manifest 是 `playbook/x`，find 绝对路径会全部判成残留
      ( cd "$WORK_DIR" && find playbook -type f ) | LC_ALL=C sort > "$ondisk"
      stale="$(LC_ALL=C comm -23 "$ondisk" "$manifest")"
      if [ -n "$stale" ]; then
        n="$(printf '%s\n' "$stale" | wc -l | tr -d ' ')"
        echo ">>> 剪掉包外残留 $n 个文件（前 10）："
        printf '%s\n' "$stale" | head -10
        printf '%s\n' "$stale" | while IFS= read -r f; do rm -f "$WORK_DIR/$f"; done
        find "$WORK_DIR/playbook" -type d -empty -delete 2>/dev/null || true
      fi
    fi
    rm -f "$manifest" "$ondisk"
    junk="$(count_files "$WORK_DIR/playbook")"
    left="$(find "$WORK_DIR/playbook" \( -name '._*' -o -name '.DS_Store' \) -type f | wc -l | tr -d ' ')"
    # 机器可读行：Makefile 第 4 步拿它和本地计数做硬门禁，不等就禁止构建镜像
    echo "PLAYBOOK_COUNT=$junk"
    echo ">>> 服务端 playbook 文件数=$junk（剪枝后）junk=$left"
    [ "$left" = "0" ] || { echo "✗ 仍有 $left 个 AppleDouble/.DS_Store 文件"; exit 1; }
    ;;
  up)
    cd "$WORK_DIR"
    P2S_TAG="$REL_TAG" docker compose -f "$COMPOSE_FILE" up -d --build --force-recreate
    # latest 跟随本次发布，避免不带 P2S_TAG 手工 up 时拿到旧版
    for img in "${IMAGES[@]}"; do
      docker tag "$img:$REL_TAG" "$img:latest"
    done
    echo "✓ 已发布 $REL_TAG（latest 同步指向它）"
    ;;
  status)
    docker compose -f "$COMPOSE_FILE" ps
    docker inspect -f '{{.Name}} {{.State.Status}}' "${CONTAINERS[@]}"
    port="${P2S_WEB_PORT:-8092}"
    echo ">>> 容器链路 /healthz 首跳 = $(curl -sS -o /dev/null -w '%{http_code}' "http://127.0.0.1:$port/healthz")"
    ;;
  *)
    echo "用法: $0 {pre-tag|extract|up|status}"
    exit 2
    ;;
esac
