#!/usr/bin/env bash
# 发布后把 origin/main 对齐到刚发布的那个 commit。
#
# 为什么需要这一步：Makefile 的 REL_TAG 取 `git rev-parse --short=12 HEAD`，而发布实际从
# feature 分支出。于是「线上镜像标签对应的提交可从 main 到达」这条性质**每从分支发一次就
# 失效一次**——merge commit a421edb 当初就是为了补这条，结果 12-11、12-13 两次发布后它又
# 只覆盖到 d8be2d0826d8，不含当时的线上标签 053222e0e8d0。本脚本把补账变成固定动作。
#
# 为什么用 merge-tree + commit-tree 而不是 `git checkout main && git merge`：
# 这一步跑在 `make deploy` 的尾巴上，此时工作树必须保持原样（playbook/ 是刚构建出来的
# 发布产物，切分支会让后续核验对着错的东西）。整段只动 ref，不碰工作区、不碰 HEAD。
#
# 只在满足全部条件时才推：发布 commit 已在远端分支上、合并**零内容变更**、无冲突。
# 任一不满足就退出让人工处理——宁可留一条待办，不可把内容带进 main 却当成补账。
set -euo pipefail

REMOTE="${P2S_REMOTE:-origin}"
MAIN_REF="${P2S_MAIN_REF:-main}"

die() { printf '✗ %s\n' "$*" >&2; exit 1; }

git merge-tree --write-tree HEAD HEAD >/dev/null 2>&1 \
  || die "本机 git 不支持 \`merge-tree --write-tree\`（需 ≥2.38），当前 $(git --version)。请升级后重试，或手工执行等价的 --no-ff 合并并确认零文件变更。"

HEAD_SHA="$(git rev-parse HEAD)"
SHORT="${HEAD_SHA:0:12}"
BRANCH="$(git rev-parse --abbrev-ref HEAD)"

[ "$BRANCH" != "HEAD" ] || die "当前是 detached HEAD，先切回发布分支再跑这一步"
if [ "$BRANCH" = "$MAIN_REF" ]; then
  echo "✓ 当前就在 $MAIN_REF 上（线上标签即 ${SHORT}），无需同步"
  exit 0
fi
# 只看已跟踪改动：untracked 文件（.impeccable/、e.txt 等临时物）不进任何 commit，
# 与「main 对齐到已发布 commit」这个操作无关，不应卡住补账。
[ -z "$(git status --porcelain --untracked-files=no)" ] || die "工作树有未提交改动：同步 main 要求 HEAD 就等于刚发布的内容"

git fetch -q "$REMOTE" "$BRANCH" "$MAIN_REF" 2>/dev/null \
  || die "从 $REMOTE 取 $BRANCH / $MAIN_REF 失败（本步骤需要网络）"

# ① 没推上远端的提交不该被推成主线
git merge-base --is-ancestor "$HEAD_SHA" "$REMOTE/$BRANCH" \
  || die "HEAD ${SHORT} 不在 $REMOTE/$BRANCH 上。先 \`git push $REMOTE $BRANCH\`，再同步 main——否则 main 会收到一份远端从未有过的代码。"

# ② 幂等：已覆盖就什么都不做
if git merge-base --is-ancestor "$HEAD_SHA" "$REMOTE/$MAIN_REF"; then
  echo "✓ $REMOTE/$MAIN_REF 已覆盖 ${SHORT}，无需动作"
  exit 0
fi

# ③ 预演合并，要求「零内容变更」——main 那边只能是不带文件的补账合并
if ! MERGED="$(git merge-tree --write-tree "$REMOTE/$MAIN_REF" "$HEAD_SHA" 2>&1)"; then
  printf '✗ 预演合并未通过（冲突或 merge-tree 报错），拒绝自动同步：\n%s\n' "$MERGED" >&2
  die "请人工合并 $BRANCH → $MAIN_REF 后再发布，或改用「从 main 发布」的流程"
fi
MERGED_TREE="$(printf '%s\n' "$MERGED" | head -n 1)"
HEAD_TREE="$(git rev-parse "${HEAD_SHA}^{tree}")"
if [ "$MERGED_TREE" != "$HEAD_TREE" ]; then
  die "合并会带入内容变更（merged tree ${MERGED_TREE:0:12} ≠ HEAD tree ${HEAD_TREE:0:12}）。说明 $MAIN_REF 上有本分支没有的文件改动，那不是补账而是真实分叉，须人工裁定后再并。"
fi

NEW_COMMIT="$(git commit-tree "$MERGED_TREE" \
  -p "$REMOTE/$MAIN_REF" -p "$HEAD_SHA" \
  -m "Merge branch '$BRANCH' — 主线覆盖线上发布标签 ${SHORT}

由 make deploy 第 8 步（deploy/sync_main.sh）自动产生。
零文件变更：合并树与 $BRANCH 的树逐位相同（${HEAD_TREE:0:12}），main 侧只贡献补账的合并形状。
这一步存在的意义是让「线上不可变标签对应的提交可从 main 到达」成为流程保证，而不是事后手工补。")"

# ④ 非 force 推送：NEW_COMMIT 以 origin/main 为第一父，天然是快进；
#    若远端 main 在此期间动了，push 会被拒，而不是覆盖别人的提交。
git push "$REMOTE" "${NEW_COMMIT}:refs/heads/${MAIN_REF}" \
  || die "push 被拒：$REMOTE/$MAIN_REF 在本次操作期间前进了。重新 fetch 后再跑 \`make sync-main\`，不要用 --force。"

# 本地 main 只在「不丢东西」的前提下顺手推进
if git rev-parse --verify -q "refs/heads/$MAIN_REF" >/dev/null; then
  if git merge-base --is-ancestor "$MAIN_REF" "$NEW_COMMIT"; then
    git update-ref "refs/heads/$MAIN_REF" "$NEW_COMMIT"
    echo ">>> 本地 $MAIN_REF 同步到 ${NEW_COMMIT:0:12}"
  else
    echo ">>> ⚠ 本地 $MAIN_REF 含 $REMOTE 没有的提交，未动它（远端已前进，本地留给人工处理）"
  fi
fi

# ⑤ 回读验证，不看本地缓存
git fetch -q "$REMOTE" "$MAIN_REF"
git merge-base --is-ancestor "$HEAD_SHA" "$REMOTE/$MAIN_REF" \
  || die "推送后回读失败：$REMOTE/$MAIN_REF 仍不含 ${SHORT}"
echo "✓ $REMOTE/$MAIN_REF 现覆盖线上标签 ${SHORT}（新 tip ${NEW_COMMIT:0:12}，零文件变更）"
