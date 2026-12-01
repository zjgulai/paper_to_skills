#!/bin/sh
set -eu

TEST_DIR="/tmp/p0-6i-a-20260814T114530p0800"
CANDIDATE="$TEST_DIR/skills.conf.candidate"
TEST_MAIN="$TEST_DIR/nginx.conf"
TEST_MAIN_NEW="$TEST_DIR/nginx.conf.new"
SCRIPT_COPY="$TEST_DIR/isolated_nginx_test.sh"
EXPECTED_CANDIDATE="d624fe73f4ef4e5c39e68dcf2d0fe0002ab0a00313cde5b760cab0f15192877d"
EXPECTED_ACTIVE="0d446f0673c38caaed854392677d4be77674b2ecbf7ff78b3eba1905ed3aa162"

cleanup() {
    rm -f "$TEST_MAIN_NEW" "$TEST_MAIN" "$CANDIDATE" "$SCRIPT_COPY"
    rmdir "$TEST_DIR" 2>/dev/null || true
}
trap cleanup EXIT

test -f "$CANDIDATE"
test "$(sha256sum "$CANDIDATE" | cut -c1-64)" = "$EXPECTED_CANDIDATE"
test "$(sha256sum /etc/nginx/skills.conf | cut -c1-64)" = "$EXPECTED_ACTIVE"

cp /etc/nginx/nginx.conf "$TEST_MAIN"
test "$(grep -Fc 'include /etc/nginx/skills.conf;' "$TEST_MAIN")" = "1"
sed "s|include /etc/nginx/skills.conf;|include $CANDIDATE;|" "$TEST_MAIN" > "$TEST_MAIN_NEW"
mv "$TEST_MAIN_NEW" "$TEST_MAIN"
test "$(grep -Fc "include $CANDIDATE;" "$TEST_MAIN")" = "1"

nginx -t -c "$TEST_MAIN"
test "$(sha256sum /etc/nginx/skills.conf | cut -c1-64)" = "$EXPECTED_ACTIVE"
printf 'isolated_nginx_syntax=PASS\n'
printf 'candidate_sha256=%s\n' "$EXPECTED_CANDIDATE"
printf 'active_skills_conf_unchanged=%s\n' "$EXPECTED_ACTIVE"
