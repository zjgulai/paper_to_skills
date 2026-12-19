# paper2skills Makefile
# Usage: make build | make lint | make deploy | make check

# 机器相关取值放 Makefile.local（已 gitignore），不要写进提交文件。
# 必须排在默认值之前：下面全部用 ?=，先赋值的一方才生效。
-include Makefile.local

ROOT    := $(shell pwd)
VAULT   := $(ROOT)/paper2skills-vault
OUT     := $(ROOT)/playbook
# ?= 而不是 :=：macOS 上默认 python3 常常没装 pytest，于是 `make check` 的契约测试
# 在必定失败的那把解释器上跑（CI 自己 pip 安装，不受影响）。留覆盖口给本机 .venv。
PYTHON  ?= python3
BUILD   := paper2skills-skills/playbook-generator/scripts/build_playbook.py
CHECK   := paper2skills-skills/playbook-generator/scripts/check_internal_links.py
WIKIGATE:= paper2skills-skills/playbook-generator/scripts/check_wikilink_ratchet.py
RELGATE:= paper2skills-skills/playbook-generator/scripts/check_relations_ratchet.py
TESTGATE:= paper2skills-skills/playbook-generator/scripts/check_tests_ratchet.py
TOKENS  := paper2skills-skills/playbook-generator/scripts/lint_design_tokens.py
CONTRACT_TESTS := mas/tests paper2skills-services/tests paper2skills-skills/playbook-generator/tests

# --- 唯一发布链路（2026-12-08 用户裁定：81.68.192.59 上的 paper2skills-workbench 栈，域名 skill.sagegogo.com）---
# 本链路 playbook/ 被 COPY 进镜像（deploy/Dockerfile.web），所以回滚点是**镜像标签**，
# 不是 html 目录的 tar 备份。AGENTS.md 里那套 tencent-lighthouse 静态替换链路
# （域名 skills.lute-tlz-dddd.top）已于同一天退役、不再发布，仅保留为历史站点。
# P2S_SSH_KEY 必须是仓库外的绝对路径（不入库）；未知路径首跳是 404，不是旧链路的 302→登录页。
SSH_HOST   ?= root@81.68.192.59
WORK_DIR   ?= /opt/paper2skills-workbench
BACKUP_DIR ?= /opt/paper2skills-workbench-backups
LIVE_URL   ?= https://skill.sagegogo.com
PKG        := /tmp/p2s-workbench.tar.gz
# 一次 make 调用内 NOW 只展开一次，所以回滚点名字、反向断言用的探针路径同属一次部署
NOW        := $(shell date +%Y%m%d-%H%M%S)
# REL_TAG 是镜像标签，compose 又把 latest 指到它，所以它必须能回指一份确定的代码。
# 原先缺 HEAD 时退化成 NOW：标签与代码来源毫无关系；工作树脏时更是拿 commit 短哈希
# 冒充未提交的改动。现在脏改动写进标签（-dirty），并在 live-gate 里挡下来。
GIT_SHA    := $(shell git rev-parse --short=12 HEAD 2>/dev/null)
# 只把已跟踪文件的改动计入脏标记；未跟踪的临时文件（tmp/scratch、e.txt、.impeccable/）
# 不进发布包，不应让镜像标签带 -dirty 或挡住部署
GIT_DIRTY  := $(shell git status --porcelain --untracked-files=no 2>/dev/null | head -1)
REL_TAG    ?= $(GIT_SHA)$(if $(GIT_DIRTY),-dirty)
SSH         = ssh -i "$(P2S_SSH_KEY)" -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new $(SSH_HOST)

.PHONY: build lint lint-tokens lint-wikilinks lint-relations lint-tests pack outbound-check contract-tests check live-gate deploy sync-main clean help

help:
	@echo "paper2skills 常用命令:"
	@echo "  make build   — 构建静态网站到 playbook/"
	@echo "  make pack    — 生成隔离的只读参考目录到 outbound/，不代表 Sage 接入通过"
	@echo "  make outbound-check — 检查当前出口的规则版本、摘要与脱敏结果"
	@echo "  make lint    — 设计 token 一致性 + 内链完整性检查（均先 build）"
	@echo "  make contract-tests — 运行 MAS、服务与生成器合同测试"
	@echo "  make check   — build + lint 完整校验"
	@echo "  make live-gate — 只校验发布授权与发布溯源，不做任何动作"
	@echo "  make deploy  — 构建并上传到生产服务器（需 P2S_SSH_KEY，且需显式 P2S_LIVE_GATE=DEPLOY-AUTHORIZED）"
	@echo "                 可选 REL_TAG=<标签> 覆盖发布标签；默认 <commit 短哈希 12 位>，工作树脏时追加 -dirty"
	@echo "                 （P2S_TAG 是服务端 compose 读的环境变量，由本目标从 REL_TAG 传入，本地传它无效）"
	@echo "                 工作树脏时须另加 P2S_ALLOW_DIRTY=1，否则拒绝发布"
	@echo "                 顺序：门禁 → 校验 → 打包 → 上传比对 → 建回滚点 → 落代码+剪包外残留+文件数硬门禁 → 发布 → 首跳检查 → 同步 origin/main"
	@echo "  make sync-main — 只跑发布链路的第 8 步：让 origin/main 覆盖当前 HEAD（零文件变更的补账合并，只动 ref）"
	@echo " 机器相关取值（P2S_SSH_KEY、PYTHON 等）写进仓库外的 Makefile.local，本文件不硬编码个人路径"
	@echo "  make clean   — 清理 __pycache__ 和 .DS_Store"

build:
	@echo ">>> Building playbook..."
	$(PYTHON) $(BUILD) --root $(ROOT) --vault $(VAULT) --out $(OUT)
	@$(PYTHON) -c "import json;r=json.load(open('$(OUT)/build-report.json'));print('>>> Build complete: %s Skills / %s Domains / %s Edges' % (r['skill_pages'],r['domains'],r['edges']))"

pack:
	@echo ">>> Packing seller-facing outbound artifacts..."
	$(PYTHON) paper2skills-skills/paper-封装/scripts/pack.py --root $(ROOT) --playbook $(OUT) --out $(ROOT)/outbound
	$(PYTHON) paper2skills-skills/paper-封装/scripts/scan_sanitization.py --root $(ROOT)

outbound-check:
	$(PYTHON) paper2skills-skills/paper-封装/scripts/scan_sanitization.py --root $(ROOT)

lint: build lint-tokens lint-wikilinks lint-relations lint-tests
	@echo ">>> Checking internal links..."
	$(PYTHON) $(CHECK) $(OUT) 2>&1 | $(PYTHON) -c "import sys,json;d=json.load(sys.stdin);sys.exit(0 if d['missing_count']==0 else 1)" \
		&& echo ">>> Links OK" || (echo ">>> BROKEN LINKS FOUND" && exit 1)

# 悬空 [[Skill-*]] 棘轮：check_internal_links 只查已构建的 playbook 链接，
# 抓不到 vault 里指向不存在卡片的 wikilink，故以基线冻结存量并只拦新增。
lint-relations:
	@echo ">>> Checking card skill relations..."
	$(PYTHON) $(RELGATE) --ratchet \
		&& echo ">>> Relations OK" || (echo ">>> NEW UNDERLINKED CARDS" && exit 1)

lint-wikilinks:
	@echo ">>> Checking vault wikilinks..."
	$(PYTHON) $(WIKIGATE) --ratchet \
		&& echo ">>> Wikilinks OK" || (echo ">>> NEW DANGLING WIKILINKS" && exit 1)

# 代码模板测试棘轮：新增 model.py 必须同目录带 test_*.py（存量冻结在基线里）。
lint-tests:
	@echo ">>> Checking code-template test coverage..."
	$(PYTHON) $(TESTGATE) --ratchet \
		&& echo ">>> Code tests OK" || (echo ">>> NEW UNTESTED CODE MODULES" && exit 1)

# 设计 token 一致性：只拦 chrome 里的未登记裸色。卡片正文的色值是被讲述的知识
# （对比度夹具、绘图调色板、品牌色引用），不是样式，所以不参与判定。
lint-tokens: build
	@echo ">>> Checking design tokens..."
	$(PYTHON) $(TOKENS) $(OUT) \
		&& echo ">>> Design tokens OK" || (echo ">>> 站点 chrome 有未登记的裸色，见上方清单" && exit 1)

contract-tests:
	$(PYTHON) -m pytest -o addopts='' -q $(CONTRACT_TESTS)

check: lint contract-tests
	@echo ">>> app.py syntax check..."
	$(PYTHON) -m py_compile paper2skills-services/app.py && echo ">>> app.py OK"
	@echo ">>> All checks passed ✅"

# 门禁放在 check 之前：未授权的 `make deploy` 应当立刻退出，而不是先烧掉一次全站构建。
live-gate:
	@test -n "$(P2S_SSH_KEY)" || (echo "ERROR: P2S_SSH_KEY not set — 在仓库外的 Makefile.local 写 \`P2S_SSH_KEY := /绝对路径/私钥.pem\`，或本次命令行传 P2S_SSH_KEY=...（私钥本身不得放进仓库）" && exit 1)
	@case "$(P2S_SSH_KEY)" in /*) : ;; *) echo "ERROR: P2S_SSH_KEY 必须是绝对路径，当前值：$(P2S_SSH_KEY)" && exit 1 ;; esac
	@test -r "$(P2S_SSH_KEY)" || (echo "ERROR: P2S_SSH_KEY 指向的文件不可读（只查存在与可读，不打印内容）" && exit 1)
	@case "$(abspath $(P2S_SSH_KEY))" in $(ROOT)/*) echo "ERROR: 私钥不能放在仓库目录内（$(ROOT)）——改用仓库外的那份副本" && exit 1 ;; esac
	@test -n "$(GIT_SHA)" || (echo "ERROR: 取不到当前 commit，无法为发布打不可变标签（REL_TAG=$(REL_TAG)）" && exit 1)
	@if [ -n "$(GIT_DIRTY)" ]; then \
		[ "$(P2S_ALLOW_DIRTY)" = "1" ] || { echo "ERROR: 工作树有未提交改动，直接发布会让标签 $(REL_TAG) 对应的镜像里含有 commit 里不存在的代码。先提交，或确认接受后加 P2S_ALLOW_DIRTY=1"; exit 1; }; \
		echo "WARN: 正在发布未提交的工作树，标签 $(REL_TAG) 的改动无 commit 可回溯"; \
	fi
	@test "$(P2S_LIVE_GATE)" = "DEPLOY-AUTHORIZED" || (echo "ERROR: 写生产需显式授权：P2S_LIVE_GATE=DEPLOY-AUTHORIZED" && exit 1)
	@echo "✓ 发布门禁通过：来源 $(GIT_SHA) 标签 $(REL_TAG) → $(SSH_HOST) / $(LIVE_URL)"

# 服务端动作全部走 deploy/release_workbench.sh，并以 `ssh "… bash -s" < 脚本` 从本地流式执行。
# 不在 Makefile 里内联远端 shell：`$(SSH) "… $$(…)"` 双层引号会让 make 把 $$ 收成 $，
# 剩下的 $( ) 与 $var 就被**本地** shell 展开——远端拿到的是本地算出来的值。
REMOTE = $(SSH) "CMD=$1 STAMP=$(NOW) REL_TAG=$(REL_TAG) WORK_DIR=$(WORK_DIR) BACKUP_DIR=$(BACKUP_DIR) PKG=$(PKG) bash -s" < deploy/release_workbench.sh

deploy: live-gate check
	@echo ">>> [1/8] 打包（COPYFILE_DISABLE=1：macOS 默认把扩展属性打成 ._ 文件，会一起烘进镜像）..."
	@set -e; COPYFILE_DISABLE=1 tar -czf $(PKG) \
		--exclude='*.db' --exclude='__pycache__' --exclude='*.pyc' --exclude='.DS_Store' \
		--exclude='paper2skills-services/tests' --exclude='paper2skills-services/deploy' \
		deploy/ playbook/ paper2skills-services/ .dockerignore; \
		junk=$$(tar -tzf $(PKG) | grep -c '/\._' || true); \
		test "$$junk" = "0" || { echo "✗ 包内含 $$junk 个 AppleDouble ._ 条目，禁止上传"; exit 1; }; \
		echo "✓ 包内 ._ 条目 = 0；本地 sha256 = $$(shasum -a 256 $(PKG) | cut -d' ' -f1)"
	@echo ">>> [2/8] 上传 + 双端 sha 变量比对（不一致即停，不许肉眼比哈希）..."
	@set -e; \
		RSYNC_RSH="ssh -i $(P2S_SSH_KEY) -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new" \
			rsync -az --timeout=60 $(PKG) $(SSH_HOST):/tmp/; \
		L=$$(shasum -a 256 $(PKG) | cut -d' ' -f1); \
		R=$$($(SSH) "sha256sum $(PKG) | cut -d' ' -f1"); \
		[ "$$L" = "$$R" ] || { echo "✗ sha 不一致，停止：$$L vs $$R"; exit 1; }; \
		echo "✓ 双端 sha 一致 $$L"
	@echo ">>> [3/8] 回滚点（**覆盖任何东西之前**）：给在跑容器的实际镜像打 pre-$(NOW) 并读出旧 build-report 验证，同时备份旧 deploy/"
	@$(call REMOTE,pre-tag)
	@echo ">>> [4/8] 落代码 + 包外残留剪枝 + 文件数硬门禁..."
	@set -e; \
		out=$$($(call REMOTE,extract)); \
		printf '%s\n' "$$out"; \
		srv=$$(printf '%s\n' "$$out" | sed -n 's/^PLAYBOOK_COUNT=//p' | tail -n 1); \
		loc=$$(find playbook -type f ! -name '.DS_Store' ! -name '._*' | wc -l | tr -d ' '); \
		[ -n "$$srv" ] || { echo "✗ 服务端未回传 PLAYBOOK_COUNT，无法比对文件数"; exit 1; }; \
		echo ">>> playbook 文件数硬门禁：服务端=$$srv 本地=$$loc"; \
		[ "$$srv" = "$$loc" ] || { echo "✗ 服务端 $$srv ≠ 本地 $$loc——剪枝未生效或包内清单不完整，禁止构建镜像"; exit 1; }
	@echo ">>> [5/8] 构建并以不可变标签 $(REL_TAG) 发布..."
	@$(call REMOTE,up)
	@echo ">>> [6/8] 服务端容器状态..."
	@$(call REMOTE,status)
	@echo ">>> [7/8] 公网首跳状态码（不跟随 3xx）..."
	@set -e; \
		for u in /healthz /build-report.json /index.html /skills/index.html /assets/graph-data.json; do \
			c=$$(curl -sS -o /dev/null -w '%{http_code}' "$(LIVE_URL)$$u"); \
			echo ">>> 首跳 $$c  $$u"; \
			[ "$$c" = "200" ] || { echo "✗ 期望 200，实际 $$c：$$u"; exit 1; }; \
		done; \
		bad=$$(curl -sS -o /dev/null -w '%{http_code}' "$(LIVE_URL)/nope-does-not-exist-$(NOW).html"); \
		echo ">>> 反向断言（未知路径）= $$bad"; \
		[ "$$bad" = "404" ] || { echo "✗ 未知路径未返回 404（$$bad）——deploy/nginx.conf 是 try_files ... =404，与本链路另一台（skills.lute-tlz-dddd.top 鉴权 302）口径不同，先核对再放行"; exit 1; }
	@python3 -c "import json,sys,urllib.request; \
	l=json.load(open('playbook/build-report.json')); \
	r=json.load(urllib.request.urlopen('$(LIVE_URL)/build-report.json',timeout=20)); \
	print('>>> live  : %s Skills / %s Domains / %s Edges / built %s' % (r['skill_pages'],r['domains'],r['edges'],r.get('generated_at'))); \
	print('>>> local : %s Skills / %s Domains / %s Edges / built %s' % (l['skill_pages'],l['domains'],l['edges'],l.get('generated_at'))); \
	sys.exit(0 if (r['skill_pages'],r['edges'],r.get('generated_at'))==(l['skill_pages'],l['edges'],l.get('generated_at')) else 1)" \
		&& echo "✓ 线上构建与本地一致" || { echo "✗ 线上与本地 build-report 不一致——发布未生效，先查回滚标签再重试"; exit 1; }
	@echo ">>> 已发布标签 $(REL_TAG)。回滚：$(SSH) 'cd $(WORK_DIR) && P2S_TAG=pre-$(NOW) docker compose -f deploy/compose.yml up -d --no-build --force-recreate'"
	@echo ">>> 若本批同时改了 compose.yml / nginx.conf，先解回滚包再执行上面那条：$(SSH) 'tar -xzf $(BACKUP_DIR)/deploy.pre-$(NOW).tar.gz -C $(WORK_DIR)'"
	@echo ">>> [8/8] 同步主线：让 origin/main 覆盖刚发布的标签 $(REL_TAG)..."
	@echo ">>>       （此步失败不动已上线的产物，只说明 main 仍落后；补账跑 make sync-main。"
	@echo "       脏树发布 P2S_ALLOW_DIRTY=1 时它必定拒绝，须先提交再跑）"
	@bash deploy/sync_main.sh

# 发布链路的收尾步骤，也可单独重跑（deploy 的第 8 步就是它）。
# 只动 ref：不切分支、不碰工作树、不 --force。不满足「发布 commit 已推上远端分支 +
# 合并零内容变更 + 无冲突」就退出，宁可留待办也不把真实分叉当补账推进 main。
sync-main:
	@bash deploy/sync_main.sh

clean:
	find . -name "__pycache__" -not -path "*/venv/*" -exec rm -rf {} + 2>/dev/null || true
	find . -name ".DS_Store" -not -path "*/venv/*" -delete 2>/dev/null || true
	@echo ">>> Cleaned"
