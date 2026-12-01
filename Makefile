# paper2skills Makefile
# Usage: make build | make lint | make deploy | make check

ROOT    := $(shell pwd)
VAULT   := $(ROOT)/paper2skills-vault
OUT     := $(ROOT)/playbook
PYTHON  := python3
BUILD   := paper2skills-skills/playbook-generator/scripts/build_playbook.py
CHECK   := paper2skills-skills/playbook-generator/scripts/check_internal_links.py
CONTRACT_TESTS := mas/tests paper2skills-services/tests paper2skills-skills/playbook-generator/tests

.PHONY: build lint contract-tests check deploy clean help

help:
	@echo "paper2skills 常用命令:"
	@echo "  make build   — 构建静态网站到 playbook/"
	@echo "  make lint    — 内链完整性检查"
	@echo "  make contract-tests — 运行 MAS、服务与生成器合同测试"
	@echo "  make check   — build + lint 完整校验"
	@echo "  make deploy  — 构建并上传到生产服务器（需设置 P2S_SSH_KEY）"
	@echo "  make clean   — 清理 __pycache__ 和 .DS_Store"

build:
	@echo ">>> Building playbook..."
	$(PYTHON) $(BUILD) --root $(ROOT) --vault $(VAULT) --out $(OUT)
	@$(PYTHON) -c "import json;r=json.load(open('$(OUT)/build-report.json'));print('>>> Build complete: %s Skills / %s Domains / %s Edges' % (r['skill_pages'],r['domains'],r['edges']))"

lint: build
	@echo ">>> Checking internal links..."
	$(PYTHON) $(CHECK) $(OUT) 2>&1 | python3 -c "import sys,json;d=json.load(sys.stdin);sys.exit(0 if d['missing_count']==0 else 1)" \
		&& echo ">>> Links OK" || (echo ">>> BROKEN LINKS FOUND" && exit 1)

contract-tests:
	$(PYTHON) -m pytest -o addopts='' -q $(CONTRACT_TESTS)

check: lint contract-tests
	@echo ">>> app.py syntax check..."
	$(PYTHON) -m py_compile paper2skills-services/app.py && echo ">>> app.py OK"
	@echo ">>> All checks passed ✅"

deploy: check
	@test -n "$(P2S_SSH_KEY)" || (echo "ERROR: P2S_SSH_KEY not set" && exit 1)
	@echo ">>> Packaging static site + services + deploy..."
	tar -czf /tmp/p2s-workbench.tar.gz \
		--exclude='*.db' --exclude='__pycache__' --exclude='*.pyc' --exclude='.DS_Store' \
		--exclude='paper2skills-services/tests' --exclude='paper2skills-services/deploy' \
		deploy/ playbook/ paper2skills-services/ .dockerignore
	@echo ">>> Uploading to production (81.68.192.59)..."
	ssh -i "$(P2S_SSH_KEY)" -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new \
		root@81.68.192.59 "mkdir -p /opt/paper2skills-workbench/data"
	RSYNC_RSH="ssh -i $(P2S_SSH_KEY) -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new" \
		rsync -avz --timeout=60 /tmp/p2s-workbench.tar.gz root@81.68.192.59:/tmp/
	ssh -i "$(P2S_SSH_KEY)" -o IdentitiesOnly=yes -o StrictHostKeyChecking=accept-new \
		root@81.68.192.59 \
		"tar -xzf /tmp/p2s-workbench.tar.gz -C /opt/paper2skills-workbench/ && \
		 rm -f /tmp/p2s-workbench.tar.gz && \
		 cd /opt/paper2skills-workbench && \
		 docker compose -f deploy/compose.yml up -d --build --force-recreate"
	@echo ">>> Verifying..."
	@python3 -c "\
import urllib.request, ssl, json; \
ctx = ssl.create_default_context(); \
r = json.loads(urllib.request.urlopen('https://skill.sagegogo.com/build-report.json', timeout=10, context=ctx).read()); \
print(f'✅ Live: {r[\"skill_pages\"]} Skills / {r[\"domains\"]} Domains / {r[\"edges\"]} Edges')"

clean:
	find . -name "__pycache__" -not -path "*/venv/*" -exec rm -rf {} + 2>/dev/null || true
	find . -name ".DS_Store" -not -path "*/venv/*" -delete 2>/dev/null || true
	@echo ">>> Cleaned"
