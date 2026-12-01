# P0-6A build and test evidence

Date: 2026-08-13 (Asia/Shanghai)

## Commands

```bash
python3 -m py_compile \
  paper2skills-services/app.py \
  paper2skills-services/feishu_oauth.py \
  paper2skills-skills/playbook-generator/scripts/build_playbook.py

python3 -m unittest discover \
  -s paper2skills-services/tests -p 'test_*.py' -q

python3 paper2skills-skills/playbook-generator/scripts/build_playbook.py \
  --root . --vault paper2skills-vault --out playbook
```

## Result

- Python compile: PASS; the four prior invalid-escape `SyntaxWarning` messages were removed.
- Automated tests: `29 tests`, PASS in `0.621s`.
- Full build: exit 0.
- Build report: `1373` Skill pages / `25` domains / `15337` valid graph edges.
- Static reference contract: `37` Playbooks / `1112` handbook references / `194` solution references.
- Generated at: `2026-08-13T15:46:06`.
- Shared truth semantic parity: service JSON equals generated JSON after parsing.

## Pre-existing non-blocking debt

The build still reports 14 `dup_ps` content warnings. They pre-date P0-6A and do not affect capability gating, but remain P0-7 content-governance debt.
