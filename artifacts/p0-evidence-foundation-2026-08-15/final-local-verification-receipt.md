# P0 evidence foundation — local verification receipt

- Observed at: `2026-08-15 14:45:55 +08:00`
- Scope: local candidate only
- Production deployment / sync / provider call / credential use: **not run**
- Workspace VCS evidence: **unavailable** (`.git` is absent)
- Scoped Task 1–3 verdict: **PASS**
- Repository-wide local gate: **NO-GO** until the six legacy Markdown health
  findings below are repaired and the full MAS suite is green
- B6 natural-expiry observation: **not yet due / not evaluated**; the time
  condition is `2026-08-15 18:37:19 +08:00`

## Fresh verification matrix

| Check | Result | Evidence grade |
|---|---:|---|
| Deterministic search/provenance unittest | 3/3 PASS | L2 local reproduction |
| Mobile consent generated-page contract | 4/4 PASS | L2 local reproduction |
| Full service unittest discovery | 90/90 PASS | L2 local reproduction |
| Evidence-ledger stdlib contract | 14/14 PASS | L2 local reproduction |
| Evidence/workflow combined pytest | 24/24 PASS, 73 subtests | L2 local reproduction |
| Task 3 Pyright | 0 errors / 0 warnings / 0 informations | L2 local static check |
| Full static build A | PASS; 1373 Skills / 25 domains / 15337 edges | L2 local reproduction |
| Full static build B | PASS; same counts and source hash | L2 local reproduction |
| Generated internal links | 1537 HTML / 86668 refs / 0 missing | L2 local reproduction |
| Full MAS suite | 108 PASS / 1 FAIL / 73 subtests | L2 local reproduction; gate remains closed |

The full MAS failure is not hidden by the focused green suites. File mtimes place
all six findings on 2026-08-01 or 2026-08-04, before this execution batch, but the
absence of Git metadata prevents a commit-level provenance claim.

## Commands and observations

### Focused and service tests

```bash
python3 -m unittest discover \
  -s paper2skills-skills/playbook-generator/tests \
  -p 'test_build_determinism.py' -v
# Ran 3 tests; OK

python3 -m unittest discover \
  -s paper2skills-services/tests \
  -p 'test_commercial_home_diagnosis_contract.py' -v
# Ran 4 tests; OK

python3 -m unittest discover -s paper2skills-services/tests -v
# Ran 90 tests; OK

PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover \
  -s mas/tests -p 'test_evidence_ledger.py' -v
# Ran 14 tests; OK

PYTHONDONTWRITEBYTECODE=1 \
PYTHONPATH=venv/lib/python3.14/site-packages \
/Users/pray/.local/bin/python3.14 -m pytest \
  mas/tests/test_incremental_workflow.py \
  mas/tests/test_evidence_ledger.py -q -o addopts=''
# 24 passed, 73 subtests passed
```

### Static typing

```bash
pyright \
  paper2skills_common/evidence.py \
  paper2skills_common/extraction.py \
  paper2skills_common/workflow.py \
  paper2skills-skills/paper-审核/scripts/validate_evidence_ledger.py \
  mas/tests/test_evidence_ledger.py \
  mas/tests/test_incremental_workflow.py
# 0 errors, 0 warnings, 0 informations
```

### Two isolated builds

Both commands used the same source tree and separate output roots:

```bash
python3 paper2skills-skills/playbook-generator/scripts/build_playbook.py \
  --root . --vault paper2skills-vault \
  --out /tmp/p2s-integrated-build-a.8LQrnY/playbook

python3 paper2skills-skills/playbook-generator/scripts/build_playbook.py \
  --root . --vault paper2skills-vault \
  --out /tmp/p2s-integrated-build-b.OxVinK/playbook
```

Both builds reported:

- `skill_pages: 1373`
- `domains: 25`
- `edges: 15337`
- `static_reference_contract: 37 playbooks / 1112 handbook refs / 194 solution refs`
- `vcs_state: unavailable`, with `commit`, `branch`, and `dirty` set to `null`
- generator SHA-256
  `c5138f61127aa9d6d1c952c1727526fad1eb7285720e517115f9f3a2d468a2f3`

The generator source independently hashed to the same SHA-256.

### Determinism comparison

- Build A timestamp: `2026-08-15T14:40:05`
- Build B timestamp: `2026-08-15T14:40:46`
- File sets: 1561 vs 1561, with zero one-sided paths
- Raw differing files: 1541
- After replacing only each build's declared ISO timestamp and its compact
  cache-busting derivative: **0 differing files**

Therefore stable content and search membership are reproduced, but the complete
output trees are **not byte-for-byte reproducible** because the timestamp is
embedded in most HTML files. This receipt does not call the raw build deterministic.

### Link validation

```bash
python3 paper2skills-skills/playbook-generator/scripts/check_internal_links.py \
  /tmp/p2s-integrated-build-a.8LQrnY/playbook
```

Observed `1537` HTML files, `86668` checked references, `0` missing references,
and `0` unique missing targets. External and non-file references were skipped by
the checker contract; `/auth/login` remained the declared runtime route.

### Full MAS suite and open blocker

The Python 3.14 test environment did not contain PyYAML. No package was downloaded;
the rerun reused the machine's existing read-only Python 3.12 PyYAML path:

```bash
PYTHONDONTWRITEBYTECODE=1 \
PYTHONPATH=venv/lib/python3.14/site-packages:/opt/homebrew/lib/python3.12/site-packages \
/Users/pray/.local/bin/python3.14 -m pytest mas/tests -q -o addopts=''
```

Result: `1 failed, 108 passed, 73 subtests passed`. The failing governance health
check returned these six legacy findings:

1. `paper2skills-vault/06-增长模型/Skill-New-Product-Opportunity-Mining.md` —
   one byte `0x01` at offset 9733; mtime 2026-08-04.
2. `paper2skills-vault/06-增长模型/Skill-UCB-LDP-Dynamic-Pricing.md` —
   one byte `0x01` at offset 9738; mtime 2026-08-04.
3. `paper2skills-vault/12-ML基础/Skill-Model-Performance-Monitor.md` —
   one byte `0x01` at offset 7153; mtime 2026-08-04.
4. `paper2skills-vault/papers/21-合规决策/2606.01513/extract.md` — invalid UTF-8
   from byte 0 (`0x88`); mtime 2026-08-01.
5. `paper2skills-vault/papers/21-合规决策/2606.01513/notes.md` — invalid UTF-8
   from byte 0 (`0x88`); mtime 2026-08-01.
6. `paper2skills-vault/papers/21-合规决策/2606.01513/verification_report.md` —
   invalid UTF-8 from byte 0 (`0x88`); mtime 2026-08-01.

No repair was attempted because safe recovery of the three binary-looking paper
records needs a source-of-truth decision rather than blind recoding or deletion.

## Browser evidence boundary

Task 2's accepted local browser receipt measured a 158 px portrait reserve, about
16 px focus clearance, a 102 px landscape reserve, denial cleanup, and zero GA
script injection. The implementer's initial system-Chrome attempt caused a
Chrome-owned GCM registration attempt that returned an error. No page GA/business
request, project data, or credential was involved; that process was stopped and
the accepted browser run used local/offline request controls. This is disclosed as
a boundary incident, not described as zero network attempts for the whole task.

## Facts, inference, and unknowns

### Facts

- Task 1–3 focused contracts are green and independently reviewed.
- Link validation is green and normalized generated content is identical.
- The repository-wide MAS gate is red because of six Markdown health findings.
- No new real-paper candidate ledger has been authored or passed.
- No production or external mutation was performed.

### Inference

- The six Markdown findings predate this batch by file mtime and are unrelated to
  the scoped Task 1–3 paths. Without Git history, that is strong local evidence,
  not commit-level proof.
- The evidence foundation is ready for a first bounded candidate extraction, but
  the repository should not be represented as fully green until the health check
  passes.

### Unknown / next evidence

- Recover or replace the three invalid-UTF-8 paper records from a trusted source,
  remove the three confirmed control bytes with before/after receipts, then rerun
  all 109 MAS tests.
- Decide whether byte-reproducible builds are required; if so, inject a fixed build
  epoch or move volatile time metadata outside cache-busted page content.
- Create one real candidate ledger from the recommended-paper queue and run the
  same-candidate extraction → review sequence; no current paper is yet verified.
- At or after `2026-08-15 18:37:19 +08:00`, obtain a fresh L3
  production-read-only B6 receipt under a separately confirmed read-only
  authorization before making any expiry claim.
- Deployment, external sync, provider calls, and live actions remain separate
  authorization gates.

## Integrity hashes for the scoped implementation

```text
c5138f61127aa9d6d1c952c1727526fad1eb7285720e517115f9f3a2d468a2f3  build_playbook.py
95b1c869f71d8088e0c5b8f7b92610746115f2a4b18859239f8b1a18e69b40aa  evidence.py
64778280dcdb8d84a0b8432819cc812991c3611b8112e89b608343c4722f4e96  extraction.py
54aee21636e028e84fbac81f1e35199df7cca9c5bb3784865c44d4a45ffe7b28  workflow.py
2510b78134aac970dc7fe3dab84afaf06a0fa02eca5785c651d9c1d4e568cb70  validate_evidence_ledger.py
dc2861c17cadbd5fc3260b9f1846f3e399f40f411555f68df833de0d24378e2f  test_evidence_ledger.py
6f098ddffb5ffa9282e5942702462210d7114a0f8c976d193c01c3ec8f1d2593  test_incremental_workflow.py
e584b59b8b9baed90a3108ba9d1fd706d5e950622692bb506fec27ab9de4a38f  test_commercial_home_diagnosis_contract.py
```
