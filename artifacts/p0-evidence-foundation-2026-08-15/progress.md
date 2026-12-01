# SDD ledger — plan: docs/ops/P0_EVIDENCE_FOUNDATION_EXECUTION_PLAN_2026-08-15.md

Environment: current workspace has no `.git`; task reports use file diffs and fresh
test output instead of commits. Production deployment and external writes are out of
scope.

## 2026-08-15 13:37 +08:00 — Task 1 complete

- Implemented deterministic search keywords: de-duplicate, sort, then limit.
- Added fail-closed build provenance with generator SHA-256 and explicit
  `vcs_state=unavailable`/null Git fields in this non-Git checkout.
- Focused unittest: 3/3 PASS.
- Fresh isolated full build: 1373 Skills / 25 domains / 15337 valid edges.
- Independent spec review: PASS.
- Independent quality review: PASS after the Git-present branch test was added.
- Evidence: `task-1-report.md` and `/tmp/p2s-root-task1.zhpeLr/playbook/`.
- Boundary: local candidate only; no deploy or external write.

## 2026-08-15 13:57 +08:00 — Task 2 complete

- Added a measured mobile consent reserve, generic focus-overlap correction,
  orientation/viewport remeasurement, accessible non-modal region semantics,
  and idempotent listener/observer/RAF cleanup.
- Generated-preview contract: 4/4 PASS, including offline execution of the
  generated JavaScript through a self-contained Node fake DOM.
- All service contract suites: 66/66 PASS.
- Local browser: portrait reserve 158px and 16px focus clearance; landscape
  844×390 reserve 102px; denial plus subsequent resize kept the body state and
  reserve cleared with zero injected GA scripts.
- Independent spec review: PASS.
- Independent quality review: PASS after behavior coverage and listener cleanup.
- Evidence: `task-2-report.md`.
- Boundary incident: the implementer's first system-Chrome attempt produced a
  Chrome-owned GCM registration attempt that returned an error; no page GA or
  business request, project data, or credential was involved. Accepted browser
  evidence used local/offline controls.
- Boundary: no deployment, production mutation, credential use, or manual edit
  under `playbook/`.

## 2026-08-15 14:37 +08:00 — Task 3 complete

- Added the versioned `paper2skills.claim-ledger.v1` schema and seven evidence
  categories, with fail-closed substantiation rules for verified/reviewed/synced
  transitions.
- Bound ledger, manifest, validator CLI, and workflow to the same non-empty
  candidate ID; repo-relative receipt containment rejects absolute, parent, and
  symlink escapes.
- Hardened L3→L4 promotion with distinct receipts and strict chronology, and
  rejected normalized secret-like extension keys.
- Workflow dry-run is explicitly `planned`; blocked apply is non-zero, has no
  sync stage, and writes no audit run even with default `write_run=True`.
- Evidence contract unittest: 14/14 PASS. Combined Task 3 pytest: 24/24 PASS.
  Pyright: 0 errors, 0 warnings, 0 informations.
- Independent final review: Spec PASS / Quality PASS / Security PASS.
- Evidence: `task-3-report.md`.
- Boundary: no real-paper candidate was promoted, no legacy backfill was run,
  and no deployment, external sync, production write, or network request was
  performed.

## 2026-08-15 14:47 +08:00 — Task 4 verification complete; repository gate NO-GO

- Task 1 determinism/provenance: 3/3 PASS; mobile consent: 4/4 PASS; full
  service discovery: 90/90 PASS.
- Claim-ledger contract: 14/14 PASS; combined evidence/workflow suite: 24/24
  PASS plus 73 subtests; Pyright: 0 errors/warnings/informations.
- Two isolated builds each produced 1561 files, 1373 Skills, 25 domains, and
  15337 valid edges with the same generator SHA-256.
- Raw builds differed in 1541 files because the build timestamp is embedded in
  cache-busting content. After normalizing only the declared ISO timestamp and
  its compact derivative, differing files were 0. Raw byte reproducibility is
  therefore not claimed.
- Link checker: 1537 HTML / 86668 references / 0 missing.
- Full MAS suite: 108 PASS / 1 FAIL plus 73 subtests. The failure is a legacy
  Markdown health check covering three `0x01` bytes and three invalid-UTF-8
  records dated before this batch. Repository-wide gate remains NO-GO.
- Independent Task 4 review: Spec PASS / Quality PASS / Evidence PASS /
  Security PASS.
- Evidence: `final-local-verification-receipt.md`.

## 2026-08-15 14:47 +08:00 — B6 pre-expiry read-only inspection

- Existing manifest remains `in_progress_waiting_for_natural_expiry`.
- Local observation snapshot contains one 2026-08-14 sample; it does not prove
  natural expiry behavior.
- The time condition `2026-08-15 18:37:19 +08:00` has not been reached.
- No SSH, production request, deployment, credential use, or external mutation
  was performed. B6 remains pending and general availability remains NO-GO.

## 2026-08-15 22:16 +08:00 — Repository Markdown health recovered

- Preserved all six pre-repair inputs under
  `artifacts/p0-markdown-health-recovery-2026-08-15/originals/` with SHA-256
  hashes; nothing was deleted.
- Removed three `0x01` defects with bounded semantic repairs and reconstructed
  three invalid-UTF8 legacy paper records from the locally verified eight-page
  PDF. New records are explicitly labeled as reconstructions.
- Focused Markdown health gate: 1/1 PASS; direct scanner: 0 findings.
- Compliance template regression: 3/3 PASS.
- Fresh full MAS suite: 109 PASS plus 73 subtests.
- Repository-local P0 gate is now GREEN for this health issue.
- Evidence: `artifacts/p0-markdown-health-recovery-2026-08-15/recovery-receipt.md`.
- Boundary: no deployment, external sync, provider call, production read/write,
  credential use, or new v1 candidate promotion was performed.

## 2026-08-15 22:23 +08:00 — Controlled builds are byte reproducible

- Adopted raw-byte reproducibility as the candidate-build contract.
- Added a single build-time boundary with standard `SOURCE_DATE_EPOCH` support
  and explicit `--source-date-epoch` override; invalid values fail closed.
- Focused determinism tests: 6/6 PASS plus 4 subtests.
- Commercial preview contract: 4/4 PASS; full service discovery: 90/90 PASS.
- Two isolated full builds each produced 1561 files / 77,493,514 bytes / 1373
  Skills / 25 domains / 15337 edges.
- Raw file-set/content differences: 0; both combined digests are
  `df2e2d51ab8ae68adae7b8d0da0d1e13247399f9f40df7462388baaf37fa4348`.
- Evidence: `artifacts/p0-build-reproducibility-2026-08-15/receipt.md`.
- Boundary: the claim covers controlled generated paths and bytes only; no
  archive/transport/deployment or production action was performed.

## 2026-08-15 22:53 +08:00 — First real v1 Paper-to-Skill candidate reviewed

- Verified the latest relevant primary-source set and selected TaskEvolving,
  arXiv:2608.02163v1, as candidate
  `p2s-2608.02163-verifiable-diagnosis-dag-v1`; selection score 9.16/10 is a
  project-side judgment, not a paper result.
- Saved and inspected the official 25-page PDF. SHA-256:
  `92836a94239f9c455613794cd97d7ac5343e17ed36ca3e6f5cb3745aefb6ac4e`.
- TDD: initial missing-module RED, then 8/8 deterministic standard-library
  behavior tests GREEN.
- Claim Ledger: 9 material claims; extracted, verified, and reviewed targets
  all PASS with 0 errors; candidate binding and all three state transitions
  PASS.
- Skill quality: 8.9/10; 5/5 modules, 7/7 relations resolve, Markdown doctor 0
  findings. Manifest state is `reviewed`, not `synced`.
- Evidence: `artifacts/paper2skill-2608.02163-2026-08-15/reviewed-candidate-receipt.md`.
- Boundary: no synchronization, generated-site publication, deployment,
  production access, provider call, message, credential, or live action.

## 2026-08-15 22:55 +08:00 — B6 post-expiry local audit remains NO-GO

- The natural-expiry time condition is now reached, but clock passage is not an
  expiry-behavior receipt.
- The local B6 ledger still has exactly one `pre_expiry` sample and no
  post-expiry assertion-stop or visitor-downgrade evidence.
- The gate manifest remains `in_progress_waiting_for_natural_expiry`; its two
  pending conditions were not edited or promoted.
- Evidence: `artifacts/p0-evidence-foundation-2026-08-15/b6-post-expiry-local-audit.md`.
- Boundary: no SSH, production request, credential, network call, deployment,
  or mutation. Fresh L3 inspection requires separate explicit read-only
  authorization.

## 2026-08-15 23:04 +08:00 — Final local integrated gate PASS

- Full MAS: 109 passed plus 73 subtests; services: 90/90; build-time contract:
  6 passed plus 4 subtests; candidate: 8/8 and Pyright 0.
- Two final controlled builds each produced 1,562 files / 77,550,055 bytes / 1,374
  Skills / 25 domains / 15,347 valid edges, with identical digest
  `1cea47d8cdb507ea75f9566d7fb8d2e9100fa5de4d796b7141065db631914de3`
  and 0 raw differences.
- Link checker: 1,538 HTML / 86,726 references / 0 missing.
- Reviewed Claim Ledger: 9 claims / pass / 0 errors; Markdown doctor 0; candidate
  secret scan 0 and symlink count 0.
- Evidence: `artifacts/p0-evidence-foundation-2026-08-15/final-execution-receipt.md`.
- Boundary: local integrated gate PASS does not change B6 IN PROGRESS / NO-GO
  and does not authorize sync, deploy, production access, or live actions.

## 2026-08-15 23:12 +08:00 — B6 post-expiry L3 closeout PASS; GA remains NO-GO

- User explicitly authorized only a production read-only post-expiry check with
  configured repository-external SSH identity and a redacted L3 receipt.
- Remote existing observation ledger: 48/48 pre-expiry samples PASS; median
  interval 1,800s, maximum 1,858s, no interval over 2,100s. Ledger before/after
  stayed 48 records / 86,775 bytes / SHA-256 `345aae3a…f05fbc`.
- Fresh L3 at `2026-08-15T23:12:44.066187+08:00`: anonymous and expired canary
  both `200 / visitor / false`; identity endpoint `204` with no assertion.
- Portal/Nginx/p2s healthy or active with 0 restarts; p2s 5xx since grant 0;
  expected source/config hashes exact; reports.db and replay DB unchanged.
- Machine checks: 14/14 PASS. No explicit business/config/database/receipt write,
  replay consumption, restart, deployment, role mutation, secret output, or
  row-content read. Ordinary GET access logging is disclosed; p2s 200 count was
  297 at the last pre-expiry sample and 299 at this probe.
- B6 manifest is now `PASS_LIFECYCLE_OBSERVATION_GA_NO_GO`; pending list is empty,
  while `general_availability` deliberately remains `NO-GO`.
- Evidence: `docs/receipts/P0-6I-B6_POST_EXPIRY_READ_ONLY_CLOSEOUT_RECEIPT.md`
  and `artifacts/p0-6i-b6-production-observation-2026-08-14/POST_EXPIRY_L3_READ_ONLY_RECEIPT.json`.

## 2026-08-15 23:54 +08:00 — P0-7A shared statement governance local candidate PASS

- Added the shared `paper2skills.statement.v1` renderer for Skill detail,
  Agent catalog/current demo-output closed state, and the maturity evidence hold.
- Commercial statements missing sample, baseline, time window, currency, or
  method now fail closed to `awaiting_enterprise_validation` and visibly show
  `待企业数据验证`.
- Added deterministic generated `assets/evidence-audit.json`: 30 sampled claims,
  30/30 traceable to type/source/status/boundary, 0/30 metadata-complete, and
  30/30 still awaiting enterprise validation.
- TDD: initial missing-contract RED, 6/6 GREEN; visual review found over-tall
  Agent evidence cards, followed by a compact-variant RED and 7/7 GREEN.
- Fresh final checks: generator 13/13, services 90/90, compile PASS, Pyright 0,
  isolated
  build 1374 Skills / 25 domains / 15347 edges, and 1538 HTML / 86726 references /
  0 missing.
- Browser: desktop/mobile Agent, mobile Skill, and desktop maturity surfaces all
  had visible evidence labels and zero horizontal overflow; 26 compact Agent
  statements measured 122px desktop and 107px mobile.
- Known boundary: the local static server has no `/api/capabilities`; Chart.js and
  D3 CDN requests were deliberately blocked, so offline Skill charts remain a
  separate future task.
- Evidence: `artifacts/p0-7-evidence-governance-2026-08-15/receipt.md`.
- Boundary: local L2 candidate only; no deployment, production request, provider,
  external sync, role change, database write, credential read, GA, or customer
  evidence claim.

## 2026-08-16 00:08 +08:00 — P0-7A completion-suite environment audit

- The P0-7A scoped gates remain green: generator 13/13, services 90/90,
  controlled build/link/browser checks PASS, and Pyright reports 0 findings.
- The repository-wide `pyproject` suite did not reach test execution under the
  stale Python 3.14 environment: collection reported 12 binary-loading errors.
- A compatible existing Python 3.12 runtime reduced the collection failure to
  three Matplotlib imports; its NumPy, Pandas, PyTorch, scikit-learn, and SciPy
  imports are version-consistent, but no compatible Matplotlib is installed.
- An offline-only temporary environment could not resolve Matplotlib from the
  existing cache. No network download, dependency repair, test skip, or fake
  module was used.
- Repository-wide suite status is therefore `COLLECTION_BLOCKED_ENVIRONMENT`,
  not PASS. This does not invalidate the scoped P0-7A evidence and does not
  promote complete P0-7, deployment, or GA.

## 2026-08-16 01:00 +08:00 — P0-7B full declared-claim migration local scoped PASS

- Migrated the current homepage diagnosis contract, Skill index cards, global
  search previews, 37 Playbooks, and 19 Solutions to the shared
  `paper2skills.statement.v1` evidence contract.
- Replaced the 30-claim sample as the completion signal for this scope with
  `paper2skills.commercial-claim-audit.v2`: 6,746/6,746 declared claims are
  traceable, 4,208/4,208 generated statement scopes are present, and sampling
  is not used.
- All 4,236 commercial metric claims lack at least one required business field;
  0 are metadata-complete and 4,236 remain
  `awaiting_enterprise_validation`.
- TDD started with 6/6 missing-contract failures and reached GREEN. Browser QA
  then found that `_post_build_patch()` overwrote the canonical search asset;
  a generated-asset regression test reproduced the defect before the duplicate
  implementation was removed. Focused contracts are now 7/7 GREEN.
- Fresh gates: generator 20/20, services 90/90, declared `pyproject` suite
  109 passed / 1 environment preflight skipped / 73 subtests, compile PASS,
  Pyright 0, controlled build 1,374 Skills / 25 domains / 15,347 edges, and
  86,726 internal references / 0 missing.
- Desktop 1280x900 and mobile 390x844 browser checks covered search, Skills,
  Playbook, Solution, and homepage scopes with zero horizontal overflow. Only
  localhost static requests were observed; the sole console noise was a local
  favicon 404.
- A full generated-HTML residual token scan found 38 pages with metric/time
  tokens and no evidence scope: 32 Workflows, `ai-roadmap.html`, and five pages
  requiring manual semantic review. Therefore complete P0-7 remains
  `IN_PROGRESS`; the next independent gate is P0-7C.
- Evidence:
  `artifacts/p0-7b-full-evidence-governance-2026-08-16/receipt.md` and
  `artifacts/p0-7b-full-evidence-governance-2026-08-16/gate-summary.json`.
- Boundary: local L2 only; no install/download, SSH, production request,
  deployment, restart, provider call, Feishu send, GA activation, credential
  access, role mutation, database write, or customer-evidence claim.
