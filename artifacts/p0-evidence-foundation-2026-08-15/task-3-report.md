# Task 3 report — claim ledger and candidate evidence gate

## Outcome and boundary

Implemented a standard-library-only `paper2skills.claim-ledger.v1` contract for
**newly generated candidates**. The contract separates seven evidence types,
validates their minimum fields and exact grade/scope mapping, and fail-closes
workflow promotion when the ledger is absent or invalid.

This is local candidate infrastructure only. No paper was downloaded or
extracted, no legacy Skill was edited, no external source was fetched, and no
deployment, sync, provider call, credential use, or production write occurred.
The dry-run selected candidate remains `not_evaluated`; this report does not
claim that candidate has passed the evidence gate.

## Files changed

- `paper2skills_common/evidence.py`
  - Defines the v1 schema, seven type/grade/scope mappings, structured validation
    reports, claim/ledger validation, and evidence reclassification checks.
  - Requires repository-relative, timezone-dated, inspectable receipt files for
    local/synthetic/production/live receipts.
  - Binds a ledger to an expected candidate when requested; L3-to-L4 promotion
    requires distinct resolved receipts and strict authorization chronology.
  - Allows safe extension metadata but rejects normalized secret-like field
    variants, including camelCase and separator variants.
- `paper2skills_common/extraction.py`
  - Keeps the existing state sequence, but requires a valid ledger from
    `extracted` onward and substantiating evidence for
    `verified`/`reviewed`/`synced`.
  - New manifests require a stable non-empty `topic_id`, bind it as
    `candidate_id`, and declare `claim_ledger_path`,
    `claim_ledger_schema_version`, `evidence_gate_status`, and
    `evidence_validation_errors`.
- `paper2skills_common/workflow.py`
  - Declares an `evidence_gate` stage before the verification plan and sync
    dry-run.
  - Places the candidate-bound evidence validator first in
    `required_before_sync`.
  - Reports dry-run as plan-only `planned`; apply fails closed as `blocked`
    with no sync stage until the evidence gate is actually run and passed.
- `paper2skills-skills/paper-审核/scripts/validate_evidence_ledger.py`
  - Dependency-free local JSON validator; accepts only repository-relative
    ledger input resolving inside the root, requires the expected candidate ID,
    exits 0 only for a valid matching ledger, and otherwise exits non-zero.
- `mas/tests/test_evidence_ledger.py`
  - Focused stdlib `unittest` coverage of seven evidence types, field safety,
    workflow transitions, manifest integration, and valid/invalid CLI fixtures.
- `mas/tests/test_incremental_workflow.py`
  - Consumer-level assertions for dry-run gate order and non-passing state.
- `paper2skills-vault/07-资源库/MasterPrompt.md`
- `paper2skills-skills/paper-workflow/SKILL.md`
- `paper2skills-skills/paper-萃取/SKILL.md`
- `paper2skills-skills/paper-审核/SKILL.md`
  - Add the companion-ledger contract, use repository-relative paths, and make
    extraction then review serial for the same output. Different candidates may
    still use a pipeline after each extraction artifact is frozen.

## Contract summary

| Evidence type | Exact minimum grade | Required evidence |
|---|---|---|
| `PAPER_RESULT` | `L1-public-or-runtime` | cited `source` with citation and locator |
| `LOCAL_REPRO` | `L2-fixture-or-dry-run` | local, dated, inspectable receipt |
| `SIMULATION` | `LO-S-synthetic` | assumptions plus synthetic receipt |
| `BUSINESS_ASSUMPTION` | `L0-unverified` | assumptions plus next evidence |
| `PRODUCTION_OBSERVED` | `L3-production-read-only` | dated read-only production receipt |
| `AUTHORIZED_LIVE` | `L4-authorized-live` | explicit authorization plus live receipt |
| `UNKNOWN` | `L0-unverified` | blocker plus next evidence |

Every claim also requires `claim_id`, `statement`, structured `scope`, and
`supports_candidate_verification`. `UNKNOWN` and `BUSINESS_ASSUMPTION` must set
the last field to false. They may remain as explicit context at later gates, but
cannot substantiate verification.

`LO-S-synthetic` intentionally follows the exact spelling in the Task 3 brief.

## TDD receipts

### Initial RED — all contract tests existed before production code

Command:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover \
  -s mas/tests -p 'test_evidence_ledger.py' -v
```

Observed before `paper2skills_common/evidence.py` existed:

```text
Ran 10 tests in 0.004s
FAILED (failures=10)
AssertionError: paper2skills_common.evidence is required:
No module named 'paper2skills_common.evidence'
```

The workflow consumer was also RED before integration:

```bash
PYTHONDONTWRITEBYTECODE=1 \
PYTHONPATH=venv/lib/python3.14/site-packages \
python3.14 -m pytest \
  mas/tests/test_incremental_workflow.py::test_workflow_dry_run_chains_stages_without_writing_run_file -q
```

```text
FAILED ... At index 4 diff: 'verification_plan' != 'evidence_gate'
```

### Follow-up RED — receipt inspection cannot omit project root

After the first GREEN, self-review found that a direct API caller could omit
`project_root`, preventing inspection of a relative receipt. A regression test
was added first and failed for the intended behavior:

```text
AssertionError: True is not false
```

The minimal change now returns a validation error stating that `project_root`
is required before any receipt-backed claim can be valid.

### Independent review RED — three HIGH gates

Six focused regression tests were added before the review fixes. They exercised
candidate binding, CLI containment, distinct resolved L3/L4 receipts, and the
authorization time window. The first run was RED:

```text
Ran 6 tests in 0.334s
FAILED (failures=12)
```

The failures showed the intended gaps: a reused receipt and a symlink alias to
the same receipt were accepted, invalid authorization times were accepted, the
transition API had no `expected_candidate_id`, manifests lacked
`candidate_id`, and the CLI neither required candidate binding nor performed
the new containment checks.

After the minimal HIGH fixes, the same focused command was GREEN:

```text
Ran 6 tests in 0.350s
OK
```

### Independent review RED — secret variants, workflow state, and typing

- The new secret-variant regression was RED with six unblocked camelCase or
  separator variants.
- The two workflow regressions were `FF`: dry-run still said `completed`, and
  apply exited 0 instead of failing closed.
- After the test annotations were narrowed, Pyright exposed one remaining test
  assignment error. The pre-fix test-file baseline had ten errors.

The minimal fixes normalize only known secret-bearing key names, make dry-run
plan-only and apply blocked, and use explicit test container types. The narrow
`pytest` import ignore remains limited to the environment-only missing-import
diagnostic.

### Final MEDIUM RED/GREEN — blocked apply must not write an audit run

A real workflow regression was added with `dry_run=False`, `write_run=True`,
and a temporary output directory. Before the fix it failed at the expected
observable side effect:

```text
FAILED test_workflow_blocked_apply_does_not_write_audit_run
AssertionError: assert 'run_path' not in result
1 failed
```

The minimal production change permits audit-run writing only when
`write_run and (dry_run or candidate_gate_passed)`. The focused rerun was:

```text
1 passed in 14.07s
```

The regression also asserts `status: blocked`,
`candidate_gate_passed: false`, no sync stage, no `run_path`, and an empty
temporary output directory. Dry-run audit writing remains allowed.

### GREEN

Focused stdlib command:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover \
  -s mas/tests -p 'test_evidence_ledger.py' -v
```

Result:

```text
Ran 14 tests
OK
```

Existing common workflow tests plus the new contract tests:

```bash
PYTHONDONTWRITEBYTECODE=1 \
PYTHONPATH=venv/lib/python3.14/site-packages \
python3.14 -m pytest \
  mas/tests/test_incremental_workflow.py mas/tests/test_evidence_ledger.py -q
```

Result:

```text
........................  [100%]
24 passed
```

Static typing of all Task 3 implementation and test files:

```bash
pyright \
  paper2skills_common/evidence.py \
  paper2skills_common/extraction.py \
  paper2skills_common/workflow.py \
  paper2skills-skills/paper-审核/scripts/validate_evidence_ledger.py \
  mas/tests/test_evidence_ledger.py \
  mas/tests/test_incremental_workflow.py
```

```text
0 errors, 0 warnings, 0 informations
```

The system `python3` has no `pytest`, and the checked-in `venv/bin/pytest`
shebang points to an unavailable historical interpreter path.
No package was installed. The existing Python 3.14 interpreter was used with
the checked-in venv site-packages via `PYTHONPATH`.

## Example valid ledger

This minimal example is valid for `verified` because it has one concrete claim
that may substantiate verification:

```json
{
  "schema_version": "paper2skills.claim-ledger.v1",
  "candidate_id": "CANDIDATE-001",
  "material_claims_complete": true,
  "claims": [
    {
      "claim_id": "claim-paper-001",
      "statement": "The cited source reports the stated result.",
      "evidence_type": "PAPER_RESULT",
      "evidence_grade": "L1-public-or-runtime",
      "scope": {
        "environment": "paper-or-public-source",
        "subject": "Table 2 result"
      },
      "supports_candidate_verification": true,
      "source": {
        "citation": "Example et al. (2026)",
        "locator": "Table 2"
      }
    }
  ]
}
```

## Example invalid ledgers

The temporary-fixture CLI test rejects all of these independently:

1. A `PAPER_RESULT` with `L4-authorized-live` instead of its exact L1 grade.
2. A `PAPER_RESULT` with no `source`.
3. Malformed JSON.

Additional unit cases reject:

- absolute, parent-traversing, missing, undated, timezone-less, or wrong-mode
  receipt paths;
- a `LOCAL_REPRO` receipt when `project_root` is absent, because the file is not
  inspectable;
- `UNKNOWN` or `BUSINESS_ASSUMPTION` with
  `supports_candidate_verification: true`;
- an all-unknown/all-assumption ledger at a verified/reviewed/synced gate;
- duplicate claim IDs, missing statements, an empty claim list, wrong schema,
  or `material_claims_complete: false`;
- an L3 production observation upgraded to L4 without explicit authorization,
  a distinct resolved live receipt, or the exact chronology
  `previous.observed_at < authorized_at <= next.observed_at` (equality at the
  live receipt boundary is valid; equality at the prior receipt is not);
- a ledger missing the expected candidate binding or whose candidate ID differs
  from the manifest/workflow candidate;
- absolute, parent-traversing, or symlink-escaping CLI ledger input;
- secret-like extension keys such as `apiKey`, `clientSecret`, `accessToken`,
  `privateKey`, and `password` across case/separator variants, while ordinary
  keys such as `password_policy` and `monkey` remain forward-compatible.

## Dry-run receipt

The workflow was executed with `write_run=False`, `dry_run=True`, and no external
operation. The bounded summary was:

```json
{
  "dry_run": true,
  "workflow_status": "planned",
  "candidate_gate_passed": false,
  "stage_order": [
    "doctor",
    "graph_gaps",
    "candidate_queue",
    "extraction_bundle",
    "evidence_gate",
    "verification_plan",
    "sync_dry_run",
    "inventory_snapshot"
  ],
  "schema_version": "paper2skills.claim-ledger.v1",
  "candidate_evidence_gate_status": "not_evaluated",
  "candidate_evidence_errors": ["claim_ledger_not_validated"],
  "evidence_stage_status": "not_run",
  "sync_dry_run_status": "planned",
  "external_side_effects": false,
  "validator_is_first_before_sync": true,
  "run_path_present": false
}
```

`workflow_status: planned` is plan-only success. The candidate evidence gate
explicitly remains `not_evaluated` / `not_run`, and
`candidate_gate_passed` remains false.

The bounded apply regressions exit non-zero at the CLI and, even when the
direct API is explicitly called with `write_run=True`, return:

```json
{
  "dry_run": false,
  "workflow_status": "blocked",
  "candidate_gate_passed": false,
  "blockers": ["evidence_gate_not_run_or_passed"],
  "sync_stage_present": false,
  "run_path_present": false
}
```

This is a local fail-closed receipt, not evidence of a successful apply or sync.

## Compatibility boundary

- No backfill or mass edit was performed on the 1,373 legacy Skill pages.
- Existing legacy bundle manifests are left byte-for-byte untouched. They may
  lack v1 ledger fields; this implementation does not reinterpret their dated
  historical `verified` text as fresh evidence.
- New manifests created at `candidate` or `selected` may declare an absent
  ledger only as `not_evaluated`. Building a new `extracted`, `code_created`,
  `verified`, `reviewed`, or `synced` manifest without a suitable ledger raises
  `ValueError`.
- The existing two-argument transition API remains compatible for
  `candidate -> selected` only. Evidence-gated transitions now require explicit
  `ledger=`, `project_root=`, and a non-empty matching
  `expected_candidate_id=`.
- Unknown safe extension fields are ignored by the v1 validator and never count
  as evidence. Secret-like unknown fields are rejected for safety.

## Unfinished and intentionally unverified

- No current candidate ledger was authored from a real paper, so no current
  candidate has passed this gate.
- Source truth is not fetched or semantically re-proven by the validator; it
  checks a citation contract and local receipt inspectability.
- No production-read-only receipt, live authorization, or live-action receipt
  was created by this task.
- No legacy manifest migration utility or batch backfill was added.
- No deployment, external sync, production write, browser action, or network
  request was run.
- This workspace has no `.git`, so no commit/diff/dirty-state receipt is
  available. Verification is bound to fresh file-level tests and commands.

## Memory used

- `MEMORY.md:147-149` was used only for the boundary that dated screen-observed
  paper_to_skills state is routing context, not current external proof.
- `MEMORY.md:251-254` reinforced that screen-visible test/canary text must not be
  promoted to a current gate result without reopening the actual receipt.
- Those registry entries reference Chronicle/Skysight summaries with
  `thread_id=None`; no rollout UUID is available, and no rollout summary was
  opened or used.
