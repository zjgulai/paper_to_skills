# Task 3 Brief — Claim ledger and candidate evidence gate

## Scope and ownership

The implementer owns:

- a new evidence module under `paper2skills_common/`
- focused standard-library tests under the existing common test layout
- `paper2skills_common/extraction.py`
- `paper2skills_common/workflow.py` only where needed to expose the gate
- `paper2skills-vault/07-资源库/MasterPrompt.md`
- `paper2skills-skills/paper-workflow/SKILL.md`
- `paper2skills-skills/paper-萃取/SKILL.md`
- `paper2skills-skills/paper-审核/SKILL.md`
- an optional small validator CLI under `paper2skills-skills/paper-审核/scripts/`
- `artifacts/p0-evidence-foundation-2026-08-15/task-3-report.md`

Do not mass-edit or backfill the 1,373 legacy Skill cards.

## Objective

Create a machine-checkable evidence contract for every material claim in newly
generated paper-to-Skill candidates. Separate paper findings, local
reproduction, simulations, business assumptions, production observations,
authorized live evidence, and unknowns.

## Required evidence types

| Evidence type | Minimum grade | Meaning |
|---|---|---|
| `PAPER_RESULT` | `L1-public-or-runtime` | Result stated by a cited paper/source |
| `LOCAL_REPRO` | `L2-fixture-or-dry-run` | Locally reproduced with a receipt |
| `SIMULATION` | `LO-S-synthetic` | Synthetic/fixture result with assumptions |
| `BUSINESS_ASSUMPTION` | `L0-unverified` | Forecast or business hypothesis |
| `PRODUCTION_OBSERVED` | `L3-production-read-only` | Read-only production observation |
| `AUTHORIZED_LIVE` | `L4-authorized-live` | Authorized external side effect with receipt |
| `UNKNOWN` | `L0-unverified` | Not established; blocker/next evidence required |

## Minimum claim fields

- `claim_id`
- `statement`
- `evidence_type`
- `evidence_grade`
- `scope`
- source/receipt/assumptions/blocker fields as required by evidence type

The validator must reject unknown fields only where doing so improves safety;
it must always reject missing required evidence and grade/type mismatches.

## Gate behavior

1. Begin with failing unit tests for every evidence type and transition rule.
2. Candidate/selected/extracted states may contain explicit assumptions and
   unknowns, but no unlabelled material claims.
3. `verified`, `reviewed`, and `synced` require a valid ledger and cannot use an
   `UNKNOWN` or unsupported business assumption to substantiate a verified
   claim.
4. `PRODUCTION_OBSERVED` requires a dated read-only receipt; it must not be
   upgraded to `AUTHORIZED_LIVE` without explicit authorization plus a live
   receipt.
5. `LOCAL_REPRO` requires an inspectable local receipt and is never described
   as production proof.
6. Extraction manifests declare the ledger path, schema version, current gate
   status, and validation errors.
7. The workflow verification plan includes the evidence validator before sync.
8. Project instructions use repository-relative paths, remove stale
   `/Users/lute/...` examples in touched sections, and fix the false claim that
   extraction and review can run concurrently on the same output.
9. No downloads, paper extraction, deployment, external sync, or production
   writes are part of this task.

## Verification

- Focused standard-library unit tests, with RED and GREEN receipts.
- Existing `paper2skills_common` tests.
- One valid and several invalid JSON fixture/temporary-ledger checks.
- Dry-run workflow output proving the gate is declared, without external side
  effects.

