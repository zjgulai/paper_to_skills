# P0 Evidence Foundation Execution Plan — 2026-08-15

## Scope

This batch implements local release-candidate safeguards only. It does not deploy,
send external messages, enable Agent/Chat/MAS, promote enterprise access, or claim
that the P0-6I-B6 production observation has passed.

## Global constraints

- The workspace has no `.git` metadata, so no commit or exact-SHA claim is allowed.
- All behavior changes use red-green TDD and fresh verification.
- Generated files under `playbook/` are changed only through their source generator.
- Evidence labels must preserve the distinction between public/runtime, synthetic,
  fixture/dry-run, production-read-only, and authorized-live evidence.
- Existing user files and unrelated project changes must not be reverted.

## Task 1 — Deterministic build index and provenance

- Sort and de-duplicate Skill search keywords before applying the 30-keyword limit.
- Add build provenance fields that fail closed when Git metadata is unavailable.
- Add tests proving deterministic keyword membership/order and explicit provenance.

## Task 2 — Mobile consent banner accessibility

- Prevent the analytics-consent banner from obscuring the primary mobile diagnosis
  action at a 390 x 844 viewport.
- Keep analytics opt-in fail closed and keep both consent choices available.
- Add a generated-page contract test for the mobile layout and accessibility hooks.

## Task 3 — Evidence schema and candidate content gate

- Add a machine-readable claim/evidence schema and validator for new candidate cards.
- Allow unknown business outcomes; do not force invented ROI, legal citations, or
  production claims.
- Update the Paper-to-Skill authoring instructions to use the evidence taxonomy.
- Add tests for accepted labels and fail-closed rejection of unsupported claims.

## Task 4 — Integrated verification and receipt

- Run focused tests, service unit tests, the static build, link validation, and a
  two-build deterministic comparison.
- Record commands, outputs, evidence grades, remaining blockers, and production
  exclusions in an append-only local receipt.

## B6 time gate

The natural-expiry condition is 2026-08-15 18:37:19 +08:00. Before that time, only
the existing receipt and observation ledger may be inspected. Reaching the time does
not itself prove expiry behavior; a fresh production-read-only receipt is required.
