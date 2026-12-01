# Task 1 brief — deterministic build index and provenance

## Ownership

You own only:

- `paper2skills-skills/playbook-generator/scripts/build_playbook.py`
- new focused tests under `paper2skills-skills/playbook-generator/tests/`
- `artifacts/p0-evidence-foundation-2026-08-15/task-1-report.md`

Other agents or the user may be editing the workspace. Do not revert or rewrite
unrelated changes. The workspace has no `.git`; do not initialize Git or claim a
commit.

## Required behavior

1. Search-index keywords must be de-duplicated, deterministically sorted, and only
   then limited to 30 entries. Two independent Python processes given the same Skill
   must emit identical keyword order and membership.
2. `build-report.json` must include an explicit `provenance` object. It must expose:
   - VCS state (`git` or `unavailable`),
   - commit, branch, and dirty state when Git evidence exists,
   - `null` for unavailable Git fields rather than guessing,
   - a SHA-256 hash of the generator source.
3. Public build metadata must not expose an absolute local filesystem path.
4. Existing counts, generated pages, capability truth, and build CLI behavior must
   remain compatible.

## TDD contract

- Write the focused tests first and run them against the current implementation.
- Record the expected RED failure in the report.
- Make the minimum production change, then record the GREEN command and complete
  output summary.
- Tests must exercise imported functions or a real generated report; do not grep
  source text.
- Prefer stdlib `unittest` so this task does not depend on external pytest.

## Verification

At minimum run:

```bash
python3 -m unittest discover \
  -s paper2skills-skills/playbook-generator/tests \
  -p 'test_*.py' -v
```

If a full build is affordable, run it to a temporary output directory outside the
repository and confirm the provenance object is present.

## Report contract

Write the full report to:
`artifacts/p0-evidence-foundation-2026-08-15/task-1-report.md`

Include files changed, RED evidence, GREEN evidence, design decisions, observed
limitations, and an explicit statement that no deployment or external write occurred.
