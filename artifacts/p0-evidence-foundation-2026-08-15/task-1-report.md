# Task 1 report — deterministic build index and provenance

## Scope and files changed

- `paper2skills-skills/playbook-generator/scripts/build_playbook.py`
  - Added stable `build_search_keywords()` normalization: de-duplicate, sort, then limit to 30.
  - Added `build_provenance()` with Git evidence when available and a SHA-256 source hash.
  - Added `provenance` to `build-report.json` without any local filesystem path.
- `paper2skills-skills/playbook-generator/tests/test_build_determinism.py`
  - Added focused stdlib `unittest` coverage for keyword determinism and unavailable-Git provenance.
- `artifacts/p0-evidence-foundation-2026-08-15/task-1-report.md`
  - This report.

## RED evidence

Command:

```bash
python3 -m unittest discover -s paper2skills-skills/playbook-generator/tests -p 'test_*.py' -v
```

Observed expected failure before production changes:

```text
AttributeError: module 'build_playbook_under_test' has no attribute 'build_search_keywords'
AttributeError: module 'build_playbook_under_test' has no attribute 'build_provenance'
```

The first test-loader attempt exposed a test import registration issue; that test-only setup was corrected before the recorded RED run above. A subsequent full-build RED exposed a missing `root` parameter at the new provenance call site:

```text
NameError: name 'root' is not defined
```

The minimal fix was to pass `root` through `build()` to `render_pages()`.

## GREEN evidence

Focused tests:

```bash
python3 -m unittest discover -s paper2skills-skills/playbook-generator/tests -p 'test_*.py' -v
```

Result:

```text
Ran 2 tests in 0.021s
OK
```

Two independent Python processes also produced the same keyword sequence; the comparison output was `2` identical lines after `sort | uniq -c`.

Full build to a temporary directory outside the repository:

```bash
python3 paper2skills-skills/playbook-generator/scripts/build_playbook.py \
  --root . --vault paper2skills-vault --out /tmp/p2s-task1-final.zCtz5J/playbook
```

Post-build JSON validation imported the generated report and search index, checking the provenance shape, null unavailable-Git fields, no absolute-path provenance values, sorted/deduplicated keywords, and the 30-keyword ceiling. Observed summary:

```json
{
  "report_counts": {"skill_pages": 1373, "domains": 25, "edges": 15337},
  "vcs_state": "unavailable",
  "generator_sha256_length": 64,
  "index_records_checked": 1373
}
```

## Design decisions

- Keyword extraction remains semantically compatible with the previous tag and `problem_solved` token sources; only the ordering and timing of the limit changed.
- Provenance uses `vcs_state`, `commit`, `branch`, `dirty`, and `generator_sha256`. When Git commands cannot establish all evidence, Git fields are `null` and no values are inferred.
- The report records only VCS metadata and a content hash; it deliberately does not include generator or checkout paths.

## Observed limitations

- This checkout has no usable Git evidence, so the validated generated report correctly contains `vcs_state: "unavailable"` and null Git fields. The Git-present branch of `build_provenance()` is designed to collect `HEAD`, branch, and porcelain dirty state, but was not observable in this checkout.
- Generated timestamps remain part of existing build metadata; this task makes search-index membership/order deterministic for identical Skill input, not the entire build byte-for-byte reproducible across time.

## Follow-up review coverage — Git-available provenance

The independent review requested an explicit test for the Git-available branch. Added `test_provenance_maps_git_evidence_without_local_paths`, using only stdlib `unittest.mock` to supply the three `subprocess.run` results.

TDD boundary: the production Git branch already existed and was not changed for this follow-up. Per the task instruction, it was not artificially broken to manufacture a RED. The new test's documented RED expectation is that an incomplete implementation would fail one or more of these assertions: `vcs_state == "git"`, `commit == "abc123"`, `branch == "main"`, `dirty is True`, the SHA-256 match, no temporary local path in provenance, or the exact three Git command invocations.

GREEN command:

```bash
python3 -m unittest discover -s paper2skills-skills/playbook-generator/tests -p 'test_*.py' -v
```

Result:

```text
Ran 3 tests in 0.017s
OK
```

## Boundary

No deployment, remote command, credential use, or external write occurred. The only generated build output was written to `/tmp` for local verification.
