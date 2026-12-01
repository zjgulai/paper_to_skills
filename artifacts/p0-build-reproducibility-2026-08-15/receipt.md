# Controlled build-time and byte reproducibility receipt

- Executed at: `2026-08-15 22:23:47 +0800`
- Scope: local static-site generator and commercial preview
- Decision: **raw byte reproducibility is required for controlled candidate builds**
- Gate outcome: **PASS**
- Deployment/external-write/production authority: **not granted and not used**

## Decision boundary

The generator keeps its compatibility behavior for an ordinary local invocation:
it resolves the current wall-clock time once. Candidate/release builds can now set
the standard `SOURCE_DATE_EPOCH` environment variable or pass
`--source-date-epoch`. In that controlled mode, exact output bytes—not normalized
or timestamp-stripped output—are the acceptance criterion.

The explicit CLI value takes precedence over the environment. Invalid, negative,
fractional, empty, and out-of-range epoch values fail closed.

## RED evidence

The new consumer-level tests initially produced six errors:

- `resolve_build_time` did not exist.
- `render_index` did not accept a controlled build date.

This demonstrated that the former implementation independently called
`datetime.now()` for cache keys, report metadata, and homepage freshness.

## Implementation

- Added one `resolve_build_time()` boundary.
- UTC is used when an epoch is supplied; serialization remains the existing
  second-precision, timezone-naive format for compatibility.
- One resolved instant now produces `generated_at`, cache-busting keys, monthly
  digest metadata, graph asset keys, and homepage freshness.
- Added standard environment support plus explicit CLI override.
- Updated the local commercial preview to consume the same clock boundary.
- No generated file under `playbook/` was edited.

Source hashes:

| File | SHA-256 |
|---|---|
| `scripts/build_playbook.py` | `07b3c34494812496253972d959006e725a014e590627e558ede811baf21a4398` |
| `scripts/preview_commercial_home.py` | `0130ef654dc567bba89adecece4b64874be918dedcf493b0258b92005f84b275` |
| `tests/test_build_determinism.py` | `9dece21d5ff40aa133fe53570673f59648c7dfbe57da521f9c407c1a59c76ae2` |

## GREEN evidence

### Focused behavior

- Determinism tests: `6 passed, 4 subtests passed in 0.22s`.
- Invalid CLI epoch: exit code `2`, with
  `SOURCE_DATE_EPOCH must be a non-negative integer`.
- Commercial preview contract: `4/4` PASS.
- Full service discovery: `90/90` PASS.

One discarded verification invocation mixed Python 3.14 virtual-environment
paths into the Python 3.12 service runtime and produced native-extension import
errors. No code was changed in response. The valid rerun used the project's
available `/opt/homebrew` Python 3.12 dependency set and passed 90/90.

### Two isolated full builds

Both commands used `--source-date-epoch 1786802400`, resolving to
`2026-08-15T14:00:00` UTC, and wrote to separate temporary roots:

- `/tmp/p2s-byte-repro-a.Q6HMNf/playbook`
- `/tmp/p2s-byte-repro-b.VbkWFr/playbook`

Each build reported:

- 1373 Skill pages
- 25 domains
- 15337 valid graph edges
- 37 playbooks / 1112 handbook references / 194 solution references
- 1561 generated files
- 77,493,514 total file bytes

Exact comparison:

```text
file-set/content differences = 0
combined digest A = df2e2d51ab8ae68adae7b8d0da0d1e13247399f9f40df7462388baaf37fa4348
combined digest B = df2e2d51ab8ae68adae7b8d0da0d1e13247399f9f40df7462388baaf37fa4348
```

The two `build-report.json` files contain the same `generated_at` and generator
hash, and both homepages show `知识更新于 2026-08-15`.

## Evidence grading

### Facts

- Controlled full builds have identical file sets and bytes.
- All timestamp-bearing generator output now derives from one resolved instant.
- The full service suite remains green under the correct runtime.

### Inference

- The previously observed 1541-file raw difference was caused by independently
  embedded wall-clock values; no residual content nondeterminism was detected in
  this two-build sample.

### Unknowns / not claimed

- Uncontrolled builds executed at different seconds are not claimed to be byte
  identical.
- Cross-platform filesystem metadata, archives, and deployment transport were
  not tested here; the claim covers generated file paths and contents.
- No public deployment, production mutation, credential use, or external sync
  was performed.
