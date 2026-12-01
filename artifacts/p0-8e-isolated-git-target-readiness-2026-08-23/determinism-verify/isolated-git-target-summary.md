# Isolated Git Target Readiness Summary

- Result: `PASS_L2_LOCAL_ISOLATED_GIT_TARGET_READINESS_ASSESSED`
- Overall status: `NO_GO_PENDING_DISK_CAPACITY_AND_WORKTREE_LOCATION_AUTHORIZATION`
- Readiness ID: `p2s-git-target-readiness-7eb2e215687e9e56`
- Checks: `3 pass / 3 blocked`
- Observed free bytes: `3992190976`
- Required free before target: `9320754996`
- Shortfall bytes: `5328564020`
- Content SHA-256: `214b2b46d9587decb010c62a4a844734453099ed17c16a0a94136f8ee8df6427`

## Blockers

- `DISK_FREE_BELOW_TARGET_ESTABLISHMENT_GUARD`
- `WORKTREE_LOCATION_NOT_AUTHORIZED`
- `TARGET_CREATION_NOT_AUTHORIZED`

## Boundary

Readiness was assessed with read-only local probes. No branch, worktree, directory, ref, source copy, dependency change, build, deployment, remote mutation, or production access was authorized or performed.

Next gate: `project-scoped disk capacity remediation and worktree location owner decision` (separate authorization required).
