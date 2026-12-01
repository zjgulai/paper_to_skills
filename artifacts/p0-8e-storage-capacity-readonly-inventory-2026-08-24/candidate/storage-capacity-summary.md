# Storage Capacity Read-only Inventory Summary

- Result: `PASS_L2_LOCAL_STORAGE_CAPACITY_READONLY_INVENTORY_ASSESSED`
- Overall: `NO_GO_PENDING_CAPACITY_STABILIZATION_CLEANUP_AND_WORKTREE_LOCATION_DECISIONS`
- Inventory ID: `p2s-storage-capacity-2ede0fccfa2307ab`
- Required free: `9320754996` bytes
- Latest frozen free: `1124495360` bytes
- Latest shortfall: `8196259636` bytes
- Safe cache candidates: `6130708480` bytes
- Remaining shortfall after all safe candidates: `2065551156` bytes

## Facts

- `.npm/_cacache` is the largest clean conditional cache candidate at `5565665280` bytes; deletion is not authorized.
- Six secondary clean cache roots total `565043200` bytes.
- `/private/tmp` is `7852855296` bytes. Its largest item is a dirty Git workspace and is preserved.
- The hash-bound `p2s-*` group has `27` roots and `2725761024` bytes; `14` have build markers and `2` have venv markers, but uniqueness and restore dependencies are unverified.
- Docker was not scanned, counted, stopped, or mutated. No file contents or secrets were read.

## Inference

- Static cleanup math is not stable enough to authorize target creation. Even all currently clean cache candidates leave a `2065551156` byte shortfall at the latest frozen sample.
- The smallest useful next action is a hash-bound, read-only provenance review of the 27 `p2s-*` temp roots plus an owner decision on the external sibling location.

## Unknowns

- The source of the `3150315520` byte free-space loss was not isolated within two bounded diagnostic rounds.
- Which `p2s-*` roots are reproducible builds versus unique backups remains unverified.
- Cache deletion, temp movement, worktree location, and target creation all remain unauthorized.
