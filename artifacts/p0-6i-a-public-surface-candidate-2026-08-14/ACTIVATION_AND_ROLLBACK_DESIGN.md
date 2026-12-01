# P0-6I-A activation and rollback design

This is a design artifact only. P0-6I-A does not authorize executing it.

## Proposed activation gate

1. Require a fresh active `skills.conf` SHA-256 of `0d446f0673c38caaed854392677d4be77674b2ecbf7ff78b3eba1905ed3aa162`.
2. Re-run the exact candidate generator and require candidate SHA-256 `d624fe73f4ef4e5c39e68dcf2d0fe0002ab0a00313cde5b760cab0f15192877d`.
3. Create a single-file backup outside the active path with directory mode `0700`, file mode `0600`, owner/mode receipt and SHA-256 manifest.
4. Test the candidate in an isolated Nginx main config. Do not reload on syntax failure.
5. Overwrite the existing bind-mounted `skills.conf` inode only after all preconditions pass.
6. Run `nginx -t` against the active config, then perform one Nginx reload. Never restart or recreate the shared container.
7. Verify all intended public paths return 200, protected pages still redirect, forged `X-Original-URI` stays 400, capability API stays visitor-only and Chat/Agent stay 503.
8. Verify Nginx/container/service lifecycle, static build, database counts and unrelated routes do not drift.

## Automatic rollback

If any post-install check fails:

1. restore the exact backup over the active inode;
2. require restored SHA-256 `0d446f0673c38caaed854392677d4be77674b2ecbf7ff78b3eba1905ed3aa162` on host and in container;
3. run active `nginx -t`;
4. perform one reload;
5. verify the P0-6H baseline: root/capability/diagnosis/agent pages redirect, `/skills/` remains public, spoofed original URI is 400, APIs retain current behavior;
6. stop and report rollback evidence without retrying an unknown failure.

## Explicit exclusions

- no shared `auth_gate.conf` or Portal source change;
- no `p2s-service`, static tree, database or identity mutation;
- no Docker restart/recreate/compose/image/network/volume operation;
- no secret inspection or export.
