# P0-6C release tooling boundary

This directory contains an offline release candidate builder and guarded rollback scripts. It is not production authorization.

- `p0-6c-identity.conf` pins `P2S_IDENTITY_MODE=visitor_only` as a systemd drop-in candidate. It is the only accepted production candidate until Portal supplies a signed, replay-resistant identity and tier contract.
- P0-6I-B1 adds a local-only `portal_assertion_v1` verifier and synthetic role directory. It is not an accepted production drop-in: the Portal issuer, trusted Nginx capture, cross-worker replay store, external key material, and production grant/revoke workflow are still absent.
- `build_skills_conf_candidate.py` requires a freshly retrieved baseline and its exact SHA-256. It preserves the existing paper2skills upstream, removes direct DeepSeek locations for Chat/Agent, and adds the capabilities route.
- The resulting Nginx file is still unapproved until `nginx -t` passes inside `ai_video_nginx` during a separately authorized live gate.
- Rollback scripts require the literal `P0-6D-ROLLBACK-AUTHORIZED` guard and exact timestamped backup paths. They must not be run during P0-6C.
- Never restart or recreate the shared Nginx container. The only permitted future ingress operation is syntax-test followed by a separately authorized reload.

## P0-6I-B4 three-unit candidate boundary

- `p0-6i-b4-identity.conf` is an activation candidate for `portal_assertion_v2`; it is not the active production drop-in.
- `build_portal_app_candidate.py` accepts only an exact Portal source SHA and preserves `/portal/auth` plus `/portal/session` while adding the optional identity endpoint.
- `build_portal_image_candidate.py` packages an offline, hash-locked Portal image context; production keys and role data are forbidden from the context.
- `p0_6i_b4_stage/rollback_{portal,p2s,skills}.sh` are independent future rollback scripts. Each requires its own literal gate and exact, checksummed activation backup.
- B4 staging evidence does not authorize a Portal recreate, p2s restart, `skills.conf` install, Nginx reload, production role grant, or key provisioning.
