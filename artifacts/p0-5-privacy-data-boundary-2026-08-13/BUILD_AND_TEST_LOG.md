# P0-5 build and test evidence

Date: 2026-08-13  
Scope: local candidate only

## Full build

Command:

```bash
python3 paper2skills-skills/playbook-generator/scripts/build_playbook.py \
  --root . --vault paper2skills-vault --out playbook
```

Result: exit 0

```json
{
  "skill_pages": 1373,
  "domains": 25,
  "edges": 15337,
  "static_reference_contract": {
    "playbook_targets": 37,
    "handbook_references": 1112,
    "solution_skill_references": 194
  }
}
```

Known non-blocking output for this gate:

- 14 existing `dup_ps` warnings remain and must not be described as zero warnings.
- Four existing Python string-escape `SyntaxWarning` messages remain in `build_playbook.py`.

## Contract tests

Command:

```bash
python3 -m unittest discover -s paper2skills-services/tests -p 'test_*.py' -v
```

Result: 15 tests, exit 0, `OK`.

Coverage includes diagnosis fail-closed behavior, source binding, authorization rejection, report consent, 30-day purge, session-scoped export/delete and privacy status disclosure.

## Static reverse scan

Result: exit 0.

- No eager Google Analytics script in generated homepage.
- `privacy.html` generated.
- No `¥2,980` fixed price in generated pricing page.
- No fake “需求已收到” form success in generated pricing page.
- No “数据不离开飞书” claim in generated settings page.
- Backend requires `remote_sync_consent` for report persistence.

## Runtime status sample

`GET /api/privacy/status` returned:

```json
{
  "policy_version": "2026-08-13.v1",
  "report_storage_default": "browser_only",
  "report_server_retention_days": 30,
  "diagnosis_metadata_retention_days": 30,
  "diagnosis_problem_persisted": false,
  "analytics_default": "disabled_until_consent"
}
```
