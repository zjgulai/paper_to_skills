# P0-5 Privacy and Data Boundary Receipt

Date: 2026-08-13  
Gate: P0-5 隐私、合规与承诺一致性  
Decision: local technical candidate passed; production/legal sign-off not passed

## Scope and authorization boundary

This gate changed only the local checkout and local preview. It did not connect to the production host, deploy files, reload Nginx, restart services, modify Docker, send Feishu messages or call a paid model provider.

## Implemented behavior

1. Analytics is fail-closed. Google Analytics is not loaded until the visitor explicitly chooses “允许匿名分析”; refusing analytics does not block diagnosis.
2. Agent reports stay in browser storage by default. Server persistence requires `remote_sync_consent=true`; automatic report upload and automatic Feishu push were removed from the generated client.
3. Static pages no longer embed a Feishu webhook value from the build environment.
4. Server-side Agent reports and diagnosis metadata have configurable 30-day defaults and are purged on startup and relevant requests. Diagnosis problem text is not persisted by the diagnosis metadata table.
5. Added privacy status, anonymous-session export/delete and logged-in Feishu account deletion routes.
6. Added an operational `privacy.html` that documents actual data flow, storage, retention, processors, user controls and unresolved production infrastructure facts.
7. Corrected settings language: Feishu data can leave Feishu and pass through this service; browser-stored API keys are sent to the same-origin server when an enabled read is initiated.
8. Replaced the legacy pricing surface with a verified access model: public experience plus scope-reviewed enterprise pilot. Fixed price, fake success form, self-service payment, automatic opening, SLA and unlimited quota claims are not published.
9. Marked the homepage commercial example as a hypothesis and disclosed missing sample, time window, baseline and enterprise source.
10. Corrected root and service README claims so documentation no longer reintroduces the removed commercial/privacy promises.

## Changed source and contract files

- `paper2skills-services/app.py`
- `paper2skills-services/feishu_oauth.py`
- `paper2skills-services/tests/test_privacy_contract.py`
- `paper2skills-services/tests/test_commercial_home_diagnosis_contract.py`
- `paper2skills-skills/playbook-generator/scripts/build_playbook.py`
- `paper2skills-skills/playbook-generator/scripts/preview_commercial_home.py`
- `README.md`
- `paper2skills-services/README.md`
- `docs/ops/COMMERCIAL_SITE_EXECUTION_TODO.md`（该文件已于 2026-12-11 随商务层删除）
- generated `playbook/` output, including `privacy.html`

## Verification

- Full build: exit 0, 1373 Skill pages, 25 domains, 15337 valid edges.
- Service contract suite: 15 tests passed.
- Python compile: exit 0; four existing string-escape warnings remain.
- Static reverse scan: no eager GA tag, old fixed price, fake form success, false Feishu boundary or missing report consent gate in the generated candidate.
- Browser: consent denial, diagnosis submission, privacy page, pricing page, settings page and zero console errors verified against the local combined preview.

Evidence:

- `artifacts/p0-5-privacy-data-boundary-2026-08-13/build-report.json`
- `artifacts/p0-5-privacy-data-boundary-2026-08-13/BUILD_AND_TEST_LOG.md`
- `artifacts/p0-5-privacy-data-boundary-2026-08-13/BROWSER_QA.md`
- `artifacts/p0-5-privacy-data-boundary-2026-08-13/CREDENTIAL_SCAN.md`

## Adversarial findings closed by this gate

| Attack/question | Previous weakness | Current local behavior |
|---|---|---|
| Can a visitor be tracked before choosing? | GA was injected by default | No external GA script until opt-in |
| Can a report be uploaded silently? | Client auto-posted full input/result | Default browser-only; server rejects missing consent |
| Can a static build leak a webhook? | Build environment value could enter HTML | Generator embeds no webhook secret |
| Can the site claim deletion without a path? | No coherent export/delete surface | Session export/delete and account deletion routes exist |
| Can sales copy outrun delivery? | Fixed price, SLA and fake inquiry success existed | Only verified public experience and scoped pilot remain |
| Can settings hide the real data path? | “Data stays in Feishu / key not uploaded” | Same-origin server transit and Authorization header disclosed |

## Open blockers

1. A legal and security owner has not signed this candidate.
2. Shared production Nginx access/security log retention, third-party runtime configuration and production data-rights execution have not been reconciled in this gate.
3. `/api/chat` and `/api/agent` remain unimplemented in the current service mirror; public online AI analysis must stay unpromised until P0-6 closes them or removes the historical entry points.
4. The full build still emits 14 `dup_ps` warnings and four existing Python string-escape warnings.
5. A fresh narrow-screen screenshot was not produced by the current browser runtime; mobile visual sign-off remains a release-gate item.

## Gate conclusion

P0-5 is complete as a local technical candidate, not as a production release. The next independent gate should be P0-6: reconcile or remove the historical `/api/chat` and `/api/agent` surfaces, then audit permissions and commercial capability claims end to end. Production deployment remains prohibited until the separate production, legal and security gates are explicitly authorized and evidenced.
