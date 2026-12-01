# Task 2 report — mobile analytics consent layer

## Scope and files changed

- `paper2skills-skills/playbook-generator/scripts/build_playbook.py`
  - The generated consent bootstrap now adds/removes an explicit `p2s-consent-visible` body state.
  - It measures the visible fixed layer and exposes a guarded `--p2s-consent-reserve` used for document and scroll padding.
  - `ResizeObserver`, viewport resize, orientation change, and visual-viewport resize trigger remeasurement.
  - A document-level `focusin` handler moves any focused page element (except controls inside the consent region) clear of the visible layer; there is no diagnosis-CTA selector in this mechanism.
  - Named install/remove lifecycle functions attach listeners only while the layer is visible and remove all four global listeners on a permanent choice; repeated cleanup is safe.
  - The non-modal consent landmark is explicitly `role="region"` and retains the accessible name `分析 Cookie 选择`.
- `paper2skills-services/tests/test_commercial_home_diagnosis_contract.py`
  - Added a consumer-level contract that builds the real commercial preview and asserts against generated HTML/CSS/JS.
  - Added a dependency-free Node harness that executes the generated consent JS against a self-contained DOM/event/RAF/ResizeObserver environment. Missing Node is a hard test failure, not a skip.
- `artifacts/p0-evidence-foundation-2026-08-15/task-2-report.md`
  - This report.

`paper2skills-skills/playbook-generator/scripts/builders/css_builder.py` was inspected but did not require a change. No generated file under `playbook/` was edited.

## TDD RED evidence

The existing two commercial-preview tests were green before the new test was added (`Ran 2 tests ... OK`). The new test was then added without any production change.

Exact RED command:

```bash
python3 -m unittest discover -s paper2skills-services/tests -p 'test_commercial_home_diagnosis_contract.py' -v
```

Observed result:

```text
test_preview_consent_layer_reserves_mobile_space_and_keeps_focus_visible ... FAIL
AssertionError: 'body.p2s-consent-visible' not found in generated index.html

Ran 3 tests in 0.872s
FAILED (failures=1)
```

The failure was the intended missing behavior in the built commercial preview; the other two tests remained green.

## Focused GREEN evidence

After the minimal generator change, the exact command was repeated:

```bash
python3 -m unittest discover -s paper2skills-services/tests -p 'test_commercial_home_diagnosis_contract.py' -v
```

Result:

```text
Ran 3 tests in 0.910s
OK
```

## Commercial trust-surface regression

The system `python3` does not have `pytest`; this attempted runner failed before collecting tests with `No module named pytest`. No dependency was installed. The stdlib runner used by the repository was then run over every `test_*contract.py` suite:

```bash
python3 -m unittest discover -s paper2skills-services/tests -p 'test_*contract.py' -v
```

Result:

```text
Ran 65 tests in 1.079s
OK
```

This covers the commercial preview plus capability, diagnosis, privacy, identity, route, and release fail-closed contracts.

AST parsing also passed for the changed generator and contract-test files:

```text
AST OK paper2skills-skills/playbook-generator/scripts/build_playbook.py
AST OK paper2skills-services/tests/test_commercial_home_diagnosis_contract.py
```

## Temporary preview and browser evidence

The preview was rebuilt outside the repository:

```bash
preview_dir=$(mktemp -d /tmp/p2s-task2-preview.XXXXXX)
python3 paper2skills-skills/playbook-generator/scripts/preview_commercial_home.py --out "$preview_dir"
```

Observed output: `/private/tmp/p2s-task2-preview.qPnWEB/index.html`.

The Playwright CLI wrapper prerequisite was present (`npx`), but the package was not locally runnable (`npx --no-install playwright-cli --help` returned `could not determine executable to run`). No package was downloaded. Browser verification therefore used the already-installed Playwright Chromium headless-shell binary and Chrome DevTools Protocol, with all page HTTP(S) URLs blocked before navigation.

Observed at a real 390 × 844 emulated mobile viewport:

- Initial state: body state present; reserve and computed bottom padding both `158px`; region role/name were `region` / `分析 Cookie 选择`; analytics was `false`; no saved consent existed.
- Keyboard path reached `#diagnosis-submit` via Tab. After the generic focus handler ran, submit bottom was `686.03px` and consent top was `702.61px`, leaving approximately 16px clearance (`clearBy16px=true`).
- Orientation changed to 844 × 390 and the measured reserve changed to `102px` while the body state remained present.
- Clicking `data-consent="denied"` saved `denied`, kept analytics `false`, removed the body state and inline reserve, hid the layer, and produced zero Google Tag Manager resource entries or page network requests.

Screenshot receipt:

```text
/tmp/p2s-task2-preview.qPnWEB/consent-focus-390x844.png
390 × 844, 70611 bytes
sha256 39b22e28813e4d1ed4e0c358c3bed9ad29b87ae4990017e820ba429b0cc78016
```

The screenshot was visually inspected: the focused primary diagnosis control and its focus ring were fully above the consent region. It remains a temporary local artifact, not a checked-in build output.

## Design decisions

- The reserve is derived from the layer's measured height, its current bottom offset, and a 16px focus clearance. Non-finite/non-positive values are not committed.
- A CSS custom property isolates the runtime measurement from the layout rule. Hiding disconnects the observer, cancels a pending animation frame, removes the body class, and clears the property.
- `focusin` is intentionally document-wide. It checks geometry and scrolls only the overlap, so any focusable content can use the mechanism without coupling to one CTA, form, or page.
- `role="region"` is used instead of a modal dialog because the consent choice does not disable the rest of the page. Both denial and grant controls remain present.
- Analytics behavior was not broadened: `window.__p2sAnalyticsEnabled` starts false, the external script is created only inside the explicit `granted` branch, and denial never calls that branch.

## Independent review follow-up — generated behavior and listener lifecycle

The review correctly identified that the first contract proved generated tokens but did not execute the generated consent program. A new offline Node test now extracts the consent script from the built `index.html` and runs that exact script. The harness contains no package import beyond Node's built-in `assert`, no fetch/network primitive, no browser path, and no dependency download.

### Follow-up RED

The behavior test was added before changing the generator. Exact command:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s paper2skills-services/tests -p 'test_commercial_home_diagnosis_contract.py' -v
```

Observed result:

```text
test_generated_consent_javascript_executes_and_cleans_up_its_lifecycle ... FAIL
AssertionError [ERR_ASSERTION]: Expected values to be strictly equal:
1 !== 0

Ran 4 tests in 1.132s
FAILED (failures=1)
```

All behavior assertions through DOMContentLoaded creation, `160px` reserve, 36px focus-overlap scroll, resize/orientation remeasurement, and denial state cleanup had already executed. The first post-denial global-listener count was still `1`, precisely reproducing the lifecycle leak. The other three commercial-preview tests remained green.

### Follow-up minimal fix and GREEN

`installConsentLifecycleListeners()` and `removeConsentLifecycleListeners()` now own resize, orientation, visual-viewport resize, and document focus listeners. Installation occurs from `showConsent()` only; `hideConsent()` removes them before observer/frame/body cleanup. A boolean guard plus the stored visual-viewport target make installation and removal idempotent.

The exact focused command was repeated:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s paper2skills-services/tests -p 'test_commercial_home_diagnosis_contract.py' -v
```

Result:

```text
Ran 4 tests in 1.430s
OK
```

The executed generated-artifact assertions cover:

- DOMContentLoaded adds the body state and measured reserve.
- A focus target overlapping the consent region triggers the hand-calculated `scrollBy({top: 36, ...})`.
- Resize changes reserve from `160px` to `180px`; orientation changes it to `106px`.
- Denial removes body state/property, disconnects the observer, removes all four global listeners, and remains safe when invoked twice.
- Events dispatched after denial no longer remeasure or scroll.
- No GA script is appended before or after denial; analytics stays disabled.

Fresh all-contract command:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s paper2skills-services/tests -p 'test_*contract.py' -v
```

Result:

```text
Ran 66 tests in 1.635s
OK
```

No browser was launched and no network access occurred during this follow-up.

## Unverified items and boundaries

- Native iOS Safari, Android Chrome, physical-device orientation, and on-screen-keyboard behavior were not exercised. The local evidence is Chromium mobile emulation only.
- The explicit-grant branch was not allowed to contact Google; its generated branch contract is covered, while live third-party loading remains intentionally unverified. Pre-grant and denial zero-GA behavior was observed in the browser.
- This checkout has no `.git`, so a Git diff/dirty-state receipt is unavailable. Verification used exact file hashes, generated preview output, tests, AST parsing, and browser observations instead.
- No deployment, production mutation, credential use, provider write, or manual edit under `playbook/` occurred.
- Boundary incident: an initial attempt with the system Google Chrome was stopped after the CDP connection was rejected. Despite `--disable-background-networking`, Chrome's own logs showed GCM registration attempts returning `PHONE_REGISTRATION_ERROR` / `DEPRECATED_ENDPOINT`. No page GA/business request, project data, or credential was involved, but this means the run must not be represented as having zero external connection attempts. The accepted browser receipt above came from the local cached headless-shell with page HTTP(S) blocked.

## Memory used

- `MEMORY.md:1336-1349` supplied only dated routing context for the older paper_to_skills commercial/adversarial audit. It was not used as current implementation or production evidence.
- The registry entry has `thread_id=None`; therefore no rollout UUID is available. Its referenced Chronicle resource was not present under `/Users/pray/.codex/memories/` and was not used.
