# Task 2 Brief — Mobile consent layer

## Scope and ownership

The implementer owns only:

- `paper2skills-skills/playbook-generator/scripts/build_playbook.py`
- `paper2skills-skills/playbook-generator/scripts/builders/css_builder.py`
- `paper2skills-services/tests/test_commercial_home_diagnosis_contract.py`
- `artifacts/p0-evidence-foundation-2026-08-15/task-2-report.md`

Generated files under `playbook/` must not be edited by hand.

## Problem

At a 390 × 844 viewport the first-visit analytics consent layer covers the
diagnosis form and its primary CTA. The privacy behavior is otherwise
fail-closed and must remain so.

## Acceptance criteria

1. Start with a failing consumer-level test that builds the commercial preview.
2. On narrow viewports, the visible consent layer reserves enough document
   space that focusable/interactive page content can be scrolled fully clear of
   it. The fix must not depend on a hard-coded selector for one CTA.
3. Showing and hiding the layer adds/removes an explicit body state and updates
   any measured reserve safely; resize/orientation changes remain handled.
4. Consent markup has suitable dialog/region semantics and an accessible name.
5. Analytics remains fail-closed: GA is not loaded before explicit grant;
   denial remains a first-class choice and does not enable analytics.
6. The generated preview contract test verifies the produced HTML/CSS/JS, not
   merely source text in the generator.
7. Existing commercial trust-surface tests remain green.
8. No deployment, external write, or manual edit of build outputs.

## Verification

- Record the exact RED command and failure.
- Record the exact GREEN command and result.
- Rebuild the preview into a temporary directory.
- If a local browser is available, capture a 390 × 844 screenshot and keyboard
  focus check; otherwise label visual verification as pending rather than
  inferring it from source.

