"""Fail-closed validation for static links emitted by the Playbook builder."""

from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from typing import Any


class StaticReferenceIntegrityError(ValueError):
    """Raised when generator configuration would emit a dangling static link."""


def _reference_id(reference: Any) -> str:
    if isinstance(reference, Mapping):
        value = reference.get("id", "")
    elif isinstance(reference, Sequence) and not isinstance(reference, (str, bytes)):
        value = reference[0] if reference else ""
    else:
        value = ""
    return str(value).strip()


def _duplicate_values(values: Iterable[str]) -> list[str]:
    seen: set[str] = set()
    duplicates: set[str] = set()
    for value in values:
        if value in seen:
            duplicates.add(value)
        seen.add(value)
    return sorted(duplicates)


def validate_static_references(
    *,
    known_skill_ids: set[str],
    playbooks: Sequence[Mapping[str, Any]],
    handbook_map: Mapping[str, Sequence[Any]],
    solutions: Sequence[Mapping[str, Any]],
) -> dict[str, int]:
    """Validate configuration sources that render unconditional static links.

    Playbook step renderers already degrade an unknown Skill to plain text. In
    contrast, Skill handbook uplinks and Solution core Skill chips always emit
    an ``href``. Those two sources must therefore be validated before any
    output directory is replaced.
    """

    errors: list[str] = []
    playbook_ids = [str(item.get("id", "")).strip() for item in playbooks]
    solution_ids = [str(item.get("id", "")).strip() for item in solutions]

    for duplicate in _duplicate_values(playbook_ids):
        errors.append(f"duplicate playbook id: {duplicate}")
    for duplicate in _duplicate_values(solution_ids):
        errors.append(f"duplicate solution id: {duplicate}")

    empty_playbook_ids = sum(not item for item in playbook_ids)
    empty_solution_ids = sum(not item for item in solution_ids)
    if empty_playbook_ids:
        errors.append(f"playbooks with empty id: {empty_playbook_ids}")
    if empty_solution_ids:
        errors.append(f"solutions with empty id: {empty_solution_ids}")

    known_playbook_ids = {item for item in playbook_ids if item}
    handbook_reference_count = 0
    for skill_id in sorted(handbook_map):
        for reference in handbook_map[skill_id]:
            handbook_reference_count += 1
            playbook_id = _reference_id(reference)
            if not playbook_id:
                errors.append(f"handbook map {skill_id}: empty playbook id")
            elif playbook_id not in known_playbook_ids:
                errors.append(
                    f"handbook map {skill_id}: unknown playbook {playbook_id}"
                )

    solution_skill_reference_count = 0
    for solution in solutions:
        solution_id = str(solution.get("id", "")).strip() or "<empty>"
        for raw_skill_id in solution.get("core_skills", []):
            solution_skill_reference_count += 1
            skill_id = str(raw_skill_id).strip()
            if not skill_id:
                errors.append(f"solution {solution_id}: empty core Skill id")
            elif skill_id not in known_skill_ids:
                errors.append(
                    f"solution {solution_id}: unknown core Skill {skill_id}"
                )

    if errors:
        details = "\n".join(f"- {item}" for item in sorted(errors))
        raise StaticReferenceIntegrityError(
            "Static reference integrity check failed:\n" + details
        )

    return {
        "playbook_targets": len(known_playbook_ids),
        "handbook_references": handbook_reference_count,
        "solution_skill_references": solution_skill_reference_count,
    }
