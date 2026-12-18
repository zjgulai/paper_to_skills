"""Skill asset inventory helpers."""

from __future__ import annotations

import re
from pathlib import Path
from typing import Any

from paper2skills_common.domains import DomainRegistry, load_domain_registry, project_root_from


EXCLUDED_VAULT_DIRS = {"papers", "07-资源库", "00-项目管理"}


def skill_id_from_path(path: Path) -> str:
    return path.stem


def module_name_for_skill(skill_id: str) -> str:
    # Strip only the leading "Skill-" prefix. The previous implementation used
    # str.replace and also deleted inner "skill-" tokens (e.g. Skill-Auto-Skill-Synthesis
    # -> auto_synthesis, Skill-XSkill-... -> xmultimodal_...), so 12 cards could never find
    # their existing module directory.
    return re.sub(r"^skill-", "", skill_id.lower()).replace("-", "_")


def iter_skill_files(root: str | Path | None = None, registry: DomainRegistry | None = None) -> list[Path]:
    project_root = project_root_from(Path(root) if root is not None else None)
    registry = registry or load_domain_registry(project_root)
    vault = project_root / "paper2skills-vault"
    files: list[Path] = []
    allowed = {entry.vault_dir for entry in registry.entries}
    for domain_dir in sorted(vault.iterdir()):
        if not domain_dir.is_dir() or domain_dir.name in EXCLUDED_VAULT_DIRS:
            continue
        if domain_dir.name not in allowed:
            continue
        files.extend(sorted(domain_dir.glob("Skill-*.md")))
    return files


def detect_code_path(root: str | Path, skill_id: str, domain_key: str | None = None) -> Path | None:
    project_root = project_root_from(Path(root))
    registry = load_domain_registry(project_root)
    code = project_root / "paper2skills-code"
    module_name = module_name_for_skill(skill_id)

    candidates: list[Path] = []
    if domain_key and domain_key in registry.by_key:
        candidates.append(code / domain_key / module_name)

    candidates.extend(sorted(code.glob(f"*/{module_name}")))
    for candidate in candidates:
        if candidate.exists() and candidate.is_dir():
            return candidate.relative_to(project_root)
    return None


_CARD_CODE3_SECTION = re.compile(r"^##\s*③.*?\n(.*?)(?=^##\s*④|\Z)", re.S | re.M)
_FENCED_BLOCK = re.compile(r"^```[A-Za-z0-9_+-]*\n.+?\n```", re.S | re.M)


def card_has_code3(skill_file: Path) -> bool:
    """True when the card's section ③ carries a fenced code block.

    Card section ③ is the canonical, site-published and sweep-verified code of a skill.
    The ``paper2skills-code`` module is an optional export (see ``code_layer``).
    """
    try:
        text = skill_file.read_text(encoding="utf-8")
    except OSError:
        return False
    section = _CARD_CODE3_SECTION.search(text)
    return bool(section and _FENCED_BLOCK.search(section.group(1)))


def _has_tests(project_root: Path, relative_code_path: Path | None) -> bool:
    if relative_code_path is None:
        return False
    code_dir = project_root / relative_code_path
    return any(code_dir.glob("test_*.py")) or any(code_dir.glob("*_test.py"))


_RELATIONS_HEADING = re.compile(
    r"^#{1,3}\s*[①-⑩]?\s*(技能关联|关联技能|技能关系|Skill Relations)", re.M | re.I
)


def _relations_section(content: str) -> str | None:
    """Union of all Skill Relations section bodies, or None when none exists.

    Old English-headed cards ("## ⑥ Skill Relations") were misclassified as
    missing because the check only matched the literal 技能关联 anywhere in the file.
    Some cards carry two relation sections (技能关系 at ④ + a 技能关联 block appended
    after 参考论文); counting only the first under-reported their links.
    """
    bodies: list[str] = []
    pos = 0
    while (m := _RELATIONS_HEADING.search(content, pos)):
        level = len(m.group(0)) - len(m.group(0).lstrip("#"))
        nxt = re.search(rf"^#{{1,{level}}}\s", content[m.end():], re.M)
        end = m.end() + (nxt.start() if nxt else len(content[m.end():]))
        bodies.append(content[m.end():end])
        pos = end
    return "\n".join(bodies) if bodies else None


def _relations_status(skill_file: Path) -> str:
    content = skill_file.read_text(encoding="utf-8")
    section = _relations_section(content)
    if section is None:
        return "missing"
    if "[[Skill-" in section:
        return "wikilinked"
    return "present_without_wikilinks"


def build_asset_inventory(root: str | Path | None = None) -> list[dict[str, Any]]:
    project_root = project_root_from(Path(root) if root is not None else None)
    registry = load_domain_registry(project_root)
    inventory: list[dict[str, Any]] = []

    for skill_file in iter_skill_files(project_root, registry):
        domain_vault = skill_file.parent.name
        domain_key = registry.vault_to_key.get(domain_vault, "unknown")
        skill_id = skill_id_from_path(skill_file)
        code_path = detect_code_path(project_root, skill_id, domain_key)
        has_tests = _has_tests(project_root, code_path)
        if code_path is None:
            verification_status = "no_module_export"
        elif has_tests:
            verification_status = "has_tests"
        else:
            verification_status = "code_without_tests"

        card_code3 = card_has_code3(skill_file)
        if code_path is not None:
            code_layer = "module"
        elif card_code3:
            code_layer = "card_only"
        else:
            code_layer = "none"

        inventory.append(
            {
                "skill_id": skill_id,
                "domain": domain_key,
                "vault_path": str(skill_file.relative_to(project_root)),
                "code_path": str(code_path) if code_path else None,
                "has_tests": has_tests,
                "card_code3": card_code3,
                "code_layer": code_layer,
                "verification_status": verification_status,
                "relations_status": _relations_status(skill_file),
            }
        )
    return inventory
