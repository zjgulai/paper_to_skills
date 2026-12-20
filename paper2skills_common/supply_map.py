"""Deterministic capability-alignment projection from Sage's 108-item ledger."""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path
from typing import Any

import yaml

CAPABILITY_LEDGER_RELATIVE_PATH = (
    "../Sage_hub/Sage-Native-soul/drafts/analysis/"
    "analysis-six-repo-capability-mapping-draft-20261215.json"
)
EXPERT_MATRIX_RELATIVE_PATH = (
    "../Sage_hub/Sage-Native-soul/drafts/analysis/"
    "analysis-expert-capability-matrix-draft-20261215.json"
)
SUPPLY_MAP_RELATIVE_PATH = (
    "paper2skills-skills/playbook-generator/scripts/config/capability_supply_map.yaml"
)
FITS = ("candidate", "supporting", "context", "none")


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def load_json(path: Path) -> dict[str, Any]:
    reject_symlinks(path)
    return json.loads(path.read_text(encoding="utf-8"))


def reject_symlinks(path: Path) -> None:
    if any(part.is_symlink() for part in (path.absolute(), *path.absolute().parents)):
        raise ValueError("supply-map paths must not contain symlinks")


def _ledger(path: Path) -> tuple[list[dict[str, Any]], dict[str, Any]]:
    ledger = load_json(path)
    rows = ledger.get("mapping")
    summary = ledger.get("summary", {})
    if not isinstance(rows, list) or len(rows) != 108:
        raise ValueError("Sage capability ledger must contain 108 rows")
    if summary.get("total_capabilities") != 108:
        raise ValueError("Sage capability ledger count is inconsistent")
    fits = [row.get("fit") for row in rows]
    ids = [row.get("capability_id") for row in rows]
    if any(not isinstance(value, str) or not re.fullmatch(r"D(?:0[1-9]|10)-\d{2}", value)
           for value in ids) or len(set(ids)) != 108:
        raise ValueError("capability IDs must be valid unique identifiers")
    if any(fit not in FITS for fit in fits):
        raise ValueError("unsupported capability fit")
    if {fit: fits.count(fit) for fit in FITS} != summary.get("fit_counts"):
        raise ValueError("capability fit counts disagree with the ledger summary")
    for field, summary_key in (("evidence", "evidence_counts_unchanged"),
                               ("priority", "priority_counts_unchanged")):
        actual = {value: sum(row[field] == value for row in rows)
                  for value in {row[field] for row in rows}}
        if actual != summary.get(summary_key):
            raise ValueError(f"capability {field} counts disagree with the ledger summary")
    return rows, {"path": str(path), "sha256": digest(path.read_bytes()),
                  "summary_sha256": digest(json.dumps(summary, sort_keys=True).encode())}


def _playbook_skills(playbook: Path) -> dict[str, dict[str, Any]]:
    path = playbook / "assets/playbook-data.json"
    data = load_json(path)
    records = data.get("skills")
    if not isinstance(records, list) or not records:
        raise ValueError("playbook catalog must contain skills")
    skills = {record["skill_id"]: record for record in records}
    if len(skills) != len(records):
        raise ValueError("playbook skill IDs must be unique")
    return skills


def build_supply_map(root: Path, playbook: Path, ledger_path: Path,
                     matrix_path: Path) -> dict[str, Any]:
    rows, provenance = _ledger(ledger_path)
    provenance["path"] = os.path.relpath(ledger_path.resolve(), root.resolve())
    skills = _playbook_skills(playbook)
    matrix = load_json(matrix_path)
    card_tiers = {card["id"]: card["tier"] for card in matrix.get("cards", [])}
    biz_path = root / "paper2skills-skills/playbook-generator/scripts/config/skill_biz_map.yaml"
    reject_symlinks(biz_path)
    biz_map = yaml.safe_load(biz_path.read_text(encoding="utf-8"))["skills"]
    source_cards: dict[str, dict[str, Any]] = {}
    for name, record in skills.items():
        relative = Path(record["path"])
        if relative.is_absolute() or ".." in relative.parts or relative.parts[0] != "paper2skills-vault":
            raise ValueError(f"unsafe source card path: {name}")
        path = root / relative
        reject_symlinks(path)
        raw = path.read_bytes()
        text = raw.decode("utf-8")
        anchors = biz_map.get(name, {}).get("evidence_refs", [])
        if not anchors or any(not isinstance(anchor, str) or not anchor or anchor not in text
                              for anchor in anchors):
            raise ValueError(f"missing or stale verbatim evidence anchors: {name}")
        source_cards[name] = {"path": relative.as_posix(), "sha256": digest(raw),
                              "anchor_quote": anchors[0], "anchor_hits_card": True,
                              "label_source": biz_map[name].get("label_source")}

    links: dict[str, list[dict[str, Any]]] = {name: [] for name in skills}
    capability_links: list[dict[str, Any]] = []
    unparsed: list[str] = []
    for row in rows:
        capability_id, fit = row["capability_id"], row["fit"]
        card_refs = sorted({ref["ref"] for ref in row["refs"] if ref["kind"] == "skill"})
        missing = [ref for ref in card_refs if ref not in skills]
        if missing:
            raise ValueError(f"{capability_id} references unavailable skills: {missing}")
        other_refs = sorted({f"{ref['kind']}:{ref['ref']}" for ref in row["refs"]
                            if ref["kind"] != "skill"})
        capability_links.append({
            "capability_id": capability_id, "fit": fit, "skills": card_refs,
            "other_refs": other_refs, "basis": row["basis"],
            "evidence": row["evidence"], "priority": row["priority"],
        })
        for skill in card_refs:
            links[skill].append({"capability_id": capability_id, "fit": fit,
                                 "tier": card_tiers.get(skill), "fit_scope": "upstream_capability_row",
                                 "basis": row["basis"], "provenance": "explicit_ledger_skill_ref"})
        unparsed.extend(other_refs)
    return {
        "schema_version": "paper2skills.capability-supply-map.v1",
        "status": "derived_from_sage_ledger",
        "notice": "仅为供给线索投影；不表示技能接入、席位绑定或岗位胜任。",
        "sources": {
            "capability_ledger": provenance,
            "expert_matrix": {"path": os.path.relpath(matrix_path.resolve(), root.resolve()),
                              "sha256": digest(matrix_path.read_bytes())},
            "playbook_data_sha256": digest((playbook / "assets/playbook-data.json").read_bytes()),
            "business_map_sha256": digest(biz_path.read_bytes()),
        },
        "counts": {
            "capabilities": len(capability_links), "fit_counts": {
                fit: sum(1 for row in capability_links if row["fit"] == fit) for fit in FITS
            },
            "skills": len(skills),
            "skills_with_ledger_links": sum(1 for value in links.values() if value),
            "skills_without_ledger_links": sum(1 for value in links.values() if not value),
            "explicit_skill_refs": sum(len(row["skills"]) for row in capability_links),
            "other_refs_entries": len(unparsed),
        },
        "capabilities": capability_links,
        "skills": [
            {"skill_id": name, "source": source_cards[name], "links": links[name],
             "status": "linked" if links[name] else "unmapped"}
            for name in sorted(skills)
        ],
    }


def write_supply_map(root: Path, supply_map: dict[str, Any]) -> tuple[Path, str]:
    path = root / SUPPLY_MAP_RELATIVE_PATH
    reject_symlinks(path)
    raw = yaml.safe_dump(supply_map, allow_unicode=True, sort_keys=False,
                         default_flow_style=False).encode("utf-8")
    if path.exists() and path.read_bytes() == raw:
        return path, digest(raw)
    temporary = path.with_suffix(".yaml.tmp")
    reject_symlinks(temporary)
    temporary.write_bytes(raw)
    temporary.replace(path)
    return path, digest(raw)


def check_supply_map(root: Path, playbook: Path, ledger_path: Path,
                     matrix_path: Path) -> dict[str, Any]:
    try:
        path = root / SUPPLY_MAP_RELATIVE_PATH
        reject_symlinks(path)
        current = yaml.safe_load(path.read_text(encoding="utf-8"))
        expected = build_supply_map(root, playbook, ledger_path, matrix_path)
        if current != expected:
            raise ValueError("capability supply map is stale; rebuild it")
        return {"result": "pass", **expected["counts"], "errors": []}
    except (OSError, ValueError, KeyError, TypeError, yaml.YAMLError) as exc:
        return {"result": "blocked", "errors": [str(exc)]}
