"""Deterministic first-batch SKILL.md drafts and explicit evidence gaps."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import yaml

from paper2skills_common.outbound import (
    Rule,
    clean_text,
    digest,
    json_bytes,
    reject_symlinks,
)
from paper2skills_common.supply_map import (
    EXPERT_MATRIX_RELATIVE_PATH,
    SUPPLY_MAP_RELATIVE_PATH,
)

SEAT_BINDINGS_RELATIVE_PATH = (
    "../Sage_hub/Sage-Native-soul/docs/contracts/bindings/seat-bindings.v1.json"
)
CALCULATORS_RELATIVE_PATH = (
    "../Sage_hub/Sage-Native-soul/docs/contracts/sage-deterministic-calculators-v1.schema.json"
)
CALCULATOR_TERMS = re.compile(
    r"(?i)毛利|保本|breakeven|ROAS|材积重|体积重|阶梯运费|阶梯采购|listing.*(?:尺寸|阈值)"
)
SEAT_PATTERN = re.compile(r"^(MGT-00[1-3]|AGT-0(0[1-9]|[1-4][0-9]|50))$")
EXIT_ACTIONS = (
    "disable_capability", "unbind_assignment", "revoke_authorization",
    "uninstall_local_package", "release_entitlement", "archive_or_purge_data",
)
GAPS = {
    "applicable_scopes": "OperatingScope 六维元组未提供企业实例",
    "required_knowledge_tiers": "来源等级映射未获 Sage 定义",
    "artifact_delivery": "结构化产物 Schema 尚未冻结",
    "license": "owner 内部授权书未签发",
    "independent_signoff": "D-77 独立验收人签认缺失",
    "job_effect": "双臂盲判与 holdout 门未执行",
    "deterministic_calculator": "P2 核算器绑定尚未实现",
    "exit_support": "六动作退出与引用计数未接线",
}


@dataclass(frozen=True)
class PackSources:
    root: Path
    playbook: Path
    supply_map: Path
    matrix: Path
    seat_bindings: Path
    calculators: Path


def default_pack_sources(root: Path) -> PackSources:
    root = root.resolve()
    return PackSources(
        root=root,
        playbook=root / "playbook",
        supply_map=root / SUPPLY_MAP_RELATIVE_PATH,
        matrix=root / EXPERT_MATRIX_RELATIVE_PATH,
        seat_bindings=root / SEAT_BINDINGS_RELATIVE_PATH,
        calculators=root / CALCULATORS_RELATIVE_PATH,
    )


def _json(path: Path) -> Any:
    reject_symlinks(path)
    return json.loads(path.read_text(encoding="utf-8"))


def _yaml(path: Path) -> Any:
    reject_symlinks(path)
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def _first_chain_seats(bindings: dict[str, Any]) -> list[str]:
    if bindings.get("seat_id_pattern") != SEAT_PATTERN.pattern:
        raise ValueError("Sage seat binding pattern changed")
    if bindings.get("primary_join_key") != "seat_id":
        raise ValueError("Sage seat binding join key changed")
    seats = sorted({seat for bundle in bindings["cold_start_bundles"]
                    for seat in bundle["required_seat_ids"]})
    if len(seats) != 14 or any(not SEAT_PATTERN.fullmatch(seat) for seat in seats):
        raise ValueError("first-chain bundle must contain 14 immutable seats")
    return seats


def _selected_cards(matrix: dict[str, Any], seats: list[str]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    cards = matrix["cards"]
    by_id = {card["id"]: card for card in cards}
    if len(by_id) != len(cards):
        raise ValueError("expert matrix card IDs must be unique")
    base = sorted((card for card in cards if card["tier"] == "E3" and "AGT-005" in card["seats"]),
                  key=lambda card: card["id"])
    if len(base) != 7:
        raise ValueError("Q8-C requires exactly seven AGT-005 E3 cards")
    selected = {card["id"]: card for card in base}
    upgrades = sorted((card for card in cards if card["tier"] == "E2"), key=lambda card: card["id"])
    for seat in seats:
        if seat == "AGT-005":
            continue
        for card in upgrades:
            if seat in card["seats"] and card["id"] not in selected:
                selected[card["id"]] = card
                break
    blocked = sorted(
        (card for card in cards if card["id"] not in selected and card["tier"] == "E1"
         and any(seat in card["seats"] for seat in seats)),
        key=lambda card: card["id"],
    )
    return sorted(selected.values(), key=lambda card: (card["tier"] != "E3", card["id"])), blocked


def _description(summary: Any, rules: list[Rule]) -> str:
    text = clean_text(summary if isinstance(summary, str) else "", rules)
    return text.strip().replace("\n", " ")[:160]


def build_skill_packs(sources: PackSources, rules: list[Rule]) -> dict[str, Any]:
    """Return internal draft files; never a public acceptance claim."""
    bindings = _json(sources.seat_bindings)
    matrix = _json(sources.matrix)
    supply_map = _yaml(sources.supply_map)
    calculators = _json(sources.calculators)
    playbook_data = _json(sources.playbook / "assets/playbook-data.json")
    if supply_map.get("schema_version") != "paper2skills.capability-supply-map.v1":
        raise ValueError("capability supply map version is unsupported")
    calculator_kinds = sorted(set(calculators["$defs"]["CalculatorInvocation"]
                                  ["properties"]["calculator_kind"]["enum"]))
    if len(calculator_kinds) != 4:
        raise ValueError("Sage calculator contract changed")
    seats = _first_chain_seats(bindings)
    cards, blocked = _selected_cards(matrix, seats)
    skills = {item["skill_id"]: item for item in supply_map["skills"]}
    playbook_records = {item["skill_id"]: item for item in playbook_data["skills"]}
    if len(skills) != len(supply_map["skills"]) or len(playbook_records) != len(playbook_data["skills"]):
        raise ValueError("skill IDs must be unique")
    files: dict[str, bytes] = {}
    draft_ids: list[str] = []
    for card in cards:
        skill_id = card["id"]
        if skill_id not in skills or skill_id not in playbook_records:
            raise ValueError(f"selected card missing from source registry: {skill_id}")
        source = skills[skill_id]["source"]
        card_path = sources.root / source["path"]
        reject_symlinks(card_path)
        raw = card_path.read_bytes()
        if digest(raw) != source["sha256"] or source["anchor_quote"] not in raw.decode("utf-8"):
            raise ValueError(f"source card changed: {skill_id}")
        public_id = "skill-" + digest(skill_id.encode("utf-8"))[:32]
        draft_ids.append(public_id)
        description = _description(playbook_records[skill_id].get("algorithm_summary"), rules)
        calculator_hit = bool(CALCULATOR_TERMS.search(raw.decode("utf-8")))
        frontmatter = {
            "name": public_id,
            "version": "0.1.0-draft",
            "description": description,
            "applicable_scopes": [],
            "required_knowledge_tiers": [],
            "required_calculators": [],
            "permission_ceiling": "read_only",
            "engine_interface_version": "skill-cv-v1",
            "static_supply_state": "preparing",
            "acceptance": "not_evaluated",
        }
        skill_md = clean_text(
            "---\n" + yaml.safe_dump(frontmatter, allow_unicode=True, sort_keys=False)
            + "---\n\n# 方法参考草案\n\n" + description + "\n\n"
            "本文件仅为 M0 论文方法卡的净室供给草案；尚无确定的适用范围、"
            "知识准入等级、结构化产物契约、独立签认与岗位效果证据，"
            "禁止直接上架或绑定专家职责槽。\n", rules,
        )
        pack = {
            "schema_version": "paper2skills.skill-pack-draft.v1",
            "public_skill_id": public_id,
            "skill_id": skill_id,
            "source_sha256": source["sha256"],
            "source_path": source["path"],
            "evidence_tier": card["tier"],
            "local_repro_grades": card.get("local_repro_grades", []),
            "seats": sorted(set(card["seats"]).intersection(seats)),
            "duty_slots": sorted(card.get("mapped_slots", [])),
            "capability_links": skills[skill_id]["links"],
            "frontmatter": frontmatter,
            "calculator_kinds": calculator_kinds if calculator_hit else [],
            "gaps": GAPS,
            "exit_actions": {action: False for action in EXIT_ACTIONS},
            "notice": "Skill pack draft only; no M2, seat binding or competency acceptance.",
        }
        files[f"packs/{public_id}/SKILL.md"] = skill_md.encode("utf-8")
        files[f"packs/{public_id}/pack.json"] = json_bytes(pack)
    blocked_report = {
        "schema_version": "paper2skills.blocked-candidate-queue.v1",
        "reason": "E1 卡片不得冒充 E2 升级卡；D-85 #18 要求先补本地复现与商业边界",
        "seats": seats,
        "cards": [{"skill_id": card["id"], "tier": card["tier"],
                   "seats": sorted(set(card["seats"]).intersection(seats)),
                   "status": "blocked_pending_E1_to_E2_evidence"} for card in blocked],
    }
    files["packs/blocked-candidates.json"] = json_bytes(blocked_report)
    audit = {
        "schema_version": "paper2skills.skill-pack-audit.v1",
        "selection": "Q8-C: AGT-005 E3 cards plus available E2 cards for other first-chain seats",
        "draft_count": len(draft_ids),
        "blocked_candidate_count": len(blocked),
        "first_chain_seats": len(seats),
        "covered_seats": sorted({seat for card in cards for seat in card["seats"] if seat in seats}),
        "gaps": sorted(GAPS),
        "result": "preparing",
    }
    files["packs/audit.json"] = json_bytes(audit)
    return {"files": files, "drafts": draft_ids, "counts": {
        "draft_packs": len(draft_ids), "blocked_candidates": len(blocked),
        "first_chain_seats": len(seats), "covered_seats": len(audit["covered_seats"]),
    }}
