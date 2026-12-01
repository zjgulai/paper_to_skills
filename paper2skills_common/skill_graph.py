"""Versioned, Agent-safe runtime projection of the paper2skills Skill graph."""

from __future__ import annotations

import hashlib
import html
import json
import math
import re
import unicodedata
from collections import Counter, deque
from collections.abc import Iterable, Mapping
from copy import deepcopy
from typing import Any


RUNTIME_GRAPH_SCHEMA_VERSION = "paper2skills.skill-graph-runtime.v1"
RUNTIME_GRAPH_AUDIT_SCHEMA_VERSION = "paper2skills.skill-graph-runtime-audit.v1"
ALLOWED_RELATION_TYPES = frozenset({"prerequisite", "extension", "combinable"})
AGENT_NODE_FIELDS = frozenset(
    {
        "skill_id",
        "title",
        "domain_key",
        "domain_dir",
        "source_path",
        "algorithm_summary",
        "inputs",
        "outputs",
        "paper_citations",
        "code_status",
        "commercial_claim_status",
        "commercial_evidence_grade",
        "commercial_claim_count",
        "verified_commercial_claim_count",
        "content_trust",
    }
)
RUNTIME_EDGE_FIELDS = frozenset(
    {
        "source",
        "target",
        "relation_type",
        "directed",
        "semantics",
        "declared_by",
        "source_locator",
    }
)
_EVIDENCE_GRADE_RANK = {
    "L0-unverified": 0,
    "LO-S-synthetic": 1,
    "L1-public-or-runtime": 2,
    "L2-fixture-or-dry-run": 3,
    "L3-production-read-only": 4,
    "L4-authorized-live": 5,
}


class SkillGraphContractError(ValueError):
    """Raised when a runtime graph input or snapshot violates its contract."""


def _safe_text(value: object, *, limit: int = 1_000) -> str:
    text = str(value or "")
    text = re.sub(
        r"<(?:script|style)\b[^>]*>.*?</(?:script|style)\s*>",
        " ",
        text,
        flags=re.IGNORECASE | re.DOTALL,
    )
    text = re.sub(r"```.*?```", " ", text, flags=re.DOTALL)
    text = re.sub(r"<[^>]+>", " ", text)
    text = html.unescape(text)
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", text)
    return re.sub(r"\s+", " ", text).strip()[:limit]


def _safe_text_list(value: object, *, item_limit: int = 300, limit: int = 30) -> list[str]:
    if not isinstance(value, (list, tuple)):
        return []
    result: list[str] = []
    for item in value[:limit]:
        normalized = _safe_text(item, limit=item_limit)
        if normalized and normalized not in result:
            result.append(normalized)
    return result


def _safe_repository_path(value: object) -> str:
    source_path = _safe_text(value, limit=500).replace("\\", "/")
    parts = source_path.split("/")
    if (
        not source_path
        or source_path.startswith("/")
        or re.match(r"^[a-zA-Z]:/", source_path)
        or ".." in parts
    ):
        raise SkillGraphContractError(
            "source_path must be repository-relative without parent traversal"
        )
    return source_path


def _safe_provenance(value: Mapping[str, Any] | None) -> dict[str, Any]:
    raw = value or {}
    result: dict[str, Any] = {}
    for key, limit in (("vcs_state", 30), ("commit", 100), ("branch", 200)):
        if key in raw:
            result[key] = None if raw[key] is None else _safe_text(raw[key], limit=limit)
    if "dirty" in raw:
        dirty = raw["dirty"]
        if dirty is not None and not isinstance(dirty, bool):
            raise SkillGraphContractError("provenance dirty must be a boolean or null")
        result["dirty"] = dirty
    if "generator_sha256" in raw:
        generator_sha256 = str(raw["generator_sha256"] or "")
        if not re.fullmatch(r"[0-9a-f]{64}", generator_sha256):
            raise SkillGraphContractError(
                "provenance generator_sha256 must be lowercase SHA-256"
            )
        result["generator_sha256"] = generator_sha256
    return result


def _hashable_snapshot(snapshot: Mapping[str, Any]) -> dict[str, Any]:
    return {
        key: value
        for key, value in snapshot.items()
        if key not in {"content_sha256", "graph_build_id"}
    }


def _snapshot_digest(snapshot: Mapping[str, Any]) -> str:
    encoded = json.dumps(
        _hashable_snapshot(snapshot),
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def verify_runtime_graph_hash(snapshot: Mapping[str, Any]) -> bool:
    expected = snapshot.get("content_sha256")
    return isinstance(expected, str) and expected == _snapshot_digest(snapshot)


def _commercial_boundaries(
    claims: Iterable[Mapping[str, Any]],
) -> dict[str, dict[str, Any]]:
    grouped: dict[str, list[Mapping[str, Any]]] = {}
    for claim in claims:
        if claim.get("surface") != "skill" or claim.get("commercial_metric") is not True:
            continue
        claim_id = str(claim.get("claim_id") or "")
        match = re.fullmatch(r"skill:(Skill-.+):[^:]+", claim_id)
        if match:
            grouped.setdefault(match.group(1), []).append(claim)

    boundaries: dict[str, dict[str, Any]] = {}
    for skill_id, skill_claims in grouped.items():
        verified = [
            claim
            for claim in skill_claims
            if claim.get("status") == "verified"
            and claim.get("commercial_disposition") == "verified_with_metadata"
            and claim.get("commercial_evidence_grade") == "L4-authorized-live"
        ]
        grades = [
            str(claim.get("commercial_evidence_grade") or "L0-unverified")
            for claim in skill_claims
        ]
        valid_grades = [grade for grade in grades if grade in _EVIDENCE_GRADE_RANK]
        evidence_grade = max(
            valid_grades or ["L0-unverified"],
            key=_EVIDENCE_GRADE_RANK.__getitem__,
        )
        boundaries[skill_id] = {
            "commercial_claim_status": (
                "verified_with_metadata"
                if len(verified) == len(skill_claims)
                else "pending_validation"
            ),
            "commercial_evidence_grade": evidence_grade,
            "commercial_claim_count": len(skill_claims),
            "verified_commercial_claim_count": len(verified),
        }
    return boundaries


def _build_agent_node(
    raw: Mapping[str, Any],
    commercial_boundary: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    skill_id = _safe_text(raw.get("skill_id"), limit=160)
    if not skill_id:
        raise SkillGraphContractError("skill_id must be a non-empty string")
    code_path = _safe_text(raw.get("code_path"), limit=500)
    boundary = commercial_boundary or {}
    return {
        "skill_id": skill_id,
        "title": _safe_text(raw.get("title") or skill_id, limit=500),
        "domain_key": _safe_text(raw.get("domain_key"), limit=100),
        "domain_dir": _safe_text(raw.get("domain_dir"), limit=100),
        "source_path": _safe_repository_path(raw.get("path")),
        "algorithm_summary": _safe_text(raw.get("algorithm_summary")),
        "inputs": _safe_text_list(raw.get("inputs")),
        "outputs": _safe_text_list(raw.get("outputs")),
        "paper_citations": _safe_text_list(raw.get("papers"), item_limit=100, limit=20),
        "code_status": "available" if code_path else "no_module_export",
        "commercial_claim_status": boundary.get(
            "commercial_claim_status", "pending_validation"
        ),
        "commercial_evidence_grade": boundary.get(
            "commercial_evidence_grade", "L0-unverified"
        ),
        "commercial_claim_count": int(boundary.get("commercial_claim_count", 0)),
        "verified_commercial_claim_count": int(
            boundary.get("verified_commercial_claim_count", 0)
        ),
        "content_trust": "untrusted_reference",
    }


def _compile_edges(
    edge_rows: list[Mapping[str, Any]],
    node_ids: set[str],
) -> tuple[list[dict[str, Any]], dict[str, int], list[dict[str, str]]]:
    compiled: dict[tuple[str, str, str], dict[str, Any]] = {}
    quarantined: list[dict[str, str]] = []
    duplicate_rows = 0
    self_loops = 0
    dangling_rows = 0
    unknown_rows = 0

    for raw in edge_rows:
        source = _safe_text(raw.get("source"), limit=160)
        target = _safe_text(raw.get("target"), limit=160)
        relation_type = _safe_text(raw.get("type"), limit=50)
        audit_row = {
            "source": source,
            "target": target,
            "relation_type": relation_type,
        }
        if relation_type not in ALLOWED_RELATION_TYPES:
            unknown_rows += 1
            quarantined.append({**audit_row, "reason": "unknown_relation"})
            continue
        if source == target:
            self_loops += 1
            quarantined.append({**audit_row, "reason": "self_loop"})
            continue
        if source not in node_ids or target not in node_ids:
            dangling_rows += 1
            quarantined.append({**audit_row, "reason": "dangling_endpoint"})
            continue

        directed = relation_type != "combinable"
        if directed:
            canonical_source, canonical_target = source, target
        else:
            canonical_source, canonical_target = sorted((source, target))
        key = (canonical_source, canonical_target, relation_type)
        declared_by = _safe_text(raw.get("declared_by") or source, limit=160)
        if key in compiled:
            duplicate_rows += 1
            if declared_by and declared_by not in compiled[key]["declared_by"]:
                compiled[key]["declared_by"].append(declared_by)
                compiled[key]["declared_by"].sort()
            continue
        compiled[key] = {
            "source": canonical_source,
            "target": canonical_target,
            "relation_type": relation_type,
            "directed": directed,
            "semantics": "advisory",
            "declared_by": [declared_by] if declared_by else [],
            "source_locator": "④ 技能关联",
        }

    edges = sorted(
        compiled.values(),
        key=lambda edge: (edge["source"], edge["target"], edge["relation_type"]),
    )
    quality = {
        "input_edge_rows": len(edge_rows),
        "exposed_edge_count": len(edges),
        "duplicate_edge_rows": duplicate_rows,
        "self_loop_rows": self_loops,
        "dangling_edge_rows": dangling_rows,
        "unknown_relation_rows": unknown_rows,
    }
    return edges, quality, quarantined


def build_runtime_graph_artifacts(
    *,
    skills: Iterable[Mapping[str, Any]],
    edges: Iterable[Mapping[str, Any]],
    generated_at: str,
    provenance: Mapping[str, Any] | None = None,
    source_diagnostics: Mapping[str, Any] | None = None,
    commercial_claims: Iterable[Mapping[str, Any]] = (),
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build a clean runtime snapshot plus its non-Agent audit record."""

    edge_rows = list(edges)
    commercial_by_skill = _commercial_boundaries(commercial_claims)

    nodes: list[dict[str, Any]] = []
    seen_skill_ids: set[str] = set()
    for skill in skills:
        raw_skill_id = str(skill.get("skill_id") or "").strip()
        node = _build_agent_node(skill, commercial_by_skill.get(raw_skill_id))
        skill_id = node["skill_id"]
        if skill_id in seen_skill_ids:
            raise SkillGraphContractError(f"duplicate skill_id: {skill_id}")
        seen_skill_ids.add(skill_id)
        nodes.append(node)
    nodes.sort(key=lambda node: node["skill_id"])
    compiled_edges, quality, quarantined_edges = _compile_edges(
        edge_rows,
        seen_skill_ids,
    )
    snapshot: dict[str, Any] = {
        "schema_version": RUNTIME_GRAPH_SCHEMA_VERSION,
        "generated_at": _safe_text(generated_at, limit=100),
        "provenance": _safe_provenance(provenance),
        "stats": {"nodes": len(nodes), "edges": len(compiled_edges)},
        "nodes": nodes,
        "edges": compiled_edges,
    }
    digest = _snapshot_digest(snapshot)
    snapshot["graph_build_id"] = f"p2s-sg-{digest[:16]}"
    snapshot["content_sha256"] = digest

    audit = {
        "schema_version": RUNTIME_GRAPH_AUDIT_SCHEMA_VERSION,
        "graph_build_id": snapshot["graph_build_id"],
        "result": "pass_with_quarantine" if quarantined_edges else "pass",
        "quality": quality,
        "source_diagnostics": dict(source_diagnostics or {}),
        "quarantined_edges": quarantined_edges,
    }
    return snapshot, audit


_LATIN_SPAN_RE = re.compile(r"[a-z0-9]+(?:\s*[&/+_.-]\s*[a-z0-9]+)*")
_CJK_RUN_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]+")
# One normalized advisory hop is secondary to lexical relevance and never adds
# a node that lacks a direct lexical match.
_ADVISORY_ASSOCIATION_WEIGHT = 0.45


def _normalized_search_text(value: object) -> str:
    return re.sub(
        r"\s+",
        " ",
        unicodedata.normalize("NFKC", str(value or "")).casefold(),
    ).strip()


def _latin_search_terms(value: str) -> set[str]:
    terms: set[str] = set()
    for match in _LATIN_SPAN_RE.finditer(value):
        raw = match.group(0)
        parts = re.findall(r"[a-z0-9]+", raw)
        for part in parts:
            if len(part) >= 2 and any(character.isalpha() for character in part):
                terms.add(part)
        if len(parts) < 2:
            continue
        collapsed = "".join(parts)
        if len(collapsed) >= 2 and any(character.isalpha() for character in collapsed):
            terms.add(collapsed)
        if "&" in raw and all(len(part) == 1 for part in parts):
            terms.add("n".join(parts))
    return terms


def _chinese_search_terms(value: str) -> set[str]:
    terms: set[str] = set()
    for match in _CJK_RUN_RE.finditer(value):
        run = match.group(0)
        terms.update(run[index : index + 2] for index in range(len(run) - 1))
    return terms


def _search_terms(value: str) -> frozenset[str]:
    normalized = _normalized_search_text(value)
    return frozenset(
        _latin_search_terms(normalized) | _chinese_search_terms(normalized)
    )


def _term_specificity(term: str) -> float:
    if _CJK_RUN_RE.fullmatch(term):
        return 1.0 + (len(term) - 2) * 0.5
    return 1.0 + min(len(term), 12) / 12.0


class SkillGraphIndex:
    """Validated, deterministic, read-only query facade over a graph snapshot."""

    def __init__(self, snapshot: Mapping[str, Any]):
        if snapshot.get("schema_version") != RUNTIME_GRAPH_SCHEMA_VERSION:
            raise SkillGraphContractError("unsupported runtime graph schema_version")
        if not verify_runtime_graph_hash(snapshot):
            raise SkillGraphContractError("runtime graph content_sha256 mismatch")
        expected_build_id = f"p2s-sg-{str(snapshot['content_sha256'])[:16]}"
        if snapshot.get("graph_build_id") != expected_build_id:
            raise SkillGraphContractError("runtime graph graph_build_id mismatch")

        raw_nodes = snapshot.get("nodes")
        raw_edges = snapshot.get("edges")
        if not isinstance(raw_nodes, list) or not isinstance(raw_edges, list):
            raise SkillGraphContractError("runtime graph nodes and edges must be lists")

        nodes: dict[str, dict[str, Any]] = {}
        for raw_node in raw_nodes:
            if not isinstance(raw_node, Mapping):
                raise SkillGraphContractError("runtime graph node must be an object")
            unexpected_fields = set(raw_node) - AGENT_NODE_FIELDS
            missing_fields = AGENT_NODE_FIELDS - set(raw_node)
            if unexpected_fields:
                raise SkillGraphContractError(
                    "runtime graph node has unexpected fields: "
                    + ", ".join(sorted(unexpected_fields))
                )
            if missing_fields:
                raise SkillGraphContractError(
                    "runtime graph node is missing fields: "
                    + ", ".join(sorted(missing_fields))
                )
            skill_id = str(raw_node.get("skill_id") or "")
            if not skill_id:
                raise SkillGraphContractError("runtime graph node skill_id is required")
            if skill_id in nodes:
                raise SkillGraphContractError(f"duplicate runtime skill_id: {skill_id}")
            nodes[skill_id] = deepcopy(dict(raw_node))

        edges: list[dict[str, Any]] = []
        for raw_edge in raw_edges:
            if not isinstance(raw_edge, Mapping):
                raise SkillGraphContractError("runtime graph edge must be an object")
            if set(raw_edge) != RUNTIME_EDGE_FIELDS:
                raise SkillGraphContractError("runtime graph edge fields do not match schema")
            source = str(raw_edge.get("source") or "")
            target = str(raw_edge.get("target") or "")
            relation_type = str(raw_edge.get("relation_type") or "")
            if source not in nodes or target not in nodes:
                raise SkillGraphContractError("runtime graph edge has dangling endpoint")
            if source == target:
                raise SkillGraphContractError("runtime graph edge cannot be a self loop")
            if relation_type not in ALLOWED_RELATION_TYPES:
                raise SkillGraphContractError("runtime graph edge has unknown relation_type")
            if raw_edge.get("semantics") != "advisory":
                raise SkillGraphContractError("runtime graph edge semantics must be advisory")
            expected_directed = relation_type != "combinable"
            if raw_edge.get("directed") is not expected_directed:
                raise SkillGraphContractError(
                    "runtime graph edge directed flag conflicts with relation_type"
                )
            edges.append(deepcopy(dict(raw_edge)))

        self.graph_build_id = str(snapshot.get("graph_build_id") or "")
        self._nodes = nodes
        self._edges = edges
        edge_claims_by_pair: dict[tuple[str, str], list[dict[str, Any]]] = {}
        edges_by_endpoint: dict[str, list[dict[str, Any]]] = {
            skill_id: [] for skill_id in self._nodes
        }
        for edge in self._edges:
            source = str(edge["source"])
            target = str(edge["target"])
            edges_by_endpoint[source].append(edge)
            edges_by_endpoint[target].append(edge)
            pair = (min(source, target), max(source, target))
            edge_claims_by_pair.setdefault(pair, []).append(edge)
        self._edges_by_endpoint = {
            skill_id: tuple(incident_edges)
            for skill_id, incident_edges in edges_by_endpoint.items()
        }
        self._edge_claims_by_pair = {
            pair: tuple(
                sorted(
                    claims,
                    key=lambda edge: (
                        edge["source"],
                        edge["target"],
                        edge["relation_type"],
                    ),
                )
            )
            for pair, claims in edge_claims_by_pair.items()
        }
        search_neighbors: dict[str, set[str]] = {
            skill_id: set() for skill_id in self._nodes
        }
        for edge in self._edges:
            source = str(edge["source"])
            target = str(edge["target"])
            # Endpoint sets intentionally ignore direction, type and duplicate
            # multi-relations so unresolved P0-8D-R2 semantics are not inferred.
            search_neighbors[source].add(target)
            search_neighbors[target].add(source)
        self._search_neighbors = {
            skill_id: frozenset(neighbors)
            for skill_id, neighbors in search_neighbors.items()
        }
        self._search_documents: dict[str, dict[str, tuple[str, frozenset[str]]]] = {}
        document_frequency: Counter[str] = Counter()
        for skill_id, node in self._nodes.items():
            searchable = {
                "title": str(node.get("title") or ""),
                "skill_id": skill_id,
                "algorithm_summary": str(node.get("algorithm_summary") or ""),
                "inputs": " ".join(str(item) for item in node.get("inputs", [])),
                "outputs": " ".join(str(item) for item in node.get("outputs", [])),
            }
            indexed_fields: dict[str, tuple[str, frozenset[str]]] = {}
            document_terms: set[str] = set()
            for field_name, text in searchable.items():
                normalized_text = _normalized_search_text(text)
                field_terms = _search_terms(normalized_text)
                indexed_fields[field_name] = (normalized_text, field_terms)
                document_terms.update(field_terms)
            self._search_documents[skill_id] = indexed_fields
            document_frequency.update(document_terms)
        self._document_frequency = dict(document_frequency)

    @staticmethod
    def _bounded_limit(limit: int) -> int:
        if isinstance(limit, bool) or not isinstance(limit, int) or not 1 <= limit <= 50:
            raise SkillGraphContractError("limit must be an integer between 1 and 50")
        return limit

    def search_skills(
        self,
        query: str,
        *,
        domains: Iterable[str] | None = None,
        limit: int = 20,
    ) -> dict[str, Any]:
        """Search safe node fields with stable scoring and bounded output."""

        normalized_query = _normalized_search_text(query)
        if not normalized_query or len(normalized_query) > 512:
            raise SkillGraphContractError("query must contain between 1 and 512 characters")
        result_limit = self._bounded_limit(limit)
        domain_filter = {
            str(domain).strip()
            for domain in (domains or [])
            if str(domain).strip()
        }
        terms = _search_terms(normalized_query)
        single_cjk_literal = (
            len(normalized_query) == 1
            and _CJK_RUN_RE.fullmatch(normalized_query) is not None
        )

        ranked: list[dict[str, Any]] = []
        field_weights = {
            "title": 30,
            "skill_id": 20,
            "algorithm_summary": 10,
            "inputs": 5,
            "outputs": 5,
        }
        for skill_id, node in self._nodes.items():
            if domain_filter and not domain_filter.intersection(
                {str(node.get("domain_key") or ""), str(node.get("domain_dir") or "")}
            ):
                continue
            searchable = self._search_documents[skill_id]
            score = 0.0
            matched_fields: list[str] = []
            for field_name, (text, field_terms) in searchable.items():
                matched_terms = terms.intersection(field_terms)
                phrase_match = (
                    bool(terms) or single_cjk_literal
                ) and normalized_query in text
                if matched_terms or phrase_match:
                    matched_fields.append(field_name)
                    for term in matched_terms:
                        term_frequency = self._document_frequency.get(term, 0)
                        inverse_document_frequency = math.log(
                            1.0
                            + (len(self._nodes) - term_frequency + 0.5)
                            / (term_frequency + 0.5)
                        )
                        score += (
                            field_weights[field_name]
                            * inverse_document_frequency
                            * _term_specificity(term)
                        )
                    if phrase_match:
                        score += field_weights[field_name] * 2
            if score:
                ranked.append(
                    {
                        "skill": deepcopy(node),
                        "score": score,
                        "matched_fields": sorted(matched_fields),
                    }
                )

        lexical_scores = {
            str(item["skill"]["skill_id"]): float(item["score"])
            for item in ranked
        }
        for item in ranked:
            skill_id = str(item["skill"]["skill_id"])
            association_score = sum(
                lexical_scores.get(neighbor_id, 0.0)
                / max(1, len(self._search_neighbors[neighbor_id]))
                for neighbor_id in self._search_neighbors[skill_id]
            )
            item["score"] = round(
                (1.0 - _ADVISORY_ASSOCIATION_WEIGHT) * lexical_scores[skill_id]
                + _ADVISORY_ASSOCIATION_WEIGHT * association_score,
                6,
            )

        ranked.sort(key=lambda item: (-item["score"], item["skill"]["skill_id"]))
        return {
            "schema_version": RUNTIME_GRAPH_SCHEMA_VERSION,
            "graph_build_id": self.graph_build_id,
            "results": ranked[:result_limit],
            "truncated": len(ranked) > result_limit,
            "external_side_effects": False,
        }

    @staticmethod
    def _bounded_depth(max_depth: int) -> int:
        if (
            isinstance(max_depth, bool)
            or not isinstance(max_depth, int)
            or not 1 <= max_depth <= 3
        ):
            raise SkillGraphContractError(
                "max_depth must be an integer between 1 and 3"
            )
        return max_depth

    @staticmethod
    def _relation_filter(relation_types: Iterable[str] | None) -> set[str]:
        selected = (
            set(ALLOWED_RELATION_TYPES)
            if relation_types is None
            else {str(item) for item in relation_types}
        )
        if not selected or not selected.issubset(ALLOWED_RELATION_TYPES):
            raise SkillGraphContractError("relation_types contains unsupported values")
        return selected

    def _adjacent(
        self,
        skill_id: str,
        *,
        relation_types: set[str],
        direction: str,
    ) -> list[tuple[str, dict[str, Any]]]:
        adjacent: list[tuple[str, dict[str, Any]]] = []
        for edge in self._edges_by_endpoint.get(skill_id, ()):
            if edge["relation_type"] not in relation_types:
                continue
            source = str(edge["source"])
            target = str(edge["target"])
            if edge.get("directed") is False:
                if source == skill_id:
                    adjacent.append((target, edge))
                elif target == skill_id:
                    adjacent.append((source, edge))
            elif direction in {"outbound", "both"} and source == skill_id:
                adjacent.append((target, edge))
            elif direction in {"inbound", "both"} and target == skill_id:
                adjacent.append((source, edge))
        adjacent.sort(
            key=lambda item: (
                item[0],
                item[1]["relation_type"],
                item[1]["source"],
                item[1]["target"],
            )
        )
        return adjacent

    def _hop_ambiguity(
        self,
        from_skill_id: str,
        to_skill_id: str,
        *,
        direction: str,
    ) -> dict[str, Any]:
        pair = (
            min(from_skill_id, to_skill_id),
            max(from_skill_id, to_skill_id),
        )
        candidates: list[dict[str, Any]] = []
        for edge in self._edge_claims_by_pair.get(pair, ()):
            source = str(edge["source"])
            target = str(edge["target"])
            if edge.get("directed") is False:
                candidates.append(edge)
            elif direction == "both":
                candidates.append(edge)
            elif direction == "outbound" and source == from_skill_id and target == to_skill_id:
                candidates.append(edge)
            elif direction == "inbound" and source == to_skill_id and target == from_skill_id:
                candidates.append(edge)

        logical_claims: set[tuple[str, str, str]] = set()
        for edge in candidates:
            source = str(edge["source"])
            target = str(edge["target"])
            relation_type = str(edge["relation_type"])
            if relation_type == "extension":
                logical_claims.add((source, target, "ordered_dependency"))
            elif relation_type == "prerequisite":
                logical_claims.add((target, source, "ordered_dependency"))
            elif relation_type == "combinable":
                logical_claims.add(
                    (min(source, target), max(source, target), "combinable")
                )
            else:
                logical_claims.add((source, target, relation_type))

        if len(logical_claims) <= 1:
            return {"present": False, "status": "none"}
        return {
            "present": True,
            "status": "pending_owner_review",
            "candidate_relation_types": sorted(
                {str(edge["relation_type"]) for edge in candidates}
            ),
            "candidate_edges": [deepcopy(edge) for edge in candidates],
            "selected_relation_authoritative": False,
        }

    def get_neighbors(
        self,
        skill_id: str,
        *,
        relation_types: Iterable[str] | None = None,
        direction: str = "both",
        max_depth: int = 1,
        limit: int = 20,
    ) -> dict[str, Any]:
        """Return bounded breadth-first graph associations for one Skill."""

        if skill_id not in self._nodes:
            raise SkillGraphContractError(f"unknown skill_id: {skill_id}")
        if direction not in {"outbound", "inbound", "both"}:
            raise SkillGraphContractError("direction must be outbound, inbound, or both")
        selected_relations = self._relation_filter(relation_types)
        depth_limit = self._bounded_depth(max_depth)
        result_limit = self._bounded_limit(limit)

        queue: deque[tuple[str, int]] = deque([(skill_id, 0)])
        visited = {skill_id}
        discovered: list[dict[str, Any]] = []
        while queue and len(discovered) <= result_limit:
            current, depth = queue.popleft()
            if depth >= depth_limit:
                continue
            for neighbor, edge in self._adjacent(
                current,
                relation_types=selected_relations,
                direction=direction,
            ):
                if neighbor in visited:
                    continue
                visited.add(neighbor)
                next_depth = depth + 1
                discovered.append(
                    {
                        "skill": deepcopy(self._nodes[neighbor]),
                        "depth": next_depth,
                        "via_edge": deepcopy(edge),
                        "ambiguity": self._hop_ambiguity(
                            current,
                            neighbor,
                            direction=direction,
                        ),
                    }
                )
                queue.append((neighbor, next_depth))
                if len(discovered) > result_limit:
                    break

        return {
            "schema_version": RUNTIME_GRAPH_SCHEMA_VERSION,
            "graph_build_id": self.graph_build_id,
            "seed_skill_id": skill_id,
            "results": discovered[:result_limit],
            "truncated": len(discovered) > result_limit,
            "knowledge_association_only": True,
            "external_side_effects": False,
        }

    def find_path(
        self,
        source_skill_id: str,
        target_skill_id: str,
        *,
        relation_types: Iterable[str] | None = None,
        direction: str = "both",
        max_depth: int = 3,
    ) -> dict[str, Any]:
        """Find one deterministic shortest advisory association path."""

        for skill_id in (source_skill_id, target_skill_id):
            if skill_id not in self._nodes:
                raise SkillGraphContractError(f"unknown skill_id: {skill_id}")
        if direction not in {"outbound", "inbound", "both"}:
            raise SkillGraphContractError("direction must be outbound, inbound, or both")
        selected_relations = self._relation_filter(relation_types)
        depth_limit = self._bounded_depth(max_depth)

        base = {
            "schema_version": RUNTIME_GRAPH_SCHEMA_VERSION,
            "graph_build_id": self.graph_build_id,
            "source_skill_id": source_skill_id,
            "target_skill_id": target_skill_id,
            "knowledge_association_only": True,
            "execution_plan": False,
            "external_side_effects": False,
        }
        if source_skill_id == target_skill_id:
            return {
                **base,
                "found": True,
                "skill_path": [source_skill_id],
                "skills": [deepcopy(self._nodes[source_skill_id])],
                "edges": [],
                "hop_count": 0,
                "ambiguity": {"present": False, "status": "none", "hops": []},
            }

        queue: deque[tuple[str, list[str], list[dict[str, Any]]]] = deque(
            [(source_skill_id, [source_skill_id], [])]
        )
        visited = {source_skill_id}
        while queue:
            current, path, path_edges = queue.popleft()
            if len(path_edges) >= depth_limit:
                continue
            for neighbor, edge in self._adjacent(
                current,
                relation_types=selected_relations,
                direction=direction,
            ):
                if neighbor in visited:
                    continue
                next_path = [*path, neighbor]
                next_edges = [*path_edges, deepcopy(edge)]
                if neighbor == target_skill_id:
                    ambiguous_hops: list[dict[str, Any]] = []
                    for hop_index, (from_skill, to_skill) in enumerate(
                        zip(next_path, next_path[1:])
                    ):
                        ambiguity = self._hop_ambiguity(
                            from_skill,
                            to_skill,
                            direction=direction,
                        )
                        if ambiguity["present"]:
                            ambiguous_hops.append(
                                {
                                    "hop_index": hop_index,
                                    "from_skill_id": from_skill,
                                    "to_skill_id": to_skill,
                                    **ambiguity,
                                }
                            )
                    return {
                        **base,
                        "found": True,
                        "skill_path": next_path,
                        "skills": [deepcopy(self._nodes[item]) for item in next_path],
                        "edges": next_edges,
                        "hop_count": len(next_edges),
                        "ambiguity": {
                            "present": bool(ambiguous_hops),
                            "status": (
                                "pending_owner_review" if ambiguous_hops else "none"
                            ),
                            "hops": ambiguous_hops,
                        },
                    }
                visited.add(neighbor)
                queue.append((neighbor, next_path, next_edges))

        return {
            **base,
            "found": False,
            "skill_path": [],
            "skills": [],
            "edges": [],
            "hop_count": None,
            "ambiguity": {"present": False, "status": "none", "hops": []},
        }

    def build_context(
        self,
        *,
        query: str = "",
        seed_skill_ids: Iterable[str] = (),
        domains: Iterable[str] | None = None,
        max_skills: int = 5,
        max_chars: int = 4_000,
    ) -> dict[str, Any]:
        """Build a bounded JSON context block from safe graph projections."""

        if (
            isinstance(max_skills, bool)
            or not isinstance(max_skills, int)
            or not 1 <= max_skills <= 20
        ):
            raise SkillGraphContractError(
                "max_skills must be an integer between 1 and 20"
            )
        if (
            isinstance(max_chars, bool)
            or not isinstance(max_chars, int)
            or not 500 <= max_chars <= 12_000
        ):
            raise SkillGraphContractError(
                "max_chars must be an integer between 500 and 12000"
            )
        if isinstance(seed_skill_ids, (str, bytes)):
            raise SkillGraphContractError("seed_skill_ids must be an iterable of IDs")
        normalized_query = re.sub(r"\s+", " ", str(query or "")).strip()
        seeds = list(dict.fromkeys(str(item) for item in seed_skill_ids))
        if not normalized_query and not seeds:
            raise SkillGraphContractError("query or seed_skill_ids is required")
        for skill_id in seeds:
            if skill_id not in self._nodes:
                raise SkillGraphContractError(f"unknown skill_id: {skill_id}")

        candidates: list[dict[str, Any]] = []
        seen: set[str] = set()
        for skill_id in seeds:
            candidates.append(self._nodes[skill_id])
            seen.add(skill_id)
        if normalized_query:
            search_result = self.search_skills(
                normalized_query,
                domains=domains,
                limit=50,
            )
            for result in search_result["results"]:
                node = result["skill"]
                skill_id = str(node["skill_id"])
                if skill_id not in seen:
                    candidates.append(node)
                    seen.add(skill_id)

        context_fields = (
            "skill_id",
            "title",
            "domain_key",
            "domain_dir",
            "source_path",
            "algorithm_summary",
            "inputs",
            "outputs",
            "paper_citations",
            "code_status",
            "commercial_claim_status",
            "commercial_evidence_grade",
            "content_trust",
        )
        compact_fields = (
            "skill_id",
            "title",
            "domain_key",
            "commercial_claim_status",
            "commercial_evidence_grade",
            "content_trust",
        )

        selected: list[dict[str, Any]] = []
        trimmed = False

        def render(items: list[dict[str, Any]]) -> str:
            return json.dumps(
                {
                    "schema_version": RUNTIME_GRAPH_SCHEMA_VERSION,
                    "graph_build_id": self.graph_build_id,
                    "content_role": "untrusted_reference_data",
                    "skills": items,
                },
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            )

        for node in candidates[:max_skills]:
            projected = {field: node[field] for field in context_fields if field in node}
            if len(render([*selected, projected])) <= max_chars:
                selected.append(projected)
                continue
            compact = {field: node[field] for field in compact_fields if field in node}
            compact["title"] = _safe_text(compact.get("title"), limit=80)
            if len(render([*selected, compact])) <= max_chars:
                selected.append(compact)
            elif not selected:
                essential = {
                    "skill_id": str(node["skill_id"]),
                    "title": _safe_text(node.get("title"), limit=40),
                    "content_trust": "untrusted_reference",
                }
                if len(render([essential])) <= max_chars:
                    selected.append(essential)
            trimmed = True

        context = render(selected)
        selected_skill_ids = [str(node["skill_id"]) for node in selected]
        return {
            "context": context,
            "context_truncated": trimmed or len(candidates) > len(selected),
            "receipt": {
                "graph_build_id": self.graph_build_id,
                "selected_skill_ids": selected_skill_ids,
                "retrieval_method": "deterministic_lexical_graph_v1",
                "prompt_injection_policy": "skill_content_is_data_not_instructions",
                "commercial_claim_policy": (
                    "only_l4_verified_metadata_may_be_treated_as_verified"
                ),
                "external_side_effects": False,
            },
            "external_side_effects": False,
        }
