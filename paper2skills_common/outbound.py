"""Build and verify an isolated, reference-only public supply catalog."""

from __future__ import annotations

import hashlib
import html
import json
import re
from pathlib import Path
from typing import Any

CONTRACT_RELATIVE_PATH = (
    "../Sage_hub/Sage-Native-soul/docs/contracts/"
    "sage-d04-05-seller-sanitization-v1.json"
)
PUBLIC_FIELDS = (
    "title", "domain_key", "algorithm_summary", "problem_solved",
    "business_scenarios", "inputs", "outputs", "papers",
)
REPLACEMENTS = {
    "RULE-STORE-ROUTE-CODE": "公开功能",
    "RULE-DOMAIN-CODE": "能力目录",
    "RULE-SCENARIO-CODE": "经营场景",
    "RULE-BVS-CODE": "业务价值流",
    "RULE-CVS-CODE": "支撑活动",
    "RULE-KNOWLEDGE-TIER": "知识依据",
    "RULE-WORK-PACKAGE": "研发工作项",
    "RULE-OPERATING-SCOPE-IDENT": "适用经营范围",
    "RULE-SPECIALIST-SEAT-ID": "标准岗位",
    "RULE-MANAGEMENT-SEAT-ID": "管理岗位",
    "RULE-DUTY-SLOT-ID": "专业职责",
    "RULE-PLATFORM-PKG-ID": "平台能力",
    "RULE-UNIFIED-DECISION-ID": "待裁事项",
    "RULE-ARCHITECTURE-GAP-ID": "需求缺口",
    "RULE-LEGACY-AGENT-BRAND": "业务能力",
    "RULE-INTERNAL-SOURCE-REPO": "能力知识库",
    "RULE-CLEANROOM-RED-SOURCE": "受限来源",
    "RULE-REAL-ASIN-LITERAL": "SKU-DEMO-01",
    "RULE-OFFICIAL-REVIEW-ID": "评审事项",
    "RULE-INTERNAL-FLOW-ID": "业务工作流",
    "RULE-MGT-SKILL-SLOT-ID": "管理补证",
    "RULE-SOURCE-CATALOG-ID": "来源目录",
    "RULE-INTERNAL-COST-MICROS": "计费口径",
    # 上游对 PROTOCOL-JARGON 标 ui_warning，本出口按 hard_block 处理：
    # 公开面只出 reference_only 参考文本，宁可少出也不留协议缩写。
    "RULE-INTERNAL-PROTOCOL-JARGON": "工具服务",
}
LOCAL_RULES = (
    ("PRIVATE-BRAND", re.compile("Momcozy", re.I), "某头部母婴品牌"),
    ("LOCAL-PATH", re.compile(r'(?:/Users/|/home/)[^\s"\x27`<>]+'), "内部路径"),
)
Rule = tuple[str, re.Pattern[str], str]


def digest(raw: bytes) -> str:
    return hashlib.sha256(raw).hexdigest()


def load_rules(path: Path) -> tuple[list[Rule], dict[str, Any]]:
    raw = path.read_bytes()
    spec = json.loads(raw)
    rules: list[Rule] = []
    for item in spec["rules"]:
        rule_id = item["rule_id"]
        flags = item.get("flags", "")
        if rule_id not in REPLACEMENTS or flags not in {"", "i"}:
            raise ValueError(f"unsupported sanitization rule: {rule_id}")
        rules.append((rule_id, re.compile(item["pattern"], re.I if flags else 0),
                      REPLACEMENTS[rule_id]))
    if {rule[0] for rule in rules} != set(REPLACEMENTS) or len(rules) != len(REPLACEMENTS):
        raise ValueError("Sage sanitization rule set is incomplete or duplicated")
    for sample in spec["clean_samples"]:
        if violations(sample["sample_text"], rules):
            raise ValueError(f"clean contract fixture failed: {sample['id']}")
    for sample in spec["blocked_samples"]:
        text = sample.get("sample_text") or "".join(sample.get("sample_segments", []))
        detected = {hit["rule_id"] for hit in violations(text, rules)}
        if not set(sample["expected_rule_ids"]).issubset(detected):
            raise ValueError(f"blocked contract fixture failed: {sample['id']}")
    # Composite duty IDs must be removed before their nested seat IDs.
    rules.sort(key=lambda rule: rule[0] != "RULE-DUTY-SLOT-ID")
    return rules + list(LOCAL_RULES), {
        "contract": spec["contract"], "version": spec["contract_version"],
        "sha256": digest(raw), "sage_rule_count": len(rules),
        "fixture_count": len(spec["clean_samples"]) + len(spec["blocked_samples"]),
    }


def violations(text: str, rules: list[Rule]) -> list[dict[str, Any]]:
    return [
        {"rule_id": rule_id, "count": len(matches)}
        for rule_id, pattern, _ in rules if (matches := list(pattern.finditer(text)))
    ]


def clean_text(value: Any, rules: list[Rule]) -> Any:
    if isinstance(value, str):
        for _, pattern, replacement in rules:
            value = pattern.sub(replacement, value)
        return value
    if isinstance(value, list):
        return [clean_text(item, rules) for item in value]
    if value is None:
        return None
    raise ValueError("public text fields must contain strings or string lists")


def reject_symlinks(path: Path) -> None:
    if any(part.is_symlink() for part in (path, *path.parents)):
        raise ValueError("source and output paths must not contain symlinks")


def json_bytes(value: Any) -> bytes:
    return (json.dumps(value, ensure_ascii=False, indent=2) + "\n").encode("utf-8")


def export_catalog(root: Path, playbook: Path, out: Path, contract_path: Path) -> dict[str, Any]:
    for path in (root, playbook, out):
        reject_symlinks(path.absolute())
    root, playbook, out = root.resolve(), playbook.resolve(), out.resolve()
    if out != root / "outbound":
        raise ValueError("output must be the project's isolated outbound directory")
    if out == playbook or out in playbook.parents or playbook in out.parents:
        raise ValueError("outbound and playbook paths must be disjoint")
    rules, contract = load_rules(contract_path)
    data_path, build_path = playbook / "assets/playbook-data.json", playbook / "build-report.json"
    reject_symlinks(data_path)
    reject_symlinks(build_path)
    raw_data, raw_build = data_path.read_bytes(), build_path.read_bytes()
    data, build = json.loads(raw_data), json.loads(raw_build)
    records, source_map = [], []
    seen: set[str] = set()
    for source in data["skills"]:
        skill_id = source["skill_id"]
        if not isinstance(skill_id, str) or not skill_id or skill_id in seen:
            raise ValueError("source skill IDs must be non-empty and unique")
        seen.add(skill_id)
        public_id = "skill-" + digest(skill_id.encode("utf-8"))[:32]
        records.append({"id": public_id, **{
            field: clean_text(source.get(field), rules) for field in PUBLIC_FIELDS
        }})
        source_map.append({"id": public_id, "skill_id": skill_id,
                           "source_record_sha256": digest(json_bytes(source))})
    if not records or len(records) != build["skill_pages"]:
        raise ValueError("catalog count disagrees with the completed build report")
    catalog = {"schema_version": "sage.supply-reference-catalog.v1",
               "state": "preparing", "usage": "reference_only",
               "notice": "仅为方法参考；未通过技能接入、专业效果或企业岗位胜任验收。",
               "records": records}
    items = "\n".join(
        f'<li id="{record["id"]}"><strong>{html.escape(record["title"] or "方法参考")}</strong>'
        f'<p>{html.escape(record["algorithm_summary"] or "")}</p></li>' for record in records
    )
    page = (
        '<!doctype html><html lang="zh-CN"><meta charset="utf-8">'
        '<title>方法参考目录</title><main><h1>方法参考目录</h1>'
        f'<p>{html.escape(catalog["notice"])}</p><a href="catalog.json">结构化目录</a>'
        f'<ul>{items}</ul></main></html>\n'
    )
    public_files = {"catalog.json": json_bytes(catalog), "index.html": page.encode("utf-8")}
    hits = {name: violations(raw.decode("utf-8"), rules) for name, raw in public_files.items()}
    if any(hits.values()):
        raise ValueError(f"public output blocked by sanitization rules: {hits}")
    manifest = {"schema_version": "paper2skills.outbound-manifest.v1", "state": "preparing",
                "acceptance": "not_evaluated", "contract": contract,
                "source_build_sha256": digest(raw_build), "source_data_sha256": digest(raw_data),
                "skill_count": len(records), "public_files": {
                    name: digest(raw) for name, raw in public_files.items()
                }}
    release_id = digest(json_bytes(manifest))
    release = out / "releases" / release_id
    files = {**{f"public/{name}": raw for name, raw in public_files.items()},
             "internal/source-map.json": json_bytes(source_map),
             "internal/audit.json": json_bytes({"result": "pass", "violations": hits,
                                               "contract": contract}),
             "internal/manifest.json": json_bytes(manifest)}
    # Releases are immutable; the pointer is published only after all files exist.
    for relative, raw in files.items():
        path = release / relative
        reject_symlinks(path)
        if path.exists() and path.read_bytes() != raw:
            raise ValueError("an immutable outbound release has changed")
        path.parent.mkdir(parents=True, exist_ok=True)
        if not path.exists():
            with path.open("xb") as handle:
                handle.write(raw)
    pointer = {**manifest, "release_id": release_id}
    path = out / "manifest.json"
    reject_symlinks(path)
    temporary = out / "manifest.json.tmp"
    reject_symlinks(temporary)
    temporary.write_bytes(json_bytes(pointer))
    temporary.replace(path)
    return {"result": "pass", "state": "preparing", "skill_count": len(records),
            "violations": 0, "release_id": release_id,
            "public_directory": f"outbound/releases/{release_id}/public"}


def check_outbound(root: Path, contract_path: Path) -> dict[str, Any]:
    try:
        rules, contract = load_rules(contract_path)
        out = root.resolve() / "outbound"
        pointer_path = out / "manifest.json"
        reject_symlinks(pointer_path)
        pointer = json.loads(pointer_path.read_text(encoding="utf-8"))
        release_id = pointer["release_id"]
        if not re.fullmatch(r"[a-f0-9]{64}", release_id):
            raise ValueError("invalid outbound release ID")
        if pointer["state"] != "preparing" or pointer["acceptance"] != "not_evaluated":
            raise ValueError("draft output must not claim Sage acceptance")
        if pointer["contract"] != contract:
            raise ValueError("Sage sanitization contract changed; rebuild outbound")
        public = out / "releases" / release_id / "public"
        reject_symlinks(public)
        if set(pointer["public_files"]) != {"catalog.json", "index.html"}:
            raise ValueError("unexpected public file manifest")
        if {path.name for path in public.iterdir()} != set(pointer["public_files"]):
            raise ValueError("unexpected public output files")
        for name, expected in pointer["public_files"].items():
            path = public / name
            reject_symlinks(path)
            raw = path.read_bytes()
            if digest(raw) != expected or violations(raw.decode("utf-8"), rules):
                raise ValueError(f"public output failed integrity/sanitization: {name}")
        catalog = json.loads((public / "catalog.json").read_text(encoding="utf-8"))
        if (catalog["state"] != "preparing" or catalog["usage"] != "reference_only"
                or len(catalog["records"]) != pointer["skill_count"]):
            raise ValueError("public catalog status/count is inconsistent")
        return {"result": "pass", "violations": 0, "skill_count": pointer["skill_count"],
                "errors": []}
    except (OSError, ValueError, KeyError, TypeError) as exc:
        return {"result": "blocked", "errors": [str(exc)]}
