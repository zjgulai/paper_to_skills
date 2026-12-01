#!/usr/bin/env python3
"""Build commercial trust surfaces for safe local design review.

This preview path deliberately avoids parsing the Skill vault, so visual work can
be reviewed even when unrelated content files make the full build unavailable.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from build_playbook import (
    WORKFLOW_RULES,
    build_capability_gate_js,
    load_capability_truth,
    marketing_page,
    render_capabilities_page,
    render_index,
    render_maturity_report,
    render_privacy_page,
    render_pricing_page,
    render_settings_page,
    resolve_build_time,
    write_file,
)
from builders.css_builder import build_css


PROJECT_ROOT = Path(__file__).resolve().parents[3]


def load_counts(report_path: Path) -> tuple[int, int, int]:
    """Load display metadata from the latest local build report when available."""
    if not report_path.exists():
        return 0, 25, 0
    report = json.loads(report_path.read_text(encoding="utf-8"))
    return (
        int(report.get("skill_pages", 0)),
        int(report.get("domains", 25)),
        int(report.get("edges", 0)),
    )


def build_preview(out: Path, report_path: Path) -> Path:
    skill_count, domain_count, edge_count = load_counts(report_path)
    build_time = resolve_build_time()
    write_file(out / "assets" / "style.css", build_css())
    write_file(
        out / "assets" / "capabilities.json",
        json.dumps(load_capability_truth(), ensure_ascii=False, indent=2),
    )
    write_file(out / "assets" / "capability-gate.js", build_capability_gate_js())
    body = render_index(
        skill_count=skill_count,
        domain_count=domain_count,
        edge_count=edge_count,
        domains=[],
        skills=[],
        workflow_count=len(WORKFLOW_RULES),
        build_date=build_time.strftime("%Y-%m-%d"),
    )
    write_file(out / "index.html", marketing_page("证据型业务诊断", body))
    write_file(out / "pricing.html", render_pricing_page(skill_count))
    write_file(out / "settings.html", render_settings_page())
    write_file(out / "privacy.html", render_privacy_page())
    write_file(out / "capabilities.html", render_capabilities_page())
    write_file(
        out / "maturity-report.html",
        render_maturity_report(skill_count, edge_count, domain_count),
    )
    write_file(
        out / "preview-report.json",
        json.dumps(
            {
                "kind": "commercial-trust-surfaces-preview",
                "source_report": str(report_path),
                "skill_count": skill_count,
                "domain_count": domain_count,
                "edge_count": edge_count,
                "outputs": [
                    "index.html",
                    "pricing.html",
                    "settings.html",
                    "privacy.html",
                    "capabilities.html",
                    "maturity-report.html",
                ],
            },
            ensure_ascii=False,
            indent=2,
        ),
    )
    return out / "index.html"


def main() -> int:
    parser = argparse.ArgumentParser(description="Build paper2skills commercial trust surface previews")
    parser.add_argument("--out", default=str(PROJECT_ROOT / ".preview" / "commercial-home"))
    parser.add_argument("--report", default=str(PROJECT_ROOT / "playbook" / "build-report.json"))
    args = parser.parse_args()

    output = build_preview(Path(args.out).resolve(), Path(args.report).resolve())
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
