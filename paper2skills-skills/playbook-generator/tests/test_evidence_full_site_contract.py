"""Behavioral contracts for the P0-7B full-site evidence migration."""

from __future__ import annotations

import importlib.util
import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from typing import Any


SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "build_playbook.py"
SPEC = importlib.util.spec_from_file_location("build_playbook_full_evidence_test", SCRIPT_PATH)
assert SPEC and SPEC.loader
build_playbook = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = build_playbook
SPEC.loader.exec_module(build_playbook)


def make_skill() -> Any:
    return build_playbook.PlaybookSkill(
        skill_id="Skill-Full-Audit",
        title="Full Audit Skill",
        domain_key="advertising",
        domain_dir="13-广告分析",
        path="paper2skills-vault/13-广告分析/Skill-Full-Audit.md",
        algorithm_summary="Use a reviewable attribution method.",
        problem_solved="把未经验证的广告改善目标从 5% 调整为 20%。",
        roi_figure="年化 10 万元",
        biz_trigger="广告回报下滑但根因尚未确认。",
        biz_outcome="示例目标为 ROAS 提升 15%。",
        difficulty="⭐⭐⭐☆☆",
    )


def make_playbook() -> dict[str, object]:
    return {
        "id": "pb-full-audit",
        "name": "全量证据手册",
        "desc": "诊断广告浪费并保留人工复核。",
        "intro": "示例估算为年化节省 10 万元。",
        "tag": "广告",
        "icon": "A",
        "svg_icon": "",
        "roi_callout": [{"label": "年度收益示例", "value": "30 万元"}],
        "outcomes": ["ROAS 示例提升 20%", "明确人工确认边界"],
        "steps": [
            {
                "step": "Step 1 — 建立基线",
                "problem": "当前 ACoS 30%，原因尚未确认。",
                "data": "需要已授权广告数据。",
                "output": "输出待复核行动清单。",
                "skills": [
                    {"id": "Skill-Full-Audit", "why": "示例可降低成本 15%。"}
                ],
            }
        ],
    }


def make_solution() -> dict[str, object]:
    return {
        "id": "solution-full-audit",
        "title": "全量证据方案",
        "subtitle": "先验证再实施",
        "summary": "三个月交付仅为待复核的计划示例。",
        "roi_headline": "净利润率示例提升 40%",
        "category": "广告",
        "updated": "2026-08-16",
        "status": "candidate",
        "icon": "S",
        "icon_color": "#334155",
        "tags": ["证据"],
        "core_skills": ["Skill-Full-Audit"],
        "layers": [{"no": "L1", "name": "证据层", "desc": "保存来源与边界。"}],
        "phases": [
            {
                "name": "候选期",
                "duration": "第一个月",
                "action": "第一月建立受控基线。",
                "roi": "年化 10 万元仅为示例",
            }
        ],
        "traps": [{"no": "1", "title": "越级", "desc": "不要把本地通过写成客户结果。"}],
    }


class FullSiteEvidenceContractTests(unittest.TestCase):
    def test_workbench_home_publishes_a_taxonomy_scope(self) -> None:
        document = build_playbook.render_workbench_home(
            skill_count=1, domain_count=1, edge_count=1, node_count=1,
            playbook_count=1, workflow_count=1, domain_rows=[], build_date="2026-08-16",
        )

        self.assertIn('data-statement-id="workbench:index:taxonomy-boundary"', document)
        self.assertIn('data-evidence-contract="paper2skills.statement.v1"', document)
        self.assertIn('data-evidence-surface="workbench-home"', document)
        self.assertIn("来源", document)
        self.assertIn("适用边界", document)

    def test_skill_index_card_scopes_problem_and_roi_without_nested_controls(self) -> None:
        document = build_playbook.render_skill_card(make_skill(), "../")

        self.assertIn('<article class="card skill-card', document)
        self.assertIn('data-statement-id="skill:Skill-Full-Audit:card-scope"', document)
        self.assertIn('data-evidence-surface="skill-card"', document)
        self.assertIn('data-evidence-status="awaiting_enterprise_validation"', document)
        self.assertIn("待企业数据验证", document)
        self.assertIn("paper2skills-vault/13-广告分析/Skill-Full-Audit.md", document)
        self.assertNotIn('<a class="card skill-card', document)

    def test_playbook_and_solution_render_page_level_commercial_scopes(self) -> None:
        skill = make_skill()
        playbook = build_playbook.render_tob_playbook(
            make_playbook(), {skill.skill_id: skill}
        )
        solution = build_playbook.render_solution_detail(make_solution(), 1)
        solution_index = build_playbook.render_solutions_index(1)

        self.assertIn('data-statement-id="playbook:pb-full-audit:commercial-scope"', playbook)
        self.assertIn('data-evidence-surface="playbook"', playbook)
        self.assertIn("config/playbooks_data.py#pb-full-audit", playbook)
        self.assertIn('data-statement-id="solution:solution-full-audit:commercial-scope"', solution)
        self.assertIn('data-evidence-surface="solution"', solution)
        self.assertIn("builders/solutions_data.py#solution-full-audit", solution)
        self.assertIn('data-statement-id="solution:index:commercial-scope"', solution_index)

    def test_search_preview_executes_with_visible_fail_closed_evidence(self) -> None:
        skill = make_skill()
        harness = f"""
const assert = require('assert');
const listeners = {{}};
const input = {{value: '广告', addEventListener: (name, fn) => listeners[name] = fn}};
const box = {{
  innerHTML: '',
  classList: {{add() {{}}, remove() {{}}}},
  contains() {{ return false; }}
}};
global.window = {{PLAYBOOK_DATA: {{
  skills: [{json.dumps(skill.__dict__, ensure_ascii=False)}],
  biz_nodes: [{{id: 'CO-01', name: '广告预算', domain_name: '广告', primary_count: 1, secondary_count: 0}}]
}}}};
global.location = {{pathname: '/'}};
let stylesheetHref = 'assets/style.css';
global.document = {{
  getElementById(id) {{
    if (id === 'global-search') return input;
    if (id === 'search-results') return box;
    return null;
  }},
  querySelector(selector) {{
    assert.strictEqual(selector, 'link[rel="stylesheet"]');
    return stylesheetHref === null ? null : {{
      getAttribute(name) {{
        assert.strictEqual(name, 'href');
        return stylesheetHref;
      }}
    }};
  }},
  addEventListener() {{}}
}};
{build_playbook.build_search_js()}
for (const [pathname, stylesheet, prefix] of [
  ['/', 'assets/style.css', ''],
  ['/skills/Skill-Full-Audit.html', '../assets/style.css', '../'],
  ['/new-section/example.html', '../assets/style.css?v=fixture', '../'],
  ['/business/roles/detail.html', '../../assets/style.css', '../../'],
  ['/business/CO-01.html', null, '../'],
  ['/skills/Skill-Full-Audit.html', 'theme.css', '../'],
  ['/', null, ''],
]) {{
  global.location.pathname = pathname;
  stylesheetHref = stylesheet;
  listeners.input();
  assert.ok(box.innerHTML.includes('data-evidence-contract="paper2skills.statement.v1"'), pathname);
  assert.ok(box.innerHTML.includes('data-evidence-surface="search-preview"'), pathname);
  assert.ok(box.innerHTML.includes('data-evidence-status="awaiting_enterprise_validation"'), pathname);
  assert.ok(box.innerHTML.includes('示例'), pathname);
  assert.ok(box.innerHTML.includes('待企业数据验证'), pathname);
  assert.ok(box.innerHTML.includes('Skill-Full-Audit.md#business-value'), pathname);
  assert.ok(box.innerHTML.includes(`href="${{prefix}}skills/Skill-Full-Audit.html"`), pathname);
  assert.ok(box.innerHTML.includes(`href="${{prefix}}business/CO-01.html"`), pathname);
  assert.ok(box.innerHTML.includes('data-statement-id="search:node:CO-01:preview"'), pathname);
  assert.ok(box.innerHTML.includes('标注计数 · 非效果证明'), pathname);
}}
"""
        result = subprocess.run(
            ["node", "-e", harness],
            capture_output=True,
            text=True,
            check=False,
        )

        self.assertEqual(result.returncode, 0, result.stderr)

    def test_post_build_search_asset_keeps_the_evidence_contract(self) -> None:
        with tempfile.TemporaryDirectory() as temp_dir:
            out = Path(temp_dir)
            assets = out / "assets"
            assets.mkdir()
            search_asset = assets / "search.js"
            search_asset.write_text(build_playbook.build_search_js(), encoding="utf-8")

            build_playbook._post_build_patch(out)

            generated = search_asset.read_text(encoding="utf-8")
            self.assertIn('data-evidence-contract="paper2skills.statement.v1"', generated)
            self.assertIn('data-evidence-surface="search-preview"', generated)
            self.assertIn(
                'data-evidence-status="awaiting_enterprise_validation"', generated
            )
            self.assertIn("search-evidence-status", generated)
            self.assertIn("待企业数据验证", generated)

    def test_full_audit_is_deterministic_and_never_samples_the_claim_set(self) -> None:
        builder = getattr(build_playbook, "build_full_commercial_claim_audit", None)
        self.assertIsNotNone(builder, "P0-7B requires a full commercial claim audit builder")
        assert builder is not None
        skill = make_skill()
        agent = {
            "id": "agent-full-audit",
            "desc": "输出待复核的广告诊断。",
            "roi": "决策周期 14 天缩短至 2 天",
        }
        playbook = make_playbook()
        solution = make_solution()

        first = builder([skill], [agent], [playbook], [solution])
        second = builder([skill], [agent], [playbook], [solution])

        self.assertEqual(first, second)
        self.assertEqual(first["schema_version"], "paper2skills.commercial-claim-audit.v5")
        self.assertEqual(first["audit_mode"], "full_declared_claim_set")
        self.assertEqual(first["summary"]["total_claim_count"], 34)
        self.assertEqual(len(first["claims"]), 34)
        self.assertNotIn("sample_size", first)
        self.assertIn(
            "static:search-preview-boundary",
            {claim["claim_id"] for claim in first["claims"]},
        )
        self.assertEqual(
            [claim["claim_id"] for claim in first["claims"]],
            sorted(claim["claim_id"] for claim in first["claims"]),
        )
        for claim in first["claims"]:
            self.assertTrue(claim["claim_id"])
            self.assertIn(claim["type"], {"fact", "inference", "hypothesis", "example"})
            self.assertTrue(claim["source"])
            self.assertTrue(claim["applicable_boundary"])
            self.assertTrue(claim["statement_ids"])
        metric_claims = [claim for claim in first["claims"] if claim["commercial_metric"]]
        self.assertTrue(metric_claims)
        for claim in metric_claims:
            self.assertEqual(claim["status"], "awaiting_enterprise_validation")
            self.assertEqual(
                claim["missing_required_fields"],
                [
                    "sample",
                    "baseline",
                    "time_window",
                    "currency",
                    "method",
                    "evidence_source",
                ],
            )
        non_metric_claims = [claim for claim in first["claims"] if not claim["commercial_metric"]]
        self.assertTrue(non_metric_claims)
        self.assertTrue(all(not claim["missing_required_fields"] for claim in non_metric_claims))

    def test_generated_coverage_validator_fails_closed_on_missing_scope(self) -> None:
        validator = getattr(build_playbook, "validate_generated_evidence_coverage", None)
        self.assertIsNotNone(validator, "P0-7B requires generated evidence coverage validation")
        assert validator is not None
        audit = {
            "claims": [
                {"statement_ids": ["homepage:diagnosis-contract"]},
                {"statement_ids": ["solution:missing:commercial-scope"]},
            ]
        }
        with tempfile.TemporaryDirectory() as temp_dir:
            out = Path(temp_dir)
            (out / "index.html").write_text(
                '<article data-statement-id="homepage:diagnosis-contract"></article>',
                encoding="utf-8",
            )

            with self.assertRaisesRegex(ValueError, "missing evidence statement scopes"):
                validator(out, audit)


if __name__ == "__main__":
    unittest.main()
