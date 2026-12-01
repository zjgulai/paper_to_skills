"""Static retrieval must keep the Runtime Graph's ranking and evidence boundaries."""

from __future__ import annotations

import importlib.util
import hashlib
from copy import deepcopy
import json
import shutil
import subprocess
import sys
import unittest
from pathlib import Path
from typing import Any


SCRIPT_PATH = Path(__file__).resolve().parents[1] / "scripts" / "build_playbook.py"
SPEC = importlib.util.spec_from_file_location("build_playbook_chat_retrieval_test", SCRIPT_PATH)
assert SPEC and SPEC.loader
build_playbook = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = build_playbook
SPEC.loader.exec_module(build_playbook)

from paper2skills_common.skill_graph import SkillGraphIndex, build_runtime_graph_artifacts


def make_snapshot() -> dict[str, Any]:
    titles = {
        "Skill-Inventory": "大促备货与安全库存预测",
        "Skill-Forecast": "库存需求预测 P&L planning",
        "Skill-Advertising": "广告 ROI 与 ACoS 归因优化",
        "Skill-Noise": "跨境供应链运营通用方法",
        "Skill-Unicode": "Straße ＡＣｏＳ ΟΣ",
        "Skill-Latin": "abc 方法",
    }
    skills = [
        {
            "skill_id": skill_id,
            "title": title,
            "domain_key": "advertising" if "Advertising" in skill_id else "supply_chain",
            "domain_dir": "04-供应链",
            "path": f"paper2skills-vault/04-供应链/{skill_id}.md",
            "algorithm_summary": "需求预测与库存分配" if "Inventory" in skill_id else title,
            "inputs": ["日销量", "库存流水"] if "Inventory" in skill_id else [],
            "outputs": ["补货建议"] if "Inventory" in skill_id else [],
        }
        for skill_id, title in titles.items()
    ]
    edges = [
        {"source": "Skill-Inventory", "target": "Skill-Forecast", "type": "prerequisite"},
        {"source": "Skill-Forecast", "target": "Skill-Inventory", "type": "extension"},
        {"source": "Skill-Inventory", "target": "Skill-Advertising", "type": "combinable"},
        {"source": "Skill-Inventory", "target": "Skill-Advertising", "type": "extension"},
        {"source": "Skill-Advertising", "target": "Skill-Noise", "type": "combinable"},
        {"source": "Skill-Noise", "target": "Skill-Noise", "type": "combinable"},
        {"source": "Skill-Noise", "target": "Skill-Missing", "type": "extension"},
    ]
    snapshot, _ = build_runtime_graph_artifacts(
        skills=skills, edges=edges, generated_at="2026-11-04T00:00:00"
    )
    return snapshot


class ChatRetrievalContractTests(unittest.TestCase):
    def run_browser_logic(self, body: str, snapshot: dict[str, Any] | None = None) -> Any:
        if not shutil.which("node"):
            self.skipTest("Node.js is required for browser/runtime parity")
        program = r"""
const vm = require('node:vm');
const {webcrypto} = require('node:crypto');
const {TextEncoder} = require('node:util');
const request = JSON.parse(require('node:fs').readFileSync(0, 'utf8'));
const context = {
  window: {addEventListener() {}},
  document: {getElementById() { return null; }, querySelectorAll() { return []; }},
  crypto: webcrypto, TextEncoder, console,
};
vm.createContext(context);
vm.runInContext(request.script, context);
context.snapshot = request.snapshot;
(async () => {
  const value = await vm.runInContext('(async () => {' + request.body + '})()', context);
  process.stdout.write(JSON.stringify(value));
})().catch(error => { console.error(error); process.exitCode = 1; });
"""
        completed = subprocess.run(
            ["node", "-e", program],
            input=json.dumps(
                {"script": build_playbook.build_chat_page_js(), "body": body,
                 "snapshot": snapshot if snapshot is not None else make_snapshot()}, ensure_ascii=False
            ),
            text=True, capture_output=True, timeout=20, check=False,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        return json.loads(completed.stdout)

    def test_browser_search_matches_runtime_results_fields_and_scores(self) -> None:
        snapshot = make_snapshot()
        queries = [
            "大促备货与安全库存预测", "广告 ROI 与 ACoS 归因优化", "日销量",
            "P&L", "pnl", "库", "ＳＴＲＡＳＳＥ", "Straße", "ΟΣ", "ος",
            "987654", "!!!", "不存在的高维拓扑方法", "ACoS", "\U0001ccd6\U0001ccd7\U0001ccd8",
        ]
        observed = self.run_browser_logic(
            "const index = await window.P2SSkillGraph.openIndex(snapshot, snapshot.graph_build_id);\n"
            f"return {json.dumps(queries, ensure_ascii=False)}.map(query => index.searchSkills(query, {{limit: 3}}));",
            snapshot,
        )
        oracle = SkillGraphIndex(snapshot)
        for query, actual in zip(queries, observed):
            with self.subTest(query=query):
                expected = oracle.search_skills(query, limit=3)
                self.assertEqual(actual["graph_build_id"], expected["graph_build_id"])
                self.assertEqual(actual["truncated"], expected["truncated"])
                self.assertEqual(
                    [row["skill"]["skill_id"] for row in actual["results"]],
                    [row["skill"]["skill_id"] for row in expected["results"]],
                )
                for left, right in zip(actual["results"], expected["results"]):
                    self.assertEqual(left["matched_fields"], right["matched_fields"])
                    self.assertAlmostEqual(left["score"], right["score"], places=6)

    def test_browser_neighbors_preserve_declarations_and_ambiguity(self) -> None:
        snapshot = make_snapshot()
        actual = self.run_browser_logic(
            "return (await window.P2SSkillGraph.openIndex(snapshot, snapshot.graph_build_id)).getNeighbors('Skill-Inventory', 3);",
            snapshot,
        )
        expected = SkillGraphIndex(snapshot).get_neighbors("Skill-Inventory", limit=3)
        self.assertEqual(actual, expected)
        self.assertTrue(actual["knowledge_association_only"])
        self.assertFalse(actual["external_side_effects"])

    def test_browser_filters_do_not_leak_other_domains(self) -> None:
        actual = self.run_browser_logic(
            "return (await window.P2SSkillGraph.openIndex(snapshot, snapshot.graph_build_id)).searchSkills('库存 广告', {domains: [' advertising ', ''], limit: 6});"
        )
        expected = SkillGraphIndex(make_snapshot()).search_skills(
            "库存 广告", domains=[" advertising ", ""], limit=6
        )
        self.assertEqual(actual, expected)

    def test_snapshot_hash_and_page_pin_are_verified_before_search(self) -> None:
        actual = self.run_browser_logic(
            """
const api = window.P2SSkillGraph;
await api.openIndex(snapshot, snapshot.graph_build_id);
const statuses = [];
for (const variant of [
  {...snapshot, nodes: snapshot.nodes.map((n, i) => i ? n : {...n, title: 'tampered'})},
  {...snapshot, content_sha256: '0'.repeat(64)},
]) {
  try { await api.openIndex(variant, snapshot.graph_build_id); statuses.push('accepted'); }
  catch (error) { statuses.push('rejected'); }
}
try { await api.openIndex(snapshot, 'p2s-sg-0000000000000000'); statuses.push('accepted'); }
catch (error) { statuses.push('rejected'); }
return statuses;
"""
        )
        self.assertEqual(actual, ["rejected", "rejected", "rejected"])

    def test_invalid_query_and_structurally_invalid_graph_are_rejected(self) -> None:
        actual = self.run_browser_logic(
            """
const api = window.P2SSkillGraph;
const index = await api.openIndex(snapshot, snapshot.graph_build_id);
const statuses = [];
for (const query of ['', '  ', 'x'.repeat(513)]) {
  try { index.searchSkills(query); statuses.push('accepted'); }
  catch (error) { statuses.push('rejected'); }
}
for (const variant of [
  {...snapshot, schema_version: 'unknown'},
  {...snapshot, nodes: [...snapshot.nodes, snapshot.nodes[0]]},
  {...snapshot, edges: [{...snapshot.edges[0], target: 'Skill-Missing'}]},
  {...snapshot, edges: [{...snapshot.edges[0], semantics: 'execution'}]},
]) {
  try { await api.openIndex(variant, variant.graph_build_id); statuses.push('accepted'); }
  catch (error) { statuses.push('rejected'); }
}
return statuses;
"""
        )
        self.assertEqual(actual, ["rejected"] * 7)

    @unittest.skipUnless(shutil.which("node"), "Node.js is required for browser state tests")
    def test_loading_failure_retry_and_rendered_evidence_states(self) -> None:
        program = r"""
const assert = require('node:assert/strict');
const {webcrypto} = require('node:crypto');
const vm = require('node:vm');
const request = JSON.parse(require('node:fs').readFileSync(0, 'utf8'));
class Element {
  constructor(tag) { this.tag = tag; this.children = []; this.dataset = {}; this.handlers = {}; this.attributes = {}; this.text = ''; this.value = ''; }
  set textContent(value) { this.text = value; this.children = []; }
  get textContent() { return this.text + this.children.map(child => child.textContent).join(''); }
  appendChild(child) { this.children.push(child); return child; }
  replaceChildren(...children) { this.text = ''; this.children = children; }
  setAttribute(key, value) { this.attributes[key] = value; }
  addEventListener(name, callback) { this.handlers[name] = callback; }
}
const root = new Element('main');
root.dataset = {graphBuildId: request.snapshot.graph_build_id, graphUrl: 'assets/skill-graph-runtime.json', nav: ''};
const ids = Object.fromEntries(['chat-input', 'chat-send', 'chat-messages', 'chat-result-status', 'chat-snapshot-receipt', 'chat-retry'].map(id => [id, new Element('div')]));
ids['chat-router'] = root;
const suggestion = new Element('button');
suggestion.textContent = '库存';
root.querySelectorAll = () => [suggestion];
let fetchCount = 0;
let reloadCount = 0;
const fetches = [];
const context = {
  document: {getElementById: id => ids[id], createElement: tag => new Element(tag), createTextNode: text => {const el = new Element('text'); el.textContent = text; return el;}},
  window: {location: {reload() { reloadCount++; }}}, crypto: webcrypto, TextEncoder, AbortSignal, console,
  fetch: async (url, options) => {
    fetches.push({url, options});
    fetchCount++;
    return {ok: fetchCount > 1, status: fetchCount > 1 ? 200 : 503, json: async () => request.snapshot};
  },
};
vm.createContext(context);
vm.runInContext(request.script, context);
const settle = async () => {
  for (let i = 0; i < 100 && root.attributes['aria-busy'] !== 'false'; i++) await new Promise(resolve => setTimeout(resolve, 5));
  assert.equal(root.attributes['aria-busy'], 'false');
};
(async () => {
  await settle();
  assert.equal(ids['chat-input'].disabled, true);
  assert.equal(ids['chat-retry'].hidden, false);
  assert.equal(ids['chat-retry'].disabled, false);
  assert.equal(ids['chat-messages'].children.length, 0);
  await ids['chat-retry'].handlers.click();
  assert.equal(ids['chat-retry'].hidden, true);
  assert.equal(ids['chat-input'].disabled, false);
  assert.ok(ids['chat-messages'].children.length > 0);
  assert.ok(ids['chat-snapshot-receipt'].textContent.includes(request.snapshot.graph_build_id));
  const article = ids['chat-messages'].children[0];
  assert.equal(article.dataset.evidenceStatus, 'awaiting_enterprise_validation');
  assert.ok(article.children.some(child => child.className === 'chat-result-boundary'));
  assert.ok(article.textContent.includes('原卡来源'));
  assert.ok(article.textContent.includes('实际命中'));
  const details = article.children.find(child => child.tag === 'details');
  assert.equal(details.children[0].textContent, '为什么推荐');
  assert.ok(details.children[0].attributes['aria-label']);
  const before = ids['chat-messages'].children;
  ids['chat-input'].value = '';
  ids['chat-input'].handlers.keydown({key: 'Enter', isComposing: true});
  assert.equal(ids['chat-messages'].children, before);
  ids['chat-input'].handlers.keydown({key: 'Enter', isComposing: false, keyCode: 229});
  assert.equal(ids['chat-messages'].children, before);
  ids['chat-input'].handlers.keydown({key: 'Enter', isComposing: false, preventDefault() {}});
  assert.equal(ids['chat-messages'].children.length, 0);
  assert.ok(ids['chat-result-status'].textContent.includes('检索词'));
  assert.equal(fetches.length, 2);
  assert.ok(fetches.every(item => item.url === root.dataset.graphUrl && !item.options.body));
  root.dataset.graphBuildId = 'p2s-sg-0000000000000000';
  await ids['chat-retry'].handlers.click();
  assert.equal(ids['chat-retry'].textContent, '刷新页面');
  assert.equal(ids['chat-input'].disabled, true);
  assert.equal(ids['chat-messages'].children.length, 0);
  await ids['chat-retry'].handlers.click();
  assert.equal(reloadCount, 1);
  assert.equal(fetchCount, 3);
  console.log('state-and-evidence-contracts-pass');
})().catch(error => {console.error(error); process.exitCode = 1;});
"""
        completed = subprocess.run(
            ["node", "-e", program],
            input=json.dumps({"script": build_playbook.build_chat_page_js(), "snapshot": make_snapshot()}, ensure_ascii=False),
            capture_output=True, text=True, timeout=20, check=False,
        )
        self.assertEqual(completed.returncode, 0, completed.stderr)
        self.assertIn("state-and-evidence-contracts-pass", completed.stdout)

    def test_repinned_schema_changes_and_null_are_rejected(self) -> None:
        snapshots = []
        for mutate in (
            lambda node: node.update({"unexpected": "value"}),
            lambda node: node.pop("algorithm_summary"),
        ):
            snapshot = deepcopy(make_snapshot())
            mutate(snapshot["nodes"][0])
            content = {key: value for key, value in snapshot.items()
                       if key not in {"content_sha256", "graph_build_id"}}
            digest = hashlib.sha256(json.dumps(content, ensure_ascii=False, sort_keys=True,
                                              separators=(",", ":")).encode()).hexdigest()
            snapshot.update(content_sha256=digest, graph_build_id="p2s-sg-" + digest[:16])
            snapshots.append(snapshot)
        actual = self.run_browser_logic(
            "const outcomes = []; for (const value of " + json.dumps(snapshots, ensure_ascii=False) +
            ") { try { await window.P2SSkillGraph.openIndex(value, value.graph_build_id); outcomes.push('accepted'); }"
            " catch (error) { outcomes.push('rejected'); } }"
            "try { await window.P2SSkillGraph.openIndex(null, snapshot.graph_build_id); }"
            " catch (error) { outcomes.push(error.message); } return outcomes;"
        )
        self.assertEqual(actual, ["rejected", "rejected", "图谱格式无效"])

    def test_chat_page_pins_static_snapshot_without_new_service_or_mem(self) -> None:
        pin = make_snapshot()["graph_build_id"]
        page = build_playbook.render_chat_page(skill_count=5, graph_build_id=pin)
        self.assertIn(f'data-graph-build-id="{pin}"', page)
        self.assertIn(f'assets/skill-graph-runtime.json?v={pin}', page)
        script_version = hashlib.sha256(build_playbook.build_chat_page_js().encode()).hexdigest()[:16]
        self.assertIn(f'assets/chat-page.js?v={script_version}', page)
        self.assertIn('for="chat-input"', page)
        self.assertIn('id="chat-result-status"', page)
        self.assertIn('aria-live="polite"', page)
        self.assertNotIn('src="assets/skill-graph-runtime.js', page)
        self.assertNotIn('经过论文验证的诊断链', page)
        script = build_playbook.build_chat_page_js()
        self.assertNotIn('/api/chat', script)
        self.assertNotIn('14242', script)
        self.assertNotIn('PLAYBOOK_DATA', script)
        self.assertNotIn('innerHTML', script)
        self.assertIn('isComposing', script)


if __name__ == "__main__":
    unittest.main()
