import importlib.util
import json
from pathlib import Path
import unittest


SERVICE_ROOT = Path(__file__).resolve().parents[1]
PROJECT_ROOT = SERVICE_ROOT.parent
SCRIPT = SERVICE_ROOT / "deploy" / "build_public_surface_candidate.py"
SPEC = importlib.util.spec_from_file_location("p2s_public_surface_candidate", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
SPEC.loader.exec_module(MODULE)


BASELINE = """server {
    listen 443 ssl;
    server_name skills.lute-tlz-dddd.top;
    if ($http_x_original_uri != "") { return 400; }
    include /etc/nginx/auth_gate.conf;
    root /var/www/skills;

    location = /api/capabilities {
        proxy_pass http://10.0.0.16:8765;
    }

    location / {
        try_files $uri $uri/ $uri.html =404;
    }

    location ~* /assets/playbook-data\\.(js|json)$ {
        add_header Cache-Control "no-cache";
    }
}
"""


class PublicSurfaceCandidateTests(unittest.TestCase):
    def test_candidate_is_scoped_reversible_and_idempotent(self):
        candidate, receipt = MODULE.build_candidate(BASELINE)
        self.assertTrue(receipt["managed_scope_reversible_to_exact_baseline"])
        self.assertTrue(receipt["fallback_portal_protected"])
        self.assertTrue(receipt["idempotent"])
        rebuilt, rebuilt_receipt = MODULE.build_candidate(candidate)
        self.assertEqual(rebuilt, candidate)
        self.assertEqual(rebuilt_receipt["baseline_sha256"], receipt["baseline_sha256"])

    def test_all_declared_public_routes_disable_only_auth_request(self):
        candidate, receipt = MODULE.build_candidate(BASELINE)
        for route in MODULE.PUBLIC_EXACT_ROUTES + MODULE.PUBLIC_PREFIX_ROUTES:
            self.assertIn(route, candidate)
        self.assertNotIn("proxy_pass", candidate[candidate.index(MODULE.PUBLIC_BEGIN):candidate.index(MODULE.PUBLIC_END)])
        self.assertEqual(
            candidate[candidate.index(MODULE.PUBLIC_BEGIN):candidate.index(MODULE.PUBLIC_END)].count(
                "auth_request off;"
            ),
            len(MODULE.PUBLIC_EXACT_ROUTES) + len(MODULE.PUBLIC_PREFIX_ROUTES),
        )
        self.assertTrue(receipt["playbook_data_public"])

    def test_sensitive_local_state_pages_remain_protected(self):
        candidate, receipt = MODULE.build_candidate(BASELINE)
        self.assertEqual(
            receipt["protected_exact_routes"],
            ["/agent-report.html"],
        )
        for route in MODULE.PROTECTED_EXACT_ROUTES:
            self.assertNotIn(f"location = {route}", candidate)
        fallback_start, fallback_end, _indent = MODULE._find_block_containing(
            candidate, "location / {"
        )
        self.assertNotIn("auth_request off;", candidate[fallback_start:fallback_end])

    def test_missing_security_boundary_fails_closed(self):
        mutations = (
            BASELINE.replace("server_name skills.lute-tlz-dddd.top;", ""),
            BASELINE.replace("include /etc/nginx/auth_gate.conf;", ""),
            BASELINE.replace(MODULE.CLIENT_ORIGINAL_URI_GUARD, ""),
            BASELINE.replace("location / {", "location /missing {"),
            BASELINE.replace("location ~* /assets/playbook-data", "location ~* /assets/other-data"),
        )
        for mutated in mutations:
            with self.subTest(mutated=mutated[:80]):
                with self.assertRaises(MODULE.CandidateError):
                    MODULE.build_candidate(mutated)

    def test_public_policy_covers_truth_declared_visitor_surfaces(self):
        truth = json.loads((SERVICE_ROOT / "capabilities.json").read_text(encoding="utf-8"))
        visitor_surfaces = sorted(
            name for name, item in truth["capabilities"].items()
            if "visitor" in item["allowed_roles"]
        )
        self.assertEqual(visitor_surfaces, ["agent_catalog", "public_knowledge"])
        public_routes = set(MODULE.PUBLIC_EXACT_ROUTES) | set(MODULE.PUBLIC_PREFIX_ROUTES)
        for name in visitor_surfaces:
            route = truth["capabilities"][name]["route"]
            with self.subTest(capability_id=name):
                if route == "static" or not route.endswith(".html"):
                    continue
                self.assertIn(route, public_routes)
        for route in ("/", "/chat.html", "/agents.html"):
            self.assertIn(route, MODULE.PUBLIC_EXACT_ROUTES)
        for route in ("/skills/", "/domains/", "/topics/", "/graph/", "/playbooks/"):
            self.assertIn(route, MODULE.PUBLIC_PREFIX_ROUTES)

    def test_public_static_tree_contains_no_obvious_secret_artifacts(self):
        root = PROJECT_ROOT / "playbook"
        risky_suffixes = {".db", ".sqlite", ".sqlite3", ".pem", ".key", ".p12", ".pfx"}
        risky_names = {".env", ".htpasswd", "id_rsa", "id_ed25519"}
        for route in MODULE.PUBLIC_EXACT_ROUTES:
            relative = "index.html" if route == "/" else route.lstrip("/")
            self.assertTrue((root / relative).is_file(), relative)
        for route in MODULE.PUBLIC_PREFIX_ROUTES:
            directory = root / route.strip("/")
            self.assertTrue(directory.is_dir(), route)
            for path in directory.rglob("*"):
                self.assertFalse(path.is_symlink(), path)
                if path.is_file():
                    self.assertNotIn(path.suffix.lower(), risky_suffixes, path)
                    self.assertNotIn(path.name.lower(), risky_names, path)


if __name__ == "__main__":
    unittest.main()
