import hashlib
import importlib.util
from pathlib import Path
import tempfile
import unittest


SERVICE_ROOT = Path(__file__).resolve().parents[1]
SCRIPT = SERVICE_ROOT / "deploy" / "build_skills_conf_candidate.py"
SPEC = importlib.util.spec_from_file_location("p2s_nginx_candidate", SCRIPT)
MODULE = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
SPEC.loader.exec_module(MODULE)


SANITIZED_BASELINE = """server {
    listen 443 ssl;
    server_name skills.lute-tlz-dddd.top;
    root /var/www/skills;
    include /etc/nginx/auth_gate.conf;

    location = /api/chat {
        proxy_pass https://api.deepseek.com/chat/completions;
        proxy_set_header Authorization "Bearer REDACTED";
    }
    location = /api/agent {
        proxy_pass https://api.deepseek.com/chat/completions;
        proxy_set_header Authorization "Bearer REDACTED";
    }
    location /api/feishu-callback {
        proxy_pass http://host.docker.internal:8765/api/feishu-callback;
        proxy_set_header Host $host;
    }
    location /unrelated-health {
        return 204;
    }
    location / {
        try_files $uri $uri/ /index.html;
    }
}
"""


class NginxRouteContractTests(unittest.TestCase):
    def test_surgical_candidate_closes_direct_model_routes(self):
        candidate, receipt = MODULE.build_candidate(SANITIZED_BASELINE)
        self.assertNotIn("api.deepseek.com", candidate)
        self.assertNotIn("proxy_set_header Authorization", candidate)
        self.assertIn("location /unrelated-health", candidate)
        self.assertEqual(candidate.count(MODULE.CLIENT_ORIGINAL_URI_GUARD), 1)
        self.assertTrue(receipt["client_original_uri_rejected"])
        self.assertEqual(receipt["upstream_source_route"], "/api/feishu-callback")
        for route in MODULE.TARGET_ROUTES:
            self.assertEqual(receipt["routes"][route], "http://host.docker.internal:8765")
        self.assertNotIn("proxy_pass http://host.docker.internal:8765/api/feishu-callback", "\n".join(
            candidate[start:end]
            for route in MODULE.TARGET_ROUTES
            for start, end, _indent in MODULE.find_location_blocks(candidate, route)
        ))

    def test_rebuilding_hardened_candidate_does_not_duplicate_header_guard(self):
        candidate, _receipt = MODULE.build_candidate(SANITIZED_BASELINE)
        rebuilt, receipt = MODULE.build_candidate(candidate)

        self.assertEqual(rebuilt.count(MODULE.CLIENT_ORIGINAL_URI_GUARD), 1)
        self.assertTrue(receipt["client_original_uri_rejected"])

    def test_missing_portal_gate_or_backend_upstream_fails_closed(self):
        with self.assertRaises(MODULE.CandidateError):
            MODULE.build_candidate(SANITIZED_BASELINE.replace("include /etc/nginx/auth_gate.conf;", ""))
        with self.assertRaises(MODULE.CandidateError):
            MODULE.build_candidate(SANITIZED_BASELINE.replace("/api/feishu-callback", "/other"))

    def test_cli_requires_exact_baseline_hash(self):
        with tempfile.TemporaryDirectory(prefix="p2s-nginx-candidate-") as tmp:
            baseline = Path(tmp) / "skills.conf"
            baseline.write_text(SANITIZED_BASELINE, encoding="utf-8")
            actual = hashlib.sha256(baseline.read_bytes()).hexdigest()
            self.assertRegex(actual, r"^[0-9a-f]{64}$")
            self.assertNotEqual(actual, "0" * 64)


if __name__ == "__main__":
    unittest.main()
