import importlib.util
from pathlib import Path
import tempfile
import unittest


PROJECT_ROOT = Path(__file__).resolve().parents[2]
BUILDER_PATH = (
    PROJECT_ROOT / "paper2skills-services" / "deploy" / "build_portal_app_candidate.py"
)
SPEC = importlib.util.spec_from_file_location("portal_app_candidate_builder", BUILDER_PATH)
BUILDER = importlib.util.module_from_spec(SPEC)
assert SPEC and SPEC.loader
SPEC.loader.exec_module(BUILDER)


class PortalAppCandidateTests(unittest.TestCase):
    def setUp(self):
        self.baseline = (
            PROJECT_ROOT
            / "artifacts"
            / "p0-6i-b4-production-candidates-2026-08-14"
            / "baselines"
            / "portal_app.baseline.py"
        ).read_text(encoding="utf-8")

    def test_exact_candidate_is_compilable_and_reversible(self):
        candidate, receipt = BUILDER.build_candidate(self.baseline)
        self.assertEqual(BUILDER.strip_managed_changes(candidate), self.baseline)
        self.assertTrue(receipt["legacy_auth_route_preserved"])
        self.assertTrue(receipt["legacy_session_route_preserved"])
        self.assertTrue(receipt["portal_identity_route_added"])
        compile(candidate, "portal_app.candidate.py", "exec")

    def test_baseline_drift_or_second_application_fails_closed(self):
        with self.assertRaises(BUILDER.CandidateError):
            BUILDER.build_candidate(self.baseline.replace('self.path == "/health"', 'self.path == "/ready"'))
        candidate, _receipt = BUILDER.build_candidate(self.baseline)
        with self.assertRaises(BUILDER.CandidateError):
            BUILDER.build_candidate(candidate)


if __name__ == "__main__":
    unittest.main()
