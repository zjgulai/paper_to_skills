import hashlib
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest


PROJECT_ROOT = Path(__file__).resolve().parents[2]
SERVICE_ROOT = PROJECT_ROOT / "paper2skills-services"
DEPLOY_ROOT = SERVICE_ROOT / "deploy"
ARTIFACT_ROOT = PROJECT_ROOT / "artifacts" / "p0-6i-b4-production-candidates-2026-08-14"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


class B4ReleaseCandidateTests(unittest.TestCase):
    def test_portal_context_packaging_is_reproducible_and_ignores_prior_outputs(self):
        with tempfile.TemporaryDirectory(prefix="p2s-b4-package-") as state:
            root = Path(state)
            context = root / "portal"
            shutil.copytree(
                ARTIFACT_ROOT / "portal",
                context,
                ignore=shutil.ignore_patterns("packages-*", "__pycache__", "*.pyc"),
            )
            output_a = context / "packages-a"
            output_b = context / "packages-b"
            command = [
                sys.executable,
                str(DEPLOY_ROOT / "build_portal_image_candidate.py"),
                "--context",
                str(context),
                "--output",
            ]
            subprocess.check_call(command + [str(output_a)], stdout=subprocess.DEVNULL)
            subprocess.check_call(command + [str(output_b)], stdout=subprocess.DEVNULL)
            package = "p2s-portal-image-context-p0-6i-b4-20260814.tar.gz"
            self.assertEqual(sha256(output_a / package), sha256(output_b / package))
            listing = subprocess.check_output(
                ["tar", "-tzf", str(output_b / package)], text=True
            ).splitlines()
            self.assertFalse(any(name.startswith("packages-") for name in listing))

    def test_b4_runtime_and_three_rollback_units_are_explicit(self):
        requirements = (SERVICE_ROOT / "requirements.txt").read_text(encoding="utf-8")
        drop_in = (DEPLOY_ROOT / "p0-6i-b4-identity.conf").read_text(encoding="utf-8")
        self.assertIn("cryptography==50.0.0", requirements)
        self.assertIn("P2S_IDENTITY_MODE=portal_assertion_v2", drop_in)
        expected_gates = {
            "rollback_portal.sh": "P2S_PORTAL_ROLLBACK_GATE",
            "rollback_p2s.sh": "P2S_SERVICE_ROLLBACK_GATE",
            "rollback_skills.sh": "P2S_SKILLS_ROLLBACK_GATE",
        }
        for name, gate in expected_gates.items():
            script = DEPLOY_ROOT / "p0_6i_b4_stage" / name
            content = script.read_text(encoding="utf-8")
            self.assertIn(gate, content)
            subprocess.check_call(["bash", "-n", str(script)])


if __name__ == "__main__":
    unittest.main()
