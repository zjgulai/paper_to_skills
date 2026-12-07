from pathlib import Path
import unittest


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEPLOY_ROOT = PROJECT_ROOT / "paper2skills-services" / "deploy"


class ReleaseGuardContractTests(unittest.TestCase):
    def test_ci_workflows_install_the_pinned_service_test_dependencies(self):
        test_requirements = (
            PROJECT_ROOT / "paper2skills-services" / "requirements-test.txt"
        ).read_text(encoding="utf-8")
        self.assertIn("-r requirements.txt", test_requirements)
        self.assertIn("httpx==0.28.1", test_requirements)
        self.assertIn("pytest==9.0.3", test_requirements)

        for name in ("build-check.yml", "deploy.yml"):
            workflow = (
                PROJECT_ROOT / ".github" / "workflows" / name
            ).read_text(encoding="utf-8")
            self.assertIn(
                "-r paper2skills-services/requirements-test.txt",
                workflow,
            )

    def test_ci_builds_static_pages_before_running_contract_tests(self):
        workflow = (
            PROJECT_ROOT / ".github" / "workflows" / "build-check.yml"
        ).read_text(encoding="utf-8")
        self.assertLess(
            workflow.index("- name: Build playbook"),
            workflow.index("- name: Run contract tests"),
        )

    def test_ci_workflow_builds_candidate_without_production_transport(self):
        workflow = (PROJECT_ROOT / ".github" / "workflows" / "deploy.yml").read_text(encoding="utf-8")
        self.assertIn("Build guarded release candidate", workflow)
        self.assertIn("build_release_candidate.py", workflow)
        for forbidden in ("ssh ", "scp ", "rsync ", "StrictHostKeyChecking=no", "101.34.52.232", "rm -rf"):
            self.assertNotIn(forbidden, workflow)

    def test_systemd_candidate_pins_visitor_only(self):
        drop_in = (DEPLOY_ROOT / "p0-6c-identity.conf").read_text(encoding="utf-8")
        self.assertIn("[Service]", drop_in)
        self.assertIn("Environment=P2S_IDENTITY_MODE=visitor_only", drop_in)
        self.assertIn("Environment=P2S_RETENTION_MUTATION_ENABLED=0", drop_in)
        self.assertNotIn("JWT_SECRET", drop_in)

    def test_service_packages_include_identity_module_without_enabling_it(self):
        for name in ("build_release_candidate.py", "build_service_activation_candidate.py"):
            builder = (DEPLOY_ROOT / name).read_text(encoding="utf-8")
            self.assertIn('"portal_identity.py"', builder)
            self.assertIn('"portal_identity_v2.py"', builder)
        drop_in = (DEPLOY_ROOT / "p0-6c-identity.conf").read_text(encoding="utf-8")
        self.assertIn("P2S_IDENTITY_MODE=visitor_only", drop_in)
        self.assertNotIn("portal_assertion_v1", drop_in)

    def test_rollback_scripts_are_guarded_and_never_restart_shared_nginx(self):
        service = (DEPLOY_ROOT / "rollback_service.sh").read_text(encoding="utf-8")
        self.assertIn("P0-6E-ROLLBACK-AUTHORIZED", service)
        self.assertIn("no-existing-capabilities.marker", service)
        self.assertIn("no-existing-portal-identity.marker", service)
        self.assertIn("no-existing-portal-identity-v2.marker", service)
        self.assertIn("sha256sum -c BACKUP_SHA256SUMS", service)
        for name in ("rollback_nginx.sh", "rollback_static.sh"):
            script = (DEPLOY_ROOT / name).read_text(encoding="utf-8")
            self.assertIn("P0-6D-ROLLBACK-AUTHORIZED", script)
        nginx = (DEPLOY_ROOT / "rollback_nginx.sh").read_text(encoding="utf-8")
        self.assertIn("nginx -t", nginx)
        self.assertIn("nginx -s reload", nginx)
        self.assertNotIn("docker restart", nginx)
        self.assertNotIn("docker compose", nginx)


if __name__ == "__main__":
    unittest.main()
