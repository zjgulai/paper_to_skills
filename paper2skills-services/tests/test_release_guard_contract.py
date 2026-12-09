from pathlib import Path
import unittest


PROJECT_ROOT = Path(__file__).resolve().parents[2]
DEPLOY_ROOT = PROJECT_ROOT / "paper2skills-services" / "deploy"


class ReleaseGuardContractTests(unittest.TestCase):
    def test_ci_workflow_installs_the_pinned_service_test_dependencies(self):
        test_requirements = (
            PROJECT_ROOT / "paper2skills-services" / "requirements-test.txt"
        ).read_text(encoding="utf-8")
        self.assertIn("-r requirements.txt", test_requirements)
        self.assertIn("httpx==0.28.1", test_requirements)
        self.assertIn("pytest==9.0.3", test_requirements)

        workflow = self._workflow("build-check.yml")
        self.assertIn(
            "-r paper2skills-services/requirements-test.txt",
            workflow,
        )

    def test_ci_builds_static_pages_before_running_contract_tests(self):
        workflow = self._workflow("build-check.yml")
        self.assertLess(
            workflow.index("- name: Build playbook"),
            workflow.index("- name: Run contract tests"),
        )

    def _workflow(self, name: str) -> str:
        return (PROJECT_ROOT / ".github" / "workflows" / name).read_text(encoding="utf-8")

    def test_retired_candidate_workflow_stays_absent(self):
        # The path-A candidate workflow retired with the tencent-lighthouse chain:
        # it packaged release artefacts for a host that is no longer a publish target.
        self.assertFalse(
            (PROJECT_ROOT / ".github" / "workflows" / "deploy.yml").exists(),
            "retired .github/workflows/deploy.yml must stay deleted",
        )

    def test_active_ci_carries_no_production_transport(self):
        workflow = self._workflow("build-check.yml")
        for forbidden in ("ssh ", "scp ", "rsync ", "StrictHostKeyChecking=no", "101.34.52.232", "81.68.192.59", "rm -rf"):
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


class WorkbenchReleaseSafetyTests(unittest.TestCase):
    """Pins the second release path (81.68.192.59 / skill.sagegogo.com).

    The site is COPY'd into the web image, so the rollback point is an image tag,
    not a directory tar like rollback_static.sh's path. These assertions keep the
    Makefile from silently losing that property again.
    """

    makefile = (PROJECT_ROOT / "Makefile").read_text(encoding="utf-8")
    script = (PROJECT_ROOT / "deploy" / "release_workbench.sh").read_text(encoding="utf-8")

    def test_deploy_requires_the_live_gate_before_doing_any_build(self):
        deploy_line = next(
            line for line in self.makefile.splitlines() if line.startswith("deploy:")
        )
        prereqs = deploy_line.split(":", 1)[1].split()
        self.assertEqual(prereqs[0], "live-gate")
        self.assertIn("check", prereqs)
        self.assertIn("P2S_LIVE_GATE", self.makefile)
        self.assertIn("DEPLOY-AUTHORIZED", self.makefile)

    def test_packaging_suppresses_appledouble_and_fails_on_leftovers(self):
        self.assertIn("COPYFILE_DISABLE=1 tar", self.makefile)
        self.assertIn("grep -c '/\\._'", self.makefile)
        self.assertIn("禁止上传", self.makefile)

    def test_uploaded_package_sha_is_compared_by_variables(self):
        self.assertIn("L=$$(shasum -a 256 $(PKG)", self.makefile)
        self.assertIn("R=$$($(SSH) \"sha256sum $(PKG)", self.makefile)
        self.assertIn('[ "$$L" = "$$R" ]', self.makefile)

    def test_rollback_point_is_established_before_the_overwrite(self):
        self.assertLess(
            self.makefile.index("$(call REMOTE,pre-tag)"),
            self.makefile.index("$(call REMOTE,extract)"),
        )
        self.assertIn('docker tag "$id" "${IMAGES[$i]}:pre-$STAMP"', self.script)
        # 只打标签不算回滚点：必须实测能从旧镜像读出 build-report
        self.assertIn("build-report.json", self.script)
        self.assertIn("拒绝部署", self.script)
        self.assertIn("deploy.pre-$STAMP", self.script)

    def test_release_uses_an_immutable_tag_and_mirrors_latest(self):
        self.assertIn("P2S_TAG=\"$REL_TAG\" docker compose", self.script)
        self.assertIn("--force-recreate", self.script)
        self.assertIn('"$img:$REL_TAG" "$img:latest"', self.script)

    def test_reverse_health_assertion_expects_404_on_this_host(self):
        # 本链路 nginx 是 `try_files $uri $uri/ =404`，与 skills.lute-tlz-dddd.top 的鉴权 302 不同
        self.assertIn("nope-does-not-exist-$(NOW).html", self.makefile)
        self.assertIn('[ "$$bad" = "404" ]', self.makefile)

    def test_remote_steps_are_streamed_rather_than_nested_in_double_quotes(self):
        self.assertIn("bash -s\" < deploy/release_workbench.sh", self.makefile)
        for i in ("pre-tag", "extract", "up", "status"):
            self.assertIn(f"$(call REMOTE,{i})", self.makefile)
        self.assertNotIn('$(SSH) "set -e;', self.makefile)
        self.assertIn("set -euo pipefail", self.script)


if __name__ == "__main__":
    unittest.main()
