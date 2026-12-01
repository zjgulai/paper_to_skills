import importlib.util
from html.parser import HTMLParser
from pathlib import Path
import sys
import unittest


PROJECT_ROOT = Path(__file__).resolve().parents[2]
GENERATOR_ROOT = PROJECT_ROOT / "paper2skills-skills" / "playbook-generator" / "scripts"
sys.path.insert(0, str(PROJECT_ROOT))
sys.path.insert(0, str(GENERATOR_ROOT))

SPEC = importlib.util.spec_from_file_location("p2s_build_capability_surface_test", GENERATOR_ROOT / "build_playbook.py")
assert SPEC and SPEC.loader
GENERATOR = importlib.util.module_from_spec(SPEC)
sys.modules[SPEC.name] = GENERATOR
SPEC.loader.exec_module(GENERATOR)


class SurfaceElements(HTMLParser):
    def __init__(self, document: str) -> None:
        super().__init__()
        self.elements: list[tuple[str, dict[str, str | None]]] = []
        self.feed(document)

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        self.elements.append((tag, dict(attrs)))


class CapabilitySurfaceContractTests(unittest.TestCase):
    def test_chat_surface_has_no_model_request_while_unavailable(self):
        html = GENERATOR.render_chat_page(skill_count=1373)
        script = GENERATOR.build_chat_page_js()

        self.assertIn("在线生成式对话尚未开放", html)
        self.assertIn("不发送到模型或私人记忆服务", html)
        self.assertIn('id="chat-input" maxlength="512" disabled', html)
        self.assertIn('id="chat-send" type="button" disabled', html)
        self.assertIn("assets/skill-graph-runtime.json", html)
        self.assertIn("未使用旧索引", script)
        self.assertNotIn("/api/chat", script)
        self.assertNotIn("model:'deepseek-chat'", script)

    def test_agent_surface_is_a_read_only_catalog(self):
        html = GENERATOR.render_agents_page({})

        self.assertFalse(GENERATOR.capability_is_actionable("agent_analysis"))
        self.assertIn("当前为只读规格目录", html)
        self.assertIn("当前静态页不上传或调用远端模型", html)
        self.assertIn("当前页面不发布演示输出，也不执行在线分析", html)
        elements = SurfaceElements(html).elements
        inputs = [attrs for tag, attrs in elements
                  if tag in {"input", "textarea", "select"}
                  and "modal-input" in (attrs.get("class") or "").split()]
        run_buttons = [attrs for tag, attrs in elements
                       if tag == "button" and "modal-run-btn" in (attrs.get("class") or "").split()]
        self.assertTrue(inputs, "The read-only input specifications must remain visible")
        self.assertTrue(run_buttons, "Unavailable analysis must retain its disabled control")
        self.assertTrue(all("disabled" in attrs for attrs in inputs + run_buttons))
        self.assertTrue(any(attrs.get("id") == "agent-capability-status"
                            and attrs.get("role") == "status" for _, attrs in elements))
        self.assertIn("assets/capability-gate.js", html)
        self.assertNotIn("/api/feishu", html)
        self.assertNotIn("立即调用", html)
        self.assertNotIn("AI 真实分析", html)
        self.assertNotIn("DEMO_DATA", html)
        self.assertNotIn("demo_output", html)
        self.assertNotIn("fetch('/api/agent'", html)
        self.assertNotIn("/api/mas/run", html)

    def test_capability_page_and_settings_use_shared_gate(self):
        capability_html = GENERATOR.render_capabilities_page()
        settings_html = GENERATOR.render_settings_page()

        self.assertIn("能力与权限说明", capability_html)
        self.assertIn("访客", capability_html)
        self.assertIn("飞书登录用户", capability_html)
        self.assertIn("企业试点用户", capability_html)
        self.assertIn("assets/capability-gate.js", capability_html)
        self.assertIn("仅企业试点可保存", settings_html)
        self.assertNotIn("/api/agent/check-limit", settings_html)

    def test_unavailable_login_surface_ships_no_login_or_identity_request(self):
        shell = GENERATOR.html_page("test", "<p>test</p>")
        diagnostic = GENERATOR.render_diagnostic_page(1373, "2026-08-13")

        self.assertFalse(GENERATOR.capability_is_actionable("feishu_login"))
        for suffix, document in (("", shell), ("-d", diagnostic)):
            with self.subTest(surface=suffix or "shell"):
                elements = SurfaceElements(document).elements
                widgets = [attrs for _, attrs in elements
                           if attrs.get("id") == f"p2s-auth-widget{suffix}"]
                self.assertEqual(len(widgets), 1)
                self.assertIn("p2s-auth-boundary", (widgets[0].get("class") or "").split())
                self.assertIn(">访客模式<", document)
                self.assertIn("Portal 身份尚未映射到产品角色", document)
                self.assertEqual(GENERATOR.render_auth_bootstrap(suffix), "")
                self.assertFalse(any(tag == "a" and attrs.get("href") == "/auth/login"
                                     for tag, attrs in elements))
                self.assertNotIn("/auth/login", document)
                self.assertNotIn("/auth/me", document)

    def test_shared_shell_does_not_ship_a_feishu_callback_request(self):
        shell = GENERATOR.html_page("test", "<p>test</p>")
        self.assertNotIn("/api/feishu-callback", shell)
        self.assertIn("window.pbShareFeishu = function() { return false; };", shell)


if __name__ == "__main__":
    unittest.main()
