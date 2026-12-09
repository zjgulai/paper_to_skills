from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
import unittest


PROJECT_ROOT = Path(__file__).resolve().parents[2]
PREVIEW_SCRIPT = (
    PROJECT_ROOT
    / "paper2skills-skills"
    / "playbook-generator"
    / "scripts"
    / "preview_commercial_home.py"
)


class CommercialHomeDiagnosisContractTests(unittest.TestCase):
    def test_generated_home_uses_real_contract_and_fail_closed_copy(self):
        with tempfile.TemporaryDirectory(prefix="p2s-commercial-contract-") as temp_dir:
            subprocess.run(
                [sys.executable, str(PREVIEW_SCRIPT), "--out", temp_dir],
                cwd=PROJECT_ROOT,
                check=True,
                capture_output=True,
                text=True,
            )
            html = (Path(temp_dir) / "index.html").read_text(encoding="utf-8")

        self.assertIn("当前为示例预览：问题文本仅用于在浏览器内生成示例证据计划，不发送到服务器", html)
        self.assertIn("不连接真实接口、不生成业务根因", html)
        self.assertIn("示例流程演示：样本、时间窗、对照基线与企业来源均未提供", html)
        self.assertIn("diagnostic.html?source=homepage", html)
        self.assertNotIn("window.setTimeout(function()", html)
        self.assertNotIn("广告效率下滑，伴随自然流量质量退化", html)
        self.assertNotIn('<script async src="https://www.googletagmanager.com', html)
        self.assertIn("p2s_analytics_consent", html)

    def test_preview_publishes_privacy_and_verified_access_surface(self):
        with tempfile.TemporaryDirectory(prefix="p2s-privacy-surface-") as temp_dir:
            subprocess.run(
                [sys.executable, str(PREVIEW_SCRIPT), "--out", temp_dir],
                cwd=PROJECT_ROOT,
                check=True,
                capture_output=True,
                text=True,
            )
            privacy = (Path(temp_dir) / "privacy.html").read_text(encoding="utf-8")
            pricing = (Path(temp_dir) / "pricing.html").read_text(encoding="utf-8")

        self.assertIn("隐私与数据说明", privacy)
        self.assertIn("30 天", privacy)
        self.assertIn("/api/privacy/export", privacy)
        self.assertIn("Google Analytics", privacy)
        self.assertIn("jsDelivr", privacy)
        self.assertIn("当前没有自助付款", pricing)
        self.assertIn("/api/chat", pricing)
        self.assertNotIn("¥2,980", pricing)
        self.assertNotIn("SLA 保障", pricing)
        self.assertNotIn("已收到！", pricing)

    def test_preview_consent_layer_reserves_mobile_space_and_keeps_focus_visible(self):
        with tempfile.TemporaryDirectory(prefix="p2s-mobile-consent-") as temp_dir:
            subprocess.run(
                [sys.executable, str(PREVIEW_SCRIPT), "--out", temp_dir],
                cwd=PROJECT_ROOT,
                check=True,
                capture_output=True,
                text=True,
            )
            html = (Path(temp_dir) / "index.html").read_text(encoding="utf-8")

        self.assertIn("body.p2s-consent-visible", html)
        self.assertIn("--p2s-consent-reserve", html)
        self.assertIn("document.body.classList.add(consentBodyClass)", html)
        self.assertIn("document.body.classList.remove(consentBodyClass)", html)
        self.assertIn("ResizeObserver", html)
        self.assertIn("orientationchange", html)
        self.assertIn("document.addEventListener('focusin'", html)
        self.assertIn("banner.setAttribute('role','region')", html)
        self.assertIn("banner.setAttribute('aria-label','分析 Cookie 选择')", html)
        self.assertIn('data-consent="denied"', html)
        self.assertIn("if(value==='granted') enableAnalytics();", html)
        self.assertNotIn('<script async src="https://www.googletagmanager.com', html)

    def test_generated_consent_javascript_executes_and_cleans_up_its_lifecycle(self):
        node = shutil.which("node")
        if node is None:
            self.fail("Node.js is required to execute the generated consent contract")

        with tempfile.TemporaryDirectory(prefix="p2s-consent-behavior-") as temp_dir:
            subprocess.run(
                [sys.executable, str(PREVIEW_SCRIPT), "--out", temp_dir],
                cwd=PROJECT_ROOT,
                check=True,
                capture_output=True,
                text=True,
            )
            html = (Path(temp_dir) / "index.html").read_text(encoding="utf-8")

        inline_scripts = re.findall(r"<script(?:\s[^>]*)?>(.*?)</script>", html, re.DOTALL)
        consent_script = next(
            (script for script in inline_scripts if "p2s_analytics_consent" in script),
            None,
        )
        self.assertIsNotNone(consent_script, "generated preview must contain consent JS")

        harness = r"""
const assert = require('node:assert/strict');

class FakeEventTarget {
  constructor() { this.listeners = new Map(); }
  addEventListener(type, callback) {
    if (!this.listeners.has(type)) this.listeners.set(type, new Set());
    this.listeners.get(type).add(callback);
  }
  removeEventListener(type, callback) {
    const callbacks = this.listeners.get(type);
    if (callbacks) callbacks.delete(callback);
  }
  dispatchEvent(event) {
    event.currentTarget = this;
    const callbacks = this.listeners.get(event.type);
    if (callbacks) Array.from(callbacks).forEach(callback => callback.call(this, event));
  }
  listenerCount(type) { return this.listeners.get(type)?.size || 0; }
}

class FakeStyle {
  constructor() { this.values = new Map(); }
  setProperty(name, value) { this.values.set(name, String(value)); }
  removeProperty(name) { this.values.delete(name); }
  getPropertyValue(name) { return this.values.get(name) || ''; }
}

class FakeClassList {
  constructor(owner) { this.owner = owner; }
  add(...names) { names.forEach(name => this.owner.classes.add(name)); }
  remove(...names) { names.forEach(name => this.owner.classes.delete(name)); }
  contains(name) { return this.owner.classes.has(name); }
}

class Element extends FakeEventTarget {
  constructor(tagName, ownerDocument = null) {
    super();
    this.tagName = tagName.toUpperCase();
    this.ownerDocument = ownerDocument;
    this.attributes = new Map();
    this.children = [];
    this.parentNode = null;
    this.isConnected = false;
    this.dataset = {};
    this.style = new FakeStyle();
    this.classes = new Set();
    this.classList = new FakeClassList(this);
    this._rect = { top: 0, bottom: 0, height: 0 };
    this._id = '';
    this._innerHTML = '';
  }
  set id(value) { this._id = value; }
  get id() { return this._id; }
  set className(value) {
    this.classes = new Set(String(value).split(/\s+/).filter(Boolean));
  }
  get className() { return Array.from(this.classes).join(' '); }
  set innerHTML(value) { this._innerHTML = String(value); }
  get innerHTML() { return this._innerHTML; }
  setAttribute(name, value) { this.attributes.set(name, String(value)); }
  getAttribute(name) { return this.attributes.get(name) || null; }
  appendChild(child) {
    child.parentNode = this;
    this.children.push(child);
    if (this.ownerDocument) this.ownerDocument.connect(child);
    return child;
  }
  contains(target) {
    for (let node = target; node; node = node.parentNode) {
      if (node === this) return true;
    }
    return false;
  }
  getBoundingClientRect() { return { ...this._rect }; }
}

class FakeDocument extends FakeEventTarget {
  constructor() {
    super();
    this.nodes = new Map();
    this.body = new Element('body', this);
    this.head = new Element('head', this);
    this.body.isConnected = true;
    this.head.isConnected = true;
  }
  createElement(tagName) {
    const element = new Element(tagName, this);
    if (tagName === 'aside') {
      element._rect = { top: 700, bottom: 828, height: 128 };
    }
    return element;
  }
  connect(element) {
    element.isConnected = true;
    if (element.id) this.nodes.set(element.id, element);
    element.children.forEach(child => this.connect(child));
  }
  getElementById(id) { return this.nodes.get(id) || null; }
}

const document = new FakeDocument();
const window = new FakeEventTarget();
window.innerHeight = 844;
window.dataLayer = [];
window.visualViewport = new FakeEventTarget();
window.scrollCalls = [];
window.scrollBy = options => window.scrollCalls.push({ ...options });

const stored = new Map();
const localStorage = {
  getItem: key => stored.has(key) ? stored.get(key) : null,
  setItem: (key, value) => stored.set(key, String(value)),
};

let nextFrame = 0;
const frames = new Map();
function requestAnimationFrame(callback) {
  nextFrame += 1;
  frames.set(nextFrame, callback);
  return nextFrame;
}
function cancelAnimationFrame(id) { frames.delete(id); }
function flushAnimationFrames() {
  while (frames.size) {
    const pending = Array.from(frames.values());
    frames.clear();
    pending.forEach(callback => callback());
  }
}

class ResizeObserver {
  static instances = [];
  constructor(callback) {
    this.callback = callback;
    this.observed = null;
    this.disconnectCount = 0;
    ResizeObserver.instances.push(this);
  }
  observe(element) { this.observed = element; }
  disconnect() {
    this.observed = null;
    this.disconnectCount += 1;
  }
  trigger() { this.callback(); }
}
""" + consent_script + r"""

document.dispatchEvent({ type: 'DOMContentLoaded' });
flushAnimationFrames();

const banner = document.getElementById('p2s-consent');
assert.ok(banner, 'DOMContentLoaded creates the consent region');
assert.equal(banner.getAttribute('role'), 'region');
assert.equal(banner.getAttribute('aria-label'), '分析 Cookie 选择');
assert.equal(document.body.classList.contains('p2s-consent-visible'), true);
assert.equal(document.body.style.getPropertyValue('--p2s-consent-reserve'), '160px');
assert.equal(document.head.children.length, 0, 'GA script is absent before a grant');

const focusTarget = new Element('button', document);
focusTarget.isConnected = true;
focusTarget._rect = { top: 650, bottom: 720, height: 70 };
document.dispatchEvent({ type: 'focusin', target: focusTarget });
flushAnimationFrames();
assert.deepEqual(window.scrollCalls, [{ top: 36, left: 0, behavior: 'auto' }]);

banner._rect = { top: 680, bottom: 828, height: 148 };
window.dispatchEvent({ type: 'resize' });
flushAnimationFrames();
assert.equal(document.body.style.getPropertyValue('--p2s-consent-reserve'), '180px');

window.innerHeight = 390;
banner._rect = { top: 300, bottom: 374, height: 74 };
window.dispatchEvent({ type: 'orientationchange' });
flushAnimationFrames();
assert.equal(document.body.style.getPropertyValue('--p2s-consent-reserve'), '106px');

const observer = ResizeObserver.instances[0];
assert.equal(observer.observed, banner);
const deniedButton = {
  dataset: { consent: 'denied' },
  closest: selector => selector === 'button[data-consent]' ? deniedButton : null,
};
banner.dispatchEvent({ type: 'click', target: deniedButton });

assert.equal(localStorage.getItem('p2s_analytics_consent'), 'denied');
assert.equal(window.__p2sAnalyticsEnabled, false);
assert.equal(document.body.classList.contains('p2s-consent-visible'), false);
assert.equal(document.body.style.getPropertyValue('--p2s-consent-reserve'), '');
assert.equal(observer.observed, null);
assert.equal(observer.disconnectCount, 1);
assert.equal(window.listenerCount('resize'), 0);
assert.equal(window.listenerCount('orientationchange'), 0);
assert.equal(window.visualViewport.listenerCount('resize'), 0);
assert.equal(document.listenerCount('focusin'), 0);
assert.equal(document.head.children.length, 0, 'denial never creates a GA script');

const scrollCountAfterDenial = window.scrollCalls.length;
window.dispatchEvent({ type: 'resize' });
window.dispatchEvent({ type: 'orientationchange' });
window.visualViewport.dispatchEvent({ type: 'resize' });
document.dispatchEvent({ type: 'focusin', target: focusTarget });
flushAnimationFrames();
assert.equal(window.scrollCalls.length, scrollCountAfterDenial);
assert.equal(document.body.style.getPropertyValue('--p2s-consent-reserve'), '');

window.p2sSetAnalyticsConsent('denied');
assert.equal(observer.disconnectCount, 1, 'repeated cleanup is idempotent');
assert.equal(window.listenerCount('resize'), 0);
assert.equal(window.listenerCount('orientationchange'), 0);
assert.equal(window.visualViewport.listenerCount('resize'), 0);
assert.equal(document.listenerCount('focusin'), 0);
assert.equal(document.head.children.length, 0);

process.stdout.write(JSON.stringify({
  reserve: '160px',
  scrollTop: 36,
  resizeReserve: '180px',
  orientationReserve: '106px',
  denied: localStorage.getItem('p2s_analytics_consent'),
  listenersAfterDenied: 0,
  gaScripts: document.head.children.length,
}));
"""
        result = subprocess.run(
            [node, "-"],
            cwd=PROJECT_ROOT,
            input=harness,
            capture_output=True,
            text=True,
            check=False,
        )
        self.assertEqual(
            result.returncode,
            0,
            msg=f"generated consent JS failed:\nstdout={result.stdout}\nstderr={result.stderr}",
        )


if __name__ == "__main__":
    unittest.main()
