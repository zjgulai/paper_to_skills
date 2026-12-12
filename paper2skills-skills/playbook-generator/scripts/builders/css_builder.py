"""CSS asset builder for paper2skills Playbook — Warm Rose Editorial System."""
from __future__ import annotations

from builders.site_config import CATEGORY_RAMP, CATEGORY_RAMP_DARK


def _domain_token_lines(hexes: list[str]) -> str:
    """Render one `--domain-N` declaration per ramp entry, for sentinel substitution.

    The CSS used to hand-copy these 24 values, so reordering the ramp in Python
    silently desynced the stylesheet with no gate to catch it (ADR-2026-12-13 §2.1).
    """
    return "\n".join(f"  --domain-{i + 1}: {value};" for i, value in enumerate(hexes))


def build_css() -> str:
    return ("""
/* ═══════════════════════════════════════════════════════════════════════════
   paper2skills Playbook — Lapis × Stripe Design System (v7)
   Lapis Pigment (#586B9F) · Alabaster Paper (#F1F4FD) · Deep Ink (#151D32)
   Zero Emoji · Zero Side-Tab · Zero Nested Cards · ≥12px Legibility Floor
   Spec: /DESIGN.md  —  colour from Lapis, form from Stripe.
   ═══════════════════════════════════════════════════════════════════════════ */

/* ── Lapis pigment scale (verbatim from the palette card; never recompute) ── */
:root {
  --lapis-50:  #F1F4FD;
  --lapis-100: #E2E8F9;
  --lapis-200: #C6D2F1;
  --lapis-300: #A7B8E4;
  --lapis-400: #8A9FD3;
  --lapis-500: #6F84B9;
  --lapis-600: #586B9F;
  --lapis-700: #485987;
  --lapis-800: #35436A;
  --lapis-900: #242F4D;
  --lapis-950: #151D32;

  /* Focus ring — 2px outline, 2px gap. No fuzzy glow ring, ever. */
  --focus-ring:  var(--lapis-600);
  --focus-gap:   2px;
  --focus-w:     2px;
}

:root {
  --bg:           #F1F4FD;
  --bg-warm:      #FFFFFF;
  --panel:        #FFFFFF;
  --panel-2:      #F1F4FD;
  --panel-3:      #E2E8F9;

  --ink:          #151D32;
  --ink-2:        #242F4D;
  --ink-3:        #485987;
  --muted:        #485987;
  --muted-subtle: #6F84B9;

  --line:         #E2E8F9;
  --line-strong:  #C6D2F1;
  --line-accent:  #A7B8E4;
  /* chip 描边专用：--line/--line-strong/--line-accent 对底色对比只有 1.11–1.80:1，
     达不到 WCAG 非文本 3:1；本令牌浅色 3.05:1、暗色 3.93:1（对各自主题底色实算）。 */
  --chip-line:    #7A8CB8;

  --accent:       #586B9F;
  --accent-dark:  #485987;
  --accent-light: #E2E8F9;
  --accent-bg:    #F1F4FD;
  --accent2:      #35436A;
  --accent2-bg:   #E2E8F9;

  --green:        #2F6B4A;
  --green-bg:     #EAF5EE;
  --green-dark:   #1D4F37;
  --amber:        #8F6326;
  --amber-bg:     #FDF4EA;
  --amber-dark:   #7A400F;
  --amber-line:   rgba(148,80,22,.2);
  --scrim:        rgba(21,29,50,.45);
  --red:          #A8323E;
  --red-bg:       #FDEEEF;

  --phase-1:      #586B9F; --phase-1-bg: #F1F4FD; --phase-1-muted: #485987;
  --phase-2:      #35436A; --phase-2-bg: #E2E8F9; --phase-2-muted: #242F4D;
  --phase-3:      #2F6B4A; --phase-3-bg: #EAF5EE; --phase-3-muted: #1D4F37;

  --tag-bg:       #F1F4FD;
  --tag-ink:      #242F4D;
  --tag-topic-bg: #EAF5EE;
  --tag-topic-ink:#1D4F37;

  --nav-bg:          #FFFFFF;
  --nav-border:      #E2E8F9;
  --nav-text:        #35436A;
  --nav-text-hover:  #151D32;
  --nav-active-bg:   #F1F4FD;
  --nav-active-text: #485987;
  --nav-highlight:   #586B9F;
  --topbar-height:   56px;

  --sidebar-bg:   #FFFFFF;
  --sidebar-w:    220px;

  --sp-1: 4px; --sp-2: 8px; --sp-3: 12px; --sp-4: 16px;
  --sp-5: 20px; --sp-6: 24px; --sp-8: 32px; --sp-10: 40px;
  --sp-12: 48px; --sp-16: 64px;

  --text-xs: 12px; --text-sm: 13px; --text-base: 14px;
  --text-md: 15px; --text-lg: 17px; --text-xl: 20px;
  --text-2xl: 24px; --text-3xl: 30px; --text-4xl: 38px;
  --text-5xl: 46px;
  --lh-tight: 1.22; --lh-snug: 1.4; --lh-base: 1.65; --lh-relaxed: 1.78;

  /* Stripe: Sohne-class light sans. The serif display stack is retired. */
  --font-display: "Sohne", "Inter", "PingFang SC", "HarmonyOS Sans SC", "Noto Sans SC", -apple-system, BlinkMacSystemFont, sans-serif;
  --font: "Inter", "PingFang SC", "HarmonyOS Sans SC", "Hiragino Sans GB", "Noto Sans SC", -apple-system, BlinkMacSystemFont, sans-serif;
  --font-num: "JetBrains Mono", "SF Mono", ui-monospace, monospace;
  --mono: "JetBrains Mono", "SF Mono", ui-monospace, monospace;

  --w-display: 300;
  --w-heading: 400;
  --w-title:   500;
  --w-body:    400;
  --w-strong:  500;
  --w-label:   600;

  --r-xs:  4px;
  --r-sm:  6px;
  --r-md:  8px;
  --r-lg:  12px;
  --r-xl:  16px;
  --r-2xl: 18px;
  --r-pill: 999px;
  --r-full: 999px;

  --grad-accent:  #586B9F;
  --grad-dark:    #151D32;
  --grad-surface: #FFFFFF;
  --grad-glow:    transparent;

  /* Blue-tinted, very light. Never warm, never pure black. */
  --shadow-xs:     0 1px 2px rgba(21, 29, 50, 0.05);
  --shadow-sm:     0 2px 5px -1px rgba(21, 29, 50, 0.07), 0 1px 2px rgba(21, 29, 50, 0.04);
  --shadow-md:     0 6px 16px -4px rgba(21, 29, 50, 0.10), 0 2px 6px -1px rgba(21, 29, 50, 0.05);
  --shadow-lg:     0 14px 30px -8px rgba(21, 29, 50, 0.14), 0 4px 10px -2px rgba(21, 29, 50, 0.06);
  --shadow-xl:     0 24px 48px -12px rgba(21, 29, 50, 0.18);
  --shadow-accent: 0 6px 16px -4px rgba(88, 107, 159, 0.28);
  --shadow-inner:  inset 0 1px 2px rgba(21, 29, 50, 0.04);

  --t:        .15s cubic-bezier(0.22, 1, 0.36, 1);
  --t-card:   .18s cubic-bezier(0.22, 1, 0.36, 1);
  --t-slow:   .26s cubic-bezier(0.22, 1, 0.36, 1);
  --t-spring: .32s cubic-bezier(0.34, 1.56, 0.64, 1);

  --btn-h: 36px;

  /* Code surface */
  --code-bg:     #151D32;
  --code-bar:    #242F4D;
  --code-line:   #35436A;
  --code-ink:    #E2E8F9;
  --code-badge:  #C6D2F1;
  --code-meta:   #A7B8E4;

  /* D3 graph surfaces. JS references these custom properties instead of literal
     hexes, so a theme flip re-colours the canvas without rebuilding the plot. */
  --edge-prerequisite: #586B9F;
  --edge-combinable:   #2D7D67;
  --edge-extension:    #845C8B;
  --edge-neutral:      #C6D2F1;
  --node-center:       #586B9F;
  --node-neighbor:     #485987;
  --node-ring:         #FFFFFF;
  --node-ring-active:  #151D32;
  --label-center:      #485987;
  --label-neighbor:    #35436A;
  --graph-muted:       #485987;
  /*__P2S_DOMAIN_LIGHT__*/
}

/* ── Dark mode — Lapis 400 becomes the primary (per the palette card) ──────── */
[data-theme="dark"] {
  --focus-ring: var(--lapis-400);

  --bg:           #151D32;
  --bg-warm:      #101829;
  --panel:        #242F4D;
  --panel-2:      #2B3859;
  --panel-3:      #35436A;

  --ink:          #F1F4FD;
  --ink-2:        #C6D2F1;
  --ink-3:        #A7B8E4;
  --muted:        #A7B8E4;
  --muted-subtle: #8A9FD3;

  --line:         #35436A;
  --line-strong:  #485987;
  --line-accent:  #6F84B9;
  --chip-line:    #8496C2;

  --accent:       #8A9FD3;
  --accent-dark:  #A7B8E4;
  --accent-light: #35436A;
  --accent-bg:    #2B3859;
  --accent2:      #C6D2F1;
  --accent2-bg:   #35436A;

  --green:        #7FB082;
  --green-bg:     #1E341F;
  --green-dark:   #9CC79E;
  --amber:        #C39965;
  --amber-bg:     #3C2A11;
  --amber-dark:   #D8B385;
  --amber-line:   rgba(195,153,101,.3);
  --scrim:        rgba(6,10,20,.62);
  --red:          #D28C89;
  --red-bg:       #422423;

  --phase-1:      #8A9FD3; --phase-1-bg: #2B3859; --phase-1-muted: #A7B8E4;
  --phase-2:      #C6D2F1; --phase-2-bg: #35436A; --phase-2-muted: #A7B8E4;
  --phase-3:      #7FB082; --phase-3-bg: #1E341F; --phase-3-muted: #9CC79E;

  --tag-bg:       #2B3859;
  --tag-ink:      #C6D2F1;
  --tag-topic-bg: #1E341F;
  --tag-topic-ink:#9CC79E;

  --nav-bg:          #151D32;
  --nav-border:      #35436A;
  --nav-text:        #A7B8E4;
  --nav-text-hover:  #F1F4FD;
  --nav-active-bg:   #2B3859;
  --nav-active-text: #C6D2F1;
  --nav-highlight:   #8A9FD3;

  --sidebar-bg:   #101829;

  --grad-accent:  #8A9FD3;
  --grad-dark:    #F1F4FD;
  --grad-surface: #242F4D;

  --shadow-xs:     0 1px 2px rgba(8, 12, 22, 0.30);
  --shadow-sm:     0 2px 5px -1px rgba(8, 12, 22, 0.36), 0 1px 2px rgba(8, 12, 22, 0.24);
  --shadow-md:     0 6px 16px -4px rgba(8, 12, 22, 0.44), 0 2px 6px -1px rgba(8, 12, 22, 0.28);
  --shadow-lg:     0 14px 30px -8px rgba(8, 12, 22, 0.52), 0 4px 10px -2px rgba(8, 12, 22, 0.32);
  --shadow-xl:     0 24px 48px -12px rgba(8, 12, 22, 0.60);
  --shadow-accent: 0 6px 16px -4px rgba(138, 159, 211, 0.24);
  --shadow-inner:  inset 0 1px 2px rgba(8, 12, 22, 0.24);

  --code-bg:     #101829;
  --code-bar:    #242F4D;
  --code-line:   #35436A;
  --code-ink:    #E2E8F9;
  --code-badge:  #C6D2F1;
  --code-meta:   #A7B8E4;

  --edge-prerequisite: #8BA0D7;
  --edge-combinable:   #66B39B;
  --edge-extension:    #BB90C1;
  --edge-neutral:      #35436A;
  --node-center:       #8BA0D7;
  --node-neighbor:     #6F84B9;
  --node-ring:         #151D32;
  --node-ring-active:  #C6D2F1;
  --label-center:      #F1F4FD;
  --label-neighbor:    #C6D2F1;
  --graph-muted:       #A7B8E4;
  /*__P2S_DOMAIN_DARK__*/
}

::selection {
  background: var(--lapis-200);
  color: var(--lapis-950);
}
[data-theme="dark"] ::selection {
  background: var(--lapis-700);
  color: var(--lapis-50);
}

/* ── Focus ring: one rule for the whole site ─────────────────────────────── */
:focus-visible {
  outline: var(--focus-w) solid var(--focus-ring);
  outline-offset: var(--focus-gap);
}

@keyframes fadeIn {
  from { opacity: 0; }
  to   { opacity: 1; }
}
@keyframes spin {
  from { transform: rotate(0deg); }
  to   { transform: rotate(360deg); }
}
.anim-fade-in-up, .anim-fade-in, .anim-scale-in { animation: none; }

*, *::before, *::after { box-sizing: border-box; }
html { -webkit-text-size-adjust: 100%; scroll-behavior: smooth; }
body {
  margin: 0;
  background: var(--bg);
  color: var(--ink);
  font-family: var(--font);
  font-size: 14px;
  line-height: 1.65;
  font-weight: var(--w-body);
  -webkit-font-smoothing: antialiased;
  -moz-osx-font-smoothing: grayscale;
  letter-spacing: 0;
  caret-color: var(--accent);
  transition: background-color var(--t-slow), color var(--t-slow);
}

/* ── Stripe mandate: every figure is tabular ─────────────────────────────── */
.num, .roi-value, .roi-badge, .sc-roi, .metric-value, .metric-num,
.stat, .badge, .count, .code-meta, .sb-count,
table td, table th, .search-evidence-status, .edge-dot, .toc-num {
  font-variant-numeric: tabular-nums lining-nums;
  font-feature-settings: "tnum" 1, "lnum" 1;
}

/* ── Stripe mandate: large display type is weight 300 ───────────────────── */
h1, .content h1, .skill-main-title, .hero-title {
  font-family: var(--font-display);
  font-weight: var(--w-display);
  letter-spacing: -0.025em;
  line-height: 1.14;
}
h2, .content h2 {
  font-family: var(--font-display);
  font-weight: var(--w-heading);
  letter-spacing: -0.015em;
}
h3, .content h3 { font-weight: var(--w-title); letter-spacing: -0.005em; }

a {
  color: var(--accent);
  text-decoration: none;
  text-underline-offset: 3px;
  transition: color var(--t);
}
a:hover { color: var(--accent-dark); text-decoration: underline; }

.card:hover, .skill-card:hover, .biz-card:hover, .domain-card:hover,
.metric-card:hover, .wf-card:hover, .agent-card:hover, .ds-card:hover,
a.card:hover, a.skill-card:hover, a.biz-card:hover, a.domain-card:hover,
a.metric-card:hover, a.wf-card:hover { text-decoration: none; }
img { max-width: 100%; }
strong { font-weight: 600; }
p { margin: 0 0 12px; }
p:last-child { margin-bottom: 0; }

/* ── Unified Lapis Topbar ── */
.topbar {
  position: sticky; top: 0; z-index: 200;
  display: flex; align-items: center;
  height: var(--topbar-height);
  padding: 0 24px 0 0;
  background: color-mix(in srgb, var(--panel) 94%, transparent);
  border-bottom: 1px solid var(--line);
  backdrop-filter: blur(12px) saturate(1.2);
  -webkit-backdrop-filter: blur(12px) saturate(1.2);
}
.brand {
  display: flex; align-items: center; gap: 10px;
  text-decoration: none; color: var(--ink);
  flex-shrink: 0; padding: 0 20px;
  width: var(--sidebar-w);
  height: 100%; border-right: 1px solid var(--line);
}
.brand:hover { text-decoration: none; color: var(--ink); }
.brand-icon {
  width: 26px; height: 26px; border-radius: var(--r-sm);
  background: var(--accent); color:var(--panel);
  font-family: var(--font-display);
  font-weight: var(--w-strong); font-size: 13px;
  display: flex; align-items: center; justify-content: center;
  flex-shrink: 0;
}
.brand-name {
  font-weight: var(--w-strong); font-size: 14px; letter-spacing: -0.01em;
  color: var(--ink); line-height: 1.1;
}
.brand-tag {
  display: block; font-size: 12px; font-weight: var(--w-body);
  color: var(--muted); letter-spacing: 0.02em; margin-top: 2px;
}
.topbar-right {
  margin-left: auto; display: flex; align-items: center; gap: 12px;
}

/* Search trigger — reads as an input, behaves as a button (⌘K palette) */
.search-trigger, #global-search {
  width: min(260px, 24vw); height: 34px; padding: 0 12px 0 32px;
  border-radius: var(--r-md); border: 1px solid var(--line-strong);
  background: var(--panel); color: var(--ink); font-size: 13px;
  font-family: var(--font); text-align: left;
  display: inline-flex; align-items: center; gap: 8px;
  transition: border-color var(--t), background var(--t);
  background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='13' height='13' viewBox='0 0 24 24' fill='none' stroke='%23485987' stroke-width='2'%3E%3Ccircle cx='11' cy='11' r='8'/%3E%3Cpath d='m21 21-4.35-4.35'/%3E%3C/svg%3E");
  background-repeat: no-repeat; background-position: 11px center;
  cursor: text;
}
.search-trigger span, #global-search::placeholder {
  color: var(--muted-subtle); opacity: 1;
}
.search-trigger:hover, #global-search:hover {
  border-color: var(--accent);
}
#global-search:focus {
  outline: var(--focus-w) solid var(--focus-ring);
  outline-offset: var(--focus-gap);
  border-color: var(--accent);
}
.kbd {
  margin-left: auto; flex-shrink: 0;
  font-family: var(--font-num); font-size: 11px; line-height: 1;
  padding: 3px 5px; border-radius: var(--r-xs);
  border: 1px solid var(--line-strong);
  background: var(--panel-2); color: var(--muted);
}

/* Theme toggle */
.theme-toggle {
  width: 32px; height: 32px; flex-shrink: 0;
  display: inline-flex; align-items: center; justify-content: center;
  border-radius: var(--r-pill); border: 1px solid var(--line);
  background: transparent; color: var(--ink-2); cursor: pointer;
  transition: background var(--t), color var(--t), border-color var(--t);
}
.theme-toggle:hover { background: var(--panel-3); color: var(--ink); border-color: var(--line-strong); }
.theme-toggle svg { width: 16px; height: 16px; }
.theme-toggle .icon-sun { display: none; }
.theme-toggle .icon-moon { display: block; }
[data-theme="dark"] .theme-toggle .icon-sun { display: block; }
[data-theme="dark"] .theme-toggle .icon-moon { display: none; }


.topbar-nav {
  display: flex; align-items: center; height: 100%;
  gap: 2px; margin-left: 12px; flex-shrink: 0;
}
.topbar-nav a {
  display: inline-flex; align-items: center;
  height: 100%; padding: 0 14px;
  font-size: 13px; font-weight: 500;
  color: var(--nav-text);
  text-decoration: none;
  border-bottom: 2px solid transparent;
  transition: color var(--t), border-color var(--t);
  white-space: nowrap;
}
.topbar-nav a:hover {
  color: var(--nav-text-hover);
  text-decoration: none;
  border-bottom-color: var(--line-strong);
}
.topbar-nav a.active {
  color: var(--accent-dark);
  font-weight: 600;
  border-bottom-color: var(--accent);
}

.hamburger {
  display: none; flex-direction: column; justify-content: center;
  gap: 5px; width: 42px; height: var(--topbar-height); padding: 0 11px;
  background: none; border: none; border-right: 1px solid var(--line);
  cursor: pointer; flex-shrink: 0;
}
.hamburger span {
  display: block; height: 1.5px; background: var(--ink-2);
  border-radius: 2px; transition: transform var(--t), opacity var(--t);
}
.hamburger.open span:nth-child(1) { transform: translateY(6.5px) rotate(45deg); }
.hamburger.open span:nth-child(2) { opacity: 0; }
.hamburger.open span:nth-child(3) { transform: translateY(-6.5px) rotate(-45deg); }

/* ── App Layout & Sidebar ── */
.layout {
  display: grid;
  grid-template-columns: var(--sidebar-w) minmax(0, 1fr);
  min-height: calc(100vh - var(--topbar-height));
}
.sidebar {
  display: flex; flex-direction: column;
  background: var(--bg-warm);
  border-right: 1px solid var(--line);
  position: sticky; top: var(--topbar-height);
  height: calc(100vh - var(--topbar-height));
  overflow-y: auto; overflow-x: hidden;
}
.sidebar::-webkit-scrollbar { width: 4px; }
.sidebar::-webkit-scrollbar-track { background: transparent; }
.sidebar::-webkit-scrollbar-thumb { background: var(--line-strong); border-radius: 2px; }
.sb-top {
  flex: 1; padding: 14px 10px 10px;
  display: flex; flex-direction: column; gap: 6px;
}
.sb-section { padding-bottom: 6px; }
.sb-section + .sb-section {
  border-top: 1px solid var(--line);
  padding-top: 10px;
}
.sb-label {
  font-size: 12px; font-weight: 600;
  color: var(--muted);
  padding: 4px 10px 6px; margin: 0; user-select: none;
}
.sb-links { display: flex; flex-direction: column; gap: 2px; }
.sidebar a {
  display: flex; align-items: center; gap: 8px;
  color: var(--ink-2); text-decoration: none;
  padding: 7px 10px; border-radius: var(--r-md);
  font-size: 13px; font-weight: 500; line-height: 1.35;
  transition: background var(--t), color var(--t);
}
.sidebar a:hover {
  background: var(--panel-3); color: var(--ink); text-decoration: none;
}
.sidebar a.active, .sidebar a[aria-current="page"] {
  background: var(--accent-bg); color: var(--accent-dark); font-weight: 600;
}
.sbl-icon {
  width: 16px; height: 16px; display: inline-flex;
  align-items: center; justify-content: center;
  flex-shrink: 0; color: var(--muted);
}
.sbl-icon:empty { display: none; }
.sidebar a.active .sbl-icon, .sidebar a[aria-current="page"] .sbl-icon {
  color: var(--accent-dark);
}
.sbl-text { flex: 1; }
.sb-bottom {
  flex-shrink: 0;
  padding: 12px 10px 14px;
  border-top: 1px solid var(--line);
  background: var(--bg-warm);
  display: flex; flex-direction: column; gap: 2px;
}
.sb-upgrade-card {
  display: flex; flex-direction: column; gap: 3px;
  padding: 10px 12px;
  background: var(--panel);
  border: 1px solid var(--line-accent);
  border-radius: var(--r-md);
  margin-bottom: 6px;
  text-decoration: none;
}
.sb-upgrade-card:hover {
  background: var(--accent-bg);
  text-decoration: none;
}
.sb-upgrade-label {
  font-size: 12px; font-weight: 600; color: var(--accent);
}
.sb-upgrade-title {
  font-size: 13px; font-weight: 600; color: var(--ink); line-height: 1.35;
}
.sb-upgrade-sub {
  font-size: 12px; color: var(--muted); line-height: 1.4;
}
.sb-settings-link {
  display: flex; align-items: center; gap: 8px;
  padding: 6px 10px; border-radius: var(--r-md);
  font-size: 12.5px; color: var(--ink-2); text-decoration: none;
  transition: background var(--t), color var(--t);
}
.sb-settings-link:hover {
  background: var(--panel-3); color: var(--ink); text-decoration: none;
}
.sb-settings-icon {
  width: 15px; height: 15px; display: inline-flex;
  align-items: center; justify-content: center;
  color: var(--muted); flex-shrink: 0;
}
.sb-settings-icon svg { width: 14px; height: 14px; }

/* ── Main Content Surface ── */
.content {
  padding: 36px 48px 64px;
  max-width: 1240px;
  width: 100%;
  margin: 0 auto;
  overflow-x: hidden;
}
.mobile-nav-overlay {
  display: none; position: fixed; inset: 0;
  background: var(--scrim);
  backdrop-filter: blur(2px); -webkit-backdrop-filter: blur(2px);
  z-index: 190;
}
.mobile-nav-overlay.show { display: block; }

.content h1 {
  font-family: var(--font-display);
  font-size: clamp(26px, 2.6vw, 34px);
  font-weight: var(--w-display);
  letter-spacing: -0.025em;
  line-height: 1.16;
  margin: 0 0 12px;
  color: var(--ink);
  text-wrap: balance;
}
.content h2 {
  font-size: 20px; font-weight: 600; letter-spacing: -0.01em;
  margin: 32px 0 12px; color: var(--ink); line-height: 1.35;
}
.content h2:first-child { margin-top: 0; }
.content h3 {
  font-size: 16px; font-weight: 600; letter-spacing: -0.005em;
  margin: 22px 0 8px; color: var(--ink); line-height: 1.4;
}
.content h4 {
  font-size: 13.5px; font-weight: 600;
  margin: 16px 0 6px; color: var(--ink-2);
}
.lead, .page-lead {
  font-size: 15px; color: var(--ink-2);
  margin: 0 0 22px; line-height: 1.72;
  max-width: 68ch;
}
.muted { color: var(--muted); font-size: 13px; }
.section-eyebrow { display: none; }
.section-head { margin-bottom: 20px; }
.section-head h2 { margin: 0 0 6px; }
.section-head p { margin: 0; font-size: 13.5px; color: var(--muted); line-height: 1.65; }

/* ── Buttons ──
   Stripe rule: one solid primary per block, primary is a full capsule,
   secondary is a 12px rounded outline. Never two solid buttons side by side. */
.btn-primary {
  display: inline-flex; align-items: center; justify-content: center; gap: 6px;
  min-height: 36px;
  padding: 0 20px;
  border-radius: var(--r-pill);
  font-size: 13.5px; font-weight: var(--w-strong);
  background: var(--accent);
  color:var(--panel) !important;
  border: 1px solid var(--accent);
  text-decoration: none !important;
  white-space: nowrap;
  cursor: pointer;
  transition: background var(--t), border-color var(--t), box-shadow var(--t), transform var(--t);
}
.btn-primary:hover {
  background: var(--accent-dark);
  border-color: var(--accent-dark);
  box-shadow: var(--shadow-accent);
}
.btn-primary:active { transform: scale(0.975); }
.btn-primary:focus-visible, .btn-secondary:focus-visible {
  outline: var(--focus-w) solid var(--focus-ring);
  outline-offset: var(--focus-gap);
}
.btn-secondary {
  display: inline-flex; align-items: center; justify-content: center; gap: 6px;
  min-height: 36px;
  padding: 0 18px;
  border-radius: var(--r-lg);
  font-size: 13.5px; font-weight: var(--w-strong);
  background: var(--panel);
  color: var(--ink) !important;
  border: 1px solid var(--line-strong);
  text-decoration: none !important;
  cursor: pointer;
  transition: background var(--t), border-color var(--t);
}
.btn-secondary:hover {
  background: var(--panel-2);
  border-color: var(--accent);
}
.btn-sm { min-height: 30px; padding: 0 12px; font-size: 12.5px; }
.btn-lg { min-height: 44px; padding: 0 24px; font-size: 15px; }

/* ── Cards & De-Carded Grids ── */
.cards, .biz-grid, .ds-grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(290px, 1fr));
  gap: 16px;
  margin: 16px 0 28px;
  align-items: stretch;
}
.grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(220px, 1fr));
  gap: 12px;
  margin: 14px 0;
}
.skill-card, .biz-card, .ds-card, .metric-card, .domain-card {
  background: var(--panel);
  border: 1px solid var(--line);
  border-radius: var(--r-lg);
  padding: 20px;
  display: flex;
  flex-direction: column;
  gap: 8px;
  color: var(--ink);
  text-decoration: none;
  transition: border-color var(--t-card), box-shadow var(--t-card), transform var(--t-card);
}
/* Stripe rule: zero resting shadow, hover lifts 2px with a light blue-tinted shadow */
.skill-card:hover, .biz-card:hover, .metric-card:hover, .domain-card:hover, .ds-card:hover {
  transform: translateY(-2px);
  box-shadow: var(--shadow-md);
  border-color: var(--line-accent);
  text-decoration: none;
}
.skill-card:focus-visible, .biz-card:focus-visible, .ds-card:focus-visible,
.metric-card:focus-visible, .domain-card:focus-visible {
  outline: var(--focus-w) solid var(--focus-ring);
  outline-offset: var(--focus-gap);
}
.skill-card h3 {
  margin: 0; font-size: 15px; font-weight: var(--w-strong);
  line-height: 1.4; color: var(--ink);
}
.skill-card h3 a { color: var(--ink); text-decoration: none; }
.skill-card h3 a:hover { color: var(--accent); }
.skill-card p { margin: 0; font-size: 13px; color: var(--ink-2); line-height: 1.6; }

.sc-domain {
  font-size: 12px; font-weight: var(--w-label);
  color: var(--accent2);
  margin-bottom: 2px;
}
.sc-title {
  font-size: 15px; font-weight: var(--w-strong); line-height: 1.4;
  color: var(--ink); margin: 0;
  display: -webkit-box; -webkit-line-clamp: 2; -webkit-box-orient: vertical; overflow: hidden;
}
.sc-desc {
  font-size: 13px; color: var(--ink-2); line-height: 1.6;
  margin: 0; flex: 1;
  display: -webkit-box; -webkit-line-clamp: 2; -webkit-box-orient: vertical; overflow: hidden;
}
.sc-footer {
  display: flex; align-items: center; justify-content: space-between;
  gap: 8px; margin-top: auto; padding-top: 10px;
  border-top: 1px solid var(--line);
}
.sc-roi, .roi-badge, span.roi-badge {
  display: inline-flex; align-items: center;
  font-size: 12px; font-weight: var(--w-label);
  background: var(--green-bg); color: var(--green-dark);
  padding: 2px 8px; border-radius: var(--r-xs);
  white-space: nowrap; max-width: 180px; overflow: hidden; text-overflow: ellipsis;
}
.sc-diff, .diff-badge {
  display: inline-flex; align-items: center;
  font-size: 12px; font-weight: var(--w-strong);
  color: var(--ink-2); padding: 2px 8px;
  background: var(--panel-2); border-radius: var(--r-xs);
  white-space: nowrap;
}
.tag {
  display: inline-flex; align-items: center;
  padding: 3px 9px; background: var(--panel-2);
  border: 1px solid var(--chip-line); border-radius: var(--r-xs);
  font-size: 12px; color: var(--ink-2);
  text-decoration: none; font-weight: var(--w-strong); white-space: nowrap;
  transition: background var(--t), border-color var(--t);
}
/* hover 描边走 --accent 而不是 --line-strong：静止态已是 --chip-line（3.05/3.93:1），
   再退回 --line-strong 只有 1.23/1.41:1，等于悬停时描边消失。与 .wf-skill-chip /
   .agent-skill-chip / .bz-chip 的既有悬停约定一致，不新增颜色。 */
.tag:hover { background: var(--panel-3); border-color: var(--accent); text-decoration: none; }
.tag.topic { background: var(--green-bg); color: var(--green-dark); border-color: var(--chip-line); }
.tag-row { display: flex; flex-wrap: wrap; gap: 6px; margin: 8px 0 16px; }

/* ── Skill Detail Page (Editorial Two-Column) ── */
.breadcrumbs {
  color: var(--muted); margin-bottom: 14px; font-size: 12.5px;
}
.breadcrumbs a { color: var(--ink-2); text-decoration: none; }
.breadcrumbs a:hover { color: var(--accent); text-decoration: underline; }
.two-col {
  display: grid;
  grid-template-columns: minmax(0, 1fr) 340px;
  gap: 36px;
  margin-top: 20px;
  align-items: start;
}
.skill-main-col { min-width: 0; max-width: 74ch; }
.relation-panel {
  position: sticky;
  top: calc(var(--topbar-height) + 20px);
  align-self: start;
  background: var(--panel);
  border: 1px solid var(--line);
  border-radius: var(--r-lg);
  padding: 20px;
  display: flex;
  flex-direction: column;
  gap: 16px;
}
.relation-panel h2 { margin: 0 0 8px; font-size: 15px; font-weight: 600; color: var(--ink); }
.relation-panel h3 {
  margin: 12px 0 6px; font-size: 12px; color: var(--muted);
  font-weight: 600;
}
.relation-panel ul { padding: 0; margin: 0; list-style: none; display: flex; flex-direction: column; }
.relation-panel ul li { border-bottom: 1px solid var(--line); padding: 2px 0; }
.relation-panel ul li:last-child { border-bottom: none; }
.relation-panel ul li a {
  display: block; padding: 6px 0; font-size: 13px;
  color: var(--accent); text-decoration: none;
  white-space: nowrap; overflow: hidden; text-overflow: ellipsis;
}
.relation-panel ul li a:hover { text-decoration: underline; }
#ego-graph {
  display: block; width: 100%; height: auto; min-height: 170px;
  border-radius: var(--r-md); background: var(--bg);
  border: 1px solid var(--line); margin-bottom: 6px;
}
.ego-legend {
  font-size: 12px; color: var(--muted);
  display: flex; align-items: center; gap: 8px; flex-wrap: wrap;
}
.edge-dot { width: 12px; height: 3px; border-radius: 2px; display: inline-block; }
.edge-dot.prereq { background: var(--accent); }
.edge-dot.combo  { background: var(--green); }
.edge-dot.ext    { background: var(--amber); }

.skill-header-block {
  margin-bottom: 18px;
  padding-bottom: 18px;
  border-bottom: 1px solid var(--line);
}
.skill-domain-chip {
  display: inline-flex; align-items: center;
  padding: 3px 10px;
  background: var(--accent-bg);
  border: 1px solid var(--chip-line);
  border-radius: var(--r-xs);
  font-size: 12px; font-weight: 600;
  color: var(--accent-dark);
  margin-bottom: 10px;
}
.skill-main-title {
  font-family: var(--font-display);
  font-size: clamp(22px, 2.4vw, 30px);
  font-weight: 700; letter-spacing: -0.015em;
  line-height: 1.25; color: var(--ink);
  margin: 0 0 8px;
}
.skill-toc {
  display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 16px;
}
.skill-toc a {
  padding: 4px 11px; border-radius: var(--r-xs);
  font-size: 12.5px; font-weight: 500;
  background: var(--panel-2); color: var(--ink-2);
  border: 1px solid var(--chip-line); text-decoration: none;
}
.skill-toc a:hover { background: var(--panel-3); color: var(--ink); }

/* ── Code Blocks (Lapis Deep-Ink Surface) ── */
.code-wrap {
  position: relative; margin: 14px 0 22px;
  border-radius: var(--r-lg);
  overflow: hidden;
  border: 1px solid var(--code-line);
  background: var(--code-bg);
}
.code-header {
  display: flex; align-items: center; gap: 10px;
  padding: 10px 16px;
  background: var(--code-bar);
  border-bottom: 1px solid var(--code-line);
}
.code-lang-badge {
  display: inline-flex; align-items: center;
  padding: 2px 8px;
  background: rgba(167, 184, 228, 0.14);
  border-radius: var(--r-xs);
  font-size: 12px; font-weight: var(--w-label);
  color: var(--code-badge);
  font-family: var(--font-num);
}
.code-meta {
  font-size: 12px; color: var(--code-meta);
  font-family: var(--font-num);
  margin-left: auto;
}
.copy-btn {
  display: inline-flex; align-items: center; gap: 5px;
  padding: 4px 12px;
  background: rgba(241, 244, 253, 0.08);
  border: 1px solid rgba(241, 244, 253, 0.16);
  border-radius: var(--r-xs);
  color: var(--code-ink); font-size: 12px; font-weight: var(--w-strong);
  cursor: pointer; font-family: var(--font);
  transition: background var(--t), border-color var(--t);
}
.copy-btn:hover { background: rgba(241, 244, 253, 0.16); }
.copy-btn.copied { background: rgba(47, 107, 74, 0.35); border-color: #7FB082; color: #C6E8CC; }
pre, .code-block, .code-preview {
  background: var(--code-bg) !important;
  color: var(--code-ink);
  border: none;
  border-radius: var(--r-lg);
  padding: 18px 22px;
  margin: 0;
  overflow-x: auto;
  font-family: var(--font-num);
  font-size: 13px;
  line-height: 1.7;
  white-space: pre;
}
.code-wrap .code-preview { border-radius: 0; max-height: 440px; }
/* 代码区横滚与 440px 窗口此前无任何提示：scrollWidth 992 > clientWidth 620 而读者
   不知道下面还有内容。可见滚动条是最小且可测的提示手段，不改布局宽度。 */
.code-preview {
  scrollbar-color: rgba(241, 244, 253, 0.30) rgba(241, 244, 253, 0.10);
}
.code-preview::-webkit-scrollbar { width: 10px; height: 10px; }
.code-preview::-webkit-scrollbar-track { background: rgba(241, 244, 253, 0.10); }
.code-preview::-webkit-scrollbar-thumb { background: rgba(241, 244, 253, 0.30); border-radius: 5px; }
.code-preview::-webkit-scrollbar-thumb:hover { background: rgba(241, 244, 253, 0.45); }
code {
  background: var(--panel-2);
  border: 1px solid var(--line);
  border-radius: var(--r-xs);
  padding: 1px 6px;
  font-family: var(--font-num);
  font-size: 12.5px;
  color: var(--accent-dark);
}
pre code { background: none; border: none; padding: 0; color: inherit; }

pre.math-block {
  background: var(--panel-2) !important;
  border: 1px solid var(--line);
  color: var(--ink);
  white-space: pre-wrap;
  word-break: break-word;
  font-size: 13px;
  padding: 14px 18px;
  border-radius: var(--r-md);
}
.md-table, table {
  width: 100%; border-collapse: collapse; margin: 12px 0 20px; font-size: 13px;
}
.md-table th, .md-table td, th, td {
  border-bottom: 1px solid var(--line);
  padding: 10px 12px; text-align: left; vertical-align: top;
}
.md-table th, th {
  background: var(--bg-warm);
  font-weight: 600; font-size: 12px;
  color: var(--ink-2);
}
tr:hover td { background: var(--panel-2); }

/* ── De-Side-Tabbed Panels (ROI, Business Context, Evidence Statement) ── */
.roi-panel {
  display: grid;
  grid-template-columns: repeat(auto-fit, minmax(120px, 1fr));
  gap: 12px;
  background: var(--panel-2);
  border: 1px solid var(--line);
  border-radius: var(--r-lg);
  padding: 14px 18px;
  margin: 12px 0 18px;
}
.roi-item { display: flex; flex-direction: column; gap: 2px; }
.roi-label { font-size: 12px; color: var(--muted); font-weight: 500; }
.roi-value { font-size: 15px; font-weight: 700; color: var(--ink); font-variant-numeric: tabular-nums; }

.biz-ctx-panel {
  background: var(--panel);
  border: 1px solid var(--line);
  border-radius: var(--r-lg);
  padding: 16px 20px;
  margin: 12px 0 18px;
}
.biz-ctx-header {
  font-size: 12px; font-weight: 600;
  color: var(--accent); margin-bottom: 10px;
}
.biz-ctx-grid { display: grid; grid-template-columns: 1fr 1fr; gap: 10px 20px; }
.biz-ctx-item { display: flex; flex-direction: column; gap: 2px; }
.biz-ctx-full { grid-column: 1 / -1; }
.biz-ctx-label { font-size: 12px; font-weight: 600; color: var(--muted); }
.biz-ctx-value { font-size: 13px; color: var(--ink-2); line-height: 1.55; }
.biz-ctx-secondary { color: var(--muted); font-weight: 400; }
.biz-ctx-outcome { color: var(--green-dark); font-weight: 500; }
.biz-pain-tags { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 4px; }
.biz-pain-tag {
  font-size: 12px; padding: 2px 9px;
  background: var(--panel-2); border: 1px solid var(--line);
  border-radius: var(--r-xs); color: var(--ink-2); font-weight: 500;
}

/* ── Evidence Statement Contract (No Side-Tab, ≥12px Legibility) ── */
.claim-evidence-note {
  display: grid;
  grid-template-columns: 96px minmax(0, 1fr);
  gap: 12px;
  margin: 10px 0 20px;
  padding: 12px 16px;
  border: 1px solid var(--line-accent);
  border-radius: var(--r-md);
  background: var(--accent-bg);
  color: var(--ink-2);
  font-size: 12.5px;
  line-height: 1.65;
}
.claim-evidence-note strong { color: var(--accent-dark); font-size: 12.5px; }
.evidence-statement-group { display: grid; gap: 10px; margin: 12px 0 20px; }
.evidence-statement {
  padding: 12px 16px;
  border: 1px solid var(--line);
  border-radius: var(--r-md);
  background: var(--panel-2);
  color: var(--ink-2);
  font-size: 12.5px;
  line-height: 1.6;
}
.evidence-statement-head {
  display: flex; gap: 16px; flex-wrap: wrap; margin-bottom: 6px;
  font-size: 12px; color: var(--ink);
}
.evidence-statement-head span { display: inline-flex; gap: 6px; align-items: baseline; font-weight: 600; }
.evidence-statement-head small {
  color: var(--muted); font-size: 12px; font-weight: 500;
}
.evidence-statement-text { margin: 0; color: var(--ink-2); font-size: 13px; }
.evidence-statement-meta {
  display: grid; grid-template-columns: 1fr 1fr; gap: 8px 16px; margin: 8px 0 0;
  font-size: 12px;
}
.evidence-statement-meta div { min-width: 0; }
.evidence-statement-meta dt { color: var(--muted); font-size: 12px; font-weight: 600; }
.evidence-statement-meta dd { margin: 2px 0 0; color: var(--ink-2); overflow-wrap: anywhere; }
.evidence-statement-missing {
  margin: 8px 0 0; color: var(--accent-dark); font-size: 12px; font-weight: 600;
}
.evidence-statement-details { margin-top: 6px; }
.evidence-statement-details summary {
  color: var(--muted); font-size: 12px; font-weight: 600; cursor: pointer;
}
/* Flatten evidence inside cards so there is NO card-in-card box */
.skill-card .evidence-statement,
.agent-card .evidence-statement {
  padding: 0;
  border: none;
  border-radius: 0;
  background: transparent;
  flex: 1;
}
.skill-card .evidence-statement-head,
.skill-card .evidence-statement-details,
.skill-card .evidence-statement-missing,
.agent-card .evidence-statement-head,
.agent-card .evidence-statement-details,
.agent-card .evidence-statement-missing {
  display: none;
}
.skill-card .evidence-statement-text,
.agent-card .evidence-statement-text {
  font-size: 13px;
  line-height: 1.58;
  color: var(--ink-2);
  display: -webkit-box;
  -webkit-line-clamp: 2;
  -webkit-box-orient: vertical;
  overflow: hidden;
}
.search-evidence-status {
  display: block; margin-top: 3px; color: var(--accent-dark); font-size: 12px; font-weight: 500;
}

/* ── Command Palette (⌘K) ───────────────────────────────────────────────────
   One palette, four groups (常用入口 / 命令 / 技能 / 业务节点), full keyboard
   control. The legacy `.search-results` classes below serve graph/overview.html. */
.cmdk-backdrop {
  position: fixed; inset: 0; z-index: 400;
  background: rgba(21, 29, 50, 0.42);
  backdrop-filter: blur(3px); -webkit-backdrop-filter: blur(3px);
  opacity: 0; pointer-events: none;
  transition: opacity var(--t);
}
[data-theme="dark"] .cmdk-backdrop { background: rgba(8, 12, 22, 0.62); }
.cmdk-backdrop.open { opacity: 1; pointer-events: all; }

.cmdk {
  position: fixed; z-index: 410;
  top: 11vh; left: 50%;
  width: min(680px, calc(100vw - 32px));
  transform: translate(-50%, -8px) scale(0.985);
  opacity: 0; pointer-events: none;
  background: var(--panel);
  border: 1px solid var(--line-strong);
  border-radius: var(--r-xl);
  box-shadow: var(--shadow-xl);
  overflow: hidden;
  transition: opacity var(--t), transform var(--t-spring);
}
.cmdk.open { opacity: 1; pointer-events: all; transform: translate(-50%, 0) scale(1); }

.cmdk-input-row {
  display: flex; align-items: center; gap: 10px;
  padding: 0 16px; height: 52px;
  border-bottom: 1px solid var(--line);
}
.cmdk-input-row svg { width: 16px; height: 16px; flex-shrink: 0; color: var(--muted); }
.cmdk-input {
  flex: 1; min-width: 0; height: 100%;
  border: none; outline: none; background: transparent;
  color: var(--ink); font-family: var(--font); font-size: 15px;
}
/* The panel clips an outward ring (overflow:hidden), so the field's indicator is drawn inset on its row. */
.cmdk-input-row:focus-within {
  outline: var(--focus-w) solid var(--focus-ring);
  outline-offset: calc(var(--focus-gap) * -1);
}
.cmdk-input::placeholder { color: var(--muted-subtle); opacity: 1; }
.cmdk-clear {
  flex-shrink: 0; padding: 3px 8px; border-radius: var(--r-xs);
  border: 1px solid var(--line); background: var(--panel-2);
  color: var(--muted); font-size: 11px; font-family: var(--font-num);
  cursor: pointer; transition: background var(--t), color var(--t);
}
.cmdk-clear:hover { background: var(--panel-3); color: var(--ink); }

.cmdk-list {
  max-height: min(52vh, 440px);
  overflow-y: auto;
  padding: 6px 0;
  scrollbar-width: thin;
}
.cmdk-group-label {
  padding: 10px 18px 4px; margin: 0;
  font-size: 11px; font-weight: var(--w-label);
  letter-spacing: 0.06em; text-transform: uppercase;
  color: var(--muted-subtle);
}
.cmdk-item {
  display: grid;
  grid-template-columns: minmax(0, 1fr) auto;
  align-items: baseline; gap: 1px 12px;
  padding: 9px 18px; margin: 0 8px;
  border-radius: var(--r-md);
  text-decoration: none; color: var(--ink);
  font-size: 13.5px; line-height: 1.5;
  transition: background var(--t);
}
.cmdk-item:hover, .cmdk-item[aria-selected="true"] {
  background: var(--panel-3); text-decoration: none; color: var(--ink);
}
.cmdk-item[aria-selected="true"] { box-shadow: inset 2px 0 0 var(--accent); }
.cmdk-item-title {
  font-weight: var(--w-strong); color: var(--ink);
  min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
}
.cmdk-item-sub {
  color: var(--muted-subtle); font-size: 11.5px;
  justify-self: end; white-space: nowrap;
  font-variant-numeric: tabular-nums;
}
.cmdk-item-hit {
  grid-column: 1 / -1;
  color: var(--muted); font-size: 12px; line-height: 1.45;
  min-width: 0; overflow: hidden; text-overflow: ellipsis; white-space: nowrap;
}
.cmdk-item mark, .search-results .result mark {
  background: var(--lapis-100); color: var(--lapis-950);
  padding: 0 2px; border-radius: 3px; font-weight: inherit;
}
[data-theme="dark"] .cmdk-item mark,
[data-theme="dark"] .search-results .result mark {
  background: var(--lapis-700); color: var(--lapis-50);
}
.cmdk-hint {
  padding: 4px 18px 8px; margin: 0;
  font-size: 12px; line-height: 1.5; color: var(--muted-subtle);
}
.cmdk-empty {
  padding: 34px 18px; text-align: center;
  color: var(--muted); font-size: 13.5px; line-height: 1.6;
}
.cmdk-footer {
  display: flex; align-items: center; gap: 14px; flex-wrap: wrap;
  padding: 8px 16px;
  border-top: 1px solid var(--line);
  background: var(--panel-2);
  font-size: 11.5px; color: var(--muted);
}
.cmdk-footer .kbd { margin-left: 0; }

/* ── Legacy Search Results Overlay (only the graph page topbar binds this; every other page uses the ⌘K palette) ── */
.search-results {
  position: fixed;
  top: calc(var(--topbar-height) + 4px);
  right: 24px;
  width: min(460px, calc(100vw - 32px));
  z-index: 300;
  background: var(--panel);
  border: 1px solid var(--line-strong);
  border-radius: var(--r-lg);
  box-shadow: var(--shadow-lg);
  max-height: 460px;
  overflow-y: auto;
}
.search-results.hidden { display: none; }
.search-group-label {
  padding: 8px 16px 4px; margin: 0;
  font-size: 11px; font-weight: var(--w-label);
  letter-spacing: 0.06em; text-transform: uppercase; color: var(--muted-subtle);
  background: var(--panel-2);
}
.search-results .result {
  display: block; padding: 10px 16px;
  text-decoration: none; color: var(--ink);
  border-bottom: 1px solid var(--line);
  font-size: 13px; transition: background var(--t);
}
.search-results .result:hover { background: var(--panel-2); text-decoration: none; }
.search-results .result:last-child { border-bottom: none; }
.search-results .result strong { color: var(--accent-dark); font-weight: var(--w-strong); }

/* ── Filter Bar & Uplinks ── */
.filter-bar { display: flex; gap: 10px; align-items: center; flex-wrap: wrap; margin: 14px 0 10px; }
.hb-uplinks { display: flex; align-items: center; gap: 6px; flex-wrap: wrap; margin: 8px 0 12px; }
.hb-uplinks-label { font-size: 12px; font-weight: 600; color: var(--muted); }
.hb-uplink {
  font-size: 12px; font-weight: 500; padding: 3px 10px;
  border-radius: var(--r-xs); background: var(--panel-2);
  color: var(--ink-2); text-decoration: none; border: 1px solid var(--line);
}
.hb-uplink:hover { background: var(--panel-3); border-color: var(--line-strong); text-decoration: none; }
.filter-select {
  padding: 7px 12px; border: 1px solid var(--line-strong);
  border-radius: var(--r-md); font-size: 13px;
  background: var(--panel); color: var(--ink);
  cursor: pointer; font-family: var(--font);
}
.filter-select:focus { border-color: var(--accent); }
.filter-hint { font-size: 13px; color: var(--muted); }

/* ── Workflows & Playbooks ── */
.wf-meta { display: flex; flex-wrap: wrap; gap: 12px; align-items: center; margin: 12px 0; }
.wf-entry-question { font-size: 14px; font-weight: 600; }
.wf-outcomes, .pb-outcomes {
  background: var(--green-bg); border: 1px solid var(--line-strong);
  border-radius: var(--r-lg); padding: 14px 18px; margin: 16px 0;
}
.wf-outcomes h3, .pb-outcomes h2 {
  margin: 0 0 6px; font-size: 13.5px; color: var(--green-dark); font-weight: 600;
}
.wf-outcomes ul, .pb-outcomes ul { margin: 0; padding-left: 18px; }
.wf-outcomes li, .pb-outcomes li { font-size: 13px; margin-bottom: 4px; color: var(--green-dark); }
.wf-tree { margin-top: 20px; }
.wf-step {
  background: var(--panel); border: 1px solid var(--line);
  border-radius: var(--r-lg); padding: 18px 20px; margin-bottom: 12px;
  /* --depth 由卡片行内给出，此前无任何读者；缩进按层数走，0 层不变 */
  margin-left: calc(var(--depth, 0) * 16px);
}
.wf-step-name { font-weight: 600; font-size: 15px; margin-bottom: 6px; color: var(--ink); }
.wf-question { font-size: 13.5px; margin: 6px 0; color: var(--accent-dark); font-weight: 500; }
.wf-context { font-size: 13px; color: var(--ink-2); margin-bottom: 10px; line-height: 1.65; }
.wf-branches { display: flex; flex-direction: column; gap: 8px; margin-top: 10px; }
.wf-branch { border: 1px solid var(--line); border-radius: var(--r-md); overflow: hidden; }
.wf-branch > summary {
  padding: 10px 14px 10px 32px; cursor: pointer;
  font-size: 13px; font-weight: 500; background: var(--panel-2);
  list-style: none; position: relative;
}
.wf-branch > summary:hover { background: var(--panel-3); }
.wf-branch > summary::before {
  content: ''; position: absolute; left: 14px; top: 50%;
  width: 5px; height: 5px;
  border-right: 1.5px solid var(--ink-2); border-bottom: 1.5px solid var(--ink-2);
  transform: translateY(-65%) rotate(-45deg); transition: transform var(--t);
}
.wf-branch[open] > summary::before { transform: translateY(-35%) rotate(45deg); }
.wf-branch-skills { display: flex; flex-wrap: wrap; gap: 8px; padding: 12px; background: var(--panel); }
.wf-skill-chip {
  display: flex; flex-direction: column;
  background: var(--panel-2); border-radius: var(--r-md);
  padding: 8px 12px; text-decoration: none; color: var(--ink);
  min-width: 150px; border: 1px solid var(--chip-line);
}
.wf-skill-chip:hover { border-color: var(--accent); text-decoration: none; }
.chip-name { font-size: 12.5px; font-weight: 600; color: var(--accent-dark); }
.chip-role { font-size: 12px; color: var(--muted); margin-top: 2px; }

.pb-hero { display: flex; gap: 16px; align-items: flex-start; margin-bottom: 16px; }
.pb-icon {
  width: 42px; height: 42px; flex-shrink: 0;
  display: flex; align-items: center; justify-content: center;
  background: var(--accent-bg); color: var(--accent-dark);
  border-radius: var(--r-lg); border: 1px solid var(--line-accent);
}
.pb-icon svg { width: 20px; height: 20px; }
.biz-tag {
  display: inline-flex; font-size: 12px; font-weight: 500;
  background: var(--panel-2); color: var(--ink-2);
  padding: 2px 9px; border-radius: var(--r-xs);
  border: 1px solid var(--line);
}
.pb-roi-callout {
  display: inline-flex; align-items: center; gap: 10px;
  background: var(--accent-bg); border: 1px solid var(--line-accent);
  border-radius: var(--r-md); padding: 8px 14px;
  margin: 4px 8px 4px 0; font-size: 13px; font-weight: 500;
}
.pb-roi-val { font-weight: 700; color: var(--accent-dark); font-size: 13.5px; }
.pb-intro {
  background: var(--panel-2); border: 1px solid var(--line);
  border-radius: var(--r-md); padding: 14px 18px;
  margin: 14px 0; font-size: 14px; color: var(--ink-2); line-height: 1.7;
}
.pb-steps { margin-top: 20px; display: flex; flex-direction: column; gap: 14px; }
.pb-step {
  display: flex; gap: 16px;
  background: var(--panel); border: 1px solid var(--line);
  border-radius: var(--r-lg); padding: 20px;
}
.pb-step-num {
  padding: 4px 10px; height: 28px; border-radius: var(--r-xs);
  flex-shrink: 0; background: var(--accent-bg); color: var(--accent-dark);
  border: 1px solid var(--line-accent);
  display: inline-flex; align-items: center; justify-content: center;
  font-size: 12px; font-weight: 600; font-family: var(--font-num);
}
.pb-step-body { flex: 1; min-width: 0; }
.pb-step-title { margin: 0 0 8px; font-size: 15px; font-weight: 600; color: var(--ink); }
.pb-problem {
  font-size: 13px; color: var(--accent-dark); margin: 0 0 12px;
  font-weight: 500; padding: 8px 12px;
  background: var(--accent-bg); border-radius: var(--r-xs);
}
.pb-skills {
  display: flex; flex-direction: column; gap: 0;
  margin-bottom: 12px; border-top: 1px solid var(--line);
}
.pb-skill {
  padding: 10px 0; border-bottom: 1px solid var(--line);
  background: transparent;
}
.pb-skill-header { display: flex; align-items: center; gap: 8px; flex-wrap: wrap; }
.pb-skill-name { font-weight: 600; font-size: 13.5px; color: var(--accent-dark); text-decoration: none; }
.pb-skill-name:hover { text-decoration: underline; }
.pb-skill-badges { display: flex; gap: 6px; }
.gap-badge {
  display: inline-block; margin-left: 8px; padding: 2px 8px;
  border: 1px solid var(--line); border-radius: var(--r-xs);
  font-size: 12px; color: var(--muted); background: var(--panel-2);
}
.pb-skill-why { margin: 4px 0 0; font-size: 12.5px; color: var(--ink-2); line-height: 1.55; }
.pb-data, .pb-output {
  font-size: 12.5px; margin-top: 8px; color: var(--ink-2);
  padding: 6px 0;
}
/* ── ROI Calculator ── */
.calc-wrapper {
  margin: 32px 0 0; background: var(--panel);
  border: 1px solid var(--line); border-radius: var(--r-xl); overflow: hidden;
}
.calc-header { padding: 18px 24px; border-bottom: 1px solid var(--line); }
.calc-header h2 { margin: 0 0 4px; font-size: 18px; font-weight: 600; }
.calc-tabs { display: flex; border-bottom: 1px solid var(--line); background: var(--bg-warm); }
.calc-tab {
  flex: 1; padding: 10px 12px; border: none; background: none;
  cursor: pointer; font-size: 13px; font-weight: 500;
  font-family: var(--font); color: var(--muted);
  border-bottom: 2px solid transparent;
}
.calc-tab:hover { color: var(--ink); background: var(--panel-2); }
.calc-tab.active {
  /* --tc 由分栏行内给出（此前无读者）；active 标签落在 --panel 上，12 色板两主题均 ≥4.5:1 */
  color: var(--tc, var(--accent-dark)); border-bottom-color: var(--tc, var(--accent));
  background: var(--panel); font-weight: 600;
}
.calc-panel { display: none; grid-template-columns: 1fr 240px; }
.calc-panel.active { display: grid; }
.calc-inputs { padding: 20px 24px; display: flex; flex-direction: column; gap: 16px; }
.calc-row { display: flex; flex-direction: column; gap: 6px; }
.calc-label { font-size: 13px; font-weight: 500; color: var(--ink-2); }
.calc-input-wrap { display: flex; align-items: center; gap: 10px; }
.calc-input { flex: 1; accent-color: var(--accent); height: 4px; cursor: pointer; }
.calc-val {
  font-size: 14px; font-weight: 700; color: var(--accent-dark);
  min-width: 52px; text-align: right; font-variant-numeric: tabular-nums;
}
.calc-unit { font-size: 12px; color: var(--muted); min-width: 48px; }
.calc-result {
  background: var(--accent-bg); border-left: 1px solid var(--line-accent);
  padding: 28px 20px; display: flex; flex-direction: column;
  align-items: center; justify-content: center; text-align: center;
}
.calc-result-label { font-size: 12px; font-weight: 600; color: var(--accent-dark); margin-bottom: 6px; }
.calc-result-num {
  /* 38px 粗体属大号文本，3:1 门槛；--tc 在 --accent-bg 上最差的 --domain-12 暗色为 4.38，通过 */
  font-size: 38px; font-weight: 700; color: var(--tc, var(--accent-dark));
  line-height: 1.1; font-variant-numeric: tabular-nums;
}
.calc-result-unit { font-size: 13px; color: var(--ink-2); margin-top: 4px; font-weight: 600; }
.calc-disclaimer { font-size: 12px; color: var(--muted); margin-top: 12px; line-height: 1.55; }

/* ── Agents Marketplace ── */
.agent-hero {
  display: flex; justify-content: space-between; align-items: flex-end;
  gap: 24px; margin-bottom: 20px; padding-bottom: 18px;
  border-bottom: 1px solid var(--line); flex-wrap: wrap;
}
.agent-hero-text { flex: 1; min-width: 260px; }
.agent-hero-stats { display: flex; gap: 20px; flex-shrink: 0; }
.agent-stat {
  display: flex; flex-direction: column; align-items: flex-start;
  padding-left: 16px; border-left: 1px solid var(--line);
}
.agent-stat strong {
  font-size: 24px; font-weight: 700; color: var(--ink);
  font-variant-numeric: tabular-nums; line-height: 1.1;
}
.agent-stat span { font-size: 12px; color: var(--muted); font-weight: 500; margin-top: 2px; }

.agent-cat-filter { display: flex; gap: 6px; flex-wrap: wrap; margin: 14px 0 18px; }
.cat-pill {
  padding: 6px 14px; border-radius: var(--r-md);
  border: 1px solid var(--line-strong); background: var(--panel);
  font-size: 12.5px; font-weight: 500; font-family: var(--font);
  color: var(--ink-2); cursor: pointer; transition: all var(--t);
}
.cat-pill:hover { border-color: var(--accent); color: var(--ink); }
.cat-pill.active {
  background: var(--accent); border-color: var(--accent);
  color:var(--panel); font-weight: 600;
}

.agent-grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(320px, 1fr));
  gap: 16px; margin: 16px 0; align-items: stretch;
}
.agent-card {
  background: var(--panel);
  border: 1px solid var(--line);
  border-radius: var(--r-lg);
  padding: 20px;
  display: flex; flex-direction: column; gap: 10px;
  transition: border-color var(--t-card), box-shadow var(--t-card), transform var(--t-card);
  cursor: pointer;
}
.agent-card:hover {
  transform: translateY(-1px);
  box-shadow: var(--shadow-md);
  border-color: var(--line-accent);
}
.agent-card-top { display: flex; align-items: center; gap: 12px; }
.agent-icon-wrap {
  width: 40px; height: 40px;
  border-radius: var(--r-md);
  display: flex; align-items: center; justify-content: center;
  font-size: 14px; font-weight: 700;
  flex-shrink: 0;
  background: var(--accent-bg) !important;
  color: var(--accent-dark) !important;
  border: 1px solid var(--line-accent) !important;
}
.agent-icon-wrap svg { width: 20px; height: 20px; }
.agent-card-info { flex: 1; min-width: 0; }
.agent-name { font-size: 15px; font-weight: 600; color: var(--ink); margin: 0 0 2px; }
.agent-cat-badge {
  display: inline-block; font-size: 12px; font-weight: 500;
  padding: 1px 8px; border-radius: var(--r-xs);
  background: var(--panel-2); color: var(--muted);
}
.agent-status { display: flex; align-items: center; gap: 6px; font-size: 12px; color: var(--muted); }
.status-dot { width: 6px; height: 6px; border-radius: 50%; background: var(--muted); }
.agent-desc { font-size: 13px; color: var(--ink-2); line-height: 1.6; margin: 0; }
.agent-skills { display: flex; flex-wrap: wrap; gap: 6px; }
.agent-skill-chip {
  font-size: 12px; background: var(--panel-2); color: var(--ink-2);
  padding: 2px 8px; border-radius: var(--r-xs); font-weight: 500;
  text-decoration: none; border: 1px solid var(--chip-line);
}
.agent-skill-chip:hover { border-color: var(--accent); color: var(--accent-dark); text-decoration: none; }
.agent-invoke-btn {
  margin-top: auto; width: 100%; padding: 8px 12px;
  background: var(--panel-2); color: var(--ink);
  border: 1px solid var(--line-strong); border-radius: var(--r-md);
  font-size: 12.5px; font-weight: 600; font-family: var(--font);
  cursor: pointer; transition: background var(--t), border-color var(--t);
}
.agent-card:hover .agent-invoke-btn {
  background: var(--accent); color:var(--panel); border-color: var(--accent);
}

.agent-modal-overlay {
  position: fixed; inset: 0; z-index: 1000;
  background: var(--scrim);
  backdrop-filter: blur(2px); -webkit-backdrop-filter: blur(2px);
  display: flex; align-items: center; justify-content: center;
  padding: 20px; opacity: 0; pointer-events: none; transition: opacity var(--t);
}
.agent-modal-overlay.open { opacity: 1; pointer-events: all; }
.agent-modal {
  background: var(--panel); border-radius: var(--r-xl);
  border: 1px solid var(--line);
  width: 100%; max-width: 620px; max-height: 86vh;
  overflow-y: auto; box-shadow: var(--shadow-xl);
}
.modal-header {
  position: sticky; top: 0; z-index: 1;
  display: flex; align-items: center; gap: 12px;
  padding: 16px 22px; background: var(--panel);
  border-bottom: 1px solid var(--line);
}
.modal-icon {
  width: 40px; height: 40px; border-radius: var(--r-md);
  background: var(--accent-bg); color: var(--accent-dark);
  display: flex; align-items: center; justify-content: center;
  flex-shrink: 0; border: 1px solid var(--line-accent);
}
.modal-icon svg { width: 20px; height: 20px; }
.modal-header-info { flex: 1; }
.modal-header-info h2 { margin: 0 0 3px; font-size: 16px; font-weight: 600; }
.modal-close {
  width: 30px; height: 30px; border-radius: var(--r-md);
  background: var(--panel-2); border: 1px solid var(--line);
  cursor: pointer; display: flex; align-items: center; justify-content: center;
  font-size: 15px; color: var(--ink-2);
}
.modal-close:hover { background: var(--red-bg); color: var(--red); }
.modal-body { padding: 22px; }
.modal-section { margin-bottom: 18px; }
.modal-section h3 {
  font-size: 12px; font-weight: 600; color: var(--muted); margin: 0 0 10px;
}
.modal-input-group { display: flex; flex-direction: column; gap: 6px; }
.modal-input {
  width: 100%; padding: 8px 12px;
  border: 1px solid var(--line-strong); border-radius: var(--r-md);
  font-size: 13px; background: var(--panel-2); color: var(--ink);
  font-family: var(--font);
}
.modal-run-btn {
  width: 100%; padding: 10px; background: var(--panel-3);
  color: var(--muted); border: 1px solid var(--line);
  border-radius: var(--r-md); font-size: 13px; font-weight: 600;
  font-family: var(--font); cursor: not-allowed;
}
.modal-output {
  background: var(--panel-2); border: 1px solid var(--line);
  border-radius: var(--r-md); padding: 14px 16px; margin-top: 12px; display: none;
}
.modal-output.visible { display: block; }
.modal-footer-skills { display: flex; flex-wrap: wrap; gap: 6px; margin-top: 14px; }

/* ── Gallery Grid (Clean Editorial Directory Cards, No Pattern Noise) ── */
.gallery-grid {
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(240px, 1fr));
  gap: 16px;
  margin: 20px 0 32px;
}
.gallery-card {
  position: relative;
  display: flex;
  flex-direction: column;
  min-height: 156px;
  border-radius: var(--r-lg);
  overflow: hidden;
  text-decoration: none;
  color: var(--ink);
  background: var(--panel);
  border: 1px solid var(--line);
  transition: transform var(--t-card), box-shadow var(--t-card), border-color var(--t-card);
  cursor: pointer;
}
.gallery-card:hover {
  transform: translateY(-1px);
  box-shadow: var(--shadow-md);
  /* 行内 --card-color 此前无任何读者；用它做类目描边，暗色主题的 --domain-N 覆盖才会生效 */
  border-color: var(--card-color, var(--line-accent));
  text-decoration: none;
}
.gallery-card-bg, .gallery-card::before, .gallery-card::after {
  display: none !important;
}
.gallery-card-body {
  flex: 1;
  padding: 18px 18px 10px;
  display: flex;
  flex-direction: column;
  gap: 6px;
}
.gallery-card-num, .pb-gallery-num, .biz-entry-num {
  display: inline-flex;
  align-items: center;
  justify-content: center;
  align-self: flex-start;
  padding: 2px 8px;
  background: var(--accent-bg);
  color: var(--accent-dark);
  border-radius: var(--r-xs);
  font-size: 12px;
  font-weight: 600;
  font-family: var(--font-num);
}
.gallery-card-icon, .pb-gallery-icon, .biz-entry-icon {
  width: 24px; height: 24px;
  color: var(--accent);
  margin: 2px 0;
}
.gallery-card-icon svg, .pb-gallery-icon svg, .biz-entry-icon svg {
  width: 100%; height: 100%; display: block; stroke: currentColor;
}
/* 手册卡图标此前由行内字面量上色（#586B9F 一类），暗色主题不翻转；改走 token */
.pb-gallery-icon { color: var(--card-color, var(--accent)); }
.gallery-card-title {
  font-size: 15px;
  font-weight: 600;
  color: var(--ink);
  line-height: 1.35;
  margin-top: 2px;
}
.gallery-card-desc, .pb-gallery-tag, .biz-entry-desc {
  font-size: 12.5px;
  color: var(--muted);
  line-height: 1.5;
}
.gallery-card-footer {
  padding: 10px 18px 14px;
  border-top: 1px solid var(--line);
  display: flex;
  align-items: baseline;
  gap: 6px;
  background: var(--bg);
}
.gallery-card-count {
  font-size: 18px;
  font-weight: 700;
  color: var(--accent-dark);
  font-family: var(--font-num);
  font-variant-numeric: tabular-nums;
}
.gallery-card-unit {
  font-size: 12px;
  font-weight: 500;
  color: var(--muted);
}
.pb-gallery-prog {
  width: 100%; height: 3px;
  background: var(--line); border-radius: 2px;
  margin-left: auto; max-width: 60px; overflow: hidden;
}
/* The fill is written by JS with only a width; colour belongs here so it follows
   the card's category accent through a theme flip. */
.pb-gallery-prog > div {
  height: 2px;
  background: var(--card-color, var(--accent));
  border-radius: 2px;
}
/* Playbook index filter controls. The active state lives here, not in inline
   styles written by JS — inline hexes do not react to a theme flip. */
.pb-index-search {
  padding: 8px 14px;
  border: 1px solid var(--line);
  border-radius: var(--r-md);
  background: var(--panel-2);
  color: var(--ink);
  font-size: 14px;
  min-width: 200px;
}
.pb-index-search::placeholder { color: var(--muted); }
.pb-index-search:focus { border-color: var(--line-accent); }
.pb-tag-btn {
  padding: 5px 14px;
  border: 1px solid var(--line);
  border-radius: var(--r-pill);
  background: var(--panel-2);
  color: var(--ink-2);
  font-size: 12px;
  font-weight: 500;
  cursor: pointer;
  transition: background .15s ease, border-color .15s ease, color .15s ease;
}
.pb-tag-btn:hover { border-color: var(--line-strong); color: var(--ink); }
.pb-tag-btn.active {
  background: var(--accent);
  border-color: var(--accent);
  color: var(--panel);
  font-weight: 600;
}

/* ═══════════════════════════════════════════════════════════════════════════
   Icon font — P2S Phosphor subset (self-hosted WOFF, no CDN)
   ═══════════════════════════════════════════════════════════════════════════ */
@font-face {
  font-family: "P2S Phosphor";
  src: url(data:font/woff;base64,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) format("woff");
  font-weight: normal;
  font-style: normal;
  font-display: block;
}
.p2s-icons .ph,
.p2s-icons .ph-bold {
  font-family: "P2S Phosphor" !important;
  speak: never;
  font-style: normal;
  font-weight: normal;
  font-variant: normal;
  text-transform: none;
  line-height: 1;
  letter-spacing: 0;
  -webkit-font-smoothing: antialiased;
  -moz-osx-font-smoothing: grayscale;
}
.p2s-icons .ph::before,
.p2s-icons .ph-bold::before { display: inline-block; }
.p2s-icons .ph-arrow-right::before { content: "\\e06c"; }
.p2s-icons .ph-list::before { content: "\\e2f0"; }
.p2s-icons .ph-x::before { content: "\\e4f6"; }
.p2s-icons .ph-file-search::before { content: "\\e238"; }
.p2s-icons .ph-brackets-curly::before { content: "\\e860"; }
.p2s-icons .ph-user-check::before { content: "\\eafa"; }
.p2s-icons .ph-note-pencil::before { content: "\\e34c"; }
.p2s-icons .ph-sparkle::before { content: "\\e6a2"; }
.p2s-icons .ph-shield-check::before { content: "\\e40c"; }
.p2s-icons .ph-warning-circle::before { content: "\\e4e2"; }
.p2s-icons .ph-stack::before { content: "\\e466"; }
.p2s-icons .ph-chart-line-down::before { content: "\\e8b6"; }
.p2s-icons .ph-storefront::before { content: "\\e470"; }
.p2s-icons .ph-books::before { content: "\\e758"; }
.p2s-icons .ph-database::before { content: "\\e1de"; }
.p2s-icons .ph-path::before { content: "\\e39c"; }
.p2s-icons .ph-check-circle::before { content: "\\e184"; }
.p2s-icons .ph-clock-clockwise::before { content: "\\e19e"; }
.p2s-icons .ph-grid-four::before { content: "\\e296"; }
.p2s-icons .ph-seal-check::before { content: "\\e606"; }
.p2s-icons .ph-spinner-gap::before { content: "\\e66c"; }
.p2s-icons .ph-check::before { content: "\\e182"; }

/* ═══ Workbench Home — personal knowledge workspace ═══ */
.wb { max-width: 1120px; }

.wb-hero { padding: 4px 0 8px; }
.wb-eyebrow {
  display: flex; align-items: center; gap: 8px;
  margin: 0 0 12px; font-size: var(--text-sm); font-weight: var(--w-label);
  letter-spacing: .02em; color: var(--accent);
}
.wb-eyebrow i { font-size: 16px; }
.wb-hero h1 {
  font-family: var(--font-display); font-weight: var(--w-display);
  font-size: var(--text-4xl); line-height: var(--lh-tight); letter-spacing: -.02em;
  color: var(--ink); margin: 0 0 14px; max-width: 22ch;
}
.wb-lead {
  color: var(--ink-2); font-size: var(--text-md); line-height: var(--lh-relaxed);
  max-width: 64ch; margin: 0;
}

.wb-search {
  display: flex; align-items: center; gap: 12px; width: 100%;
  margin: 28px 0 0; padding: 14px 18px;
  background: var(--panel); border: 1px solid var(--line-strong);
  border-radius: var(--r-lg); box-shadow: var(--shadow-sm);
  font: inherit; color: var(--muted); text-align: left; cursor: pointer;
  transition: border-color var(--t), box-shadow var(--t);
}
.wb-search:hover { border-color: var(--line-accent); box-shadow: var(--shadow-md); }
.wb-search:focus-visible {
  outline: var(--focus-w) solid var(--focus-ring);
  outline-offset: var(--focus-gap);
}
.wb-search i { font-size: 18px; color: var(--accent); flex: 0 0 auto; }
.wb-search span { flex: 1; font-size: var(--text-md); }
.wb-search .kbd { flex: 0 0 auto; }

.wb-stats {
  display: grid; grid-template-columns: repeat(6, minmax(0, 1fr));
  gap: 12px; margin: 28px 0 0;
}
@media (max-width: 1240px) and (min-width: 1001px) {
  .wb-stats { grid-template-columns: repeat(3, minmax(0, 1fr)); }
}
.wb-stat {
  padding: 16px 18px; background: var(--panel);
  border: 1px solid var(--line); border-radius: var(--r-lg);
}
.wb-stat-num {
  font-family: var(--font-num); font-size: var(--text-2xl); font-weight: var(--w-title);
  line-height: 1.1; color: var(--ink); font-variant-numeric: tabular-nums;
}
.wb-stat-label { margin-top: 4px; font-size: var(--text-xs); color: var(--muted); }

.wb-section { margin: 40px 0 0; }
.wb-section-head {
  display: flex; align-items: baseline; justify-content: space-between;
  gap: 12px; margin: 0 0 14px;
}
.wb-section-head h2 {
  margin: 0; font-size: var(--text-lg); font-weight: var(--w-title);
  letter-spacing: -.01em; color: var(--ink);
}
.wb-section-head p { margin: 0; font-size: var(--text-sm); color: var(--muted); }

.wb-grid {
  display: grid; grid-template-columns: repeat(4, minmax(0, 1fr)); gap: 12px;
}
.wb-entry {
  display: block; padding: 18px; background: var(--panel);
  border: 1px solid var(--line); border-radius: var(--r-lg);
  color: var(--ink); text-decoration: none !important;
  transition: border-color var(--t-card), box-shadow var(--t-card), transform var(--t-card);
}
.wb-entry:hover {
  border-color: var(--line-accent); box-shadow: var(--shadow-md);
  transform: translateY(-1px);
}
.wb-entry:focus-visible {
  outline: var(--focus-w) solid var(--focus-ring);
  outline-offset: var(--focus-gap);
}
.wb-entry-icon {
  display: flex; align-items: center; justify-content: center;
  width: 34px; height: 34px; margin-bottom: 12px;
  border-radius: var(--r-md); background: var(--accent-bg);
  color: var(--accent); font-size: 17px;
}
.wb-entry-title { font-size: var(--text-md); font-weight: var(--w-strong); color: var(--ink); }
.wb-entry-desc {
  margin-top: 4px; font-size: var(--text-sm); color: var(--muted);
  line-height: var(--lh-snug);
}
.wb-entry-count {
  margin-top: 10px; font-family: var(--font-num); font-size: var(--text-xs);
  color: var(--ink-3); font-variant-numeric: tabular-nums;
}

.wb-domains {
  display: grid; grid-template-columns: repeat(auto-fill, minmax(200px, 1fr));
  gap: 8px;
}
.wb-domain {
  display: flex; align-items: center; gap: 10px; padding: 10px 12px;
  background: var(--panel); border: 1px solid var(--line);
  border-radius: var(--r-md); color: var(--ink-2); font-size: var(--text-sm);
  text-decoration: none !important;
  transition: border-color var(--t), background var(--t);
}
.wb-domain:hover { border-color: var(--line-accent); background: var(--accent-bg); }
.wb-domain:focus-visible {
  outline: var(--focus-w) solid var(--focus-ring);
  outline-offset: var(--focus-gap);
}
.wb-domain-dot {
  flex: 0 0 auto; width: 8px; height: 8px; border-radius: var(--r-pill);
  background: var(--domain-color, var(--accent));
}
.wb-domain-name {
  flex: 1; min-width: 0; white-space: nowrap;
  overflow: hidden; text-overflow: ellipsis;
}
.wb-domain-count {
  font-family: var(--font-num); font-size: var(--text-xs);
  color: var(--muted); font-variant-numeric: tabular-nums;
}

.wb-foot {
  margin: 40px 0 0; padding: 16px 18px;
  background: var(--panel-2); border: 1px dashed var(--line-strong);
  border-radius: var(--r-lg); font-size: var(--text-sm);
  color: var(--muted); line-height: var(--lh-relaxed);
}
.wb-foot code {
  font-family: var(--font-num); font-size: var(--text-xs);
  color: var(--ink-3);
}

@media (max-width: 1000px) {
  .wb-grid { grid-template-columns: repeat(2, minmax(0, 1fr)); }
  .wb-stats { grid-template-columns: repeat(2, minmax(0, 1fr)); }
}
@media (max-width: 560px) {
  .wb-grid { grid-template-columns: 1fr; }
  .wb-hero h1 { font-size: var(--text-3xl); }
}

/* ── Business Axis Projection (/business/, /roles/, /value-stream/) ── */
.bz-stats {
  display: grid; grid-template-columns: repeat(auto-fit, minmax(140px, 1fr));
  gap: 1px; background: var(--line); border: 1px solid var(--line);
  border-radius: var(--r-lg); overflow: hidden; margin: 18px 0 12px;
}
.bz-stats > div {
  background: var(--panel); padding: 14px 16px;
  display: flex; flex-direction: column; gap: 4px;
}
.bz-stats b {
  font-size: 22px; font-weight: 700; color: var(--ink);
  font-variant-numeric: tabular-nums;
}
.bz-stats span { font-size: 12px; color: var(--muted); }
.bz-note-strip {
  background: var(--panel-2); border: 1px solid var(--line);
  padding: 12px 16px; font-size: 13px; color: var(--ink-2);
  border-radius: var(--r-md); margin: 12px 0 24px;
}
.bz-domain-group { margin: 32px 0 0; }
.bz-domain-group h2 {
  display: flex; align-items: baseline; gap: 10px;
  font-size: 17px; font-weight: 600; margin: 0 0 6px;
  padding-bottom: 8px; border-bottom: 1px solid var(--line);
}
.bz-domain-count { font-size: 12.5px; font-weight: 500; color: var(--muted); margin-left: auto; }
.bz-grid {
  display: grid; grid-template-columns: repeat(auto-fill, minmax(270px, 1fr));
  gap: 14px; margin-top: 14px;
}
.bz-node-card {
  display: flex; flex-direction: column; gap: 6px;
  padding: 16px 18px; background: var(--panel);
  border: 1px solid var(--line); border-radius: var(--r-lg);
  text-decoration: none; color: inherit;
  transition: border-color var(--t-card), box-shadow var(--t-card), transform var(--t-card);
}
.bz-node-card:hover {
  transform: translateY(-1px); border-color: var(--line-accent);
  box-shadow: var(--shadow-md); text-decoration: none;
}
.bz-node-id { font-family: var(--font-num); font-size: 12px; color: var(--accent-dark); font-weight: 600; }
.bz-node-name { font-size: 15px; font-weight: 600; color: var(--ink); }
.bz-node-nums { font-size: 12.5px; color: var(--ink-2); }
.bz-node-nums b { font-size: 14px; color: var(--ink); }
.bz-node-q { font-size: 12.5px; color: var(--muted); line-height: 1.55; }
.bz-role { font-size: 12px; color: var(--ink-2); }
.bz-role-gap { color: var(--accent-dark); }
.bz-state {
  display: inline-block; font-size: 12px; padding: 2px 8px;
  border-radius: var(--r-xs); border: 1px solid var(--line); align-self: flex-start;
}
.bz-state-gap { color: var(--accent-dark); border-color: var(--line-accent); background: var(--accent-bg); }
.bz-state-scope { color: var(--muted); border-style: dashed; }
.bz-state-thin { color: var(--ink-2); background: var(--panel-2); }
.bz-lane-block { margin-top: 36px; }
.bz-lane-block h2 { display: flex; align-items: baseline; gap: 10px; font-size: 16px; font-weight: 600; margin: 0 0 6px; }
.bz-chips { display: flex; flex-wrap: wrap; gap: 8px; margin-top: 10px; }
.bz-chip {
  display: inline-flex; align-items: center; gap: 6px;
  font-size: 12.5px; padding: 4px 10px;
  border: 1px solid var(--line); border-radius: var(--r-xs);
  background: var(--panel); color: var(--ink-2); text-decoration: none;
}
.bz-chip:hover { border-color: var(--accent); color: var(--ink); text-decoration: none; }
.bz-chip-missing { border-style: dashed; color: var(--muted); }
.bz-chip-unadj { border-color: var(--line-accent); color: var(--accent-dark); }
.bz-mini { font-style: normal; font-size: 12px; color: var(--muted); margin-left: 4px; }
.bz-kv {
  display: grid; grid-template-columns: 130px 1fr; gap: 12px;
  padding: 10px 0; border-bottom: 1px solid var(--line); font-size: 13.5px;
}
.bz-kv-k { color: var(--muted); font-size: 12.5px; font-weight: 500; }
.bz-kv-v { color: var(--ink); }
.bz-kv-v i { display: block; font-style: normal; font-size: 12.5px; color: var(--muted); margin-top: 2px; }
.bz-warn { color: var(--accent-dark); }
.bz-flow { margin: 16px 0 8px; display: flex; flex-direction: column; gap: 8px; }
.bz-flow-row { display: flex; flex-wrap: wrap; gap: 8px; align-items: center; }
.bz-flow-k { font-size: 12.5px; color: var(--muted); }
.bz-vs {
  font-size: 12px; padding: 3px 9px;
  border: 1px solid var(--line); border-radius: var(--r-xs); background: var(--panel-2);
}
.bz-count { font-size: 13.5px; color: var(--ink-2); margin: 8px 0 14px; }
.bz-node-id-lg { font-family: var(--font-num); color: var(--accent-dark); font-size: 16px; margin-right: 8px; }
.bz-axis-strip {
  border: 1px solid var(--line);
  border-radius: var(--r-md); background: var(--panel-2);
  padding: 12px 16px; margin: 12px 0;
  display: flex; flex-direction: column; gap: 8px;
}
.bz-axis-k { font-size: 12px; font-weight: 600; color: var(--muted); }
.bz-axis-chips { display: flex; flex-wrap: wrap; gap: 6px; }
.bz-axis-chip {
  font-size: 12px; padding: 3px 9px;
  border: 1px solid var(--line); border-radius: var(--r-xs);
  background: var(--panel); color: var(--ink-2); text-decoration: none;
}
.bz-axis-chip:hover { border-color: var(--accent); color: var(--ink); text-decoration: none; }
.bz-axis-primary { border-color: var(--line-accent); color: var(--accent-dark); background: var(--accent-bg); font-weight: 600; }
.bz-axis-lane { border-style: dashed; }
.bz-axis-extra { font-size: 12px; color: var(--muted); }
.bz-axis-v { font-size: 12.5px; color: var(--ink-2); }
.bz-table { width: 100%; border-collapse: collapse; margin: 12px 0 24px; font-size: 13px; background: var(--panel); border: 1px solid var(--line); border-radius: var(--r-md); overflow: hidden; }
.bz-table th, .bz-table td { padding: 10px 12px; border-bottom: 1px solid var(--line); text-align: left; }
.bz-table th { background: var(--bg-warm); font-size: 12px; font-weight: 600; color: var(--ink-2); }
.bz-num { text-align: right; font-variant-numeric: tabular-nums; }
.bz-inline-link { color: var(--accent-dark); font-weight: 600; }

/* ── Responsive Breakpoints ── */
@media (max-width: 1024px) {
  .layout { grid-template-columns: 200px 1fr; }
  .content { padding: 24px 28px; }
  .two-col { grid-template-columns: 1fr; }
  .relation-panel { position: static; }
}
@media (max-width: 900px) {
  .layout { grid-template-columns: 1fr; }
  .hamburger { display: inline-flex; }
  .brand { width: auto; }
  .sidebar {
    display: none; position: fixed; top: var(--topbar-height); left: 0;
    width: 240px; height: calc(100vh - var(--topbar-height)); z-index: 195;
    box-shadow: var(--shadow-lg);
  }
  .sidebar.open { display: flex; flex-direction: column; }
}
@media (max-width: 680px) {
  .content { padding: 20px 16px; }
  #global-search { display: none; }
  /* 390px 下顶栏实测溢出 12px（hamburger 42 + brand 155 + topbar-right 206 = 403）。
     触发器收成 44px 图标后实测 hamburger 42 + brand 155 + topbar-right 156 = 353，
     页面级横溢归零；标签与 ⌘K 一并隐藏，可访问名仍由按钮的 aria-label 承载。
     min-height 走视口而非 (pointer: coarse)：桌面 headless 不匹配 coarse，
     只有视口口径才能让「≥44px」这条验收在可测环境里成立。 */
  .search-trigger { width: 44px; min-height: 44px; padding: 0; background-position: center; }
  .search-trigger span, .search-trigger .kbd { display: none; }
  .calc-panel.active { grid-template-columns: 1fr; }
  .bz-kv { grid-template-columns: 1fr; gap: 4px; }
  .cmdk { top: 6vh; width: calc(100vw - 16px); }
  .cmdk-footer { gap: 8px; padding: 8px 12px; }
}

/* ── Motion & Accessibility Guards ─────────────────────────────────────────
   Nothing may animate longer than 320ms; anything decorative must be able to
   disappear entirely. Touch targets must stay ≥44×44px on coarse pointers.   */
@media (prefers-reduced-motion: reduce) {
  html { scroll-behavior: auto; }
  *, *::before, *::after {
    animation-duration: 0.001ms !important;
    animation-iteration-count: 1 !important;
    transition-duration: 0.001ms !important;
    scroll-behavior: auto !important;
  }
  .skill-card:hover, .biz-card:hover, .metric-card:hover, .domain-card:hover, .ds-card:hover {
    transform: none;
  }
  .cmdk { transform: translate(-50%, 0); }
}
@media (pointer: coarse) {
  .btn-primary, .btn-secondary, .theme-toggle, .search-trigger,
  .sb-link, .cmdk-item, .tag, .copy-btn,
  .breadcrumbs a, .skill-toc a {
    min-height: 44px; min-width: 44px;
  }
  /* min-height 对纯 inline 元素无效：面包屑链接得自己变成 flex 项才吃得到 44px。
     .skill-toc a 已是 .skill-toc 的 flex 项，无需再加 display。 */
  .breadcrumbs a { display: inline-flex; align-items: center; }
  /* .tag 多为标签行里的 span 而非控件，32px 是有意例外；.copy-btn 是按钮，不再被压回 32px */
  .tag { min-height: 32px; }
}

@media print {
  .topbar, .sidebar, .cmdk, .cmdk-backdrop, .mobile-nav-overlay { display: none !important; }
  body { background: #FFFFFF; }
  .content { padding: 0 !important; max-width: 100% !important; }
}
""".replace("  /*__P2S_DOMAIN_LIGHT__*/", _domain_token_lines(CATEGORY_RAMP))
    .replace("  /*__P2S_DOMAIN_DARK__*/", _domain_token_lines(CATEGORY_RAMP_DARK)))
