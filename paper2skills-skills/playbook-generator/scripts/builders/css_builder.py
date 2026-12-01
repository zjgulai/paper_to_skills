"""CSS asset builder for paper2skills Playbook — Warm Rose Editorial System."""
from __future__ import annotations


def build_css() -> str:
    return """
/* ═══════════════════════════════════════════════════════════════════════════
   paper2skills Playbook — Warm Rose Editorial Design System (v6)
   Warm Terracotta Rose (#B85D6F) · Alabaster (#FAF6F5) · Rose Charcoal (#23191B)
   Zero Emoji · Zero Side-Tab · Zero Nested Cards · ≥12px Legibility Floor
   ═══════════════════════════════════════════════════════════════════════════ */

:root {
  --bg:           #FAF6F5;
  --bg-warm:      #F4ECE9;
  --panel:        #FFFFFF;
  --panel-2:      #F7EFEF;
  --panel-3:      #EFE3E2;

  --ink:          #23191B;
  --ink-2:        #4A3A3D;
  --ink-3:        #6E5A5E;
  --muted:        #6E5A5E;
  --muted-subtle: #786266;

  --line:         #E8D8D6;
  --line-strong:  #D5BDBB;
  --line-accent:  #DFB3BC;

  --accent:       #A8485B;
  --accent-dark:  #863445;
  --accent-light: #F9ECED;
  --accent-bg:    #F9ECED;
  --accent2:      #7A544B;
  --accent2-bg:   #F5ECE8;

  --green:        #266346;
  --green-bg:     #EDF6F1;
  --green-dark:   #1D4F37;
  --amber:        #945016;
  --amber-bg:     #FDF4EA;
  --amber-dark:   #7A400F;
  --red:          #A8323E;
  --red-bg:       #FDEEEF;

  --phase-1:      #A8485B; --phase-1-bg: #F9ECED; --phase-1-muted: #863445;
  --phase-2:      #7A544B; --phase-2-bg: #F5ECE8; --phase-2-muted: #5E3F38;
  --phase-3:      #266346; --phase-3-bg: #EDF6F1; --phase-3-muted: #1D4F37;

  --tag-bg:       #F4ECE9;
  --tag-ink:      #4A3A3D;
  --tag-topic-bg: #EDF6F1;
  --tag-topic-ink:#1D4F37;

  --nav-bg:          #FAF6F5;
  --nav-border:      #E8D8D6;
  --nav-text:        #5E4B4F;
  --nav-text-hover:  #23191B;
  --nav-active-bg:   #F9ECED;
  --nav-active-text: #863445;
  --nav-highlight:   #A8485B;
  --topbar-height:   56px;

  --sidebar-bg:   #FAF6F5;
  --sidebar-w:    220px;

  --sp-1: 4px; --sp-2: 8px; --sp-3: 12px; --sp-4: 16px;
  --sp-5: 20px; --sp-6: 24px; --sp-8: 32px; --sp-10: 40px;
  --sp-12: 48px; --sp-16: 64px;

  --text-xs: 12px; --text-sm: 13px; --text-base: 14px;
  --text-md: 15px; --text-lg: 17px; --text-xl: 20px;
  --text-2xl: 24px; --text-3xl: 30px; --text-4xl: 38px;
  --text-5xl: 46px;
  --lh-tight: 1.22; --lh-snug: 1.4; --lh-base: 1.65; --lh-relaxed: 1.78;

  --font-display: "Source Han Serif SC", "Noto Serif SC", "Songti SC", "Newsreader", Georgia, serif;
  --font: "PingFang SC", "HarmonyOS Sans SC", "Hiragino Sans GB", "Noto Sans SC", -apple-system, BlinkMacSystemFont, sans-serif;
  --font-num: "JetBrains Mono", "SF Mono", ui-monospace, monospace;
  --mono: "JetBrains Mono", "SF Mono", ui-monospace, monospace;

  --r-xs:  4px;
  --r-sm:  6px;
  --r-md:  6px;
  --r-lg:  10px;
  --r-xl:  12px;
  --r-2xl: 14px;
  --r-full: 6px;

  --grad-accent:  #A8485B;
  --grad-dark:    #23191B;
  --grad-surface: #FFFFFF;
  --grad-glow:    transparent;

  --shadow-xs:     0 1px 2px rgba(35, 25, 27, 0.04);
  --shadow-sm:     0 2px 6px rgba(35, 25, 27, 0.05);
  --shadow-md:     0 6px 18px -4px rgba(35, 25, 27, 0.07), 0 2px 6px -1px rgba(35, 25, 27, 0.04);
  --shadow-lg:     0 12px 28px -6px rgba(35, 25, 27, 0.09), 0 4px 10px -2px rgba(35, 25, 27, 0.04);
  --shadow-xl:     0 20px 40px -8px rgba(35, 25, 27, 0.12);
  --shadow-accent: 0 4px 12px rgba(168, 72, 91, 0.18);
  --shadow-inner:  inset 0 1px 2px rgba(35, 25, 27, 0.04);

  --t:        .15s cubic-bezier(0.22, 1, 0.36, 1);
  --t-card:   .18s cubic-bezier(0.22, 1, 0.36, 1);
  --t-slow:   .26s cubic-bezier(0.22, 1, 0.36, 1);
  --t-spring: .26s cubic-bezier(0.22, 1, 0.36, 1);
}

::selection {
  background: #F2D5DA;
  color: #23191B;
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
body {
  margin: 0;
  background: var(--bg);
  color: var(--ink);
  font-family: var(--font);
  font-size: 14px;
  line-height: 1.65;
  -webkit-font-smoothing: antialiased;
  -moz-osx-font-smoothing: grayscale;
  letter-spacing: -0.005em;
  caret-color: var(--accent);
}
a {
  color: var(--accent);
  text-decoration: none;
  text-underline-offset: 3px;
}
a:hover { text-decoration: underline; }
.card:hover, .skill-card:hover, .biz-card:hover, .domain-card:hover,
.metric-card:hover, .wf-card:hover, .agent-card:hover, .ds-card:hover,
a.card:hover, a.skill-card:hover, a.biz-card:hover, a.domain-card:hover,
a.metric-card:hover, a.wf-card:hover { text-decoration: none; }
img { max-width: 100%; }
strong { font-weight: 600; }
p { margin: 0 0 12px; }
p:last-child { margin-bottom: 0; }

/* ── Unified Warm Rose Topbar ── */
.topbar {
  position: sticky; top: 0; z-index: 200;
  display: flex; align-items: center;
  height: var(--topbar-height);
  padding: 0 24px 0 0;
  background: rgba(250, 246, 245, 0.94);
  border-bottom: 1px solid var(--line);
  backdrop-filter: blur(10px);
  -webkit-backdrop-filter: blur(10px);
}
.brand {
  display: flex; align-items: center; gap: 10px;
  text-decoration: none; color: var(--ink);
  flex-shrink: 0; padding: 0 20px;
  width: var(--sidebar-w);
  height: 100%; border-right: 1px solid var(--line);
}
.brand:hover { text-decoration: none; }
.brand-icon {
  width: 26px; height: 26px; border-radius: var(--r-sm);
  background: var(--accent); color: #FFFFFF;
  font-family: var(--font-display);
  font-weight: 700; font-size: 13px;
  display: flex; align-items: center; justify-content: center;
  flex-shrink: 0;
}
.brand-name {
  font-weight: 700; font-size: 14px; letter-spacing: -0.02em;
  color: var(--ink); line-height: 1.1;
}
.brand-tag {
  display: block; font-size: 12px; font-weight: 500;
  color: var(--muted); letter-spacing: 0.02em; margin-top: 2px;
}
.topbar-right {
  margin-left: auto; display: flex; align-items: center; gap: 12px;
}
#global-search, #global-search-diag {
  width: min(260px, 24vw); padding: 7px 12px 7px 32px;
  border-radius: var(--r-md); border: 1px solid var(--line-strong);
  background: var(--panel); color: var(--ink); font-size: 13px;
  font-family: var(--font);
  transition: border-color var(--t), box-shadow var(--t);
  background-image: url("data:image/svg+xml,%3Csvg xmlns='http://www.w3.org/2000/svg' width='13' height='13' viewBox='0 0 24 24' fill='none' stroke='%236E5A5E' stroke-width='2'%3E%3Ccircle cx='11' cy='11' r='8'/%3E%3Cpath d='m21 21-4.35-4.35'/%3E%3C/svg%3E");
  background-repeat: no-repeat; background-position: 10px center;
}
#global-search::placeholder, #global-search-diag::placeholder {
  color: var(--muted); opacity: 1;
}
#global-search:hover, #global-search-diag:hover {
  border-color: var(--accent);
}
#global-search:focus, #global-search-diag:focus {
  outline: none; border-color: var(--accent);
  box-shadow: 0 0 0 3px rgba(168, 72, 91, 0.12);
}
.topbar-cta {
  display: inline-flex; align-items: center; gap: 6px;
  padding: 7px 15px; border-radius: var(--r-md);
  background: var(--accent); color: #FFFFFF !important;
  font-size: 13px; font-weight: 600;
  text-decoration: none !important;
  transition: background var(--t); white-space: nowrap; flex-shrink: 0;
}
.topbar-cta:hover, .topbar-cta.active { background: var(--accent-dark); }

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
.topbar-stat {
  font-size: 12px; color: var(--muted);
  font-weight: 500; white-space: nowrap;
  padding: 4px 10px; border-radius: var(--r-sm);
  background: var(--panel-2);
  border: 1px solid var(--line);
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
  background: rgba(35, 25, 27, 0.45); z-index: 190;
}
.mobile-nav-overlay.show { display: block; }

.content h1 {
  font-family: var(--font-display);
  font-size: clamp(26px, 2.6vw, 34px);
  font-weight: 700;
  letter-spacing: -0.015em;
  line-height: 1.24;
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

/* ── Buttons ── */
.btn-primary {
  display: inline-flex; align-items: center; gap: 6px;
  padding: 9px 20px;
  border-radius: var(--r-md);
  font-size: 13.5px; font-weight: 600;
  background: var(--accent);
  color: #FFFFFF !important;
  border: 1px solid var(--accent);
  text-decoration: none !important;
  white-space: nowrap;
  cursor: pointer;
  transition: background var(--t), border-color var(--t);
}
.btn-primary:hover {
  background: var(--accent-dark);
  border-color: var(--accent-dark);
}
.btn-primary:focus-visible, .btn-secondary:focus-visible, .topbar-cta:focus-visible {
  outline: 2px solid var(--accent); outline-offset: 2px;
}
.btn-secondary {
  display: inline-flex; align-items: center; gap: 6px;
  padding: 9px 18px;
  border-radius: var(--r-md);
  font-size: 13.5px; font-weight: 600;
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
.btn-sm { padding: 6px 12px; font-size: 12.5px; }
.btn-lg { padding: 12px 24px; font-size: 15px; border-radius: var(--r-lg); }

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
.skill-card:hover, .biz-card:hover, .metric-card:hover, .domain-card:hover {
  transform: translateY(-1px);
  box-shadow: var(--shadow-md);
  border-color: var(--line-accent);
  text-decoration: none;
}
.skill-card h3 {
  margin: 0; font-size: 15px; font-weight: 600;
  line-height: 1.4; color: var(--ink);
}
.skill-card h3 a { color: var(--ink); text-decoration: none; }
.skill-card h3 a:hover { color: var(--accent); }
.skill-card p { margin: 0; font-size: 13px; color: var(--ink-2); line-height: 1.6; }

.sc-domain {
  font-size: 12px; font-weight: 600;
  color: var(--accent2);
  margin-bottom: 2px;
}
.sc-title {
  font-size: 15px; font-weight: 600; line-height: 1.4;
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
  font-size: 12px; font-weight: 600;
  background: var(--green-bg); color: var(--green-dark);
  padding: 2px 8px; border-radius: var(--r-xs);
  white-space: nowrap; max-width: 180px; overflow: hidden; text-overflow: ellipsis;
}
.sc-diff, .diff-badge {
  display: inline-flex; align-items: center;
  font-size: 12px; font-weight: 500;
  color: var(--ink-2); padding: 2px 8px;
  background: var(--panel-2); border-radius: var(--r-xs);
  white-space: nowrap;
}
.tag {
  display: inline-flex; align-items: center;
  padding: 3px 9px; background: var(--panel-2);
  border: 1px solid var(--line); border-radius: var(--r-xs);
  font-size: 12px; color: var(--ink-2);
  text-decoration: none; font-weight: 500; white-space: nowrap;
}
.tag:hover { background: var(--panel-3); border-color: var(--line-strong); text-decoration: none; }
.tag.topic { background: var(--green-bg); color: var(--green-dark); border-color: rgba(29, 79, 55, 0.16); }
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
  border: 1px solid var(--line-accent);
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
.skill-skill-id {
  font-size: 12.5px; color: var(--muted);
  font-family: var(--font-num);
  margin: 0;
}
.skill-toc {
  display: flex; flex-wrap: wrap; gap: 6px; margin-bottom: 16px;
}
.skill-toc a {
  padding: 4px 11px; border-radius: var(--r-xs);
  font-size: 12.5px; font-weight: 500;
  background: var(--panel-2); color: var(--ink-2);
  border: 1px solid var(--line); text-decoration: none;
}
.skill-toc a:hover { background: var(--panel-3); color: var(--ink); }

/* ── Code Blocks (Warm Plum Dark Surface) ── */
.code-wrap {
  position: relative; margin: 14px 0 22px;
  border-radius: var(--r-lg);
  overflow: hidden;
  border: 1px solid #3A2C2F;
  background: #261C1E;
}
.code-header {
  display: flex; align-items: center; gap: 10px;
  padding: 10px 16px;
  background: #312427;
  border-bottom: 1px solid #423236;
}
.code-lang-badge {
  display: inline-flex; align-items: center;
  padding: 2px 8px;
  background: rgba(242, 213, 218, 0.14);
  border-radius: var(--r-xs);
  font-size: 12px; font-weight: 600;
  color: #F5D5DC;
  font-family: var(--font-num);
}
.code-meta {
  font-size: 12px; color: #C9B2B6;
  font-family: var(--font-num);
  margin-left: auto;
}
.copy-btn {
  display: inline-flex; align-items: center; gap: 5px;
  padding: 4px 12px;
  background: rgba(255, 255, 255, 0.08);
  border: 1px solid rgba(255, 255, 255, 0.16);
  border-radius: var(--r-xs);
  color: #F2E6E8; font-size: 12px; font-weight: 500;
  cursor: pointer; font-family: var(--font);
}
.copy-btn:hover { background: rgba(255, 255, 255, 0.16); }
.copy-btn.copied { background: rgba(38, 99, 70, 0.35); border-color: #6EE7B7; color: #A7F3D0; }
pre, .code-block, .code-preview {
  background: #261C1E !important;
  color: #F2E6E8;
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

/* ── Search Results Overlay ── */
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
  font-size: 12px; font-weight: 600; color: var(--muted);
  background: var(--bg-warm);
}
.search-results .result {
  display: block; padding: 10px 16px;
  text-decoration: none; color: var(--ink);
  border-bottom: 1px solid var(--line);
  font-size: 13px; transition: background var(--t);
}
.search-results .result:hover { background: var(--panel-2); text-decoration: none; }
.search-results .result:last-child { border-bottom: none; }
.search-results .result strong { color: var(--accent-dark); font-weight: 600; }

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
.filter-select:focus { outline: none; border-color: var(--accent); }
.filter-hint { font-size: 13px; color: var(--muted); }

/* ── Workflows & Playbooks ── */
.wf-meta { display: flex; flex-wrap: wrap; gap: 12px; align-items: center; margin: 12px 0; }
.wf-entry-question { font-size: 14px; font-weight: 600; }
.wf-outcomes, .pb-outcomes {
  background: var(--green-bg); border: 1px solid rgba(38, 99, 70, 0.2);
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
  min-width: 150px; border: 1px solid var(--line);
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
.pb-lead-capture {
  margin-top: 32px; padding: 24px 28px;
  border-radius: var(--r-xl);
  background: var(--bg-warm);
  border: 1px solid var(--line-accent);
}
.pb-lead-inner { display: flex; gap: 24px; align-items: center; flex-wrap: wrap; }
.pb-lead-text { flex: 1; min-width: 240px; }
.pb-lead-text h3 { color: var(--ink); font-size: 17px; margin: 0 0 6px; }
.pb-lead-text p { color: var(--ink-2); font-size: 13.5px; margin: 0 0 10px; }
.pb-lead-bullets { color: var(--ink-2); font-size: 13px; padding-left: 18px; margin: 0; }
.pb-lead-bullets li { margin-bottom: 4px; }
.pb-lead-action { flex-shrink: 0; text-align: center; }
.pb-lead-btn {
  display: inline-block; padding: 10px 22px;
  background: var(--accent); color: #FFFFFF !important;
  border-radius: var(--r-md); font-weight: 600; font-size: 13.5px;
  text-decoration: none !important;
}
.pb-lead-btn:hover { background: var(--accent-dark); }
.pb-lead-note { color: var(--muted); font-size: 12px; margin-top: 6px; }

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
  color: var(--accent-dark); border-bottom-color: var(--accent);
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
  font-size: 38px; font-weight: 700; color: var(--accent-dark);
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
  color: #FFFFFF; font-weight: 600;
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
  text-decoration: none; border: 1px solid var(--line);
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
  background: var(--accent); color: #FFFFFF; border-color: var(--accent);
}

.agent-modal-overlay {
  position: fixed; inset: 0; z-index: 1000;
  background: rgba(35, 25, 27, 0.45);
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
  border-color: var(--line-accent);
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

/* ═══════════════════════════════════════════════════════════════════════════
   Commercial Homepage — Warm Rose Editorial Split Workspace
   ═══════════════════════════════════════════════════════════════════════════ */
@font-face {
  font-family: "P2S Phosphor";
  src: url(data:font/woff;base64,d09GRgABAAAAAA5cAAwAAAAAGnwAAhmaAAAAAAAAAAAAAAAAAAAAAAAAAABHU1VCAAAOQAAAABoAAAAabIx0hU9TLzIAAAGMAAAAQQAAAGDvfQvkY21hcAAAAdwAAACJAAAA3N2Fx7RnYXNwAAAOOAAAAAgAAAAIAAAAEGdseWYAAAKYAAALKwAAFqjylDORaGVhZAAAARwAAAA2AAAANiv9zqpoaGVhAAABVAAAAB4AAAAkB4IEAmhtdHgAAAHQAAAADAAAADAEAAAAbG9jYQAAAmgAAAAwAAAAMDZ+PJxtYXhwAAABdAAAABgAAAAgACEA5W5hbWUAAA3EAAAAaAAAAKoJHiQ0cG9zdAAADiwAAAAMAAAAIAADAAAAAQAAAAIZmrAZ9J1fDzz1AAkEAAAAAADiLAyZAAAAAOaUY9oAIAAABAADoAAAAAgAAgAAAAAAAHicY2BkYGA+8P8AAwMLAxA4MB9gYGRABYwAX78DjQAAeJxjYGRgYBBneMzAyQACTAxoAAAZyAEHeJxjYGZhYJzAwMrAwDST6QwDA0M/hGZ8zWDMyMmABgTQBRwe5Lz6xXzg/wEGB2YgBoowgoSBbBBQYGAAAGbNDVEAAAB4nGNhIA0AAADwAAV4nGNgYGBiYGBgBmIRIMkIplkYTgBpPQYFIIvvQc7DpoctD+c9vPfI4tG0Rx8e+zye84TnSdqTgiePnnx7xvYs59mi5xEvEl5se/Xr/38GBtLUy0+Va5Crl0uTU5c9J1soKyGzVyZP+r/0Mum50jrSklJckkslCyR2i28RjxeVAbuOBAAAxW9QpAAAAAAAAAAAPABuAPQBgwIpApkC1AMZA4YD3wRlBP0FlwYVBl8HpAhPCPsJegoVCqcLVHicpVhLbBvHGZ7ZJx+iJJK7XMsUKS5Xy4cpWlzxGUext1IlV7Eay7EbF45hsEBaxAGSKnBbx0AO26KtERQBfEsPfbBAD82hRQsUyUFGy6uDIJcUMdBciOZQOJcWPSSXcNN/HktStNUg6IKc/Wfmn39m/vkf3yzCyEOe6IkIFRDCWFGsfKHZaLXbJn3XHbNYoMRaynBwKqVriire9AdyVI0lZenj4euxZDIm3PhYkpMxNSrjnCTLEn7TH/CGB8lYLPmAs9Nx0AhT0Xl7Qh9lR/MWnYm5DNwiBJ3vDR+xcYHQeziQKLzmIzJjsKB3cLAShETURTmxJ3aRic6gazAPW7+jPjSd0W6xtwZ9KvRCVxE6obkNSlgzUikjpVsN2mzlKZOu0VbopVxNR3g7WAlM3+XL2LnH6g/M3Mu7u888s7v7cs4c0fum6S6mu667s+O63fTiJC20R5uWpS7f35PvkNrNKTGENveBflgKo5EA+nZBFy5aRC+BJnSD6oKooU7UUKs5DtOF7th5RXd0stPpra612k6r1WxAO6hRmdYTOTfgg05dA70Ae9MhzI6QuxMKJWNySMI9QsSSuAt2U9KbP9vb29q+noXn+vbW3tdvNySFqE2qvOxuPH7q8gI8l089vrHx/cpCJXWV2FqPGpz3h8vSbDiWFMQuvPukrZuMfS1VSTWeyC49v719fm97+/lstuNIM1RxpVUuiUpdWznmLJB1UHlIAu3kwAu6KIMeQ0+j74KG+M7jwdbZIceZCSTBjJgRge6aqUmWts1MidnaiAl8Ch81gjAK6AIsOJPNZmDxFybof1XLq69sbr6yWq4ez+efXj1Zr59cfTqfPz78IGgfc1TL+G+P5q6WxW48sV4ur/rearm8noizGuY1v5vpGAvp9ILRyWwaicRxFZ7jiYTxgDeOu4Ea/u5RrJvQg2TUA112QZdZ8LsKOou+AdoktgQ2ZhLTihPjMIlxxKGpQRzRsJJm3GRWIwYWRqpgccRUiSlRxgYPCpYD8Um8TJzN99K2nRbctC1L92/c6A37GEyh/1Zk5tL6+qVL63oxvsK959NV01wlf+EmeJWdHrp0KAIve/XGcCD0wZD8j+JFnYxbvzQTxVXuxrfYuFWT7g92J+ZQEhkojZaQBfub3hhsIA47gl8cfmUhboq5YT9YqJ3+HCKg3yfl50hwyVvMwXpGHH6f9AQ8JJZ5qCd6wgDNoxyqwYxEB6MgDTqxTaoji+oYFoL52+HtopeMDV3qPLDLYU6gThO0jHuSMUxL8h+wFyjFDSjqKy6NqjY6gU6iPX66JCKAheskkrCDBIoEDNxiZ4etJjbaxbaRjAdrBz3x1dMW0BQ7X/ENj8U+3yP690hi8Ujg869exOhi9WL9YhW0RQ8e05X7fcEjyxPuMz4y3iNHjgNJrwUjPwelUjXDcDJk6DERECNZvkCojbZIBFBUfazhQ8odrzmoBzZqOXq+EERS4BBzK1tR/9XmuXNN7G1cu7bhe1THXqnTKfne3v7+Hv5x9KtVwkBWRbeUa5XxuWbz3LWNjWtkiZ1SqbO/t7d/okVa+4wrbVOrQBC3cpC9z6CrgR3ycE2KNbKsukPDDA1gdIlxluZIoUI4qxdYGG+aeDojktAUpEvRJRqPJ1pmPrf1PVGQBEEWxBvbkHxaibidjkTKS9lS/qkTUvWpPC5nl8rRiOD54clMSI6EZ0hi8IPzrvtcwU53qhieaidtF55z3fMDcIBBZ23tSrGYX1yZw3PVtFkqXlmrdwb+mxOZkMql+RGBXXZBF+Aj4I+b6Nvo+jjfy3wD9hheyDxKO0XZLvBgA60pluPscZKzG6zORj1CoFOXbVv8hSCEIRKJsNmQ6HtqmGQ7Ee/jfWgKz8or/h3/jqhKswlVxZwNe6FQYlYKi5/9OzzRqIappJAMPURSF7vYhXgwzyQNBHgGMk1+wv37ZN5379/HQjIWmur87ST3JH1wcICQAvpiiKCKHPQ42kXfQTdBZzQkNwk2skyiAFUb+bQxGeFaJLnbpmEadQYkYEyAKMCaHJLmsNlMEYAEKuSa5VWrDaZXZ2izWacgr4dPKWZq+MeUqZzCVobk+FgyYw07wt7J4aVP+sQH3E5pxohgsDztmOAN+2o8VNxMpTaLrAzFQ1iDThwxZkqd/jFNcMFC72nHj2v3gHCByx9Q78sBt9vvuTnihTkoFRkLOFZZyPndj7BgZTIW+Qt4F5plhfAsVGLUxhiizKB10NiVMU44DBMcjhTjUwCJ4UiHo0xHDAIF16ChcfwNSkrpAvqyMC8XROm9RU1bJH+xexTuHKKjgCd2qZJocYeJWdQgC/UBsbsQHasI2SP0OHFncPA4fOAxfHew2Oau6n/qf8rdF0f8T4I7QxiHgwvCJ29/QT+OjGSRrOhC0Qef78Lq/gGnQVFrk5bFPAtr1I8VCsVoqWq8Siw6RYFaisdKViWGSo6rVadlu8GrJIsFIxmyC+SOZ6JEg1ebo5FM0EjueCaGE4N1aErxC68o4u2oLoGNhwzjdGY+G4kaM7qztOToM0Y0kp3PnDaMEHiIpEc129a+DO/J2XQoJErhCPhxOaHl5uYyMzPZ2bmclihrejESFrEYCqVn544dm6OsWDyaVwpY//Q/LkWC/X8v+gjeXz5iJXNfdn/TrL858kKG1FFkmANE2AD8cBW9iH5Eblo8OHJXx5O3I8gx6ij7TMBcdgOj8JfdoIrMXGkIbY9TU5Ek80mB4qOkCaOwgLsUfNDiz3JUmU1I0rPsgiT7fw9Q37tXZHJMM9AlJWaVqKzxIVAscO4rfLTojiX6vWCev/CBgaCFsYCNZ6ck/CqYFhempiU5nfj3QOyhZYi330I/JViTefScSDWyJNJ9nmGXhiL1T0cl7ucUibM5beJajiGSmFofhdvgEmGNToeU8sNNDw8TU+/tqjldMxW8+17SMBJ4uv4fNSxeuCBE1A8/VCMCo/6ajFEITZFmQGFQGD2bHGkNKHz3CLmj+uuHZX9I5sO9KeGU6k/JphRCYbjDuPzLSAmtwH2iA9lsD11C34TYzoxIbTOb050kT9oqs7ymgxs10KtqBH8VQL1Wc6hpM4hQDy5Bal239HrcMqxmXfz1T2TLABCED1IZPEn7PzyYvRu7GzuIHbTufkBo36UYnRX8eUu4CbwYl+lIcfjaZE34Ci65pdPwP1P6rPwMeWPh58ElgWB913V9zwODEuAG5YJVuYB6foAQbM9gUXh8taRhtzDKxS0WyUf9PAEAOiQcPMdQJ1wLormjUOBMjYl3sRzS4o7/+8i8jGfl9BY5leZ2IiC30vJs4mwjIJX5iJh8uG1ycOPsaDDuh/Qozm5bO2fJidvLI/LsjrWdXbZH5Iweyj2i7ajh5ItdF+69Pbhr3AYbOXSDo74R5CfHGLlLTYOf44BpaJqjAAU1La/rak2zoHFOACm6peVVp1YDr1VrNQtKq6Y4llXLW0DlnXzecUaOWBylxTi5gDkiONAQsQAyuM4/tNFAd+gR6C8gMf2CdPF9zn9PAKDjsY9KpKwPXiAR/eOL9OPQEWL4Q6Z6n7K/41fBsQge8SQElvUEehbdAqWREz/80RCMLUAf7HvaJDSciNowyD4MGwPUyDGlfCRGoN+T3FPbempnzXmss+Y8qae2H8OnX6xKElwTZuSstXy+UqlWK5Xzy1ZWjkFAlqSVl077vfl4p1CoVAqFTnx+khYNfo92eQovXw+A2o59awfuajspncy31tm5tYy1c005osSSiry8uFgIRyLhwuLisqwkY0pEbp7T/vnwDIy+Ta/vLpd94gU+238BcfmMuwB4nF2KvQpAYBiFH/9ZZDIZXIAUozuwyWCwSUIJfXL/3j4GGd7O85zzAh4dFobtA7Hcwwah2MMmAenL1qe3P+wQUb7s6r5mZufk0KlIqBiENun+W8PIxMVKL9aKKVkX/Z1QkJHfkGkRb3icY2BmwAsAAH0ABAABAAH//wAPAAEAAAAKABYAGAABbGF0bgAIAAAAAAAAAAAAAA==) format("woff");
  font-weight: normal;
  font-style: normal;
  font-display: block;
}
@font-face {
  font-family: "P2S Phosphor Brands";
  src: url(data:font/woff;base64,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) format("woff");
  font-weight: normal;
  font-style: normal;
  font-display: block;
}
.commercial-home .ph,
.commercial-home .ph-bold {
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
.commercial-home .ph::before,
.commercial-home .ph-bold::before { display: inline-block; }
.commercial-home .ph-arrow-right::before { content: "\\e06c"; }
.commercial-home .ph-list::before { content: "\\e2f0"; }
.commercial-home .ph-x::before { content: "\\e4f6"; }
.commercial-home .ph-file-search::before { content: "\\e238"; }
.commercial-home .ph-brackets-curly::before { content: "\\e860"; }
.commercial-home .ph-user-check::before { content: "\\eafa"; }
.commercial-home .ph-note-pencil::before { content: "\\e34c"; }
.commercial-home .ph-sparkle::before { content: "\\e6a2"; }
.commercial-home .ph-shield-check::before { content: "\\e40c"; }
.commercial-home .ph-warning-circle::before { content: "\\e4e2"; }
.commercial-home .ph-stack::before { content: "\\e466"; }
.commercial-home .ph-chart-line-down::before { content: "\\e8b6"; }
.commercial-home .ph-storefront::before { content: "\\e470"; }
.commercial-home .ph-books::before { content: "\\e758"; }
.commercial-home .ph-database::before { content: "\\e1de"; }
.commercial-home .ph-path::before { content: "\\e39c"; }
.commercial-home .ph-check-circle::before { content: "\\e184"; }
.commercial-home .ph-clock-clockwise::before { content: "\\e19e"; }
.commercial-home .ph-grid-four::before { content: "\\e296"; }
.commercial-home .ph-seal-check::before { content: "\\e606"; }
.commercial-home .ph-spinner-gap::before { content: "\\e66c"; }
.commercial-home .ph-check::before { content: "\\e182"; }
.commercial-home .ph-amazon-logo,
.commercial-home .ph-tiktok-logo,
.commercial-home .ph-globe-hemisphere-west,
.commercial-home .ph-plugs-connected { font-family: "P2S Phosphor Brands" !important; }
.commercial-home .ph-amazon-logo::before { content: "\\e96c"; }
.commercial-home .ph-tiktok-logo::before { content: "\\eaf2"; }
.commercial-home .ph-globe-hemisphere-west::before { content: "\\e28c"; }
.commercial-home .ph-plugs-connected::before { content: "\\eb5a"; }

body.commercial-home {
  --commercial-bg:       #FAF6F5;
  --commercial-paper:    #FFFFFF;
  --commercial-ink:      #23191B;
  --commercial-subtle:   #5E4B4F;
  --commercial-line:     #E8D8D6;
  --commercial-line-dark:#D5BDBB;
  --commercial-red:      #A8485B;
  --commercial-red-dark: #863445;
  --commercial-red-soft: #F9ECED;
  min-width: 320px;
  background: var(--commercial-bg);
  color: var(--commercial-ink);
  font-size: 15px;
  line-height: 1.6;
}
.commercial-home a:hover { text-decoration: none; }
.commercial-skip-link {
  position: fixed; top: 10px; left: 12px; z-index: 1000;
  padding: 8px 14px; background: var(--panel);
  border: 2px solid var(--commercial-red); border-radius: 6px;
  color: var(--commercial-ink); font-weight: 600;
  transform: translateY(-160%); transition: transform .16s ease;
}
.commercial-skip-link:focus { transform: translateY(0); }

.commercial-nav {
  position: sticky; top: 0; z-index: 300;
  height: 60px; display: flex; align-items: center;
  padding: 0;
  background: rgba(250, 246, 245, 0.95);
  border-bottom: 1px solid var(--commercial-line);
  backdrop-filter: blur(10px);
}
.commercial-brand {
  width: 220px; height: 100%; padding: 0 22px;
  display: inline-flex; align-items: center; gap: 10px;
  border-right: 1px solid var(--commercial-line);
  color: var(--commercial-ink); font-size: 15px; font-weight: 700;
}
.commercial-brand-mark {
  width: 26px; height: 26px; display: inline-flex;
  align-items: center; justify-content: center;
  border-radius: 6px; background: var(--commercial-red);
  color: #FFFFFF; font-family: var(--font-display);
  font-size: 13px; font-weight: 700;
}
.commercial-brand-copy { display: flex; flex-direction: column; line-height: 1.1; }
.commercial-brand-copy small {
  margin-top: 2px; color: var(--muted);
  font-size: 12px; font-weight: 500;
}
.commercial-nav-links {
  height: 100%; display: flex; align-items: center;
  gap: clamp(20px, 2.2vw, 36px); margin: 0 auto 0 32px;
}
.commercial-nav-links a {
  height: 100%; display: inline-flex; align-items: center;
  color: var(--commercial-subtle);
  border-bottom: 2px solid transparent;
  font-size: 13.5px; font-weight: 500; white-space: nowrap;
}
.commercial-nav-links a:hover,
.commercial-nav-links a:focus-visible { color: var(--commercial-ink); }
.commercial-nav-links a[aria-current="page"] {
  color: var(--commercial-red-dark);
  font-weight: 600;
  border-bottom-color: var(--commercial-red);
}
.commercial-nav-actions {
  display: flex; align-items: center; gap: 14px; padding-right: 28px;
}
.commercial-login {
  color: var(--commercial-ink); font-size: 13px; font-weight: 600;
}
.commercial-enterprise {
  min-height: 36px; display: inline-flex; align-items: center;
  gap: 6px; padding: 0 16px; border-radius: 6px;
  background: var(--commercial-red); color: #FFFFFF !important;
  font-size: 13px; font-weight: 600;
}
.commercial-enterprise:hover { background: var(--commercial-red-dark); }
.commercial-menu-button {
  width: 38px; height: 38px; display: none;
  align-items: center; justify-content: center;
  border: 1px solid var(--commercial-line-dark); border-radius: 6px;
  background: var(--panel); color: var(--commercial-ink); font-size: 18px; cursor: pointer;
}

.commercial-hero {
  border-bottom: 1px solid var(--commercial-line);
  background: var(--commercial-bg);
  padding-bottom: 16px;
}
.commercial-hero-inner {
  max-width: 1400px; margin: 0 auto;
  display: grid; grid-template-columns: 1.05fr 0.95fr;
  align-items: stretch;
}
.commercial-intro {
  padding: 56px 56px 64px 48px;
  border-right: 1px solid var(--commercial-line);
}
.commercial-eyebrow, .commercial-flow-arrow { display: none; }
.commercial-intro > h1 {
  max-width: 580px; margin: 0;
  font-family: var(--font-display);
  color: var(--commercial-ink);
  font-size: clamp(32px, 3.2vw, 44px);
  font-weight: 700; line-height: 1.2;
  letter-spacing: -0.02em; text-wrap: balance;
}
.commercial-lead {
  max-width: 560px; margin: 18px 0 0;
  color: var(--ink-2); font-size: 15.5px; line-height: 1.72;
}
.commercial-trust-list {
  display: flex; flex-wrap: wrap; gap: 10px 20px;
  margin: 20px 0 28px; padding: 0; list-style: none;
}
.commercial-trust-list li {
  display: inline-flex; align-items: center; gap: 6px;
  color: var(--ink-2); font-size: 13px; font-weight: 600;
}
.commercial-trust-list i { color: var(--commercial-red); font-size: 16px; }

.commercial-diagnosis-form {
  max-width: 580px; padding: 24px;
  background: var(--commercial-paper);
  border: 1px solid var(--commercial-line-dark);
  border-radius: 10px;
  box-shadow: var(--shadow-sm);
}
.commercial-form-heading { display: none; }
.commercial-field-label {
  display: block; margin: 0 0 8px;
  color: var(--commercial-ink); font-size: 13px; font-weight: 600;
}
.commercial-textarea-wrap { position: relative; }
.commercial-textarea-wrap textarea {
  width: 100%; min-height: 116px; resize: vertical;
  display: block; padding: 14px 16px 28px;
  border: 1px solid var(--commercial-line-dark); border-radius: 6px;
  background: var(--bg); color: var(--commercial-ink);
  font: inherit; font-size: 14px; line-height: 1.65; outline: none;
}
.commercial-textarea-wrap textarea:focus {
  border-color: var(--commercial-red); background: #FFFFFF;
  box-shadow: 0 0 0 3px rgba(168, 72, 91, 0.12);
}
.commercial-char-count {
  position: absolute; right: 12px; bottom: 8px;
  color: var(--muted); font-family: var(--font-num); font-size: 12px;
}
.commercial-field-hint, .commercial-form-error, .commercial-data-note {
  margin: 8px 0 0; font-size: 12.5px; line-height: 1.55; color: var(--muted);
}
.commercial-form-error { color: var(--red); font-weight: 600; }
.commercial-platform-row {
  display: flex; align-items: center; gap: 14px; margin-top: 16px; flex-wrap: wrap;
}
.commercial-platform-row > .commercial-field-label { margin: 0; }
.commercial-market-group { display: flex; flex: 1; gap: 8px; flex-wrap: wrap; }
.commercial-market {
  min-height: 36px; display: inline-flex; align-items: center;
  gap: 6px; padding: 0 12px;
  border: 1px solid var(--commercial-line-dark); border-radius: 6px;
  background: var(--panel); color: var(--ink-2);
  font: inherit; font-size: 12.5px; font-weight: 600; cursor: pointer;
}
.commercial-market.is-active {
  border-color: var(--commercial-red);
  background: var(--commercial-red-soft);
  color: var(--commercial-red-dark);
}
.commercial-submit {
  min-height: 44px; display: inline-flex; align-items: center;
  justify-content: center; gap: 8px;
  margin-top: 18px; padding: 0 22px;
  border: 1px solid var(--commercial-red); border-radius: 6px;
  background: var(--commercial-red); color: #FFFFFF;
  font: inherit; font-size: 14px; font-weight: 600; cursor: pointer;
}
.commercial-submit:hover:not(:disabled) { background: var(--commercial-red-dark); }
.commercial-time-note {
  display: inline-block; margin: 18px 0 0 12px;
  color: var(--muted); font-size: 12.5px;
}
.commercial-data-note {
  max-width: 580px; margin-top: 16px;
  display: flex; align-items: flex-start; gap: 6px;
}
.commercial-data-note i { margin-top: 2px; color: var(--green); font-size: 15px; }

/* Right Column: Flat Editorial Diagnosis Dossier */
.commercial-preview {
  padding: 48px 48px 48px 44px;
  background: var(--bg-warm);
  display: flex; flex-direction: column; gap: 14px;
}
.commercial-preview-header {
  display: flex; align-items: center; justify-content: space-between;
  gap: 16px; padding-bottom: 12px;
  border-bottom: 1px solid var(--commercial-line-dark);
}
.commercial-preview-header h2 {
  margin: 0; color: var(--commercial-ink);
  font-size: 20px; font-weight: 600;
}
.commercial-freshness {
  display: inline-flex; align-items: center; gap: 6px;
  color: var(--ink-2); font-size: 12px; font-weight: 500;
}
.commercial-freshness i { color: var(--green); font-size: 14px; }
.commercial-preview-meta { display: none; }

.commercial-risk-block,
.commercial-preview-section {
  background: var(--panel);
  border: 1px solid var(--commercial-line);
  border-radius: 8px;
  padding: 16px 20px;
  display: flex; flex-direction: column; gap: 6px;
}
.commercial-risk-icon { display: none; }
.commercial-risk-kicker {
  margin: 0; color: var(--commercial-red-dark);
  font-size: 12px; font-weight: 600;
}
.commercial-risk-block h3 {
  margin: 0; color: var(--commercial-ink); font-size: 15px; font-weight: 600;
}
.commercial-risk-block p:last-child {
  margin: 2px 0 0; color: var(--ink-2); font-size: 13px; line-height: 1.58;
}
.commercial-confidence,
.commercial-card-metric {
  display: inline-flex; align-items: center; gap: 8px;
  margin-top: 6px; padding-top: 8px;
  border-top: 1px solid var(--commercial-line);
  font-size: 12px; color: var(--muted);
}
.commercial-confidence > strong,
.commercial-card-metric > strong {
  color: var(--commercial-red-dark); font-size: 13px; font-weight: 600;
}
.commercial-confidence > small,
.commercial-card-metric > small {
  color: var(--muted); font-size: 12px;
}
.commercial-preview-section > h3 {
  display: flex; align-items: center; gap: 6px;
  margin: 0 0 6px; color: var(--commercial-ink);
  font-size: 13.5px; font-weight: 600;
}
.commercial-preview-section > h3 i { color: var(--commercial-red); font-size: 15px; }
.commercial-evidence-list { display: flex; flex-direction: column; gap: 6px; }
.commercial-evidence-row {
  display: flex; align-items: center; justify-content: space-between;
  gap: 12px; padding: 4px 0; font-size: 13px; color: var(--ink-2);
}
.commercial-evidence-row > span:first-child { display: inline-flex; align-items: center; gap: 6px; }
.commercial-status {
  padding: 2px 8px; border-radius: 4px;
  font-size: 12px; font-weight: 500;
  background: var(--panel-2); color: var(--ink-2);
}
.commercial-preview-columns {
  display: grid; grid-template-columns: 1fr 1fr; gap: 12px;
}
.commercial-plain-list, .commercial-action-list {
  margin: 0; padding-left: 18px; color: var(--ink-2);
  font-size: 13px; line-height: 1.6;
}
.commercial-confirmation {
  display: flex; align-items: center; justify-content: space-between;
  gap: 16px; padding: 14px 18px;
  background: var(--panel); border: 1px solid var(--commercial-line);
  border-radius: 8px; flex-wrap: wrap;
}
.commercial-confirmation label {
  flex: 1; min-width: 220px; display: flex; align-items: flex-start;
  gap: 8px; color: var(--ink-2); font-size: 12.5px; line-height: 1.5; cursor: pointer;
}
.commercial-confirm-button {
  min-height: 40px; padding: 0 16px;
  border-radius: 6px; border: 1px solid var(--commercial-red);
  background: var(--commercial-red); color: #FFFFFF;
  font: inherit; font-size: 13px; font-weight: 600; cursor: pointer;
}
.commercial-confirm-button:disabled {
  border-color: var(--commercial-line-dark);
  background: var(--panel-2); color: var(--muted); cursor: not-allowed;
}

.commercial-capability {
  padding: 56px 48px;
  border-bottom: 1px solid var(--commercial-line);
  background: var(--panel);
}
.commercial-capability-inner {
  max-width: 1280px; margin: 0 auto;
  display: grid; grid-template-columns: 300px minmax(0, 1fr); gap: 48px;
}
.commercial-capability-intro h2 {
  margin: 0; font-family: var(--font-display);
  color: var(--commercial-ink); font-size: 26px; font-weight: 700; line-height: 1.3;
}
.commercial-capability-intro p {
  margin: 12px 0 0; color: var(--ink-2); font-size: 14px; line-height: 1.65;
}
.commercial-capability-matrix { border-top: 1px solid var(--commercial-line); }
.commercial-capability-row {
  display: grid; grid-template-columns: 130px minmax(0, 1fr) 140px;
  align-items: center; gap: 20px; padding: 20px 0;
  border-bottom: 1px solid var(--commercial-line);
}
.commercial-capability-status {
  display: flex; align-items: center; gap: 6px;
  color: var(--commercial-ink); font-size: 13px; font-weight: 600;
}
.commercial-capability-status i { color: var(--green); font-size: 16px; }
.commercial-capability-row.is-pilot .commercial-capability-status i { color: var(--commercial-red); }
.commercial-capability-row.is-boundary .commercial-capability-status i { color: var(--muted); }
.commercial-capability-row h3 {
  margin: 0 0 4px; color: var(--commercial-ink); font-size: 15px; font-weight: 600;
}
.commercial-capability-row p {
  margin: 0; color: var(--ink-2); font-size: 13.5px; line-height: 1.6;
}
.commercial-capability-row > a,
.commercial-capability-row > span {
  justify-self: end; color: var(--commercial-red-dark);
  font-size: 13px; font-weight: 600;
}
.commercial-capability-row > span { color: var(--muted); }

.commercial-bottom-strip {
  max-width: 1400px; margin: 0 auto;
  display: grid; grid-template-columns: 1fr 1fr;
  background: var(--bg);
}
.commercial-source-panel, .commercial-case-panel { padding: 36px 48px; }
.commercial-source-panel { border-right: 1px solid var(--commercial-line); }
.commercial-source-panel h2, .commercial-case-heading h2 {
  margin: 0; color: var(--commercial-ink); font-size: 19px; font-weight: 600;
}
.commercial-source-grid {
  display: grid; grid-template-columns: repeat(2, 1fr); gap: 14px; margin-top: 16px;
}
.commercial-source-grid > div { display: flex; align-items: flex-start; gap: 8px; }
.commercial-source-grid > div > i { margin-top: 3px; color: var(--green); font-size: 14px; }
.commercial-source-grid strong { display: block; color: var(--commercial-ink); font-size: 13px; }
.commercial-source-grid small { display: block; margin-top: 2px; color: var(--muted); font-size: 12px; }
.commercial-case-heading { display: flex; align-items: center; gap: 10px; }
.commercial-case-heading span {
  padding: 2px 8px; border-radius: 4px;
  background: var(--panel-2); color: var(--muted); font-size: 12px; font-weight: 500;
}
.commercial-case-panel p {
  margin: 12px 0 16px; color: var(--ink-2); font-size: 13.5px; line-height: 1.65;
}
.commercial-case-panel > a {
  display: inline-flex; align-items: center; gap: 6px;
  color: var(--commercial-red-dark); font-size: 13px; font-weight: 600;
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
  .commercial-hero-inner { grid-template-columns: 1fr; }
  .commercial-intro { border-right: 0; border-bottom: 1px solid var(--commercial-line); padding: 40px 28px; }
  .commercial-preview { padding: 36px 28px; }
  .commercial-capability-inner { grid-template-columns: 1fr; gap: 24px; }
  .commercial-bottom-strip { grid-template-columns: 1fr; }
  .commercial-source-panel { border-right: 0; border-bottom: 1px solid var(--commercial-line); }
}
@media (max-width: 900px) {
  .layout { grid-template-columns: 1fr; }
  .hamburger, .commercial-menu-button { display: inline-flex; }
  .brand { width: auto; }
  .sidebar {
    display: none; position: fixed; top: var(--topbar-height); left: 0;
    width: 240px; height: calc(100vh - var(--topbar-height)); z-index: 195;
    box-shadow: var(--shadow-lg);
  }
  .sidebar.open { display: flex; flex-direction: column; }
  .commercial-nav-links {
    position: absolute; top: 60px; left: 0; right: 0; height: auto;
    display: none; padding: 12px 24px; background: var(--bg);
    border-bottom: 1px solid var(--commercial-line);
  }
  .commercial-nav-links.is-open { display: flex; flex-direction: column; align-items: flex-start; gap: 10px; }
}
@media (max-width: 680px) {
  .content { padding: 20px 16px; }
  #global-search, .topbar-right > .topbar-cta, .topbar-stat { display: none; }
  .calc-panel.active { grid-template-columns: 1fr; }
  .commercial-preview-columns { grid-template-columns: 1fr; }
  .commercial-capability-row { grid-template-columns: 1fr; gap: 8px; }
  .commercial-capability-row > a, .commercial-capability-row > span { justify-self: start; }
  .bz-kv { grid-template-columns: 1fr; gap: 4px; }
}
@media print {
  .topbar, .sidebar { display: none !important; }
  body { background: #FFFFFF; }
  .content { padding: 0 !important; max-width: 100% !important; }
}
"""
