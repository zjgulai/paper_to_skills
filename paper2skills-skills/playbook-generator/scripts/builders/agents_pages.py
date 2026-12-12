#!/usr/bin/env python3
from __future__ import annotations

import html
import json
import sys
from pathlib import Path
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parents[1]
BASE_DIR = SCRIPTS_DIR.parents[2]
for _p in (str(BASE_DIR), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from builders.site_config import (
    AGENT_CATALOG,
    PlaybookSkill,
)
from builders.evidence_audit import render_evidence_statement
from builders.page_shell import html_page

def render_agents_page(skill_lookup: dict[str, "PlaybookSkill"]) -> str:
    """Render the Agent capability catalog as a read-only specification surface."""

    cats = {"全部": "", "选品分析": "selection", "Listing优化": "listing",
            "广告归因": "attribution", "VOC分析": "voc", "供应链预警": "supply",
            "客服售后": "cs", "价格策略": "pricing", "合规风控": "risk",
            "数据分析": "analytics", "内容营销": "content", "竞品监控": "competitor",
            "标签工程": "tag"}

    cat_pills = "".join(
        f"<button class='cat-pill{'  active' if k == '全部' else ''}' data-cat='{v}'>{k}</button>"
        for k, v in cats.items()
    )

    def _chip(sid: str) -> str:
        sk = skill_lookup.get(sid)
        label = sk.title if sk else sid
        href = f"skills/{sid}.html"
        return f"<a class='agent-skill-chip' href='{html.escape(href)}'>{html.escape(label)}</a>"

    def _input_field(inp: dict[str, Any], agent_id: str) -> str:
        fid = f"{html.escape(agent_id)}__{html.escape(inp['id'])}"
        label = html.escape(inp['label'])
        placeholder = html.escape(inp.get('placeholder', ''))
        if inp['type'] == 'textarea':
            return (f"<div class='modal-input-group'><label style='font-size:13px;font-weight:600;color:var(--ink)'>{label}</label>"
                    f"<textarea class='modal-input' id='{fid}' rows='3' placeholder='{placeholder}' disabled></textarea></div>")
        elif inp['type'] == 'select':
            opts = "".join(f"<option value='{html.escape(o)}'>{html.escape(o)}</option>" for o in inp.get('options', []))
            return (f"<div class='modal-input-group'><label style='font-size:13px;font-weight:600;color:var(--ink)'>{label}</label>"
                    f"<select class='modal-input' id='{fid}' disabled>{opts}</select></div>")
        else:
            return (f"<div class='modal-input-group'><label style='font-size:13px;font-weight:600;color:var(--ink)'>{label}</label>"
                    f"<input class='modal-input' type='text' id='{fid}' placeholder='{placeholder}' disabled></div>")

    cards_html = ""
    modals_html = ""
    for ag in AGENT_CATALOG:
        sid_chips = "".join(_chip(s) for s in ag.get("linked_skills", [])[:3])
        agent_claim_evidence = render_evidence_statement(
            statement_id=f"{ag['id']}:commercial-example",
            statement_type="example",
            text="商业效果仅作为待验证示例。",
            source=f"config/agents_data.py#{ag['id']}",
            status="review_required",
            boundary="能力定义不构成在线执行结果、客户案例或收益承诺。",
            surface="agent",
            commercial=True,
            compact=True,
        )
        agent_demo_evidence = render_evidence_statement(
            statement_id=f"{ag['id']}:demo-output-state",
            statement_type="fact",
            text="当前页面不发布演示输出，也不执行在线分析。",
            source="paper2skills-services/capabilities.json",
            status="verified",
            boundary="仅说明当前静态能力目录的失败关闭状态。",
            surface="agent",
        )
        cards_html += f"""
<div class='agent-card' data-cat='{html.escape(ag["cat_key"])}' onclick='openAgent("{html.escape(ag["id"])}")'>
  <div class='agent-card-top'>
    <div class='agent-icon-wrap {html.escape(ag["cat_class"])}'>{ag.get("svg_icon") or ag["icon"]}</div>
    <div class='agent-card-info'>
      <div class='agent-name'>{html.escape(ag["name"])}</div>
      <span class='agent-cat-badge'>{html.escape(ag["category"])}</span>
    </div>
  </div>
  <p class='agent-desc'>{html.escape(ag["desc"])}</p>
  <div class='agent-skills'>{sid_chips}</div>
  {agent_claim_evidence}
  <button class='agent-invoke-btn' type='button'>查看输入契约与关联 Skill</button>
</div>"""

        input_fields = "".join(_input_field(inp, ag["id"]) for inp in ag.get("inputs", []))
        demo_out_escaped = html.escape(ag.get("demo_output", ""))
        modals_html += f"""
<div id='modal-{html.escape(ag["id"])}' class='agent-modal-overlay' role='dialog' aria-modal='true' aria-label='{html.escape(ag["name"])}'>
  <div class='agent-modal'>
    <div class='modal-header'>
      <span class='modal-icon'>{ag.get("svg_icon") or ag["icon"]}</span>
      <div class='modal-header-info'>
        <h2>{html.escape(ag["name"])}</h2>
        <div style='display:flex;gap:8px;align-items:center'>
          <span class='agent-cat-badge'>{html.escape(ag["category"])}</span>
          <span class='agent-status'><span class='status-dot'></span> <span style='font-size:12px;color:var(--muted);font-weight:500'>规格预览</span></span>
        </div>
      </div>
      <button class='modal-close' type='button' onclick='closeAgent("{html.escape(ag["id"])}")'>×</button>
    </div>
    <div class='modal-body'>
      <div class='modal-section'>
        <h3>输入字段规格（只读预览）</h3>
        <div style='display:flex;flex-direction:column;gap:12px'>{input_fields}</div>
         <div style='margin-top:10px;font-size:12.5px;color:var(--muted);line-height:1.6'>以上字段定义该智能体的数据输入契约；当前静态页不上传或调用远端模型。</div>
       </div>
       {agent_demo_evidence}
       <button class='modal-run-btn' id='run-{html.escape(ag["id"])}' disabled>
          <span id='run-label-{html.escape(ag["id"])}'>在线分析待开放</span>
       </button>
      <div class='modal-output' id='output-{html.escape(ag["id"])}'>
        <div class='output-thinking' id='thinking-{html.escape(ag["id"])}' style='display:none'>
          <span>Agent 正在分析</span>
        </div>
        <pre class='output-content' id='content-{html.escape(ag["id"])}' style='margin:0;font-family:inherit;white-space:pre-wrap;word-break:break-word;font-size:14px;line-height:1.7'></pre>
      </div>
      <div class='modal-footer-skills' id='footer-skills-{html.escape(ag["id"])}' style='margin-top:16px'>
        <span style='font-size:12.5px;color:var(--muted);font-weight:600'>关联 Skills：</span>
        {sid_chips}
      </div>
    </div>
  </div>
</div>"""

    body = rf"""
<div class='agent-hero'>
  <div class='agent-hero-text'>
<h1>智能体能力目录</h1>
<p class='lead'>{len(AGENT_CATALOG)} 个母婴跨境专属 Agent 规格定义，覆盖选品、Listing、广告、供应链、客服与合规链路。</p>
  </div>
  <div class='agent-hero-stats'>
<div class='agent-stat'><strong>{len(AGENT_CATALOG)}</strong><span>专业智能体</span></div>
<div class='agent-stat'><strong>12</strong><span>业务分类</span></div>
<div class='agent-stat'><strong>302</strong><span>底层支撑 Skills</span></div>
  </div>
</div>
<div id='agent-capability-status' role='status' style='margin:0 0 18px;padding:12px 16px;border:1px solid var(--line-accent);background:var(--accent-bg);border-radius:8px;color:var(--ink-2);font-size:13px;line-height:1.6'>当前为只读规格目录：可查阅每个智能体的输入字段契约与关联 Skill；在线模型执行将在统一鉴权门禁验收后开放。</div>
<div class='agent-cat-filter' id='catFilter'>{cat_pills}</div>
<div class='agent-grid' id='agentGrid'>{cards_html}</div>
{modals_html}
<script src='assets/capability-gate.js'></script>
<script>
function openAgent(id) {{
  const overlay=document.getElementById('modal-'+id);
  if(!overlay)return;
  overlay.classList.add('open');
  document.body.style.overflow='hidden';
}}
function closeAgent(id) {{
  const overlay=document.getElementById('modal-'+id);
  if(overlay)overlay.classList.remove('open');
  document.body.style.overflow='';
}}
document.querySelectorAll('.agent-modal-overlay').forEach(overlay=>overlay.addEventListener('click',event=>{{
  if(event.target===overlay)closeAgent(overlay.id.replace('modal-',''));
}}));
document.addEventListener('keydown',event=>{{
  if(event.key==='Escape')document.querySelectorAll('.agent-modal-overlay.open').forEach(overlay=>closeAgent(overlay.id.replace('modal-','')));
}});
document.querySelectorAll('.cat-pill').forEach(button=>button.addEventListener('click',()=>{{
  document.querySelectorAll('.cat-pill').forEach(item=>item.classList.remove('active'));
  button.classList.add('active');
  document.querySelectorAll('.agent-card').forEach(card=>{{
card.style.display=!button.dataset.cat||card.dataset.cat===button.dataset.cat?'':'none';
  }});
}}));
window.P2SCapabilities.ready.then(snapshot=>{{
  const cap=snapshot.capabilities&&snapshot.capabilities.agent_catalog;
  const status=document.getElementById('agent-capability-status');
  if(status&&cap)status.textContent=cap.label+'：只读规格目录。'+cap.reason;
}});
</script>
"""
    return html_page("智能体目录", body, active_nav="agents")
