#!/usr/bin/env python3
from __future__ import annotations

import hashlib
import html
import json
import os
import re
import sys
import unicodedata
from dataclasses import dataclass, field
from datetime import datetime, timezone
from functools import lru_cache
from html.parser import HTMLParser
from pathlib import Path
from typing import Any

SCRIPTS_DIR = Path(__file__).resolve().parents[1]
BASE_DIR = SCRIPTS_DIR.parents[2]
for _p in (str(BASE_DIR), str(SCRIPTS_DIR)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

from paper2skills_common.skill_graph import AGENT_NODE_FIELDS, RUNTIME_EDGE_FIELDS
from builders.site_config import (
    DOMAIN_CARD_CONFIG,
    ENTERPRISE_EMAIL,
    PlaybookSkill,
    SOLUTIONS_CATALOG,
    TOB_PLAYBOOKS,
    WORKFLOW_RULES,
)
from builders.evidence_audit import render_evidence_statement
from builders.page_shell import html_page, render_auth_bootstrap, render_auth_widget

def render_graph_page(skill_count: int, edge_count: int, build_ts: str = "") -> str:
    dc_js = '''{"supply_chain": "#A8485B", "mas": "#7A544B", "knowledge_graph": "#266346", "llm_agent_engineering": "#863445", "advertising": "#945016", "user_analytics": "#266346", "tag_engineering": "#7A544B", "growth_model": "#A8485B", "marketing": "#945016", "operations_finance": "#5E4B4F", "recommendation": "#7A544B", "ab_testing": "#A8485B", "causal_inference": "#5E4B4F", "time_series": "#266346", "pricing": "#945016", "logistics": "#266346", "risk_fraud": "#A8323E", "visual_content": "#863445", "compliance": "#945016", "data_collection": "#5E4B4F", "ml_fundamentals": "#5E4B4F", "ai_humanities": "#A8485B", "nlp_voc": "#7A544B", "search_traffic": "#945016"}'''
    dl_js = '''{"supply_chain": "供应链", "mas": "多智能体", "knowledge_graph": "知识图谱", "llm_agent_engineering": "LLM/Agent工程", "advertising": "广告分析", "user_analytics": "用户分析", "tag_engineering": "标签工程", "growth_model": "增长模型", "marketing": "营销投放", "operations_finance": "运营财务", "recommendation": "推荐系统", "ab_testing": "A/B实验", "causal_inference": "因果推断", "time_series": "时间序列", "pricing": "价格优化", "logistics": "物流履约", "risk_fraud": "风控反欺诈", "visual_content": "AI内容生成", "compliance": "合规决策", "data_collection": "数据采集", "ml_fundamentals": "ML基础", "ai_humanities": "AI人文", "nlp_voc": "NLP-VOC", "search_traffic": "搜索流量工程"}'''
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
  <meta charset="utf-8">
  <meta name="viewport" content="width=device-width,initial-scale=1">
  <title>技能关系图谱 · paper2skills</title>
  <link rel="stylesheet" href="../assets/style.css">
  <style>
    .graph-page{{display:flex;flex-direction:column;height:calc(100vh - var(--topbar-height,56px));overflow:hidden}}
    .graph-toolbar{{display:flex;align-items:center;gap:10px;flex-wrap:wrap;padding:10px 20px;background:var(--panel);border-bottom:1px solid var(--line);flex-shrink:0}}
    .graph-toolbar input[type=text]{{padding:6px 12px;border:1px solid var(--line-strong);border-radius:6px;font-size:13px;width:220px;font-family:inherit;outline:none;background:var(--bg);color:var(--ink)}}
    .graph-toolbar input[type=text]:focus{{border-color:var(--accent)}}
    .domain-pill{{display:inline-flex;align-items:center;gap:5px;padding:4px 9px;border-radius:4px;font-size:12px;font-weight:500;cursor:pointer;border:1px solid var(--line);background:var(--panel-2);color:var(--ink-2);transition:all .15s;white-space:nowrap}}
    .domain-pill.inactive{{opacity:.35}}
    .graph-main{{flex:1;display:flex;overflow:hidden;position:relative}}
    #graph-canvas{{flex:1;background:var(--bg);cursor:grab}}
    #graph-canvas:active{{cursor:grabbing}}
    .graph-sidebar{{width:280px;flex-shrink:0;border-left:1px solid var(--line);background:var(--panel);overflow-y:auto;display:flex;flex-direction:column}}
    .gsb-header{{padding:14px 16px;border-bottom:1px solid var(--line);font-size:14px;font-weight:600;color:var(--ink);flex-shrink:0}}
    .gsb-body{{padding:14px 16px;flex:1}}
    .gsb-empty{{color:var(--muted);font-size:13px;text-align:center;padding:30px 0}}
    .gsb-neighbor{{display:flex;align-items:center;gap:8px;padding:6px 8px;border-radius:6px;background:var(--panel-2);border:1px solid var(--line);cursor:pointer;transition:all .15s;margin-top:6px}}
    .gsb-neighbor:hover{{background:var(--accent-bg);border-color:var(--accent)}}
    .path-finder{{padding:14px 16px;border-top:1px solid var(--line)}}
    .path-finder input{{width:100%;padding:6px 10px;border:1px solid var(--line-strong);border-radius:6px;font-size:12.5px;font-family:inherit;margin-bottom:6px;box-sizing:border-box;background:var(--bg);color:var(--ink)}}
    .path-finder-btn{{width:100%;padding:8px;background:var(--accent);color:#FFFFFF;border:none;border-radius:6px;font-size:12.5px;font-weight:600;cursor:pointer}}
    .graph-stats{{position:absolute;bottom:12px;left:12px;background:var(--panel);border:1px solid var(--line);border-radius:6px;padding:6px 12px;font-size:12px;color:var(--muted);pointer-events:none}}
    .loading-overlay{{position:absolute;inset:0;display:flex;align-items:center;justify-content:center;background:var(--bg);flex-direction:column;gap:12px;z-index:10}}
    .loading-spinner{{width:32px;height:32px;border:3px solid var(--line);border-top-color:var(--accent);border-radius:50%;animation:spin .8s linear infinite}}
    @media(max-width:768px){{.graph-sidebar{{display:none}}}}
  </style>
</head>
<body>
  <header class="topbar">
    <button class="hamburger" id="hamburger" aria-label="菜单" aria-expanded="false"><span></span><span></span><span></span></button>
    <a class="brand" href="../index.html"><span class="brand-icon">P</span><span class="brand-name">paper2skills<span class="brand-tag">Playbook</span></span></a>
    <div class="topbar-right"><input id="global-search" placeholder="搜索技能 / 场景…" autocomplete="off" role="search" aria-label="搜索"><a href="../diagnostic.html" class="topbar-cta">开始业务诊断</a></div>
  </header>
  <div id="search-results" class="search-results hidden" role="listbox"></div>
  <div class="mobile-nav-overlay" id="mobile-overlay"></div>
  <div class="graph-page">
    <div class="graph-toolbar">
      <input type="text" id="node-search" placeholder="在图谱中搜索技能…" autocomplete="off">
      <details style="flex:1">
        <summary style="cursor:pointer;font-size:12.5px;font-weight:600;color:var(--ink-2)">按方法域筛选（点击展开 25 个域）</summary>
        <div id="domain-pills" style="display:flex;flex-wrap:wrap;gap:6px;margin-top:8px"></div>
      </details>
      <button id="btn-reset" style="padding:6px 12px;background:var(--panel-2);border:1px solid var(--line-strong);border-radius:6px;font-size:12.5px;font-weight:600;cursor:pointer;color:var(--ink-2)">重置视图</button>
      <button id="btn-focus-top" style="padding:6px 12px;background:var(--panel-2);border:1px solid var(--line-strong);border-radius:6px;font-size:12.5px;font-weight:600;cursor:pointer;color:var(--ink-2)">聚焦枢纽节点</button>
    </div>
    <div class="graph-main">
      <svg id="graph-canvas"></svg>
      <div class="loading-overlay" id="loading">
        <div class="loading-spinner"></div>
        <div style="font-size:13px;color:var(--muted)">加载 {skill_count} 个技能节点…</div>
      </div>
      <div class="graph-stats" id="graph-stats">节点 {skill_count} · 边 {edge_count}</div>
      <div class="graph-sidebar">
        <div class="gsb-header">节点详情</div>
        <div class="gsb-body" id="gsb-body"><div class="gsb-empty">点击图谱中的节点<br>查看详情与上下游关联</div></div>
        <div class="path-finder">
          <div style="font-size:12.5px;font-weight:600;color:var(--ink);margin-bottom:8px">最短路径探索</div>
          <input type="text" id="path-from" placeholder="起点 Skill ID..." list="skill-id-options" autocomplete="off">
          <input type="text" id="path-to" placeholder="终点 Skill ID..." list="skill-id-options" autocomplete="off">
          <datalist id="skill-id-options"></datalist>
          <button class="path-finder-btn" onclick="findPath()">查找最短路径</button>
          <div id="path-result" style="margin-top:8px;font-size:12px;color:var(--ink-2);line-height:1.65"></div>
        </div>
      </div>
    </div>
  </div>
  <script src="https://d3js.org/d3.v7.min.js"></script>
  <script src="../assets/playbook-data.js?v={build_ts}"></script>
  <script src="../assets/search.js"></script>
  <script>
  const DOMAIN_COLORS = {dc_js};
  const DOMAIN_LABELS = {dl_js};
  let allNodes=[],allLinks=[],simulation,svg,g,zoom,selectedNode=null;
  let activeDomains=new Set(Object.keys(DOMAIN_COLORS));
  async function init(){{
    try{{
      const resp=await fetch('../assets/graph-data.json');
      const data=await resp.json();
      allNodes=data.nodes; allLinks=data.links;
      const dl=document.getElementById('skill-id-options');if(dl){{const fr=document.createDocumentFragment();allNodes.slice().sort((a,b)=>a.id.localeCompare(b.id)).forEach(n=>{{const o=document.createElement('option');o.value=n.id;o.textContent=n.title||n.id;fr.appendChild(o);}});dl.appendChild(fr);}}
      buildDomainPills(); buildGraph();
      document.getElementById('loading').style.display='none';
    }}catch(e){{document.getElementById('loading').textContent='加载失败: '+e.message;}}
  }}
  function buildDomainPills(){{
    const container=document.getElementById('domain-pills');
    const dc={{}};allNodes.forEach(n=>{{dc[n.domain]=(dc[n.domain]||0)+1;}});
    Object.entries(dc).sort((a,b)=>b[1]-a[1]).forEach(([domain,cnt])=>{{
      const color=DOMAIN_COLORS[domain]||'#6E5A5E',label=DOMAIN_LABELS[domain]||domain;
      const pill=document.createElement('div');
      pill.className='domain-pill';
      pill.textContent=label+' ('+cnt+')';
      pill.onclick=()=>toggleDomain(domain,pill);pill.dataset.domain=domain;container.appendChild(pill);
    }});
  }}
  function toggleDomain(domain,pill){{
    if(activeDomains.has(domain)){{activeDomains.delete(domain);pill.classList.add('inactive');}}
    else{{activeDomains.add(domain);pill.classList.remove('inactive');}}
    if(!g)return;
    g.selectAll('.node-group').style('display',d=>activeDomains.has(d.domain)?null:'none');
    g.selectAll('.link').style('display',d=>{{
      const s=allNodes.find(n=>n.id===(d.source.id||d.source)),t=allNodes.find(n=>n.id===(d.target.id||d.target));
      return(s&&t&&activeDomains.has(s.domain)&&activeDomains.has(t.domain))?null:'none';
    }});
  }}
  function buildGraph(){{
    const svgEl=document.getElementById('graph-canvas');
    const W=svgEl.clientWidth||window.innerWidth-280,H=svgEl.clientHeight||window.innerHeight-110;
    svg=d3.select('#graph-canvas').attr('width',W).attr('height',H);
    zoom=d3.zoom().scaleExtent([0.05,4]).on('zoom',e=>g.attr('transform',e.transform));
    svg.call(zoom);g=svg.append('g');
    const edgeColor={{prerequisite:'#A8485B',combinable:'#266346',extension:'#945016'}};
    const degree={{}};
    allNodes.forEach(n=>{{degree[n.id]=0;}});
    allLinks.forEach(l=>{{const s=l.source.id||l.source,t=l.target.id||l.target;degree[s]=(degree[s]||0)+1;degree[t]=(degree[t]||0)+1;}});
    const topN=200,topIds=new Set(Object.entries(degree).sort((a,b)=>b[1]-a[1]).slice(0,topN).map(([id])=>id));
    const vNodes=allNodes.filter(n=>topIds.has(n.id));
    const vSet=new Set(vNodes.map(n=>n.id));
    const vLinks=allLinks.filter(l=>{{const s=l.source.id||l.source,t=l.target.id||l.target;return vSet.has(s)&&vSet.has(t);}});
    const _degSorted=vNodes.map(n=>degree[n.id]||0).sort((a,b)=>b-a);
    const labelMinDeg=_degSorted.length>25?_degSorted[24]:0;
    simulation=d3.forceSimulation(vNodes)
      .force('link',d3.forceLink(vLinks).id(d=>d.id).distance(55).strength(0.4))
      .force('charge',d3.forceManyBody().strength(-120).distanceMax(200))
      .force('center',d3.forceCenter(W/2,H/2))
      .force('collision',d3.forceCollide().radius(d=>nr(d,degree)+3))
      .alphaDecay(0.02);
    const link=g.append('g').selectAll('.link').data(vLinks).enter().append('line').attr('class','link')
      .style('stroke',d=>edgeColor[d.type]||'#D5BDBB').style('stroke-width',d=>d.type==='prerequisite'?1.5:1)
      .style('stroke-opacity',0.45).style('stroke-dasharray',d=>d.type==='extension'?'4,3':null);
    const node=g.append('g').selectAll('.node-group').data(vNodes).enter().append('g').attr('class','node-group')
      .style('cursor','pointer')
      .call(d3.drag().on('start',(e,d)=>{{if(!e.active)simulation.alphaTarget(0.3).restart();d.fx=d.x;d.fy=d.y;}})
                     .on('drag',(e,d)=>{{d.fx=e.x;d.fy=e.y;}})
                     .on('end',(e,d)=>{{if(!e.active)simulation.alphaTarget(0);d.fx=null;d.fy=null;}}))
      .on('click',(e,d)=>{{e.stopPropagation();selectNode(d,degree,link,node);}})
      .on('mouseover',(e,d)=>highlightNb(d,link,node,true))
      .on('mouseout',(e,d)=>{{if(selectedNode!==d)highlightNb(d,link,node,false);}});
    node.append('circle').attr('r',d=>nr(d,degree)).style('fill',d=>DOMAIN_COLORS[d.domain]||'#7A544B')
      .style('fill-opacity',0.88).style('stroke','#FFFFFF').style('stroke-width',2);
    vNodes.forEach(n=>{{n._hub=(degree[n.id]||0)>=labelMinDeg;}});
    node.append('text').attr('class','node-label').text(d=>sl(d.title||d.id)).attr('dy',d=>nr(d,degree)+12)
      .style('font-size','11px').style('text-anchor','middle').style('fill','#4A3A3D')
      .style('pointer-events','none').style('paint-order','stroke').style('stroke','#FAF6F5').style('stroke-width','3px')
      .style('opacity',d=>d._hub?1:0);
    simulation.on('tick',()=>{{
      link.attr('x1',d=>d.source.x).attr('y1',d=>d.source.y).attr('x2',d=>d.target.x).attr('y2',d=>d.target.y);
      node.attr('transform',d=>`translate(${{d.x}},${{d.y}})`);
    }});
    svg.on('click',()=>deselectAll(link,node));
    document.getElementById('graph-stats').textContent=`显示 ${{vNodes.length}} 节点 / ${{vLinks.length}} 边（全量 ${{allNodes.length}} / ${{allLinks.length}}）`;
    document.getElementById('node-search').addEventListener('input',function(){{
      const q=this.value.toLowerCase().trim();
      if(!q){{node.style('opacity',1);node.select('.node-label').style('opacity',n=>n._hub?1:0);link.style('opacity',0.45);return;}}
      const m=new Set(vNodes.filter(n=>n.id.toLowerCase().includes(q)||(n.title||'').toLowerCase().includes(q)).map(n=>n.id));
      node.style('opacity',d=>m.has(d.id)?1:0.1);
      node.select('.node-label').style('opacity',d=>m.has(d.id)?1:0);
      link.style('opacity',l=>{{const s=l.source.id||l.source,t=l.target.id||l.target;return(m.has(s)&&m.has(t))?0.6:0.03;}});
    }});
    document.getElementById('btn-reset').onclick=()=>{{svg.transition().duration(600).call(zoom.transform,d3.zoomIdentity.translate(W/2,H/2).scale(1));node.style('opacity',1);node.select('.node-label').style('opacity',n=>n._hub?1:0);link.style('opacity',0.45);document.getElementById('node-search').value='';}};
    document.getElementById('btn-focus-top').onclick=()=>{{const t=new Set(Object.entries(degree).sort((a,b)=>b[1]-a[1]).slice(0,20).map(([id])=>id));node.style('opacity',d=>t.has(d.id)?1:0.08);link.style('opacity',0.04);}};
  }}
  function nr(d,degree){{return Math.max(5,Math.min(22,4+Math.sqrt(degree[d.id]||0)*1.8));}}
  function sl(t){{return(t||'').split(/[—-]/)[0].trim().slice(0,16);}}
  function highlightNb(d,link,node,on){{
    if(selectedNode)return;const nid=d.id;const c=new Set([nid]);
    link.each(l=>{{const s=l.source.id||l.source,t=l.target.id||l.target;if(s===nid)c.add(t);if(t===nid)c.add(s);}});
    node.style('opacity',n=>on?(c.has(n.id)?1:0.15):1);
    node.select('.node-label').style('opacity',n=>on?(c.has(n.id)?1:0):(n._hub?1:0));
    link.style('opacity',l=>{{const s=l.source.id||l.source,t=l.target.id||l.target;return on?((s===nid||t===nid)?0.8:0.04):0.45;}});
  }}
  function selectNode(d,degree,link,node){{
    selectedNode=d;const nid=d.id;const nb={{prerequisite:[],combinable:[],extension:[]}};const nids=new Set([nid]);
    link.each(l=>{{const s=l.source.id||l.source,t=l.target.id||l.target;if(s===nid||t===nid){{const o=s===nid?t:s;nids.add(o);nb[l.type]=nb[l.type]||[];nb[l.type].push({{id:o}});}}}});
     node.style('opacity',n=>nids.has(n.id)?1:0.1).select('circle').style('stroke',n=>n.id===nid?'#863445':'#FFFFFF').style('stroke-width',n=>n.id===nid?3:2);
     node.select('.node-label').style('opacity',n=>nids.has(n.id)?1:(n._hub?1:0));
    link.style('opacity',l=>{{const s=l.source.id||l.source,t=l.target.id||l.target;return(s===nid||t===nid)?0.9:0.04;}}).style('stroke-width',l=>{{const s=l.source.id||l.source,t=l.target.id||l.target;return(s===nid||t===nid)?2.5:1;}});
    renderSidebar(d,degree,nb);
  }}
  function deselectAll(link,node){{selectedNode=null;node.style('opacity',1).select('circle').style('stroke','#FFFFFF').style('stroke-width',2);node.select('.node-label').style('opacity',n=>n._hub?1:0);link.style('opacity',0.45).style('stroke-width',d=>d.type==='prerequisite'?1.5:1);document.getElementById('gsb-body').textContent='点击图谱中的节点查看详情与关联';}}
  function esc(s){{return(s||'').replace(/&/g,'&amp;').replace(/</g,'&lt;').replace(/>/g,'&gt;');}}
  function renderSidebar(d,degree,nb){{
    const DATA=window.PLAYBOOK_DATA||{{}};const sk=(DATA.skills||[]).find(s=>s.skill_id===d.id)||{{}};
    const color=DOMAIN_COLORS[d.domain]||'#7A544B',label=DOMAIN_LABELS[d.domain]||d.domain;
    let html=`<div style="font-size:14px;font-weight:600;color:var(--ink);line-height:1.4;margin-bottom:8px">${{esc(d.title||d.id)}}</div>
      <span style="display:inline-flex;align-items:center;padding:2px 8px;border-radius:4px;font-size:12px;font-weight:600;background:var(--accent-bg);color:var(--accent-dark);margin-bottom:8px">${{label}}</span>
      <div style="font-size:12px;color:var(--muted);margin-bottom:8px">连接度: ${{degree[d.id]||0}}</div>`;
    if(sk.problem_solved)html+=`<div style="font-size:13px;color:var(--ink-2);line-height:1.6;margin-bottom:8px">${{esc(sk.problem_solved.slice(0,140))}}…</div>`;
    if(sk.roi_figure)html+=`<div style="font-size:12.5px;color:var(--green-dark);font-weight:600;margin-bottom:8px">量化参考：${{esc(sk.roi_figure)}}</div>`;
    const tl={{prerequisite:'前置技能',combinable:'可组合技能',extension:'延伸技能'}};
    html+='<div>';
    for(const[type,nbs]of Object.entries(nb)){{
      if(!nbs.length)continue;
      html+=`<div style="font-size:12px;color:var(--muted);font-weight:600;margin:10px 0 4px">${{tl[type]||type}}</div>`;
      nbs.slice(0,4).forEach(n=>{{
        const nn=allNodes.find(x=>x.id===n.id)||{{title:n.id,domain:'unknown'}};
        const nc=DOMAIN_COLORS[nn.domain]||'#7A544B';
        html+=`<div class="gsb-neighbor" onclick="focusById('${{esc(n.id)}}')"><div style="width:6px;height:6px;border-radius:50%;background:${{nc}};flex-shrink:0"></div><span style="font-size:12.5px;color:var(--ink);white-space:nowrap;overflow:hidden;text-overflow:ellipsis">${{esc((nn.title||n.id).split('—')[0].trim().slice(0,30))}}</span></div>`;
      }});
    }}
    html+='</div>';
    html+=`<a href="../skills/${{d.id}}.html" target="_blank" style="display:inline-flex;align-items:center;gap:5px;padding:7px 12px;background:var(--accent,#3b82f6);color:#fff;border-radius:7px;font-size:12px;font-weight:600;text-decoration:none;margin-top:10px">→ 查看完整详情</a>`;
    document.getElementById('gsb-body').innerHTML=html;
  }}
  function findPath(){{
    const fi=document.getElementById('path-from').value.trim(),ti=document.getElementById('path-to').value.trim(),rel=document.getElementById('path-result');
    if(!fi||!ti){{rel.textContent='请输入起点和终点';return;}}
    const adj={{}};allNodes.forEach(n=>{{adj[n.id]=[];}});
    allLinks.forEach(l=>{{const s=l.source.id||l.source,t=l.target.id||l.target;if(!adj[s])adj[s]=[];if(!adj[t])adj[t]=[];adj[s].push(t);adj[t].push(s);}});
    const q=[[fi]],vis=new Set([fi]);let found=null;
    while(q.length&&!found){{const p=q.shift();const c=p[p.length-1];if(c===ti){{found=p;break;}}if(p.length>8)continue;for(const nb of(adj[c]||[])){{if(!vis.has(nb)){{vis.add(nb);q.push([...p,nb]);}}}}}}
    if(!found){{rel.textContent=`未找到路径（最多8跳）`;return;}}
    const labels=found.map(id=>{{const n=allNodes.find(n=>n.id===id);return(n&&n.title?n.title.split('—')[0].trim().slice(0,18):id);}});
    rel.innerHTML='<strong>最短路径（'+(found.length-1)+'步）：</strong><br>'+labels.map((l,i)=>`${{i+1}}. ${{esc(l)}}`).join('<br>');
    if(g){{const ps=new Set(found);g.selectAll('.node-group').style('opacity',d=>ps.has(d.id)?1:0.08);g.selectAll('.link').style('opacity',l=>{{const s=l.source.id||l.source,t=l.target.id||l.target;const ip=found.some((p,i)=>i<found.length-1&&((p===s&&found[i+1]===t)||(p===t&&found[i+1]===s)));return ip?1:0.03;}}).style('stroke-width',l=>{{const s=l.source.id||l.source,t=l.target.id||l.target;const ip=found.some((p,i)=>i<found.length-1&&((p===s&&found[i+1]===t)||(p===t&&found[i+1]===s)));return ip?3:1;}});}}
  }}
  function focusById(nid){{
    const tn=allNodes.find(n=>n.id===nid);if(!tn||tn.x===undefined)return;
    const svgEl=document.getElementById('graph-canvas');svg.transition().duration(500).call(zoom.transform,d3.zoomIdentity.translate(svgEl.clientWidth/2-tn.x,svgEl.clientHeight/2-tn.y).scale(1.5));
  }}
  window.findPath=findPath;window.focusById=focusById;
  window.addEventListener('DOMContentLoaded',init);
  </script>
  <script>
  const hbtn=document.getElementById('hamburger'),overlay=document.getElementById('mobile-overlay');
  function toggleMenu(open){{hbtn.setAttribute('aria-expanded',open);hbtn.classList.toggle('open',open);overlay.classList.toggle('show',open);document.body.style.overflow=open?'hidden':'';}}
  hbtn.addEventListener('click',()=>toggleMenu(hbtn.getAttribute('aria-expanded')!=='true'));overlay.addEventListener('click',()=>toggleMenu(false));
  </script>
</body>
</html>"""


def render_diagnostic_page(skill_count: int, build_ts: str) -> str:
    auth_widget = render_auth_widget("-d")
    auth_bootstrap = render_auth_bootstrap("-d")
    return f"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>业务诊断中心 — paper2skills</title>
<link rel="stylesheet" href="assets/style.css">
<style>
.diag-wrap{{display:flex;gap:0;min-height:calc(100vh - var(--topbar-height,56px));background:var(--bg)}}
.diag-left{{
  width:320px;min-width:280px;flex-shrink:0;
  background:var(--bg-warm);
  border-right:1px solid var(--line);
  padding:0;
  display:flex;flex-direction:column;
  position:sticky;top:var(--topbar-height,56px);
  height:calc(100vh - var(--topbar-height,56px));
  overflow-y:auto;overflow-x:hidden;
}}
.diag-left-head{{
  padding:18px 16px 14px;
  border-bottom:1px solid var(--line);
  flex-shrink:0;
}}
.diag-title{{font-size:16px;font-weight:700;color:var(--ink);line-height:1.3}}
.diag-sub{{font-size:12.5px;color:var(--muted);line-height:1.5;margin-top:4px}}
.diag-search-wrap{{padding:12px 16px;border-bottom:1px solid var(--line);flex-shrink:0}}
.diag-input-row{{display:flex;gap:8px}}
.diag-input{{
  flex:1;padding:8px 12px;
  border:1px solid var(--line-strong);
  border-radius:var(--r-md,6px);
  font-size:13px;font-family:var(--font);
  outline:none;color:var(--ink);
  background:var(--panel);
}}
.diag-input:focus{{border-color:var(--accent);box-shadow:0 0 0 3px rgba(168,72,91,.12)}}
.diag-input::placeholder{{color:var(--muted);font-size:12.5px}}
.diag-btn{{
  padding:8px 14px;
  background:var(--accent);color:#FFFFFF;
  border:none;border-radius:var(--r-md,6px);
  font-size:13px;font-weight:600;cursor:pointer;
  white-space:nowrap;font-family:var(--font);
}}
.diag-btn:hover{{background:var(--accent-dark)}}
.diag-section-label{{
  font-size:12px;font-weight:600;
  color:var(--muted);
  padding:12px 16px 6px;
  user-select:none;
}}
.diag-events{{display:flex;flex-direction:column;gap:2px;padding:0 8px 12px}}
.diag-event-btn{{
  display:flex;align-items:center;gap:10px;
  padding:9px 12px;
  background:transparent;
  border:none;border-radius:var(--r-md,6px);
  cursor:pointer;text-align:left;font-family:var(--font);
  transition:background var(--t),color var(--t);
  position:relative;width:100%;
}}
.diag-event-btn:hover{{background:var(--panel-3)}}
.diag-event-btn.active{{
  background:var(--accent-bg);
}}
.diag-event-info{{min-width:0;flex:1;display:flex;align-items:center;justify-content:space-between;gap:8px}}
.diag-event-name{{font-size:13px;font-weight:500;color:var(--ink);line-height:1.35}}
.diag-event-btn.active .diag-event-name{{font-weight:600;color:var(--accent-dark)}}
.diag-event-sev{{
  font-size:12px;padding:2px 8px;border-radius:4px;
  display:inline-block;font-weight:600;flex-shrink:0;
}}
.sev-critical{{background:var(--red-bg);color:var(--red)}}
.sev-high{{background:var(--amber-bg);color:var(--amber-dark)}}
.sev-medium{{background:var(--panel-2);color:var(--ink-2)}}
.sev-low{{background:var(--green-bg);color:var(--green-dark)}}
.diag-right{{flex:1;padding:28px 36px;overflow-y:auto;max-width:1040px}}
.diag-empty{{display:flex;flex-direction:column;align-items:center;justify-content:center;height:260px;color:var(--muted);text-align:center;gap:10px}}
.diag-empty-text{{font-size:14px;line-height:1.6;max-width:320px}}
.diag-result{{display:none}}
.diag-result.visible{{display:block}}
.diag-result-header{{background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:20px 24px;margin-bottom:16px}}
.diag-result-title{{display:flex;align-items:center;gap:10px;margin-bottom:8px}}
.diag-result-name{{font-size:18px;font-weight:700;color:var(--ink)}}
.diag-result-summary{{font-size:13.5px;color:var(--ink-2);line-height:1.65}}
.diag-phases{{display:flex;flex-direction:column;gap:14px}}
.diag-phase{{background:var(--panel);border:1px solid var(--line);border-radius:10px;overflow:hidden}}
.diag-phase-header{{padding:12px 18px;font-size:13.5px;font-weight:600;display:flex;align-items:center;gap:8px;border-bottom:1px solid var(--line);background:var(--bg-warm);color:var(--ink)}}
.diag-phase-diagnose .diag-phase-header{{background:var(--accent-bg);color:var(--accent-dark)}}
.diag-phase-treat .diag-phase-header{{background:var(--bg-warm);color:var(--ink)}}
.diag-phase-prevent .diag-phase-header{{background:var(--green-bg);color:var(--green-dark)}}
.diag-skill-list{{padding:6px 0}}
.diag-skill-item{{display:flex;align-items:flex-start;gap:12px;padding:10px 18px;border-bottom:1px solid var(--line)}}
.diag-skill-item:last-child{{border-bottom:none}}
.diag-skill-item:hover{{background:var(--panel-2)}}
.diag-skill-num{{font-size:12px;font-weight:600;color:var(--muted);flex-shrink:0;padding-top:2px;min-width:18px;font-family:var(--font-num)}}
.diag-skill-body{{min-width:0}}
.diag-skill-link{{font-size:13.5px;font-weight:600;color:var(--accent-dark);text-decoration:none;display:block}}
.diag-skill-link:hover{{text-decoration:underline}}
.diag-skill-role{{font-size:13px;color:var(--ink-2);line-height:1.55;margin-top:2px}}
.diag-skill-cond{{font-size:12px;background:var(--amber-bg);color:var(--amber-dark);padding:2px 8px;border-radius:4px;display:inline-block;margin-top:4px}}
.diag-related,.bz-event-nodes{{margin-top:16px;background:var(--panel);border:1px solid var(--line);border-radius:10px;padding:16px 20px}}
.diag-related-title,.bz-event-nodes-title{{font-size:12.5px;font-weight:600;color:var(--muted);margin-bottom:10px}}
.diag-related-links{{display:flex;flex-wrap:wrap;gap:8px}}
.diag-related-link{{font-size:12.5px;padding:4px 12px;background:var(--panel-2);border:1px solid var(--line);border-radius:6px;text-decoration:none;color:var(--ink-2);font-weight:500}}
.diag-related-link:hover{{border-color:var(--accent);color:var(--accent-dark);text-decoration:none}}
@media(max-width:768px){{.diag-wrap{{flex-direction:column}}.diag-left{{width:100%;position:static;height:auto;border-right:none;border-bottom:1px solid var(--line)}}.diag-right{{padding:16px}}}}
</style>
</head>
<body>
<header class="topbar">
  <button class="hamburger" id="hamburger-diag" aria-label="菜单" aria-expanded="false">
    <span></span><span></span><span></span>
  </button>
  <a class="brand" href="index.html">
    <span class="brand-icon">P</span>
    <span class="brand-name">paper2skills<span class="brand-tag">Playbook</span></span>
  </a>
  <div class="topbar-right">
    <input id="global-search-diag" placeholder="搜索技能 / 场景…" autocomplete="off">
    <span class="topbar-stat">{skill_count} Skills</span>
    <a href="pricing.html" class="topbar-cta">接入方案</a>
    {auth_widget}
  </div>
</header>
<div class="diag-wrap">
  <aside class="diag-left">
    <div class="diag-left-head">
      <div class="diag-title">业务风险症状诊断</div>
      <div class="diag-sub">选择症状，匹配「诊断 → 处置 → 预防」三层技能链</div>
    </div>
    <div class="diag-search-wrap">
      <div class="diag-input-row">
        <input class="diag-input" id="diag-input" placeholder="例：ASIN 流量下降、ACoS 过高…" />
        <button class="diag-btn" onclick="runDiag()">诊断</button>
      </div>
    </div>
    <div class="diag-section-label">17 类高频风险症状</div>
    <div class="diag-events" id="diag-events"></div>
  </aside>
  <main class="diag-right" id="diag-right">
    <div class="diag-empty" id="diag-empty">
      <div class="diag-empty-title" style="font-size:16px;font-weight:600;color:var(--ink)">选择左侧业务风险症状</div>
      <div class="diag-empty-text">系统将自动展示对应的根因诊断、应急处置与长效预防 Skill 调用链</div>
    </div>
    <div class="diag-result" id="diag-result"></div>
  </main>
</div>
<script src="assets/risk-events.js?v={build_ts}"></script>
<script>
(function(){{
  const SEV_CLASS={{'critical':'sev-critical','high':'sev-high','medium':'sev-medium','low':'sev-low'}};
  const SEV_LABEL={{'critical':'紧急','high':'高风险','medium':'中风险','low':'低风险'}};
  const PHASE_CFG={{
    diagnose:{{label:'第一步：诊断根因',cls:'diag-phase-diagnose'}},
    treat:{{label:'第二步：处置行动',cls:'diag-phase-treat'}},
    prevent:{{label:'第三步：长效预防',cls:'diag-phase-prevent'}}
  }};

  function initButtons(){{
    const events=(window.RISK_EVENTS||{{}}).events||[];
    const container=document.getElementById('diag-events');
    container.innerHTML='';
    events.forEach(ev=>{{
      const btn=document.createElement('button');
      btn.className='diag-event-btn';
      btn.dataset.id=ev.event_id;
      const sevCls=SEV_CLASS[ev.severity]||'sev-medium';
      const sevLabel=SEV_LABEL[ev.severity]||ev.severity;
      btn.innerHTML=`<div class="diag-event-info"><div class="diag-event-name">${{ev.event_name}}</div><span class="diag-event-sev ${{sevCls}}">${{sevLabel}}</span></div>`;
      btn.addEventListener('click',()=>showEvent(ev.event_id));
      container.appendChild(btn);
    }});
    if(events.length>0)showEvent(events[0].event_id);
  }}

  function matchEvent(query){{
    const events=(window.RISK_EVENTS||{{}}).events||[];
    const q=query.toLowerCase();
    let best=null,top=0;
    events.forEach(ev=>{{
      let sc=0;
      (ev.symptom_keywords||[]).forEach(kw=>{{if(q.includes(kw.toLowerCase()))sc++;}});
      if(sc>top){{top=sc;best=ev;}}
    }});
    return top>0?best:null;
  }}

  function showEvent(eventId){{
    const events=(window.RISK_EVENTS||{{}}).events||[];
    const ev=events.find(e=>e.event_id===eventId);
    if(!ev)return;
    document.querySelectorAll('.diag-event-btn').forEach(b=>b.classList.remove('active'));
    const btn=document.querySelector(`.diag-event-btn[data-id="${{eventId}}"]`);
    if(btn)btn.classList.add('active');
    const sevCls=SEV_CLASS[ev.severity]||'sev-medium';
    const sevLabel=SEV_LABEL[ev.severity]||ev.severity;
    let html=`<div class="diag-result-header"><div class="diag-result-title"><span class="diag-result-name">${{ev.event_name}}</span><span class="diag-event-sev ${{sevCls}}" style="margin-left:8px">${{sevLabel}}</span></div><div class="diag-result-summary">${{ev.summary||''}}</div></div><div class="diag-phases">`;
    ['diagnose','treat','prevent'].forEach(phase=>{{
      const skills=(ev.phases||{{}})[phase]||[];
      if(!skills.length)return;
      const cfg=PHASE_CFG[phase];
      let items='';
      skills.forEach((sk,i)=>{{
        const cond=sk.condition?`<span class="diag-skill-cond">触发条件：${{sk.condition}}</span>`:'';
        const title=sk.title?` — ${{sk.title.split('—')[0].trim()}}`:'';
        items+=`<div class="diag-skill-item"><span class="diag-skill-num">${{i+1}}</span><div class="diag-skill-body"><a class="diag-skill-link" href="skills/${{sk.skill_id}}.html" target="_blank">${{sk.skill_id}}</a><div class="diag-skill-role">${{sk.role||''}}</div>${{cond}}</div></div>`;
      }});
      html+=`<div class="diag-phase ${{cfg.cls}}"><div class="diag-phase-header">${{cfg.label}}<span style="margin-left:auto;font-size:11px;font-weight:400;opacity:.7">${{skills.length}} 个 Skills</span></div><div class="diag-skill-list">${{items}}</div></div>`;
    }});
    html+='</div>';
    const bns=(ev.biz_nodes||[]);
    if(bns.length){{
      const nchips=bns.map(n=>`<a class="bz-chip" href="business/${{n.id}}.html" target="_blank">${{n.id}} ${{n.name}}<i class="bz-mini">${{n.count}}</i></a>`).join('');
      html+=`<div class="bz-event-nodes"><div class="bz-event-nodes-title">涉及业务节点（由业务轴真值表派生，共 ${{bns.length}} 个）</div><div class="bz-chips">${{nchips}}</div></div>`;
    }}else{{
      html+='<div class="bz-event-nodes"><div class="bz-event-nodes-title">涉及业务节点</div><div class="muted">该事件的成员 Skill 都没有定位到业务节点（未裁决卡或能力道）。</div></div>';
    }}
    const pbs=(ev.related_playbooks||[]);
    if(pbs.length){{
      const links=pbs.map(id=>`<a class="diag-related-link" href="playbooks/${{id}}.html" target="_blank">${{id.replace('pb-','').replace(/-/g,' ')}}</a>`).join('');
      html+=`<div class="diag-related"><div class="diag-related-title">相关手册</div><div class="diag-related-links">${{links}}</div></div>`;
    }}
     document.getElementById('diag-empty').style.display='none';
    const res=document.getElementById('diag-result');
    res.innerHTML=html;
    res.className='diag-result visible';
    // GAP-P1: 注入 3 条可执行行动建议闭环
    const actionMap={{
      'traffic_drop':['立即对比本周 vs 上周 Impression/Click 趋势，区分搜索流量下滑 vs 推荐流量萎缩','暂停低 CTR 广告组（CTR < 0.2%），预算转移到高转化关键词，7 天监控回弹','用因果森林分析高/低流量用户群差异，定位是算法降权还是竞品侵蚀'],
      'roas_decline':['拉取关键词维度 ACOS，识别高花费低转化词（花费 > $50、ACOS > 目标 150%），立即否词','检查 Listing CVR：主图/五点/价格与 TOP3 竞品对比，诊断转化漏斗断点','用 DML 双重去偏估计区分广告效率问题 vs 外部需求萎缩，确认根因再动预算'],
      'repurchase_drop':['分析复购用户 RFM 分层，识别"上月活跃、本月失活"的 At-Risk 群体','聚合近 30 天差评关键词（VOC 分析），定位体验断点（物流/包装/使用体验）','设计复购激励 A/B：订阅折扣 vs 赠品组合，用 Contextual Bandit 7 天快速验证'],
      'inventory_issue':['立即拉取各仓库覆盖天数 < 14 天的 SKU 清单，触发紧急补货流程','用 TimesFM 对缺货 SKU 做 14 天需求预测，输出补货区间 P10/P50/P90','用 GNN 供应商风险图谱评估当前供应链节点，识别高风险供应商并切换备选'],
      'account_risk':['立即暂停所有自动化工具，切换人工执行，检查 VPN/IP 是否触发地区限制','拉取近 7 天订单/评论/A-Z claim 日志，用 CVAE 欺诈检测分析异常行为模式','向平台提交预防性申诉：附包装质量证明/发货时效截图/客服响应记录'],
      'review_attack':['导出近 7 天一星评论，用多模态情感一致性检测标记"五星图片+负面文字"异常评论','对集中时间段评论做账号特征聚类，识别团伙刷评模式（下单时间/账号年龄/购买路径）','向平台提交 Buyer Abuse 申请，附账号异常证据截图和购买路径分析报告']
    }};
    const actions=actionMap[ev.event_id]||['查看关联 Skill 代码模板，确认当前数据是否满足最低输入要求','进入首页证据型诊断，登记平台范围和数据缺口','查看企业试点边界；未书面确认前不接入真实数据'];
    const actHtml=actions.map((a,i)=>`<div style="display:flex;gap:10px;padding:10px 0;border-top:1px solid var(--line)"><span style="flex-shrink:0;width:22px;height:22px;background:var(--accent);color:#FFFFFF;border-radius:50%;display:flex;align-items:center;justify-content:center;font-size:12px;font-weight:600">${{i+1}}</span><span style="font-size:13.5px;color:var(--ink-2);line-height:1.6">${{a}}</span></div>`).join('');
    res.insertAdjacentHTML('beforeend',`<div style="margin-top:16px;padding:18px 20px;background:var(--panel);border:1px solid var(--line-accent);border-radius:10px"><div style="font-size:13px;font-weight:600;color:var(--accent-dark);margin-bottom:6px">推荐优先核验动作</div>${{actHtml}}<div style="margin-top:14px;padding-top:12px;border-top:1px solid var(--line);display:flex;gap:8px;flex-wrap:wrap"><a href="pricing.html" onclick="if(typeof gtag!=='undefined')gtag('event','plan_unlock_click',{{plan:'pilot',from:'diagnostic'}})" style="display:inline-flex;align-items:center;padding:7px 14px;background:var(--accent);color:#FFFFFF;border-radius:6px;font-size:12.5px;font-weight:600;text-decoration:none">查看企业试点边界</a><a href="capabilities.html" style="display:inline-flex;align-items:center;padding:7px 14px;border:1px solid var(--line-strong);color:var(--ink);border-radius:6px;font-size:12.5px;font-weight:600;text-decoration:none">核验能力状态</a></div></div>`);
    if(typeof gtag!=='undefined')gtag('event','diagnostic_action_shown',{{event_id:eventId}});
  }}


  window.runDiag=function(){{
    const q=document.getElementById('diag-input').value.trim();
    if(!q)return;
    const ev=matchEvent(q);
    if(ev){{showEvent(ev.event_id);}}
    else{{
      document.getElementById('diag-empty').style.display='none';
      document.getElementById('diag-result').className='diag-result visible';
      document.getElementById('diag-result').innerHTML='<div class="diag-empty"><div class="diag-empty-icon">—</div><div class="diag-empty-text">未匹配到具体风险场景<br>请调整症状关键词，或返回 <a href="index.html#diagnosis-form">证据型诊断</a> 登记问题边界</div></div>';
    }}
  }};

  document.getElementById('diag-input').addEventListener('keydown',e=>{{if(e.key==='Enter')window.runDiag();}});
  if(window.RISK_EVENTS)initButtons();
  else window.addEventListener('load',initButtons);
}})();
</script>
<script src="assets/search.js"></script>
<script src="assets/playbook-data.js"></script>
<script>
(function(){{
  const hbtn=document.getElementById('hamburger-diag');
  if(hbtn){{
    hbtn.addEventListener('click',function(){{
      const open=hbtn.getAttribute('aria-expanded')!=='true';
      hbtn.setAttribute('aria-expanded',open);
      hbtn.classList.toggle('open',open);
    }});
  }}
  {auth_bootstrap}
}})();
</script>
</body>
</html>"""


def render_chat_page(nav: str = "", skill_count: int = 0, graph_build_id: str = "") -> str:
    script_version = hashlib.sha256(build_chat_page_js().encode("utf-8")).hexdigest()[:16]
    chat_evidence = render_evidence_statement(
        statement_id="chat:capability-boundary",
        statement_type="fact",
        text="当前页检索经过内容校验的本地图谱快照，不向远端大模型提交自由文本；知识关联不是执行计划。",
        source="paper2skills-skills/playbook-generator/tests/test_chat_retrieval_contract.py",
        status="verified",
        boundary="只证明受控构建中的能力契约，不证明生产生成式服务可用。",
        surface="chat",
        compact=True,
    )
    body = f"""
<style>
.chat-router-wrap{{max-width:880px;margin:0 auto;padding:8px 0 48px}}
.chat-router-hero{{margin-bottom:20px}}
.chat-router-hero h1{{margin:0 0 8px}}
.chat-capability-banner{{margin:0 0 14px;padding:12px 16px;border:1px solid var(--line-accent);border-radius:8px;background:var(--accent-bg);color:var(--ink-2);font-size:13px;line-height:1.6}}
.chat-evidence-scope{{margin:0 0 20px}}
.chat-search-box{{display:flex;gap:10px;margin:18px 0}}
.chat-textarea{{flex:1;min-width:0;padding:10px 14px;border:1px solid var(--line-strong);border-radius:6px;font-family:var(--font);font-size:16px;color:var(--ink);background:var(--panel);resize:vertical;min-height:44px;line-height:1.5}}
.chat-textarea:focus{{outline:none;border-color:var(--accent);box-shadow:0 0 0 3px rgba(168,72,91,.12)}}
.chat-send-btn{{padding:0 20px;height:42px;border-radius:6px;background:var(--accent);border:1px solid var(--accent);color:#FFFFFF;font-size:13.5px;font-weight:600;cursor:pointer;font-family:var(--font)}}
.chat-send-btn:hover{{background:var(--accent-dark)}}
.chat-suggestions{{display:flex;flex-wrap:wrap;gap:8px;margin:12px 0 24px}}
.chat-sug-btn{{padding:7px 14px;border-radius:6px;border:1px solid var(--line-strong);background:var(--panel);font-size:13px;color:var(--ink-2);cursor:pointer;font-family:var(--font);font-weight:500;transition:all var(--t)}}
.chat-sug-btn:hover{{border-color:var(--accent);color:var(--accent-dark);background:var(--accent-bg)}}
.chat-messages{{display:flex;flex-direction:column;gap:14px}}
.chat-search-label{{display:block;font-size:14px;font-weight:600;margin-top:20px}}
.chat-search-box{{margin-top:8px}}
.chat-suggestions-label,.chat-result-status{{font-size:14px;color:var(--ink-2)}}
.chat-result-status{{margin:22px 0 8px;min-height:1.6em}}
.chat-snapshot-receipt{{font:12px/1.6 var(--mono);color:var(--muted);overflow-wrap:anywhere;margin:0 0 16px}}
.chat-result{{min-width:0;padding:22px 0;border-top:1px solid var(--line)}}
.chat-result h2{{margin:0 0 8px;font-size:20px;line-height:1.45}}
.chat-result-domain,.chat-result-boundary{{margin:0 0 6px;color:var(--muted);font-size:13px;line-height:1.6}}
.chat-result-description{{margin:0 0 12px;max-width:72ch;line-height:1.7;overflow-wrap:anywhere}}
.chat-result-explanation summary{{cursor:pointer;color:var(--accent-dark);font-size:14px;font-weight:600;padding:8px 0}}
.chat-result-explanation[open] summary{{margin-bottom:8px}}
.chat-result-explanation dl{{display:grid;grid-template-columns:130px minmax(0,1fr);gap:14px 18px;margin:0;font-size:14px;line-height:1.7}}
.chat-result-explanation dt{{font-weight:600;color:var(--ink-2)}}
.chat-result-explanation dd{{margin:0;min-width:0;overflow-wrap:anywhere}}
.chat-result-explanation p{{margin:0 0 8px}}
.chat-result-explanation ul{{margin:0;padding-left:20px}}
.chat-source-path{{font-size:13px;overflow-wrap:anywhere}}
.chat-relation{{margin:12px 0;padding-top:10px;border-top:1px solid var(--line)}}
.chat-relation p{{font-size:13px;margin:4px 0}}
.chat-relation-status{{color:var(--muted)}}
.chat-router-wrap button:disabled{{opacity:.65;cursor:wait}}
.chat-router-wrap :is(button,textarea,summary,a):focus-visible{{outline:2px solid var(--accent);outline-offset:3px}}
.chat-textarea::placeholder{{color:var(--muted);opacity:1}}
@media(max-width:640px){{
  .chat-search-box{{flex-direction:column}}
  .chat-send-btn{{align-self:flex-start;min-height:44px}}
  .chat-result-explanation dl{{grid-template-columns:1fr;gap:4px}}
  .chat-result-explanation dd{{margin-bottom:12px}}
  .chat-sug-btn{{min-height:44px}}
}}
</style>
<div class="chat-router-wrap" id="chat-router" data-nav="{html.escape(nav, quote=True)}" data-graph-build-id="{html.escape(graph_build_id, quote=True)}" data-graph-url="{html.escape(nav, quote=True)}assets/skill-graph-runtime.json?v={html.escape(graph_build_id, quote=True)}">
  <div class="chat-router-hero">
    <h1>知识库检索与问题路由</h1>
    <p class="lead">输入业务问题，检索 {skill_count} 项方法的来源、数据要求与知识关联。检索命中不代表方法适用或商业效果已验证。</p>
  </div>
  <div class="chat-capability-banner" id="chat-capability-status" role="status">
    <strong>本地知识检索：</strong>在线生成式对话尚未开放。问题文本仅用于浏览器内检索，不发送到模型或私人记忆服务。<a href="{nav}capabilities.html">查看能力边界</a>。
  </div>
  <div class="chat-evidence-scope">{chat_evidence}</div>

  <label for="chat-input" class="chat-search-label">业务问题或关键词</label>
  <div class="chat-search-box">
    <textarea class="chat-textarea" id="chat-input" maxlength="512" disabled placeholder="输入业务痛点或关键词（如：ACoS 飙升、大促备货、差评归因、合规预警）…" rows="1" autocomplete="off"></textarea>
    <button class="chat-send-btn" id="chat-send" type="button" disabled>检索方法</button>
  </div>

  <p class="chat-suggestions-label" id="chat-suggestions-label">常见业务问题</p>
  <div class="chat-suggestions" role="group" aria-labelledby="chat-suggestions-label">
    <button class="chat-sug-btn" type="button" disabled>广告 ROI 与 ACoS 归因优化</button>
    <button class="chat-sug-btn" type="button" disabled>大促备货与安全库存预测</button>
    <button class="chat-sug-btn" type="button" disabled>供应链断货与前置期风险</button>
    <button class="chat-sug-btn" type="button" disabled>TikTok 与 KOL 投放效果归因</button>
    <button class="chat-sug-btn" type="button" disabled>账号健康与合规预警排查</button>
    <button class="chat-sug-btn" type="button" disabled>ASIN 流量下滑根因诊断</button>
    <button class="chat-sug-btn" type="button" disabled>竞品评论 VOC 痛点挖掘</button>
  </div>

  <p id="chat-result-status" class="chat-result-status" role="status" aria-live="polite">正在加载图谱…</p>
  <p id="chat-snapshot-receipt" class="chat-snapshot-receipt"></p>
  <button id="chat-retry" class="chat-sug-btn" type="button" hidden>重新加载图谱</button>
  <div class="chat-messages" id="chat-messages" role="region" aria-label="方法检索结果"></div>
  <noscript>检索需要 JavaScript。请使用侧边栏的方法列表浏览 Skill。</noscript>
</div>
<script src="{nav}assets/chat-page.js?v={script_version}"></script>
"""
    return html_page("知识库检索与问题路由", body, nav=nav, active_nav="chat")


@lru_cache(maxsize=1)
def build_chat_page_js() -> str:
    # Pin case folding and normalization boundaries to the generator's Unicode table.
    casefold: dict[str, str] = {}
    unassigned: list[str] = []
    start: int | None = None
    for codepoint in range(sys.maxunicode + 2):
        char = chr(codepoint) if codepoint <= sys.maxunicode else ""
        if char and char.casefold() != char:
            casefold[char] = char.casefold()
        if char and unicodedata.category(char) == "Cn":
            if start is None:
                start = codepoint
        elif start is not None:
            unassigned.append(r"\u{%x}-\u{%x}" % (start, codepoint - 1))
            start = None
    return r"""
(function () {
  'use strict';
  const SCHEMA = 'paper2skills.skill-graph-runtime.v1';
  const CASE_FOLD = __CASE_FOLD__;
  const UNASSIGNED = /([__UNASSIGNED__]+)/gu;
  const NODE_FIELDS = __NODE_FIELDS__;
  const EDGE_FIELDS = __EDGE_FIELDS__;
  const FIELD_WEIGHTS = {title: 30, skill_id: 20, algorithm_summary: 10, inputs: 5, outputs: 5};
  const RELATIONS = ['prerequisite', 'extension', 'combinable'];
  const compare = (a, b) => {
    const left = Array.from(a), right = Array.from(b);
    for (let i = 0; i < Math.min(left.length, right.length); i++) {
      const difference = left[i].codePointAt(0) - right[i].codePointAt(0);
      if (difference) return difference;
    }
    return left.length - right.length;
  };
  const normalize = value => Array.from(String(value || '').split(UNASSIGNED)
    .map((part, i) => i % 2 ? part : part.normalize('NFKC')).join(''),
    char => CASE_FOLD[char] || char).join('')
    .replace(/[\p{White_Space}\u001c-\u001f]+/gu, ' ').replace(/^ +| +$/g, '');

  function terms(value) {
    const result = new Set();
    for (const match of normalize(value).matchAll(/[a-z0-9]+(?:\s*[&/+_.-]\s*[a-z0-9]+)*/g)) {
      const parts = match[0].match(/[a-z0-9]+/g);
      parts.filter(part => part.length >= 2 && /[a-z]/.test(part)).forEach(part => result.add(part));
      if (parts.length > 1 && /[a-z]/.test(parts.join(''))) result.add(parts.join(''));
      if (parts.length > 1 && match[0].includes('&') && parts.every(part => part.length === 1)) {
        result.add(parts.join('n'));
      }
    }
    for (const [run] of normalize(value).matchAll(/[㐀-䶿一-鿿]+/g)) {
      for (let i = 0; i < run.length - 1; i++) result.add(run.slice(i, i + 2));
    }
    return result;
  }

  function canonical(value) {
    if (Array.isArray(value)) return '[' + value.map(canonical).join(',') + ']';
    if (value !== null && typeof value === 'object') {
      return '{' + Object.keys(value).sort(compare).map(key => JSON.stringify(key) + ':' + canonical(value[key])).join(',') + '}';
    }
    return JSON.stringify(value);
  }

  async function verifySnapshot(snapshot, expectedBuild) {
    if (!snapshot || typeof snapshot !== 'object' || Array.isArray(snapshot)) throw new Error('图谱格式无效');
    if (!/^p2s-sg-[0-9a-f]{16}$/.test(expectedBuild) || snapshot.graph_build_id !== expectedBuild ||
        !/^[0-9a-f]{64}$/.test(snapshot.content_sha256)) throw new Error('图谱版本与页面不一致');
    if (!globalThis.crypto?.subtle) throw new Error('图谱校验需要 HTTPS 或 localhost');
    const payload = Object.fromEntries(Object.entries(snapshot).filter(([key]) => !['content_sha256', 'graph_build_id'].includes(key)));
    const digest = await crypto.subtle.digest('SHA-256', new TextEncoder().encode(canonical(payload)));
    const hash = Array.from(new Uint8Array(digest), byte => byte.toString(16).padStart(2, '0')).join('');
    if (hash !== snapshot.content_sha256 || expectedBuild !== 'p2s-sg-' + hash.slice(0, 16)) {
      throw new Error('图谱内容校验失败');
    }
  }

  function createIndex(snapshot) {
    if (snapshot.schema_version !== SCHEMA || !Array.isArray(snapshot.nodes) || !Array.isArray(snapshot.edges)) {
      throw new Error('不支持的图谱格式');
    }
    const nodes = new Map(), neighbors = new Map(), incident = new Map(), pairs = new Map();
    const hasFields = (value, fields) => value && typeof value === 'object' && !Array.isArray(value) &&
      Object.keys(value).length === fields.length && fields.every(field => Object.hasOwn(value, field));
    for (const node of snapshot.nodes) {
      if (!hasFields(node, NODE_FIELDS)) throw new Error('图谱节点字段不匹配');
      if (!node.skill_id || nodes.has(node.skill_id) || typeof node.title !== 'string' ||
          !Array.isArray(node.inputs) || !Array.isArray(node.outputs)) throw new Error('图谱节点无效');
      nodes.set(node.skill_id, node);
      neighbors.set(node.skill_id, new Set());
      incident.set(node.skill_id, []);
    }
    for (const edge of snapshot.edges) {
      if (!hasFields(edge, EDGE_FIELDS)) throw new Error('图谱关系字段不匹配');
      if (!nodes.has(edge.source) || !nodes.has(edge.target) || edge.source === edge.target ||
          !RELATIONS.includes(edge.relation_type) || edge.directed !== (edge.relation_type !== 'combinable') ||
          edge.semantics !== 'advisory' || !Array.isArray(edge.declared_by)) throw new Error('图谱关系无效');
      neighbors.get(edge.source).add(edge.target);
      neighbors.get(edge.target).add(edge.source);
      incident.get(edge.source).push(edge);
      incident.get(edge.target).push(edge);
      const key = JSON.stringify([edge.source, edge.target].sort(compare));
      if (!pairs.has(key)) pairs.set(key, []);
      pairs.get(key).push(edge);
    }
    const documents = new Map(), frequencies = new Map();
    for (const node of nodes.values()) {
      const fields = {}, unique = new Set();
      for (const field of Object.keys(FIELD_WEIGHTS)) {
        const text = normalize(Array.isArray(node[field]) ? node[field].join(' ') : node[field]);
        fields[field] = {text, terms: terms(text)};
        fields[field].terms.forEach(term => unique.add(term));
      }
      documents.set(node.skill_id, fields);
      unique.forEach(term => frequencies.set(term, (frequencies.get(term) || 0) + 1));
    }

    function searchSkills(query, {domains = [], limit = 20} = {}) {
      const q = normalize(query);
      if (!q || Array.from(q).length > 512 || !Number.isInteger(limit) || limit < 1 || limit > 50) {
        throw new Error('请输入 1–512 个字符的检索词');
      }
      const queryTerms = terms(q), ranked = [], scores = new Map();
      const domainFilter = domains.map(domain => String(domain).trim()).filter(Boolean);
      const singleHan = /^[㐀-䶿一-鿿]$/.test(q);
      for (const node of nodes.values()) {
        if (domainFilter.length && !domainFilter.includes(node.domain_key) && !domainFilter.includes(node.domain_dir)) continue;
        let score = 0;
        const matched = [];
        for (const [field, weight] of Object.entries(FIELD_WEIGHTS)) {
          const doc = documents.get(node.skill_id)[field];
          const hits = [...queryTerms].filter(term => doc.terms.has(term));
          const phrase = (queryTerms.size > 0 || singleHan) && doc.text.includes(q);
          if (!hits.length && !phrase) continue;
          matched.push(field);
          for (const term of hits) {
            const df = frequencies.get(term) || 0;
            const specificity = /^[㐀-䶿一-鿿]+$/.test(term) ? 1 + (term.length - 2) * 0.5 : 1 + Math.min(term.length, 12) / 12;
            score += weight * Math.log(1 + (nodes.size - df + 0.5) / (df + 0.5)) * specificity;
          }
          if (phrase) score += weight * 2;
        }
        if (score) {
          scores.set(node.skill_id, score);
          ranked.push({skill: node, score, matched_fields: matched.sort(compare)});
        }
      }
      // Match Python's lexical-first reranking; an association never creates a hit.
      for (const row of ranked) {
        let association = 0;
        for (const id of neighbors.get(row.skill.skill_id)) {
          association += (scores.get(id) || 0) / Math.max(1, neighbors.get(id).size);
        }
        row.score = Math.round((0.55 * row.score + 0.45 * association) * 1e6) / 1e6;
      }
      ranked.sort((a, b) => b.score - a.score || compare(a.skill.skill_id, b.skill.skill_id));
      return {schema_version: SCHEMA, graph_build_id: snapshot.graph_build_id,
        results: ranked.slice(0, limit), truncated: ranked.length > limit, external_side_effects: false};
    }

    function getNeighbors(skillId, limit = 3) {
      if (!nodes.has(skillId) || !Number.isInteger(limit) || limit < 1 || limit > 50) throw new Error('无效的关联查询');
      const edges = incident.get(skillId).map(edge => ({edge, id: edge.source === skillId ? edge.target : edge.source}));
      edges.sort((a, b) => compare(a.id, b.id) || compare(a.edge.relation_type, b.edge.relation_type) ||
        compare(a.edge.source, b.edge.source) || compare(a.edge.target, b.edge.target));
      const seen = new Set(), results = [];
      for (const {edge, id} of edges) {
        if (seen.has(id)) continue;
        seen.add(id);
        const claims = [...pairs.get(JSON.stringify([skillId, id].sort(compare)))].sort((a, b) =>
          compare(a.source, b.source) || compare(a.target, b.target) || compare(a.relation_type, b.relation_type));
        const logical = new Set(claims.map(claim => JSON.stringify(claim.relation_type === 'prerequisite' ?
          [claim.target, claim.source, 'ordered_dependency'] : claim.relation_type === 'extension' ?
          [claim.source, claim.target, 'ordered_dependency'] : [...[claim.source, claim.target].sort(compare), 'combinable'])));
        const ambiguity = logical.size <= 1 ? {present: false, status: 'none'} : {
          present: true, status: 'pending_owner_review',
          candidate_relation_types: [...new Set(claims.map(claim => claim.relation_type))].sort(compare),
          candidate_edges: claims, selected_relation_authoritative: false,
        };
        results.push({skill: nodes.get(id), depth: 1, via_edge: edge, ambiguity});
        if (results.length > limit) break;
      }
      return {schema_version: SCHEMA, graph_build_id: snapshot.graph_build_id, seed_skill_id: skillId,
        results: results.slice(0, limit), truncated: results.length > limit,
        knowledge_association_only: true, external_side_effects: false};
    }
    return {searchSkills, getNeighbors};
  }

  async function openIndex(snapshot, expectedBuild) {
    await verifySnapshot(snapshot, expectedBuild);
    return createIndex(snapshot);
  }
  window.P2SSkillGraph = {openIndex};
  const root = document.getElementById('chat-router');
  if (!root) return;
  const input = document.getElementById('chat-input'), send = document.getElementById('chat-send');
  const messages = document.getElementById('chat-messages'), resultStatus = document.getElementById('chat-result-status');
  const receipt = document.getElementById('chat-snapshot-receipt'), retry = document.getElementById('chat-retry');
  const suggestions = [...root.querySelectorAll('.chat-suggestions .chat-sug-btn')];
  const fieldLabels = {title: '标题', skill_id: 'Skill ID', algorithm_summary: '算法摘要', inputs: '输入数据', outputs: '输出结果'};
  const relationLabels = {prerequisite: '前置知识', extension: '延伸方法', combinable: '可组合方法'};
  let index = null;
  let reloadRequired = false;
  const element = (tag, text, className) => {
    const node = document.createElement(tag);
    if (text !== undefined) node.textContent = text;
    if (className) node.className = className;
    return node;
  };
  const skillLink = (skillId, title, fragment = '') => {
    const link = element('a', title);
    link.href = root.dataset.nav + 'skills/' + encodeURIComponent(skillId) + '.html' + fragment;
    return link;
  };
  function detailRow(list, label, value) {
    list.appendChild(element('dt', label));
    const description = element('dd');
    if (typeof value === 'string') description.textContent = value;
    else description.appendChild(value);
    list.appendChild(description);
  }
  function renderResult(row) {
    const skill = row.skill, article = element('article', undefined, 'chat-result');
    article.dataset.skillId = skill.skill_id;
    article.dataset.evidenceContract = 'paper2skills.statement.v1';
    article.dataset.statementId = 'chat:' + skill.skill_id + ':preview';
    article.dataset.evidenceType = 'example';
    article.dataset.evidenceStatus = 'awaiting_enterprise_validation';
    article.dataset.evidenceSurface = 'chat-preview';
    const heading = element('h2');
    heading.appendChild(skillLink(skill.skill_id, skill.title));
    article.appendChild(heading);
    article.appendChild(element('p', skill.domain_dir, 'chat-result-domain'));
    article.appendChild(element('p', skill.algorithm_summary, 'chat-result-description'));
    article.appendChild(element('p', '原卡摘录 · 其中的目标或效果数字待核验，不是本次检索的验证结果。', 'chat-result-boundary'));
    const details = element('details', undefined, 'chat-result-explanation');
    const summary = element('summary', '为什么推荐');
    summary.setAttribute('aria-label', '为什么推荐：' + skill.title);
    details.appendChild(summary);
    const list = element('dl');
    detailRow(list, '实际命中', row.matched_fields.map(field => fieldLabels[field]).join('、'));
    detailRow(list, '排序方式', '词法匹配与知识关联重排；排序分数不是置信度，也不证明适用性。');
    for (const [field, label] of [['inputs', '输入数据'], ['outputs', '输出结果']]) {
      if (skill[field].length) {
        const items = element('ul');
        skill[field].forEach(value => items.appendChild(element('li', value)));
        const sourceItem = element('li');
        sourceItem.appendChild(skillLink(skill.skill_id, '查看方法卡中的提取内容', field === 'inputs' ? '#s-inputs' : '#s-outputs'));
        items.appendChild(sourceItem);
        detailRow(list, label + '（节选）', items);
      } else detailRow(list, label, '未提取到条目，不表示原卡没有要求；请核对原卡与代码。');
    }
    const source = element('div', skill.source_path, 'chat-source-path');
    source.appendChild(document.createTextNode(' '));
    source.appendChild(skillLink(skill.skill_id, '查看方法卡'));
    detailRow(list, '原卡来源', source);
    const evidence = element('div');
    const counts = skill.commercial_claim_count || 0, verified = skill.verified_commercial_claim_count || 0;
    evidence.appendChild(element('p', counts ? '量化商业声明：' + counts + ' 项；有核验元数据：' + verified + ' 项。' : '未登记量化商业声明。'));
    evidence.appendChild(element('p', '商业证据状态：' + skill.commercial_claim_status + ' · ' + skill.commercial_evidence_grade));
    evidence.appendChild(element('p', '保留待验证不等于已验证。当前检索不执行分析，也不核验商业效果。'));
    detailRow(list, '商业证据边界', evidence);
    const neighborhood = index.getNeighbors(skill.skill_id, 3);
    const links = element('div');
    links.appendChild(element('p', '以下为一跳知识关联片段，不是执行步骤；未展示的关系不在此处判断。'));
    for (const neighbor of neighborhood.results) {
      const item = element('div', undefined, 'chat-relation');
      item.appendChild(skillLink(neighbor.skill.skill_id, neighbor.skill.title, '#s-relations'));
      const claims = neighbor.ambiguity.present ? neighbor.ambiguity.candidate_edges : [neighbor.via_edge];
      for (const edge of claims) {
        item.appendChild(element('p', edge.source + (edge.directed ? ' → ' : ' ↔ ') + edge.target + ' · ' + relationLabels[edge.relation_type]));
        const declarations = element('p', '声明来源：');
        edge.declared_by.forEach((id, position) => {
          if (position) declarations.appendChild(document.createTextNode('、'));
          declarations.appendChild(skillLink(id, id, '#s-relations'));
        });
        declarations.appendChild(document.createTextNode(' · ' + edge.source_locator));
        item.appendChild(declarations);
      }
      item.appendChild(element('p', neighbor.ambiguity.present ?
        '同一对方法存在多种关系声明，待复核；未选择权威关系。' : '当前关联未检测到多种逻辑声明；不等于适用性已验证。', 'chat-relation-status'));
      links.appendChild(item);
    }
    if (!neighborhood.results.length) links.appendChild(element('p', '当前快照未列出一跳关联。'));
    if (neighborhood.truncated) links.appendChild(element('p', '仅展示 3 项关联，其他关联未展开。'));
    detailRow(list, '关系与歧义', links);
    details.appendChild(list);
    article.appendChild(details);
    return article;
  }
  function routeQuery() {
    if (!index) return;
    messages.replaceChildren();
    try {
      const result = index.searchSkills(input.value, {limit: 6});
      resultStatus.textContent = result.results.length ? '匹配到 ' + result.results.length + ' 项方法' +
        (result.truncated ? '，仅展示前 6 项。' : '。') : '未找到匹配方法。尝试缩短关键词，或更换业务术语。';
      result.results.forEach(row => messages.appendChild(renderResult(row)));
    } catch (error) {
      messages.replaceChildren();
      resultStatus.textContent = error.message;
    }
  }
  async function loadGraph() {
    index = null;
    reloadRequired = false;
    retry.textContent = '重新加载图谱';
    [input, send, ...suggestions].forEach(control => { control.disabled = true; });
    messages.replaceChildren();
    receipt.textContent = '';
    retry.hidden = true;
    retry.disabled = true;
    resultStatus.textContent = '正在加载并校验图谱快照…';
    root.setAttribute('aria-busy', 'true');
    try {
      const response = await fetch(root.dataset.graphUrl, {cache: 'no-cache', signal: AbortSignal.timeout(15000)});
      if (!response.ok) {
        reloadRequired = response.status === 404;
        throw new Error('图谱加载失败（HTTP ' + response.status + '）');
      }
      const snapshot = await response.json();
      try { index = await openIndex(snapshot, root.dataset.graphBuildId); }
      catch (error) { reloadRequired = true; throw error; }
      receipt.textContent = '快照 ' + snapshot.graph_build_id + ' · 构建时间 ' + snapshot.generated_at + ' · 内容 SHA-256 ' + snapshot.content_sha256;
      [input, send, ...suggestions].forEach(control => { control.disabled = false; });
      if (!input.value.trim()) input.value = suggestions[0].textContent;
      routeQuery();
    } catch (error) {
      retry.textContent = reloadRequired ? '刷新页面' : '重新加载图谱';
      resultStatus.textContent = error.message + '。未使用旧索引，请' + retry.textContent + '。';
      retry.hidden = false;
      retry.disabled = false;
    } finally {
      root.setAttribute('aria-busy', 'false');
    }
  }
  send.addEventListener('click', routeQuery);
  input.addEventListener('keydown', event => {
    if (event.key === 'Enter' && !event.shiftKey && !event.isComposing && event.keyCode !== 229) {
      event.preventDefault();
      routeQuery();
    }
  });
  suggestions.forEach(button => button.addEventListener('click', () => { input.value = button.textContent; routeQuery(); }));
  retry.addEventListener('click', () => reloadRequired ? window.location.reload() : loadGraph());
  loadGraph();
})();
""".replace("__CASE_FOLD__", json.dumps(casefold, ensure_ascii=True, separators=(",", ":"))).replace(
        "__UNASSIGNED__", "".join(unassigned)
    ).replace("__NODE_FIELDS__", json.dumps(sorted(AGENT_NODE_FIELDS))).replace(
        "__EDGE_FIELDS__", json.dumps(sorted(RUNTIME_EDGE_FIELDS))
    )


def build_search_js() -> str:
    return r"""
(function(){
  const input = document.getElementById('global-search');
  const box   = document.getElementById('search-results');
  if (!input || !box || !window.PLAYBOOK_DATA) return;
  const skills = window.PLAYBOOK_DATA.skills || [];

  function applyFilters(list) {
    const diff  = (document.getElementById('filter-diff')  || {}).value || '';
    const roi   = (document.getElementById('filter-roi')   || {}).value || '';
    const dom   = (document.getElementById('filter-domain') || {}).value || '';
    return list.filter(s => {
      if (dom  && s.domain_dir !== dom) return false;
      if (diff && s.difficulty !== diff) return false;
      if (roi) {
        const lv = parseInt((s.difficulty || '').replace(/\D+/g, ''), 10) || 3;
        if (roi === 'easy'   && lv > 2) return false;
        if (roi === 'medium' && lv !== 3) return false;
        if (roi === 'hard'   && lv < 4) return false;
      }
      return true;
    });
  }

  function doSearch() {
    const q = input.value.trim().toLowerCase();
    if (q.length < 2) { box.classList.add('hidden'); box.innerHTML = ''; return; }
    let hits = skills.filter(s =>
      [s.skill_id, s.title, s.domain_dir,
       (s.tags||[]).join(' '), (s.topics||[]).join(' '),
       s.algorithm_summary, s.problem_solved, s.roi_figure
      ].join(' ').toLowerCase().includes(q)
    );
    hits = applyFilters(hits).slice(0, 24);
    const nodes = window.PLAYBOOK_DATA.biz_nodes || [];
    const nodeHits = nodes.filter(n =>
      [n.id, n.name, n.domain_name, n.question, n.deliver, n.owner].join(' ').toLowerCase().includes(q)
    ).slice(0, 6);
    const nodeBoundary = '业务节点预览只列标注计数，不证明该节点的覆盖率、成熟度或商业效果。';
    const nodeHtml = nodeHits.length
      ? '<p class="search-group-label">业务节点</p>' + nodeHits.map(n =>
          `<a class="result" href="${rootPrefix()}business/${esc(n.id)}.html" ` +
          `data-evidence-contract="paper2skills.statement.v1" ` +
          `data-statement-id="search:node:${esc(n.id)}:preview" ` +
          `data-evidence-type="fact" ` +
          `data-evidence-status="verified" ` +
          `data-evidence-surface="search-preview" ` +
          `title="来源：config/skill_biz_map.yaml｜适用边界：${esc(nodeBoundary)}">` +
          `<strong>${esc(n.id)} ${esc(n.name)}</strong>` +
          `<br><span>${esc(n.domain_name || '')} · 主归属 ${n.primary_count} · 辅 ${n.secondary_count}</span>` +
          `<small class="search-evidence-status">标注计数 · 非效果证明</small></a>`).join('')
      : '';
    box.innerHTML = nodeHtml + hits.map(s => {
      const source = `${s.path || ('skills/' + s.skill_id + '.md')}#business-value`;
      const boundary = '搜索预览只复述待验证的 Skill 业务映射，不证明根因、ROI 或客户结果。';
      return `<a class="result" href="${rootPrefix()}skills/${esc(s.skill_id)}.html" ` +
        `data-evidence-contract="paper2skills.statement.v1" ` +
        `data-statement-id="search:${esc(s.skill_id)}:preview" ` +
        `data-evidence-type="example" ` +
        `data-evidence-status="awaiting_enterprise_validation" ` +
        `data-evidence-surface="search-preview" ` +
        `title="来源：${esc(source)}｜适用边界：${esc(boundary)}">` +
        `<strong>${esc(s.title)}</strong>` +
        `<br><span>${esc(s.domain_dir)}` +
        `${s.roi_figure ? ' · ' + esc(s.roi_figure) : ''}` +
        `${s.difficulty ? ' · ' + esc(s.difficulty) : ''}</span>` +
        `<small class="search-evidence-status">示例 · 待企业数据验证</small></a>`;
    }).join('') || '<p class="muted" style="padding:12px">无结果</p>';
    box.classList.remove('hidden');
  }

  input.addEventListener('input', doSearch);
  ['filter-diff','filter-roi','filter-domain'].forEach(id => {
    const el = document.getElementById(id);
    if (el) el.addEventListener('change', doSearch);
  });
  document.addEventListener('click', e => {
    if (e.target !== input && !box.contains(e.target)) box.classList.add('hidden');
  });
  function rootPrefix() {
    // 从页面自己的样式表 href 反推根前缀：每页都是 `{nav}assets/style.css`，
    // 所以这个前缀就是该页到站点根的相对深度。
    // 旧实现写死目录清单（skills/domains/topics/…），新增 /business/ 等一级目录后
    // 清单不会自动更新——从那些页面点搜索结果会指到 business/business/XX.html。
    const l = document.querySelector('link[rel="stylesheet"]');
    const h = l ? (l.getAttribute('href') || '') : '';
    const i = h.indexOf('assets/style.css');
    if (i >= 0) return h.slice(0, i);
    const p = location.pathname;
    return (p.includes('/skills/') || p.includes('/domains/') || p.includes('/topics/') ||
            p.includes('/workflows/') || p.includes('/playbooks/') || p.includes('/graph/') ||
            p.includes('/business/') || p.includes('/roles/') || p.includes('/value-stream/')) ? '../' : '';
  }
  function esc(s) {
    return String(s||'').replace(/[&<>"']/g, c =>
      ({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;',"'":'&#39;'}[c]));
  }
})();
""".strip()

