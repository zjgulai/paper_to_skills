"""3+50 数字专家画布全景分类视图生成器（/experts/index.html）."""
import html
import json
import pathlib
import re
from typing import Dict, List, Set


def _extract_expert_seats_from_md(vault_dir: pathlib.Path) -> Dict[str, List[str]]:
    """从卡片 frontmatter 的 expert_seats 字段读取显式席位绑定."""
    seat_to_skills: Dict[str, List[str]] = {}
    # rglob 顺序随文件系统而变（Linux ext4 与 macOS APFS 不同），会让席位->卡片
    # 列表顺序不确定，进而改变 playbook 字节与 release 摘要
    for md in sorted(vault_dir.rglob("Skill-*.md")):
        if md.parent.name == "00-知识库-Skill卡片":
            continue
        try:
            head = md.read_text(encoding="utf-8", errors="replace")[:1200]
        except OSError:
            continue
        m = re.search(r"^expert_seats:\s*\[([^\]]+)\]", head, re.M)
        if m:
            seats = [s.strip().strip("'\"") for s in m.group(1).split(",") if s.strip()]
        else:
            block = re.search(r"^expert_seats:\s*\n((?:[ \t]+-[ \t]*[^\n]+\n?)+)", head, re.M)
            if not block:
                continue
            seats = [
                line.split("-", 1)[1].strip().strip("'\"")
                for line in block.group(1).splitlines()
                if line.strip().startswith("-")
            ]
        for seat in seats:
            seat_to_skills.setdefault(seat, []).append(md.stem)
    return seat_to_skills


def _canvas_chain_tags(seat: str) -> List[str]:
    """返回席位在三宝经营网络画布上的主链与共用节点标签."""
    if seat == "MGT-001":
        return ["C-010 经营治理", "跨主链统筹"]
    if seat == "MGT-002":
        return ["C-010 经营治理", "跨主链统筹", "C-040 口径与数据", "C-050 经验候选"]
    if seat == "MGT-003":
        return ["C-010 经营治理", "跨主链统筹", "C-007/008 原始依据", "C-055/056 使用与变化"]
    num = int(seat.split("-")[1]) if "-" in seat and seat.split("-")[1].isdigit() else 0
    tags: List[str] = []
    if 1 <= num <= 5:
        tags.append("C-010 经营治理")
        if num == 2:
            tags.append("C-011 共同能力")
        if num == 3:
            tags.append("C-040 口径与数据")
        if num == 4:
            tags.append("C-017 承接资格")
        if num == 5:
            tags.append("C-007/008 原始依据")
    elif 6 <= num <= 13:
        tags.extend(["新品链", "C-050 经验候选"])
        if num == 13:
            tags.append("C-054 阶段验证")
    elif 14 <= num <= 20:
        tags.extend(["新品链", "持续链 · 履约交付"])
    elif num in (24, 25, 28):
        tags.extend(["新市场链", "持续链"])
    elif 21 <= num <= 39:
        tags.append("持续链")
        if num in (21, 35):
            tags.append("C-040 口径与数据")
        if num == 31:
            tags.append("C-053 制作支持")
    elif 40 <= num <= 44:
        tags.extend(["C-010 经营治理", "财务风控合规", "C-007/008 原始依据"])
    elif 45 <= num <= 50:
        tags.extend(["C-011 共同能力", "C-051 知识维护", "C-053 制作支持"])
        if num in (45, 46):
            tags.append("C-040 口径与数据")
        if num == 48:
            tags.extend(["C-050 经验候选", "C-055/056 使用与变化"])
        if num == 50:
            tags.append("C-016 权限边界")
    return tags


def render_experts_index_page(
    config_dir: pathlib.Path,
    vault_dir: pathlib.Path,
    biz_axis: dict,
    skill_title_fn,
    skill_href_fn,
) -> str:
    """渲染 3+50 数字专家全景分类页主体 HTML."""
    experts_file = config_dir / "orgmap_experts_3plus50.json"
    data = json.loads(experts_file.read_text(encoding="utf-8"))
    experts = data.get("experts", [])

    # 1. 建立 biz_node -> lead_agt / contrib_agt 索引
    node_lead: Dict[str, str] = {}
    node_contrib: Dict[str, List[str]] = {}
    raw_nodes = biz_axis.get("nodes") or []
    nodes_iter = raw_nodes.values() if isinstance(raw_nodes, dict) else raw_nodes
    for node in nodes_iter:
        nid = node.get("id")
        if not nid:
            continue
        if node.get("lead_agt"):
            node_lead[nid] = node["lead_agt"]
        if node.get("contrib_agt"):
            node_contrib[nid] = list(node["contrib_agt"])

    # 2. 从真值表归集每个席位的主归属 / 兜底 / 协同 Skill
    seat_primary: Dict[str, Set[str]] = {}
    seat_contrib: Dict[str, Set[str]] = {}
    for sid, rec in (biz_axis.get("skills") or {}).items():
        bp = rec.get("biz_primary")
        rf = rec.get("role_fallback_agt")
        if bp and bp in node_lead:
            seat_primary.setdefault(node_lead[bp], set()).add(sid)
        if rf:
            seat_primary.setdefault(rf, set()).add(sid)
        for c_agt in node_contrib.get(bp or "", []):
            seat_contrib.setdefault(c_agt, set()).add(sid)

    # 3. 叠加卡片 frontmatter 的 expert_seats 显式绑定
    explicit = _extract_expert_seats_from_md(vault_dir)
    for seat, sids in explicit.items():
        seat_primary.setdefault(seat, set()).update(sids)

    mgt_cards = []
    agt_cards = []
    covered_count = 0
    saturated_count = 0

    for ex in experts:
        seat = ex["seat_id"]
        prim = sorted(seat_primary.get(seat, set()))
        contrib = sorted(seat_contrib.get(seat, set()) - set(prim))
        if prim or contrib:
            covered_count += 1
        target_duties = max(len(ex.get("skills", [])), 1)
        is_saturated = len(prim) >= target_duties
        if is_saturated:
            saturated_count += 1

        skill_pills = "".join(
            f"<a class='bz-chip' href='{html.escape(skill_href_fn(s))}'>"
            f"{html.escape(skill_title_fn(s))}</a>"
            for s in prim[:12]
        )
        if len(prim) > 12:
            skill_pills += f"<span class='bz-chip muted'>+{len(prim) - 12} 项主归属</span>"
        if not prim and contrib:
            skill_pills = "".join(
                f"<a class='bz-chip' href='{html.escape(skill_href_fn(s))}'>"
                f"{html.escape(skill_title_fn(s))} (协同)</a>"
                for s in contrib[:6]
            )
        if not skill_pills:
            skill_pills = "<span class='muted'>待补充专属 Skill</span>"

        duty_tags = " · ".join(html.escape(sk.get("name", "")) for sk in ex.get("skills", []))
        chain_tags = _canvas_chain_tags(seat)
        if is_saturated:
            sat_badge = (
                f"<span class='bz-chip' style='background:var(--green-bg);border-color:var(--line-strong);color:var(--green-dark);'>"
                f"职责满配 ({len(prim)}/{target_duties})</span>"
            )
            sat_tag = "职责满配"
        else:
            sat_badge = (
                f"<span class='bz-chip' style='background:var(--amber-bg);border-color:var(--amber-line);color:var(--amber-dark);'>"
                f"深化中 ({len(prim)}/{target_duties})</span>"
            )
            sat_tag = "深化中"
        chain_pills = sat_badge + "".join(
            f"<span class='bz-chip' style='background:var(--accent-bg);border-color:var(--line-accent);'>{html.escape(t)}</span>"
            for t in chain_tags
        )
        data_chains = html.escape("|".join(chain_tags + [sat_tag]))
        search_blob = html.escape(
            " ".join([seat, ex.get("nickname", ""), ex.get("title", ""), ex.get("mission", ""), duty_tags] + prim[:20]).lower()
        )
        block = (
            f"<div class='card expert-seat-card' data-chains='{data_chains}' data-search='{search_blob}' style='margin-bottom:14px;padding:16px;'>"
            f"<div style='display:flex;justify-content:space-between;align-items:baseline;gap:12px;flex-wrap:wrap;'>"
            f"<div><strong><code>{html.escape(seat)}</code> {html.escape(ex.get('nickname', ''))}</strong>"
            f" — <span class='muted'>{html.escape(ex.get('title', ''))}</span></div>"
            f"<div class='muted'>主/专属 Skill: <b>{len(prim)}</b> · 协同: {len(contrib)}</div>"
            f"</div>"
            f"<div class='bz-chips' style='margin:6px 0 4px;'>{chain_pills}</div>"
            f"<p style='margin:6px 0 8px;font-size:13px;'>{html.escape(ex.get('mission', ''))}</p>"
            f"<div class='muted' style='font-size:12px;margin-bottom:8px;'>职责能力：{duty_tags}</div>"
            f"<div class='bz-chips'>{skill_pills}</div>"
            f"</div>"
        )
        if ex.get("role_kind") == "MGT":
            mgt_cards.append(block)
        else:
            agt_cards.append(block)

    header = (
        f"<h1>3+50 数字专家业务全景分类</h1>"
        f"<p class='page-lead'>对齐 <code>native.sagegogo.com</code> 正方形经营网络画布（<code>MGT-001..003</code> + <code>AGT-001..050</code>），"
        f"当前已覆盖 <b>{covered_count} / {len(experts)}</b> 位数字专家，其中职责满配席位 <b>{saturated_count} / {len(experts)}</b>。"
        f" <a href='../roles/index.html'>查看责任节点视图 →</a></p>"
    )
    filter_bar = (
        "<div id='expert-chain-filters' style='display:flex;gap:8px;flex-wrap:wrap;margin:12px 0 18px;align-items:center;'>"
        "<input id='expert-search-input' type='search' placeholder='搜索席位号 / 花名 / 职责 / Skill…' "
        "style='padding:5px 10px;border:1px solid var(--line-strong);border-radius:var(--r-sm);font-size:13px;min-width:220px;' />"
        "<button type='button' class='bz-chip expert-filter-btn' data-chain='ALL' style='cursor:pointer;font-weight:600;'>全部</button>"
        "<button type='button' class='bz-chip expert-filter-btn' data-chain='新品链' style='cursor:pointer;'>新品链</button>"
        "<button type='button' class='bz-chip expert-filter-btn' data-chain='持续链' style='cursor:pointer;'>持续链</button>"
        "<button type='button' class='bz-chip expert-filter-btn' data-chain='新市场链' style='cursor:pointer;'>新市场链</button>"
        "<button type='button' class='bz-chip expert-filter-btn' data-chain='C-010 经营治理' style='cursor:pointer;'>C-010 经营治理</button>"
        "<button type='button' class='bz-chip expert-filter-btn' data-chain='C-011 共同能力' style='cursor:pointer;'>C-011 共同能力</button>"
        "<button type='button' class='bz-chip expert-filter-btn' data-chain='职责满配' style='cursor:pointer;'>职责满配</button>"
        "<button type='button' class='bz-chip expert-filter-btn' data-chain='深化中' style='cursor:pointer;'>深化中</button>"
        "<span id='expert-filter-count' class='muted' style='font-size:12px;margin-left:6px;'></span>"
        "</div>"
        "<script>(function(){"
        "var btns=document.querySelectorAll('.expert-filter-btn');"
        "var inp=document.getElementById('expert-search-input');"
        "var cards=document.querySelectorAll('.expert-seat-card');"
        "var cnt=document.getElementById('expert-filter-count');"
        "var curChain='ALL';"
        "function apply(){var shown=0;var q=(inp&&inp.value?inp.value.trim().toLowerCase():'');"
        "cards.forEach(function(c){var tags=c.getAttribute('data-chains')||'';"
        "var sb=c.getAttribute('data-search')||'';"
        "var okChain=(curChain==='ALL')||(tags.indexOf(curChain)!==-1);"
        "var okQ=(!q)||(sb.indexOf(q)!==-1);"
        "var ok=okChain&&okQ;"
        "c.style.display=ok?'':'none';if(ok)shown++;});"
        "if(cnt)cnt.textContent='当前显示 '+shown+' / '+cards.length+' 席';}"
        "btns.forEach(function(b){b.addEventListener('click',function(){curChain=b.getAttribute('data-chain');apply();});});"
        "if(inp)inp.addEventListener('input',apply);"
        "apply();})();</script>"
    )
    canvas_matrix = (
        "<div id='canvas-mechanism-matrix' style='display:grid;grid-template-columns:repeat(auto-fit,minmax(230px,1fr));gap:10px;margin:14px 0;'>"
        "<div class='card expert-filter-btn' data-chain='新品链' style='padding:12px;cursor:pointer;'>"
        "<strong>新品价值主链</strong><div class='muted' style='font-size:12px;margin-top:4px;'>洞察立项 → 工业/结构/软硬研发 → 试产与首批交付（AGT-006..020）</div></div>"
        "<div class='card expert-filter-btn' data-chain='持续链' style='padding:12px;cursor:pointer;'>"
        "<strong>持续经营主链</strong><div class='muted' style='font-size:12px;margin-top:4px;'>Amazon/独立站经营 → 内容投放 → 售前售后与会员共创（AGT-021..039）</div></div>"
        "<div class='card expert-filter-btn' data-chain='新市场链' style='padding:12px;cursor:pointer;'>"
        "<strong>新市场拓展主链</strong><div class='muted' style='font-size:12px;margin-top:4px;'>新平台/B2B 渠道进入 · 多语种术语与文化语境适配（AGT-024/025/028）</div></div>"
        "<div class='card expert-filter-btn' data-chain='C-010 经营治理' style='padding:12px;cursor:pointer;'>"
        "<strong>C-010 经营治理与红线</strong><div class='muted' style='font-size:12px;margin-top:4px;'>组合取舍 · 止损与自涉回避 · 现金跑道与审计节拍（MGT-001..003 / AGT-001..005 / 040..044）</div></div>"
        "<div class='card expert-filter-btn' data-chain='C-040 口径与数据' style='padding:12px;cursor:pointer;'>"
        "<strong>C-040 / C-007-008 口径与依据</strong><div class='muted' style='font-size:12px;margin-top:4px;'>统一单位经济 · 反事实增量评估 · 原始结算单对账（MGT-002/003 / AGT-003/021/035/045/046）</div></div>"
        "<div class='card expert-filter-btn' data-chain='C-050 经验候选' style='padding:12px;cursor:pointer;'>"
        "<strong>C-050..056 知识与能力闭环</strong><div class='muted' style='font-size:12px;margin-top:4px;'>候选隔离晋升 · 制作(C-053) · 验证(C-054) · 漂移审计(C-055/056) · 权限/资格(C-016/017)</div></div>"
        "</div>"
    )
    return (
        header
        + canvas_matrix
        + filter_bar
        + "<h2>一、管理层经营治理（3 席 · 画布 C-010）</h2>"
        + "".join(mgt_cards)
        + "<h2>二、专业数字专家矩阵（50 席 · 三条价值主链与共用能力）</h2>"
        + "".join(agt_cards)
    )
