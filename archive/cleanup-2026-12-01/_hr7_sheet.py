"""#5 结账产物：把 HR-7 的 12 项「画像分散」落成裁定表（含建议，但不改任何配置）。

差分器已把「可派生的视图」算出来（索引没有节点字段，能派生的是"覆盖哪些业务节点＝成员主节点的并集"）；
它报的 12 项不是缺陷，而是"主导域不占优"的画像观察。本表给出建议归属与理由，供将来决定是否加 primary_domain 字段。
"""
import json
import pathlib

ROOT = pathlib.Path("/Users/pray/project/paper_to_skills")
sem = json.load(open("/tmp/hr7_sem.json"))
sem["risk_events"] = json.load(open("/tmp/hr7_events.json"))["risk_events"]
SHEET = {
    "asin-traffic-drop": ("CO", "流量下跌的首个交付物是「渠道侧的流量诊断与恢复动作」，广告只是其中一路来源（AD 5 与 CO 4 仅差 1）"),
    "tariff-fx-risk": ("TP", "关税/汇率的交付物是成本与现金影响测算，落「交易到利润与现金」（SA 3 与 CO 3 并列，但交付物属财务口径）"),
    "dtc-seo-geo-visibility": ("CO", "DTC 站内可见性的交付物是渠道内的曝光与转化改善，广告投放是配合手段"),
    "fba-storage-fee-surge": ("TP", "仓储费飙升的交付物是费用归因与利润影响（TP 4 与 SA 4 并列，但交付物属财务口径）"),
    "logistics-fulfillment-exception": ("SA", "履约异常的交付物是供给与交付侧的处置（SA 5 > OL 4），OL 侧是受影响方而非责任方"),
    "logistics-compliance-esg-risk": ("SA", "物流合规/ESG 的交付物是「能否合规交付」的判断，与 DG 分类、保税账册同族（SA-10）"),
}
AGENT_SHEET = {
    "agent-voc-decoder": ("IO", "VOC 解码的交付物是需求证据与问题地图（洞察到产品创新），category 自述即 VOC 分析"),
    "agent-sku-tag-scanner": ("IO", "标签质量扫描的交付物是商品资料/标签的可用性判断（IO-07）"),
    "agent-return-analyzer": ("OL", "退货根因分析的交付物是售后与忠诚侧的处置建议（OL 9 占绝对多数）"),
    "agent-cold-start-advisor": ("SA", "冷启动顾问的交付物是选品与首单供给方案（SA 9）"),
    "agent-video-content-mas": ("AD", "视频内容的交付物是渠道投放素材（AD 5）"),
    "agent-growth-diagnostics": ("AD", "增长诊断的交付物是投放与增长的诊断报告（AD 5，占 12 条中的 42%）"),
}

rows = []
for e in sem.get("risk_events", {}).get("cross_domain_events", []):
    name = e.get("event") or e.get("name") or "?"
    doms = e.get("domains", {})
    rec, why = SHEET.get(name, (None, "未给建议（人工看）"))
    rows.append({"kind": "risk_event", "name": name, "domains": doms,
                 "current_share": round(doms.get(rec, 0) / max(1, sum(doms.values())), 3) if rec else None,
                 "suggested_primary": rec, "why": why})
for a in sem.get("agents_data", {}).get("multi_domain_agents", []):
    name = a["agent"]
    doms = a["domains"]
    rec, why = AGENT_SHEET.get(name, (None, "未给建议（人工看）"))
    rows.append({"kind": "agent", "name": name, "category": a.get("category"), "domains": doms,
                 "current_share": round(doms.get(rec, 0) / max(1, sum(doms.values())), 3) if rec else None,
                 "suggested_primary": rec, "why": why})

out = ROOT / "artifacts/hr7-semantic-portrait-sheet-2026-10-03.json"
out.write_text(json.dumps({
    "rule": "这 12 项不是缺陷：跨域/多域覆盖本身合法，工具按设计不自动改。本表给建议归属（按 HR-9 交付物口径），"
            "供将来决定是否引入 primary_domain 字段；未获批前不改 risk_events_ontology.yaml / agents_data.py。",
    "basis": "artifacts/… 由 derive_biz_fields.py --index risk_events --index agents_data 现算（成员主节点的并集）",
    "items": rows,
}, ensure_ascii=False, indent=1), encoding="utf-8")
print("已写出", out, "共 %d 项" % len(rows))
for r in rows:
    print("   %-8s %-34s 建议主域=%s（当前占比 %s）  %s" % (r["kind"], r["name"], r["suggested_primary"], r["current_share"], r["why"][:40]))
