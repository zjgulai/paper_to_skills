"""#6 第一步：建 500 条分层抽检样本 + 独立的盲评素材。

- 分层：按 (方法域 × lane) 分层，低置信（<0.6）全取；
- **盲评素材**只放"卡名 + ① 节选"，**不放当前裁决结论**（避免锚定）；
- 当前结论另存"truth"文件，供独立复核结论与之比对。
"""
import collections
import json
import pathlib
import random
import re
import sys

ROOT = pathlib.Path("/Users/pray/project/paper_to_skills")
CFG = ROOT / "paper2skills-skills/playbook-generator/scripts/config"
sys.path.insert(0, str(ROOT / "paper2skills-skills/playbook-generator/scripts"))
import build_playbook as BP  # noqa: E402
import yaml  # noqa: E402

V = ROOT / "paper2skills-vault"
MAP = CFG / "skill_biz_map.yaml"
data = yaml.safe_load(MAP.read_text(encoding="utf-8"))
recs = [dict(v, skill_id=k) for k, v in data["skills"].items()]
print("地图记录数 =", len(recs))

# 业务节点目录（盲评者要从中选）
cat = yaml.safe_load((CFG / "biz_nodes_catalog.yaml").read_text(encoding="utf-8"))
nodes = {}
def walk(o):
    if isinstance(o, dict):
        if "id" in o and "deliver" in o:          # 目录节点
            nodes[o["id"]] = {"name": o.get("name", ""), "domain": o.get("domain_name", ""),
                              "deliver": o.get("deliver", "")}
        for v in o.values():
            walk(v)
    elif isinstance(o, list):
        for v in o:
            walk(v)
walk(cat["nodes"] if isinstance(cat, dict) and "nodes" in cat else cat)
print("节点目录 =", len(nodes))


def algo_excerpt(sid):
    p = [x for x in V.rglob(sid + ".md") if "00-知识库" not in str(x)]
    if not p:
        return ""
    t = p[0].read_text(encoding="utf-8", errors="replace")
    sec = BP.section_map(BP.parse_frontmatter(t)[1]).get("algorithm", "")
    plain = re.sub(r"[#>*`$\\{}\[\]]", "", sec)
    return re.sub(r"\s+", " ", plain).strip()[:900]


# 分层：domain × lane；低置信全取，其余按层配额随机取
by_stratum = collections.defaultdict(list)
low_conf = []
for r in recs:
    sid = r.get("skill_id") or r.get("id") or r.get("card")
    lane = r.get("lane", "?")
    dom = (r.get("method_domain") or r.get("domain") or "?")
    conf = r.get("confidence")
    item = {"id": sid, "domain": dom, "lane": lane, "confidence": conf,
            "primary": r.get("biz_primary"), "secondary": r.get("biz_secondary") or [],
            "label_source": r.get("label_source")}
    by_stratum[(dom, lane)].append(item)
    if isinstance(conf, (int, float)) and conf < 0.6:
        low_conf.append(item)

rng = random.Random(20261003)
sample, seen = [], set()
for it in low_conf:                       # 低置信全取
    sample.append(it); seen.add(it["id"])
quota = max(1, (500 - len(sample)) // max(1, len(by_stratum)))
for k, items in sorted(by_stratum.items()):
    pool = [x for x in items if x["id"] not in seen]
    rng.shuffle(pool)
    for it in pool[:quota]:
        sample.append(it); seen.add(it["id"])
# 不足 500 就按剩余随机补
rest = [x for x in recs if (x.get("skill_id") or x.get("id")) not in seen]
rng.shuffle(rest)
while len(sample) < 500 and rest:
    it = rest.pop()
    sample.append({"id": it.get("skill_id"), "domain": it.get("method_domain", "?"),
                   "lane": it.get("lane"), "confidence": it.get("confidence"),
                   "primary": it.get("biz_primary"), "secondary": it.get("biz_secondary") or [],
                   "label_source": it.get("label_source")})

blind, truth = [], {}
for s in sample:
    blind.append({"id": s["id"], "domain": s["domain"], "algo": algo_excerpt(s["id"])})
    truth[s["id"]] = {"primary": s["primary"], "secondary": s["secondary"],
                      "lane": s["lane"], "confidence": s["confidence"], "domain": s["domain"]}

b = ROOT / "artifacts/p2-exit-blind-sample-2026-10-03.json"
t = ROOT / "artifacts/p2-exit-truth-2026-10-03.json"
b.write_text(json.dumps({"注": "盲评素材：只给卡名与 ① 节选，不给当前裁决结论",
                         "节点目录": nodes, "count": len(blind), "items": blind},
                        ensure_ascii=False, indent=1), encoding="utf-8")
t.write_text(json.dumps({"注": "当前裁决结论（比对用，盲评者不得见）", "count": len(truth), "items": truth},
                        ensure_ascii=False, indent=1), encoding="utf-8")
print("抽样 %d 条（低置信 %d 条全取；层数 %d）→ %s / %s" % (len(blind), len(low_conf), len(by_stratum), b.name, t.name))
print("分层样例：", list(by_stratum)[:6])
