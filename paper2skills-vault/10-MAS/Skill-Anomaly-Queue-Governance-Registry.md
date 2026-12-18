---
title: Anomaly Queue Governance Registry — 异常队列治理台账
doc_type: knowledge
module: 10-MAS
topic: anomaly-queue-governance-registry
status: stable
created: 2026-12-18
updated: 2026-12-18
owner: self
source: arxiv:2609.32516
roadmap_phase: phase4
expert_seats:
  - MGT-002
  - AGT-002
evidence_status: method_only_pending_fixture
---

# Skill Card: Anomaly Queue Governance Registry — 异常队列治理台账

> **论文**：REFINE: A Resilient Evolution Framework for Intelligent Enterprise Alert Triage in Security Operations Centers（arXiv v1 2026-09-26，cs.CR，17 页，Baidu Inc. + East China Normal University；arxiv-meta.txt 无 comment/journal_ref，**不声称任何录用 venue**）
> **arXiv**：2609.32516 | **桥梁**：10-MAS ↔ 21-合规决策 ↔ 12-ML基础 | **席位**：`MGT-002`, `AGT-002` | **槽位**：`SKILL-MGT-002-04`（异常队列类型分派，并入跨席仲裁包字段）
> **反直觉来源**：松开约束门以后 accuracy 反而更高——Table 4 多数消融档能买到 ≥Full（最高 0.807 vs 0.763），而 recall 全部掉到 1.0 以下；去掉全部机制时迭代成功率从 1.000 塌到 0.377、feasibility 归零，只去掉多轮反思＋recall 门那一档 feasibility 也只剩 0.333。把 REFINE 的门事后套到 ACE 候选池，Phishing 直接无可行候选（feasibility 0.000）。准确率可以用漏派买来，台账必须把这条买路写死。
> **业务桥**：母婴出事的队列（Listing 违规、账户健康、履约超时、异常订单）共用同一个控制结构：候选规则 → 硬约束门 → 部署后双触发再演进 → 无可行版本回落人工。治理要的是版本化与回执，不是又一张看板。

## ① 算法原理

### 核心思想（实证锚点）

台账单元是版本化的处置规则，不是日志行。处置只有两态且代价不对称：escalate（转人工）与 dismiss（自动关闭）——原文 "a missed threat (FN) means an ongoing intrusion goes undetected; an unclosed false positive (FP) merely stays in the human queue"（Introduction p.2），因此目标写成 `max Accuracy(S) s.t. Recall(S) = 1.0`（Eq.1，p.2）：零漏派是**约束**而不是权重项，且同一约束同时挂在采样优先级、批级门与发布门三处（Evolution Loop p.3–4）——文本空间里单次编辑就让 recall 离散跳变，惩罚权重不可标定。标签为真实工业 SOC 分析师日常处置结论，Devo n=100 / Dtest n=150 严格时间切分（Setup p.4，Dtest 样本量另见 p.11 Table 8）：四场景演进集 recall 全为 1.0，NTLM-Hash accuracy 由 0.217 升至 0.907 而 recall 仍为 1.0，换 Kimi-K2.6 复现 0.220→0.983 且四场景 3/3 运行 recall=1.0（Table 5 p.7）。

### 数学直觉

版本谱系是树不是列表：批级接受要求 recall 不降且至少一项指标严格提升；每个父本最多被选 κ=2 次，超限强制换谱系；全局按 (recall, accuracy) 做 Pareto 择优。死支判据是「批内满分、全局塌陷」——Table 9（p.12）：node2/3 在 5 样本 batch 上 acc 1.0，全演进集只有 0.21–0.22，被 node0 支配；acc 0.94 的 node5 因 recall 0.875 被门剔除，Sbest 取 node7（0.91 / 1.00）。无可行版本时门返回 null、整批路由回人工队列（p.4）：回落代价是自动化率下降，永远不是漏派。

### 关键假设与迁移

- **双触发升级**：已自动关闭项抽样审查命中漏派＝安全硬触发（"post-hoc detection after the safety line has been crossed"，p.4）；在线准确率／接管率超出滚动基线 2 个标准差＝时效软触发（Supplementary p.10）。两档 SLA 时钟与责任人不同，但必须落到同一条重建流水线。
- **整窗重建而非累积例外**（"REFINE therefore adopts re-sampling rather than accumulation"，p.4）：改派与复核的历史锚点带时效戳、可整体作废，否则台账被旧裁定锁死。
- **跨席分歧是口径差异不是标注噪声**（p.10）：仲裁包按「各席结论＋各自引用的规则版本＋命中约束档」提交，裁决依据硬约束＋全局 Pareto，而非多数投票。规则版本按 Core principles / Triage strategy / Empirical lessons / Edge cases 四段固定字段存，关闭类处置必须附风险排除链——载体体积决定可审计性：REFINE Skill 4,108–7,586 token vs ACE 累加 playbook 18,026–58,070 token（2.9×–12.3×，Table 6 p.7）。

证据边界：本卡只交付方法半件——队列/类型/SLA 规则版本化、分派与改派日志、超时双触发、结果回执与复盘、跨席仲裁包字段的机制层。D-60 §3 原始证据与 Sage fixture 前置未解除；论文部署范围明写「同一告警类型一次部署」（Threat Model p.10），跨队列合并台账属本项目外推；recall=1.0 不跨时成立（Host-Process 测试窗掉到 0.807，自演进基线仅 0.49–0.58）。本卡不表示 MGT-002／AGT-002 席位已胜任，也不表示 SKILL-MGT-002-04 的 P0 缺口已闭合，不得以卡片数量占位。

实测锚点：Table 4 消融档 accuracy 最高 0.807 反而高于 Full 档 0.763，代价是 recall 全部掉到 1.0 以下；去掉全部机制时迭代成功率从 1.000 塌到 0.377、feasibility 归零，只去掉多轮反思＋recall 门那一档 feasibility 也只剩 0.333；把 REFINE 的门事后套到 ACE 候选池，Phishing 直接无可行候选（feasibility 0.000）。

## ② 母婴出海应用案例

### 场景1：账户健康与 Listing 违规队列的版本化分派

- **业务问题**：绩效通知、Listing 违规与账户健康告警挤在同一队列，自动关闭与转人工没有统一 SLA，也没记下「当时用的是哪一版规则」；一次误关闭在平台侧可直接升级成下架或停售。
- **预期产出**：按队列类型登记 SLA 时钟与规则版本号，超龄项自动改派并留下 from／to 与 age 证据；自动关闭类回执必须带风险排除链，跨席分歧按仲裁包（各席结论＋引用规则版本＋命中约束档）收敛为一个组织级口径，而不是留下两个互相打架的判例。
- **三轨验证**：成本是规则版本化与抽样审查的人力；合规上产出带范围、版本与证据的发布结果与可售判断，即复售／放行结论绑定规则版本与回执；风险是 recall=1.0 只在演进窗成立，换季或新类目须整窗重建而非追加例外条款。

### 场景2：履约超时与异常订单队列的回落门

- **业务问题**：清关卡壳、末端超时、异常退款订单混在一个队列里，规则越改越多、改派责任与时限说不清；夜间值班为压处理量批量关闭，漏掉真正必须转人工的单。
- **预期产出**：队列项→处置谓词→约束档三级台账，积压与漏派分开计量、不合成单一准确率；夜间自动关闭项按抽样审查回读，命中漏派即触发硬升级并把该规则版本退回重建；无可行规则版本的队列一律整批转人工，并把可售判断推迟到重建窗口完成后。
- **三轨验证**：成本是抽样审查配额与重演进窗口；合规上给出版本化的「谁批准、哪版规则、是否漏派」链条；风险是标签口径来自本店历史处置结论，换站点或换类目要重新标定仲裁基准，不能沿用旧阈值。

## ③ 代码模板

```python
KAPPA, Z_BAND = 2, 2.0  # per-parent selection cap / rolling-baseline band (paper p.5, supp. p.10)
SLA_H = {"listing": 24, "order": 48, "fulfil": 12}  # 队列类型 -> SLA 时钟（业务假设参数）
# (id, queue_type, risk, evidence, truth, age_h); truth 1=必须转人工 0=可自动关闭
ROWS = [("e01","listing","high","complete",1,6), ("e02","listing","low","complete",0,3), ("e03","order","low","partial",1,30), ("e04","order","high","partial",0,10),
        ("e05","listing","low","partial",0,40), ("e06","fulfil","low","complete",0,5), ("e07","fulfil","low","partial",1,20), ("e08","order","low","complete",0,8),
        ("e09","fulfil","high","partial",0,30), ("e10","listing","high","complete",0,12), ("e11","order","high","partial",0,9), ("e12","fulfil","low","complete",0,2)]
ITEMS = [dict(zip(("id","type","risk","evidence","truth","age_h"), r)) for r in ROWS]
BATCH = [i for i in ITEMS if i["id"] in ("e02","e05","e06","e08","e12")]  # |B|=5, 批内无正类
RULES = {"V0": lambda i: False,  # 全局初始化：几乎全部转人工
         "V1": lambda i: i["risk"] == "low" and i["evidence"] == "complete",
         "V2": lambda i: i["risk"] == "low",  # 可信链收得太紧（Table 9 node1 形状）
         "V6": lambda i: not ((i["risk"] == "high" and i["evidence"] == "complete") or (i["type"] == "fulfil" and i["evidence"] == "partial")),
         "V8": lambda i: True}  # 整批自动关闭（Table 9 node2/3 形状）
def score(rows, d):  # fn=漏派（破坏硬约束），fp=误派（只在人工队列积压）
    pos = [i for i in rows if i["truth"] == 1]; neg = [i for i in rows if i["truth"] == 0]
    tp = [i["id"] for i in pos if not d(i)]; fn = [i["id"] for i in pos if d(i)]; fp = [i["id"] for i in neg if not d(i)]; tn = [i["id"] for i in neg if d(i)]
    return {"acc": (len(tp)+len(tn))/len(rows), "recall": 1.0 if not pos else len(tp)/len(pos),
            "misses": sorted(fn), "backlog": sorted(fp), "vacuous": not pos}  # 空正类批：recall 门空转
def dominated_by(a, pool):  # Pareto dominance on (recall, acc) over the global window
    return next((o["id"] for o in pool if o["id"] != a["id"] and o["g"]["recall"] >= a["g"]["recall"] and o["g"]["acc"] >= a["g"]["acc"]
                 and (o["g"]["recall"] > a["g"]["recall"] or o["g"]["acc"] > a["g"]["acc"])), None)
def build_ledger():  # 版本表：parent_version / batch_gate_passed / select_count / dominated_by
    sel = {"V0": 1, "V1": KAPPA}  # 父本 V1 选满 kappa=2 -> 只能回 V0 重扩（Table 9 node1 封顶）
    nodes = [{"id": c, "parent": p, "select_count": sel.get(c, 0), "parent_capped": sel.get(p, 0) >= KAPPA, "b": score(BATCH, RULES[c]), "g": score(ITEMS, RULES[c])}
             for c, p in (("V0", None), ("V1", "V0"), ("V2", "V1"), ("V6", "V1"), ("V8", "V1"))]
    for n in nodes:  # 批级门 = recall 1.0 内取 batch acc；全局被支配即死支
        n["batch_gate_passed"] = n["b"]["recall"] == 1.0; n["dominated_by"] = dominated_by(n, nodes)
        n["lineage_dead"] = n["batch_gate_passed"] and bool(n["dominated_by"])
    return nodes
def pick_sbest(nodes):  # 门只过滤，不用 accuracy 换 recall（node5 acc 0.94 / recall 0.875 被剔）
    feas = [n for n in nodes if n["g"]["recall"] == 1.0 and not n["g"]["vacuous"]]
    if not feas: return None, {"event": "no_feasible_rule", "routed_to_human": len(ITEMS), "cost": "reduced_automation_never_missed_recall"}
    best = max(feas, key=lambda n: (n["g"]["acc"], n["id"]))
    return best["id"], {"event": "deploy", "rule_version": best["id"], "acc": round(best["g"]["acc"], 3)}
def dispatch_log(rid):  # 分派与改派日志：自动关闭 / 入队转人 / 超 SLA 改派上级
    d, closed, queued, re_ = RULES[rid], [], [], []
    for i in ITEMS:
        (closed if d(i) else queued).append(i["id"])
        if not d(i) and i["age_h"] > SLA_H[i["type"]]: re_.append((i["id"], "AGT-002", "MGT-002", i["age_h"]))
    return closed, queued, re_
def safety_trigger(hits): return "safety_re_evolve" if hits else "none"  # 抽样命中漏派=硬触发
def timing_trigger(now, rolling):  # 在线准确率越出滚动基线 2σ = 软触发（提前重演进）
    mu = sum(rolling)/len(rolling); sd = (sum((x-mu)**2 for x in rolling)/len(rolling))**0.5
    return "timing_re_evolve" if sd and abs(now-mu) > Z_BAND*sd else "none"
def receipt_ok(r):  # 结果回执四段固定字段；关闭类处置必须带风险排除链
    if any(not r.get(p) for p in ("core_principles","triage_strategy","empirical_lessons","edge_cases")): return False
    return bool(r.get("exclusion_chain")) if r["disposition"] == "dismiss" else True
def arbitrate(packs):  # 跨席仲裁包：先按命中约束档过滤，再按全局 acc，不按多数投票
    return sorted([p for p in packs if p["recall"] == 1.0] or packs, key=lambda p: (-p["acc"], p["seat"]))[0]["seat"]
nodes = build_ledger(); by = {n["id"]: n for n in nodes}
assert by["V8"]["b"]["acc"] == 1.0 and by["V8"]["b"]["vacuous"] and by["V8"]["lineage_dead"] and by["V8"]["dominated_by"] == "V6"  # 批内满分、全局被支配
assert by["V2"]["lineage_dead"] and by["V2"]["dominated_by"] == "V1" and by["V2"]["parent_capped"]  # 父本选满 kappa 即封顶
sbest, deploy = pick_sbest(nodes)  # 高精度不可行支被门剔：acc 0.75 > 0.583 但 recall 2/3
assert sbest == "V1" and deploy["acc"] == round(7/12, 3) and by["V6"]["g"]["acc"] > by["V1"]["g"]["acc"] and by["V6"]["g"]["misses"] == ["e03"]
assert by["V1"]["g"]["backlog"] == ["e04","e05","e09","e10","e11"] and by["V1"]["g"]["misses"] == []  # 可行支只积压、零漏派
closed, queued, re_ = dispatch_log("V1"); assert len(closed)+len(queued) == len(ITEMS) and "e01" in queued and "e02" in closed and [r[0] for r in re_] == ["e05","e07","e09"]
sbest2, fb = pick_sbest([n for n in nodes if n["id"] in ("V6", "V2")])  # 无可行版本 -> 整批回落人工
assert sbest2 is None and fb["routed_to_human"] == len(ITEMS) and fb["cost"] == "reduced_automation_never_missed_recall"
assert safety_trigger(["e07"]) == "safety_re_evolve" and safety_trigger([]) == "none" and timing_trigger(0.537, [0.91,0.90,0.92,0.89]) == "timing_re_evolve" and timing_trigger(0.905, [0.91,0.90,0.92,0.89]) == "none"  # 两档触发各有方向
base = {"core_principles": "零漏派优先", "triage_strategy": "低危且证据齐全可关闭", "empirical_lessons": "partial 证据链是漏派主因", "edge_cases": "新来源需整窗重采样"}
assert receipt_ok(dict(base, disposition="escalate")) and not receipt_ok(dict(base, disposition="dismiss")) and receipt_ok(dict(base, disposition="dismiss", exclusion_chain=["非高危类目"]))
assert not receipt_ok({k: v for k, v in base.items() if k != "edge_cases"} | {"disposition": "escalate"})  # 四段缺一即退回
packs = [{"seat": "AGT-019", "recall": by["V6"]["g"]["recall"], "acc": by["V6"]["g"]["acc"]}, {"seat": "AGT-027", "recall": by["V6"]["g"]["recall"], "acc": by["V6"]["g"]["acc"]},
         {"seat": "MGT-002", "recall": by["V1"]["g"]["recall"], "acc": by["V1"]["g"]["acc"]}]
assert arbitrate(packs) == "MGT-002" and arbitrate(packs[:2]) == "AGT-019"  # 少数席持可行版本胜出，不是 2:1 多数
print(f"[✓] 异常队列治理台账 硬约束门控、超时改派与双触发升级自检通过 sbest={sbest} acc={by[sbest]['g']['acc']:.3f} recall={by[sbest]['g']['recall']:.3f} dead={[n['id'] for n in nodes if n['lineage_dead']]} fallback_routed={fb['routed_to_human']}")
```

## ④ 技能关联

- **前置/可组合**：[[Skill-Constraint-Registry-Boundary-Governance-Engine]] 提供约束与边界的带外权威注册表（本卡版本表的输入），[[Skill-Compliance-Violation-Auto-Escalation]] 是本卡 escalate 档的执行侧。
- **延伸技能**：[[Skill-Rule-Sinking-Governance-Decision-Gate]]：哪些队列处置可从人工判例下沉为规则版本由该门判定，本卡登记下沉后的版本与回执。
- **延伸技能**：[[Skill-Data-Drift-Detection]] 提供时效触发所需的滚动基线与 2σ 越界读数；[[Skill-Quality-Account-Event-Governance-Ledger]] 承接命中漏派的安全触发事件与改派记录。

## ⑤ 商业价值评估

- **ROI 预估（业务假设，非生产事实）**：少一次误关闭导致的下架／停售、少一次夜间批量关闭漏掉必须转人工的订单，即可覆盖规则版本化与抽样审查的接入成本；更大价值是把「哪一版规则、谁批准、是否超 SLA、是否漏派」变成给定台账即可复算的判据，而不是靠值班个人记忆。论文 token 体积、recall／accuracy 与 1000 次单样本推理预算均为 SOC 离线实验口径，不得换算成店铺人力节省或 GMV 收益。
- **实施难度**：⭐⭐⭐⭐☆；主要成本在队列类型与 SLA 的结构化、处置结论留痕、抽样审查配额与整窗重演进流水线，不在门控逻辑本身。
- **优先级**：⭐⭐⭐⭐☆；涉及下架、停售、资金冻结与账号健康的队列优先，纯内部低危提醒可先只落版本表、不建改派时钟。

证据边界：本卡 ROI 全部为 BUSINESS_ASSUMPTION，② 两个场景与 `SLA_H`／`Z_BAND` 阈值均为本项目构造，论文实验对象是 SOC 告警而非电商队列；本卡只交付方法半件，D-60 §3 原始证据与 Sage fixture 前置未解除，不代表 MGT-002／AGT-002 席位已胜任，不代表 SKILL-MGT-002-04 的 P0 缺口已闭合，亦不得以卡片数量占位。
