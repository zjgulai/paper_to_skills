---
title: Agent-Human Handoff Competency Eligibility Gate — 人机承接资格门
doc_type: knowledge
module: 10-MAS
topic: agent-human-handoff-competency-eligibility-gate
status: stable
created: 2026-12-05
updated: 2026-12-18
owner: self
source: arxiv:2506.03102
roadmap_phase: phase4
expert_seats:
  - AGT-004
  - AGT-002
---

# Skill Card: Agent-Human Handoff Competency Eligibility Gate — 人机承接资格门

> **论文**：Designing Algorithmic Delegates: The Role of Indistinguishability in Human-AI Handoff (2025)
> **arXiv**：2506.03102 | **桥梁**: 10-MAS ↔ 16-智能体工程 | **画布机制**: `C-017 承接资格` | **席位**: `AGT-004`, `AGT-002` | **R38 补强**：资格判定之后补 Lead/Worker 协作拓扑与交接契约（见 ① R38 补强节／③ 契约代码）
> **反直觉来源**：最优“可委托 Agent”可能显著优于最优“独立 Agent”，但最优委托设计在一般情况下是组合困难问题。
> **业务桥**：母婴跨境组织不能只问“AI 能不能做”，而要按可观察任务类别判断“该类任务该由人、Agent 还是双人复核承接”。

---

## ① 算法原理

### 核心思想

人类无法看到任务的全部隐藏变量，只能按可观察特征把任务归类。承接资格门把任务实例映射到类别，再按类别比较人、Agent、人机复核的期望成功率与事故成本；只有在该类别内证据满足阈值时，才允许交接。

### 数学直觉

设任务 `x` 被观察为类别 `g(x)=c`，执行者 `a` 在类别 `c` 上的错误率为 `e(a,c)`，事故成本为 `L(c)`，交接摩擦成本为 `h(a,c)`。选择：

`a* = argmin_a e(a,c)·L(c) + h(a,c)`

资格不是全局分数，而是类别条件分数。若样本不足或事故成本超过授权等级，输出 `HUMAN_REVIEW`，不是默认交给 Agent。

### 关键假设与迁移

- 任务类别必须由可观察字段定义，不能依赖不可见的“模型感觉自己会”。
- 每类任务需要最低样本量与近期有效期，避免用陈旧成功率授权。
- 思想来自人机委托与算法决策边界研究，迁移到母婴跨境用于解决“AI 做了但没人对承接资格负责”的组织空白。

### R38 补强（U-14）：资格判定只是半件——Lead/Worker 协作拓扑与交接契约

`decide()` 输出的是一个 `AUTO / HUMAN_REVIEW` 标签，标签本身不会把活儿交出去。缺交接契约时的典型失效是：门判了 `HUMAN_REVIEW`，工单落到某个人的收件箱，至于**谁 Lead、Agent 还做不做、复核要带什么、超时升到哪、错了怎么退**，全靠群里一问一答临时决定——出事故时只能还原出“我们聊过”，还原不出“谁把什么交给了谁”。本项把交付物从“判定标签”收紧成“结构化交接件”（非自由互聊），五要素缺一不可：

| 契约要素 | 口径 | 为什么必须是字段而不是聊天 |
|---|---|---|
| **Lead / Worker 拓扑** | Lead 由决定推导：`AUTO` → Agent 做 Lead、`senior_human` 做抽检 Worker；`HUMAN_REVIEW` → 人做 Lead 签字、Agent 做只出草稿的 Worker。现场不得自选 Lead，Lead 不得同时出现在自己的 Worker 名单里（③ 拿名单与推导表**逐位等值**比对，任何偏离都记 `LEAD_MISMATCH` / `WORKER_TOPOLOGY_MISMATCH`，没有「差不多就行」的余地） | 签字席位与执行席位分离才叫交接；同人双岗等于把复核写进自己的作业里 |
| **交接产物清单** | 每类决定给最小产物集，缺任一件即拒收：`AUTO` 要 `input_snapshot / model_version / decision_log / rollback_target`，`HUMAN_REVIEW` 要 `input_snapshot / agent_draft / evidence_refs / risk_note / review_slot` | “记得带上”在下一班就丢；产物清单决定复核人能不能独立判断，而不是只能信 Agent 的自述 |
| **复核支持** | 复核席位按类别固定（敏感件走 `compliance`、其余走 `senior_human`）＋ 复核窗口小时数 ＋ **证据条数下限**（敏感件 3 条 / 普通件 2 条），下限看的是条数不是“有附件” | 复核席位若可由承接方指定，敏感文案就回到自己批自己 |
| **升级路径** | `trigger + target + sla_h`，目标席位按任务类别预先写死（`sensitive_claim→compliance`、`high_cash→supply_lead`、`routine→ops_lead`） | 现场把敏感件升给同级熟人，等于把资格门换成关系门 |
| **回退路径** | `target_state / owner / max_age_h` 三件齐全，且 `owner` 必须落在本拓扑（Lead 或 Worker）内 | `AUTO` 没有可退回的状态与责任人，就不该被自动放行 |

与论文口径的咬合：`arXiv:2506.03102` 的不可区分性讲的是委托人只能按**可观察特征**判断 delegate 能否替自己——交接件就是那份可观察面，只在群里约定过的委托，样本再多也进不了 `stats`。形式上把原来的交接摩擦项 `h(a,c)` 从常数改成契约完备性的函数：`h(a,c) = h0 + Σk πk · 1[要素 k 缺失]`，于是缺产物、缺独立复核、缺回退目标的 `AUTO` 在期望损失上直接输给 `HUMAN_REVIEW`——“先建件再放行”不是流程洁癖，而是 `argmin` 的一部分。

fail-closed 纪律三条：schema 缺字段一律先返回 `MISSING_FIELD:*` 并停止后续判定（半份契约无从继续判）；决定必须与 `decide()` 现算结果一致，事后手写 `AUTO` 记 `DECISION_NOT_FROM_GATE`；① 语义层里存在但本卡 ③ 尚未产出的 `HUMAN_ONLY` lane **不配默认拓扑**，一律 `UNKNOWN_DECISION` 拒——给不可达分支配一张表，只会让人以为它已经能用。

## ② 母婴出海应用案例

### 场景1：婴儿用品合规文案改写交接

- **业务问题**：Listing 文案 Agent 对普通描述准确率高，但涉及“防窒息、治疗、抗菌”等敏感词时错误成本极高，不能按全局准确率放行。
- **数据要求**：文案类目、敏感词命中、历史人工改写结果、平台驳回记录、任务量。
- **预期产出**：按任务类别输出 `AUTO / HUMAN_REVIEW / HUMAN_ONLY` 和承接人资格。
- **三轨验证**：成本是增加类别统计；合规上避免医疗化宣称；风险是类别过粗会误放敏感样本，敏感词类别必须单独建桶。

### 场景2：大促库存调拨决策交接

- **业务问题**：常规补货可由 Agent 建议，但断码婴儿鞋在 Prime Day 前的跨仓调拨一旦失误会直接断货或积压。
- **数据要求**：SKU 生命周期、库存周转、活动节点、预测置信度、历史调拨效果。
- **预期产出**：高不确定或高现金占用任务自动升级给供应链负责人，普通任务保留 Agent 建议。
- **三轨验证**：成本是复核队列占用；合规上避免平台承诺时效失真；风险是过度升级造成瓶颈，需要每周回看误升级率。

### 场景3（R38 补强 / U-14）：敏感文案工单的 Lead/Worker 交接

- **业务问题**：场景1 判出“防窒息宣称”文案属 `sensitive_claim → HUMAN_REVIEW`，但结论落进品类运营的收件箱之后，实际执行仍是 Listing Agent 直接改稿上线、运营事后补点头。**资格门给对了结论，交接件没给，结论被拓扑吃掉了**——判定记录在工单上写着“人工复核”，线上那次改动却是 Agent 独自完成的。
- **数据要求**：工单号、资格门输出与理由（`gate_reason`）、Lead 席位与 Worker 名单、Agent 草稿 diff、命中词与法规条款引用（`evidence_refs`）、复核席位与复核窗口小时数、回退目标状态（改稿前的 Listing 快照）。
- **预期产出**：一张可校验的交接件——Lead = 高级文案席（`senior_human`），Worker = 文案 Agent（只出草稿、无线上写权限），复核 = `compliance` 席位 24 小时窗口、至少 3 条证据，升级目标写死 `compliance`，回退目标为改稿前快照。缺 `agent_draft` 或证据不足即拒收，工单退回 Agent 侧补件，而不是退回“没人负责”。
- **三轨验证**：成本是每张交接工单多 5 个字段，其中 Lead / Worker / 升级目标 / 回退目标全部由 ③ 的 `build_contract` 从资格门输出生成，人只核对产物清单与证据条数；合规上“谁批的、凭什么批、批不过怎么退”成为一条可导出记录，平台问询不必靠聊天记录重建；风险是复核席位成瓶颈与**表单化**——`evidence_count` 由提交方自填时校验会绿而复核是假的，故证据下限按复核席位分档、复核席位不得由承接方指定，并每周回看“绿件占比”是否逼近 100%。

## ③ 代码模板

```python
CATEGORY_RULES = [
    ("sensitive_claim", lambda x: x["sensitive_claim"]),
    ("high_cash", lambda x: x["cash_at_risk"] >= 10000),
    ("routine", lambda x: True),
]
AUTHORITY = {"agent": 3000, "senior_human": 20000}

def categorize(task):
    return next(name for name, rule in CATEGORY_RULES if rule(task))

def decide(task, stats):
    cat = categorize(task)
    s = stats.get(cat, {"n": 0, "agent_error": 1.0, "review_error": 0.2})
    if s["n"] < 5:
        return cat, "HUMAN_REVIEW", "样本不足"
    expected_agent = s["agent_error"] * task["cash_at_risk"]
    if task["cash_at_risk"] > AUTHORITY["agent"] or cat == "sensitive_claim":
        return cat, "HUMAN_REVIEW", "越权或高敏感类别"
    if expected_agent <= 150 and s["agent_error"] <= 0.08:
        return cat, "AUTO", "类别内低期望损失"
    return cat, "HUMAN_REVIEW", "期望损失超过自动阈值"

stats = {
    "routine": {"n": 20, "agent_error": 0.04, "review_error": 0.02},
    "high_cash": {"n": 12, "agent_error": 0.10, "review_error": 0.03},
}
tasks = [
    {"sensitive_claim": False, "cash_at_risk": 800},
    {"sensitive_claim": True, "cash_at_risk": 300},
    {"sensitive_claim": False, "cash_at_risk": 15000},
]
expected = [("routine", "AUTO"), ("sensitive_claim", "HUMAN_REVIEW"), ("high_cash", "HUMAN_REVIEW")]
for task, exp in zip(tasks, expected):
    cat, decision, reason = decide(task, stats)
    assert (cat, decision) == exp, (cat, decision, exp)
    print(f"{cat}: {decision} — {reason}")
print("[✓] 人机承接资格门测试通过")

# ── R38 补强 ①（U-14 · 席位 AGT-004）：Lead/Worker 协作拓扑与交接契约 ──────────────────
# 上方 decide() 只回答「这类任务能不能自动承接」，没回答「谁是 Lead、谁是 Worker、交接带哪些
# 产物、谁复核、出事升到哪 / 退回哪」。缺这一层，资格门只是 ticket 上的一个标签，人和 Agent
# 仍靠自由聊天接力——出了事故说不清「谁把什么交给了谁」。交接件按 schema 校验，缺字段即拒。

CONTRACT_FIELDS = ("task_id", "category", "decision", "lead", "workers",
                   "artifacts", "review", "escalation", "rollback")

# 拓扑由承接决定推导，现场不得自选 Lead：Lead 是对结果签字的席位，Worker 只交付产物。
# HUMAN_ONLY 在 ① 的语义层存在，但 decide() 目前不产出该 lane，故不给可达不到的分支配拓扑表，
# 一律走 UNKNOWN_DECISION 拒判（fail-closed，而不是顺手给个默认拓扑放行）。
TOPOLOGY = {
    "AUTO": {"lead": "agent", "workers": ("senior_human",)},          # Agent 执行，人做抽检查
    "HUMAN_REVIEW": {"lead": "senior_human", "workers": ("agent",)},   # Agent 出草稿，人定稿并签字
}

# 最小交接产物清单：写「记得带上」等于没带，缺任一件即不可交接
MIN_ARTIFACTS = {
    "AUTO": ("input_snapshot", "model_version", "decision_log", "rollback_target"),
    "HUMAN_REVIEW": ("input_snapshot", "agent_draft", "evidence_refs", "risk_note", "review_slot"),
}

# 复核支持按复核席位给 SLA；min_evidence 是复核人手上证据条数下限，不是「有附件」
REVIEW_SLA = {"senior_human": {"window_h": 4, "min_evidence": 2},
              "compliance": {"window_h": 24, "min_evidence": 3}}

# 升级目标按任务类别固定，防止现场把敏感件升给同级熟人
ESCALATION_TARGET = {"sensitive_claim": "compliance",
                     "high_cash": "supply_lead",
                     "routine": "ops_lead"}
ESCALATION_TRIGGER = {"sensitive_claim": "复核超时或二次敏感命中",
                      "high_cash": "现金敞口或时效承诺变动",
                      "routine": "期望损失超过自动阈值"}
# 回退件必须答出「退回哪个状态、谁负责退、多久内必须能退」，缺一即不许自动放行
ROLLBACK_REQUIRED = ("target_state", "owner", "max_age_h")


def reviewer_for(cat):
    """敏感声明类换独立复核席位，其余走高级人工——复核席位不能是承接执行的那一方。"""
    return "compliance" if cat == "sensitive_claim" else "senior_human"


def build_contract(task_id, task, stats, artifacts, evidence_count):
    """生成交接件：Lead / Worker / 复核席位 / 升级目标全部由资格门输出推导，不接受调用方覆写。"""
    cat, decision, reason = decide(task, stats)
    reviewer = reviewer_for(cat)
    sla = REVIEW_SLA[reviewer]
    lead = TOPOLOGY[decision]["lead"]
    return {
        "task_id": task_id,
        "category": cat,
        "decision": decision,
        "gate_reason": reason,
        "lead": lead,
        "workers": list(TOPOLOGY[decision]["workers"]),
        "artifacts": sorted(artifacts),
        "review": {"reviewer": reviewer, "window_h": sla["window_h"],
                   "min_evidence": sla["min_evidence"], "evidence_count": evidence_count},
        "escalation": {"trigger": ESCALATION_TRIGGER[cat], "target": ESCALATION_TARGET[cat],
                       "sla_h": sla["window_h"]},
        "rollback": {"target_state": "pre_dispatch" if decision == "AUTO" else "draft_v1",
                     "owner": lead, "max_age_h": 24},
    }


def validate_contract(contract, task, stats):
    """交接契约校验，返回违规清单（空 = 允许交接）。缺字段先返回：半份契约无从继续判定。"""
    missing_fields = [f for f in CONTRACT_FIELDS if f not in contract]
    if missing_fields:
        return ["MISSING_FIELD:" + f for f in missing_fields]
    v = []
    cat, decision = contract["category"], contract["decision"]
    # 决定必须是资格门现算结果，不接受事后手写 AUTO 放行
    exp_cat, exp_decision, _ = decide(task, stats)
    if (cat, decision) != (exp_cat, exp_decision):
        v.append("DECISION_NOT_FROM_GATE")
    topo = TOPOLOGY.get(decision)
    if topo is None:
        v.append("UNKNOWN_DECISION")
    else:
        if contract["lead"] != topo["lead"]:
            v.append("LEAD_MISMATCH")
        if list(contract["workers"]) != list(topo["workers"]):
            v.append("WORKER_TOPOLOGY_MISMATCH")
        if decision == "AUTO":
            for key in ROLLBACK_REQUIRED:
                if not contract["rollback"].get(key):
                    v.append("ROLLBACK_INCOMPLETE:" + key)
    gap = sorted(set(MIN_ARTIFACTS.get(decision, ())) - set(contract["artifacts"]))
    if gap:
        v.append("ARTIFACTS_INCOMPLETE:" + ",".join(gap))
    rv = contract["review"]
    if rv.get("reviewer") != reviewer_for(cat):
        v.append("REVIEWER_NOT_INDEPENDENT")
    if rv.get("evidence_count", 0) < rv.get("min_evidence", 0):
        v.append("REVIEW_EVIDENCE_SHORTFALL")
    if contract["escalation"].get("target") != ESCALATION_TARGET.get(cat):
        v.append("ESCALATION_TARGET_WRONG")
    if contract["rollback"].get("owner") not in [contract["lead"]] + list(contract["workers"]):
        v.append("ROLLBACK_OWNER_OUTSIDE_TOPOLOGY")
    return sorted(v)


# ── R38 fixture（输入 → 期望输出，断言兜底）──────────────────────────────────────────
GOOD_ARTIFACTS = {
    "AUTO": ["rollback_target", "decision_log", "model_version", "input_snapshot"],
    "HUMAN_REVIEW": ["review_slot", "risk_note", "evidence_refs", "agent_draft", "input_snapshot"],
}

# 例 1–3：三张原任务各出一份合规交接件，Lead 随决定翻转，复核席位随类别切换
made = []
for i, task in enumerate(tasks):
    cat, decision, _ = decide(task, stats)
    c = build_contract(f"H-{i + 1}", task, stats, GOOD_ARTIFACTS[decision], 3)
    v = validate_contract(c, task, stats)
    assert v == [], (c["task_id"], v)
    made.append(c)
assert [(c["lead"], tuple(c["workers"])) for c in made] == [
    ("agent", ("senior_human",)), ("senior_human", ("agent",)), ("senior_human", ("agent",))]
assert [c["review"]["reviewer"] for c in made] == ["senior_human", "compliance", "senior_human"]
assert [c["review"]["window_h"] for c in made] == [4, 24, 4]
assert [c["escalation"]["target"] for c in made] == ["ops_lead", "compliance", "supply_lead"]
assert [c["rollback"]["target_state"] for c in made] == ["pre_dispatch", "draft_v1", "draft_v1"]
assert [c["rollback"]["owner"] for c in made] == ["agent", "senior_human", "senior_human"]

# 例 4：自动件漏带 model_version、复核证据只有 1 条（低于 2 条下限）→ 两条违规
t0 = tasks[0]
thin = build_contract("H-4", t0, stats, ["decision_log", "rollback_target", "input_snapshot"], 1)
assert validate_contract(thin, t0, stats) == ["ARTIFACTS_INCOMPLETE:model_version",
                                              "REVIEW_EVIDENCE_SHORTFALL"]

# 例 5：高现金任务被事后手写 AUTO 放行（拓扑与产物都没换）→ 决定来源 + 拓扑 + 产物三处同时报错
t2 = tasks[2]
over = build_contract("H-5", t2, stats, GOOD_ARTIFACTS["HUMAN_REVIEW"], 3)
over["decision"] = "AUTO"
assert validate_contract(over, t2, stats) == [
    "ARTIFACTS_INCOMPLETE:decision_log,model_version,rollback_target",
    "DECISION_NOT_FROM_GATE", "LEAD_MISMATCH", "WORKER_TOPOLOGY_MISMATCH"]

# 例 6：自动件把复核席位写成承接方自己、且没填回退目标 → 复核独立性与回退两条拒判
selfcheck = build_contract("H-6", t0, stats, GOOD_ARTIFACTS["AUTO"], 3)
selfcheck["review"]["reviewer"] = "agent"
selfcheck["rollback"]["target_state"] = ""
assert validate_contract(selfcheck, t0, stats) == ["REVIEWER_NOT_INDEPENDENT",
                                                   "ROLLBACK_INCOMPLETE:target_state"]

# 例 7：schema 缺 review / escalation → 只报缺字段，不拿半份契约继续判
partial = dict(made[2])
del partial["review"], partial["escalation"]
assert validate_contract(partial, tasks[2], stats) == ["MISSING_FIELD:review",
                                                       "MISSING_FIELD:escalation"]

# 例 8：门没判完就建 HUMAN_ONLY 件（本卡 decide() 不产出该 lane）→ 决定来源 + 未知决定
orphan = build_contract("H-8", t2, stats, GOOD_ARTIFACTS["HUMAN_REVIEW"], 3)
orphan["decision"] = "HUMAN_ONLY"
assert validate_contract(orphan, t2, stats) == ["DECISION_NOT_FROM_GATE", "UNKNOWN_DECISION"]

# 例 9：敏感件升给同级熟人、回退责任人写成拓扑外席位 → 升级与回退两条拒判
t1 = tasks[1]
loose = build_contract("H-9", t1, stats, GOOD_ARTIFACTS["HUMAN_REVIEW"], 3)
loose["escalation"]["target"] = "ops_lead"
loose["rollback"]["owner"] = "contractor"
assert validate_contract(loose, t1, stats) == ["ESCALATION_TARGET_WRONG",
                                               "ROLLBACK_OWNER_OUTSIDE_TOPOLOGY"]

print(f"[✓] R38 补强：交接契约 {len(made)} 份合格（"
      + " / ".join(f"{c['decision']}→Lead:{c['lead']}" for c in made)
      + "），6 份破坏件拒判且违规清单逐项咬住")
```

### R38 fixture 样例（输入 → 期望输出）

| 例 | 输入 | 期望输出 |
|---|---|---|
| 1–3 | 原有三张任务（`routine/AUTO`、`sensitive_claim/HUMAN_REVIEW`、`high_cash/HUMAN_REVIEW`）经 `build_contract` 生成交接件 | `validate_contract` 返回 `[]`；Lead 随决定翻转为 `agent / senior_human / senior_human`，复核席位 `senior_human / compliance / senior_human`，窗口 `4 / 24 / 4` 小时，升级目标 `ops_lead / compliance / supply_lead`，回退目标 `pre_dispatch / draft_v1 / draft_v1`（owner 同 Lead） |
| 4 | `AUTO` 件漏带 `model_version`，复核证据只有 1 条（下限 2） | `["ARTIFACTS_INCOMPLETE:model_version", "REVIEW_EVIDENCE_SHORTFALL"]` |
| 5 | 高现金任务事后手写 `decision="AUTO"`（拓扑与产物都没跟着换） | 四条同报：`ARTIFACTS_INCOMPLETE:decision_log,model_version,rollback_target` + `DECISION_NOT_FROM_GATE` + `LEAD_MISMATCH` + `WORKER_TOPOLOGY_MISMATCH` |
| 6 | `AUTO` 件把复核席位写成承接方 `agent`，且 `target_state` 留空 | `["REVIEWER_NOT_INDEPENDENT", "ROLLBACK_INCOMPLETE:target_state"]` |
| 7 | 交接件整体缺 `review` 与 `escalation` 两个键 | `["MISSING_FIELD:review", "MISSING_FIELD:escalation"]`，**不再继续判其他项**（半份契约不产出“看起来通过”的结果） |
| 8 | 门没判完就先建 `HUMAN_ONLY` 件（`decide()` 不产出该 lane） | `["DECISION_NOT_FROM_GATE", "UNKNOWN_DECISION"]` |
| 9 | 敏感件升级目标改成 `ops_lead`、回退 owner 改成拓扑外的 `contractor` | `["ESCALATION_TARGET_WRONG", "ROLLBACK_OWNER_OUTSIDE_TOPOLOGY"]` |

放行判定即 `validate_contract(...) == []`：违规清单非空的交接件不得进入执行队列，退回补件而不是“先做后补”。

### R38 补强复跑记录（U-14 · 席位 `AGT-004`）

- **抽取方式**：把补强后 ③ 的整块代码原样存 `tmp/scratch/r38-u14/card-code-agent-human-handoff-competency-eligibility-gate-u14.py`（与卡内围栏块逐字节相同，抽取后回读比对通过），批次命令 `python3 -I -W error -X hashseed=<1|7|42>`（该写法钉不住哈希盐，见下条），Python 3.12.13。
- **哈希口径如实写**：`-X hashseed=` 与 `-X hash_seed=` 都不是本机 CPython 3.12.13 的哈希开关——未知 `-X` 键只静默落进 `sys._xoptions`（实测 `python3 -I -X hashseed=1 -c "print(hash('probe'))"` 三次各不相同），而 `-I` 又隐含 `-E`（屏蔽环境变量、脚本目录不入 `sys.path`），连 `PYTHONHASHSEED` 都不读，所以原记的「三 seed 复现」实际是三次 str 哈希随机化彼此独立的进程。真定盐写法是去掉 `-I` 走环境变量：`PYTHONHASHSEED=1/7/42 python3 -S -W error <③>`（`-S` 只跳 site、保留 env）。本轮两组各测：随机盐三跑与定盐三跑退出码均 `0`、stderr 0 字节、stdout MD5 同为 `996f20cb88a8e422f2195ce8fed979c2`，结论是**输出与哈希盐无关**而非「三颗种子一致」——③ 全程无内建 `hash()` 调用，集合差集一律 `sorted()` 后输出，`validate_contract` 返回排序清单，`workers` 与产物都是 list/tuple 常量表。
- **三 seed 结果**：退出码 `0 / 0 / 0`，stderr 三段均 0 字节（`-W error` 下无告警），stdout MD5 均为 `996f20cb88a8e422f2195ce8fed979c2`，末行 `[✓] R38 补强：交接契约 3 份合格（…），6 份破坏件拒判且违规清单逐项咬住`。补强前原有的三组 `(cat, decision)` 断言与四行输出**逐字未改**，新增部分只追加在其后，故首四行输出与补强前一致。
- **分支咬住说明（11 个变异体全部被杀，无存活）**：M1 Lead 校验摘掉 → 例 5 失败；M2 产物差集摘掉 → 例 4 / 例 5 失败；M3 复核独立性摘掉 → 例 6 失败；M4 缺字段短路摘掉 → 例 7 直接抛 `KeyError: 'review'`（证明“半份契约继续判”是真风险）；M5 未知 lane 默认套 `AUTO` 拓扑（`TOPOLOGY.get(decision, TOPOLOGY["AUTO"])`）→ 例 8 违规清单多出 `LEAD_MISMATCH / WORKER_TOPOLOGY_MISMATCH` 而少 `UNKNOWN_DECISION`，失败；M6 升级目标校验摘掉 → 例 9 失败；M7 回退 owner 归属校验摘掉 → 例 9 失败；M8 `AUTO` 回退必填摘掉 → 例 6 失败；M9 证据条数下限摘掉 → 例 4 失败；M10 决定来源比对摘掉 → 例 5 / 例 8 失败；M11 Worker 名单校验摘掉 → 例 5 失败。变异体脚本与逐份输出留在同目录 `mut_M*.py`，可复跑。
- **未覆盖（下一轮或接上游才闭合）**：① 席位目录不在卡内——`lead="agent"` 写成一个不存在的 Agent 实例也能过校验，Lead 与复核席位的**资格证据**归 [[Skill-Role-Competency-Agent-Qualification-Audit]]，本卡只校验拓扑形状不校验席位合法性；② `evidence_count` 由提交方自填，未接真实证据库计数，表单化风险见场景3；③ 真实工单系统落库、复核超时催办、回退动作的实际执行（`pre_dispatch` 快照怎么恢复）均未跑，本卡只有内存 fixture；④ `HUMAN_ONLY` lane 的拓扑与产物表刻意留空，等 ① 的三值输出真正落地时一并补。

## ④ 技能关联

- **前置技能**：[Skill-Role-Competency-Agent-Qualification-Audit](../11-AI人文/Skill-Role-Competency-Agent-Qualification-Audit.md)：提供席位资格证据，本卡把资格落到任务类别。
- **可组合**：[Skill-Dynamic-Capability-Matching-Expert-Routing](Skill-Dynamic-Capability-Matching-Expert-Routing.md)：承接资格判定后再做动态路由。
- **延伸技能**：可接入工作流引擎，在 ticket 创建时自动写入 `AUTO/HUMAN_REVIEW` 状态。
- **交接件下游（R38 补强 · U-14）**：[[Skill-Agent-Takeover-Recovery-Workflow]] — 本卡契约里的 `rollback.{target_state, owner, max_age_h}` 是接管恢复工作流的输入：交接件只声明“退回哪个状态、谁负责退、多久内必须能退”，实际退到已知良好版本的编排在那张卡。**没有可回退目标的工单不该进 `AUTO`**，这正是 ③ 例 6 的拒判理由。
- **Worker 选席（R38 补强 · U-14）**：[[Skill-Dynamic-Capability-Matching-Expert-Routing]] — 拓扑只回答“需要一个 Worker / 一个 Lead”，具体选哪个 Agent 由能力匹配决定。两卡接口：本卡固定 Lead 的推导规则与复核席位独立性，那张卡在合法 Worker 候选内做匹配；顺序反了（先匹配再定拓扑）就会出现“匹配到的 Agent 自己复核自己”。
- **留痕（R38 补强 · U-14）**：[[Skill-Decision-Audit-Trail-Ontology]] — 本卡 `review.reviewer` 与该卡 `AssuranceDecision.adjudicated_by` 是同一条纪律（复核席位白名单、不得与被复核方同体）。接审计账时把交接件作为 5W 记录之后的追加件挂上，字段各归各卡，不合并成一张宽表——判定时刻与复核时刻本就不是同一时刻。

## ⑤ 商业价值评估

- **ROI 预估（业务假设，非生产事实）**：若把 20% 高风险误交接转为人工复核，每次避免 1–3 小时返工，可减少约 20–60 人时/月；同时保留低风险自动化收益。
- **实施难度**：⭐⭐⭐☆☆；关键是积累分类别结果数据。
- **优先级**：⭐⭐⭐⭐⭐；`C-017` 是“职责满配”能否转为真实承接质量的核心门槛。
- **补强增量（R38 / U-14，业务假设非生产事实）**：把上面的 ROI 从“少一次误交接”扩到“误交接可追责、可回退”。增量成本是每张交接工单多 5 个结构化字段，其中 Lead / Worker / 升级目标 / 回退目标全部由 ③ `build_contract` 从资格门输出生成、人只核对产物清单与证据条数，按每张工单 1–2 分钟计；换回的是事后责任还原——同一次误交接，无契约时要 1–3 小时翻聊天与日志重建“谁批的”，有契约时是一条 `validate_contract` 记录直接指出缺的是哪一格（例 4–9 的违规码即工单退回原因）。**不计入新的自动化收益**，避免与上一条“20% 高风险误交接转人工复核”重复入账。
- **新增风险（R38 / U-14）**：契约可能退化成又一层表单。两个失效点已写进 ③ 的校验与场景3：`evidence_count` 由提交方自填（须改接证据库计数）、复核席位可由承接方指定（须由类别推导且席位合法性由资格审计卡供给）；表单化一旦发生，绿件占比会逼近 100% 而事故率不降，该指标要作为本门自身的哨兵指标每周回看。
