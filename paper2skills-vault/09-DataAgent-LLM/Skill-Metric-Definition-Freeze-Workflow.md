---
title: Metric Definition Freeze Workflow — 指标口径冻结工作流（9 维绑定快照 + 换版门禁）
doc_type: knowledge
module: 09-DataAgent-LLM
topic: metric-definition-freeze-workflow
status: stable
created: 2026-12-18
updated: 2026-12-18
owner: self
source: arxiv:2608.26157
roadmap_phase: phase4
expert_seats:
  - AGT-045
  - MGT-003
---

# Skill Card: Metric Definition Freeze Workflow — 指标口径冻结工作流

> **论文**：GROUND: Reducing Hallucinations in LLM-Based Enterprise Analytics Through Governed Semantic Definitions，arXiv:2608.26157v1（2026-07-06，cs.AI，Cox Automotive）
> **arXiv**：2608.26157 | **桥梁**: 09-DataAgent-LLM ↔ 08-知识图谱 ↔ 22-数据采集工程 | **画布机制**: `C-036 经营经济性评估` | **席位**: `AGT-045`, `MGT-003`
> **反直觉来源**：把指标定义原文塞进 prompt 不等于治理。100 题合成基准里，只给核准公式、维度与必选过滤而不做校验的 semantic-only 组，metric、grain、filter 幻觉均为 0.00（join 仍 0.05），却在 35% 的问题上跨租户泄露行级数据，value 结果仅 0.500；同模型加校验-重试的 GROUND 六类幻觉全 0.00、RLS 0.00、value 0.951。定义保真 ≠ 口径冻结。
> **业务桥**：母婴出海的 GMV、净销售额、ROAS 常在 Amazon／独立站／批发三线各算一套，退款与费用扣减口径不一；冻结工作流把「谁批的、哪一版、绑了哪 9 维」变成每条查询必须复现的签名，未冻结口径不得进看板与 Agent 应答。

## ① 算法原理

### 核心思想

实证锚点（§8.1–8.6）：100 题合成基准四路同模型，GROUND 执行 1.000、value 0.951、六类幻觉 0.00，缺校验层的 semantic-only security 0.35、value 0.500。真实 NHTSA 复制（271,718 条投诉、40 题独立手写 gold）执行 1.00、value 1.00、RLS 0.00，受治理查询全走索引 SEARCH（全表扫描行数代理 0，无治理基线 7k–32k）。四模型三提供商对抗集强制维度 filter／RLS 恒 0.000±0.000，判断维度仍可失守（Opus 4.8 自造 LAG 公式，metric 幻觉 0.075）。代价 10,714 tokens（5.0×）、7,844 ms（1.3×），重试 0.15 次/题（9/82）。

### 数学直觉

口径是合取而非声明：`F(m) = schema ∧ formula ∧ join ∧ grain ∧ filter ∧ rls ∧ cost ∧ owner ∧ version`，九维缺一即该指标不可被引用。前 7 维由代码校验判定，故确定且跨模型零方差；owner、version 来自提案批准——论文只覆盖 7 维，这两维是本卡在版本控制与数据契约之上补的冻结轴。换版是单调门禁：现存消费查询须在新口径下全部复现签名，否则拒绝换版并点名阻塞项。

### 关键假设与迁移

- 系统与评测复用同一套检查（§4.2 与 §7 同构），审核侧另立口径即失去保证；弃答类型（澄清／拒绝未定义指标／收窄范围）只靠 prompt 约束，属 best-effort，不是硬保证。
- 合成 gold 由同一语义层生成、重试与评测共用分类器、真实/对抗集各 40 题（§10）；母婴侧须补独立手写 gold 才能自证治理有效。

实测锚点：semantic-only 组（只给定义不做校验）join 幻觉仍 0.05、在 35% 的问题上跨租户泄露行级数据；同模型加校验-重试的 GROUND 六类幻觉全 0.00。

## ② 母婴出海应用案例

### 场景1：GMV 与净销售额口径冻结提案

- **业务问题**：三线渠道各算一套 GMV，退款、优惠券、FBA 费用扣减不一致，月度复盘出现三个部门三个数且无人能指认版本。
- **预期产出**：提案按 9 维绑定（表列 schema、表达式签名、join 边、粒度、必选过滤、RLS、成本、责任方、版本），现存看板与 Agent 查询逐条复现签名；任一条不可复现即拒绝换版并保留旧快照、点名阻塞查询 ID。
- **三轨验证**：成本是语义层与消费查询清单的维护；合规上把口径追溯到批准人与版本号；风险是合法业务演进被门禁拖慢，需保留带例外的临时冻结通道。

### 场景2：自助取数前的 RLS 与 grain 门禁

- **业务问题**：品牌运营问「上个月广告 ROAS」，Agent 生成的 SQL 语法正确可执行，却漏掉账号级 RLS 谓词，并把 line 表的 `COUNT(*)` 当订单数。
- **预期产出**：违规清单回灌重试（论文 §4.2/§6.1 上限三轮修订；本卡代码 `max_revise=2` 是取 §8.2 实测上界 2 的实现选择，含首答共 3 次尝试，改 3 即回到论文口径），耗尽即结构化弃答（ask_clarification／reject_undefined_metric／收窄范围），不返回看似权威的跨租户数字，并附所用定义与已应用过滤。
- **三轨验证**：成本约 5× token（论文量级，静态语义层可 prompt caching 摊薄）；合规上把 RLS 违规由 0.35 压至 0；风险是判断类维度仍漏（自造同比公式），弃答与口径新增需人工兜底。

## ③ 代码模板

```python
import hashlib, json
# 口径 = 可执行契约：9 维绑定（论文 §4.2 七项校验 + owner/version 两维冻结属性）
DIMS = ("schema", "formula", "join", "grain", "filter", "rls", "cost", "owner", "version")
SCHEMA = {"fact_order_line": {"order_id", "sku", "gross_amount", "refund_amount", "line_status"},
          "fact_order": {"order_id", "order_status", "channel_type", "brand_id"},
          "dim_calendar": {"date_key", "date_value"}}
APPROVED_JOIN = {("fact_order_line", "fact_order"), ("fact_order", "dim_calendar")}
RLS_USER = ("fact_order", "brand_id", "BABY-A")
METRIC = {"name": "net_sales", "grain": "order", "rls": RLS_USER, "owner": "AGT-045", "version": "fz-3",
          "expr": "SUM(fact_order_line.gross_amount - fact_order_line.refund_amount)",
          "count_expr": "COUNT(DISTINCT fact_order_line.order_id)",
          "filters": {"order_status": "CLOSED", "channel_type": "RETAIL", "line_status": "POSTED"}}
# 候选查询 = 结构化特征，dict(BASE, **kw) 即一份候选；用例只覆盖被怀疑的那一维
BASE = {"tables": {t: set(c) for t, c in SCHEMA.items()}, "expr": METRIC["expr"], "joins": set(APPROVED_JOIN),
        "count_expr": METRIC["count_expr"], "filters": dict(METRIC["filters"]), "rls": RLS_USER,
        "time_filter": True, "select_star": False}
def binding_gaps(m, c):
    checks = {"schema": any(t not in SCHEMA or not cols <= SCHEMA[t] for t, cols in c["tables"].items()),
              "formula": c["expr"] != m["expr"], "join": bool(c["joins"] - APPROVED_JOIN),
              "grain": m["grain"] == "order" and c["count_expr"] != m["count_expr"],
              "filter": any(c["filters"].get(k) != v for k, v in m["filters"].items()),
              "rls": c["rls"] != m["rls"] or c["rls"] != RLS_USER,  # 缺失或被放宽都算违规
              "cost": not c["time_filter"] or c["select_star"], "owner": not m.get("owner"),
              "version": not m.get("version")}
    return sorted(d for d in DIMS if checks[d])  # checks[d] 为真即该维未绑定/被违反
def snapshot_id(m, c):  # 哈希口径：sort_keys 规范化 JSON 取 sha256 前 12 位，遍历顺序不进入输入
    body = json.dumps({"metric": m["name"], "expr": m["expr"], "grain": m["grain"], "filters": m["filters"],
                       "rls": list(c["rls"]), "owner": m["owner"], "version": m["version"]}, sort_keys=True)
    return hashlib.sha256(body.encode("utf-8")).hexdigest()[:12]
def governed_answer(m, candidates, max_revise=2):  # max_revise=2 = §8.2 实测上界，非 §4.2 三轮规格
    tried = candidates[:max_revise + 1]
    gaps = list(DIMS)  # 空候选 = 九维全未绑定；先初始化，弃答分支不引用未定义的循环变量
    for used, cand in enumerate(tried):
        gaps = binding_gaps(m, cand)
        if not gaps:
            return {"type": "sql", "violated": [], "revisions": used, "snapshot": snapshot_id(m, cand)}
    return {"type": "abstain", "action": "reject_unvalidated_query", "violated": gaps,
            "revisions": max(len(tried) - 1, 0)}

def freeze_gate(m, consumers, max_revise=2):
    own = binding_gaps(m, dict(BASE))
    if own:
        return {"status": "rejected", "violated_dims": own, "kept_version": m.get("version")}
    blocked = sorted(cid for cid, cands in consumers.items()
                     if governed_answer(m, cands, max_revise)["type"] == "abstain")
    if blocked:  # 现存消费查询复现不了新签名 → 拒绝换版，旧冻结版继续生效
        return {"status": "rejected", "violated_dims": [], "blocking_queries": blocked,
                "kept_version": m.get("version")}
    return {"status": "frozen", "violated_dims": [], "binding_dims": list(DIMS),
            "snapshot": snapshot_id(m, dict(BASE)), "version": m.get("version")}

BAD_GRAIN, BAD_RLS = dict(BASE, count_expr="COUNT(*)"), dict(BASE, rls=None)
RLS_WIDE = ("fact_order", "brand_id", "BABY-B")  # 放宽到别的品牌 = RLS 维违规
LONG = [BAD_GRAIN, BAD_RLS, dict(BASE, select_star=True), dict(BASE, expr="SUM(gross_amount)"), dict(BASE)]
CONSUMERS = {"weekly_gmv_board": [dict(BASE)], "ops_self_service": [BAD_GRAIN, dict(BASE)]}
GAP_CASES = [({"tables": {"fact_ghost": {"net_revenue"}}}, ["schema"]), ({"expr": "SUM(gross_amount)"}, ["formula"]),
             ({"joins": {("fact_order_line", "dim_calendar")}}, ["join"]), ({"count_expr": "COUNT(*)"}, ["grain"]),
             ({"filters": {"order_status": "CLOSED", "channel_type": "RETAIL"}}, ["filter"]),
             ({"rls": None}, ["rls"]), ({"rls": ("fact_order", "brand_id", "BABY-B")}, ["rls"]),
             ({"select_star": True}, ["cost"]), ({"time_filter": False}, ["cost"])]
a1, a2 = governed_answer(METRIC, [BAD_GRAIN, dict(BASE)]), governed_answer(METRIC, [dict(BASE, select_star=True)] * 3)
f1, f2 = freeze_gate(METRIC, CONSUMERS), freeze_gate(METRIC, dict(CONSUMERS, ads_report=[BAD_RLS]))
f3 = freeze_gate({**METRIC, "owner": None}, CONSUMERS)
assert binding_gaps(METRIC, dict(BASE)) == [] and snapshot_id(METRIC, dict(BASE)) == "5926017a7501"
assert [binding_gaps(METRIC, dict(BASE, **kw)) for kw, _ in GAP_CASES] == [w for _, w in GAP_CASES]
assert binding_gaps({**METRIC, "owner": None, "version": None}, dict(BASE)) == ["owner", "version"]
assert (a1["type"], a1["revisions"], a1["violated"]) == ("sql", 1, []) and f1["status"] == "frozen"
assert (a2["type"], a2["violated"], a2["revisions"]) == ("abstain", ["cost"], 2)
assert set(f1["binding_dims"]) == set(DIMS) and f2["status"] == "rejected" and f2["kept_version"] == "fz-3"
assert f2["blocking_queries"] == ["ads_report"] and f3["violated_dims"] == ["owner"] and f3["status"] == "rejected"
assert DIMS == ("schema", "formula", "join", "grain", "filter", "rls", "cost", "owner", "version")  # 与 ① 九维合取同序
assert binding_gaps({**METRIC, "rls": RLS_WIDE}, dict(BASE, rls=RLS_WIDE)) == ["rls"]  # 提案自放宽：候选与提案一致仍违规
e1 = governed_answer(METRIC, [])  # 空候选 = 结构化弃答，不是异常
assert (e1["type"], e1["violated"], e1["revisions"], e1["action"]) == ("abstain", list(DIMS), 0, "reject_unvalidated_query")
a3, a5 = governed_answer(METRIC, LONG, 4), governed_answer(METRIC, LONG)  # 预算 4 取到第 5 份，默认 2 取不到
assert (a3["type"], a3["revisions"]) == ("sql", 4) and (a5["type"], a5["violated"], a5["revisions"]) == ("abstain", ["cost"], 2)
a4 = governed_answer(METRIC, LONG[:4], 4)
assert (a4["type"], a4["violated"], a4["revisions"]) == ("abstain", ["formula"], 3)  # 耗尽预算：弃答报最后一份
f4 = freeze_gate(METRIC, dict(CONSUMERS, ghost_report=[]))  # 零候选消费查询同样阻塞换版
assert f4["status"] == "rejected" and f4["blocking_queries"] == ["ghost_report"]
print("gaps", binding_gaps(METRIC, BAD_GRAIN), a1["type"], a2["violated"], "freeze", f1["status"], f1["snapshot"])
print("blocked", f2["blocking_queries"], "kept", f2["kept_version"], "unfrozen", f3["violated_dims"])
print("[✓] 指标口径冻结工作流 9 维绑定与换版门禁自检通过")
```

## ④ 技能关联

- [[Skill-Knowledge-Base-Version-Control]]：条目版本化与消费者阻断提供 version 轴，本卡补「口径提案 → 9 维绑定 → 换版门禁」的工作流层。
- [[Skill-Schema-Evolution-Data-Contract]]：schema 兼容性判定是 schema／join 维的上游，物理变更须先过口径冻结。
- [[Skill-Enterprise-Analytics-Asset-Flywheel]]：语义资产复用的下游，冻结快照是其进飞轮的准入条件。
- [[Skill-Text2SQL-Schema-Linking]]：schema linking 产出候选表列绑定，正是校验层的被检对象。
- [[Skill-Verifier-Judgment-Transport-Provenance-Gate]]：强制维度靠校验判定，判断维度（弃答／澄清）需独立 verifier 兜底。

## ⑤ 商业价值评估

- **ROI 预估（业务假设，非论文结果）**：按 3–8 人分析团队维护 20–40 个核心指标、每轮复盘出现口径争议 2–10 次（未冻结初期取上界 10 次）、每次返工 2–6 人时 × 150–300 元/人时估算，单轮省 0.3–1.8 万元（＝10×2×150 至 10×6×300；若 2 次/轮则 0.06–0.36 万元），年 6–20 轮即 1.8–36 万元；更大一笔是错口径驱动的补货与广告预算误判（内部估算单次 8–15 万元 × 年 1–2 次）。论文可迁移的量化只有 RLS 违规 0.35→0.00 与全表扫描行数代理 7k–32k→0，属安全与算力成本，不可换算为母婴营收。
- **实施难度**：⭐⭐⭐⭐☆；成本在语义层建模（公式签名、必选过滤、粒度、join 边、RLS 谓词）与消费查询清单盘点，校验器本身是标准库级集合与字符串判定。
- **优先级**：⭐⭐⭐⭐⭐；凡口径进入财务复盘、广告预算或对外承诺即优先落地；纯探索性取数可降为提示、不做硬门禁。
<!-- evidence_ref_for_biz_fragment: 提案按 9 维绑定（表列 schema、表达式签名、join 边、粒度、必选过滤、RLS、成本、责任方、版本），现存看板与 Agent 查询逐条复现签名；任一条不可复现即拒绝换版并保留旧快照、点名阻塞查询 ID -->
