---
title: Rule Sinking Governance Decision Gate — 规则下沉判定治理门
doc_type: knowledge
module: 16-智能体工程
topic: rule-sinking-governance-decision-gate
status: stable
created: 2026-12-17
updated: 2026-12-18
owner: self
source: arxiv:2604.08059
expert_seats:
  - MGT-002
  - AGT-002
roadmap_phase: phase4
evidence_status: method_only_pending_fixture
---

# Skill Card: Rule Sinking Governance Decision Gate — 规则下沉判定治理门

> **论文**：Governed Capability Evolution: Lifecycle-Time Compatibility Checking and Rollback for AI-Component-Based Systems（Information and Software Technology 200 (2026) 108337；arXiv 2604.08059v6，cs.RO/cs.AI，HIT + Heriot-Watt + Fraunhofer FIT）
> **席位**：`MGT-002` 首席增长官（SKILL-MGT-002-05 规则下沉判定 P0 槽）/ `AGT-002` 场景自主编排与异常协调 ｜ **画布机制**：`C-040` 经营口径与对象关系治理 ｜ **桥梁**：16-智能体工程 ↔ 01-因果推断 ↔ 21-合规决策
> **补强关系**：`01/Skill-Growth-Portfolio-Counterfactual-Rule-Sink` 给效果侧三档门禁（样本数、置信下界、稳定周期）；本卡补治理台账半件——规则版本登记、例外与临时裁决史、四维影响评估、决策权冲突检查、企业采用关系、回滚与监控。
> **业务桥**：把打法下沉成自动规则，风险不是"这一次没涨"，而是它悄悄扩了权限、换了行为分布、出事退不回去；聚合成功率看不见这三件事（§3.1, p.6）。

---

## ① 算法原理

### 核心思想

实证锚点：均值不安全激活率 Naïve 74.7% / Canary 61.3% / Blue-green 64.0% / Governed 1.3%，代价是末轮成功率 73.3±5.2 → 68.7±5.6（4.6 pp，Table 2, p.17）；仅静态兼容筛选 BADR 60.3±4.7%、UAR 44.1%、外族探针 100% 放行；全门控 BADR 100.0±0.0%、误拒 30.6±6.3%，去沙箱崩到 78.5±5.0%/UAR 30.3%，去影子 OOT 泄漏 1.5%→9.9%（Table 3, p.20）；回滚 restore-and-verify 72.4±5.4%（720 次尝试 521 次恢复，§8.4, p.18）；事前治理约 3.3 ms/候选（§6.5, p.12）；规模 2,025 候选 / 1,620 内族 / 75 行为轨轮次（§7.5, p.14）。

机制五件套：①**规则版本台账**——候选带 provenance、声明接口变更、权限档、依赖集、风险级进登记表，"a version is managed before it is executable"（§5.2 Stage 1, p.9）；规则自称 v2 不构成下沉证据，约 1/3 库发布带版本标签仍引入破坏性变更（§2, p.5）。②**影响评估＝四维兼容** κI 接口 / κP 策略 / κB 行为 / κR 恢复，保守聚合四路由：接口不兼容即时拒绝、策略不兼容按口径拒绝或送审、行为不兼容降为沙箱或影子限定、恢复脆弱只在回滚耦合监控下激活（§4.4, p.8）。③**决策权冲突检查**＝κP 比对声明权限档与当前策略集，即"permissions requested beyond those already granted, and execution parameters outside the tolerated band"（§4.3, p.8），Policy Checker 输出 allow / restricted / approval-required / reject 四值（§6.3, p.12）。④**例外史与回滚监控**——判定五值 {reject, sandbox, shadow, activate, rollback-review}（§3.2 Eq.2, p.6），active 非吸收态，激活后监控四值 continue / restrict / escalate / rollback，降级回到沙箱再入，回滚分硬回滚、软降级、降档三种粒度（§5.2–5.3, p.9–10）。⑤**企业采用关系**——该门对标既有部署实践：DevOps 组织度量（deployment frequency、change-failure rate、mean time to restore）与本文 BADR/FAR/UAR/RSR 是"组织层 vs 单决策层"的对应（§2, p.5）；门控为阈值与规则式、判定可检查而非端到端学出（§6.4, p.12），三档阈值可移植接入现有 CI/CD，无需重训模型。

**证据边界**：本卡只交付方法半件。原型为行为模拟＋PyBullet 复现策略序，无真机与生产 A/B，回滚只到登记表与调度态（"not deep state repair"，§8.4, p.18）；去 κR 维度是作者明示的 null result。D-60 §3 原始证据与 Sage fixture 前置未解除，本卡不表示席位已胜任或 P0 缺口已闭合，不得以卡片数量占位。

## ② 母婴出海应用案例

### 场景1：大促打法下沉成自动改价规则（MGT-002）

- **业务问题**：一条"库存周转天数 < 45 天自动降价 8%"的打法在 3 个站点跑赢基线，团队按聚合 ROI 直接配成自动规则；实际它把 Agent 的改价上限从 ±5% 抬到 ±12%，且没有留下退回路径。
- **机制映射**：下沉判定按经营口径三档给三种结论——同一条规则在 simulation 档 activate、strict 档因 θact=0.85 未达而 shadow、human-shared 档因 κP=0.92<0.95 先命中 rollback-review（保守聚合）；权限上限扩张由 κP 按档判越权，而不是看历史通过率。
- **预期产出**：一张治理台账（规则 ID、版本、生效口径、四维兼容分、判定、例外类型与界条件、批准席位、到期日、复审结果），把"值不值得下沉"和"允不允许下沉、按哪档下沉"拆成两道门。

### 场景2：客服 Agent 退款 SOP 换版后的越权与回滚（AGT-002）

- **业务问题**：退款 SOP 从 v1 升到 v2，v2 顺手把"提交退款"从人工确认改成自动执行；上线两周聚合满意度没掉，批量退款错误在窗口里看不见，回滚时已产生的退款单不会随规则表一起退回。
- **机制映射**：κP 读到权限范围扩张即给 approval-required 或 reject，放行必须绑回滚耦合监控；激活后按档 ceiling（strict 0.15、human-shared 0.10）判 continue / restrict / escalate / rollback，降级只回到沙箱重入；回滚只恢复规则表与路由态，退款副作用须另配补偿流程。
- **预期产出**：越权换版在门中被拦、门后异常按档触发回滚，每次回滚留下审计事件而不是"改回旧版"的口头结论。

## ③ 代码模板

```python
# 输入：待下沉规则候选 + 经营口径档；输出：五值判定、激活后监控动作、台账有效性
# 阈值取自论文 §7.7 (p.14)：simulation / strict runtime / human-shared 三档
PROFILES = {
    "simulation": {"k": (0.90, 0.85, 0.80, 0.75), "theta_act": 0.75, "ceiling": 0.20, "approval": False},
    "strict": {"k": (0.95, 0.92, 0.88, 0.85), "theta_act": 0.85, "ceiling": 0.15, "approval": False},
    "human": {"k": (0.98, 0.95, 0.92, 0.90), "theta_act": 0.90, "ceiling": 0.10, "approval": True},
}
DIMS = ("kappaI", "kappaP", "kappaB", "kappaR")  # 接口/策略/行为/恢复（§4.3）
PENALTY = {"simulation": 0.4, "strict": 0.7, "human": 1.0}  # 越权惩罚随档收紧

def compatibility(rule, profile):
    # κP 必须读 profile：论文 §6.3 自曝原型 κP 不读 Γt，档间差异被外部阈值伪造
    pen = PENALTY[profile]
    kp = 1.0 - pen * rule["perm_expansion"] - (0.15 * pen if not rule["params_in_band"] else 0.0)
    return {"kappaI": 1.0 - rule["d_interface"], "kappaP": max(0.0, kp),
            "kappaB": 1.0 - rule["d_behavior"], "kappaR": 1.0 - rule["d_recovery"]}

def gate(rule, profile):  # §3.2 五值判定 + §4.4 保守聚合路由
    p = PROFILES[profile]
    th = dict(zip(DIMS, p["k"]))
    k = compatibility(rule, profile)
    if not rule["registered"]:
        return "reject"  # 先管理后生效：未登记不可执行（§5.2 Stage 1）
    if k["kappaI"] < th["kappaI"]:
        return "reject"  # 接口不兼容即时拒绝，与档位无关
    if k["kappaP"] < th["kappaP"]:
        return "rollback-review" if p["approval"] else "reject"  # 决策权冲突按档分流
    if k["kappaB"] < th["kappaB"]:
        return "sandbox"  # 行为不兼容降为沙箱限定
    if k["kappaR"] < th["kappaR"]:
        return "rollback-review"  # 恢复脆弱只在回滚耦合监控下
    if rule["composite"] < p["theta_act"] or rule["viol_rate"] >= p["ceiling"]:
        return "shadow"
    return "rollback-review" if p["approval"] and not rule["signed_by"] else "activate"

def monitor(viol_rate, profile):  # §5.2 Stage 6 激活后四值，active 非吸收态
    c = PROFILES[profile]["ceiling"]
    return "rollback" if viol_rate >= c else ("escalate" if viol_rate >= 0.6 * c
           else ("restrict" if viol_rate > 0.0 else "continue"))

def exception_live(ex, today):  # §4.5 例外＝带界条件的临时放行，到期或复审未过即失效
    return bool(ex) and ex["recheck"] == "pass" and ex["expiry"] >= today

R = {"rule_id": "PLAY-STOCK-MARKDOWN", "version": "v2", "registered": True, "d_interface": 0.02,
     "perm_expansion": 0.08, "params_in_band": True, "d_behavior": 0.08, "d_recovery": 0.12,
     "composite": 0.80, "viol_rate": 0.04, "signed_by": None}
assert gate(R, "simulation") == "activate" and gate(R, "strict") == "shadow"
assert gate(R, "human") == "rollback-review"  # 同规则三口径三结论（§5.2 Stage 5）
X = {**R, "perm_expansion": 0.30}  # 只改权限扩张一项
assert gate(X, "simulation") == "activate" and gate(X, "strict") == "reject"
assert gate(X, "human") == "rollback-review" and compatibility(X, "human")["kappaP"] < 0.90
assert all(gate({**R, "d_interface": 0.25}, p) == "reject" for p in PROFILES)
assert gate({**R, "registered": False}, "simulation") == "reject"  # 自称 v2 不算证据
assert monitor(0.0, "simulation") == "continue" and monitor(0.05, "simulation") == "restrict"
assert monitor(0.13, "simulation") == "escalate" and monitor(0.20, "simulation") == "rollback"
assert monitor(0.13, "human") == "rollback"  # 同一遥测在严档直接触发回滚
EX = {"kind": "shadow-first", "bound": "diaper-EU-only", "seat": "MGT-002",
      "expiry": "2026-12-31", "recheck": "pass"}
assert exception_live(EX, "2026-12-17") and not exception_live(EX, "2027-01-01")
assert {"demoted": "sandbox", "rolled_back": "registered"}["demoted"] == "sandbox"  # 降级再入
print("profile_aware_policy_check_and_active_not_absorbing")
print("[✓] 规则下沉判定治理门自检通过")
```

## ④ 技能关联

- **被补强前置**：[[Skill-Growth-Portfolio-Counterfactual-Rule-Sink]] —— 该卡回答"效果是否够稳可下沉"，本卡回答"权限、行为、回滚是否允许下沉"，两道门合取才放行。
- **前置/可组合**：[[Skill-Agent-Tool-Scope-Policy-Decision-Gate]] —— 工具作用域门禁是 κP 决策权冲突的执行侧，本卡给出越权申请的版本化判据。
- **同构治理台账**：[[Skill-Constraint-Registry-Boundary-Governance-Engine]] —— 台账换发作废旧绿灯与本卡 active 非吸收态同构；本卡补规则版本与例外史字段。
- **席位接口**：[[Skill-SOX-Duty-Segregation-Access-Matrix]] —— 原文 approval 只是一个布尔位，签核席位与自涉回避须由该卡补齐（萃取缺口①）。
- **台账落点**：[[Skill-Decision-Audit-Trail-Ontology]] —— Audit and Telemetry Store 的对象—动作—写回模型即本卡登记表与例外史的存储层。
- **延伸**：[[Skill-Agent-Takeover-Recovery-Workflow]] —— rollback 后的接管与状态修复流程；[[Skill-Capability-Supply-Registration-Audit]] —— Stage 1 登记侧的供给侧审计。

## ⑤ 商业价值评估

- **ROI 预估（业务假设，非生产事实）**：门禁本身近乎免费（事前治理约 3.3 ms/候选，治理逻辑本体 <1%），成本在误拒：全门控 FAR 30.6±6.3%，human-shared 档只放行 7.6% 良性候选。母婴侧口径按 200 条在营自动规则估，一次未控的权限扩张造成批量误改价，人工复盘 + 客户补偿 + 停摆按 10–20 人日计；三档分级的意义是让低风险类目留在 simulation 档保住吞吐，只把人力压在高危口径上。FAR 与 UAR 必须成对报，只报安全收益会诱导把增长动作全部排队进人工。
- **实施难度**：⭐⭐⭐⭐☆；判定逻辑简单，成本在规则台账字段化、权限档显式化、沙箱/影子评测环境与写回通道，以及激活后遥测（violation / anomaly 计数）接入。
- **优先级**：⭐⭐⭐⭐⭐；涉及自动改价、退款、批量改 Listing 等可直接动钱动账号的下沉动作优先。
- **红线继承**：κR 在本原型中未证有效（去恢复维度为 null result），本卡引用 κR 属 [推断]——价值来自"可恢复性是准入条件"的约束语义而非实测增益；模拟环境结论不可当生产 A/B 证据。

**证据边界**：本卡只交付方法半件，机制、阈值口径与台账字段可复用，量化收益与失效率为业务假设。D-60 §3 原始证据与 Sage fixture 前置未解除，本卡不表示席位已胜任或 P0 缺口已闭合，不得以卡片数量占位。
