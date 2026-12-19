---
title: Business World Model — 业务世界模型目标驱动经营规划
doc_type: knowledge
module: 16-智能体工程
topic: business-world-model-goal-driven-planning
status: stable
created: 2026-12-07
updated: 2026-12-18
owner: self
source: arxiv:2606.10044
roadmap_phase: phase4
expert_seats:
  - AGT-001
  - AGT-003
---

# Skill Card: Business World Model — 目标驱动的经营规划架构

> **论文**：Business World Model (2026)
> **arXiv**：2606.10044 | **画布机制**: `C-036 资源配置` | **席位**: `AGT-001` `AGT-003`
> **反直觉来源**：LLM 不直接算经营数字——世界模型架构把「理解目标与解释结果」交给 LLM、「全部计算」交给确定性元数据驱动仿真引擎；神经符号分工让经营规划既可审计又保留自然语言交互。
> **业务桥**：经营目标拆解席的「GMV 目标→资源方案」正式化路径；churn 案例直接映射母婴订阅制（纸尿裤定期购）降流失。

---

## ① 算法原理

### 核心思想

视觉/机器人世界模型处理物理动态，经营环境的「状态」却是语义性的——客户行为、定价、竞争、监管共同决定结果。Business World Model（BWM）提出业务语义中心的形式化：状态、动态、可行动作全部锚定在业务实体及其属性关系上。架构是神经符号分工：**LLM agent 负责解释自然语言经营目标、解释仿真结果**；**确定性元数据驱动仿真引擎负责全部计算**——集成 ML 模型、业务规则、动作空间，agent 在引擎内模拟候选动作序列、估计未来经营结果、在不确定性约束下评估权衡。这种分工把「语言理解的不确定性」与「数值计算的确定性」隔离在正确的一侧。

### 关键机制

- **目标驱动而非指令驱动**：输入是「把流失率降到 X% 且收入损失不超过 Y」而非「执行动作序列 Z」——系统自行搜索达标的动作组合。
- **元数据驱动**：业务实体、属性、关系、动作空间全部元数据声明，仿真引擎通用化而非硬编码场景。
- **可审计性**：计算全部由确定性引擎完成，每个推荐方案可追溯至具体规则与参数。
- **对比底稿而非单一最优（R38 补强）**：引擎的交付物是 N 个候选方案**并排**的底稿，每行固定三栏——`贡献利润`（增量 GMV × 毛利率 − 促销现金投入 − 增量履约成本）、`现金流峰值`（累计净现金流最低点取负，即垫资最高峰）、`风险等级`（风险因子加权分档 LOW/MEDIUM/HIGH/CRITICAL），并各挂**停止条件**（`指标 + 阈值 + 动作`）。未达标方案不删除，标 `blocker` 排在尾部——**取舍是经营席的职权，不是模型的输出**。
- **底稿三栏同源（R38 补强）**：三栏全部由引擎现算、全部带 `engine_trace`；排序规则元数据固化（风险档升序 → 贡献利润降序 → 名称字典序，未达标行统一排尾），故首选常不是利润最高者，而利润最高者一定在底稿里可被看见。

### 关键证据

数字订阅业务 churn 案例：系统推荐的方案在收入约束内达成降流失目标——「约束内达标」而非「无约束最优」是经营规划的正确形态。

**R38 补强口径**：论文把仿真定位成「在不确定性约束下评估权衡（evaluate trade-offs）」——权衡的载体是方案集而非单点解。因此本卡把交付契约从「返回最优动作」收紧为「返回并排底稿 + 每方案停止条件」：③ 的 fixture 显示，利润最高的方案（贡献利润 107 万）因风险档 MEDIUM 排在 LOW 风险方案（贡献利润 12 万）之后，但两行同时上会，经营席能看见自己是在用一档风险（LOW→MEDIUM）换 95 万贡献利润。

---

## ② 母婴出海应用案例

**经营目标与资源统筹席（AGT-001 衡远）的目标拆解正式化**：母婴月度经营会的典型输入是「Q4 GMV 缺口 800 万，现金流红线内怎么补」——这正是 BWM 的目标驱动形态。落地架构：会员/商品/订单/库存业务实体建元数据层；确定性引擎集成需求预测 ML 模型+定价业务规则+动作空间（调价/促销/捆包/渠道倾斜）；LLM 层负责把「补缺口且不伤品牌溢价」翻译成约束规格、把仿真结果翻译成经营语言。订阅制纸尿裤是现成的 churn 案例翻版：降流失动作（加赠/锁价/频次调整）在 LTV 约束内搜索。席位红线：**LLM 永不直接产出经营数字**——所有数字必须来自确定性引擎，LLM 幻觉被结构性隔离；约束规格（现金流红线、品牌价格地板）必须由经营席会审后元数据固化，agent 无权自行放宽。

**多方案对比底稿上会（R38 补强）**：经营会拿到的不是「建议做安全座椅捆包」一句话，而是四行并排底稿——纸尿裤定期购锁价（贡献利润 12 万 / 现金流峰值 240 万 / LOW）、安全座椅捆包（107 万 / 200 万 / MEDIUM）、全站大促（−380 万 / 740 万 / HIGH，`CASH_PEAK_BREACH` 排尾保留）、新品辅食冷启动（87 万 / 130 万 / MEDIUM，缺口未补 + 无停止条件排尾保留）。三栏分别对应 CFO 看的垫资峰、品类看的边际、风控看的品牌与供给暴露，同一个 `sim-run` 号可回放到需求预测模型版本与定价规则快照。每行的停止条件是会前就签下的止损契约：锁价方案一旦累计贡献利润转负即解除锁价恢复目录价，大促方案退款率破 8% 即 24 小时内下线会场，不靠会上临时拍。**红线：LLM 叙述层只许解释底稿、不许删行**——把四行压成一行「最优建议」呈上会，等于把经营规划退化成一次无法追责的推荐。

---

## ③ 代码模板

```python
"""BWM 神经符号分工：LLM 译目标/引擎算数字/约束元数据固化红线"""

def translate_goal_nl_to_spec(nl_goal: str) -> dict:
    """LLM 层唯一职责：自然语言目标→约束规格（不含任何数字计算）"""
    if "缺口" in nl_goal and "现金流" in nl_goal:
        return {"objective": "close_gmv_gap", "constraints": ["cashflow_floor", "brand_price_floor"]}
    return {"objective": "generic", "constraints": []}

def deterministic_engine_search(actions: list, constraints: dict) -> list:
    """确定性引擎：穷举动作组合，约束内达标筛选（模拟）"""
    feasible = []
    for a in actions:
        if a["gmv_gain"] >= constraints["gap"] and a["cash_cost"] <= constraints["cash_limit"]:
            feasible.append({**a, "meets_target": True})
    return sorted(feasible, key=lambda x: x["cash_cost"])

def llm_never_computes_guard(proposal: dict) -> dict:
    """红线：proposal 中数字必须带 engine_trace"""
    if "engine_trace" not in proposal:
        return {"valid": False, "reason": "数字无引擎溯源——疑似 LLM 直接生成，结构性拒绝"}
    return {"valid": True}

def constraint_immutability(agent_request: str, locked: list) -> dict:
    if any(c in agent_request for c in locked):
        return {"allowed": False, "reason": "约束元数据经营席会审锁定，agent 无权放宽"}
    return {"allowed": True}

spec = translate_goal_nl_to_spec("Q4 GMV 缺口 800 万，现金流红线内补")
assert spec["objective"] == "close_gmv_gap" and "cashflow_floor" in spec["constraints"]

cands = [
    {"name": "纸尿裤深折", "gmv_gain": 900, "cash_cost": 300},
    {"name": "安全座椅捆包", "gmv_gain": 850, "cash_cost": 120},
    {"name": "全站大促", "gmv_gain": 1000, "cash_cost": 999},
]
res = deterministic_engine_search(cands, {"gap": 800, "cash_limit": 500})
assert len(res) == 2 and res[0]["name"] == "安全座椅捆包", "成本升序捆包应排首"
assert all(c["cash_cost"] <= 500 for c in res), "超现金流的必须出局"

bad = {"name": "深折", "gmv_gain": 900}
assert not llm_never_computes_guard(bad)["valid"]
good = {"name": "捆包", "gmv_gain": 850, "engine_trace": "sim-run-42"}
assert llm_never_computes_guard(good)["valid"]

lock = constraint_immutability("放宽 cashflow_floor 至 800", ["cashflow_floor"])
assert not lock["allowed"]
print(f"[✓] BWM 规划：约束内达标方案 {len(res)} 个、首选 {res[0]['name']}、"
      f"LLM 免算数字守卫+约束锁定双红线生效")

# ── R38 补强 ①：多方案对比底稿 schema（贡献利润 / 现金流峰值 / 风险等级 + 停止条件）──────
# 上方 deterministic_engine_search 只做「达标筛选 + 成本升序」，输出仍是单一最优；
# 上会载荷改用本底稿——N 个候选并排、未达标的保留并标 blocker，取舍权留给经营席。
WORKSHEET_COLUMNS = ("contribution_profit", "cash_peak", "risk_grade")
RISK_RANK = {"LOW": 0, "MEDIUM": 1, "HIGH": 2, "CRITICAL": 3}
# 风险因子权重元数据声明：改分值走经营席会审，agent 现场无权调
RISK_WEIGHTS = {
    "brand_price_floor_risk": 3,   # 触到品牌价格地板
    "single_supplier_lock": 2,     # 独家供应商 / 独占产能
    "new_sku_coldstart": 2,        # 新品无历史销量
    "long_lead_time": 1,           # 海运在途拉长资金占用
    "platform_policy_pending": 1,  # 平台规则未定
}
# 加权分分档上界：≤0 LOW，≤3 MEDIUM，≤6 HIGH，其余 CRITICAL
RISK_BANDS = ((0, "LOW"), (3, "MEDIUM"), (6, "HIGH"))
STOP_METRICS = ("contribution_profit", "cash_peak", "refund_rate", "sell_through_rate")
MIN_WORKSHEET_ROWS = 2  # 少于 2 行即「单一最优」，禁止上会


def payload(rows: list) -> dict:
    return {"columns": list(WORKSHEET_COLUMNS), "rows": rows,
            "ranking_rule": "risk_grade↑ → contribution_profit↓ → name（未达标行统一排尾）"}


def grade_risk(flags: list) -> str:
    """风险等级：因子权重求和后分档，纯确定性——LLM 不参与打分。"""
    score = sum(RISK_WEIGHTS[f] for f in flags)
    for upper, grade in RISK_BANDS:
        if score <= upper:
            return grade
    return "CRITICAL"


def contribution_profit(option: dict) -> float:
    """贡献利润（万元）= 增量 GMV × 毛利率 − 促销现金投入 − 增量履约成本。"""
    return round(option["gmv_gain"] * option["gross_margin_pct"] - option["cash_cost"]
                 - option["fulfillment_cost"], 2)


def cash_peak(option: dict) -> float:
    """现金流峰值（万元）= 累计净现金流最低点取负，即垫资最高峰；全程不占现金则为 0。"""
    cum = 0.0
    trough = 0.0
    for delta in option["cash_path"]:
        cum += delta
        if cum < trough:
            trough = cum
    return round(-trough, 2)


def audit_stop_conditions(option: dict) -> list:
    """停止条件必须可执行：metric 在注册表内、threshold/action 非空、同指标不重复、至少 1 条。"""
    conds = option.get("stop_conditions", [])
    problems = []
    seen = []
    for idx, cond in enumerate(conds):
        missing = [k for k in ("metric", "threshold", "action") if not str(cond.get(k, "")).strip()]
        if missing:
            problems.append(f"STOP_COND_INCOMPLETE#{idx}={','.join(missing)}")
        elif cond["metric"] not in STOP_METRICS:
            problems.append(f"STOP_METRIC_UNKNOWN:{cond['metric']}")
        elif cond["metric"] in seen:
            problems.append(f"STOP_METRIC_DUPLICATE:{cond['metric']}")
        else:
            seen.append(cond["metric"])
    if not conds:
        problems.append("NO_STOP_CONDITION")
    return problems


def build_option_worksheet(options: list, constraints: dict) -> dict:
    """引擎输出 N 行并排底稿：不删方案，未达标的标 blocker 排尾，取舍留给经营席。"""
    rows = []
    for idx, opt in enumerate(options):
        blockers = list(audit_stop_conditions(opt))
        peak = cash_peak(opt)
        if opt["gmv_gain"] < constraints["gap"]:
            blockers.append(f"GAP_NOT_CLOSED:{opt['gmv_gain']}<{constraints['gap']}")
        if peak > constraints["cash_limit"]:
            blockers.append(f"CASH_PEAK_BREACH:{peak}>{constraints['cash_limit']}")
        rows.append({
            "seq": idx,
            "name": opt["name"],
            "contribution_profit": contribution_profit(opt),
            "cash_peak": peak,
            "risk_grade": grade_risk(opt.get("risk_flags", [])),
            "stop_conditions": opt.get("stop_conditions", []),
            "engine_trace": f"bwm-sim-{idx}-{opt['name']}",
            "feasible": not blockers,
            "blockers": blockers,
        })
    ok = sorted((r for r in rows if r["feasible"]),
                key=lambda r: (RISK_RANK[r["risk_grade"]], -r["contribution_profit"], r["name"]))
    bad = sorted((r for r in rows if not r["feasible"]), key=lambda r: (r["name"], r["seq"]))
    return payload(ok + bad)


def worksheet_guard(worksheet: dict) -> dict:
    """红线：上会载荷必须 N≥2、每行三栏齐全、停止条件非空或在 blockers 中显式声明、带 engine_trace。"""
    problems = []
    if len(worksheet["rows"]) < MIN_WORKSHEET_ROWS:
        problems.append(f"ROWS_LT_{MIN_WORKSHEET_ROWS}:单一最优禁止上会")
    for row in worksheet["rows"]:
        for col in WORKSHEET_COLUMNS:
            if col not in row:
                problems.append(f"MISSING_COLUMN:{row['name']}/{col}")
        if not row.get("engine_trace"):
            problems.append(f"NO_ENGINE_TRACE:{row['name']}")
        if not row["stop_conditions"] and "NO_STOP_CONDITION" not in row["blockers"]:
            problems.append(f"SILENT_NO_STOP_CONDITION:{row['name']}")
    return {"valid": not problems, "problems": problems}


# ── R38 fixture：Q4 GMV 缺口 800 万 / 现金流上限 500 万，4 个候选方案并排 ──────────
FIXTURE_OPTIONS = [
    {"name": "安全座椅捆包", "gmv_gain": 850, "gross_margin_pct": 0.32, "cash_cost": 120,
     "fulfillment_cost": 45, "cash_path": [-120, -80, 60, 180, 300],
     "risk_flags": ["single_supplier_lock"],
     "stop_conditions": [
         {"metric": "cash_peak", "threshold": ">260 万", "action": "停赠品，回退标准装"},
         {"metric": "sell_through_rate", "threshold": "<45%", "action": "7 日内清库转标品"}]},
    {"name": "纸尿裤定期购锁价", "gmv_gain": 900, "gross_margin_pct": 0.28, "cash_cost": 180,
     "fulfillment_cost": 60, "cash_path": [-180, -60, 40, 120, 200], "risk_flags": [],
     "stop_conditions": [
         {"metric": "contribution_profit", "threshold": "<0", "action": "解除锁价，恢复目录价"}]},
    {"name": "全站大促", "gmv_gain": 1000, "gross_margin_pct": 0.25, "cash_cost": 480,
     "fulfillment_cost": 150, "cash_path": [-300, -260, -180, 60, 200],
     "risk_flags": ["brand_price_floor_risk", "platform_policy_pending"],
     "stop_conditions": [{"metric": "refund_rate", "threshold": ">8%", "action": "24h 内下线大促会场"}]},
    {"name": "新品辅食冷启动", "gmv_gain": 620, "gross_margin_pct": 0.35, "cash_cost": 90,
     "fulfillment_cost": 40, "cash_path": [-90, -40, 30, 90, 150],
     "risk_flags": ["new_sku_coldstart", "long_lead_time"], "stop_conditions": []},
]
FIXTURE_LIMITS = {"gap": 800, "cash_limit": 500}

ws = build_option_worksheet(FIXTURE_OPTIONS, FIXTURE_LIMITS)
assert ws["columns"] == ["contribution_profit", "cash_peak", "risk_grade"]
assert len(ws["rows"]) == 4, "N 个候选必须全部并排，不得只留最优"
assert [r["name"] for r in ws["rows"]] == ["纸尿裤定期购锁价", "安全座椅捆包", "全站大促", "新品辅食冷启动"]

r0, r1, r2, r3 = ws["rows"]
# 风险档优先：利润最高的捆包排第二，LOW 风险锁价排首选
assert r0["risk_grade"] == "LOW" and r0["contribution_profit"] == 12.0 and r0["cash_peak"] == 240.0
assert r0["feasible"] and r0["blockers"] == [] and r0["engine_trace"] == "bwm-sim-1-纸尿裤定期购锁价"
assert r1["name"] == "安全座椅捆包" and r1["contribution_profit"] == 107.0 and r1["cash_peak"] == 200.0
assert r1["risk_grade"] == "MEDIUM" and len(r1["stop_conditions"]) == 2
# 未达标行不删除：现金流爆限与缺口未补各标 blocker 排尾
assert r2["cash_peak"] == 740.0 and r2["risk_grade"] == "HIGH" and not r2["feasible"]
assert r2["blockers"] == ["CASH_PEAK_BREACH:740.0>500"]
assert r3["contribution_profit"] == 87.0 and r3["risk_grade"] == "MEDIUM"
assert r3["blockers"] == ["NO_STOP_CONDITION", "GAP_NOT_CLOSED:620<800"]

# 风险分档边界（0/3/6 三个上界各压一次）与零垫资路径
assert grade_risk([]) == "LOW" and grade_risk(["long_lead_time"]) == "MEDIUM"
assert grade_risk(["single_supplier_lock", "long_lead_time"]) == "MEDIUM"          # 恰好 =3 上界
assert grade_risk(["brand_price_floor_risk", "single_supplier_lock",
                   "platform_policy_pending"]) == "HIGH"                            # 恰好 =6 上界
assert grade_risk(["brand_price_floor_risk", "single_supplier_lock"]) == "HIGH"
assert grade_risk(["brand_price_floor_risk", "single_supplier_lock", "new_sku_coldstart"]) == "CRITICAL"
assert cash_peak({"cash_path": [50, 30, -10, 20]}) == 0.0

# 停止条件校验三类缺陷分支
assert audit_stop_conditions(
    {"stop_conditions": [{"metric": "cash_peak", "threshold": "", "action": "停"}]}) == [
    "STOP_COND_INCOMPLETE#0=threshold"]
assert audit_stop_conditions(
    {"stop_conditions": [{"metric": "vibes", "threshold": "低", "action": "停"}]}) == ["STOP_METRIC_UNKNOWN:vibes"]
assert audit_stop_conditions({"stop_conditions": [
    {"metric": "cash_peak", "threshold": ">260", "action": "A"},
    {"metric": "cash_peak", "threshold": ">300", "action": "B"}]}) == ["STOP_METRIC_DUPLICATE:cash_peak"]

# 底稿本身可上会；删到只剩单一最优 / 抹掉一栏 / 静默删停止条件，三种载荷都被拒
assert worksheet_guard(ws) == {"valid": True, "problems": []}
assert worksheet_guard(payload([dict(r0)]))["problems"] == ["ROWS_LT_2:单一最优禁止上会"]
trunc = dict(r0)
trunc.pop("cash_peak")
assert "MISSING_COLUMN:纸尿裤定期购锁价/cash_peak" in worksheet_guard(payload([trunc, r1]))["problems"]
silent = dict(r3)
silent["blockers"] = []
assert "SILENT_NO_STOP_CONDITION:新品辅食冷启动" in worksheet_guard(payload([r0, silent]))["problems"]
assert worksheet_guard(payload([r0, r3]))["valid"], "缺陷已用 blocker 显式声明，不得因行内空列表再拒"

print(f"[✓] R38 补强：多方案底稿 {len(ws['rows'])} 行并排（三栏 {'/'.join(WORKSHEET_COLUMNS)}）、"
      f"首选 {r0['name']}（风险档 {r0['risk_grade']}、非利润最高），"
      f"未达标 {r2['name']}/{r3['name']} 带 blocker 保留，单一最优与静默缺字段载荷均被守卫拒绝")
```


---

### R38 fixture 样例（输入 → 期望输出）

最小输入：一条候选方案对象 + 全局约束 `{"gap": 800, "cash_limit": 500}`（单位万元）。

```json
{"name": "纸尿裤定期购锁价", "gmv_gain": 900, "gross_margin_pct": 0.28, "cash_cost": 180,
 "fulfillment_cost": 60, "cash_path": [-180, -60, 40, 120, 200], "risk_flags": [],
 "stop_conditions": [{"metric": "contribution_profit", "threshold": "<0", "action": "解除锁价，恢复目录价"}]}
```

期望输出（该条在 4 方案底稿中的那一行）：`contribution_profit=12.0`（900×0.28−180−60）、`cash_peak=240.0`（累计 −180/−240/−200/−80/120，最低点 −240 取负）、`risk_grade=LOW`（无风险因子）、`feasible=true`、`engine_trace="bwm-sim-1-纸尿裤定期购锁价"`。

完整 4 方案底稿的期望排序（`build_option_worksheet` 输出，逐行）：

| # | 方案 | 贡献利润 | 现金流峰值 | 风险等级 | 停止条件 | 状态 |
|---|---|---|---|---|---|---|
| 1 | 纸尿裤定期购锁价 | 12.0 | 240.0 | LOW | 1 条（利润转负→解除锁价） | 达标，首选 |
| 2 | 安全座椅捆包 | 107.0 | 200.0 | MEDIUM | 2 条（现金峰值>260、动销<45%） | 达标，利润最高但排第二 |
| 3 | 全站大促 | −380.0 | 740.0 | HIGH | 1 条（退款率>8%→下线会场） | 排尾保留，`CASH_PEAK_BREACH:740.0>500` |
| 4 | 新品辅食冷启动 | 87.0 | 130.0 | MEDIUM | 0 条 | 排尾保留，`NO_STOP_CONDITION` + `GAP_NOT_CLOSED:620<800` |

负例（期望被拒，非期望通过）：底稿截成 1 行 → `ROWS_LT_2:单一最优禁止上会`；某行删掉 `cash_peak` 键 → `MISSING_COLUMN:<方案>/cash_peak`；第 4 行的 `blockers` 被抹空却仍无停止条件 → `SILENT_NO_STOP_CONDITION:<方案>`（缺陷必须显式声明，不许静默消失）。

上表每行都对应 ③ 末尾的一条 assert，跑不过直接抛错，不靠人工比表。

---

## ④ 技能关联

- 同席评估配对：[Skill-EnterpriseBench-Strategic-Decision-Eval](Skill-EnterpriseBench-Strategic-Decision-Eval.md)——准入门与本卡执行架构互为前置
- 数据口径互补：[Skill-Enterprise-Analytics-Asset-Flywheel](../09-DataAgent-LLM/Skill-Enterprise-Analytics-Asset-Flywheel.md)——元数据层共用业务实体定义
- 政策仿真参照：[Skill-Platform-Policy-DigitalTwin-Simulation](../15-营销投放分析/Skill-Platform-Policy-DigitalTwin-Simulation.md)——「仿真永不替代灰度」红线同源
- **底稿栏目同源**：[[Skill-Contribution-Profit-Dual-Verify-Gate]] — 三栏之一的贡献利润用同一口径（增量 GMV×毛利率−促销−履约），底稿不得自造边际算法。
- **峰值口径同源**：[[Skill-Cash-Runway-Resource-Constraint-Stress-Model]] — 现金流峰值即该卡的垫资峰/跑道口径，极端冲击压力测试在本卡达标行上做。
- **停止条件下游**：[[Skill-Strategic-Stop-Kill-Decision-Criteria]] — 底稿每行的停止条件是止损门禁的执行入口，阈值上会前签署、执行时不需再议。

---

## ⑤ 商业价值评估

| 维度 | 评估 |
|---|---|
| 落地难度 | 中——元数据层建设是主要成本，引擎本身确定性可测试 |
| 效果杠杆 | 高——经营规划从「拍脑袋+Excel」升级为约束内搜索 |
| 风险点 | LLM 越界产出数字（结构性红线已编码）；约束规格治理需会审制度配套 |
| 母婴适配 | 订阅制纸尿裤 churn 场景直接复用论文案例结构 |
| 输出契约（R38 补强） | 交付物由「单一最优动作」改为「N 行三栏对比底稿 + 每方案停止条件」，未达标方案保留并标 blocker；一次经营会的决策成本降到读表，代价是引擎需多算 3 栏 ×N 行（确定性、可缓存） |
| 新增风险（R38 补强） | 底稿被下游截成首行上会 = 决策链回退且无从追责，故 ③ `worksheet_guard` 强制 N≥2 且禁止静默缺字段；风险权重表若无人会审即成隐性定价器，需绑定治理节 |

---

## R38 补强复跑记录（2026-12-18）

- 抽取 ③ 首块（站点自己的 `section_map` + `_extract_first_code_block` 路径，抽后 234 行与脚本逐字符相同）存 `tmp/scratch/tmp-code3-business-world-model-goal-driven-planning-u10-extracted.py`（tmp 产物不入库，③ 为唯一代码真值），`python3 -I -W error -X hashseed=N`（N=1/7/42）三跑 rc 全 0、stderr 全空、末行 `[✓]`，stdout 三跑逐字节一致（MD5 `0021ddfb5428f8de2f2a0c0e19eb900f`／sha256 `544923ad…b2aad2fb`，两行输出：原 ③ 断言行 + 本次底稿行）；该命令钉不住哈希盐（见下条），这三跑的真实身份是随机盐复跑。
- **哈希口径如实记**：`-X hashseed=N` 不是 CPython 3.12 认识的选项（实测 rc=0 且无任何提示，未知 `-X` 项被静默接受、只落进 `sys._xoptions`，字符串 `hash()` 仍逐进程随机），写成 `-X hash_seed=N` 同样钉不住，且 `-I` 含 `-E` 会丢掉 `PYTHONHASHSEED`（`PYTHONHASHSEED=n python3 -I …` 无效），故这三跑实际跑在**随机盐**下，不是定盐扫描。真正的定盐写法是环境变量配 `-S`（跳 site、保留 env、不带 `-I`）：`PYTHONHASHSEED=1/7/42 python3 -S -W error` 三档 stdout MD5 均为 `0021ddfb5428f8de2f2a0c0e19eb900f`，与早前不带 `-I` 的 `PYTHONHASHSEED=1/7/42 python3 -W error` 扫描、再加 20 次随机盐运行逐字节一致（20/20），所以结论是**输出与哈希盐无关**，不是"三颗种子一致"。结论成立的原因是 ③ 不用内建 `hash()`、不裸遍历 set/dict：三栏与分档边界走声明序元组、行序走 `sorted` 且以 `name` 收尾消歧、`audit_stop_conditions` 的去重用 list 而非 set、垫资峰是单遍累加取最小。
- **分支咬住**：`r0/r1` 两条断言共同锁住排序键的**主次顺序**——若把 `risk_grade` 与 `contribution_profit` 的优先级写反，`r1`（利润最高）会顶到首位，`[r["name"] for r in ws["rows"]]` 即红；`r2` 走 `CASH_PEAK_BREACH` 分支（gmv 达标但现金爆限），`r3` 同时走 `NO_STOP_CONDITION` 与 `GAP_NOT_CLOSED` 两分支且以完整列表相等断言锁定拼接顺序，二者互不遮蔽；`grade_risk` 六条断言逐个压在 0/3/6 三个分档上界上（`=0` LOW、`=1` 与恰好 `=3` MEDIUM、恰好 `=6` 与 `=5` HIGH、`=7` CRITICAL），任一分档上界改写即失败；负例三条各命中 `worksheet_guard` 的不同分支——`ROWS_LT_2`（行数）、`MISSING_COLUMN`（栏位）、`SILENT_NO_STOP_CONDITION`（缺陷未声明），并额外断言 `[r0, r3]` 仍 `valid`，锁住「显式声明可上会、静默抹除不可」这条唯一分界，防止守卫被写成「凡停止条件为空即拒」而把未达标行整体误杀。
- **投影核对（只读，本轮不改 yaml）**：`skill_biz_map.yaml` 本卡条目 `lane=cvs / value_stream=CVS-02 / role_node=C-036 / role_fallback_agt=AGT-001 / deliverable=带证据和适用范围的产品验证结论` 与 `skill_ps_override.yaml` 一句话「LLM 译目标引擎算数字，约束红线元数据固化」仍覆盖补强后的正文语义，判 consistent；两条 `evidence_refs`（「确定性元数据驱动仿真引擎负责全部计算」「收入约束内达成降流失目标」）在补强后原文仍在。若后续要刷写，`deliverable` 可补「多方案对比底稿」字样以贴合本轮改的输出契约。
