---
doc_type: skill-card
module: 11-AI人文
topic: 岗位胜任力与人Agent承接资格审查
title: Skill-Role-Competency-Agent-Qualification-Audit
domain: 11-AI人文
expert_seats: ["AGT-004"]
tags: [competency, qualification, capability-matching, hr, c-017, agt-004]
source: arxiv:2505.06698
created: 2026-12-01
roadmap_phase: phase4
evidence_status: method_only_pending_fixture
---

# 岗位胜任力与人/Agent 承接资格审查（Role Competency & Agent Qualification Audit）

> **归属数字专家**：`AGT-004`（知人 · 组织能力与人事行政） | **画布定位**：`C-017` 能力、资格与协作 · “方法有效 ≠ 具体承接者胜任”

## ① 算法原理

三宝画布明确指出：“写清楚 ≠ 方法已经有效，方法有效 ≠ 具体承接者胜任”。无论是人类岗位还是数字专家 Agent，在承接高风险经营动作（如独立站合规宣称发布、跨境税务核对、供应链主供应商准入）前，必须经过与角色能力矩阵对齐的 **资格审查（Qualification Audit）**。

参考细粒度能力评估框架 **SCAN**（`arXiv:2505.06698`）与能力接地规划（CGAP），本 Skill 定义三维度胜任力匹配度：
1. **硬性准入资格（Hard Prerequisites）**：如持证资质、语言等级、历史无重大失误记录，任一缺失直接否决承接。
2. **能力实现间隙（Capability Realization Gap）**：
   $$\Delta_c = \max(0, R_c - C_c), \quad \text{MatchScore} = 1 - \frac{\sum_c w_c \cdot \Delta_c}{\sum_c w_c \cdot R_c}$$
   其中 $R_c$ 为岗位/任务对维度 $c$ 的要求等级，$C_c$ 为承接者实测等级。
3. **协同补位建议**：若个体或单个 Agent 存在局部能力缺口，输出所需导师带教或伴随复核席位。

**组织能力供需矩阵（R38 补强 · U-13 · 席位 `AGT-004`）**：上面第 2 点的 $\Delta_c$ 原是对「单个承接者 vs 单个岗位」打分；补强把它上移一层，做成**按经营单元聚合的组织能力供需矩阵**。行是 cell = `品牌 × 市场 × 渠道 × 期间`（例 `GenieBrand × US × Amazon × 2026Q1`），每 cell 三列：
- **需求侧 $R_c$**：该 cell 在该期间跑起来所需的能力单元总量 = 各角色 $\sum_c w_c R_c$ × 需求席位数，口径与本卡 MatchScore 分母一致；由本卡（资格审计侧）给出。
- **供给侧 $C_c$**：实际可交付到该 cell 的能力单元 = 过审席位（人 + Agent）实测能力之和，Agent 席位按 [[Skill-Agent-Workforce-Replacement-Calculator]] 的替代覆盖率折减。
- **缺口 $\Delta_c = \max(0, R_c - C_c)$**：该 cell 尚未被满足的组织能力；$\Delta_c > 0$ 记 `GAP`，$=0$ 记 `CLOSED`。

关键纪律：**fail-closed**。某 cell 的 $R_c$ 或 $C_c$ 任一侧缺输入（D-60 §3 治理证据 / Sage fixture 未到位），该 cell 记 `PENDING_FIXTURE`、$\Delta_c$ 置空——**禁止把「没数据」降级成「$\Delta=0$ 已闭合」**，这正是「供需缺口须先补 fixture 再落显式决策」的落点。

**假设清单（业务假设，非生产事实，待 Sage fixture 校准）**：
- 能力维度权重 $w_c$、需求席位数、Agent 折减覆盖率均为本卡内构造的样例值；
- 「过审席位才计入供给」是保守口径，未过审者宁可少算供给（把缺口做大也不虚报闭合）；
- cell 粒度 `品牌×市场×渠道×期间` 取自 Sage 数字专家岗位包的排期维度，非论文给定。

**证据边界（D-60 · `method_only_pending_fixture`）**：本卡只交付供需矩阵的**方法半件**。$R_c/C_c/\Delta_c$ 三列与 `PENDING_FIXTURE` 三态判定在卡内用内存 fixture 跑通、可复算；真实的跨 cell 能力台账、Agent 替代覆盖率、经营单元排期数据都在 Sage 侧，前置未解除。本卡不表示 `AGT-004` 席位已胜任，也不表示任何 cell 的组织能力缺口已在生产环境闭合。

## ② 母婴出海应用场景

1. **人/Agent 混编席位承接资格校验**：在允许数字专家自动起草 FDA/CE 合规宣称或大额采购比价单前，核验其当前版本实测能力是否达标。
2. **跨境团队关键岗位招聘与培训缺口诊断**：针对欧美本土化运营与客服骨干，量化“语言语境、育儿常识、平台规则”三维能力差距并生成针对性培训清单。
3. **高风险任务动态降级兜底**：当承接人或模型版本能力得分低于阈值时，自动要求双人复核或转交资深席位。
4. **组织能力供需矩阵按经营单元体检（R38 补强）**：把「某独立站某季度能否同时跑起合规宣称 + 大额采购 + 客服」这类问题落到 `品牌×市场×渠道×期间` 的 cell 上，逐格给出需求 $R_c$、供给 $C_c$、缺口 $\Delta_c$；缺数据的格子显式挂 `PENDING_FIXTURE`，逼出「先补哪份 fixture 才能定夺」，而不是拍脑袋说够用。

## ③ 代码模板

```python
from typing import Dict, List


def audit_qualification(
    assignee_id: str,
    required_levels: Dict[str, float],
    weights: Dict[str, float],
    observed_levels: Dict[str, float],
    hard_certs_required: List[str],
    hard_certs_held: List[str],
    min_match_score: float = 0.85,
) -> Dict[str, object]:
    """核验承接者（人或 Agent）的硬性资质与多维胜任力匹配度."""
    missing_certs = sorted(set(hard_certs_required) - set(hard_certs_held))
    weighted_req = sum(weights.get(k, 1.0) * req for k, req in required_levels.items()) or 1.0
    weighted_gap = sum(
        weights.get(k, 1.0) * max(0.0, req - observed_levels.get(k, 0.0))
        for k, req in required_levels.items()
    )
    match_score = round(1.0 - weighted_gap / weighted_req, 4)
    skill_gaps = sorted(
        k for k, req in required_levels.items() if observed_levels.get(k, 0.0) < req
    )

    qualified = (not missing_certs) and (match_score >= min_match_score)
    return {
        "assignee_id": assignee_id,
        "match_score": match_score,
        "missing_certs": missing_certs,
        "skill_gaps": skill_gaps,
        "decision": "QUALIFIED" if qualified else "REQUIRE_SUPERVISION_OR_TRAINING",
    }


def capability_units(levels: Dict[str, float], weights: Dict[str, float]) -> float:
    """把一个角色/承接者的多维能力折算成单一加权能力单元（口径与本卡 match_score 分母一致）。"""
    return round(sum(weights.get(k, 1.0) * levels.get(k, 0.0) for k in levels), 4)


def cell_supply_demand(
    cell_key,                       # (brand, market, channel, period)
    demand_levels: Dict[str, float],
    demand_slots: int,
    weights: Dict[str, float],
    supply_assignments,             # [(assignee_id, kind, observed_levels, qualified, agent_offset)]
) -> Dict[str, object]:
    """R38 补强：按经营单元聚合的组织能力供需矩阵（需求 R_c / 供给 C_c / 缺口 Δ_c = max(0, R_c - C_c)）。

    供给侧只计过审席位（qualified=True），Agent 席位按 agent_offset 折减（人类 offset=1.0 全额）。
    缺任一侧输入 → fail-closed 记 PENDING_FIXTURE，Δ 置空，禁止把「没数据」当成「Δ=0 已闭合」（D-60 纪律）。
    """
    if demand_levels is None or supply_assignments is None:
        return {"cell": cell_key, "R_c": None, "C_c": None, "delta_c": None,
                "status": "PENDING_FIXTURE", "assumption": "供需输入缺失，显式决策挂起待 Sage fixture"}
    R_c = round(demand_slots * capability_units(demand_levels, weights), 4)
    contributors = []
    for assignee_id, kind, observed_levels, qualified, agent_offset in supply_assignments:
        if not qualified:
            continue  # 未过本卡资格审查者不进供给面（保守：宁可少算供给、做大缺口）
        eff = round(capability_units(observed_levels, weights) * agent_offset, 4)
        contributors.append((assignee_id, kind, eff))
    C_c = round(sum(c[2] for c in contributors), 4)
    delta_c = round(max(0.0, R_c - C_c), 4)
    return {"cell": cell_key, "R_c": R_c, "C_c": C_c, "delta_c": delta_c,
            "status": "CLOSED" if delta_c == 0.0 else "GAP", "contributors": sorted(contributors),
            "assumption": "权重/席位数为业务假设，待 Sage fixture 校准"}


if __name__ == "__main__":
    req = {"compliance_literacy": 4.0, "domain_judgment": 4.0, "tool_execution": 3.0}
    wts = {"compliance_literacy": 0.4, "domain_judgment": 0.4, "tool_execution": 0.2}
    ok = audit_qualification(
        "EMP-US-01", req, wts,
        {"compliance_literacy": 4.0, "domain_judgment": 3.8, "tool_execution": 3.5},
        ["EU_GPSR_TRAINING"], ["EU_GPSR_TRAINING"],
    )
    assert ok["decision"] == "QUALIFIED"
    gap = audit_qualification(
        "AGT-NEW-V1", req, wts,
        {"compliance_literacy": 2.0, "domain_judgment": 3.0, "tool_execution": 4.0},
        ["EU_GPSR_TRAINING"], [],
    )
    assert gap["decision"] == "REQUIRE_SUPERVISION_OR_TRAINING"
    assert gap["missing_certs"] == ["EU_GPSR_TRAINING"]
    print(f"[✓] 岗位胜任力与承接资格审查测试通过: ok={ok['match_score']} gap={gap['match_score']}")

    # ── R38 补强：组织能力供需矩阵三例（GAP / CLOSED / PENDING_FIXTURE），每分支都被断言咬住 ──
    w_r38 = {"compliance_literacy": 0.4, "domain_judgment": 0.4, "tool_execution": 0.2}
    demand = {"compliance_literacy": 4.0, "domain_judgment": 4.0, "tool_execution": 3.0}
    # 例1 GAP：需求 2 席，供给仅 1 名合格人类 + 1 名未过审 Agent（被剔除）→ R_c > C_c
    cell_gap = cell_supply_demand(
        ("GenieBrand", "US", "Amazon", "2026Q1"), demand, 2, w_r38,
        [("EMP-US-01", "human", {"compliance_literacy": 4.0, "domain_judgment": 4.0, "tool_execution": 3.0}, True, 1.0),
         ("AGT-NEW-V1", "agent", {"compliance_literacy": 2.0, "domain_judgment": 3.0, "tool_execution": 4.0}, False, 0.7)],
    )
    assert cell_gap["status"] == "GAP" and cell_gap["delta_c"] == 3.8        # R_c=7.6 C_c=3.8 Δ=3.8
    assert [c[0] for c in cell_gap["contributors"]] == ["EMP-US-01"]         # 未过审 Agent 不进供给面
    # 例2 CLOSED：单席需求 + 合格人类 + 高覆盖 Agent → C_c ≥ R_c，样例数据内闭合（非声称真实缺口闭合）
    cell_closed = cell_supply_demand(
        ("GenieBrand", "US", "Amazon", "2026Q1"), demand, 1, w_r38,
        [("EMP-US-01", "human", demand, True, 1.0), ("AGT-US-07", "agent", demand, True, 0.6)],
    )
    assert cell_closed["status"] == "CLOSED" and cell_closed["delta_c"] == 0.0
    # 例3 PENDING_FIXTURE：缺供给侧输入 → fail-closed，禁止记为 CLOSED（D-60 前置）
    cell_pending = cell_supply_demand(("GenieBrand", "EU", "Shopify", "2026Q1"), demand, 1, w_r38, None)
    assert cell_pending["status"] == "PENDING_FIXTURE" and cell_pending["delta_c"] is None
    # 方向性：Agent 折减覆盖率升高 → 有效供给升高 → 缺口单调减小
    lo = cell_supply_demand(("B", "M", "C", "P"), demand, 2, w_r38, [("A1", "agent", demand, True, 0.2)])
    hi = cell_supply_demand(("B", "M", "C", "P"), demand, 2, w_r38, [("A1", "agent", demand, True, 0.9)])
    assert lo["delta_c"] > hi["delta_c"]
    print(f"[✓] R38 补强：组织能力供需矩阵三态 {cell_gap['status']}/{cell_closed['status']}/{cell_pending['status']} "
          f"(Δ_gap={cell_gap['delta_c']}，method_only，缺口未声称闭合)")
```

### R38 补强复跑记录（U-13 · 席位 `AGT-004`）

- **抽取方式**：用站点自己的抽取器（`card_structure.code3_block`）取 ③ 的第一个围栏块，原样写入 `tmp/scratch/r38-u13/card-code-role-competency-u13.py`（tmp 产物不入库，③ 为唯一代码真值），批次命令 `python3 -I -W error -X hashseed=<1|7|42>`（该写法钉不住哈希盐，见下条），Python 3.12.13。
- **哈希口径如实写**：`-I` 已隐含 `-E`（屏蔽环境变量并把脚本目录从 `sys.path` 摘掉），而 `-X hashseed` 与 `-X hash_seed` 都不是 CPython 3.12.13 认识的项（未知 `-X` 键静默忽略，实测 `python3 -X hash_seed=7 -c "print(hash('abc'))"` 两次不同），故那三跑本身跑在随机盐下，不是定盐。真定盐写法是去掉 `-I` 走环境变量：`PYTHONHASHSEED=1/7/42 python3 -S -W error <③>`（`-S` 跳 site、保留 env；本卡 ③ 仅标准库，去掉 `-S` 同样生效），实测定盐三跑 stdout 同为 `072531220993c944ff1666059f73c262`、与随机盐三跑逐字节一致，再加 20 次随机盐运行 20/20 一致——结论是**输出与哈希盐无关**而非「三颗 seed 一致」。稳定性来源：③ AST 无 `hash()`；`cell_supply_demand` 的 `contributors` 先 `sorted()` 再返回、`R_c/C_c` 按字面 dict 插入序求和（CPython dict 保序），集合差集（`missing_certs`）也是先 `sorted()` 再进断言与返回。
- **三 seed 结果**：退出码 `0 / 0 / 0`，stderr 三段均 0 字节（`-W error` 下无告警），stdout MD5 均为 `072531220993c944ff1666059f73c262`，末行 `[✓] R38 补强：组织能力供需矩阵三态 GAP/CLOSED/PENDING_FIXTURE (Δ_gap=3.8，…)`；原有 `audit_qualification` 两枚断言（`ok=0.9789 / gap=0.6842`、`QUALIFIED` / `REQUIRE_SUPERVISION_OR_TRAINING`）全部保留未改。
- **分支咬住说明**：5 个变异体全部被断言打断——未过审 Agent 改为计入供给（M1，去 `continue`）→ 例1 `contributors==["EMP-US-01"]` 失败；Δ 方向取反（M2）→ 例1 `delta_c==3.8` 失败；状态恒 `GAP`（M3）→ 例2 `CLOSED` 失败；去掉供给侧 `None` 短路（M4）→ 例3 直接 `TypeError: 'NoneType' object is not iterable`，fail-closed 分支被证伪为必需；漏乘 `demand_slots`（M5）→ 例1 退化为 `R_c=C_c` 使 `GAP` 断言失败。三态 `GAP/CLOSED/PENDING_FIXTURE` 与方向性（覆盖率↑→缺口↓）各自有断言覆盖。
- **与 U-13 另一卡的接口**：本卡供需求侧 $R_c$ 与资格审查口径，供给侧 $C_c$ 的 Agent 折减由 [[Skill-Agent-Workforce-Replacement-Calculator]] 用替代覆盖率给出；两卡共用 cell 键与 `Δ_c=\max(0,R_c-C_c)`、同一 `PENDING_FIXTURE` fail-closed 纪律，字段名一致（`cell/R_c/C_c/delta_c/status`）。
- **未覆盖（method_only 边界）**：真实 Sage 侧跨 cell 能力台账、Agent 替代覆盖率运行日志、经营单元排期数据未跑，本卡只有内存 fixture；缺任一输入走 `PENDING_FIXTURE` 而非 `CLOSED`。本卡不声明 `AGT-004` 席位已胜任或任一 cell 缺口已闭合。

## ④ 技能关联

- **权限隔离**：[Skill-Least-Privilege-Action-Authorization-Gate](../19-风控反欺诈/Skill-Least-Privilege-Action-Authorization-Gate.md)
- **独立复核**：[Skill-Conflict-Of-Interest-Sampling-Audit](../21-合规决策/Skill-Conflict-Of-Interest-Sampling-Audit.md)
- **供给面协同（R38 补强 · U-13）**：[[Skill-Agent-Workforce-Replacement-Calculator]] —— 本卡出需求侧 $R_c$ 与资格审查口径，那张卡按替代覆盖率折减出供给侧 $C_c$ 的 Agent 份额；两卡共用同一 cell 键（品牌×市场×渠道×期间）、同一 $\Delta_c=\max(0,R_c-C_c)$ 与同一 `PENDING_FIXTURE` fail-closed 纪律，拼起来才是完整的组织能力供需矩阵。
- **供给登记（R38 补强）**：[[Skill-Capability-Supply-Registration-Audit]] —— 该卡审「能力被登记 / 实装没有」，本卡审「承接者是否胜任与 cell 是否有缺口」，同为 `AGT-004` 组织能力供需证据链的一环。

## ⑤ 商业价值评估

- **杜绝“有流程无能力”导致的线上事故**：把画布 `C-017` 胜任力原则落成可审计门禁，避免未达标人手或未验证 Agent 直接上岗。
- **聚焦培训与赋能 ROI**：精准定位岗位能力短板，替代泛化培训，缩短新人与新席位的达产周期。
- **组织能力供需矩阵的治理价值（R38 补强）**：把「我们人手够不够」从一句话变成逐 cell 的 $R_c/C_c/\Delta_c$ 三列表，缺数据格子显式挂起——为编制 / 招聘 / Agent 上岗排期提供可复算依据，而非会议口头判断。
- **证据边界（同 ①）**：矩阵为方法半件，上列收益与三列数字均为内存 fixture 上的业务假设；`AGT-004` 席位胜任与生产缺口闭合均未声明，需 Sage 侧 fixture 到位后重定权重与覆盖率。
