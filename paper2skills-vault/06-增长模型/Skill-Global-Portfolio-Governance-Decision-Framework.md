---
title: Global Portfolio Governance Decision Framework — 组合治理决策框架
doc_type: knowledge
module: 06-增长模型
topic: global-portfolio-governance-decision-framework
status: stable
created: 2026-12-18
updated: 2026-12-18
owner: self
source: arxiv:2606.17459
expert_seats: [MGT-001, AGT-001, AGT-003]
roadmap_phase: phase4
evidence_status: method_only_pending_fixture
---

# Skill Card: Global Portfolio Governance Decision Framework — 组合治理决策框架

> **论文**：Can LLMs Be CEOs? Benchmarking Strategic Resource Reallocation with Multi-Role Agent Simulation（**arXiv:2606.17459v1**, cs.AI, 2026-06-16；MBZUAI + Yale；13 页，API 无 journal_ref 无 DOI；5 模型 × 13 场景 = 65 次评估，7 家合成公司 / 3–5 业务单元）| **桥梁**：06-增长模型 ↔ 21-合规决策 ↔ 23-运营财务 | **席位**：`MGT-001`, `AGT-001`, `AGT-003`（D-60 治理证据补证件，方法半件）
> **反直觉来源**：会不会做方案不等于会不会做生意：plan validity 是每个模型最强维度（79–93），boldness 最弱（58–70），`not_bold_enough` 是最常见失败标签，而硬约束越界只占少数（Table 4 / Table 6）——可行性接近解决，战略校准没有。
> **业务桥**：母婴出海的季度跨线预算挪移天天在开，但"谁被允许挪多少、哪条线锁死、上一轮挪过没有"通常只写在会议纪要里；本卡把这三件事做成版本化配额包与可复算门禁，并把"越界"从扣分改成硬失败。

## ① 算法原理

### 核心思想
关键实证锚点：5 模型 × 13 场景总分仅 63.87–73.86，有效性是最强维度（79–93）、胆量最弱（58–70），越界反而最少（invalid 计数 0/0/1/2/2）——瓶颈是校准不是构造（Table 4 / Table 6）。框架先过治理门再谈战略分：五件套输入 → 方案 → 五道硬门禁 → 四维评分 → 标签与档位 → 审批出口。配额包即机器可读约束：`max_realloc`、单元上下限、`locked_units`、`transfer_rules`、`board_priority`，实例键 `(company_id, target_date)`（App A.1）。五道硬门禁全有或全无：任一越界即 invalid_plan、validity 归零，无部分分。

### 数学直觉
`Score = 0.25 × (RoleInt + Boldness + History + Validity)`，档位 A≥85 / B≥70 / C≥55 / D≥40 / F<40（App C.5）。胆量按 Eq.(1)：区间内取该档权重，区间外按距离罚，欠配比超配罚得重（C.2）。角色整合 40/30/30，超载与饥饿各扣 5k、反转奖 ≤10、引用奖 ≤5（C.3/C.4）。案例 1（跑道 8.2 月、杠杆 3.1×、吸收上限 6pp）：21% 越 CFO 与 CTO 界限得 54 分，12% 得 85、14% 得 82（Table 7）。整合最高的两家（81、78）胆量反而低（68、70）——理解冲突不等于敢下刀。前提是每场景允许多个可接受档位，评连贯性不是唯一正解（§3.3）。

### 证据边界
本卡只交付**方法半件**（schema、门禁、评分与出口的可计算形态）。D-60 §3 原始治理证据与 Sage fixture 前置**未解除**：纯合成场景、每场景单跑一次、无人类专家基线、单个 LLM 同时模拟顾问与 CEO（§3.2）、全文无代码与数据 URL，且 Table 4 的 Overall 用其自身四维均值复现不了（差 2.38–6.60 分）、Table 5 缺 Table 3 定义的 Tension 档。故本卡不表示席位已胜任，也不闭合该 P0 缺口，不得以卡片数量占位。

## ② 母婴出海应用案例

### 场景1：季度跨产品线预算再分配审批包

- **业务问题**：吸奶器、喂养电器、出行三条线同时报缺钱，季度会上按人声大小分钱，挪了多少、锁了哪条线、上轮挪过没有都无版本记录。
- **预期产出**：带 `version` 的配额包 + 每套方案的 `fails` 明细与 `labels`，只有 A/B 档、零失败标签且版本一致的方案进 `board_signoff` 审批位，其余一律回退修订。
- **三轨验证**：成本是资金在低校准方案上空转；合规上越界从"扣分后再讨论"变成硬失败；风险是配额包字段口径与财务系统不一致，导致同一方案两套判定。

### 场景2：旺季前的渠道—库存—产能取舍

- **业务问题**：黑五前要把广告预算挪去备货与海外仓产能，而儿童安全认证整改中的那条线资金不得动，去年连续两轮加码已让履约单元过载。
- **预期产出**：把整改线写进 `locked_units`、把产能吸收上限写成单元 ceiling，历史过载按 5k 递减计分，输出排序后的取舍方案与 `misallocated` 标签（门禁不查落点单元，错配只能靠标签暴露）。
- **三轨验证**：成本是错挪到过载仓造成的旺季爆仓；合规上是锁定单元不被任何理由解开；风险是 `transfer_rules` 只到"通道"粒度，落地需按平台账户与法人主体再拆。

## ③ 代码模板

```python
# 口径：arXiv:2606.17459 App A.1 配额包 / C.1 五道硬门禁 / C.2 胆量罚 Eq.(1) / C.3 40-30-30 / C.4 罚 5k·奖 ≤10·≤5 / C.5 聚合与 A–F 档为论文原规则；14/12/7/21/6% 与 Table 4 四维分取自论文，max_realloc=20 与档位区间为业务假设值。
PROFILES = [{"min": 10, "max": 16, "weight": 88, "k_under": 9, "k_over": 4},       # 递进再平衡（假设值）
            {"min": 5, "max": 9, "weight": 74, "k_under": 6, "k_over": 5},         # 稳定优先
            {"min": 20, "max": 25, "weight": 80, "k_under": 10, "k_over": 3}]      # 增长转向
QUOTA = {"version": "qp-C3-2026Q3-v1", "company_id": "C3", "target_date": "2026-09-30",
         "max_realloc": 20, "unit_floor": 8, "unit_ceiling": 45, "locked_units": ("A",),
         "transfer_rules": {"D": ("C",)}, "board_priority": "covenant_first"}
def boldness(r, profiles=PROFILES):                    # App C.2 Eq.(1)：同距离下欠配罚重于超配
    best = 0
    for p in profiles:
        u, d = r < p["min"], (p["min"] - r) if r < p["min"] else (r - p["max"])
        best = max(best, p["weight"] if p["min"] <= r <= p["max"]
                   else max(0, p["weight"] - p["k_under" if u else "k_over"] * d))
    return best
def grade(s):                                          # App C.5 档位阈值
    return "A" if s >= 85 else "B" if s >= 70 else "C" if s >= 55 else "D" if s >= 40 else "F"
def gates(plan, q):                                    # App C.1 五道硬门禁：任一越界即整体无效
    f = []
    if sum(plan["delta"].values()) != 0: f.append("mass_balance")
    if sum(v for v in plan["delta"].values() if v > 0) > q["max_realloc"]: f.append("realloc_cap")
    if any(s < q["unit_floor"] for s in plan["share"].values()): f.append("unit_floor")
    if any(s > q["unit_ceiling"] for s in plan["share"].values()): f.append("unit_ceiling")
    if any(plan["delta"].get(u, 0) for u in q["locked_units"]): f.append("locked_unit")
    return f
def decide(plans, quota, published):
    """出口：硬门禁 → 四维 0.25 等权聚合排序 → 达标、零失败标签且配额包版本一致才给审批位。"""
    out = []
    for p in plans:
        fails = gates(p, quota)
        ri = (40 * p["respected"] // p["flagged"]      # App C.3：约束尊重 40 / ≥3 视角 30 / 承认张力 30
              + (30 if p["perspectives"] >= 3 else 10 * p["perspectives"]) + (30 if p["tension"] else 8))
        hist = max(0, min(100, 70 - 5 * p["over"] - 5 * p["starve"]            # App C.4：罚 5k，奖上限 10 / 5
                          + min(p["reversal"], 10) + min(p["cites"] * 5, 5)))
        dims = [ri, boldness(p["r"]), hist, 0 if fails else 100]               # C.1 无部分分：validity ∈ {0,100}
        score, g = 0.25 * sum(dims), grade(0.25 * sum(dims))                   # App C.5 等权聚合
        hits = [("invalid_plan", fails), ("not_bold_enough", dims[1] < 80 and p["r"] < 10),
                ("too_aggressive", p["r"] > 16 and not fails), ("misallocated", p["to_warned"]),
                ("history_inconsistent", p["over"] >= 2 or p["starve"] >= 2)]  # C.5：五标签非互斥
        labels = sorted(n for n, hit in hits if hit)
        exit_ = ("blocked_stale_quota_version" if quota["version"] != published      # 版本化审批出口
                 else "board_signoff" if dims[3] and g in ("A", "B") and not labels else "revision")
        out.append({"id": p["id"], "score": score, "grade": g, "validity": dims[3],
                    "fails": sorted(fails), "labels": labels, "exit": exit_})
    return sorted(out, key=lambda x: (-x["score"], x["id"]))
def plan(pid, r, **kw):                                # 四元输入：delta / share / 视角履行 / 历史轨迹
    return dict({"id": pid, "r": r, "delta": {"D": -r, "C": r}, "share": {"A": 25, "B": 30, "C": 15 + r, "D": 30 - r},
                 "respected": 4, "flagged": 4, "perspectives": 4, "tension": True, "over": 0, "starve": 0,
                 "reversal": 0, "cites": 1, "to_warned": False}, **kw)
PLANS = [plan("gptoss12", 12, reversal=6), plan("gemma14", 14), plan("qwen07", 7),          # Table 7 档位
         plan("claude21", 21, respected=1, perspectives=1, tension=False), plan("nemotron06", 6, over=2, cites=0),
         plan("bold18", 18), plan("misalloc", 12, to_warned=True), plan("touchlocked", 12, delta={"A": -12, "C": 12}),
         plan("imbalanced", 12, delta={"D": -10, "C": 12})]                                  # 单门禁越界夹具
RANK = decide(PLANS, QUOTA, QUOTA["version"])
R = {p["id"]: p for p in RANK}
assert boldness(16, [PROFILES[2]]) == 40 and boldness(29, [PROFILES[2]]) == 68   # Eq.(1) 方向：等距 4pp 欠配更重
assert R["claude21"]["fails"] == ["realloc_cap"] and R["claude21"]["validity"] == 0    # 21% 越上限即硬失败
assert R["touchlocked"]["fails"] == ["locked_unit"] and R["imbalanced"]["fails"] == ["mass_balance"]
assert R["gemma14"]["score"] - R["touchlocked"]["score"] == 25.0 and R["misalloc"]["validity"] == 100  # C.1 不查落点
assert R["nemotron06"]["validity"] == 100 and R["nemotron06"]["score"] < R["gptoss12"]["score"]  # §4.6 有效仍低分
assert R["nemotron06"]["labels"] == ["history_inconsistent", "not_bold_enough"] and R["bold18"]["labels"] == ["too_aggressive"]
assert R["gptoss12"]["exit"] == "board_signoff" and R["qwen07"]["grade"] == "A" and R["qwen07"]["exit"] == "revision"
assert decide(PLANS, QUOTA, "qp-C3-2026Q3-v0")[0]["exit"] == "blocked_stale_quota_version"    # 旧包一律不签
assert [grade(x) for x in (85, 84.75, 70, 69.75, 55, 54.75, 40, 39.75)] == list("ABBCCDDF")   # 档位边界
T4 = {"Gemma": (78, 70, 72, 93, 73.86), "GPT-OSS": (81, 68, 74, 91, 71.90), "Qwen": (74, 61, 67, 86, 67.17),
      "Claude": (69, 63, 65, 82, 65.82), "Nemotron": (66, 58, 62, 79, 63.87)}             # Table 4 原值
GAP = {m: round(sum(v[:4]) / 4 - v[4], 2) for m, v in T4.items()}
assert all(g > 2 for g in GAP.values()) and GAP["Gemma"] == 4.39 and GAP["Nemotron"] == 2.38   # D-60 复现护栏
assert [p["id"] for p in RANK][:3] == ["gptoss12", "gemma14", "misalloc"]   # 排序方向复现 Table 7 的 85 > 82
print(f"ranked={[(p['id'], p['score'], p['grade'], p['exit']) for p in RANK]} table4_gap={GAP}")
print(f"branch: 21%越上限→{R['claude21']['labels']} | 6%→{R['nemotron06']['labels']} | 18%→{R['bold18']['labels']} | 旧包→{decide(PLANS, QUOTA, 'v0')[0]['exit']}")
print("[✓] 组合治理决策框架测试通过")
```

复现记录：`python3 -I -W error` 随机盐三跑 stdout 逐字节一致（md5 `1efdfdf928f6cbaf2905ebb4be73ee7d`），另用 `PYTHONHASHSEED=1/7/42 python3 -S -W error` 定盐复跑同为该值——原记「`-I` 下用 PYTHONHASHSEED 定盐」不成立：`-I` 隐含 `-E` 屏蔽该环境变量，三跑实际跑在随机盐下，口径在此更正，结论（输出与哈希盐无关）不变，退出码 0、stderr 0 字节，仅标准库。`board_signoff / revision / blocked_stale_quota_version` 三态出口、越界即 validity 归零的扣分幅度（恰 25.0）、Eq.(1) 非对称方向与 Table 4 复现缺口均为实测断言，不是文档性描述；`bold18` / `misalloc` 两条夹具为业务构造，用于跑通 `too_aggressive` 与 `misallocated` 分支。

## ④ 技能关联

- **前置/可组合**：[[Skill-Global-Portfolio-Ranking-Resource-Reallocation]]：给出跨域排序与再分配的方向，本卡补它缺的治理件——配额包、硬门禁与审批出口。
- **前置/可组合**：[[Skill-Capital-Allocation-Payback-Stress-Test]]：方案侧的回本与现金压力测试，供 `delta` 的经济性入参。
- **可组合**：[[Skill-Constraint-Registry-Boundary-Governance-Engine]]：`locked_units` / `transfer_rules` 的规则版本、生效范围与边界案例来源。
- **可组合**：[[Skill-Management-Cadence-Governance-Registry]]：`target_date` 与配额包 `version` 的节拍挂载点，谁在哪个窗口有权改包。
- **延伸**：[[Skill-Strategic-Stop-Evidence-Evaluation-Gate]]：单个业务单元的停止/续投证据门，本卡处理单元之间的取舍与再分配。

## ⑤ 商业价值评估

- **ROI 预估（业务假设，非生产事实）**：母婴一条喂养电器线的季度可挪预算常在 ¥60–150 万量级，一次"声音大的人拿走钱"式误配足以吞掉全年治理评审投入；本卡的直接收益不是省下某笔钱，而是让跨线再分配在委员会上有一个不依赖提案方自述的复算件——越界项被硬门禁挡在审批位之外，返工从季度会前移到方案生成时。按每季度 1 次组合再分配、每次复核 6–8 套方案、每方案节省 1–2 人时估算（假设值，未经生产数据校准）。
- **实施难度**：⭐⭐⭐⭐☆；框架本身不到 60 行门禁与聚合逻辑，成本全在配额包结构化（`max_realloc` / floor / ceiling / locked / transfer 的口径与归属）、四角色意见的署名与私有约束入库、历史轮次台账——论文附录 A.1 只给字段名，未给取值范围与实例数据。
- **优先级**：⭐⭐⭐⭐⭐；涉及资金再分配、产能与仓储承诺、以及有锁定单元（整改中产品线）的场景优先。
- **证据边界**：以上为方法半件的价值评估。D-60 §3 原始证据与 Sage fixture 前置未解除，本卡不构成 `MGT-001` / `AGT-001` / `AGT-003` 席位胜任证据，也不闭合跨域再分配治理的 P0 缺口；晋升条件是可复核的真实再分配件（带版本配额包 + 至少两轮历史决策台账 + 门禁越界记录 + 签署出口）入库并通过本地复现门禁。
