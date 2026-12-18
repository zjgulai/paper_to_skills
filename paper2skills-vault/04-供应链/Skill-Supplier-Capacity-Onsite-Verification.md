---
title: Supplier Capacity Onsite-Verification — 供应商产能实地核查
doc_type: knowledge
module: 04-供应链
topic: supplier-capacity-onsite-verification
status: stable
created: 2026-12-17
updated: 2026-12-17
owner: self
source: arxiv:2504.18165
expert_seats:
  - AGT-014
  - AGT-016
roadmap_phase: phase4
---

# Skill Card: Supplier Capacity Onsite-Verification — 供应商产能实地核查

> **论文**：PerfCam: Digital Twinning for Production Lines Using 3D Gaussian Splatting and Vision Models (arXiv 2025, KTH + AstraZeneca)
> **arXiv**：2504.18165 | **桥梁**: 04-供应链 ↔ 21-合规决策 ↔ 16-智能体工程 | **画布机制**: `SA-04 供应商准入 / 实测产能对账` | **席位**: `AGT-014`, `AGT-016`
> **反直觉来源**：PerfCam 的 OEE 链条里 τ_ideal 与 T_planned 是操作员按生产规格自报的（§III.B），停机事件与件数却由相机和传感器实测——同一条公式因此把"自报产能"和"实测产能"放进同一个可对账量。论文测得该读数对 ground truth 平均绝对误差 2.5%（§IV.D），而 320×240 / 0.47 FPS 的那路相机（§IV.B Table I）逐帧准确率跌破 1%（§IV.C）。
> **业务桥**：母婴代工的补货计划长期建立在供应商自报月产能与铭牌标准工时上；铭牌是"理论最快单件"，自报是"你问他他说"。核查的产物不是"达标/不达标"一个布尔值，而是带误差带的实测产能加失效通道清单。
> **数字口径**：卡内数字（2.5%、2–3%、<1%、1.1 s、29 帧、512、440/32/40、1620×1080、320×240、0.47 FPS、第 60–63 分钟）均出自该论文并标节号；偏差阈值、弹性口径、采集时长与金额为 PROJECT_CONSTRUCTION（论文不做供应商审计，也无季节性弹性实测）。

## ① 算法原理

### 核心思想

实证锚点：τ_ideal 与 T_planned 由操作员自报、T_downtime 与 Q_total/Q_good 由传感与视觉实测（§III.B 式(1)–(8)），实测 OEE 对 ground truth 平均绝对误差 2.5%（§IV.D）、累计计数误差 2–3%（§IV.C）——自报与实测同式对账，误差带宽是论文报出的既有事实。

核查把代工厂现场证据拆成自报侧与实测侧两条账，两侧同为单班口径：标准工时不接受铭牌值，改按论文 §IV.A 得 1.1 s 的取数规则由最优工况录像实测——连续两件通过终点工位、两件之间有 ≥2 个空箱缓冲才计入样本（原文口径是两箱之间留两个空箱，不是两箱前后各留）；排产记录与考勤工时逐路交叉，任一路覆盖不足即判通道失效（对应 §IV.C 低帧率与视野错配两路 <1%）；实测产能取合格件数除以班次数，即单班产出。补货计划只能用实测值与实测弹性，自报产能只在偏差落入 0.20 容差内时才升格为可用承诺。

### 数学直觉

偏差是比值不是差值：`deviation = claimed / measured − 1`，两侧同为单班产能；再套 ±2.5% 误差带只给出报告区间。放行是合取式：`可用 = 有效通道 ≥ 2 ∧ 实测标准工时可得 ∧ 0 ≤ OEE ≤ 1 ∧ |deviation| ≤ 0.20`，门控比的是点值偏差，不用区间边缘比较——后者会把有效容差抬到 0.225（容差 0.20 加测量带 0.025），虚高 20% 多的自报照样放行。OEE 越界不作"产能超预期"读，按 §IV.D 第 60–63 分钟并箱致 OEE >1 的教训整窗作废。

### 关键假设与迁移

- 单通道不可信即降级：任何视觉或台账读数都不能直接当产能承诺，须多通道互证（§V.B、§VI Limitations）。
- 强光、阴影、遮挡会让计数通道失效；现场证据量按论文 29 帧增强到 512 张（440/32/40，§IV.C）的规模起步，半天录像即达门槛（采集时长为本项目估算，论文只给标注帧数与四路录像长度，未给采集耗时口径）。
- 迁移只借对账结构：阈值 0.60 与 0.20、季节弹性口径为本项目构造；温度、压力等内在参数视觉看不到（§V.B），须另接传感器与第三方报告。

实测锚点：§IV.B Table I 中 320×240 / 0.47 FPS 的那路相机，§IV.C 逐帧准确率跌破 1%——0.47 FPS 即该路失效通道的实测帧率。

## ② 母婴出海应用案例

### 场景1：玻璃奶瓶新供应商准入核查

- **业务问题**：供应商自报单班产能 900 件、标准工时 30 s/件（铭牌），供 AGT-014 准入评分与 Q4 备货承诺使用；随厂排产记录只覆盖最近三成班次，设备台账与工时抽样的口径互不相容。
- **预期产出**：三路台账互证后给出实测单班产能、自报偏差（含区间）、失效通道清单；铭牌工时被最优工况录像实测值替换；偏差超容差或有效通道不足 2 路即拒绝进入准入通过态。
- **三轨验证**：成本按单次验厂 2 人日加半天录像计；合规上准入档案留存台账、工时与录像三件可追溯证据；风险是遮挡与强光让计数通道失效，被误读成"产能不达标"而不是"通道不可用"。

### 场景2：秋冬婴童外套代工厂弹性实测

- **业务问题**：代工厂称旺季靠加班加外发可爬坡 40%，AGT-016 的补货计划据此下单；上一轮把该自报弹性写进旺季计划，台账件数与实测工时出现第 60–63 分钟式并箱计数的等价矛盾，反算等效 OEE 大于 1。
- **预期产出**：输出实测单班产能、自报偏差区间、失效通道与实测季节弹性，AGT-016 的补货计划只读这一份输出；产能一律单班口径（字段 `measured_shift`），整日计划需另乘班次数，不可把该字段当整日读；旺季爬坡上限取 min(自报弹性, 实测弹性)；等效 OEE 越界的窗口整段作废、不进判定。
- **三轨验证**：成本是旺季驻厂两周的实测窗口；合规上偏差与作废窗口留痕，可回溯到台账与工时原始件；风险是实测样本只落在单一班次或单一班组，把抽样噪声读成产能弹性。

## ③ 代码模板

```python
"""供应商产能实地核查：设备台账 × 排产记录 × 工时三路交叉 + 季节弹性实测 + 自报偏差门控（arXiv:2504.18165）。
机制取自 §III.B（自报侧 τ_ideal/T_planned 与实测侧停机、计数同式）与 §IV.A（标准工时由录像实测）；
偏差阈值、通道覆盖下限与季节弹性口径为 PROJECT_CONSTRUCTION，论文不做供应商产能审计。
产能一律单班口径（与论文 §IV.A 单班 ideal cycle time 一致）：measured_shift = Q_good / 班次数，
下游要整日数自行乘班次数，不得把 measured_shift 当整日读。"""
COVERAGE_MIN, DEV_TOLERANCE, MEASURE_BAND = 0.60, 0.20, 0.025   # 前两个为 PROJECT_CONSTRUCTION；2.5% 是论文 §IV.D 误差带

def re_measured_cycle(intervals, buffers):
    """标准工时不采信铭牌，只取最优工况样本：连续两件间隔且两箱之间缓冲 ≥2 空箱（§IV.A 得 1.1 s 的规则）。"""
    picked = [t for t, b in zip(intervals, buffers) if b >= 2]
    return sum(picked) / len(picked) if picked else None

def oee(tau, planned, downtime, q_total, q_good):
    """式(3)(5)(6)(7)(8)：A=(T_planned-T_downtime)/T_planned, P=τ_ideal×Q_total/T_operating, Q=Q_good/Q_total。"""
    running = planned - downtime
    return (running / planned) * (tau * q_total / running) * (q_good / q_total)

def block(verdict, dead, live):
    return {"verdict": verdict, "dead": dead, "usable_channels": live, "measured_shift": None,
            "deviation": None, "band": None, "elasticity": None, "tau_measured": None, "oee": None}

def verify(factory):
    dead = [c["id"] for c in factory["channels"] if c["coverage"] < COVERAGE_MIN]
    live = len(factory["channels"]) - len(dead)
    if live < 2:                                    # 单通道不采信（§IV.C 低帧率与视野错配两路 <1%）
        return block("UNVERIFIED", dead, live)
    tau = re_measured_cycle(factory["intervals"], factory["buffers"])
    if tau is None:                                 # 无最优工况样本 → 工时侧不可判
        return block("UNVERIFIED", dead + ["cycle_footage"], live)
    score = oee(tau, factory["planned"], factory["downtime"], factory["q_total"], factory["q_good"])
    if score > 1 or score < 0:                      # 台账与工时不自洽（§IV.D 并箱窗口把 OEE 算成 >1 的教训）
        return block("INVALID_READING", dead, live)
    measured = factory["q_good"] / factory["shifts"]         # 单班实测产能；整日 = measured × shifts
    deviation = factory["claimed_shift"] / measured - 1      # 两侧同单班口径；正偏差 = 自报高于实测
    band = (round(deviation - MEASURE_BAND, 4), round(deviation + MEASURE_BAND, 4))   # 只作报告区间
    if deviation > DEV_TOLERANCE:                           # 门控比点值，不用区间边缘（否则有效容差 0.225）
        verdict = "OVERSTATEMENT_BLOCK"             # 自报虚高：该产能不得进补货计划
    elif deviation < -DEV_TOLERANCE:
        verdict = "UNDERSTATEMENT_RECHECK"          # 自报过低：先查台账漏记再采信
    else:
        verdict = "VERIFIED"
    elasticity = factory["peak_shift"] / measured - 1       # 旺季弹性只认实测（PROJECT_CONSTRUCTION，论文无此实测）
    return {"verdict": verdict, "dead": dead, "usable_channels": live, "tau_measured": round(tau, 2),
            "oee": round(score, 4), "measured_shift": round(measured), "deviation": round(deviation, 4),
            "band": band, "elasticity": round(elasticity, 4), "claimed_elasticity": factory["claimed_elasticity"],
            "plan_uplift": round(min(factory["claimed_elasticity"], elasticity), 4)}

CH = [{"id": "equipment_ledger", "coverage": 0.95}, {"id": "schedule_records", "coverage": 0.90}, {"id": "labor_hours", "coverage": 0.93}]
COAT = {"id": "S-婴童外套", "channels": CH, "intervals": [30.4, 29.6, 31.2, 30.8], "buffers": [2, 3, 2, 2],
        "planned": 86400, "downtime": 2400, "q_total": 2460, "q_good": 2400, "shifts": 3, "claimed_shift": 780,
        "peak_shift": 950, "claimed_elasticity": 0.40}        # claimed/peak 同为单班件数
GLASS = {**COAT, "id": "S-玻璃奶瓶", "buffers": [2, 3, 1, 2], "downtime": 5100, "q_total": 1980, "q_good": 1935,
         "claimed_shift": 900, "channels": [CH[0], {"id": "schedule_records", "coverage": 0.31}, CH[2]]}
SINGLE = {**COAT, "id": "S-单通道", "channels": [CH[0], {"id": "schedule_records", "coverage": 0.28}, {"id": "labor_hours", "coverage": 0.40}]}
JOINT = {**COAT, "id": "S-并箱计件", "downtime": 1200, "q_total": 2900, "q_good": 2860}
SHORT = {**COAT, "id": "S-台账漏记", "claimed_shift": 560}

r1, r2 = verify(GLASS), verify(COAT)
assert r1["verdict"] == "OVERSTATEMENT_BLOCK" and r1["dead"] == ["schedule_records"] and r1["deviation"] > 0
assert r1["usable_channels"] == 2 and r1["tau_measured"] == 30.27 and r1["deviation"] > DEV_TOLERANCE
assert r1["measured_shift"] == 645 and r2["measured_shift"] == 800       # 2400/3、1935/3 是单班而非整日
assert r2["verdict"] == "VERIFIED" and r2["tau_measured"] == 30.5 and r2["deviation"] == -0.025
assert r2["band"][0] <= r2["deviation"] <= r2["band"][1] and 0 <= r2["oee"] <= 1 and r2["plan_uplift"] == 0.1875
assert verify(SINGLE)["verdict"] == "UNVERIFIED" and verify(SINGLE)["usable_channels"] == 1
assert verify(JOINT)["verdict"] == "INVALID_READING" and verify(JOINT)["deviation"] is None
assert verify({**COAT, "id": "S-无录像", "buffers": [1, 1, 0, 1]})["dead"] == ["cycle_footage"]
assert verify(SHORT)["verdict"] == "UNDERSTATEMENT_RECHECK" and verify(SHORT)["deviation"] < 0
BORDER = {**COAT, "id": "S-边缘虚高", "claimed_shift": 980}     # dev=+0.225：区间边缘比较会放行，点值门控拦住
assert verify(BORDER)["verdict"] == "OVERSTATEMENT_BLOCK" and verify(BORDER)["band"][0] <= DEV_TOLERANCE
print(f"准入卡点={r1['verdict']} 失效通道={r1['dead']} 实测工时={r1['tau_measured']}s vs 铭牌 30.0s 单班偏差={r1['deviation']}")
print(f"过门={r2['verdict']} OEE={r2['oee']} 实测单班={r2['measured_shift']} 偏差={r2['deviation']} 区间={r2['band']} 弹性 自报{r2['claimed_elasticity']}->进计划{r2['plan_uplift']}")
print("[✓] 供应商产能实地核查测试通过")
```

## ④ 技能关联

- **前置**：[[Skill-Supplier-Qualification-Onboarding-KPI]]：准入 KPI 的产能项必须先过本卡实测门控，否则评分建立在自报值上。
- **下游**：[[Skill-Supplier-Capacity-Planning]]：产能规划消费本卡的实测单班产能与实测弹性（整日口径自行乘班次数），不消费自报月产能。
- **同机制**：[[Skill-Capacity-Constraint-Production-Schedule-KPI]]：排产约束 KPI 用同一套 A×P×Q 分解，本卡判定其输入是否可信。
- **互证口径**：[[Skill-Pharma-Quality-VLM-Consensus-Gate]]：双路差异门禁与本卡多通道交叉同源，单通道一律不自动放行。

## ⑤ 商业价值评估

- **ROI 预估（业务假设，非生产事实）**：母婴代工单款首单备货 3,000–8,000 件，自报单班产能越过 0.20 容差（本卡即拦，如 fixture 自报 900 vs 实测 645 的 +39.5%）却未经核查就进旺季计划，一次即导致断货或加急空运费；单次验厂 2 人日加半天录像折算 $1.5k–$4k，相对一单加急空运 $8k–$20k 的止损成立。金额为 BUSINESS_ASSUMPTION，需用自家 PO 与到货流水回测。
- **实施难度**：⭐⭐⭐☆☆；台账与工时是现成件，难点在排产记录口径统一与现场录像取证规范，算法本身只是一条 OEE 乘式加值域门控。
- **优先级**：⭐⭐⭐⭐⭐；补货计划、准入评分、旺季下单三处直接消费该读数，未验证产能进计划后不可逆。
