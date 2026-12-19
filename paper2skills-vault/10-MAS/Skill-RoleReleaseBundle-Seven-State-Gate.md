---
title: RoleReleaseBundle-Seven-State-Gate — Agent 角色发布七态门禁
doc_type: knowledge
module: 10-MAS
topic: role-release-bundle-seven-state-gate
status: stable
created: 2026-12-17
updated: 2026-12-17
owner: self
source: arxiv:2601.04620
expert_seats:
  - AGT-049
  - MGT-003
  - AGT-050
roadmap_phase: phase4
---

# Skill Card: RoleReleaseBundle-Seven-State-Gate — Agent 角色发布七态门禁

> **论文**：AgentDevel: Reframing Self-Evolving LLM Agents as Release Engineering（arXiv 2601.04620v1，cs.AI，2026-01-08，Fudan University）
> **arXiv**：2601.04620 | **桥梁**：10-MAS ↔ 21-合规决策 ↔ 16-智能体工程 | **画布机制**：`CVS-04 发布放行` | **席位**：`AGT-049`, `MGT-003`, `AGT-050`
> **反直觉来源**：去掉 flip gate 的那版训练分最高，却是唯一产生 bad release 的那版——发布放行不能看分数。
> **业务桥**：客服/补货/选品角色改版不是"跑分变高就上"，而是走 Draft/Evaluated/Shadow/Limited/Production/Quarantined/Retired 七态，每次迁移留一条例级翻转证据；既有 21 域状态机只管运行漂移，不管发布放行。

---

## ① 算法原理

### 核心思想

**实证锚点**（卡内数字均出自 arXiv:2601.04620，节号随注）：WebArena 消融 `[§3.4 Table 3]` 显示，去掉 flip gate 的那版训练分最高（81.0 vs 全管线 78.5），P→F 率却从 3.1% 涨到 14.8%、bad release 从 0 涨到 4；critic 一旦看得见实现，训练分虚高到 83.5、回归率翻倍到 6.7%。**分数最好的那版恰恰最不该发布**。

### 七态与迁移门禁

角色是可发布工件，改进外化成单条版本线，每轮只合成唯一 RC `[§2.1、§2.3]`：
`Draft`（RC + change intent，声明本轮只治哪些症状类，`式10`）→ `Evaluated`（同一 Dtrain 逐例复算，产出 P2F/F2P 翻转集与盲评质量记录，`式8/12-15`）→ `Shadow`、`Limited`（**业务外推，非论文内容**：论文全篇无灰度态，沿用同一回归率口径复核）→ `Production`（`Accept=1` 才 promote，`Accept=0` 丢弃 RC、版本线不动，`式16-18`）→ `Quarantined`（运行期回归超阈即隔离重审，接 21 域漂移状态机）→ `Retired`（停止准则：F2P 连续过小、ρ_P2F 持续上升、门禁连续拒绝、出现过拟合信号，`式19`）。

### 数学直觉

放行是合取不是比较：`Accept = 1 ⇔ ρ_P2F ≤ θ ∧ 修复集中于声明症状类`，其中 `ρ_P2F = |P2F|/(|{x: p(x)=1}|+ε)`（`式14`）。Table 2 十二轮里接受轮 ρ_P2F ≤ 0.7%、拒绝轮最高 4.0%；迭代 11 的 ρ_P2F 只有 0.004 仍被拒（该轮 `|F2P|` 只剩 2、hit rate 由 0.92 掉到 0.67）——门禁判的是翻转结构，不是单一比率。论文刻意不设通用阈值 `[§2.4、Appendix A]`，θ 属业务假设。

## ② 母婴出海应用案例

### 场景1：客服角色 prompt 改版的上线放行

- **业务问题**：退款话术与工具包装一改，原本答对的订单查询被打断；平均分反而上涨，运营按分数放行后客户投诉回升。
- **预期产出**：改版 RC 与在役版本在同一批历史工单上逐例比对，输出 P2F 清单（哪几条由通转败）、F2P 清单与 ρ_P2F；`Accept=0` 即丢弃本轮改动、版本线不动，禁止"改回来了就先上"。
- **三轨验证**：成本是历史工单与 pass 判定 rubric 要先做成可复跑资产；合规上 P2F 清单本身就是"此版不得自动放行"的证据链；风险是没有确定性 scorer 时 pass 位回落到 LLM critic 判定，母婴退款话术偏差会直接进入放行结论（论文 `Appendix A` 承认 critic 仍有偏）。

### 场景2：多角色发布包的灰度与定向隔离

- **业务问题**：补货、选品、客服三个角色同批改版，线上出错时定位不到该回滚哪一条版本线。
- **预期产出**：每个角色保持单条 canonical 版本线与一份 RoleReleaseBundle 门禁记录——诊断脚本、RC diff、critic 输出、翻转清单全部落盘版本化 `[§3.1]`；Shadow/Limited 窗口按角色分别计 ρ_P2F，超阈只把该角色迁入 Quarantined，其余角色不动。
- **三轨验证**：成本是每轮要多跑一次全量回归与轨迹采集（论文 `Appendix A` 记为非平凡开销，不适合快速原型）；合规上七态记录满足 `CVS-04` 要求的可审计放行；风险是多角色并行发布与灰度态均属业务外推，论文只在单 agent 单环境验证。

## ③ 代码模板

```python
STATES = ("Draft", "Evaluated", "Shadow", "Limited", "Production", "Quarantined", "Retired")
EDGES = {("Draft", "Evaluated"), ("Evaluated", "Shadow"), ("Evaluated", "Quarantined"),
         ("Shadow", "Limited"), ("Shadow", "Quarantined"), ("Limited", "Production"),
         ("Limited", "Quarantined"), ("Production", "Quarantined"), ("Production", "Retired"),
         ("Quarantined", "Retired")}
P = ["p1", "p2", "p3", "p4"]            # 当前在役版本通过的例
FAILS = [f"f{i}" for i in range(1, 9)]  # 当前失败的例


def mk(broken, fixed, symptom):
    """构造 {case: (p_cur, p_rc, RC 修复例症状类)}，即式 12-13 的逐例比对输入。"""
    return {c: (1, 0 if c in broken else 1, "ok") for c in P} | {
        c: (0, 1 if c in fixed else 0, symptom if c in fixed else "pending") for c in FAILS}


def flip_gate(rc, intent, th_regress=0.007, min_align=0.60):
    """论文式 16 的证据结构：回归率 + 修复是否落在 change intent 声明的症状类。
    th_regress / min_align 是业务假设，论文 §2.4 刻意不预设通用阈值。"""
    p2f = sorted(c for c, (a, b, _) in rc.items() if a and not b)
    f2p = sorted(c for c, (a, b, _) in rc.items() if b and not a)
    n_pass = sum(1 for a, _, _ in rc.values() if a)
    rho = len(p2f) / (n_pass + 1e-9)                      # 式 14
    aligned = [c for c in f2p if rc[c][2] in intent]      # 原则 (iii) intent 对齐
    accept = bool(f2p) and rho <= th_regress and len(aligned) >= min_align * len(f2p)
    return {"accept": accept, "p2f": p2f, "f2p": f2p, "rho_p2f": round(rho, 3),
            "unaligned": [c for c in f2p if c not in aligned]}


def score(rc): return round(100 * sum(b for _, b, _ in rc.values()) / len(rc), 1)


def transit(m, to, evidence):
    """七态迁移必须逐跳并留门禁记录，跳态即非法。"""
    if (m["state"], to) not in EDGES:
        raise ValueError(f"illegal transition {m['state']}->{to}")
    m["history"].append((m["state"], to, evidence))
    m["state"] = to
    return m


INTENT = {"missing_step"}
RC_HIGH = mk({"p1", "p2"}, set(FAILS[:7]), "wrong_order")   # 高分、高回归、修复全在声明外
RC_LOW = mk(set(), {"f1", "f2", "f3"}, "missing_step")      # 分数略低、零回归、修复对齐
g_high, g_low = flip_gate(RC_HIGH, INTENT), flip_gate(RC_LOW, INTENT)

assert score(RC_HIGH) > score(RC_LOW) and g_high["accept"] is False, "去掉 flip gate 即复刻 Table 3 的 4 次 bad release"
assert g_high["p2f"] == ["p1", "p2"] and g_high["f2p"] == FAILS[:7], "P→F 与 F→P 方向不得互换（式 12-13）"
assert "p1" not in g_high["f2p"] and "f1" not in g_high["p2f"], "回归集只收 p_cur=1∧p_rc=0 的例"
assert g_low["accept"] is True and g_low["p2f"] == [] and g_low["unaligned"] == []
assert flip_gate(mk(set(), {"f1"}, "invalid_tool_arg"), INTENT)["accept"] is False, "修复游离 intent 外应拒"
assert round(28 / 700, 3) == 0.040, "Table 2 迭代 3：|P2F|=28、ρ_P2F=0.040（700 为反推分母，示意口径）"

m = {"state": "Draft", "history": []}
for to, ev in [("Evaluated", g_low), ("Shadow", "影子流量只记录不执行（业务外推）"),
               ("Limited", "灰度 10% 窗口内 ρ_P2F ≤ θ"), ("Production", g_low["accept"]),
               ("Quarantined", "运行期回归超阈，按式 18 回退"), ("Retired", "式 19 停止准则命中")]:
    transit(m, to, ev)
assert m["state"] == "Retired" and len(m["history"]) == 6, "每条迁移都要留门禁记录"
assert {h[0] for h in m["history"]} | {m["state"]} == set(STATES), "七个态都应可达"
try: transit({"state": "Draft", "history": []}, "Production", "跳态")
except ValueError: pass          # Draft→Production 不在 EDGES 内，跳态必须被拒
else: raise AssertionError("Draft 直接上 Production 必须被拒")

print(f"score high/low = {score(RC_HIGH)}/{score(RC_LOW)}  accept high/low = {g_high['accept']}/{g_low['accept']}")
print(f"rho_p2f high = {g_high['rho_p2f']}  p2f = {g_high['p2f']}  unaligned_fixes = {len(g_high['unaligned'])}"
      + "  gate_log = Draft -> " + " -> ".join(h[1] for h in m["history"]))
print("[✓] 角色发布七态门禁测试通过")
```

## ④ 技能关联

- **互补状态机**：[[Skill-Capability-Lifecycle-Drift-Audit-State-Machine]]：既有四态只管运行漂移（ACTIVE→DEGRADED_REVIEW→QUARANTINED→REVALIDATED），本卡补上发布放行侧的七态与翻转证据，二者共用 Quarantined 出口。
- **上游工程位**：[[Skill-Agent-Production-Engineering]]：生命周期管理给出角色在系统中的工程位置，本卡给出该位置上的放行判据与门禁记录。
- **证据载体**：[[Skill-Glass-Box-MAS-Observability]]：trace 是式 3/8 质量记录的载体，没有落盘执行轨迹就没有逐例翻转可比对。
- **对照面**：[[Skill-Self-Improving-Agent-Feedback-Loop]]：反思式自进化把评估、反馈、改写混在 agent 内部，本卡按论文 `§1` 的立场把改进外化为可审计发布线。
- **残余风险**：[[Skill-LLM-as-Judge-Evaluator]]：无确定性 scorer 时 pass 位由 LLM 判定，judge 偏差即门禁的残余不确定性。

## ⑤ 商业价值评估

- **ROI 预估（业务假设，非生产事实）**：母婴客服/补货 Agent 一次误放行（错误退款、错误下单、错误改价）按单次 3–15 万元估损；门禁复用既有回归用例集与判定 rubric，主要成本在每轮全量复跑与轨迹落盘。以"年 12 次角色改版 × 拦截 1–2 次高分带回归版本"为口径，年化避免损失约 20–60 万元（改版次数与单次损均为业务假设）。更大价值是把"谁批准了这版角色上线"变成可回溯记录。
- **实施难度**：⭐⭐⭐⭐☆；难点不在翻转计算，而在先把角色的历史用例、pass 判定口径与症状标签体系做成可复跑、可版本化的资产。
- **优先级**：⭐⭐⭐⭐⭐；凡 Agent 改动直连资金、库存或自动执行权限的角色（席位 AGT-049 / MGT-003 / AGT-050）优先接入，先过 `Accept` 门禁再授写权限。
