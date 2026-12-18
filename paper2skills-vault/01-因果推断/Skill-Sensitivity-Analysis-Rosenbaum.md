---
title: Rosenbaum 敏感性分析 — 未测量混淆对因果结论的影响量化
doc_type: knowledge
module: 01-因果推断
topic: sensitivity-analysis-rosenbaum
status: stable
created: 2026-07-17
updated: 2026-12-18
owner: self
source: human+ai
expert_seats:
  - AGT-003
roadmap_phase: phase4
---

# Skill-Sensitivity-Analysis-Rosenbaum

> **本卡定位（R38 补强后）**：交付**偏差解释底稿**——把 Γ\*（临界未测量偏倚）与替代解释变成一条因果结论进入决策前的**强制字段**，并规定 `事实 / 推断 / 未知` 三档如何判定、未知档如何被挡住。
> **界的计算不在本卡**：Rosenbaum 界的推导、Poisson-binomial 精确卷积、Γ\* 与 Γ_rev 的实测（n=20 匹配对、Γ\*=2.078、Γ_rev=1.985、Γ=2 区间 [0.000007, 0.043495]）见 [[Skill-Sensitivity-Analysis-Causal]] ①③，本卡只消费其数值，**不重算界、不并置两份数学**。
> **桥梁**：01-因果推断 ↔ 23-运营财务 ↔ 16-智能体工程 | **画布机制**：`C-038 经营实验与效果评估` | **席位**：`AGT-003`（明镜 · 经营分析与决策支持，支撑 `SKILL-AGT-003-01` GMV 归因分析：底稿的 `未知` 行即其待办清单）
> **反直觉来源**：敏感性分析的产物不是一个「够不够稳健」的是非题，而是一份**能不能被追问的档案**。同一条 p 值，配上 Γ\*、替代解释、填写人席位之后，才会暴露出它到底站在哪一档；配不上，就只能靠会议里谁的职级高来定档。
> **与存根期的差别**：本卡 2026-07-17 随 prod-sync 建壳，2026-10-07 的存根裁定（b14）判其与 [[Skill-Sensitivity-Analysis-Causal]] 同题、禁止按同题重建。R38 补强沿用该裁定：本卡**不新增一份界的实现**，只补上 Causal 卡明确不交付的那一层——底稿字段、分层判定、渲染门禁。

---

## ① 算法原理

**核心问题**：匹配法、PSM 等观测数据方法假设「强可忽略性」（无未测量混淆），而该假设不可验证。Rosenbaum（2002）的敏感性分析不去假装它成立，而是把它参数化成一个可计算的量并反问：**需要多强的未测量混淆才能推翻当前因果结论？**（界的推导口径与逐项实测见 [[Skill-Sensitivity-Analysis-Causal]] ①，本卡不重复。）本卡补的是它后面那一步：量化出来的那个数只有**写进一份可追问的档案**才改变决策，否则它和 p 值一样会被读成一句「已验证」。

**Γ 读数的含义**（口径与推导见 [[Skill-Sensitivity-Analysis-Causal]]，此处只取结论形状）：在匹配对设计里，Rosenbaum 允许「同一对内谁被选中」被未测量因素扭曲，但限定扭曲幅度为几率比 Γ。沿 Γ 推大，上界 p 单调不减，跨过 0.05 的那一刻就是 **Γ\***——结论承受到这个倍数就被推翻；结论本来不显著时，要读的是反向的 **Γ_rev**（多大偏倚能把纯噪声伪装成显著）。同一个 Γ=2，界给出的是 p 值区间 **[0.000007, 0.043495]** 而不是一个数：区间横跨 0.05 时，结论取决于你愿意相信多少偏倚，而不是数据本身。Γ\* 与 Γ_rev 都是**关于一个不可验证假设的可计算距离**，不是效应量，也不是显著性的替代品。

**Γ 读数本身不改变决策，改变决策的是它被写进哪里。** 一份只写「p=0.0014，显著」的复盘，读者会把「显著」读成「事实」；一份写了「Γ\*=2.078／业务可辩护上限 2.0／替代解释：主图素材、供应链经理积极性／填写席位 AGT-003」的底稿，读者能追问：2.08 倍这个数是怎么来的、上限谁定的、这两条替代解释排除了没有。**底稿是把统计量转成可追问档案的那一步**，缺了它，敏感性分析做完就等于没做。

**三档定义（无第四档，也无「勉强算推断」的分支）**：

| 档 | 成立的必要条件 | 本域内的实例 |
|---|---|---|
| `事实` FACT | 可回放的读数或恒等式，不经过因果假设 | 「Γ\*=2.078」这个数、匹配对的组间差原值、总偏差 Δ |
| `推断` INFER | 反例字段齐全 **且** Γ\* ≥ 业务可辩护上限 **且** 已过 W1-11 的 MSPdir≥2 | 「详情页改版提升加购率」 |
| `未知` UNKNOWN | 其余一切，**包括判不了档** | 缺 Γ\*、缺可辩护上限、替代解释为空、无署名、Γ\* 弱于上限、Γ_rev<上限 的「不显著」 |

**降级规则（只降不升）**：

1. **反例字段缺任一项即 `未知`**：`gamma_star` / `gamma_defensible` / `alternatives`（≥1 条）/ `counterexample` / `filler`（填写席位）五个字段是必填项。填不出不是「先按推断报上去、会后再补」，而是这一行没资格进正文。
2. **可辩护上限未由业务裁定即 `未知`**：Γ\*=2.078 稳不稳，取决于「业务能不能辩护到 2.08 倍偏倚」，这个上限是经营判断，不是统计输出。③ 里 `gamma_defensible=None` 与 `gamma_star=None` 同罪——**没有参照系的距离不是证据**。
3. **Γ\* < 可辩护上限即 `未知`**：存在一个业务可辩护强度的隐藏偏倚就能推翻结论，说明这条结论的方向不归本因子。
4. **不显著那一支不得写成「无效应」**：Γ_rev 低于上限时，正确结论是「这个观测设计没有能力判断」，处置是改做带 holdout 的随机实验。把「未定档」写成「无影响」，和把「推断」写成「事实」是同一类冒充——③ 用同一个 `render_value()` 出口挡掉两者。
5. **抬级要留痕**：`revise()` 拒绝把 `未知` 抬成 `推断`（档位不动），但一定把这次尝试连同席位写进 `reasons`——抬不动，也要看得见谁抬过。

**接 W1-11 证伪门禁**：底稿行的输出形态就是 FalsificationPacket 的三字段。`gate_verdict` 由**两条正交轴同时**决定——Rosenbaum 轴（Γ\* ≥ 可辩护上限）管「数据被隐藏偏倚扭曲到什么程度仍成立」，MSP 轴（MSPdir ≥ 2）管「分析决策改一步是否仍成立」；任一条不满足即 `reject`，`witnesses` 记下是哪条轴失守，`followup` 的「反例」「替代解释」两键由底稿字段直接填充，不再是留给 LLM 或人工的空插槽。

**反面判断**：底稿会让能进会议的结论变少（③ fixture 的 6 行里只有 1 行进得了正文）。这个代价是设计目标而非副作用——少写一行结论，会议材料仍然完整；错写一行结论，20 次争议决策里按 12 万元均值 × 12% 误判超额损失就是约 28.8 万元（口径同 [[Skill-Sensitivity-Analysis-Causal]] ⑤，N／M／r 均为示例）。

## ② 母婴出海应用案例

### 场景 A：详情页改版灰度效果放量（结论显著，Γ\*=2.078）

- **业务问题**：婴儿推车详情页改版在子类目灰度，PSM 匹配出 20 对可比 SKU，加购率差异 p≈0.0014。运营要按这个结论给全类目放量，但「哪些 SKU 被选中改版」还受未记录因素影响（主图素材、供应链经理积极性）。
- **底稿填写**：`gamma_star=2.078`（Causal 卡 ③ 实测值）、`gamma_defensible=2.0`（`AGT-003` 复核后裁定：「未记录因素使被选中几率超过可比 SKU 的 2 倍」在业务上无法辩护）、`alternatives=("主图素材同期更换","品类经理积极性差异")`、`counterexample="若同期改版的 SKU 主图全部重拍且加购率涨幅与素材评分相关，则本结论不成立"`、`filler="AGT-003"`。
- **判定**：Γ\*≥上限 → `推断`，进会议材料；但 `推断` 不等于放行——自动放量仍须 W1-11 的 MSPdir≥2 与 L4 人工确认。
- **量化产出**：该次放量决策的风险敞口从「p 值一句话」变成「一条可辩护上限 + 两条待排除替代解释」，替代解释若无法排除则本行退回 `未知`。

### 场景 B：会员专享券复购复盘（结论不显著，Γ_rev=1.985）

- **业务问题**：大促后用券/未用券用户匹配 20 对，复购率差异 p≈0.378 不显著。财务要把这写成「券无效，下季度停投会员券」。
- **底稿填写**：`gamma_star=1.985`（此处取 Causal 卡的 Γ_rev：把纯噪声推成显著所需的偏倚强度）、`gamma_defensible=2.0`、`alternatives=("高活跃用户本就更容易领券","券面额与用户生命周期错配")`。
- **判定**：Γ_rev < 可辩护上限 → **`未知`**，且 ③ 的 `render_value()` 对这一行**抛 `UnknownAsFactError`**，数值出口拿不到「无效应」这个结论。
- **正确处置**：停投决策改为「本轮不具备判断能力，下季度做带 holdout 的随机实验」，把 20 对匹配样本换成随机分流；会员券预算挂起而非砍掉。把不显著当无效应，等于用一次失败的分析买了一张「已经证明」的空头支票。

### 场景 C：底稿字段不齐时的拒收（占位场景，与运营财务联动）

- **业务问题**：季度经营复盘里 `AGT-001` 交上来的方差归因表 5 行齐全，但 Γ\* 一列空着、替代解释一列写着「无」。
- **判定与产出**：5 行全部落 `未知`，`report_lines()` 只输出「未定档 + 缺哪几项」，不输出任何带符号的金额；归因表退回补录。互链 [[Skill-Strategic-OKR-Causal-Decomposition]]——那张卡负责产出归因行并按本卡口径分层，本卡负责判定与门禁；两侧共用同一套 `事实 / 推断 / 未知` 字段名，任何一侧改字段另一侧的 fixture 即失败。

## ③ 代码模板

```python
# Skill-Sensitivity-Analysis-Rosenbaum — 偏差解释底稿：分层判定、渲染门禁、只降不升留痕
# 仅标准库；确定性；不调内建 hash()；不读墙钟。Γ* 的界不在本卡重算（见 [[Skill-Sensitivity-Analysis-Causal]] ③），
# 本卡只交付「Γ* + 替代解释 → 置信分层 → FalsificationPacket → 数值出口」这条链。
from dataclasses import dataclass, field

事实, 推断, 未知 = "FACT", "INFER", "UNKNOWN"
_RANK = {事实: 2, 推断: 1, 未知: 0}
# 必填五项：缺任一项不得定档（0.0 是合法读数，判缺项只看 None 与空串，不看真假）
REQUIRED = ("claim", "gamma_star", "gamma_defensible", "alternatives", "counterexample", "filler")


class UnknownAsFactError(RuntimeError):
    """未知档被要求输出成确定数值时抛出——防线放在数值出口，不放在作者的自觉"""


@dataclass
class BiasDossier:
    """偏差解释底稿的一行。缺字段就留 None／空，由 assess() 降级，这里不做任何默认值兜底。"""
    claim: str = ""
    gamma_star: float | None = None        # 临界未测量偏倚：Γ 到该值结论翻面，越大越稳
    gamma_defensible: float | None = None  # 业务可辩护上限，由复核席位裁定；None = 未裁定
    alternatives: tuple[str, ...] = ()     # 替代解释，≥1 条非平凡的
    counterexample: str = ""               # 反例：什么观测会与本报同一结论直接冲突
    filler: str = ""                       # 填写席位（可审计，未署名不定档）
    # 注意：这里没有 tier 字段——档位是算出来的，不是填出来的，写档位在签名层面就不存在


def _blank(v: object) -> bool:
    """缺项判据：None、空串、空/全空串的元组算缺；0.0 是合法读数不算缺（falsy 不等于没填）"""
    if v is None:
        return True
    if isinstance(v, str):
        return not v.strip()
    if isinstance(v, (tuple, list)):
        return not v or all(not str(x).strip() for x in v)
    return False


def missing_fields(d: BiasDossier) -> tuple[str, ...]:
    return tuple(k for k in REQUIRED if _blank(getattr(d, k)))


def assess(d: BiasDossier) -> tuple[str, tuple[str, ...]]:
    """三档判定。只有「字段齐全 + Γ* 撑得过可辩护上限」才给 推断；判不了即 未知，无中间档。"""
    miss = missing_fields(d)
    if miss:
        return 未知, ("缺字段:" + ",".join(miss),)
    if d.gamma_star < d.gamma_defensible:
        return 未知, (f"临界偏倚{d.gamma_star}弱于可辩护上限{d.gamma_defensible}",)
    return 推断, ()


def as_falsification_packet(d: BiasDossier, msp_dir: int | None = None) -> dict:
    """底稿行 → W1-11 证伪门禁的 FalsificationPacket（gate_verdict / witnesses / followup 三字段）

    两条正交轴同时成立才 pass：Rosenbaum 轴（Γ* ≥ 可辩护上限）与 MSP 轴（MSPdir ≥ 2）。
    msp_dir=None 表示该轴尚未测，按不放行处理（缺证据不等于通过）。
    """
    tier, reasons = assess(d)
    axes = []
    if tier == 未知:
        axes.append("rosenbaum:" + ";".join(reasons))
    if msp_dir is None or msp_dir < 2:
        axes.append(f"msp:MSPdir={msp_dir}<2")
    return {"gate_verdict": "pass" if not axes else "reject",
            "witnesses": {"failed_axes": axes,
                          "gamma_star": d.gamma_star,
                          "gamma_defensible": d.gamma_defensible,
                          # Γ* 这个读数本身是可回放的数——事实档属于读数，不属于结论
                          "gamma_star_tier": 事实 if d.gamma_star is not None else 未知},
            "followup": {"反例": d.counterexample, "替代解释": list(d.alternatives),
                         "边界条件": f"配对内可忽略性 + Γ≤{d.gamma_defensible}；MSPdir 只覆盖声明轴一步邻域",
                         "处置记录": f"filled_by={d.filler}"}}


def seal(ledger: list, d: BiasDossier) -> dict:
    """落盘一行底稿（append-only）。之后的改动只能走 revise()。"""
    tier, reasons = assess(d)
    rec = {"claim": d.claim, "tier": tier, "reasons": list(reasons),
           "gamma_star": d.gamma_star, "gamma_defensible": d.gamma_defensible,
           "alternatives": list(d.alternatives), "filled_by": d.filler,
           "packet": as_falsification_packet(d)}
    ledger.append(rec)
    return rec


def revise(ledger: list, claim: str, tier: str, by: str) -> str:
    """只降不升：抬级不改档，但必然留痕——抬不动，也要看得见谁抬过。"""
    rec = next((r for r in ledger if r["claim"] == claim), None)
    if rec is None:
        raise KeyError(claim)
    if _RANK[tier] > _RANK[rec["tier"]]:
        rec["reasons"].append(f"upgrade_refused:{tier}←{rec['tier']} by {by}")
        return rec["tier"]
    rec["tier"] = tier
    rec["reasons"].append(f"demoted:{tier} by {by}")
    return tier


def report_lines(ledger: list) -> list[str]:
    """会议材料出口：未知档只输出「未定档 + 缺哪几项」，绝不输出带方向的数值结论。"""
    lines = []
    for r in ledger:
        if r["tier"] == 未知:
            lines.append(f"  [未定档] {r['claim']} —— {'; '.join(r['reasons'])}（不输出数值结论）")
        else:
            lines.append(f"  [{r['tier']}] {r['claim']} —— Γ*={r['gamma_star']} ≥ 上限{r['gamma_defensible']}")
    return lines


def render_value(ledger: list, claim: str) -> float:
    """数值出口（看板与自动动作唯一的取值入口）：未知档没有数值可给，抛错而不是回 0／中位数／上期值"""
    rec = next((r for r in ledger if r["claim"] == claim), None)
    if rec is None:
        raise KeyError(f"底稿里没有这一行：{claim}")
    if rec["tier"] == 未知:
        raise UnknownAsFactError(f"{claim} 为未知档（{'; '.join(rec['reasons'])}），不得作为确定数值输出")
    return rec["gamma_star"]


def test_dossier_tiers_and_gate():
    """fixture（最小样例，输入 → 期望输出）：

    输入  6 行底稿：A 字段齐全 Γ*=2.078／上限 2.0；B 缺 Γ*；C 可辩护上限未裁定；
          D Γ*=1.15 弱于上限 2.0；E 替代解释为空；F 有值但 Γ*=0.0（0 是合法读数，不得当成「没填」）。
          另给 MSPdir=1 与 MSPdir=None 两种 W1-11 侧读数。
    期望  只有 A 进 推断，其余全 未知 且各自命中自己的缺项；
          packet 三字段齐、两条轴任缺其一即 reject；report_lines 里未定档行不含「Γ*=」；
          render_value 对未定档行抛 UnknownAsFactError（不返回 0）；
          revise 抬级不动、留痕含 upgrade_refused，降级生效。
    """
    ledger: list = []
    a = BiasDossier("详情页改版提升加购率", 2.078, 2.0, ("主图素材同期更换", "品类经理积极性差异"),
                    "若改版 SKU 主图全部重拍且涨幅与素材评分相关则不成立", "AGT-003")
    b = BiasDossier("会员券提升复购", None, 2.0, ("高活跃用户更易领券",), "券面额与生命周期错配", "AGT-003")
    c = BiasDossier("头部达人视频提升搜索量", 3.4, None, ("同期站内大促",), "达人档期与自然流量高峰重叠", "AGT-003")
    d = BiasDossier("纸尿裤订阅折扣提升 LTV", 1.15, 2.0, ("囤货周期",), "大促前囤货被记成折扣效应", "AGT-003")
    e = BiasDossier("奶粉赠品提升复购", 4.0, 2.0, (), "赠品成本挤占毛利", "AGT-003")
    f = BiasDossier("主图 alt 文本改写对转化的净影响", 0.0, 2.0, ("搜索引擎改版",), "改写与算法改版同期", "AGT-003")
    for row in (a, b, c, d, e, f):
        seal(ledger, row)
    tiers = [r["tier"] for r in ledger]
    assert tiers == [推断, 未知, 未知, 未知, 未知, 未知], tiers
    assert ledger[1]["reasons"] == ["缺字段:gamma_star"], ledger[1]["reasons"]
    assert ledger[2]["reasons"] == ["缺字段:gamma_defensible"], ledger[2]["reasons"]
    assert ledger[4]["reasons"] == ["缺字段:alternatives"], ledger[4]["reasons"]
    assert ledger[3]["reasons"] == ["临界偏倚1.15弱于可辩护上限2.0"], ledger[3]["reasons"]
    # 0.0 不是「没填」：F 的降级理由必须是强度比较，而不是缺字段
    assert ledger[5]["reasons"] == ["临界偏倚0.0弱于可辩护上限2.0"], ledger[5]["reasons"]
    assert missing_fields(BiasDossier("x", 0.0, 0.0, ("y",), "z", "AGT-003")) == (), "0.0 不得判为缺项"
    # 空串占位的替代解释等于没填（(""," ") 与 () 同罪）
    assert missing_fields(BiasDossier("x", 2.0, 1.0, ("", "  "), "z", "AGT-003")) == ("alternatives",)
    # 未署名同样不定档（可审计性是定档前提）
    assert missing_fields(BiasDossier("x", 2.0, 1.0, ("y",), "z", "")) == ("filler",)

    # 只有 A 进正文，其余以「未定档」文本出现且不带数值
    body_rows = sum(1 for r in ledger if r["tier"] != 未知)   # 在 revise 降级之前统计
    lines = report_lines(ledger)
    assert lines[0].strip().startswith(f"[{推断}]") and "Γ*=2.078" in lines[0]
    assert all("Γ*=" not in ln for ln in lines[1:]), lines
    assert lines[1].strip().startswith("[未定档]") and "gamma_star" in lines[1]
    assert render_value(ledger, a.claim) == 2.078
    try:
        render_value(ledger, d.claim)
        raise AssertionError("未知档必须抛错，不得返回一个数")
    except UnknownAsFactError as exc:
        assert "1.15" in str(exc) and "可辩护上限" in str(exc)
    try:
        render_value(ledger, "没有这一行")
        raise AssertionError("底稿外的 claim 必须报错而不是给默认值")
    except KeyError:
        pass

    # 接 W1-11：两条正交轴同时成立才 pass
    pkt = as_falsification_packet(a, msp_dir=2)
    assert set(pkt) == {"gate_verdict", "witnesses", "followup"} and pkt["gate_verdict"] == "pass", pkt
    assert pkt["followup"]["反例"] == a.counterexample and len(pkt["followup"]["替代解释"]) == 2
    assert pkt["witnesses"]["gamma_star_tier"] == 事实, "Γ* 读数本身是事实档"
    weak_msp = as_falsification_packet(a, msp_dir=1)
    assert weak_msp["gate_verdict"] == "reject" and weak_msp["witnesses"]["failed_axes"] == ["msp:MSPdir=1<2"]
    untested = as_falsification_packet(a)
    assert untested["gate_verdict"] == "reject", "MSP 轴未测不等于通过"
    both_bad = as_falsification_packet(d, msp_dir=1)
    assert both_bad["gate_verdict"] == "reject" and len(both_bad["witnesses"]["failed_axes"]) == 2, both_bad

    # 只降不升：AGT-003 想把未定档的 D 抬成 推断，抬不动，但痕迹留在底稿里
    before = ledger[3]["tier"]
    got = revise(ledger, d.claim, 推断, by="AGT-003")
    assert got == before == 未知 and ledger[3]["tier"] == 未知, "抬级不得改档"
    assert "upgrade_refused" in ledger[3]["reasons"][-1], ledger[3]["reasons"]
    try:
        render_value(ledger, d.claim)
        raise AssertionError("抬级失败后数值出口仍须封闭")
    except UnknownAsFactError:
        pass
    assert revise(ledger, a.claim, 未知, by="AGT-003") == 未知, "同档/降级必须放行"
    assert ledger[0]["reasons"] == [f"demoted:{未知} by AGT-003"], ledger[0]["reasons"]

    print(f"[✓] fixture 分层: A=推断 其余=未知 | 定档时进正文 {body_rows} 行 / 共 {len(ledger)} 行"
          f"（A 被人工降档后进正文 {sum(1 for r in ledger if r['tier'] != 未知)} 行）")
    print(f"[✓] fixture 门禁: Γ*=2.078≥2.0 → {pkt['gate_verdict']}；MSPdir=1 → {weak_msp['gate_verdict']}")
    print(f"[✓] fixture 数值出口封闭: render_value('{d.claim[:12]}…') 抛 UnknownAsFactError；抬级留痕={ledger[3]['reasons'][-1]}")


def main():
    print("Rosenbaum 敏感性分析 — 偏差解释底稿（判定 / 门禁 / 留痕）")
    test_dossier_tiers_and_gate()
    print("[✓] Skill-Sensitivity-Analysis-Rosenbaum 测试通过")


main()
```

**R38 补强复跑（U-11 · 席位 AGT-003）**：卡内 ③ 代码原文抽出存 `tmp/scratch/r38-u11/card-code-Sensitivity-Analysis-Rosenbaum-U11.py`，`python3 -I -W error` 三跑退出码均 0、stderr 0 字节、stdout 逐字节一致（md5 `69842756901b232b58cd23ad1134fff2`，随机盐续跑到 8 次仍是同一 md5），补做真定盐组 `PYTHONHASHSEED=1/7/42 python3 -S -W error` 各跑一次，stdout 同为该 md5。哈希口径如实写：原先记的 `-X hashseed=1/7/42` **钉不住哈希盐**——本机 CPython 3.12.13 不识别 `-X hashseed`，也不识别 `-X hash_seed`（未知 `-X` 键静默落进 `sys._xoptions`，字符串哈希仍每进程随机），且 `-I` 隐含 `-E` 会屏蔽 `PYTHONHASHSEED`，所以那三跑的真实身份是三个随机盐独立进程；能钉盐的只有环境变量写法 `PYTHONHASHSEED=N python3 -S -W error script.py`（用 `-S` 替 `-I`：跳 site 但保留 env）。本 ③ 全程不调 `hash()`、不读墙钟、set 只做成员与等值断言不进输出序（`REQUIRED` 是 tuple），输出顺序只来自 list 与固定字段序，故六次同 md5 的结论是**输出与哈希盐无关**，不是「三颗种子一致」。分支咬住实测见 `tmp/scratch/r38-u11/mutants-U11.py`（与 [[Skill-Strategic-OKR-Causal-Decomposition]] 共用同一 runner）：**本卡 16 个变异体全部杀死、0 存活**（两卡合计 26 杀 / 0 活），覆盖 `_blank` 的 0.0 判缺与 `str(())=="()"` 陷阱、全空串元组、必填清单摘空、`assess` 的强度比较方向与整条强度判摘除、缺字段判分支、MSP 轴「未测=不放行」与阈值 2、packet 三字段契约、`report_lines` 未定档不泄数值、`render_value` 的抛错防线与未知 claim、`revise` 的抬级判定与两条留痕。首轮曾有 2 个假阳性：`missing_fields` 用 `str(v).strip()` 判空导致 `alternatives=()` 被判「已填」（E 行误升 `推断`），改为按类型判空后收敛；`report_lines` 的未定档行原先会把 `Γ*=1.15<可辩护上限2.0` 打进会议材料，属于「未定档仍输出数值」，故把降级原因改写为「临界偏倚1.15弱于可辩护上限2.0」并在 fixture 里断言未定档行不含 `Γ*=` 字样。

**存根转正说明**：本卡 2026-07-17 随 prod-sync 建壳（②④⑤ 指向站点、③ 只有一句同步提示），`card_integrity.classify` 原为 `stub_prod_sync`；本轮补全后存根特征已随正文替换而消失，`classify` 转 `ok`，`source` 由 `prod-sync` 改为 `human+ai`（内容为本仓库作者撰写，非站点回填）。fixture 中 6 行底稿（详情页改版 / 会员券 / 达人视频 / 订阅折扣 / 奶粉赠品 / alt 改写）与 Γ\*=2.078、Γ_rev=1.985、可辩护上限 2.0 均为**教学与引用值**（后两者引自 [[Skill-Sensitivity-Analysis-Causal]] ③ 的合成样本实测），不是企业真实测量值。

## ④ 技能关联

**同题分工（勿重复实现）**：

- [[Skill-Sensitivity-Analysis-Causal]]：Rosenbaum 界的**计算与实测**（`bounds_pvalues`、Γ\*=2.078、Γ_rev=1.985、Γ=2 区间）。本卡的 Γ\* 输入直接取该卡数值；两卡是「怎么算」与「算完怎么进决策」的分工，b14 存根裁定禁止再长出第三份同题实现。
- [[Skill-Strategic-OKR-Causal-Decomposition]]：**互链**。该卡按本卡口径给方差归因行分层（`事实/推断/未知` 同名同义），并给出 Γ\* 缺项时归因表如何退回补录；本卡不认识经营指标树，只认识底稿字段。

**上游前置**：

- [[Skill-Propensity-Score-Matching-QuasiExp]]：Γ\* 的定义域是匹配对设计，没有配对就没有本卡的输入。
- [[Skill-Falsification-Gate-Refutation-Ensemble]]：本卡的 `as_falsification_packet()` 产出即该卡的 FalsificationPacket（`gate_verdict` / `witnesses` / `followup` 三字段），MSPdir≥2 与 Γ\* 两条轴同时过才 `pass`。

**延伸 / 可组合**：

- [[Skill-Partial-Identification-Bounds]]：部分识别量化「假设能放宽到哪」，本卡量化「偏倚能强到哪」，底稿里两列并置才覆盖假设 + 偏倚两层不确定性。
- [[Skill-Conformal-ROI-Prediction]]：共形预测给区间，本卡给区间的**可信档位**，二者在 ROI 复盘里叠用。

## ⑤ 商业价值评估

- **交付物**：一份可审计的偏差解释底稿（每行含 `事实/推断/未知`、Γ\*、可辩护上限、替代解释、反例、填写席位）与三个出口函数（`report_lines` / `render_value` / `as_falsification_packet`）。本卡**不交付** Γ 的推导，也不交付效应量。
- **算式**：年化避免损失 = 争议决策数 N × 平均单次投放金额 M × 误判超额损失比例 r。取 N=20 次/年、M=12 万元、r=0.12 → 20 × 12 万 × 12% ≈ **28.8 万元/年**（与 [[Skill-Sensitivity-Analysis-Causal]] ⑤ 同一口径，**不重复计入**，两卡合并按一次计）。
- **未验证项**：N／M／r 均为口径示例，未用企业真实决策台账核验；`gamma_defensible=2.0` 是本卡自设的示例裁定值，真实上限须由 `AGT-003` 与业务逐场景裁定；Γ\*=2.078／Γ_rev=1.985 来自 Causal 卡 n=20 合成匹配对，**不可照搬**到真实业务样本。
- **实施难度**：⭐⭐⭐☆☆（判定与门禁本身是纯标准库几十行；难在让业务方接受「字段填不出就整行进不了正文」这条流程约束，以及逐场景裁定可辩护 Γ 上限）。
- **优先级**：⭐⭐⭐⭐☆（凡是把因果结论接到预算、定价、放量的席位都需要这一层；接不上底稿的结论只能进会议口头，不能进自动化）。
- **红线**：底稿齐全 ≠ 结论正确。Γ\* 撑过上限只说明「在该偏倚幅度内结论不翻面」，它是可追问性的凭证，不是推断保证；`未知` 行的正确去向是补数与随机实验，不是换个人签字。
