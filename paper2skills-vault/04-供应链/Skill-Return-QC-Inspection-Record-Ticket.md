---
title: 退货质检记录工单 — 语义信号定检深 + 合格/不可售可追溯判定
doc_type: knowledge
module: 04-供应链
topic: return-qc-inspection-record-ticket
status: stable
created: 2026-12-18
updated: 2026-12-18
owner: self
source: arxiv:2609.02116
roadmap_phase: phase4
expert_seats:
  - AGT-020
  - AGT-018
---

# Skill Card: Return QC Inspection Record Ticket — 退货质检记录工单

> **论文**：Semantic Signal-Assisted Inspection and Recovery Allocation in Reverse Logistics (2026)
> **arXiv**：2609.02116 | **桥梁**: 04-供应链 ↔ 18-物流履约 | **画布机制**: `C-026 产品验证 / OL-06 退货换货与逆向物流` | **席位**: `AGT-020`, `AGT-018`
> **定位**：分级算法已有 [[Skill-Returns-Quality-Grading-Engine]]，本卡补「退货备注 → 检深 → 合格/不可售判定 → 唯一处置 + 工单留痕」的可追溯流程件。

---

## ① 算法原理

**实证锚点**：RLDB 三场景 30 对偶种子，SSADS-keyword 相对「结构化+噪声全检」基线 TRV 提升 50.9%/16.0%/1.8%，省检成本 $34.3K/$28.8K/$1.0K；配检成本消融中 S2 每批 +$53.9K（paired Wilcoxon p<0.001），S3 仅 +$18。数字全部来自合成基准，非母婴电商实测。

语义抽取层把退货备注读成两个互不相干的标量：成色因子 φ∈(0,1] 乘到期望良率（负信号乘性降低、正信号封顶 1.0），信号质量分 σ∈[0,1] 只表示备注信息量。σ 定检深：σ≥τ_h 免检采信 φ；τ_l≤σ<τ_h 快检；σ<τ_l 全检。论文预设 S1/S2 的 τ_h=0.5、τ_l=0.25，S3 的 τ_l=0.45（口语文本少有高分）；快检/全检观测标准差 0.15/0.05，后验权重 50%/90%。

检后按期望边际/分钟 ΔM/Δt 排序，在扣掉检工时后的共享产能 H 内准入，得到每件唯一处置（翻新/部件回收/报废）+ 检验记录、成本、时长、实现价值记录。贪心与 MIP 精确解期望目标差 0.0%；去掉边际/分钟排序在 S2 降 TRV 38.0%（S1 0.0%/S3 5.6%）。

**关键假设与边界**：线性目标无 recourse，故解析均值足够；免检有乐观偏差——keyword 下高分免检且真实良率<0.30 的比例 S1 4.8%、S2 10.1%（S2 禁止自主免检），DeepSeek 缓存降到 2.7%/0%；风险盲全免检在纯经济目标下反而高 0.5%/4.6%/14.3%。阈值是参考设定，现场须用本批复盘数据标定，并保留必检项与人工签核。

## ② 母婴出海应用案例

**场景1：FBA 婴儿推车退货 QC 工单**
买家备注「底盘有划痕但轮子正常」→ 抽取 (φ,σ) → 快检（功能测试 + 车架照片）→ 观测良率更新 → 判定「合格可二次上架 / 不可售转清仓或部件回收」→ 落工单（biz_primary 交付物）：每张质检工单必须包含：RMA、备注原文、φ/σ、检深、观测值、判定、处置、工时、成本、签核人。解决同一件货不同评审员 ±1 级、处置无据可查的问题。业务收益仅为假设：单件检工时降低 20%–40%、QC 争议率下降 30%–50%，须以本仓抽检复盘验证。

**场景2：安全座椅高信息备注的高分免检风控**
备注写明「未发生事故、无跌落、仅奶渍可清洁」时 σ 高，可走免检直接判合格；但品类中「无事故声明」不可信，按论文 S2 的 10.1% 低良率 skip 红线设硬兜底：安全件强制抽检/人工 sign-off，φ 或 σ 任一缺失即降级全检，不启用自主免检。预期收益（业务假设）：免检比例可达 40%–60% 且安全投诉不升；风险是备注噪声与平台话术模板导致 φ 系统性乐观。

## ③ 代码模板

```python
from dataclasses import dataclass

NEG = {"破损": 0.35, "异味": 0.55, "缺件": 0.30, "跌落": 0.25}
POS = {"全新": 0.10, "仅拆封": 0.05}

def read_note(note: str) -> tuple[float, float]:
    hits = [w for w in NEG if w in note]
    phi = 1.0
    for w in hits:
        phi *= NEG[w]
    for w in POS:
        if w in note:
            phi = min(1.0, phi + POS[w])
    sigma = min(0.95, 0.20 + 0.30 * len(hits)) if hits else 0.90
    return round(phi, 4), round(sigma, 4)

def inspect_depth(sigma: float, tau_h: float = 0.5, tau_l: float = 0.25) -> str:
    if sigma >= tau_h:
        return "skip"
    if sigma >= tau_l:
        return "quick"
    return "full"

@dataclass(frozen=True)
class Ticket:
    rma: str
    phi: float
    sigma: float
    depth: str
    posterior: float
    verdict: str
    action: str
    minutes: int

def update_posterior(depth: str, phi: float, observed: float) -> float:
    # 论文 §III-E：快检观测 50% 权重、全检 90%；全检的观察主导后验。
    weight = {"skip": 0.0, "quick": 0.5, "full": 0.9}[depth]
    return round((1 - weight) * phi + weight * observed, 4)

def disposition(posterior: float) -> tuple[str, str, int]:
    if posterior >= 0.8:
        return "合格可二次上架", "refurbish", 5
    elif posterior >= 0.4:
        return "不可售-可拆解", "component_recovery", 15
    else:
        return "不可售-报废", "scrap", 3

def issue(rma: str, note: str, is_safety: bool, capacity: int) -> Ticket:
    phi, sigma = read_note(note)
    depth = inspect_depth(sigma)
    if depth == "skip" and (is_safety or phi > 0.7 and sigma < 0.9):
        depth = "quick"          # 安全件/乐观免责声明不自主免检
    observed = {"skip": phi, "quick": min(1.0, phi * 1.05), "full": 0.90}[depth]
    posterior = update_posterior(depth, phi, observed)
    verdict, action, minutes = disposition(posterior)
    if minutes > capacity:
        verdict, action, minutes = "不可售-待处理", "scrap", 0
    return Ticket(rma, phi, sigma, depth, posterior, verdict, action, minutes)

clean = issue("R1", "全新仅拆封", False, 60)
damaged = issue("R2", "破损且缺件", False, 60)
safety = issue("R3", "无事故仅奶渍可清洁", True, 60)
assert (clean.phi, clean.sigma, clean.depth) == (1.0, 0.9, "skip")
assert (damaged.phi, damaged.sigma, damaged.depth) == (0.105, 0.8, "skip")
assert damaged.action == "scrap" and damaged.verdict == "不可售-报废"
assert safety.depth == "quick" and safety.verdict == "合格可二次上架"
# 全检 90% 权重：φ=0.2、观测=0.9 → 后验 0.83（现码 0.55），处置从报废翻为合格可上架。
assert inspect_depth(0.20) == "full"
assert update_posterior("full", 0.2, 0.9) == 0.83
assert update_posterior("full", 0.2, 0.9) >= 0.8  # 现码 0.55 会判报废，0.83 判合格可上架
# 容量分支要靠 verdict 咬住：两条路径 action 都是 scrap，只有 verdict 不同。
assert issue("R4", "破损且缺件", False, 2).verdict == "不可售-待处理"
# 每个分支守卫各有一条直接断言：删掉守卫即咬住（S-43 同款变异自检）。
assert read_note("破损")[0] == 0.35 and read_note("全新")[0] == 1.0  # 负信号乘性 / 正信号封顶 1.0
assert inspect_depth(0.90) == "skip" and inspect_depth(0.30) == "quick" and inspect_depth(0.20) == "full"
assert issue("R3", "无事故仅奶渍可清洁", True, 60).depth == "quick"  # 安全件不自主免检
assert safety.posterior == round(0.5 * safety.phi + 0.5 * min(1.0, safety.phi * 1.05), 4)  # 快检 50%
# 处置阈值三分支各钉一条：0.8 上合格、0.4 上部件回收、低分报废。
assert update_posterior("quick", 0.75, 0.90) == 0.825 and disposition(0.83) == ("合格可二次上架", "refurbish", 5)
assert disposition(0.45) == ("不可售-可拆解", "component_recovery", 15)
assert damaged.action == "scrap" and damaged.verdict == "不可售-报废"
print(clean, damaged, safety, sep="\n")
print("[✓] 退货质检记录工单测试通过")
```

## ④ 技能关联

- **前置**：[[Skill-Returns-Quality-Grading-Engine]]：CV 分级给观测成色，本卡决定检深、判定与工单留痕。
- **可组合**：[[Skill-Return-Value-Recovery-Auction]]：处置为部件回收/报废时接回收价值定价。
- **可组合**：[[Skill-Returnformer-Returns-Prediction]]：退货率预测给批次量，用于预留检工时容量。
- **可组合**：[[Skill-Supplier-Delivery-Quality-Rate-KPI]]：工单判定回流供应商质量 KPI。

## ⑤ 商业价值评估

- **ROI 预估（业务假设，非生产事实）**：以日均 150 件、免检省 $20–100/件（论文参数）为量级参照，月省检成本约 $900–4,500；叠加错判减少与二次上架提速的收益区间约 $2K–15K/月。论文场景收益不可外推，须按本仓良率与人工工时重标定。
- **实施难度**：⭐⭐⭐☆；成本在备注结构化、批次工单落库与抽检复核，不在阈值算法。
- **优先级**：⭐⭐⭐⭐⭐；直接卡住「退货能否可售/如何追溯」的判定通道。
