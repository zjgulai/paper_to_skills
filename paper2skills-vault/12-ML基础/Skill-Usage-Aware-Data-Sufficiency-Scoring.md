---
title: Usage-Aware-Data-Sufficiency-Scoring — 按用途的数据充分性读数
doc_type: knowledge
module: 12-ML基础
topic: usage-aware-data-sufficiency-scoring
status: stable
created: 2026-12-17
updated: 2026-12-17
owner: self
source: arxiv:2610.23153
expert_seats:
  - AGT-046
  - AGT-003
  - MGT-003
roadmap_phase: phase4
---

# Skill Card: Usage-Aware-Data-Sufficiency-Scoring — 按用途的数据充分性读数

> **论文**：QuAD: Quantitative Assessment via Distribution-Alignment for Qualitative Data Quality Enabled by a Content-Aware Multi-Agent System | **arXiv**：2610.23153（v1 2026-10-16，cs.AI + cs.HC；元数据无 comments/journal_ref/doi，发表状态未确认）| **桥梁**: 12-ML基础 ↔ 14-用户分析 ↔ 09-DataAgent-LLM | **画布机制**: `C-040 经营口径与对象关系治理` | **席位**: `AGT-046`, `AGT-003`, `MGT-003`
> **反直觉来源**：卡内数字均出自该论文。"数据够不够用"不是数据集的属性，而是（数据 × 用途）的属性：同一批 122 条 Food Choices 开放回复（§4.2 p.8），按"年级"lens 读 GMR=0.39 / DDR=0.02 / DC=0.90 / DP=0.43，与人工标签关联只有 Cramér's V=0.130；换成"饮食习惯变化"lens，DDR 0.02→0.52、DP 0.43→0.75，原文"so the verdict tracks the lens"。
> **业务桥**：母婴运营同一批 review / 客服工单文本，既要撑周度舆情监控，又要撑"停哪个供应商、要不要整改"的高风险决策。一把笼统的"数据质量分"必然出错：够监控的读数可能远不够决策，且必须说清差在哪一项指标上。

## ① 算法原理
### 核心思想
实证锚点：卡内数字均出自 arXiv:2610.23153。QuAD 把质量定义为 fitness-for-purpose，而不是 good/bad 标签（§3.2.1 p.5）。每条数据带两套标签：由元数据经研究者映射 f(I) 得到的分析组（lens，"用途"的载体），与由 dissimilarity 矩阵聚类得到的内容簇。四指标联读成一个 profile（式(3)–(6)，§3.2.2 p.5–6，全部 bounded [0,1]，原文明写 They are not "higher-is-better" scores）：GMR 组↔簇对齐、DDR 组间可分度、DP 簇内主导组纯度、DC 簇内散布。用途由 lens 表达，所以换用途要重算 profile，而不是调阈值。
- **实测锚点（这四项读数的出处）**：GMR=0.39、DC=0.90、DP=0.43（同句还给出 DDR=0.02）出自 §4.2 p.8「Dataset-level validation」段对 grade lens 的联读；Cramér's V=0.130 是同段用来对齐 QuAD 判定的 lens↔人工标签关联强度，附录 B.3 Tab.10（N=122）复现同值。
### 数学直觉
`profile = (GMR, DDR, DP, DC)`，其中 DC 不经 lens 标签（只通过 C），故换 lens 时只有 GMR/DDR/DP 可比、DC 只能在同 C 下横比（§3.2.2 p.6）。不确定性走重跑口径：三次重跑 mean±SD，四项指标最大 SD=0.050、cross-model agreement 0.87（§4.1.2 p.7 / Tab.7 p.14），靠自适应锚点流形与两阶段指令生成压低评分漂移（§3.1.2–3.1.3 p.3–4），Limitations p.9 承认"量化但不消除"。**本卡自建（论文没有）**：把用途显式分监控 / 实验 / 高风险决策三档并各设阈值，读数落进阈值 ±SD 内一律不结案——论文只给 Tab.17 p.22 的读数→动作三档路由，且原文限定 "These mappings are reading guides for close inspection rather than automatic decision rules."
### 关键假设与迁移
- lens 是外部分析假设、不是 ground truth（§3.2.1 p.5）：读数只能说"对该用途弱"，不能说"数据是坏的"；弱 lens 的补救是换 lens 或编跨组主题，不是清洗数据。
- 三档阈值、±SD 不结案规则、pairwise 成本外推均为业务假设（非论文内容）；论文语料是 0–Scale 打分下的开放式文本，搬到结构化业务数据要把 f(I) 换成属性映射、按自有距离尺度重标 Scale 与 γ=λσ。
## ② 母婴出海应用案例
### 场景1：review 文本的"监控够用、决策不够用"双读数
- **业务问题**：同一批英文 review 自由文本既要出周度舆情监控，又要回答"要不要停掉某款奶瓶的奶嘴供应商"，运营手上只有一句"这批 review 质量还行"。
- **预期产出**：同一 profile 出两个读数：监控档 SUFFICIENT、高风险决策档 INSUFFICIENT 并点名缺口项（如 DDR 低于决策档阈值且超出 SD），决策改走补样本或换 lens。
- **三轨验证**：成本是 scalar 档全量读一次在 $0.0060 量级（Tab.8 p.14）；合规是"不足即留痕、不结案"，避免把弱 lens 当证据；风险是三档阈值属业务假设，须由具名责任人签署才能进决策门。
### 场景2：新品调研开放题的 lens 选型
- **业务问题**：辅食机新品调研回收 400 份开放题，团队按"宝宝月龄"分组做主题分析，评审会上被判"和采购要的不是一回事"，但没人能说清差在哪一步。
- **预期产出**：月龄 lens 与使用痛点 lens 各出一份 profile，按 §4.2 p.8 的翻面方向指出哪个 lens 对选品决策解释力强，并输出 Tab.17 行2 的"改 lens / 编跨组主题"动作。
- **三轨验证**：成本是一次读数换掉一轮重做编码；合规是分析假设留档（lens 版本、C、Scale、λ）；风险是换 lens 后 DC 不可跨 lens 直接比（§3.2.2 p.6），只能在同 C 下横比。
## ③ 代码模板
```python
import itertools, math
from collections import Counter, defaultdict
SCALE, C, SD = 5.0, 3, 0.050   # Scale 由 rubric 固定、σ≈Scale/C（Tab.3 p.13）；SD = 四项指标最大重跑 SD（Tab.7 p.14）
TH = {"monitoring": (0.35, 0.30, 0.35), "experiment": (0.55, 0.50, 0.60),
      "high_risk_decision": (0.75, 0.70, 0.80)}   # 业务假设：本卡扩展，论文只给 Tab.17 p.22 阅读路由、无风险代价函数
def idx(labels):
    out = defaultdict(list)
    for i, l in enumerate(labels): out[l].append(i)
    return dict(out)
def clusters(scores, k=C):
    # ŷ 簇标签：等分位分箱。shortcut: 单轴 scalar 投影 δ=|S_i−S_j| 下与论文 metric-MDS + k-means ensemble
    # 同解（§3.2.2 p.5）；换多维距离矩阵时必须换回真聚类。
    o = sorted(range(len(scores)), key=lambda i: scores[i]); lab = [-1] * len(scores)
    for c in range(k):
        for i in o[len(o) * c // k: len(o) * (c + 1) // k]: lab[i] = c
    return tuple(lab)
def ddr(scores, groups):
    """式(4) p.6：1 − Σδ̄_intra/Σδ̄_inter，按 lens 分组算 ⇒ 换 lens 就换读数。"""
    pr = [(abs(scores[i] - scores[j]), groups[i] == groups[j])
          for i in range(len(scores)) for j in range(i + 1, len(scores))]
    a, b = [d for d, s in pr if s], [d for d, s in pr if not s]
    return round(max(0.0, 1 - (sum(a) / len(a) if a else 0.0) / (sum(b) / len(b) if b else 1.0)), 4)
def gmr(groups, clus):
    """式(3) p.6：1 − (1/√C)·√(Σ_j[mismatch_j² + size_j²])，逐组平方后求和再开方；K=C 下按 IOU 最大权匹配对齐组↔簇。"""
    gs, gi, ci = sorted(set(groups)), idx(groups), idx(clus)
    best = max(itertools.permutations(sorted(ci)), key=lambda p: sum(len(set(gi[g]) & set(ci[k])) /
               len(set(gi[g]) | set(ci[k])) for g, k in zip(gs, p)))          # C=3 ⇒ 6 种排列，暴力枚举
    mis = [(len(gi[g]) - len(set(gi[g]) & set(ci[best[j]]))) / len(gi[g]) for j, g in enumerate(gs)]
    size = [abs(len(gi[g]) - len(ci[best[j]])) / len(gi[g]) for j, g in enumerate(gs)]
    # 逐组平方再开方才有 p.6 的判别性（"lets a single poorly recovered group lower GMR more than
    # uniformly small errors"）；先把各组误差求和再开方会把「单组差 0.6」与「三组各差 0.2」算成同一个数。
    return round(max(0.0, 1 - math.sqrt(sum(m * m + s * s for m, s in zip(mis, size))) / math.sqrt(len(gs))), 4)
def dp(groups, clus):
    """式(5) p.6：簇内主导组纯度；lens 变、簇不变 ⇒ 混合簇惩罚变。"""
    ci = idx(clus)
    return round(max(0.0, 1 - sum((len(x) - max(Counter(groups[i] for i in x).values())) / len(x)
                                  for x in ci.values()) / len(ci)), 4)
def dc(clus, scores, lam=0.8):
    """式(6) p.6：簇内平均散布 / (λ·Scale/C)，λ=0.8 scalar / 1.2 pairwise（§3.2.2 p.6）；
    不用 lens 标签（除通过 C）⇒ 只描述响应散布，不判 lens 解释力。"""
    v = [sum(abs(scores[i] - scores[j]) for a, i in enumerate(x) for j in x[a + 1:]) / (len(x) * (len(x) - 1) / 2)
         for x in idx(clus).values() if len(x) > 1]
    return round(min(1.0, max(0.0, sum(v) / len(v) / (lam * SCALE / C))), 4)
def profile(scores, groups):
    clus = clusters(scores)
    return {"gmr": gmr(groups, clus), "ddr": ddr(scores, groups), "dc": dc(clus, scores), "dp": dp(groups, clus)}
def route(p):
    """Tab.17 p.22 三档阅读路由（原文限定 reading guides…rather than automatic decision rules）；切点为业务假设。"""
    if p["gmr"] < 0.55 and p["dp"] < 0.55 and p["ddr"] < 0.50 and p["dc"] >= 0.50:
        return "revise_lens_or_code_cross_group_themes"           # 行2：lens 弱解释、主题跨组
    if p["gmr"] >= 0.50 and p["dc"] >= 0.50:
        return "code_sub_themes_within_groups"                    # 行3：组恢复了但组内跨度大
    return "compare_groups_read_representative" if (p["gmr"] >= 0.55 and p["dp"] >= 0.55
            and p["ddr"] >= 0.50) else "no_typical_signal"        # 行1：lens 解释了结构
def sufficiency(p, use):
    """本卡扩展：同一 profile 按用途分档判够不够；读数落进阈值 ±SD 带内一律不结案（先补锚点重跑，§3.1.3 p.4）。"""
    keys = ("gmr", "ddr", "dp")
    short = [f"{n}={p[n]}<{t}" for n, t in zip(keys, TH[use]) if p[n] < t - SD]
    band = [n for n, t in zip(keys, TH[use]) if t - SD <= p[n] < t + SD]
    return {"verdict": "INSUFFICIENT" if short else "READ_AGAIN" if band else "SUFFICIENT", "reasons": short or band, "route": route(p)}
scores = [1.0, 1.2, 1.4, 1.6, 2.4, 2.6, 2.8, 3.0, 3.8, 4.2, 4.6, 5.0]     # 三个干净主题块（12 条响应）
grade = [0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2]     # 弱 lens：与内容无关（§4.2 p.8 grade lens DDR=0.02）
habit = [0, 0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2]     # 强 lens：与内容一致（换 lens 后 DDR→0.52、DP→0.75）
pain = [0, 0, 0, 1, 1, 1, 1, 2, 2, 2, 2, 2]      # 中 lens：两处边界切错簇 ⇒ 部分可分（GMR 回升，DDR 仍差决策档一截）
pg, ph, pp = profile(scores, grade), profile(scores, habit), profile(scores, pain)
assert gmr([0, 0, 0, 1, 1, 1, 2, 2, 2], [0, 0, 0, 1, 1, 1, 2, 2, 0]) == 0.6667   # 式(3) 口径回归：一组漏配 1 条 ⇒ 1−√(3/9)/√3；先求和再开方给 0.5697
assert ph["ddr"] > pg["ddr"] and ph["dp"] > pg["dp"] and ph["gmr"] > pg["gmr"]      # §4.2 p.8 翻面同向
assert pg["ddr"] < TH["monitoring"][1] and sufficiency(pg, "monitoring")["verdict"] == "INSUFFICIENT"
assert sufficiency(pp, "monitoring")["verdict"] == "SUFFICIENT"                 # 同一份数据：监控够用
assert sufficiency(pp, "high_risk_decision")["verdict"] == "INSUFFICIENT"       # 高风险决策不够用
assert sufficiency(ph, "high_risk_decision")["verdict"] == "SUFFICIENT"
assert pg["dc"] == ph["dc"] == pp["dc"]                                         # §3.2.2 p.6：DC 不经 lens
assert sufficiency({"gmr": 0.78, "ddr": 0.72, "dp": 0.82, "dc": pg["dc"]}, "high_risk_decision")["verdict"] == "READ_AGAIN"
uniform = [round(i * 4.95 / 11, 2) for i in range(12)]                          # 同尺度但组内跨度大 ⇒ DC≥0.50
pu, pa = profile(uniform, pain), profile(uniform, grade)
assert route(ph) == "compare_groups_read_representative" and route(pp) == route(ph)
assert route(pa) == "revise_lens_or_code_cross_group_themes" and route(pu) == "code_sub_themes_within_groups" and pa["dc"] == pu["dc"] > pg["dc"]
tight, wide = [1.0, 1.1, 1.2, 2.9, 3.0, 3.1, 4.4, 4.5, 4.6], [0.2, 1.1, 2.0, 1.9, 3.0, 4.1, 4.0, 4.5, 5.0]
lab3, mean3 = [0, 0, 0, 1, 1, 1, 2, 2, 2], lambda s: [round(sum(s[i:i + 3]) / 3, 3) for i in (0, 3, 6)]
pt, pw = profile(tight, lab3), profile(wide, lab3)                              # §4.1.3 p.8 Fixed Mean 扫方差
assert mean3(tight) == mean3(wide) == [1.1, 3.0, 4.5]
assert pw["dc"] > pt["dc"] and pw["gmr"] < pt["gmr"] and pw["dp"] < pt["dp"] and pw["ddr"] < pt["ddr"]
assert route(pw) == "code_sub_themes_within_groups" and route(pg) == "no_typical_signal"   # 方差扫高 ⇒ Tab.17 行3；弱 lens 无典型信号
assert dc(clusters(wide), wide, lam=1.2) < pw["dc"]
pair_at_122 = round(0.0118 * (122 * 121) / (15 * 14), 4)                        # Tab.8 p.14：pairwise 按对数增长
assert pair_at_122 > 100 * 0.0060                                               # 122 条只有 scalar 档跑得起
print(f"weak={pg}  mid={pp}  strong={ph}")
print(f"mid lens 三档用途 monitoring={sufficiency(pp,'monitoring')['verdict']} "
      f"experiment={sufficiency(pp,'experiment')['verdict']} high_risk={sufficiency(pp,'high_risk_decision')['verdict']}")
print(f"pairwise@122 外推 ${pair_at_122} vs scalar $0.0060 | λ=1.2 时 DC={dc(clusters(wide), wide, 1.2)}")
print("[✓] 按用途的数据充分性读数测试通过")
```
## ④ 技能关联
- **同域分工**：[[Skill-Data-Drift-Detection]]——它答"分布变了没"（监控档的时间轴），本卡答"这批数据够不够撑要做的决定"（用途轴）；监控档读数正是漂移告警可信度的前置门。
- **可组合**：[[Skill-Conformal-Prediction-Framework]]——本卡判"够不够"，conformal 把够用那部分转成带覆盖保证的区间；两者不确定性口径不同源（论文 Tab.7 p.14 是打分器重跑 SD，不是预测覆盖率）。
- **可组合**：[[Skill-Consensus-Sensitive-Judge-Human-Ceiling-Eval]]——打分器侧的裁判可靠性分层与本卡的读数侧共用"重跑 + 跨模型一致性"证据口径（§4.1.2 p.7 cross-model 0.87）。
- **候选输入**：[[Skill-DialIn-LLM-Case-Intent-Clustering]]——工单/评论意图簇为本卡提供内容簇 ŷ 与 lens 候选；簇未过本卡读数不得直接进决策。
- **反向承接**：[[Skill-AutoQual-Review-Quality-Assessment]]——它评单条 review 可用性，本卡评整批数据对一个用途的充分性；后者不达标时前者分数不可汇总成结论。
## ⑤ 商业价值评估
- **ROI 预估（业务假设，非生产事实）**：读数本身便宜——Tab.8 p.14 实测 scalar 档 122 条 56,727 tokens / $0.0060，pairwise 档 N=15 已要 $0.0118，按对数外推到 122 条约 $0.83（本卡外推，非论文数值），低于一次人工主题编码的成本量级；省的是错判代价：把"只够监控"的读数拿去做砍 SKU 或安全整改决策，一次误判的库存与合规损失以万元计（业务假设）。
- **实施难度**：⭐⭐⭐☆☆；四指标本身是聚类后的算术，成本在把 lens（用途声明）与元数据映射 f(I) 写成有版本、有责任人的口径，以及给打分器留出锚点集与重跑预算。
- **优先级**：⭐⭐⭐⭐☆；凡是要用开放式文本（review、客服工单、调研开放题）支撑资金 / 安全 / 下架决策的席位先接本卡，纯看板监控可后置一档。
