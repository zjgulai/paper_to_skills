---
title: Brand-Equity-GMV Dual-Layer KPI Reconciliation — 品牌资产与GMV双层KPI对账
doc_type: knowledge
module: 15-营销投放分析
topic: brand-equity-gmv-dual-layer-kpi-reconciliation
status: stable
created: 2026-12-17
updated: 2026-12-17
owner: self
source: arxiv:2606.26690
expert_seats:
  - AGT-029
  - AGT-035
  - MGT-003
roadmap_phase: phase4
---

# Skill Card: Brand-Equity-GMV Dual-Layer KPI Reconciliation — 品牌资产与GMV双层KPI对账

> **论文**：Attributed, But Not Incremental: Cannibalization-Corrected Attribution for Large-Scale Advertising (ADKDD 2026, TikTok)
> **arXiv**：2606.26690 | **桥梁**: 15-营销投放分析 ↔ 13-广告分析 ↔ 12-ML基础 | **画布机制**: `AD-07 增长实验、归因与增量评估 / 双层KPI对账门` | **席位**: `AGT-029`, `AGT-035`, `MGT-003`
> **反直觉来源**：卡内数字均出自该论文。两层谁都不能单独当预算裁判——「即时信号有因果偏差，因果信号延迟稀疏」（§3.1）：未修正归因在代表切片把增量高估 179%–334%（§4.3 Table 2），device 级细粒度 ML 误差只降 69.11%，实验锚定的 ETDC+HCA 降 91.38%（§4.2 Table 1）。
> **业务桥**：母婴出海周会上品牌侧拿 BSV/自然流量、增长侧拿归因 GMV，两套数各说各话。本卡不新增第三个测量模型，只交付双层对账门与跨动作 `correlation_id` 归并；adstock 长短期分解由既有 MMM 卡供给（非论文内容，见④）。

## ① 算法原理

### 核心思想

实证锚点：Error Index Raw Attr. **1.00** → Device ML **0.31** → ETDC+HCA **0.09**，ETDC+HCA 的 Med. RE **0.60%**、IQR **[−8.11%, 7.24%]**（§4.2 Table 1），前向滚动 **18 rounds** 渠道级 A/B、至多 **8 个市场**（§4.2）。对账成立在两层的互补缺陷上：归因稠密即时但观测有偏，实验可信但稀疏延迟（§3.1）。ETDC 用自然基线 proxy、时间、投放状态三块特征（§3.4）把稀疏实验 lift 迁成逐日修正面，`Ĉ = 1 − Lift̂/A`（Eq.2/7）夹进预定运营区间，负值只当 organic spillover 或触点缺失的诊断（§3.1）；HCA 再把非增量体积 `H = A·C`（Eq.3）沿业务树按聚合一致、可行性、局部性三约束归并下发（Eq.8–11），子节点分数只是分配先验、不是子级因果（§3.5）。

### 数学直觉

对账即带符号残差：`RE = (pred − lift)/lift`（Eq.13），正=高估、负=低估；预算只认 `Ĩ = A(1 − Ĉ)`（Eq.4/11）。子节点触到上界 `Ĥ ≤ A` 时残差只在同兄弟集内重分配，所以一次渠道内策略更新只扰动该子树（§3.5、§4.4）。

### 关键假设与迁移

- 论文无 Bayesian MMM、无 adstock 长短期分解、无 brand equity 指数：BSV 领先层由 §3.4 的 organic-baseline proxy 块与 §3.3 的 pull-forward 窗口校正代偿，长短期切分复用 MMM 卡（非论文内容）。
- 结论依赖实验质量与覆盖：稀疏、宽置信区间、treatment 隔离不全、pull-forward 未解都会把不确定性传进校准；proxy 的 relevance 与 exogeneity 需持续监控，产品发布、季节性、市场冲击、渠道切换都触发重校准（§6）。
- 细粒度输出要读作「校准后的分配」而非独立识别的单位级因果（§3.5、§6）。

实测锚点：未修正归因在代表切片把增量高估 179%–334%（§4.3 Table 2），device 级细粒度 ML 只把误差降 69.11%，实验锚定的 ETDC+HCA 降 91.38%（§4.2 Table 1）。

## ② 母婴出海应用案例

### 场景1：BSV 领先层与归因 GMV 滞后层的双复核（AGT-029 × MGT-003）

- **业务问题**：DE 站吸奶器周会上品牌侧说品牌搜索指数与自然基线在涨、增长侧说归因 GMV 在跌，两套数都能自证自洽，预算重分配方案报到 MGT-003 无人签字，因为谁都不知道该信哪一层。
- **预期产出**：按渠道输出 `A / Ĉ / Ĩ` 三列底账加双层方向标签；同向放行，反向判「以实验锚为准」，`Ĉ` 落进负值诊断区就冻结该渠道预算动作并进告警清单。
- **三轨验证**：成本是对账一轮约 1 个分析师日、不改既有归因管线（论文以叠加修正层部署，§5）；合规是每笔预算变更可回溯到锚实验与前向滚动窗口（§4.1）；风险是锚覆盖不到的长尾渠道仍按原口径分钱。

### 场景2：跨动作 correlation_id 归并与蚕食体积下发（AGT-035）

- **业务问题**：同一批德国新客被品牌词 campaign、TikTok 再营销、达人切片各自记一次功，各动作再独立估一遍自己的蚕食率，非增量体积被重复扣或重复放行，渠道诊断指向错误对象。
- **预期产出**：同 `correlation_id` 的动作先归并成唯一子节点，再把渠道级校准体积按分配先验下发，输出被可行性上界夹紧的动作清单与残差去向，并给出改一个子树不影响无关渠道的局部性校验。
- **三轨验证**：成本是只需报表补一条 `correlation_id` 字段；合规是重复记功可量化留痕，本例 5 条动作行归并为 4 个唯一子节点；风险是 `correlation_id` 缺失时退化为按名义量比例摊分，报告须标注为分配值。

## ③ 代码模板

```python
# 内核 arXiv:2606.26690：§3.1 Eq.1-4（Ĉ 夹区间、负值仅诊断）、§3.4 Eq.5-7（proxy-GLM+Huber 逐日修正）、
#   §3.5 Eq.8-11（兄弟集归并下发，触界残差只在同兄弟集重分配）。下列数值为合成 demo，非论文结果。
LO, HI = 0.0, 0.60                      # §3.1：Ĉ 必须夹在预定运营区间
ANCH = {  # 合格集 E（§3.3 已过质量门与 pull-forward 校正）：proxy 自然基线 x → 实验锚 lift y
    "brand_kw":   ([88, 94, 99, 103, 108], [2450, 2620, 2760, 2870, 3010]),
    "tiktok_new": ([70, 74, 79, 83, 86],   [1190, 1258, 1343, 1411, 1462]),
    "retarget":   ([60, 63, 66, 69, 72],   [ 310,  325,  340, 1100,  370]),   # 含 1 个污染实验日
    "creator":    ([12, 14, 15, 17, 19],   [1400, 1620, 1750, 1950, 2180])}   # lift>A ⇒ 负 Ĉ
NOMINAL = {"brand_kw": 5200, "tiktok_new": 3100, "retarget": 2600, "creator": 2200}   # 当期报表 A_c
PROXY_NOW = {"brand_kw": 112, "tiktok_new": 81, "retarget": 74, "creator": 20}        # 本周基线=领先层
PREV_I = {"brand_kw": 2870, "tiktok_new": 1300, "retarget": 1030, "creator": 640}     # 上周修正增量
def huber_theta(x, y, d=0.15, it=80):   # Eq.5-6：lift̂=θ·φᴾ，IRLS 把极端实验日降权成带噪因果监督
    th = ols = sum(a*b for a, b in zip(x, y))/sum(a*a for a in x)
    for _ in range(it):
        w = [min(1.0, d/max(abs(y[i]-th*x[i]), 1e-9)) for i in range(len(x))]
        th = sum(w[i]*x[i]*y[i] for i in range(len(x)))/sum(w[i]*x[i]*x[i] for i in range(len(x)))
    return th, ols
C_hat, DIAG, H_root, I_hat = {}, {}, {}, {}
for ch, (x, y) in ANCH.items():
    raw = 1 - huber_theta(x, y)[0]*PROXY_NOW[ch]/NOMINAL[ch]
    if raw < LO: DIAG[ch] = round(raw, 3)   # 负值=organic spillover/触点缺失，只诊断不进预算（§3.1）
    C_hat[ch] = min(HI, max(LO, raw))       # 夹紧；上界分支见 retarget
    H_root[ch], I_hat[ch] = NOMINAL[ch]*C_hat[ch], NOMINAL[ch]*(1-C_hat[ch])   # Eq.3 / Eq.4
assert DIAG == {"creator": DIAG["creator"]} and C_hat["creator"] == 0.0 < C_hat["retarget"] == HI
assert huber_theta(*ANCH["retarget"])[0] < huber_theta(*ANCH["retarget"])[1]   # Huber 纠回被污染日拉高的斜率
assert I_hat["brand_kw"] < NOMINAL["brand_kw"] and I_hat["creator"] == NOMINAL["creator"]  # 方向 Ĩ≤A、诊断不扣
ROWS = [{"ch": "brand_kw", "corr": "k77", "A": 3000, "q": 1.6}, {"ch": "brand_kw", "corr": "k77", "A": 2500, "q": 1.6},
        {"ch": "brand_kw", "corr": "k88", "A": 2200, "q": 0.9}, {"ch": "retarget", "corr": "k99", "A": 2400, "q": 1.0},
        {"ch": "retarget", "corr": "m1", "A": 200, "q": 3.0}]   # 前两行同 correlation_id=重复记功
SHARED = {"k77"}   # 组内为同一批人；其余同键不同人群可直接相加
def merge(rows):   # correlation_id 归并：重叠人群只留一份，禁止各动作再独立估一次因果
    out = {}
    for r in rows:
        k = r["corr"]
        if k not in out: out[k] = {"A": r["A"], "q": r["q"]}
        elif k in SHARED: out[k]["A"] = max(out[k]["A"], r["A"])
        else: out[k]["A"] += r["A"]
    return out
KIDS = {ch: merge([r for r in ROWS if r["ch"] == ch]) for ch in ("brand_kw", "retarget")}
assert len(KIDS["brand_kw"]) == 2 and KIDS["brand_kw"]["k77"]["A"] == 3000   # 3 行→2 子节点，去重 1 行
def hca(parent_H, kids):   # Eq.8-11：父体积按先验下发；0≤Ĥ≤A；触界残差只在同兄弟集内继续分
    assert sum(k["A"] for k in kids.values()) >= parent_H - 1e-9   # 可行性前提：父体积不得超兄弟集名义上限
    alloc, pool, left = {k: 0.0 for k in kids}, list(kids), parent_H
    while left > 1e-9 and pool:
        s = sum(kids[k]["q"]*kids[k]["A"] for k in pool)        # Eq.9-10：局部特征只作分配先验
        if s <= 0: break
        capped = [k for k in pool if left*kids[k]["q"]*kids[k]["A"]/s > kids[k]["A"]-alloc[k]]
        for k in capped: alloc[k] = kids[k]["A"]                # 可行性上界夹紧
        for k in [x for x in pool if x not in capped]: alloc[k] += left*kids[k]["q"]*kids[k]["A"]/s
        left, pool = parent_H - sum(alloc.values()), [k for k in pool if k not in capped]
    return alloc
ALLOC = {ch: hca(H_root[ch], KIDS[ch]) for ch in KIDS}
assert abs(sum(ALLOC["brand_kw"].values()) - H_root["brand_kw"]) < 1e-6                     # 聚合一致 Eq.8
assert all(-1e-9 <= v <= KIDS[c][k]["A"]+1e-9 for c in ALLOC for k, v in ALLOC[c].items())  # 可行性 Eq.8
assert ALLOC["retarget"]["m1"] == 200.0 and abs(ALLOC["retarget"]["k99"] - 1360.0) < 1e-6   # 残差重分配去向
def diffuse(H_total, kids_by_ch):   # 反例 ETDC-only：不分层、按全账号名义量摊到所有渠道（合成实现）
    tot = sum(v["A"] for kids in kids_by_ch.values() for v in kids.values())
    return {k: H_total*v["A"]/tot for kids in kids_by_ch.values() for k, v in kids.items()}
UP = {"brand_kw": {**KIDS["brand_kw"], "k77": {"A": 3600, "q": 1.6}}, "retarget": KIDS["retarget"]}
assert ALLOC["retarget"] == hca(H_root["retarget"], UP["retarget"])   # 局部性：子树外不受扰动（§3.5/§4.4）
assert abs(diffuse(sum(H_root.values()), KIDS)["m1"] - diffuse(sum(H_root.values()), UP)["m1"]) > 1e-6
def dual_gate(ch):   # 双复核：滞后层 Ĩ 与领先层 proxy 同向才放行，否则交实验锚裁决（§3.1/§4.1）
    if ch in DIAG: return "freeze_negative"                    # 负 Ĉ 不进预算，只做诊断
    return "pass" if (I_hat[ch]/PREV_I[ch]-1)*(PROXY_NOW[ch]/ANCH[ch][0][-2]-1) > 0 else "arbitrate_by_anchor"
VERDICT = {ch: dual_gate(ch) for ch in ANCH}
assert sorted(c for c in VERDICT if VERDICT[c] == "pass") == ["brand_kw", "retarget"]   # 双同向才进预算
assert VERDICT["tiktok_new"] == "arbitrate_by_anchor" and VERDICT["creator"] == "freeze_negative"
print(f"蚕食率={ {c: round(v,3) for c,v in C_hat.items()} } 负值诊断={DIAG} 归并下发={ {c: {k: round(v,1) for k,v in a.items()} for c,a in ALLOC.items()} } 裁决={VERDICT}")
print("[✓] Brand-Equity-GMV-Dual-Layer-KPI-Reconciliation 测试通过")
```

## ④ 技能关联

- **同论文单点卡**：[[Skill-Cannibalization-Corrected-Attribution-Calibration]]——13-广告分析 的渠道级修正卡产出 `Ĉ`，本卡消费它做双层对账与跨动作归并，不重复实现测量。
- **补论文缺口（adstock 长短期分解，非论文内容）**：[[Skill-Marketing-Mix-Modeling]]、[[Skill-Identified-Bayesian-MMM]]；BSV 领先层读数取 [[Skill-Cross-Platform-Brand-Search-Volume]]，即 organic-baseline proxy 块的落地实例。
- **锚源与选型**：[[Skill-GeoExperiment-Structural-MMM-Calibration]]、[[Skill-MMM-Experimental-Benchmark-Spec-Selection]]——产出合格实验锚并约束前向滚动评测口径。
- **对账后落地与假设监控**：[[Skill-MMM-Budget-PL-Alignment]]、[[Skill-Channel-Budget-Reallocation-Trigger]] 把放行渠道接进 P&L 与重分配触发；[[Skill-Data-Drift-Detection]] 盯 proxy 的 relevance/exogeneity 退化并触发 §6 重校准。

## ⑤ 商业价值评估

- **ROI 预估（业务假设，非生产事实）**：论文侧唯一可引用的上线后业务读数是「整体 cannibalization rate 下降约 15 个百分点」（§5）。母婴出海示意（BUSINESS_ASSUMPTION，须自家 geo 实验回测）：DE 站月投放 €180k，若品牌词与再营销渠道有 30%–40% 归因转化属非增量，对账门把这部分的加投冲动挡下来，等于每月省下 5–7 万欧元买错流量；对账本身只读现有报表与既有实验，增量成本约 1 个分析师日/周。更大的价值是让「品牌资产涨、GMV 跌」这类冲突在裁决前就有可回溯的单一底账，而不是两个团队各带一套数开会。
- **实施难度**：⭐⭐⭐☆☆；GLM+Huber 与兄弟集归并都是几十行，难点在实验锚的供给节奏（覆盖多少渠道×市场）和 `correlation_id` 跨平台贯通。
- **优先级**：⭐⭐⭐⭐⭐；BVS-09 完成条件写的是「品牌资产＋GMV 双复核」，凡长周期品牌指标被单次点击或 GMV 替代、且预算由归因报表直接驱动的场景优先。
