---
title: Creator-Seeding Sample ROI Gate — 达人寄样组合优化与增量门
doc_type: knowledge
module: 15-营销投放分析
topic: creator-seeding-sample-roi-gate
status: stable
created: 2026-12-17
updated: 2026-12-17
owner: self
source: arxiv:2212.05280
expert_seats:
  - AGT-033
  - AGT-016
  - AGT-032
roadmap_phase: phase4
---

# Skill Card: Creator-Seeding Sample ROI Gate — 达人寄样组合优化与增量门

> **论文**：Optimal Influencer Marketing Campaign Under Budget Constraints Using Frank-Wolfe (IEEE TNSE, 2022)
> **arXiv**：2212.05280 | **桥梁**: 15-营销投放分析 ↔ 01-因果推断 ↔ 04-供应链 ↔ 16-智能体工程 | **画布机制**: `AD-04 达人联盟商业运营 / 预算化寄样组合与增量门禁` | **席位**: `AGT-033`, `AGT-016`, `AGT-032`
> **反直觉来源**：把预算全灌给"性价比最高"的头部达人是错的——log 饱和下应跨受众错开投放。真实 Twitter trace（预算 10,000 EUR/day、δ=10）上 Frank-Wolfe 比这条经验法则多拿 **33.533%** 销量（Table 4, p.11），合成 AB 网络 N=20K、δ=5 时最高 **76.723%**（Table 3, p.10）。
> **业务桥**：母婴出海寄样不是"谁粉丝多寄给谁"，而是在货币预算 + 样品库存 + 单人上限三重约束下把每个达人当可调参与率的连续仓位；且论文度量的是曝光不是增量销量，ROI 门必须外挂因果口径，寄样动作还必须原子提交，避免"库存已扣、货未发出"的双记不一致。

---

## ① 算法原理

### 核心思想

实证锚点：真实 Twitter trace 上 FW 销量相对提升 vs BIM **23.645%**、vs Heuristic **33.533%**（Table 4, p.11），且 §3.2 把线性子问题从单纯形最坏 **O(2^N)** 降到排序 **O(N log N)**。

论文把"选谁、每人投多深"写成连续凸规划 [BPO-G]（§2.3 式8, p.5）：决策变量是每人参与率 `a_n∈[0,r_n]`，约束 `Σ c_n·λ_n·a_n ≤ B`，目标 `Σ_j U_j(Σ_n a_n p_n^j)`。用 Frank-Wolfe 迭代，每步的线性子问题靠"按 `∇U_k/(c_k λ_k)` 降序灌满预算"精确解（Lemma 1, §3.2 p.6），Theorem 1 给出 `O(1/t)` 收敛界 `U(a*)−U(a^t) ≤ 2C/(t+2)`。`U_j(x)=log(δx+1)` 的凹性建模销量边际递减——这正是寄样该"错开投放"而非"堆一个头部"的数学原因。

### 数学直觉

`∇_k U = Σ_j U_j'(ω_j) p_k^j`，`U_j'(x)=δ/(δx+1)`：某受众被喂到饱和后其梯度塌陷，下一轮排序自动把预算推给覆盖"未饱和受众"的达人。Prop 1（§2.3 p.5）指出最优寄样天然是"少数人拿满档期 + 至多一人拿零头"，而非均匀撒样。

### 关键假设与迁移

- 论文假设窗口内报价不可违约（§2 p.3）；真实寄样是"扣库存+建履约单+发运"多步事务，须原子提交/回滚——本卡引用 Atomix 补齐（缺口③）。
- `p_n^j` 是观测印象占比、`log` 是人为饱和形状，都不含反事实：论文度量 exposure 不是 lift，ROI 门必须外挂因果增量（缺口②）。
- 论文只有货币约束，无实物样品 SKU 库存与单人整数件上限（缺口①），需把 `a_n` 离散化并加库存预留，接 04-供应链。

实测锚点：合成 AB 网络 N=20K、δ=5 时 Frank-Wolfe 相对「全灌头部达人」经验法则多拿的销量最高 76.723%（Table 3, p.10）。

## ② 母婴出海应用案例

### 场景1：新品奶瓶 KOC 冷启动寄样分配

- **业务问题**：AGT-033 要在 €600/周预算、只有 10 个样品库存下决定给 5 类达人各寄几件，凭"粉丝量级+报价"拍脑袋会把预算堆给头部 Macro，而头部受众已被大量同类寄样喂饱。
- **预期产出**：FW 输出每人参与率→整数寄样件数（受 `r_n` 与库存夹紧），并给出被 ROI 门挡下的达人清单及边际增量销量预估，供 AGT-016 做库存预留。
- **三轨验证**：成本看预算与样品双重不超支；合规看寄样留痕可审计；风险看"高曝光低增量"被误判为值得寄（须由因果门兜底）。

### 场景2：跨平台寄样事务与增量门

- **业务问题**：AGT-032 同一达人发 IG 短视频 + TikTok 切片不应重复计功；寄样扣库存、下单、发运任一步失败会造成预算已扣货未发的双记。
- **预期产出**：同人跨平台势能合并进同一饱和曲线；寄样走原子提交，库存不足则整批回滚（reserved=0），不产生部分扣样。
- **三轨验证**：成本看重复投放率与回滚次数；合规看事务边界与幂等；风险看增量口径来自外部 uplift 模型，若 uplift 本身未校准门会失效。

## ③ 代码模板

```python
import math
# 内核 = arXiv:2212.05280 §2.3/§3.2 [BPO-G]：变量 a_n∈[0,r_n] 参与率, 约束 Σ c_nλ_n a_n ≤ B,
#   目标 Σ_j log(δ·ω_j+1), ω_j=Σ_n a_n p_n^j。断链①样品库存 ②因果增量ROI门 ③Atomix原子提交
INF = [  # c=单样+佣金EUR, lam=周寄样能力, r=单人上限, incr=每样因果增量销量(外部uplift,论文只给exposure)
    {"id":"n1","c":6.0,  "lam":4,"r":2,"incr":0.9}, {"id":"n2","c":9.0, "lam":5,"r":3,"incr":1.1},
    {"id":"n3","c":40.0, "lam":6,"r":4,"incr":2.1}, {"id":"n4","c":78.0,"lam":7,"r":5,"incr":1.5},
    {"id":"n5","c":260.0,"lam":8,"r":6,"incr":0.7}]
MARGIN = 22.0  # 每增量销量毛利 EUR（业务假设）
IDS = [x["id"] for x in INF]; INFO = {x["id"]: x for x in INF}
# p_n^j：newborn 由 n1+n2 冗余覆盖、toddler 由 n3 独家、maternity 由 n4+n5（每列归一化满足式1 Σ_n p=1）
RAW = {"n1":[.9,0,0],"n2":[.9,0,0],"n3":[0,1,0],"n4":[0,0,.9],"n5":[0,0,.9]}
P = {i: [RAW[i][j]/sum(RAW[n][j] for n in IDS) for j in range(3)] for i in IDS}

def grad(a, d):  # ∇_k U(a)=Σ_j U_j'(ω_j)p_k^j,  U_j(x)=log(δx+1)→U_j'=δ/(δx+1)  (§2.3/§3.1)
    om = [sum(a[n]*P[n][j] for n in IDS) for j in range(3)]
    return {n: sum(d/(d*om[j]+1)*P[n][j] for j in range(3)) for n in IDS}

def lmo(g, B):  # Algorithm 1/Lemma 1：按 ∇U_k/(c_kλ_k) 降序灌满预算，O(N log N) 替代单纯形 O(2^N)
    s, b = {n:0.0 for n in IDS}, B
    for n in sorted(IDS, key=lambda x: g[x]/(INFO[x]["c"]*INFO[x]["lam"]), reverse=True):
        if b <= 0: break
        t = min(INFO[n]["r"], b/(INFO[n]["c"]*INFO[n]["lam"])); s[n]=t; b -= t*INFO[n]["c"]*INFO[n]["lam"]
    return s

def frank_wolfe(B, d, T=20, eps=0.1):  # Algorithm 2：停止准则 迭代≤20 或 FW gap<0.1（§5.1 p.10）
    a = {n:0.0 for n in IDS}
    for t in range(T):
        g = grad(a, d); s = lmo(g, B); gap = sum(g[n]*(s[n]-a[n]) for n in IDS)  # Thm1: U(a*)-U(aᵗ)≤2C/(t+2)
        if gap < eps: break
        gm = 2/(t+2); a = {n: a[n]+gm*(s[n]-a[n]) for n in IDS}
    return a

def rule_of_thumb(B):  # §3.3 线性效用一步贪心 baseline（卡片 demo 对照组）
    s, b = {n:0.0 for n in IDS}, B
    for n in sorted(IDS, key=lambda x: sum(P[x])/(INFO[x]["c"]*INFO[x]["lam"]), reverse=True):
        t = min(INFO[n]["r"], b/(INFO[n]["c"]*INFO[n]["lam"])); s[n]=t; b -= t*INFO[n]["c"]*INFO[n]["lam"]
    return s

util = lambda a,d: sum(math.log(d*sum(a[n]*P[n][j] for n in IDS)+1) for j in range(3))
spend = lambda a: sum(a[n]*INFO[n]["c"]*INFO[n]["lam"] for n in IDS)
def to_samples(a): return {n: min(INFO[n]["r"], math.ceil(a[n]*INFO[n]["lam"])) for n in IDS}  # 断链①：连续→整数件
def roi_gate(u, floor):  # 断链②：论文度量曝光非 lift，增量口径外部注入；单样净增量=incr*margin-c 跌破 floor 不寄
    return sorted(n for n in IDS if u[n] and INFO[n]["incr"]*MARGIN-INFO[n]["c"] >= floor)
def commit(accepted, u, stock):  # 断链③：扣库存+建履约单+发运多步事务，任一失败整批回滚（Atomix 语义）
    need = sum(u[n] for n in accepted)
    return {"ok": True, "reserved": need} if need <= stock else {"ok": False, "reserved": 0}

B, d, stock, floor = 600.0, 10.0, 10, 6.0  # δ=10 对齐 Table4 真实 trace 口径；预算=业务假设
afw, arot = frank_wolfe(B, d), rule_of_thumb(B)
assert util(afw, d) > util(arot, d) - 1e-9                     # FW 饱和下严格优于一步贪心（§5.2 FW>Heuristic）
assert spend(afw) <= B+1e-6 and all(0 <= afw[n] <= INFO[n]["r"]+1e-9 for n in IDS)  # Σ B_n≤B, 0≤a≤r
s1 = lmo(grad(afw, d), B)
assert sum(1e-9 < s1[n] < INFO[n]["r"]-1e-9 for n in IDS) <= 1  # Prop1：oracle 至多一人拿零头
u = to_samples(afw); acc = roi_gate(u, floor)
assert "n5" not in acc and "n1" in acc and len(acc) >= 2       # ROI 门挡下高曝光低增量的 Macro
ok = commit(acc, u, stock); short = commit(acc, u, sum(u[n] for n in acc)-1)
assert ok["ok"] and not short["ok"] and short["reserved"] == 0  # 库存不足整批回滚，无部分扣样
print(f"FW参与率={ {n:round(afw[n],2) for n in IDS} } 花费={spend(afw):.0f}/{B:.0f}EUR 寄样={u}")
print(f"过门={acc} 提交={ok['ok']} 净增量={sum((INFO[n]['incr']*MARGIN-INFO[n]['c'])*u[n] for n in acc):.0f}EUR")
print(f"FW={util(afw,d):.2f} vs 贪心={util(arot,d):.2f} (+{(util(afw,d)-util(arot,d))/util(arot,d)*100:.1f}%)")
print("[✓] Creator-Seeding-Sample-ROI-Gate 测试通过")
```

## ④ 技能关联

- **增量口径上游**：[[Skill-Uplift-Modeling]]：ROI 门里的 `incr` 必须是 uplift 的 ITE，而非观测销量，否则把自然销量记给寄样。
- **归因校准**：[[Skill-Cannibalization-Corrected-Attribution-Calibration]]：跨达人/跨 SKU 蚕食校正，喂给增量门的 lift 口径来源。
- **同域近邻**：[[Skill-KOL-ROI-Causal-Attribution]]：KOL 投放的因果 iROAS，本卡的预算分配以其为价值目标输入。
- **预算分配视角**：[[Skill-Multi-Objective-Budget-Allocation]]：FW 给的是"给定预算下的最优参与率"，与其多目标预算切分互补。
- **事务边界**：[[Skill-Atomix-Transactional-Tool-Calls]]：寄样"扣库存+下单+发运"的原子提交与幂等回滚由 Atomix 承担。
- **库存预留**：[[Skill-New-Product-Inventory-Coldstart]]：`a_n→整数件` 离散化后要接住安全库存与新品冷启动的实物预留。

## ⑤ 商业价值评估

- **ROI 预估（业务假设，非生产事实）**：FW 相对经验法则的销量提升在论文实测为 33.533%（真实 trace）到 76.723%（合成 AB），落到母婴出海即"同样 € 预算换更多增量 GMV"。示意（BUSINESS_ASSUMPTION，需自家达人历史回测）：周预算 €600、单样增量销量约 0.7–2.1 件、毛利 €22，一次把头部错配重排到中腰部可覆盖样品+佣金成本；真正价值是让寄样决策可复现、可审计、可回滚，而非依赖运营直觉。
- **实施难度**：⭐⭐⭐☆☆；FW 与贪心 baseline 都是几十行，难点在三处断链的接入——库存整数化、增量 lift 口径的外部供给、寄样事务的原子提交。
- **优先级**：⭐⭐⭐⭐☆；直接决定投放预算与样品资金占用，涉及自动下单/扣库存的场景优先。
