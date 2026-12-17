---
title: Contribution-Profit Dual Verify Gate — GMV序×贡献利润序双核验门
doc_type: knowledge
module: 23-运营财务
topic: contribution-profit-dual-verify-gate
status: stable
created: 2026-12-17
updated: 2026-12-17
owner: self
source: arxiv:2405.02183
expert_seats:
  - AGT-021
  - AGT-040
  - AGT-037
  - AGT-025
roadmap_phase: phase4
---

# Skill Card: Contribution-Profit Dual Verify Gate — GMV序×贡献利润序双核验门

> **论文**：Metalearners for Ranking Treatment Effects (2024)
> **arXiv**：2405.02183 | **桥梁**: 23-运营财务 ↔ 01-因果推断 ↔ 13-广告分析 | **画布机制**: `C-036 经营经济性评估 / 双排序核验门` | **席位**: `AGT-021`, `AGT-040`, `AGT-037`, `AGT-025`
> **反直觉来源**：30 组（数据集×metalearner）对比里，先点估计效应再排序的 pointwise 目标只有 7/30 组拿到最高 AUQC，listwise 目标 16/30 组最优、20/30 组胜过 pointwise；MSE 对 AUQC 没有预测力，Kendall τ 与 AUQC 相关 ρ > 0（全部模型），排序模型 ρ > 0.9——预测更准的模型给的分配更差。
> **业务桥**：BVS-01 底账上「GMV 涨」和「贡献利润涨」是两条排序；广告加投、Coupon、清货、退款补救揉成的联合行动包只按 GMV 序放行，就会把净贡献为负的高流量包夹带进预算。双核验门要求两条序给出同一个 top-B 前缀才放行。

---

## ① 算法原理

### 核心思想

实证锚点：30 组对比中 pointwise 最优仅 7/30，listwise 最优 16/30 并胜过 pointwise 20/30；MSE 不预测 AUQC，Kendall τ 与 AUQC 相关 ρ > 0（全部模型），排序模型 ρ > 0.9（§5.2/§5.3, Fig.3）。

方法把结局定义成增量利润而非转化率：synthetic 设定激励成本 C = 0.1R，观测结局 Y = 收入 − 成本（§5.1）。预算 B 事先未知（B ∼ U(1,n)，§3.2），所以要学的不是每个对象的效应值，而是整体排序 π；质量用 Qini 曲线下面积 AUQC 衡量（§3.3）。

### 数学直觉

AUQC = Σ_{k} Σ_{i≤k} τ_i，即每个 τ 按其名次被重复计入 (n − i + 1) 次，恰等于 gain = τ、discount d(i) = n − i + 1 的 NDCG（§4.1.2）。于是 LambdaMART 式 listwise 损失直接最大化 AUQC。pairwise 的 O(n²) 用每实例采样 k 对压回 O(kn)，实测 k = 1 就够（§4.1.3, Fig.4）。
论文正文该处排印为平方，按 §4.1.2 推导取线性（claim-ledger 已记录歧义，confidence 0.85）。

### 关键假设与迁移

- 数据须来自随机实验，propensity 可估；混杂观测数据上未验证（§6 列为未来工作）。
- 排序分未校准：S-/T-Learner 的分数差不能当金额用（§5.2）。门只判可行域与前缀，不给利润额。
- 迁移到财务底账：GMV 序与贡献利润序是两条 ranking，Qini 累计增量非负的最大前缀 = 联合行动包的利润可行域；两条序前缀不一致即门报警。

## ② 母婴出海应用案例

### 场景1：Q4 联合行动包在广告费核销前放行

- **业务问题**：Amazon 站把广告加投、Coupon 促销与清货揉成一个行动包按 GMV 增量排序提交，GMV 最高的清仓爆款包把净贡献打成负数。
- **预期产出**：用五维核销台账（收入／折扣／退款／平台费+广告／物流+库龄持有）重算净贡献序，输出两条序的 Kendall τ、利润可行域前缀 B*、被 GMV 序夹带的越界包名单；three-way match 扩到第五维。
- **三轨验证**：成本——台账口径已存在，无需新数据；合规——核销链可审计，判定可回溯到包级明细；风险——排序分未校准，越界只出名单不出金额。

### 场景2：库龄持有边际 × 退款补救的利润序核验

- **业务问题**：90 天+ 婴儿用品清货名单按流量排，退货率与补救成本高的 SKU 排在前面，钱花在越清越亏的货上。
- **预期产出**：把库龄持有边际与退款补救成本计入 τ 后按利润序重排，与 GMV 序双核验，输出 B* 前缀（利润可行域）与 top-B 差异审计标签，交 AGT-037 与 AGT-025 复核。
- **三轨验证**：成本——持有与补救成本已有台账；合规——折扣幅度受平台 ToS 与清货政策约束；风险——B 事先未知，只能交付前缀曲线而非单点最优批量。

## ③ 代码模板

```python
# GMV序×贡献利润序双核验门 —— 锚定 arXiv:2405.02183 §3.2/§3.3/§4.1.2/§4.1.3/§5.2-5.3
# 结局=增量利润(收入−激励成本)，分配=top-B 排序，Qini 累计增量非负的最大前缀=利润可行域
import math

# (行动包, GMV增量, 毛利率, 激励+持有+补救成本) -> τ = 净贡献增量
PACKAGES = [
    ("清仓爆款包", 120000, 0.10, 28000),
    ("稳定复购包",  60000, 0.20,  2900),
    ("新品孵化包",  45000, 0.20,  3800),
    ("内容种草包",  30000, 0.30,  7200),
    ("达人分销包",  26000, 0.15,  4500),
    ("B2B报价包",   20000, 0.35,  9400),
]
gmv = [p[1] for p in PACKAGES]
tau = [round(p[1] * p[2] - p[3]) for p in PACKAGES]   # C=0.1R 同构：净收益口径
n = len(tau)

def order_by(vals):
    return sorted(range(len(vals)), key=lambda i: -vals[i])
def prefixes(vals):
    out, s = [], 0
    for v in vals:
        s += v
        out.append(s)
    return out
def auqc(order):                                    # §3.3 Qini 面积
    return sum(prefixes([tau[i] for i in order]))
def listwise_loss_target(order):                    # §4.1.2 NDCG, d(i)=n-i+1
    return sum(tau[order[i]] * (n - i) for i in range(n))
def kendall(a, b):                                  # 两条排序一致性；§5.3: τ 预测 AUQC
    pos = {i: r for r, i in enumerate(b)}
    conc = disc = 0
    for x in range(n):
        for y in range(x + 1, n):
            if pos[a[x]] < pos[a[y]]:
                conc += 1
            else:
                disc += 1
    return (conc - disc) / (conc + disc)
def feasible_budget(order):                         # 利润可行域 = 累计非负最大前缀
    return max([k for k, c in enumerate(prefixes([tau[i] for i in order]), 1) if c >= 0] or [0])
gmv_order, profit_order = order_by(gmv), order_by(tau)
assert math.isclose(auqc(profit_order), listwise_loss_target(profit_order))   # NDCG ≡ AUQC
# pointwise 目标：MSE 小但名次错位；listwise 目标：MSE 大(未校准)但保序 —— §5.2/§5.3
pred_point = [-15900, 9000, 5300, -700, 1900, -2300]
pred_list = [720, 18000, 15000, 12000, 9000, 6000]
mse = lambda p: sum((p[i] - tau[i]) ** 2 for i in range(n)) / n
assert mse(pred_point) < mse(pred_list) and auqc(order_by(pred_point)) < auqc(order_by(pred_list))
k = 1                                               # §4.1.3 每实例采样 k 对 -> O(kn)
assert n * k < n * (n - 1) // 2 and n * k == n
blocked = sorted({PACKAGES[i][0] for i in gmv_order[:feasible_budget(gmv_order)]} -
                 {PACKAGES[i][0] for i in profit_order[:feasible_budget(profit_order)]})
assert blocked == ["清仓爆款包"]

print(f"tau={tau}")
print(f"AUQC 利润序={auqc(profit_order)} GMV序={auqc(gmv_order)} "
      f"B*(利润)={feasible_budget(profit_order)} B*(GMV)={feasible_budget(gmv_order)}")
print(f"Kendall tau(GMV序,利润序)={kendall(gmv_order, profit_order):.3f}")
print(f"MSE point={mse(pred_point):.0f} < list={mse(pred_list):.0f} "
      f"但 AUQC point={auqc(order_by(pred_point))} < list={auqc(order_by(pred_list))}")
print("门拦截(净贡献为负被GMV序夹带)=" + ",".join(blocked))
print("[✓] GMV×贡献利润双核验门测试通过")
```

## ④ 技能关联

- **底件（口径来源）**：[[Skill-Contribution-Margin-By-Channel]]——净贡献口径与分摊基由它定，本卡在其上加双排序门控。
- **底件（成本维度）**：[[Skill-PL-Attribution-Analysis]]——P&L 四层拆解提供 τ 的成本输入。
- **对照基线**：[[Skill-Uplift-Modeling]]——先点估计 CATE 再排序，正是论文指出与决策不对齐的那条路。
- **可组合**：[[Skill-Guardrailed-Uplift-Targeting]]——本卡给出可行域，它负责在域内选人。
- **可组合**：[[Skill-Inventory-Aging-Cost-Management]]——库龄持有边际是 τ 的成本项。
- **延伸**：[[Skill-ROAS-Budget-Optimization]]——边际 ROAS 只在利润可行域内才等于该加的钱。

## ⑤ 商业价值评估

- **ROI 预估（业务假设，非生产事实）**：拦下一个「GMV 最高、净贡献为负」的清仓包即回本——③ 夹具里该包 GMV 12 万美元、净贡献 −1.6 万美元；更大价值是让投放／促销／清货／退款四类动作共用一道门，BVS-01 底账不被单指标冲淡。
- **实施难度**：⭐⭐⭐⭐☆；算法只是排序指标加两条序的比对，成本在五维台账口径统一与 three-way match 扩展。
- **优先级**：⭐⭐⭐⭐⭐；凡占用资金、触及毛利或需要自动放行的联合行动包，先过门再执行。
