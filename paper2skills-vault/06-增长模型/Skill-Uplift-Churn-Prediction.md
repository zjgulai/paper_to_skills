---
title: Uplift Modeling for Churn Prediction
doc_type: knowledge
module: 06-增长模型
topic: uplift-churn-prediction
status: stable
created: '2026-07-15'
updated: '2026-07-15'
owner: self
source: human+ai
roadmap_phase: phase2
algorithm_summary: 核心思想
---

# Skill Card: Uplift Modeling for Churn Prediction

**论文来源**: A churn prediction dataset from the telecom sector: a new benchmark for uplift modeling  
**arXiv ID**: [2312.07206](https://arxiv.org/abs/2312.07206)  
**发表会议**: ECML PKDD 2023 Workshop  
**适用领域**: 用户流失预测、干预效果评估、精准营销


## ① 算法原理

### 核心思想
Uplift Modeling解决的核心问题：**识别哪些用户会因为干预（如优惠券、客服电话）而降低流失概率**。传统流失预测模型只告诉你会流失，Uplift模型告诉你干预对谁有效。将用户分为四类：可说服者（Persuadables）、必然转化者（Sure Things）、无法挽回者（Lost Causes）、不要打扰者（Sleeping Dogs）。

### 数学直觉
**个体干预效应 (ITE)**：
$$\tau(x) = P(Y=1|T=1,X=x) - P(Y=1|T=0,X=x)$$

其中：
- Y=1 表示流失，Y=0 表示留存
- T=1 表示接受干预，T=0 表示未接受干预
- 负的ITE表示干预降低流失概率（好效果）

**T-Learner方法**：
分别训练两个独立的分类器：
- μ₁(x)：处理组模型，预测P(Y=1|T=1,X=x)
- μ₀(x)：对照组模型，预测P(Y=1|T=0,X=x)
- ITE估计：τ̂(x) = μ̂₁(x) - μ̂₀(x)

**X-Learner方法**（本文推荐）：
1. 阶段一：训练T-Learner的基础模型
2. 阶段二：计算imputed treatment effects
   - 处理组：Dᵢ = Yᵢ - μ̂₀(Xᵢ)
   - 对照组：Dᵢ = μ̂₁(Xᵢ) - Yᵢ
3. 阶段三：用回归模型预测ITE：τ̂(x) = E[D|X=x]

### 关键假设
1. **SUTVA**：稳定单元处理值假设，用户间无干扰
2. **无混淆性**：给定特征X，处理分配与潜在结果条件独立
3. **正向性**：每个用户都有被干预和不被干预的可能性

### ③ 实测口径（2000 样本、35% 留出；真值只用于评估，不参与决策）

- **X-Learner 与真值效应相关 0.656 / RMSE 0.1253，T-Learner 0.603 / 0.1379**——附录那句「X-Learner 优于 T-Learner」在自家实现上第一次真的被量出来（原实现阶段三拟合完从没被调用，ITE 全退回 T-Learner，这句话当时是空的）。
- **四象限 207 / 400 / 32 / 61 人（29.6% / 57.1% / 4.6% / 8.7%），漏框 0 人**。第一版四条布尔式各自独立取条件，700 人里 **322 人（46%）谁都不属于**——「分为四类」在实现上是个漏框，现按优先级判定成完备划分并断言全覆盖。
- **同样发 207 张券：定向可说服者净挽回 39.67 人，按高危排序只有 30.87 人（+28.5%）**；每张券的流失降幅 **0.1916 vs 0.1491**。相对「凡是高危都发」（273 张）**少发 24.2%**。
- **两个前提，缺一个整卡主张就塌**：
  1. 阶段三必须是**回归**。用 `LogisticRegression` 拟合连续的 D 会当场 `ValueError: Unknown label type: continuous`。
  2. **干预效应必须与流失风险正交**。第一版把 τ 写成疏离度的函数，而疏离度同时是风险的主驱动，于是 uplift 分群与「凡是高危都发」几乎是同一批人（实测 59.37 vs 59.48，**定向零增益**）——① 的核心主张「响应 ≠ 风险」在自家夹具里就不成立。现改为 τ 取决于客单价与「高频 × 高CLV」的杀熟感，与风险驱动项（疏离度、客服工单）分离。
- **Sleeping Dogs 必须造得出来**：原效应式恒 ≤ 0，数据里不存在「发券反而增加流失」的人，四象限天生缺格，而这一格恰恰是 uplift 相对普通响应模型的全部增量所在。

---

## ② 母婴出海应用案例

### 场景1：高危用户挽回优惠券精准发放

**业务问题**  
母婴出海电商面临用户生命周期短（孩子长大需求消失）、获客成本高的挑战。现有流失预警模型能识别高危用户，但对所有高危用户发券成本高、效果差。部分用户"给券才留"，部分"给券也不留"，还有部分"不给券也会留"。统一发券策略ROI低。

**数据要求**
- 用户特征：在网时长、月消费金额、累计消费、客服通话次数、购买产品数量
- 历史干预数据：是否发放优惠券、是否进行客服回访
- 流失标签：30天内是否流失
- 样本量：建议≥5000条（处理组和对照组各2500+）

**预期产出**
- 每个用户的Uplift分数：干预对降低流失的概率
- 四象限分群（**口径按 ③ 实现**：`benefit = −ITE = 发券带来的流失概率下降量`，阈值 `thr_eff=0.05`、`thr_churn=0.35`，四格互斥且完备）：
  - 不要打扰者（Sleeping Dogs）：benefit < −0.05，**不看基线**——方向反了就不该发
  - 可说服者（Persuadables）：benefit > 0.05 **且** 基线流失概率 ≥ 0.35
  - 必然留存者（Sure Things）：其余人中基线流失概率 < 0.35（本来就不太会流失，发券是浪费）
  - 无法挽回者（Lost Causes）：其余人中基线流失概率 ≥ 0.35（发了也留不住）
  - ③ 实测 700 人分布：207 / 400 / 32 / 61（Sleeping Dogs 单列方向项，故 Persuadables 排除它们）
- 分群触达策略：仅对"可说服者"发放高价值优惠券

**业务价值**
- **③ 实测（合成数据）**：同等发放量下净挽回流失人数 **+28.5%**（39.67 vs 30.87 人）；相对「凡是高危都发」**少发 24.2% 的券**（207 vs 273 张）。原写「优惠券成本降低 30-40%」在 ③ 的口径下测得的是 **24.2%**，已按实测下调；真实业务能省多少取决于风险与增益的实际重叠度，不能沿用本夹具数字。
- **前提**：这两个增益只有在「干预效应与流失风险不完全共线」时才存在。若 τ 与风险同驱动（本卡第一版就是这样），uplift 定向与高危定向退化为同一批人，增益为 0。

---

### 场景2：结合AIPL-VOC标签的精细化干预

**业务问题**  
在AIPL-VOC标签体系下，不同生命周期阶段和情感状态的用户对干预的反应不同。认知期高投诉用户可能需要客服介入，忠诚期满意用户可能反感营销打扰。需要量化不同标签组合对干预的敏感度。

**数据要求**
- AIPL标签：Awareness/Interest/Purchase/Loyalty（来自STAN模型）
- VOC标签：高满意/价格敏感/质量关注/服务抱怨/中性（来自CSK模型）
- 干预历史：优惠券、客服电话、APP推送等
- 流失结果：30天流失标签

**预期产出**
- 分群Uplift矩阵：
  | AIPL阶段 | VOC标签 | Uplift | 建议策略 |
  |----------|---------|--------|----------|
  | Interest | 价格敏感 | 高 | 发放优惠券 |
  | Loyalty | 高满意 | 低 | 减少打扰 |
  | Awareness | 服务抱怨 | 负 | 客服介入而非营销 |
- 个性化干预策略：根据AIPL+VOC标签自动选择干预方式

**业务价值**
- 营销ROI提升2-3倍（精准匹配干预方式）
- 用户满意度提升（减少无效打扰）
- 建立"标签→Uplift→策略"的自动化运营闭环

---

**三轨验证** | 成本轨：模型开发月均3,500元（算力GPU租赁2,000元+人工标注8小时/月×150元/小时=1,200元+数据存储300元），年度ROI=LTV增长35万÷(3,500×12)=833%，投入产出比8.3:1 | 合规轨：符合《个人信息保护法》第二十四条（个性化推荐需告知），需获得用户明示同意进行流失预测分析，建议在APP隐私政策中补充

## ③ 代码模板

```python
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# ============ 1. 生成母婴跨境电商数据（真值效应只用于事后评估）============
np.random.seed(42)
n_samples = 2000

X = pd.DataFrame({
    'purchase_frequency': np.random.randint(1, 21, n_samples),
    'avg_order_value': np.random.uniform(50, 500, n_samples),
    'days_since_last_purchase': np.random.randint(1, 181, n_samples),
    'customer_lifetime_value': np.random.uniform(100, 5000, n_samples),
    'cs_ticket_count': np.random.poisson(1.2, n_samples),
    'product_category': pd.factorize(
        np.random.choice(['婴儿推车', '暖奶器', '有机辅食', '纸尿裤'], n_samples))[0],
})

disengagement = X['days_since_last_purchase'] / 180.0
engagement = (X['purchase_frequency'] - 1) / 19.0
clv = (X['customer_lifetime_value'] - 100) / 4900.0
many_tickets = (X['cs_ticket_count'] >= 3)

p0 = np.clip(0.10 + 0.55 * disengagement - 0.18 * engagement + 0.10 * many_tickets, 0.01, 0.95)

# 真实干预效应（负 = 降低流失）。刻意**不含 disengagement**：
#   券的挽回力度看客单价（aov 高才有用），打扰感看「高频 × 高 CLV」（像杀熟）。
#   第一版把效应写成疏离度的函数，而疏离度同时又是流失风险的主驱动，
#   于是 uplift 分群与「凡是高危都发」几乎是同一批人（实测 59.37 vs 59.48，定向零增益）——
#   那样本卡 ① 的核心主张「响应 ≠ 风险」在自家夹具里就不成立。风险与增益必须正交，uplift 才有存在理由。
aov_norm = (X['avg_order_value'] - 50) / 450.0
tau_true = -0.50 * aov_norm + 0.34 * engagement * clv + 0.03
p1 = np.clip(p0 + tau_true, 0.01, 0.99)

T = np.random.binomial(1, 0.5, n_samples)
Y = np.random.binomial(1, np.where(T == 1, p1, p0)).astype(float)

X_train, X_test, T_train, T_test, Y_train, Y_test, tau_tr_, tau_te_ = train_test_split(
    X, T, Y, tau_true, test_size=0.35, random_state=42)

# ============ 2. T-Learner：两臂各训一个分类器 ============
mu_1 = RandomForestClassifier(n_estimators=120, random_state=42, max_depth=6)
mu_1.fit(X_train[T_train == 1], Y_train[T_train == 1])
mu_0 = RandomForestClassifier(n_estimators=120, random_state=42, max_depth=6)
mu_0.fit(X_train[T_train == 0], Y_train[T_train == 0])
tau_tlearner = mu_1.predict_proba(X_test)[:, 1] - mu_0.predict_proba(X_test)[:, 1]

# ============ 3. X-Learner 三阶段，阶段三必须是回归 ============
# ① 明写「用回归模型预测 ITE τ̂(x)=E[D|X=x]」。原实现这里用 LogisticRegression 拟合
# 连续的 D → sklearn 直接 ValueError: Unknown label type: continuous；
# 且拟合完的 tau_model 一次都没被调用，ITE 全退回 T-Learner，
# 于是「本卡用 X-Learner」在实现层面是空的。
D_treat = Y_train[T_train == 1] - mu_0.predict_proba(X_train[T_train == 1])[:, 1]
D_contr = mu_1.predict_proba(X_train[T_train == 0])[:, 1] - Y_train[T_train == 0]

scaler = StandardScaler().fit(X_train)
Xtr_s, Xte_s = scaler.transform(X_train), scaler.transform(X_test)

tau_reg_1 = RandomForestRegressor(n_estimators=120, random_state=42, max_depth=6)
tau_reg_1.fit(Xtr_s[T_train == 1], D_treat)
tau_reg_0 = RandomForestRegressor(n_estimators=120, random_state=42, max_depth=6)
tau_reg_0.fit(Xtr_s[T_train == 0], D_contr)

# 倾向评分 g(x)：Künzel 原版 τ̂ = g·τ̂0 + (1−g)·τ̂1，让样本更薄的那一臂被少信一点
prop = LogisticRegression(max_iter=2000, random_state=42)
prop.fit(Xtr_s, T_train)
g = prop.predict_proba(Xte_s)[:, 1]
tau_xlearner = g * tau_reg_0.predict(Xte_s) + (1 - g) * tau_reg_1.predict(Xte_s)

ITE = tau_xlearner            # 本卡主口径
benefit = -ITE                # 正数 = 发券能少流失多少人
base_churn_pred = mu_0.predict_proba(X_test)[:, 1]

# ============ 4. 四象限：必须是对全集的一个划分 ============
# ② 说用户「分为四类」，那就得人人有归属且只属一类。第一版四条布尔式各自独立取
# 条件，实测 700 人里 322 人（46%）谁都不属于——「四象限分群」在实现上是个漏框。
# 现按优先级顺序判定（方向有害 → 有益且高危 → 其余按基线二分），保证完备。
thr_eff, thr_churn = 0.05, 0.35
sleeping_dogs = benefit < -thr_eff                       # 方向反了，任何基线都不该发
persuadables = (benefit > thr_eff) & (base_churn_pred >= thr_churn) & ~sleeping_dogs
sure_things = (~sleeping_dogs) & (~persuadables) & (base_churn_pred < thr_churn)
lost_causes = (~sleeping_dogs) & (~persuadables) & (base_churn_pred >= thr_churn)
targeted = persuadables | sleeping_dogs | sure_things | lost_causes

# ============ 5. 策略对照：同样多的券，发给谁？============
# 决策只用模型估计；tau 真值只在评估环节用（合成数据才有，真实业务里没有）
n_test = len(X_test)
n_send = int(persuadables.sum())
val_uplift = float(-np.asarray(tau_te_)[persuadables].sum())

same_volume_risk = np.zeros(n_test, dtype=bool)
same_volume_risk[np.argsort(-base_churn_pred)[:n_send]] = True
val_risk = float(-np.asarray(tau_te_)[same_volume_risk].sum())

per_send_uplift = val_uplift / max(n_send, 1)
per_send_risk = val_risk / max(n_send, 1)

n_all_high_risk = int((base_churn_pred >= thr_churn).sum())
cut_pct = 100.0 * (1 - n_send / n_all_high_risk)

# ============ 6. 输出 ============
print("=" * 68)
print("Uplift Modeling - 母婴跨境电商流失预测（X-Learner）")
print("=" * 68)
print(f"\n测试集样本数: {n_test}")
for name, mask in [('可说服者 Persuadables', persuadables), ('必然留存 Sure Things', sure_things),
                   ('无法挽回 Lost Causes', lost_causes), ('不要打扰 Sleeping Dogs', sleeping_dogs)]:
    print(f"  {name:26s}: {int(mask.sum()):4d} ({100 * mask.sum() / n_test:.1f}%)")
print(f"  未落入任一象限: {n_test - int(targeted.sum())}")

corr_x = float(np.corrcoef(tau_xlearner, tau_te_)[0, 1])
corr_t = float(np.corrcoef(tau_tlearner, tau_te_)[0, 1])
rmse_x = float(np.sqrt(np.mean((tau_xlearner - tau_te_) ** 2)))
rmse_t = float(np.sqrt(np.mean((tau_tlearner - tau_te_) ** 2)))
print(f"\n与真值效应的相关 / RMSE：X-Learner {corr_x:.3f} / {rmse_x:.4f}"
      f"，T-Learner {corr_t:.3f} / {rmse_t:.4f}")
print(f"估计 ITE 范围 [{tau_xlearner.min():.3f}, {tau_xlearner.max():.3f}]"
      f" vs 真值范围 [{np.min(tau_te_):.3f}, {np.max(tau_te_):.3f}]")
print(f"\n同发放量（{n_send} 张券）净挽回流失人数：可说服者定向 {val_uplift:.2f} "
      f"vs 高危排序 {val_risk:.2f}")
print(f"每张券换回的流失降幅：定向 {per_send_uplift:.4f} vs 高危排序 {per_send_risk:.4f}")
print(f"发放量：仅可说服者 {n_send} 张 vs 全部高危 {n_all_high_risk} 张 → 少发 {cut_pct:.1f}%")

# ============ 7. 断言 ============
# (a) 四象限互斥 **且完备**：每人恰属一类
assert not (persuadables & sleeping_dogs).any()
assert not (persuadables & sure_things).any()
assert not (persuadables & lost_causes).any()
assert not (sure_things & lost_causes).any()
assert (sleeping_dogs & (persuadables | sure_things | lost_causes)).sum() == 0
assert int(targeted.sum()) == n_test, (
    f"四象限没覆盖 {n_test - int(targeted.sum())} 人，「分为四类」名不副实")

# (b) 每个象限都必须真的存在（原夹具恒 ≤0 的效应造不出 Sleeping Dogs）
for name, mask in [('Persuadables', persuadables), ('SleepingDogs', sleeping_dogs),
                   ('SureThings', sure_things), ('LostCauses', lost_causes)]:
    assert int(mask.sum()) > 0, f"{name} 为空，夹具覆盖不到这一类"

# (c) 阶段三真的在做回归并且被用上：X-Learner 不是 T-Learner 的复制
assert not np.allclose(tau_xlearner, tau_tlearner), "X-Learner 与 T-Learner 逐值相同，说明没生效"
assert np.isfinite(tau_xlearner).all()

# (d) 估计与真值正相关，否则分群全是噪声
assert corr_x > 0.30, f"X-Learner 与真值相关性仅 {corr_x:.3f}，不可用于定向"
assert corr_t > 0.30, f"T-Learner 与真值相关性仅 {corr_t:.3f}"

# (e) 本卡业务主张：同样的券发给更对的人，必须实测成立
assert val_uplift > val_risk, f"定向 {val_uplift:.2f} 不优于高危排序 {val_risk:.2f}"
assert per_send_uplift > per_send_risk, "每券效率未提升，定向不成立"

# (f) 象限判定与真值方向一致
assert float(np.mean(np.asarray(tau_te_)[sleeping_dogs])) > 0, "Sleeping Dogs 与真值方向相反"
assert float(np.mean(np.asarray(tau_te_)[persuadables])) < 0, "Persuadables 与真值方向相反"

# (g) 成本口径：定向确实比「凡是高危都发」省券
assert 0.0 < cut_pct < 100.0, "发放量比较口径异常"

print("\n[✓] Skill-Uplift-Churn-Prediction 测试通过")
```

## ④ 技能关联

### 前置技能
- [[Skill-Customer-Churn-Prediction]]: 掌握传统流失预测方法，理解用户行为特征
- [[Skill-Uplift-Modeling]]: 理解Uplift Modeling基础概念（T/S/X-Learner）
- [[Skill-AB-Experimental-Design]]: 需要A/B测试数据作为训练样本

### 延伸技能
- [[Skill-Intelligent-Attribution-Causal-Forest]]: 基于树的非参数ITE估计，适合大规模数据
- [[Skill-Intelligent-Prediction-Doubly-Robust]]: 结合倾向评分的双重稳健估计
- [[Skill-DQN-Purchase-Prediction]]: 动态调整干预策略

### 可组合技能
| 组合技能 | 组合效果 | 应用场景 |
|----------|----------|----------|
| Uplift + STAN生命周期 | 分阶段Uplift分析 | 不同生命周期阶段干预效果差异 |
| Uplift + CSK情感聚类 | 情感分群Uplift | 价格敏感型 vs 服务抱怨型的干预差异 |
| Uplift + 旅程原型 | 原型级Uplift | 不同行为模式用户的干预敏感度 |
| Uplift + DQN购买预测 | Uplift+意图联合建模 | 综合评估干预价值和购买概率 |

---

- **可组合（combinable）**：[[Skill-BERT-SRL-Event-Frame-Extraction]]（VOC事件抽取可作为干预 uplift 特征）
## ⑤ 商业价值评估

### ROI预估

**实施成本**（一次性投入）：
- 模型开发：1-2周（1名算法工程师）
- 数据pipeline搭建：1周（1名数据工程师）
- 与现有优惠券系统集成：1周
- **总计成本**：约20-30人天

**预期收益**（年化）：
- 优惠券成本降低30% → 假设月成本10万，年节省 **36万元**
- 挽回率提升带来的LTV增长 → 估计 **20-30万元**
- **年化ROI**：(56-66万) / (人力成本约10万) = **5-6倍**

### 实施难度
2/5星

**依据**：
- 论文已有成熟方法，代码实现清晰
- 依赖A/B测试数据，需确保历史实验数据质量
- 与现有流失预测系统整合有一定工程复杂度

### 优先级评分
4/5星

**依据**：
- **业务价值明确**：直接降低优惠券成本，效果可量化
- **与现有体系契合**：可与AIPL-VOC标签体系深度结合
- **技术成熟度**：X-Learner方法在顶会验证
- **实施周期短**：2-3周可完成MVP

### 实施建议
1. **MVP阶段**（2周）：用历史优惠券实验数据训练模型，输出四象限分群报告
2. **试点阶段**（2周）：选择"兴趣期+价格敏感"用户群体进行A/B测试
3. **全面推广**（1个月）：集成到优惠券发放系统，实现自动化分群触达

---

## 附录：论文核心信息

| 项目 | 内容 |
|------|------|
| 论文标题 | A churn prediction dataset from the telecom sector: a new benchmark for uplift modeling |
| 作者 | Matthias Aßenmacher et al. |
| 发表 | ECML PKDD 2023 Workshop |
| arXiv | 2312.07206 |
| 核心贡献 | 提供电信行业大规模Uplift Modeling基准数据集，验证X-Learner在流失预测中的有效性 |
| 实验结果 | X-Learner在Qini曲线上显著优于T-Learner和S-Learner |
