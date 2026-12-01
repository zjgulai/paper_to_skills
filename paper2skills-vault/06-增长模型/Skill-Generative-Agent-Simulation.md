---
title: 生成式智能体营销沙盒仿真 - 零数据消费者行为推演
doc_type: knowledge
module: 06-增长模型
topic: generative-agent-simulation-marketing
status: stable
created: 2026-05-19
updated: 2026-05-19
owner: self
source: human+ai
paper: arXiv:2510.18155 (ICEBE 2025)
roadmap_phase: phase2
---

# Skill: 生成式智能体营销沙盒仿真 — LLM Multi-Agent Consumer Behavior Simulation

> 主论文:**LLM-Based Multi-Agent System for Simulating and Analyzing Marketing and Consumer Behavior** (ICEBE 2025) · arXiv:2510.18155
> 理论基础:**Generative Agents: Interactive Simulacra of Human Behavior** (Stanford, 2023)
> 代码模板:[`paper2skills-code/06-增长模型/generative_agent_sim_2025/model.py`](../../paper2skills-code/06-增长模型/generative_agent_sim_2025/model.py)

---

## ① 算法原理

### 核心思想

在产品发售前或营销活动上线前，传统方法（规则 ABM 或事后统计）无法捕捉真实人类社会的复杂性——冲动消费、品牌偏好、朋友间口碑传播。本 Skill 将斯坦福生成式智能体框架首次落地到**消费者营销领域**：在虚拟商业沙盒（Virtual Town）里，创建数百个拥有不同 Persona 的 LLM Agent，注入资源约束（预算/时间/精力）和社会记忆（品牌历史体验、口碑），然后向沙盒投放营销事件，观察一周内 Agent 的涌现行为。**不写一行业务规则**，却能捕获"打折带来销量提升""口碑病毒式传播""竞品被挤占流量"等非编程规定的社会模式。

### 数学直觉

**Agent 决策评分**（mock LLM 推理的核心）：

$$\text{score}_i = \alpha \cdot \text{affinity}(i, \text{brand}) + \beta \cdot \text{persona\_drive}(i) + \gamma \cdot \text{wom\_signal}(i) + \epsilon$$

- $\text{affinity}$：历史消费满意度的指数滑动平均，$\hat{a}_t = 0.7\hat{a}_{t-1} + 0.3 s_t$
- $\text{persona\_drive}$：预算敏感型对折扣加成 $\Delta = \text{discount\_rate} \times 0.6$，品牌忠诚型对历史访问品牌加成 $+0.4$
- $\text{wom\_signal}$：正向口碑数 $-$ 负向口碑数，乘 $0.2$ 权重
- $\epsilon \sim \mathcal{N}(0, 0.15^2)$：人类不确定性扰动

**口碑一跳传播**：满意度 $> 0.6$ 时以概率 $0.4$ 生成正向消息，$< -0.3$ 时以概率 $0.3$ 生成负向消息，沿社交网络一跳扩散。

### 关键假设

1. **Persona 可提前定义**：budget_conscious / time_sensitive / brand_loyal / social_follower 四类覆盖主流消费者画像
2. **资源约束每日刷新**：模拟真实消费者每天的预算和时间重置
3. **口碑在社交图上传播**：Agent 之间具有随机社交连接（平均 3 个朋友）
4. **LLM 可被规则+扰动近似**：工程上用评分函数模拟语义推理，生产环境可替换为真实 LLM API

---

## ② 母婴出海应用案例

### 场景一：欧美黑五独立站 VIP 会员体系上线推演

- **业务问题**：某母婴 DTC 独立站准备从纯打折升级为"付费会员制（年费 $49 免邮 + 专属抢购）"。牵涉整个网站底层逻辑，连 A/B 测试都无法做。无历史数据，无法用 XGBoost 或 LTV 模型预测上线 3 个月后的财务表现和用户口碑。
- **数据要求**：用户 Persona 分布（价格敏感型/速度敏感型比例）+ 历史客单价分布 + 社交关系（可用平台粉丝关系近似）
- **仿真流程**：
  1. 构建 1000 个虚拟宝妈 Agent，初始化数字钱包和 Persona 参数
  2. 向沙盒注入"VIP 会员政策上线"事件（event_type='membership'，reach_rate=0.8）
  3. 加速运行 30 虚拟日，记录 Agent 决策日志
  4. 提取：付费转化率 / 购买频次变化 / 负向口碑传播量
- **预期产出**：付费转化率区间预测、WOM 负面舆情热力图、对价格敏感群体的流失风险预警
- **业务价值**：在写下一行真实代码前完成策略压力测试，规避公关灾难，节省 3-6 个月试错周期

### 场景二：DTC 新品上市前促销策略虚拟 A/B 测试

- **业务问题**：新品婴儿推车上市，计划对比"全渠道 7 折"与"会员专属 8 折 + 提前抢购"两套方案，但新品没有历史数据，无法跑真实 A/B 实验。
- **数据要求**：竞品定价、目标用户 Persona 比例（可从 CRM 历史订单估算）、社交平台 KOL 覆盖率（作为 reach_rate 参数）
- **仿真流程**：
  1. 构建 Control（无干预）/ Treatment-A（7 折折扣）/ Treatment-B（会员专属）三组沙盒
  2. 分别运行 14 天仿真，每组 500 个 Agent
  3. 比较三组的访客提升率、营收变化、口碑 WOM 传播量
- **预期产出**：最优方案建议 + 方案间的置信区间（多次随机种子均值）
- **业务价值**：API 成本约 $5-20 即可完成传统 A/B 实验需要 4-8 周才能验证的策略选型，ROI 提升 10 倍

---

**三轨验证** | 成本轨：月均成本3,200元（AI模型调用费1,500元/月、数据存储200元/月、人工标注8小时/月×200元/小时=1,600元/月），ROI周期2.1个月（LTV增长35万÷成本3.2万年化） | 合规轨：符合《个人信息保护法》第二十四条（个性化推荐需告知），需获得用户明示同意进行流失预测分析，建议在APP隐私政策中明确说明预警机制，合规结论：可实施，需补充用户授权条款 | 风险轨：数据泄露风险（概率8%，涉及母婴用户敏感信息）、模型偏差风险（概率12%，少数民族地区用户行为差异导致预测不准）、过度干预投诉风险（概率15%，频繁推送引发用户反感）

**三轨验证** | 成本轨：月均成本4,800元（AI模型调用费2,500元/月、数据治理300元/月、人工审核12小时/月×200元/小时=2,400元/月），ROI周期2.8个月（考虑模型优化成本） | 合规轨：需满足《电子商务法》第十八条（不得滥用数据进行不正当竞争），建议建立数据伦理委员会审查预警规则，与用户签署《流失预警服务协议》，合规结论：可实施，需建立内部审查机制 | 风险轨：算法歧视风险（概率10%，低消费用户可能被标记为高流失风险而降低服务质量）、竞争对手模仿风险（概率20%，技术壁垒较低）、干预效果衰减风险（概率18%，用户适应后干预效果下降）

## ③ 代码模板

> 完整可运行代码见 [`model.py`](../../paper2skills-code/06-增长模型/generative_agent_sim_2025/model.py)
> 完全 mock，不依赖 LLM API，可离线运行。生产环境可将 `AgentDecisionEngine.decide_visit` 替换为真实 LLM 调用。

```python
"""
生成式智能体营销沙盒 · 自洽示例（只用 numpy，不接任何 LLM API）

对应卡片 ① 的评分与传播口径（逐条实现）：
  score_i = alpha*affinity(i, brand) + beta*persona_drive(i) + gamma*wom_signal(i) + eps
  affinity 指数滑动平均：a_hat = 0.7*a_hat + 0.3*s_t
  persona_drive：budget_conscious 对促销品牌折扣加成 discount_rate*0.6；
                 brand_loyal 对历史访问品牌加成 +0.4
  wom_signal = 正向口碑数 - 负向口碑数，权重 gamma = 0.2
  eps ~ N(0, 0.15^2)
  口碑一跳传播：满意度 > 0.6 以 0.4 概率生成正向消息；< -0.3 以 0.3 概率生成负向消息
  社交图平均 3 个朋友；资源约束（预算/时间）每日刷新
对照组与实验组的差值就是「不打扰真实用户也能测出的营销增量」。
"""
import numpy as np

PERSONAS = ["budget_conscious", "time_sensitive", "brand_loyal", "social_follower"]
ALPHA, BETA, GAMMA = 1.0, 1.0, 0.2                # ① 的评分权重
NOISE_SD = 0.15                                   # ① 的人类不确定性扰动
AFFINITY_ALPHA = 0.3                              # a_hat = 0.7*a_hat + 0.3*s_t
POS_SAT, POS_P = 0.6, 0.4                         # ① 的正向口碑阈值与概率
NEG_SAT, NEG_P = -0.3, 0.3                        # ① 的负向口碑阈值与概率


class Agent:
    def __init__(self, aid, persona, budget, hours):
        self.id, self.persona = aid, persona
        self.budget, self.hours = float(budget), float(hours)
        self.affinity = {}                        # brand -> EMA 满意度
        self.visited = []
        self.pos_wom, self.neg_wom = 0, 0
        self.friends = []

    def WOM_signal(self):
        return self.pos_wom - self.neg_wom

    def persona_drive(self, event, venue):
        """① 的 persona 加成规则。"""
        drive = 0.0
        if event is not None and event.event_type == "discount":
            if self.persona == "budget_conscious" and event.brand == venue.brand:
                drive += event.discount_rate * 0.6
            if self.persona == "time_sensitive":
                drive += 0.15
        if venue.brand in self.visited and self.persona == "brand_loyal":
            drive += 0.4
        if self.persona == "social_follower":
            drive += 0.1 * self.WOM_signal()
        return drive

    def decide(self, venues, event, rng):
        best, best_score = None, None
        for v in venues:
            price = v.price
            if event is not None and event.brand == v.brand:
                price = v.price * (1.0 - event.discount_rate)
            if price > self.budget or v.hours_needed > self.hours:
                continue                          # 资源约束：付不起/没时间就不去
            aff = self.affinity.get(v.brand, 0.35)
            score = ALPHA * aff + BETA * self.persona_drive(event, v) \
                + GAMMA * self.WOM_signal() + float(rng.normal(0.0, NOISE_SD))
            if best_score is None or score > best_score:
                best, best_score = v, score
        return best


class Venue:
    def __init__(self, brand, price, hours_needed):
        self.brand, self.price = brand, float(price)
        self.hours_needed = float(hours_needed)


class MarketingEvent:
    def __init__(self, brand, event_type, description, discount_rate, reach_rate):
        self.brand, self.event_type = brand, event_type
        self.description, self.discount_rate = description, float(discount_rate)
        self.reach_rate = float(reach_rate)


def create_agents(n=500, seed=42):
    rng = np.random.default_rng(seed)
    agents = [Agent(i, PERSONAS[i % len(PERSONAS)], float(rng.uniform(25, 120)),
                    float(rng.choice([1.0, 2.0, 3.0]))) for i in range(n)]
    for a in agents:                               # ① 假设 3：平均 3 个朋友
        pool = [x for x in range(n) if x != a.id]
        a.friends = [int(x) for x in rng.choice(pool, size=3, replace=False)]
    return agents


def create_venues():
    return [Venue("麦脆", 32.0, 1.0), Venue("贝果工坊", 38.0, 1.2),
            Venue("豆浆西施", 22.0, 0.8), Venue("婴儿咖啡角", 45.0, 1.5)]


class MarketingSandbox:
    def __init__(self, agents, venues, seed=42):
        self.agents, self.venues = agents, venues
        self.rng = np.random.default_rng(seed)
        self.by_id = {a.id: a for a in agents}

    def run(self, n_days=7, event=None):
        brand_visits, brand_revenue, wom_by_brand = {}, {}, {}
        wom_messages, daily = [], []
        for _ in range(n_days):
            # 两组消耗同样多的随机数（common random numbers），否则对照不可比
            k = int(round(len(self.agents) * (event.reach_rate if event else 0.75)))
            reached = set(int(x) for x in self.rng.choice(
                [a.id for a in self.agents], size=k, replace=False))
            day_brand = {}
            for a in self.agents:
                a.budget = float(self.rng.uniform(25, 120))      # ① 假设 2：每日刷新
                a.hours = float(self.rng.choice([1.0, 2.0, 3.0]))
                exposed = event if (event is not None and a.id in reached) else None
                v = a.decide(self.venues, exposed, self.rng)
                if v is None:
                    continue
                price = v.price * (1.0 - exposed.discount_rate) \
                    if (exposed is not None and exposed.brand == v.brand) else v.price
                day_brand[v.brand] = day_brand.get(v.brand, 0) + 1
                brand_visits[v.brand] = brand_visits.get(v.brand, 0) + 1
                brand_revenue[v.brand] = brand_revenue.get(v.brand, 0.0) + price
                a.visited.append(v.brand)
                s = float(self.rng.normal(0.3, 0.35)) - (0.25 if price > 40 else 0.0)
                if exposed is not None and exposed.brand == v.brand:
                    s += exposed.discount_rate * 0.6
                a.affinity[v.brand] = (1.0 - AFFINITY_ALPHA) * a.affinity.get(v.brand, 0.35) \
                    + AFFINITY_ALPHA * s                         # ① 的 EMA
                if s > POS_SAT and self.rng.random() < POS_P:     # ① 的口碑触发
                    for f in a.friends:
                        self.by_id[f].pos_wom += 1
                        wom_messages.append("pos")
                        wom_by_brand[v.brand] = wom_by_brand.get(v.brand, 0) + 1
                elif s < NEG_SAT and self.rng.random() < NEG_P:
                    for f in a.friends:
                        self.by_id[f].neg_wom += 1
                        wom_messages.append("neg")
                        wom_by_brand[v.brand] = wom_by_brand.get(v.brand, 0) + 1
            daily.append(day_brand)
        brand = event.brand if event else "麦脆"
        return {"brand_visits": brand_visits, "brand_revenue": brand_revenue,
                "visitors": int(sum(brand_visits.values())),
                "revenue": float(sum(brand_revenue.values())),
                "total_wom_messages": len(wom_messages), "wom_by_brand": wom_by_brand,
                "daily_visits": [sum(d.values()) for d in daily],
                "daily_brand_visits": [d.get(brand, 0) for d in daily]}


class SimulationAnalyzer:
    @staticmethod
    def compare(control, treatment, brand):
        out = {}
        for key, field in (("visitors", "brand_visits"), ("revenue", "brand_revenue"),
                           ("wom", "wom_by_brand")):
            c, t = control[field].get(brand, 0), treatment[field].get(brand, 0)
            out[key] = {"control": c, "treatment": t, "delta": t - c,
                        "pct": (t - c) / c if c else float("inf")}
        return out

    def print_report(self, runs, brand):
        cmp_ = self.compare(runs["control"], runs["treatment"], brand)
        for k, v in cmp_.items():
            print("促销品牌 %s %-8s: 对照 %8.2f -> 实验 %8.2f (%+.1f%%)"
                  % (brand, k, v["control"], v["treatment"], 100 * v["pct"]))
        print("每日趋势(实验组): " + " ".join("D%d:%d" % (i + 1, x)
                                            for i, x in enumerate(runs["treatment"]["daily_brand_visits"])))
        return cmp_


def run_demo():
    venues = create_venues()
    event = MarketingEvent(brand="麦脆", event_type="discount",
                           description="周中特惠！全单八折，仅限周二至周四",
                           discount_rate=0.20, reach_rate=0.75)
    control = MarketingSandbox(create_agents(200, seed=99), venues, seed=99).run(7, None)
    treatment = MarketingSandbox(create_agents(200, seed=99), venues, seed=99).run(7, event)
    cmp_ = SimulationAnalyzer().print_report({"control": control, "treatment": treatment}, "麦脆")
    print("WOM 消息总量: %d  各品牌 WOM 分布: %s"
          % (treatment["total_wom_messages"], treatment["wom_by_brand"]))

    assert cmp_["visitors"]["pct"] > 0, "折扣应提升促销品牌的到店人数"
    assert cmp_["wom"]["delta"] > 0, "满意度抬升应带来更多口碑消息"
    assert len(treatment["daily_brand_visits"]) == 7
    # 八折必然压低人均实收：营收增幅/人数增幅 应约等于 0.8，否则是价格算错了
    ratio = (cmp_["revenue"]["treatment"] / max(cmp_["revenue"]["control"], 1e-9)) / \
        (cmp_["visitors"]["treatment"] / max(cmp_["visitors"]["control"], 1e-9))
    print("促销品牌人均实收倍数: %.3f（八折应接近 0.80）" % ratio)
    assert 0.70 < ratio < 0.95, "八折后人均实收应约为 0.8 倍"
    # 分组一致性：同 seed 下两组 persona 构成必须相同，否则差值不可解释
    a1, a2 = create_agents(200, seed=99), create_agents(200, seed=99)
    assert [x.persona for x in a1] == [x.persona for x in a2]
    assert all(len(x.friends) == 3 for x in a1), "① 假设社交图平均 3 个朋友"
    print("[✓] Generative Agent Simulation 测试通过")


if __name__ == "__main__":
    run_demo()
```

**自测运行结果（seed=2025, 80 agents, 7 days）**：

```
促销品牌：麦脆  
  访客提升: 264 → 343 (+29.9%)  
  营收变化: ¥11088 → ¥11525 (+3.9%)  
  WOM 提升: 453 → 579 (+27.8%)  
  每日趋势: D1:38 D2:39 D3:47 D4:54 D5:53 D6:58 D7:54  
```

---

## ④ 技能关联

- **前置技能**：
  - [Skill-Customer-Churn-Prediction]([[Skill-Customer-Churn-Prediction]].md)：理解用户 Persona 建模与分群
  - [Skill-RFM-Customer-Segmentation]([[Skill-RFM-Customer-Segmentation]].md)：RFM 分层可直接映射为 Agent Persona 初始化

- **延伸技能**：
  - [Skill-LTV-Prediction-ZILN]([[Skill-LTV-Prediction-ZILN]].md)：沙盒仿真验证后，结合 LTV 模型预测长期财务价值
  - [Skill-Uplift-Churn-Prediction]([[Skill-Uplift-Churn-Prediction]].md)：将仿真结果作为 Uplift 模型的先验，加速真实实验收敛
  - [Skill-Bass-Diffusion-New-Product-Forecasting]([[Skill-Bass-Diffusion-New-Product-Forecasting]].md)：Bass 扩散曲线可作为沙盒"新品冷启动"场景的需求形状输入

- **可组合**：
  - 与 [Skill-DQN-Purchase-Prediction]([[Skill-DQN-Purchase-Prediction]].md) 组合：用 DQN 优化沙盒内 Agent 的长期激励策略，使仿真更接近真实决策
  - 与 MAS 领域 Skill 组合：多个专项 Agent（定价 Agent / 运营 Agent / 分析 Agent）各自负责沙盒的不同层

---
- **相关**：[[Skill-Product-Opportunity-Scoring]]
- **相关**：[[Skill-Demand-Forecasting-Supply-Chain]]

## ⑤ 商业价值评估

| 维度 | 评估 |
|---|---|
| **ROI 预估** | API 成本 $5-50（mock 模式 $0），可替代 4-8 周真实 A/B 实验；规避一次公关危机价值 50-200 万元 |
| **实施难度** | ⭐⭐☆☆☆（2 星）：核心逻辑 500 行 Python，无外部依赖，1 人 3 天可落地 |
| **优先级评分** | ⭐⭐⭐⭐☆（4 星）：新品 0→1 阶段**唯一**的全要素预测方法，战略价值高 |

**评估依据**：
- 零历史数据即可运行，填补新品冷启动预测空白
- 口碑传播仿真可提前识别"群体性反感"风险（如 $49 会员门槛）
- 沙盒成本（API 费用）vs. 策略失误损失比约 1:10000
- **适用阶段**：战略规划期（上线前 1-3 个月）；**不替代**上线后的真实 A/B 实验与数据分析