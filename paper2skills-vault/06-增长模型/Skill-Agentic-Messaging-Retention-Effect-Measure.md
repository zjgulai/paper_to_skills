---
title: Agentic Messaging Retention Effect Measure — 代理化消息的留存效应测量与伤害指标门禁
doc_type: knowledge
module: 06-增长模型
topic: agentic-messaging-retention-effect-measure
status: stable
created: 2026-12-08
updated: 2026-12-08
owner: self
source: arxiv:2512.17462
roadmap_phase: phase4
expert_seats:
  - AGT-034
---

# Skill Card: 代理化消息个性化的留存效应测量——退订率是把守生成侧的闸门

> **论文**：Behavioural Effects of Agentic Messaging: A Case Study on a Financial Service Application (2025)
> **arXiv**：2512.17462 | **画布机制**: `C-038 经营实验与效果评估` | **席位**: `AGT-034`
> **反直觉来源**：个性化消息的通行验收指标是点击率/转化率等「 engagement 正向指标」，但这篇金融 App 全国报税季实测最有价值的发现藏在负向指标里——agent 主导的消息比规则式消息退订事件少 21%（±0.01，控制曝光后）。个性化真正的复利不是多卖出去什么，而是少骚扰多少人；而 DiD 框架揭示：不控制暴露偏差的「效果」大部分是把用户差异误记为消息差异。
> **业务桥**：CRM 留存与复购席（AGT-034 续缘）触达系统的效应验收框架；母婴用户对骚扰容忍度极低（新手妈妈退订成本是一去不回），负向指标门禁比正向激励更优先。

---

## ① 算法原理

### 核心思想

aampe 在金融服务 App 的客户沟通系统上评估代理化个性化的行为与留存效应：每个用户由持续更新的 agent 服务，agent 用贝叶斯 Thompson 采样根据该用户个人互动历史更新「某条消息对下游行为影响」的信念；增量效应估计用 Difference-in-Differences 框架，把消息效果与「本来就是高活跃用户」的选择偏差分离。评估窗口是 2025 年全国报税季——一个天然的高压触达场景。

### 关键机制

- **贝叶斯 Thompson 采样个体化**：每个用户的 agent 独立更新信念，消息选择是后验采样而非全局最优——探索-利用平衡在个体粒度实现。
- **DiD 增量估计**：控制曝光后比较 agent 主导与 BAU 规则式消息的因果效应，分离选择偏差。
- **负向指标优先**：退订事件是留存系统的伤害指标——21% 的退订减少在长期复利上超过短期点击增益。
- **行为窗口对齐业务节奏**：提前申报行为在报税截止前数周上升——消息策略效应与业务日历对齐测量才有意义。

### 关键数字

agent 主导消息退订事件比 BAU 少 21%（±0.01，控制曝光）；全国报税季实测窗口；90% 置信区间报告。

---

## ② 母婴出海应用案例

**CRM 留存与复购席（AGT-034 续缘）的触达效应验收门**：母婴场景的伤害敏感度远高于金融——孕期/新手妈妈处于信息过载状态，一条不合时宜的促销推送就是永久退订。落地框架三条：第一，**所有触达策略验收必须报告伤害指标分账**——退订率、屏蔽率、投诉率与点击率同屏展示，只看正向指标的报告退回；第二，DiD 或等价因果框架是效应声明的最低标准——「发了消息的用户转化高」不证明任何事，高活跃用户本来就转化高且更耐受消息；第三，业务节奏对齐测量——母婴的「报税季」是孕期周数轴：孕晚期的囤货窗口、6 月龄辅食转换窗口、奶粉段位转换窗口，效应测量按窗口分账，跨窗口混测的结论无效。红线：任何生成侧优化（含 CRMAgent 模板）上线前必须在小规模流量上证明**伤害指标不劣于 BAU**，正向增益可以小，伤害指标恶化一票否决。

---

## ③ 代码模板

```python
"""留存效应测量门：伤害指标强制分账、DiD 因果最低标准、业务窗口对齐、伤害恶化一票否决"""

HARM_METRICS = ["unsubscribe_rate", "block_rate", "complaint_rate"]
DID_UNSUB_REDUCTION = 0.21  # 论文实测 agent vs BAU 退订 -21%

def effect_report_gate(report: dict) -> dict:
    """效应报告验收：伤害指标+因果框架+窗口分账三件套"""
    missing = [m for m in HARM_METRICS if m not in report]
    if missing:
        return {"accept": False, "reason": f"只看正向指标的报告退回，缺: {missing}"}
    if report.get("causal_method") not in ("did", "rct", "negative_control"):
        return {"accept": False, "reason": "无因果框架的效果声明不成立（高活跃用户偏差）"}
    if not report.get("window_aligned"):
        return {"accept": False, "reason": "未按业务窗口对齐分账（孕周/月龄轴）"}
    return {"accept": True}

def harm_veto(bau: dict, treatment: dict) -> dict:
    """伤害指标一票否决：正向增益不能抵消伤害恶化"""
    worsened = [m for m in HARM_METRICS
                if treatment.get(m, 0) > bau.get(m, 0) * 1.0]  # 任何恶化即否决
    if worsened:
        return {"launch": False, "vetoed_by": worsened,
                "note": "伤害指标恶化一票否决，正向增益不予考虑"}
    return {"launch": True, "harm_parity": True}

def engagement_only_trap(report: dict) -> dict:
    """纯 engagement 报告的偏差警示"""
    return {"valid_inference": False,
            "reason": "发了消息的用户转化高≠消息有效：高活跃用户更易被触达且本就高转化",
            "required": "DiD 或随机对照"}

# 场景 1：缺伤害指标退回
r = effect_report_gate({"ctr": 0.05, "causal_method": "did", "window_aligned": True})
assert not r["accept"] and "unsubscribe_rate" in r["reason"]

# 场景 2：三件套齐备放行
r2 = effect_report_gate({"unsubscribe_rate": 0.008, "block_rate": 0.001, "complaint_rate": 0.0002,
                         "causal_method": "did", "window_aligned": True})
assert r2["accept"]

# 场景 3：伤害恶化一票否决（即使点击翻倍）
bau = {"unsubscribe_rate": 0.010, "block_rate": 0.002, "complaint_rate": 0.0003, "ctr": 0.04}
treat = {"unsubscribe_rate": 0.013, "block_rate": 0.002, "complaint_rate": 0.0003, "ctr": 0.09}
v = harm_veto(bau, treat)
assert not v["launch"] and "unsubscribe_rate" in v["vetoed_by"]

# 场景 4：退订降低放行（对齐论文 -21% 方向）
treat2 = {"unsubscribe_rate": 0.010 * (1 - DID_UNSUB_REDUCTION), "block_rate": 0.002, "complaint_rate": 0.0003}
v2 = harm_veto(bau, treat2)
assert v2["launch"] is True

# 场景 5：纯 engagement 报告无效声明
assert not engagement_only_trap({})["valid_inference"]
print(f"[✓] 留存效应门：伤害三件套验收、恶化一票否决、退订 -{DID_UNSUB_REDUCTION:.0%} 方向放行、engagement 陷阱警示")
```


---

## ④ 技能关联

- 同席生成配对：[Skill-CRMAgent-MultiAgent-Message-Template](Skill-CRMAgent-MultiAgent-Message-Template.md)——本卡是效应闸门、配对卡是生成产线，模板未经本门禁不得上线，AGT-034 双卡闭环
- 纵向 RCT 同席卡：[Skill-Agentic-CRM-Longitudinal-RCT-Curation](Skill-Agentic-CRM-Longitudinal-RCT-Curation.md)——11 个月纵向证据的策展框架互补
- 实验方法同族：[Skill-GeoExperiment-Structural-MMM-Calibration](../15-营销投放分析/Skill-GeoExperiment-Structural-MMM-Calibration.md)——因果增量测量的方法学互通

---

## ⑤ 商业价值评估

| 维度 | 评估 |
|---|---|
| 落地难度 | 低-中——DiD 框架成熟，关键在伤害指标埋点完整性 |
| 效果杠杆 | 高——退订 -21% 的复利效应在母婴长生命周期品类放大（LTV 跨度 3 年+） |
| 风险点 | engagement 伪装因果（已编码警示）；伤害指标埋点缺失使门禁空转 |
| 母婴适配 | 孕周/月龄轴提供天然业务窗口，骚扰敏感度论证该门禁优先级最高 |
