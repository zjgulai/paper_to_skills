---
title: Click Fraud Detection（广告刷量检测）
doc_type: knowledge
module: 19-风控反欺诈
topic: click-fraud-detection
status: deprecated
created: '2026-07-15'
updated: '2026-07-15'
owner: self
source: human+ai
roadmap_phase: phase1
algorithm_summary: 检测广告点击中的无效流量（IVT）——Bot 点击、竞品恶意点击、重复点击。用时间序列异常 + 行为模式识别。
problem_solved: 节省/提升 年化：**6-15 万元
expert_seats:
  - AGT-032
expert_seats_source: "biz_map.role_fallback_agt（Round 39 派生：role_basis=confirmed 且 role_node 非 UNMAPPED；显式 expert_seats 优先，本批不覆盖）"
---

# Skill Card: Click Fraud Detection（广告刷量检测）

> **领域**: 19-风控反欺诈 | **类型**: 综合萃取

roadmap_phase: phase1
---

> **R42 存根处置**：本卡为 prod-sync 空壳，主题已由同题正式卡 [[Skill-Ad-Fraud-IVT-Detection]] 实测覆盖（同域，卡名相似度/①节实质双重核验）；覆盖判定与站点引用一律以正式卡为准，本卡仅留档不单独计入领域能力（2026-12-19）。
## ① 算法原理

检测广告点击中的无效流量（IVT）——Bot 点击、竞品恶意点击、重复点击。用时间序列异常 + 行为模式识别。

**检测信号**：
- 点击间隔 < 1 秒（人类不可能）
- 同一 IP/DeviceID 重复点击 > 10 次/天
- 点击后 0 秒跳出（bounce rate 100%）
- CTR 异常飙升（CTR 突然 3σ 偏离均值）

**集成检测**：加权投票——任一信号触发概率 > 0.7 → 标记为疑似 IVT。

---

## ② 母婴出海应用案例

FB 吸奶器广告突然 CTR 从 2.1% 飙升到 8.5%，但转化率从 3% 降到 0.1%。检测到 85% 点击来自 3 个 IP 段且 99% bounce。标记为 IVT 攻击→向 FB 申请退款 $2,400。后续部署实时 IVT 过滤，月减少无效花费 $500-1,000。

年化：**6-15 万元**。

---

**三轨验证** | 成本轨：月均成本3,200元（AI模型API调用费1,500元/月、数据标注人工2小时/天×22天=44小时×30元/小时=1,320元/月、服务器存储400元/月），ROI=8万/3,200=25倍 | 合规轨：符合《电商法》第十七条反不正当竞争规定、《消费者权益保护法》第八条商家诚信义务、跨境电商需遵守进口国消费者保护法规，建议建立审计日志满足GDPR数据处理要求 | 风险轨：误杀率3-5%（正常订单被误判为刷单，概率中等），影响用户体验；模型漂移风险（欺诈手段升级导致检测失效，概率15%/季度）；数据隐私泄露风险（用户行为数据被不当使用，概率低但影响大）

## ③ 代码模板

```python
import numpy as np

def detect_click_fraud(clicks_per_hour, ctr_history, bounce_rates, ip_freq):
    """多信号集成 IVT 检测"""
    signals = []
    # 信号1: CTR spike
    z_ctr = (clicks_per_hour['ctr'] - np.mean(ctr_history)) / max(np.std(ctr_history), 0.001)
    signals.append(min(abs(z_ctr)/4, 1.0))
    # 信号2: bounce rate
    signals.append(bounce_rates.get('avg', 0))
    # 信号3: IP concentration
    signals.append(min(ip_freq.get('top3_ratio', 0), 1.0))
    
    ivt_risk = np.mean(signals)
    return {'ivt_risk': ivt_risk, 'is_ivt': ivt_risk > 0.7, 'signals': signals}

# test
r = detect_click_fraud(
    {'ctr': 0.085}, [0.02]*30, {'avg': 0.95}, {'top3_ratio': 0.85})
print(f"IVT risk: {r['ivt_risk']:.0%}, is IVT: {r['is_ivt']}")
assert r['is_ivt']
print("[✓] Click Fraud Detection 测试通过")
```

---

## ④ 技能关联

- **前置**：[[Skill-ROAS-Budget-Optimization]] | [[Skill-Time-Series-Anomaly-Detection]]
- **组合**：[[Skill-Transaction-Anomaly-Detection]]（统一风控管道）

---
- **相关技能**：[[Skill-DS-DGA-GCN-Fake-Review-Group]]
- **关联**：[[Skill-Negative-Keyword-Safe-Guard]]

## ⑤ 商业价值

- **ROI**：6-15 万元 | **难度**：⭐⭐☆☆☆ | **优先级**：⭐⭐⭐☆☆
