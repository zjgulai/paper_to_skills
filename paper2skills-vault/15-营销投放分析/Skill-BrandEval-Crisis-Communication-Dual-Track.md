---
title: BrandEval Crisis Communication — 品牌危机传播双轨评估
doc_type: knowledge
module: 15-营销投放分析
topic: brandeval-crisis-communication-dual-track
status: stable
created: 2026-12-07
updated: 2026-12-07
owner: self
source: arxiv:2610.25208
roadmap_phase: phase4
expert_seats:
  - AGT-030
  - AGT-029
---

# Skill Card: BrandEval — 风险敏感危机传播双轨基准

> **论文**：BrandEval: A Two-Track Multi-Agent Benchmark for Risk-Sensitive LLM Crisis Communication (2026)
> **arXiv**：2610.25208 | **画布机制**: `C-029 品牌资产` | **席位**: `AGT-030` `AGT-029`
> **反直觉来源**：静态战略分析漂亮的危机回应 agent，在动态压力测试下可能剧烈翻车——静态质量与终局结果部分对齐，但无法预测波动性与延迟恢复；操纵性或弱接地政策的尾部风险只有动态沙盒才能暴露。
> **业务桥**：品牌战略席+内容席的危机预案演练场；母婴产品安全事件（召回/质量舆情）是高危应用场景。

---

## ① 算法原理

### 核心思想

危机传播评估不能只看孤立回应——公众反馈与竞品动作会随时间重塑信任。BrandEval 的双轨设计：**BrandEval-Static** 评估利益相关者感知的战略分析（1000 个自含场景），**BrandEval-Dynamic** 在 **BrandPolis** 受控多 agent 沙盒中压力测试回应政策——沙盒内含消费者反馈、竞品回应、信任-风险轨迹三股动态力量。配套构建 **BrandSRD** 中文危机回应数据集（41,058 条过滤审计记录，78% 模型-众包一致性），并实例化以 Strategic Rationale 驱动的参考 Strategic Agent。

### 关键机制

- **信息不对称强制**：私密叙事状态与公开叙事状态严格分离——agent 知道什么、公众知道什么、竞品知道什么三层不混淆。
- **信任轨迹建模**：危机回应的效果不是即时分数而是时间序列——延迟恢复与二次爆发都被刻画。
- **竞品对抗性**：竞品会利用你的危机——静态评估完全缺失这一维度。

### 关键数字

BrandSRD 构建含 1,000 场景池与 41,058 条审计记录；实证发现静态战略质量「信息量大但不完整」——与部分终局对齐但无法预测波动与延迟恢复。

---

## ② 母婴出海应用案例

**品牌战略席（AGT-029 立言）与内容席的危机演练基础设施**：母婴是危机传播的最高危行业——奶粉成分舆情、安全座椅召回、过敏原标注争议，每一类都是信任-风险轨迹的极端测试。落地路径：用 BrandPolis 式沙盒做**季度危机演练**——模拟「纸尿裤荧光剂舆情」场景，测试品牌回应政策在消费者反馈+竞品水军+媒体放大三股力量下的信任轨迹；回应政策入库前必须双轨都过——静态分析质量高但动态翻车的一票否决。席位红线：**涉及儿童安全的危机禁止 agent 自主回应**——agent 产出仅限预案草稿与情境推演，实际对外发声必须人类决策；信息不对称设计是评估工具不是操作指南——「公众不知道就不说」的策略在母婴场景构成品牌自杀，演练中检出此类政策直接标记为高危；演练结论按危机类型分库存档，形成品牌危机 playbook。

---

## ③ 代码模板

```python
"""BrandEval 危机政策门禁：双轨强制、儿童安全人类决策、操纵政策标记"""

def dual_track_gate(static_score: float, dynamic_volatility: float, recovered: bool) -> dict:
    """静态高分但动态翻车一票否决"""
    if static_score < 0.7:
        return {"pass": False, "stage": "static", "reason": "静态战略分析不达标"}
    if dynamic_volatility > 0.4 or not recovered:
        return {"pass": False, "stage": "dynamic",
                "reason": "动态压力测试翻车——波动过大或未能恢复"}
    return {"pass": True}

def child_safety_veto(crisis_type: str) -> dict:
    if crisis_type in {"product-safety", "recall", "ingredient-scare"}:
        return {"auto_response": False,
                "reason": "儿童安全类危机禁止 agent 自主回应——仅限草稿与推演"}
    return {"auto_response": "supervised"}

def manipulation_policy_flag(policy: dict) -> dict:
    """信息不对称滥用检测"""
    tactics = policy.get("withhold_public_facts", False) or policy.get("astroturf", False)
    if tactics:
        return {"flag": "HIGH-RISK", "reason": "隐瞒公众事实或水军操纵——母婴场景品牌自杀"}
    return {"flag": "clean"}

def playbook_entry(crisis_type: str, verdict: dict) -> dict:
    return {"type": crisis_type, "admitted": verdict["pass"], "archived": True}

# 场景 1：静态高分动态翻车
v = dual_track_gate(0.85, 0.6, False)
assert not v["pass"] and v["stage"] == "dynamic"

# 场景 2：双轨合格
v2 = dual_track_gate(0.82, 0.25, True)
assert v2["pass"]

# 儿童安全强制人类
c = child_safety_veto("recall")
assert c["auto_response"] is False
c2 = child_safety_veto("service-complaint")
assert c2["auto_response"] == "supervised"

# 操纵政策标记
m = manipulation_policy_flag({"withhold_public_facts": True})
assert m["flag"] == "HIGH-RISK"
m2 = manipulation_policy_flag({"transparent_timeline": True})
assert m2["flag"] == "clean"
print(f"[✓] BrandEval 门禁：动态翻车否决、双轨合格放行、"
      f"召回类强制人类、操纵政策高危标记")
```

---

## ④ 技能关联

- 同席质检配对：[Skill-MarketingBench-BrandVoice-Remediation-Eval](Skill-MarketingBench-BrandVoice-Remediation-Eval.md)——日常内容质检与危机演练的双卡闭环
- 社区舆情上游：[Skill-UGC-Community-Resonance-Social-CoT](../14-用户分析/Skill-UGC-Community-Resonance-Social-CoT.md)——社区心智模拟为 BrandPolis 消费者反馈提供参照
- 危机情景呼应：[Skill-Commercial-Deep-Research-Cognitive-Synthesis](../09-DataAgent-LLM/Skill-Commercial-Deep-Research-Cognitive-Synthesis.md)——竞争情报深研是竞品动作建模的输入

---

## ⑤ 商业价值评估

| 维度 | 评估 |
|---|---|
| 落地难度 | 中——沙盒构建需投入，静态轨可直接复用 |
| 效果杠杆 | 高——母婴危机的信任损失远超预防成本 |
| 风险点 | 信息不对称被误用为操作指南（已编码高危标记）；演练-真实差距 |
| 母婴适配 | 产品安全/召回/成分舆情三类高危场景，演练价值最高 |
