---
title: QPP Distribution Shape — 查询性能预测：检索器分布形状即质量信号，无标注预判搜索好坏
doc_type: knowledge
module: 25-搜索流量工程
topic: qpp-distributionshape-retrieval-quality
status: stable
created: 2026-12-08
updated: 2026-12-08
owner: self
source: arXiv:2609.11646
roadmap_phase: phase4
expert_seats:
  - AGT-022
---

# Skill Card: 分布形状 QPP——检索器早就知道答案好坏：top-k 分数分布形状预测查询质量，无需人工标注

> **论文**：Your Retriever Already Knows: Distribution-Shape QPP for RAG Retrieval Sufficiency (2025)
> **arXiv**：2609.11646 | **画布机制**: `C-005 搜索流量分发` | **席位**: `AGT-022`
> **反直觉来源**：查询性能预测（QPP）的经典三锚——NQC（top-k 标准差读查询漂移）、WIG（top-k 均值对比语料基线）、SMV（幅度+离散度组合）——都是无监督信号。论文在 1,510 查询上验证：分布形状特征+LLM 判断的 hybrid 达到 AUROC 0.911（Hit@5）、对抗检测 0.954；跨域泛化（LODO）13 特征精简集恢复 0.719 超过文献池。**检索质量可以在没有人工标注的情况下实时预测**——分数分布的形状泄露检索器「自己都不确定」的信号。
> **业务桥**：搜索席（AGT-022 觅位）质量测量腿——搜索三角闭环的测量核心：哪些查询在裸奔（质量差但无人知晓）第一次可实时回答。

---

## ① 算法原理

### 核心思想

检索结果的分数分布形状是质量的自证信号：高分集中=查询清晰，分数平坦=检索器困惑。无需标注即可预测哪些查询失败——失败的查询才是优化预算该去的地方。

### 关键机制

- **三经典锚**：NQC 漂移/WIG 基线对比/SMV 幅度离散组合。
- **hybrid 增强**：分布特征+LLM 判断 AUROC 0.911。
- **跨域精简**：13 特征 S1-Lean 跨域 0.719——方法可迁移。

### 关键数字

AUROC 0.911（Hit@5）、对抗检测 0.954、1,510 查询、LODO 0.706→0.719。

---

## ② 母婴出海应用案例

**AGT-022 觅位的搜索质量预警三闸**：母婴搜索质量事故静默——用户搜不到就走，没有投诉没有工单，只有流失。第一闸，**无标注质量实时监控**——对所有在线查询计算分布形状信号，低分查询实时入「裸奔清单」：母婴症状长尾查询（「宝宝湿疹用什么」）是高分歧区——不需要人工标注就能知道哪些查询正在流失用户；第二闸，**裸奔查询分层处置**——裸奔清单按流量分层：高流量低质量=P0 救火（商品供给缺口/类目错配）、低流量低质量=长尾观察——把优化预算从「已经很好的头部」转移到「正在失血的中腰部」；第三闸，**跨域迁移冷启动**——新市场/新类目上线时标注稀缺：QPP 无监督信号在零标注环境即可工作，跨域精简特征集（S1-Lean 思路）优先于复杂模型——新市场搜索质量治理的第一天就该有裸奔监控而非等标注攒够。

---

## ③ 代码模板

```python
"""QPP 质量预警：实时监控、分层处置、冷启动迁移"""

def distribution_signal(topk_scores: list) -> dict:
    """分布形状=质量自证"""
    if not topk_scores:
        return {"quality": "unknown"}
    spread = max(topk_scores) - min(topk_scores)
    mean = sum(topk_scores) / len(topk_scores)
    flat = spread < 0.1 and mean < 0.5
    return {"quality": "low" if flat else "ok", "spread": round(spread, 3),
            "rule": "分数平坦=检索器困惑——无需标注即知哪些查询在流失用户"}

def triage(qpp_score: float, traffic: int) -> str:
    """裸奔清单分层"""
    if qpp_score < 0.4 and traffic > 1000:
        return "P0 救火：高流量低质量"
    if qpp_score < 0.4:
        return "长尾观察"
    return "健康"

def coldstart_qpp(annotated: bool) -> dict:
    """新市场零标注可用"""
    if not annotated:
        return {"method": "无监督分布形状信号",
                "rule": "新市场第一天就该有裸奔监控而非等标注攒够"}
    return {"method": "hybrid 增强"}

# 场景 1：分布信号
s = distribution_signal([0.42, 0.41, 0.40, 0.39])
assert s["quality"] == "low"
assert distribution_signal([0.95, 0.60, 0.40, 0.20])["quality"] == "ok"

# 场景 2：分层处置
assert triage(0.3, 5000) == "P0 救火：高流量低质量"
assert triage(0.3, 50) == "长尾观察"

# 场景 3：冷启动
assert coldstart_qpp(False)["method"] == "无监督分布形状信号"
print(f"[✓] QPP 三闸：平坦分布识别裸奔、P0 分层、零标注冷启动")
```


---

## ④ 技能关联

- 深度决策联动：[Skill-RerankingDepth-Optimal-Efficiency](Skill-RerankingDepth-Optimal-Efficiency.md)——QPP 低分查询正是需要加深重排的对象
- 相关性裁决联动：[Skill-RelevanceAdjudicate-Verifier-MultiAgent](Skill-RelevanceAdjudicate-Verifier-MultiAgent.md)——QPP 定位裸奔、裁决修复质量，测量-执行闭环
- 实验治理联动：[Skill-ExperimentIncentive-Alignment-AB](../02-A_B实验/Skill-ExperimentIncentive-Alignment-AB.md)——裸奔修复的效果需要实验验证

---

## ⑤ 商业价值评估

| 维度 | 评估 |
|---|---|
| 落地难度 | 低中——分布信号纯计算无标注依赖，当天可上线 |
| 效果杠杆 | 高——静默流失第一次变得可见可治理 |
| 风险点 | 分布信号在弱检索器上校准漂移，需定期校验 |
| 母婴适配 | 症状长尾查询密集，裸奔区流量占比高，治理收益大 |
