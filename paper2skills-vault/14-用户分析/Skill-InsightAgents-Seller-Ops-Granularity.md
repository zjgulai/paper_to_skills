---
title: Insight Agents Seller Ops — 卖家洞察的胜负手：按粒度分解查询而非一口吞
doc_type: knowledge
module: 14-用户分析
topic: insightagents-seller-ops-granularity
status: stable
created: 2026-12-08
updated: 2026-12-08
owner: self
source: arXiv:2601.20048
roadmap_phase: phase4
expert_seats:
  - AGT-021
---

# Skill Card: Insight Agents — 90% 准确率的秘密不是更强的模型而是把问题拆对

> **论文**：Insight Agents: Agentic Workflows for Seller Insights in E-Commerce Marketplaces (2026, SIGIR)
> **arXiv**：2601.20048 | **画布机制**: `C-031 商品资料管理` | **席位**: `AGT-021`
> **反直觉来源**：卖家问运营问题（「我的 listing 为什么转化掉了」）时，直接丢给 LLM 端到端回答的准确率远低于 **plan-and-execute 的 agentic 工作流**——核心机制是**按粒度分解查询**：先把模糊问题拆成可数据验证的子查询（流量层/转化层/评价层），逐层取数验证再合成结论。90% 准确率来自分解结构而非模型强度。
> **业务桥**：Amazon 业务经营席（AGT-021 北辰）的卖家运营诊断升级——运营问答的正确姿势是建诊断树而非问大而全的问题。

---

## ① 算法原理

### 核心思想

卖家洞察查询天然模糊多义（「卖得不好」可以是流量问题/转化问题/价格问题/评价问题）。端到端 LLM 被迫一次猜对所有维度，错误复合。plan-and-execute 工作流：planner 把问题按业务粒度分解为子查询 DAG，executor 逐节点取数验证，synthesizer 合成归因结论——**分解把猜测变成验证**。

### 关键机制

- **粒度分解**：模糊问题→可数据验证的子查询（流量/转化/评价/价格分层）。
- **plan-and-execute**：规划与执行分离，每步结果可审计。
- **合成归因**：子结论汇聚成根因排序而非单点猜测。

### 关键数字

90% 准确率（SIGIR 发表）；agentic 工作流显著优于端到端基线。

---

## ② 母婴出海应用案例

**AGT-021 北辰的运营诊断树纪律**：母婴卖家日常三问——「为什么掉单」「为什么广告烧不动」「为什么差评突增」——全是模糊查询。操作规约：第一，**诊断树标准化**——固化三层分解骨架：掉单→流量层（曝光/点击变化）→转化层（价格/评价/图文/库存）→竞争层（竞品动作/类目大盘），每层有明确的数据验证指标，**先分层定位再深挖根因，禁止跳层下结论**；第二，**子查询数据化**——每个子查询必须对应可拉取的数据源（后台报表/API/评论抓取），没有数据验证路径的假设降级为「待验证」而非「结论」；第三，**归因排序输出**——诊断结论以概率排序的多根因形式输出（主因/次因/排除项），附各因的证据链，单一归因结论必须解释其他层为何被排除；第四，**诊断案例库沉淀**——每次诊断的树路径+验证数据+最终根因归档，同类问题复发时先查案例库再重新分解——组织诊断能力因此复利。

---

## ③ 代码模板

```python
"""运营诊断树：三层分解骨架、数据验证门禁、多根因排序、案例库"""

DIAGNOSIS_TREE = {
    "掉单": {"流量层": ["曝光变化", "点击率变化"],
             "转化层": ["价格竞争力", "评价分变化", "图文一致性", "库存状态"],
             "竞争层": ["竞品动作", "类目大盘趋势"]},
}

def decompose_query(problem: str) -> dict:
    """模糊问题→粒度化子查询"""
    layers = DIAGNOSIS_TREE.get(problem, {})
    subqueries = {layer: items for layer, items in layers.items()}
    return {"layers": list(layers), "subqueries": subqueries,
            "rule": "先分层定位再深挖——禁止跳层下结论"}

def evidence_gate(hypothesis: dict) -> dict:
    """无数据验证路径的假设降级"""
    if not hypothesis.get("data_source"):
        return {"status": "待验证", "rule": "没有数据验证路径≠结论"}
    return {"status": "可验证", "source": hypothesis["data_source"]}

def attribution_ranking(causes: list) -> dict:
    """多根因概率排序，单一归因须解释排除项"""
    ranked = sorted(causes, key=lambda c: -c["evidence_strength"])
    return {"primary": ranked[0]["cause"], "secondary": [c["cause"] for c in ranked[1:]],
            "rule": "单一归因结论必须解释其他层为何被排除"}

# 场景 1：分解
d = decompose_query("掉单")
assert d["layers"] == ["流量层", "转化层", "竞争层"] and len(d["subqueries"]["转化层"]) == 4

# 场景 2：数据门禁
e = evidence_gate({"claim": "价格偏高", "data_source": "定价报表"})
assert e["status"] == "可验证"
assert evidence_gate({"claim": "感觉大盘不好"})["status"] == "待验证"

# 场景 3：归因排序
r = attribution_ranking([{"cause": "曝光下降", "evidence_strength": 0.8}, {"cause": "差评突增", "evidence_strength": 0.6}])
assert r["primary"] == "曝光下降" and r["secondary"] == ["差评突增"]
print(f"[✓] 诊断树：三层分解、数据门禁、归因排序（主因 {r['primary']}）")
```


---

## ④ 技能关联

- 同席证据治理配对：[Skill-EviBench-Missing-Conflicting-Evidence](../22-数据采集工程/Skill-EviBench-Missing-Conflicting-Evidence.md)——图文一致性是转化层子查询的验证项
- 分层测量同族：[Skill-HierarchicalGTV-Container-Item-Measurement](../13-广告分析/Skill-HierarchicalGTV-Container-Item-Measurement.md)——粒度错配在测量侧的镜像
- VOC 数据上游：[Skill-FraudBench-Refund-Evidence-Fake-Detection](../18-物流履约/Skill-FraudBench-Refund-Evidence-Fake-Detection.md)——评价层验证依赖真实证据

---

## ⑤ 商业价值评估

| 维度 | 评估 |
|---|---|
| 落地难度 | 低——诊断树是分析框架而非系统工程 |
| 效果杠杆 | 高——90% 准确率背书；案例库复利降诊断成本 |
| 风险点 | 数据拉取的工程配套（子查询需数据源就绪） |
| 母婴适配 | 多变量运营类目，分解结构收益最大 |
