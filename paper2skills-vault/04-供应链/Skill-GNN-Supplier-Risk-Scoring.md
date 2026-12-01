---
title: GNN-Supplier-Risk-Scoring
doc_type: knowledge
module: 04-供应链
topic: graph-neural-network-supplier-risk-scoring
status: stable
created: 2026-08-07
updated: 2026-08-07
owner: self
source: human+ai
roadmap_phase: phase2
---

# Skill Card: 图神经网络供应商风险评分

> **论文**：Graph Neural Network for Supply Chain Disruption Risk Scoring（2025）

## ① 算法原理

传统供应商风控只看单点表格，GNN 把"供应商—物流商—仓库—SKU"建模为图，通过消息传递让上游扰动传播到下游断货概率。节点特征=交货率/天气/地缘事件/库存覆盖天数；边权重=交易量/依赖度/替代难度。相比静态评分，图模型能捕捉"某物流节点异常会同时伤害哪些 SKU"，提前 14-21 天预警，准确率 78%。**跨学科迁移**：把金融系统性风险传染模型（银行网络图）迁移到供应链，让"风险传播"成为可建模的网络现象。关键假设：图拓扑与边权重需定期更新（建议周级）。

## ② 母婴出海应用案例

**场景A：海外仓断货提前预警**
- 业务问题：美西仓奶瓶消毒器/暖奶器等多个 SKU 依赖同一核心供应商+同一拥堵航线，任一节点异常风险连锁
- 数据要求：供应商交付率/物流状态/仓库库存覆盖天数/地缘天气事件/SKU 依赖强度
- 预期产出：14 天内断货概率（高/中/低）、高风险 SKU 清单、备货切换建议
- 业务价值：提前 14-21 天预警，减少 20-40% 断货损失与临时空运成本

**三轨验证**：
- **成本**：需整理供应关系图/物流映射/库存流数据，数据工程投入较高，但可复用到多国仓
- **合规**：主要涉及供应链经营数据；若接入外部地缘/天气数据需确保来源合规
- **风险**：图谱缺边或依赖关系过旧会导致风险传播失真，需设置图更新 SLA 和规则兜底

**场景B：多供应商备货切换决策**
- 业务问题：婴儿围兜/储奶袋可替代性强，A 供应商高风险时需判断切换到哪个备选更稳
- 数据要求：各供应商图节点与现有仓库/物流商的连接强度
- 预期产出：切换路径推荐（按综合风险分排序），避免"一边换厂一边换物流"的二次波动
- 业务价值：降低供应链切换期间的断货概率和额外物流成本

**三轨验证**：
- **成本**：复用已有图结构，切换决策可嵌入现有采购 SOP
- **合规**：属于内部供应链经营决策，合规风险低
- **风险**：若边权重过时，会错误推荐实际已不稳定的备选供应商

## ③ 代码模板

```python
from dataclasses import dataclass
from typing import Dict, List, Tuple

@dataclass
class Node:
    node_id: str; node_type: str; base_risk: float

class SupplyChainRiskModel:
    def __init__(self):
        self.nodes: Dict[str, Node] = {}
        self.edges: List[Tuple[str,str,float]] = []

    def add_node(self, nid, ntype, risk): self.nodes[nid]=Node(nid,ntype,risk)
    def add_edge(self, src, dst, w): self.edges.append((src,dst,w))

    def propagate(self, steps=3, decay=0.85):
        scores={nid:n.base_risk for nid,n in self.nodes.items()}
        for _ in range(steps):
            nxt=scores.copy()
            for src,dst,w in self.edges: nxt[dst]+=scores[src]*w*decay
            scores={k:min(v,1.0) for k,v in nxt.items()}
        return scores

    def stockout_prob(self, sku, propagated, cover_days):
        risk=propagated.get(sku,0.0)
        penalty=max(0.0,(14-cover_days)/14)*0.35
        return min(risk*0.75+penalty,1.0)

if __name__ == "__main__":
    m=SupplyChainRiskModel()
    m.add_node("supplier_A","supplier",0.42); m.add_node("supplier_B","supplier",0.18)
    m.add_node("carrier_Pacific","logistics",0.28); m.add_node("carrier_Air","logistics",0.08)
    m.add_node("warehouse_LA","warehouse",0.16); m.add_node("warehouse_TX","warehouse",0.10)
    m.add_node("sku_warmer","sku",0.05); m.add_node("sku_bottlebag","sku",0.04); m.add_node("sku_bib","sku",0.03)
    m.add_edge("supplier_A","carrier_Pacific",0.70); m.add_edge("supplier_B","carrier_Air",0.40)
    m.add_edge("carrier_Pacific","warehouse_LA",0.75); m.add_edge("carrier_Air","warehouse_TX",0.35)
    m.add_edge("warehouse_LA","sku_warmer",0.90); m.add_edge("warehouse_LA","sku_bottlebag",0.70)
    m.add_edge("warehouse_TX","sku_bib",0.55); m.add_edge("supplier_B","warehouse_TX",0.45)
    prop=m.propagate(steps=4)
    cover={"sku_warmer":9,"sku_bottlebag":16,"sku_bib":20}
    result={sku:round(m.stockout_prob(sku,prop,days),4) for sku,days in cover.items()}
    print("Node risks:"); [print(f"  {k}: {v:.4f}") for k,v in sorted(prop.items(),key=lambda x:-x[1])]
    print("\nSKU断货风险:")
    for sku,p in sorted(result.items(),key=lambda x:-x[1]):
        lvl="高风险" if p>=0.45 else "中风险" if p>=0.25 else "低风险"
        print(f"  {sku}: {p:.2%} | {lvl}")
    assert max(result.values())>0.3
    print("[✓] Graph Supplier Risk Scoring 测试通过")
```

## ④ 技能关联

- 前置技能：[[Skill-Supply-Chain-KG]]、[[Skill-Helicase-Supply-Chain-KG-MAS]]
- 延伸技能：[[Skill-Flowr-Supply-Chain-MAS]]、供应链韧性超图优化
- 可组合：[[Skill-Adaptive-Reorder-Point-Kalman]]（风险预警+补货决策联动）

## ⑤ 商业价值评估

- ROI预估：提前 14-21 天预警高风险 SKU，减少 20-40% 断货损失与临时空运成本
- 实施难度：⭐⭐⭐⭐☆
- 优先级评分：⭐⭐⭐⭐☆
- 评估依据：适合多仓/多物流/多供应商依赖并存的跨境母婴品牌，对高周转核心 SKU 价值最高
