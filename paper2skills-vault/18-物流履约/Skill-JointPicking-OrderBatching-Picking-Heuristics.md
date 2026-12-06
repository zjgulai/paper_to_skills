---
title: Joint Order Selection Allocation Batching Picking — 仓内拣选四联关节的大规模启发式优化
doc_type: knowledge
module: 18-物流履约
topic: jointpicking-order-batching-picking-heuristics
status: stable
created: 2026-12-08
updated: 2026-12-08
owner: self
source: arXiv:2611.24529
roadmap_phase: phase4
expert_seats:
  - AGT-020
---

# Skill Card: Joint Picking — 拣选成本占仓库总成本一半以上，而拣货员一半时间在走路

> **论文**：New Heuristics for Large-Scale Joint Order Selection, Allocation, Batching, and Picking (2026)
> **arXiv**：2611.24529 | **画布机制**: `C-029 供给与交付准备` | **席位**: `AGT-020`
> **反直觉来源**：订单拣选成本常被引用为**占仓库运营总成本 50% 以上**，而拣货员平均**一半时间花在库位间行走**——真正的大头不是拣的动作而是走的路线。更关键的是订单选择、分配、分批、拣选四个环节在传统上是串行各自优化的，联合优化才能抓住环节间互相吃掉的大部分损耗。问题设定来自 Zalando（欧洲最大电商时尚零售之一）研究者。
> **业务桥**：仓储履约与退货处置席（AGT-020 行舟）的仓内动作层第一性原理——履约降本的主战场在行走时间与批组结构，不在拣货手速。

---

## ① 算法原理

### 核心思想

大规模仓内运营的四联体优化：哪些订单先发（selection）、分配到哪个拣选区（allocation）、如何组批（batching）、批内路径如何走（picking）。串行优化每个环节时，上游决策不知道下游代价，联合启发式在大规模实例上逼近联合最优。

### 关键机制

- **行走时间主导**：拣货员约一半时间在移动——路径与批组结构是最大杠杆。
- **联合而非串行**：四环节相互耦合，分批决策改变路径经济性，订单选择改变分批空间。
- **大规模启发式**：精确解不可行，启发式结构设计面向 Zalando 级真实规模。

### 关键数字

拣选成本 >50% 仓库总成本；拣货员 ~50% 时间行走；Zalando 真实业务设定。

---

## ② 母婴出海应用案例

**AGT-020 行舟的仓内运营审计框架**：母婴电商仓内 SKU 多而小件（纸尿裤/湿巾/奶瓶/小玩具），订单行数少但同质订单多——天然适合批组优化。操作规约：第一，**行走占比测量先行**——用拣货单时间戳或 PDA 日志估算拣货员行走时间占比，>40% 说明批组与库位布局是首要改进对象而非加人；第二，**四环节联合评审**——大促前的履约准备会必须把订单释放节奏（selection）、分区策略（allocation）、批组规则（batching）、路径逻辑（picking）放在一张表上审，单独优化任一环都是把损耗推给下游；第三，**爆款库位 proximity**——纸尿裤+湿巾这类高共购组合必须库位相邻化，共购网络决定库位亲和度；第四，**退货处置入仓联动**——退货质检后的再上架库位分配遵守同样的共购亲和逻辑，而非随手空位。

---

## ③ 代码模板

```python
"""仓内拣选运营：行走占比审计、四环节联合评审单、共购库位亲和"""

def travel_share_audit(picker_logs: list) -> dict:
    """行走时间占比：>40% 触发批组/布局改进而非加人"""
    total = sum(l["work_seconds"] for l in picker_logs)
    travel = sum(l["travel_seconds"] for l in picker_logs)
    share = travel / total
    return {"travel_share": round(share, 3),
            "verdict": "批组与库位优先改进" if share > 0.4 else "拣选动作优化空间为主",
            "rule": "大头是走路不是拣货"}

def joint_review_gate(plan: dict) -> dict:
    """四环节缺一不可签批"""
    required = {"selection", "allocation", "batching", "picking"}
    missing = required - set(plan)
    return {"approved": not missing, "missing": sorted(missing),
            "rule": "串行各自优化=把损耗推给下游"}

def affinity_slotting(co_purchase: dict) -> dict:
    """共购网络驱动库位亲和：高共购对应邻位"""
    pairs = sorted(co_purchase.items(), key=lambda kv: -kv[1])
    return {"top_affinity_pairs": pairs[:5],
            "rule": "共购频次前 N 的组合必须库位相邻化"}

# 场景 1：行走占比超标
a = travel_share_audit([{"work_seconds": 100, "travel_seconds": 48}])
assert a["travel_share"] == 0.48 and "批组" in a["verdict"]

# 场景 2：缺环节拦截
g = joint_review_gate({"selection": 1, "batching": 1, "picking": 1})
assert not g["approved"] and g["missing"] == ["allocation"]

# 场景 3：亲和库位
s = affinity_slotting({("纸尿裤", "湿巾"): 890, ("奶瓶", "奶瓶刷"): 120})
assert s["top_affinity_pairs"][0][0] == ("纸尿裤", "湿巾")
print(f"[✓] 仓内拣选运营：行走 {a['travel_share']:.0%} 审计、四联门、共购亲和")
```


---

## ④ 技能关联

- 同席分拣配对：[Skill-SorterBandits-Warehouse-Realtime-Optimization](Skill-SorterBandits-Warehouse-Realtime-Optimization.md)——拣选之后是分拣，仓内动作层双卡
- 仓内 SOP 同族：[Skill-Eluna-Warehouse-SOP-DAG-Distillation](Skill-Eluna-Warehouse-SOP-DAG-Distillation.md)——SOP 蒸馏与动作层优化互补
- 配置上游：[Skill-ORLA-MultiWarehouse-Allocation-SolverVerified](../04-供应链/Skill-ORLA-MultiWarehouse-Allocation-SolverVerified.md)——仓间配置决定仓内拣选起点

---

## ⑤ 商业价值评估

| 维度 | 评估 |
|---|---|
| 落地难度 | 低——行走占比审计与联合评审纯运营动作 |
| 效果杠杆 | 高——拣选成本占半仓，行走减半即两位数履约降本 |
| 风险点 | 测量数据质量（PDA 日志粒度）；共购数据稀疏 SKU 需人工兜底 |
| 母婴适配 | 小件多单高共购品类，批组优化天然适配 |
