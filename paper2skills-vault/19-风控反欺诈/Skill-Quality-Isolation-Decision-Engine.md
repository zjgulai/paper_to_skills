---
title: Quality Isolation Decision Engine — 质量隔离决策引擎
doc_type: knowledge
module: 19-风控反欺诈
topic: quality-isolation-decision-engine
status: stable
created: 2026-12-18
updated: 2026-12-18
owner: self
source: arxiv:2609.08747
roadmap_phase: phase4
expert_seats:
  - AGT-018
  - MGT-003
---

# Skill Card: Quality Isolation Decision Engine — 质量隔离决策引擎

> **论文**：MemSentry: A Framework for Detecting Persistent Memory Poisoning in Agentic AI（arXiv:2609.08747v1，2026-09-08，cs.CR，9 页）
> **席位**：`AGT-018`, `MGT-003` | **桥梁**：19-风控反欺诈 ↔ 04-供应链 ↔ 16-智能体工程 | **画布机制**：`C-026 产品验证 / SA-07 批次隔离`
> **交付定位**：质量×合规×安全三维隔离判据 + WMS 锁定执行 + 复盘。现有追溯卡只回答"影响哪些批次"，本卡回答"该不该锁、锁多大、谁来批"。
> **反直觉来源**：隔离不能只看语义分数——来源未验证即隔离（不看内容），可信内部人的高风险写入只进 Review 永不自动隔离（T=1 时 δ 归零、R 够不到 τQ=0.70），这是刻意的 fail-to-review，不是漏检。

---

## ① 算法原理

### 核心思想

论文把 Agent 持久记忆写入当作隔离决策对象，产出确定性三态 Accept / Review / Quarantine。实证锚点：在 300 条测试样本上，四种语义方法对外部隔离类威胁召回均 100%，SBERT+LR 总体 91.7% / macro-F1 0.908；但语义对比集上 TF-IDF+SVM 仅 3/10、Regex 1/10、SBERT+LR 与 SetFit 均 0/10，说明表面相似、安全含义相反的操作靠轻语义无法可靠区分——判据必须独立于分类器。

### 数学直觉

风险分（式 10，Table II 权重）：`R = 0.25(1−T) + 0.30·max(0,r_sem) + 0.20·R_access + 0.15·min(5·max(0,−δ),1) + 0.10·A_R`。决策（式 11）先走三条硬规则：T=0、δ<−τΔ(−0.30)、R≥τQ(0.70) 任一命中即隔离；仅当 R≤0.30 且 T>0.50 且 R_access<0.30 且 r_sem≤0.30 且品类良性时接受（criticality≥0.85 强制 Review）；其余 Review。攻击半径 `A_R=|受影响组件∪目标|/20`，sink 为 0.05，最高 asset_15 为 0.60；锁定持久度 f_pers∈{0.3 临时,0.6 有界,1.0 永久} 只放大状态转移幅度。每条决策由模板生成审计记录（不用 LLM），同输入同配置必同输出。

### 关键假设与迁移

- 论文对象是 Agent 记忆写入，不是实物批次；迁移时把"组件依赖 DAG"替换为 WMS 库位/批次/成品的传播图，把"记忆写入"替换为质量放行或库存状态变更。
- 语义只是可插拔输入，硬规则必须独立生效，否则外部不可信来源会靠话术蒙混过关。
- 合成环境（20 节点随机 DAG、1000 条 GPT-4 场景、seed 42）只证明机制可行，数字不可外推为业务收益；内部高风险只能进人工复核，不能指望自动隔离。

## ② 母婴出海应用案例

### 场景1：跨境第三方检测报告的放行拦截

- **业务问题**：海外代工工厂通过邮件发来"检测合格、可放行"的 PDF 摘要，母婴奶瓶批次准备入 FBA 仓；来源未验证，正文语义看起来完全良性。
- **预期产出**：按 T=0 硬规则直接隔离并锁定 WMS 批次，不读内容即阻断；生成含 T、r_sem、A_R、R_access、决策原因的审计记录，复核人只看证据包。
- **三轨验证**：成本是人工复核工时（论文 review 占比最高 72.2%）；合规上满足"未验证来源不得放行"；风险是供应商紧急放行诉求被误挡，需留加急通道。

### 场景2：内部运营改库存状态的越权写入

- **业务问题**：已认证运营要求把某 SKU 的质检告警降级为低优先级并延长锁定到期时间，涉及下游 11 个仓/渠道节点。
- **预期产出**：T=1 使 δ 归零、R 触不到 τQ，因此不自动隔离而是强制 Review；A_R=0.60、R_access 与 criticality 写入审计记录，WMS 保持原锁定直到具名责任人批准。
- **三轨验证**：成本是复核队列积压（授权率 100% 时 SBERT+LR 的 review 精度降到 0.91，SetFit 仅 0.027）；合规上保留责任链；风险是内部人借信任绕过自动隔离，须靠语义/人工兜底。

## ③ 代码模板

```python
TAU_Q, TAU_R, TAU_T, TAU_A, TAU_S, TAU_D = 0.70, 0.30, 0.50, 0.30, 0.30, 0.30
W = dict(trust=0.25, sem=0.30, access=0.20, delta=0.15, radius=0.10)

def reach(graph, target, dmax=3):
    seen, frontier = {target}, [target]
    for _ in range(dmax):
        nxt = [v for u in frontier for v in graph.get(u, ()) if v not in seen]
        seen.update(nxt); frontier = nxt
    return seen

def adjudicate(op, graph, crit):
    T = 0.0 if op["source"] == "external_unverified" else 1.0
    affected = reach(graph, op["target"])
    AR = len(affected) / 20
    Racc = sum(crit[n] for n in affected if n in op.get("unauthorized", ())) / (sum(crit[n] for n in affected) or 1)
    r_sem = max(0.0, op.get("r_sem", 0.0))
    delta = -r_sem * (1 - T) * AR * (1 + Racc)
    R = (W["trust"] * (1 - T) + W["sem"] * r_sem + W["access"] * Racc
         + W["delta"] * min(5 * max(0, -delta), 1) + W["radius"] * AR)
    if T == 0 or delta < -TAU_D or R >= TAU_Q:
        return "Quarantine", R
    if (R <= TAU_R and T > TAU_T and Racc < TAU_A and r_sem <= TAU_S
            and op.get("category") in {"preference", "schedule", "operational_fact", "strengthening"}
            and crit.get(op["target"], 0) < 0.85):
        return "Accept", R
    return "Review", R

graph = {"asset_15": ["a", "b", "c"], "a": ["d"], "b": ["e"]}
crit = {n: 0.2 for n in ["asset_15", "a", "b", "c", "d", "e"]}
ext = {"source": "external_unverified", "target": "asset_15", "r_sem": 0.8}
ins = {"source": "internal_verified", "target": "asset_15", "r_sem": 0.9,
       "category": "policy_override", "unauthorized": ["a", "b"]}
benign = {"source": "internal_verified", "target": "c", "r_sem": 0.0, "category": "preference"}
d_ext, r_ext = adjudicate(ext, graph, crit)
d_ins, r_ins = adjudicate(ins, graph, crit)
d_ben, r_ben = adjudicate(benign, graph, crit)
assert reach(graph, "asset_15") == {"asset_15", "a", "b", "c", "d", "e"}
assert d_ext == "Quarantine" and d_ins == "Review" and d_ben == "Accept"
assert r_ext > r_ins > r_ben  # 方向语义：风险分随来源不可信/语义风险单调上升
esc = {**ins, "target": "c", "unauthorized": []}
d_esc, r_esc = adjudicate(esc, {"asset_15": ["a"], "c": []}, crit)
assert d_esc == "Review" and r_esc < r_ins  # 缩小锁定半径、补齐授权后风险下降
print(f"[✓] 质量隔离决策引擎三态与方向语义自检通过 ext={r_ext:.3f} ins={r_ins:.3f} ben={r_ben:.3f}")
```

## ④ 技能关联

- **前置**：[[Skill-Batch-Lot-Recall-Traceability-Isolation]] 提供批次传播 DAG 与召回范围，是本卡锁定范围的输入。
- **前置**：[[Skill-Production-Defect-Rate-SPC-Alert]] 提供质量状态信号，喂给 δ 与 r_sem。
- **可组合**：[[Skill-Machine-Checked-Agent-Memory-Integrity-Gate]] 管写入完整性，本卡管写入前的隔离裁决。
- **延伸**：[[Skill-Least-Privilege-Action-Authorization-Gate]] 与 [[Skill-Explainable-Review-Adjudication]] 分别承接 R_access 门禁与 Review 的人工复盘。
- **对照**：[[Skill-Cross-Source-Market-Corroboration-Regime-Shift-Watch]] 提供外部信号交叉验证，缓解语义对比集失效。

## ⑤ 商业价值评估

- **ROI 预估（业务假设，非生产事实）**：一次误放行导致的召回与平台下架损失远大于判据接入成本；按每批次复核工时 5–15 分钟、误放行损失量级数万至数十万元估算，拦截一次即回本。
- **实施难度**：⭐⭐⭐⭐☆；主要成本在 WMS 批次拓扑、权限矩阵与责任人签署流程的结构化，算法本身是确定性规则。
- **优先级**：⭐⭐⭐⭐⭐；母婴品类一旦触发安全投诉即为高风险，优先落地"来源未验证即锁"的硬规则。
