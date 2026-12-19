---
title: Financial Evidence Graph Reconciliation Trace — 财务证据图对账追溯
doc_type: knowledge
module: 23-运营财务
topic: financial-evidence-graph-reconciliation-trace
status: stable
created: 2026-12-05
updated: 2026-12-05
owner: self
source: arxiv:2608.18534
roadmap_phase: phase4
expert_seats:
  - AGT-040
  - MGT-003
---

# Skill Card: Financial Evidence Graph Reconciliation Trace — 财务证据图对账追溯

> **论文**：FinRCA-Bench: Benchmarking Evidence Retrieval and Reasoning for Financial AI Systems (2026)
> **arXiv**：2608.18534 | **桥梁**: 23-运营财务 ↔ 08-知识图谱 | **画布机制**: `C-007/008 口径与原始依据` | **席位**: `AGT-040`, `MGT-003`
> **反直觉来源**：财务 AI 的推理错误常常不是“不会推理”，而是没拿到正确证据；证据分布在发票、PO、审批、付款、账簿与银行流水的类型化关系中。
> **业务桥**：母婴跨境结算差异诊断应沿持久化交易关系检索证据图，而不是把相似文本塞给 LLM 后让它猜。

---

## ① 算法原理

### 核心思想

把发票、采购订单、收货、审批、付款、ledger、银行流水建成类型化 provenance graph。诊断一个差异时，先按关系遍历收集证据集合，再做原因分类；检索质量可独立于 LLM 答案质量评估。

### 数学直觉

设差异节点为 `d`，证据关系为类型化边 `E_type`。合格证据集：

`Evidence(d)=∪_{type∈T} Traverse(d,E_type,k)`

完整性检查关注是否覆盖必要类型，而不是召回多少相似文本。若发票存在但缺银行流水，结论是“证据不足”，不能输出确定根因。

### 关键假设与迁移

- 交易关系必须来自系统持久化字段，如 `invoice_id`、`po_id`、`payment_id`，不能靠名称模糊匹配代替。
- 图检索只能保证证据充分性，根因分类仍需规则或模型解释。
- 论文来自金融证据检索基准，迁移到母婴跨境可解决“平台结算—ERP—银行”多系统断裂。

## ② 母婴出海应用案例

### 场景1：Amazon 回款少到账根因诊断

- **业务问题**：ERP 显示应收 10,000 美元，银行到账 9,420 美元；差异可能来自平台佣金、退款、广告扣款或汇率费。
- **数据要求**：结算报告、订单退款、广告发票、银行流水、ledger entry、汇率批次。
- **预期产出**：先输出证据覆盖矩阵，再给出“退款+佣金”或“证据不足”的追溯结论。
- **三轨验证**：成本是多系统 ID 对齐；合规上保证追索材料可审计；风险是错误归类导致错误追索，证据不足时必须禁止定论。

### 场景2：供应商尾款支付差异追溯

- **业务问题**：采购订单 50,000 美元，发票 51,200 美元，收货数量少 2%，财务需要判断是价格差异、数量差异还是质量扣款。
- **数据要求**：PO、invoice、receipt、quality claim、approval、payment。
- **预期产出**：沿证据图列出金额桥，从 PO 到发票再到付款逐项解释。
- **三轨验证**：成本是质量扣款单据结构化；合规上支持供应商审计；风险是供应商编号不一致造成断链，需要主数据治理。

## ③ 代码模板

```python
EDGES = {
    "settlement-001": ["invoice-amz-fee", "refund-batch-02", "bank-txn-9"],
    "invoice-amz-fee": ["ledger-fee-1"],
    "refund-batch-02": ["ledger-refund-1"],
    "bank-txn-9": ["ledger-bank-1"],
}
REQUIRED = {"invoice", "refund", "bank", "ledger"}

def collect(start):
    seen, stack = set(), [start]
    while stack:
        node = stack.pop()
        if node in seen:
            continue
        seen.add(node)
        stack.extend(EDGES.get(node, []))
    return sorted(seen)

def node_type(node):
    if node.startswith("invoice"): return "invoice"
    if node.startswith("refund"): return "refund"
    if node.startswith("bank"): return "bank"
    return "ledger" if node.startswith("ledger") else "case"

def coverage(start):
    nodes = collect(start)
    found = {node_type(n) for n in nodes}
    missing = sorted(REQUIRED - found)
    verdict = "EVIDENCE_READY" if not missing else "INSUFFICIENT_EVIDENCE"
    return nodes, missing, verdict

nodes, missing, verdict = coverage("settlement-001")
assert verdict == "EVIDENCE_READY"
print(f"verdict={verdict} nodes={len(nodes)} missing=none")
partial_edges = dict(EDGES)
partial_edges["settlement-001"] = ["invoice-amz-fee"]
globals()["EDGES"] = partial_edges
nodes, missing, verdict = coverage("settlement-001")
assert verdict == "INSUFFICIENT_EVIDENCE" and "bank" in missing
print(f"verdict={verdict} missing={','.join(missing)}")
print("[✓] 财务证据图对账追溯测试通过")
```

## ④ 技能关联

- **前置技能**：[Skill-Settlement-Reconciliation-Rule-Sink-Audit](Skill-Settlement-Reconciliation-Rule-Sink-Audit.md)：提供结算规则落点审计，本卡补跨系统证据检索。
- **可组合**：[Skill-Hash-Chained-Source-Document-Audit-Trail](../22-数据采集工程/Skill-Hash-Chained-Source-Document-Audit-Trail.md)：证据图节点可绑定原始文件哈希链。
- **延伸技能**：可接 ERP/银行流水导入器，形成每周追索证据包。

## ⑤ 商业价值评估

- **ROI 预估（业务假设，非生产事实）**：若每周减少 3 小时人工翻找结算证据，并按证据不足提前阻断错误追索，月节省约 12 人时，且提升回款追索成功率的可审计性。
- **实施难度**：⭐⭐⭐☆☆；核心是主数据与交易关系对齐。
- **优先级**：⭐⭐⭐⭐⭐；`C-007/008` 在财务域的商业价值最直接。
