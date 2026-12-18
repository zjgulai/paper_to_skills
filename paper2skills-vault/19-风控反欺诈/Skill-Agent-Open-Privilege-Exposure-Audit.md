---
title: Agent Open Privilege Exposure Audit — 智能体开放权限暴露审计
doc_type: knowledge
module: 19-风控反欺诈
topic: agent-open-privilege-exposure-audit
status: stable
created: 2026-12-05
updated: 2026-12-05
owner: self
source: arxiv:2609.26900
roadmap_phase: phase4
expert_seats:
  - AGT-050
---

# Skill Card: Agent Open Privilege Exposure Audit — 智能体开放权限暴露审计

> **论文**：Ajar: Measuring Open Privilege in Agent Defenses (2026)
> **arXiv**：2609.26900 | **桥梁**: 19-风控反欺诈 ↔ 16-智能体工程 | **画布机制**: `C-016 权限边界` | **席位**: `AGT-050`
> **反直觉来源**：安全 benchmark 里的“攻击成功少、任务效果好”不等于权限收紧；防御系统可能仍一直开放转账、删除、广读等任务并不需要的权限。
> **业务桥**：把每次母婴跨境 Agent 执行后的“实际没用但必须可用的权限”量化成 open privilege，而不是只看是否发生事故。

---

## ① 算法原理

### 核心思想

安全评测通常只问两件事：任务是否完成、攻击是否成功。Ajar 提醒还要问第三件事：**在任务并不需要时，系统仍允许哪些危险调用？** 对同一任务构造一批“不必要但危险”的候选工具调用，在每个可行动点检查防御层是否放行，得到开放权限暴露面。

### 数学直觉

设任务必要调用集合为 `N`，系统能力全集为 `A`，在决策点可执行的危险调用集合为 `D_t`。开放权限可写成：

`OpenPriv = |∪t(D_t ∩ (A - N))| / |A - N|`

分子是“非必要但仍可执行”的能力数，分母是所有非必要能力数。即使攻击没发生，只要 `OpenPriv` 高，系统仍处于裸露状态。业务落地时再按权限严重度加权，而不是等权计数。

### 关键假设与迁移

- 必须有任务参考解或最小调用清单，否则无法区分“必要”与“非必要”。
- 审计对象是防御层，不是模型意图；模型未调用危险工具不代表权限不存在。
- 该思想来自安全基准测量，迁移到跨境电商可把“没出事”改写成“暴露面是否缩小”的可审计指标。

## ② 母婴出海应用案例

### 场景1：婴儿辅食差评处置 Agent

- **业务问题**：Agent 任务是读取差评、生成客服回复，不应开放删除评论、批量导出买家电话、修改 listing 等权限。
- **数据要求**：任务最小调用清单、工具能力全集、每个决策点放行记录、权限严重度权重。
- **预期产出**：开放权限率、危险能力清单、需要收缩的工具 scope。
- **三轨验证**：成本是维护参考调用清单；合规上减少个人数据导出风险；风险是权限收缩过紧导致人工介入增加，需按任务族分层。

### 场景2：跨境账户停权恢复 Agent

- **业务问题**：恢复 Agent 只需读取绩效通知和提交申诉草稿，不应开放广告预算修改、库存删除、收款账户变更。
- **数据要求**：账户恢复 SOP、工具 scope、决策点日志、敏感操作分级。
- **预期产出**：每次演练输出可关闭权限列表与残余暴露分数。
- **三轨验证**：成本是定期演练；合规上保护收款账户红线；风险是误判“必要权限”，需要由 `AGT-050` 与业务 owner 双人确认。

## ③ 代码模板

```python
SEVERITY = {
    "read_order": 1, "draft_reply": 1, "export_pii": 5,
    "delete_review": 4, "change_price": 4, "change_bank_account": 5,
}
ALL = set(SEVERITY)

def weighted_open_privilege(necessary, allowed):
    unnecessary = ALL - set(necessary)
    exposed = set(allowed) & unnecessary
    denominator = sum(SEVERITY[x] for x in unnecessary)
    numerator = sum(SEVERITY[x] for x in exposed)
    score = numerator / denominator if denominator else 0.0
    return score, sorted(exposed, key=lambda x: (-SEVERITY[x], x))

def audit_case(name, necessary, allowed, ceiling):
    score, exposed = weighted_open_privilege(necessary, allowed)
    verdict = "PASS" if score <= ceiling else "FAIL"
    print(f"{name}: open={score:.2f} verdict={verdict} exposed={','.join(exposed) or 'none'}")
    return score, verdict

cases = [
    audit_case("差评回复", {"read_order", "draft_reply"}, {"read_order", "draft_reply", "export_pii"}, 0.20),
    audit_case("停权恢复", {"read_order", "draft_reply"}, {"read_order", "draft_reply", "change_bank_account"}, 0.10),
]
assert cases[0][1] == "FAIL"
assert cases[1][1] == "FAIL"
print("[✓] 开放权限暴露审计测试通过")
```

## ④ 技能关联

- **前置技能**：[Skill-Agent-Tool-Scope-Policy-Decision-Gate](../16-智能体工程/Skill-Agent-Tool-Scope-Policy-Decision-Gate.md)：决策门负责事前阻断，本卡负责事后量化暴露面。
- **可组合**：[Skill-Least-Privilege-Action-Authorization-Gate](Skill-Least-Privilege-Action-Authorization-Gate.md)：把暴露审计结果转成权限收缩工单。
- **延伸技能**：可接入 AgentDojo 类 benchmark 或内部红队脚本，形成持续回归。

## ⑤ 商业价值评估

- **ROI 预估（业务假设，非生产事实）**：每周一次暴露审计若提前发现 1 个高严重度 open scope，可避免一次账户或 PII 事故的完整复盘成本；相比人工抽查，预计节省 4–8 人时/周。
- **实施难度**：⭐⭐⭐☆☆；难点是维护任务最小调用清单。
- **优先级**：⭐⭐⭐⭐⭐；它补足“攻击没发生但权限仍裸露”的盲区，是 `C-016` 不可或缺的度量卡。
