---
title: SOX Duty Segregation Access Matrix — 财务与供应链职责分离 SoD 权限冲突校验
doc_type: knowledge
module: 21-合规决策
topic: sox-duty-segregation-access-matrix
status: stable
created: 2026-12-01
updated: 2026-12-01
owner: self
source: arxiv-search:OrgAccess-SoD-RBAC
roadmap_phase: phase4
---

# Skill Card: SOX Duty Segregation Access Matrix — 职责分离 SoD 权限冲突矩阵校验

> **论文**：OrgAccess: Evaluating Access Control and Segregation of Duties (SoD) in Enterprise RBAC Audit Matrices (arXiv)
> **来源**：`arxiv-search:OrgAccess-SoD-RBAC` | **桥梁**: 21-合规决策 ↔ 23-运营财务 ↔ 16-智能体工程 | **类型**: 内控与权限治理
> **核心价值**：依据 SOX 内控职责分离（Segregation of Duties）互斥规则，扫描 ERP、支付后台与 Agent 工具授权矩阵中的“毒性权限组合”（如同时拥有建供应商主数据 + 审批付款、或同时拥有改价 + 审计销号权限），补厚 `TP-08` 并支撑 `AGT-005`（守衡）与 `AGT-045`。

---

## ① 算法原理

### 核心思想

随着人员轮岗与临时授权累加，系统里极易出现**权限漂移（Privilege Creep）**，让同一账号或 Agent 席位同时握有闭环作弊所需的两项互斥职责：

```
互斥职责矩阵 (Incompatible Duty Pairs):
  - (CREATE_VENDOR, RELEASE_PAYMENT)       → 虚构供应商套现风险
  - (CREATE_PO, APPROVE_GOODS_RECEIPT)     → 虚假收货风险
  - (EDIT_ACCESS_POLICY, AUDIT_ACCESS_LOG) → 篡改日志掩盖越权风险

扫描每个主体 u 的有效权限集合 P(u):
  若存在互斥对 (d1, d2) ⊆ P(u) → 输出 TOXIC_SOD_VIOLATION
```

---

## ② 母婴出海应用场景

### 场景：季度 ERP/支付后台与 3+50 Agent 席位权限合规巡检（`TP-08`）

**业务痛点**：财务与运营人员跨旺季临时借调权限后未及时回收，导致某会计账号既能维护海外供应商银行卡号又能发起电汇审批，内控审计时被直接开出高危缺陷单。

### 3+50 岗位职责边界与不越权红线

- **主责岗位**：`AGT-005`（守衡 · 内控审计）与 `AGT-045`（合规），协同 `AGT-050`（门卫）。
- **不越权红线（只检不批门控）**：**本 Skill 仅输出 SoD 冲突清单与缓解控制建议；实际账号权限回收、角色调整与临时例外豁免，必须由 L4 安全与内控负责人批准执行**。

---

## ③ 代码模板

```python
"""
SOX Duty Segregation Access Matrix
基于互斥职责矩阵的 RBAC 毒性权限组合扫描器
"""
from typing import Dict, List, Set, Tuple


INCOMPATIBLE_PAIRS: List[Tuple[str, str, str]] = [
    ("CREATE_VENDOR", "RELEASE_PAYMENT", "CRITICAL_FRAUD_RISK"),
    ("CREATE_PO", "CONFIRM_GRN", "INVENTORY_PHANTOM_RISK"),
    ("ADMIN_RBAC", "SIGN_AUDIT_LOG", "LOG_TAMPER_RISK"),
]


def scan_sod_matrix(user_perms: Dict[str, Set[str]]) -> List[Dict[str, object]]:
    findings = []
    for actor, perms in sorted(user_perms.items()):
        for d1, d2, risk in INCOMPATIBLE_PAIRS:
            if d1 in perms and d2 in perms:
                findings.append({"actor": actor, "conflict": (d1, d2), "risk": risk})
    return findings


def run_demo():
    matrix = {
        "USR-FIN-01": {"CREATE_VENDOR", "RELEASE_PAYMENT", "VIEW_GL"},
        "USR-OPS-02": {"CREATE_PO", "VIEW_INVENTORY"},
        "AGT-050": {"ADMIN_RBAC", "SIGN_AUDIT_LOG"},
    }
    print("SOX Duty Segregation Access Matrix — 职责分离冲突扫描")
    res = scan_sod_matrix(matrix)
    for item in res:
        print(f"  -> {item}")
    assert len(res) == 2
    print("[✓] SOX Duty Segregation Access Matrix 测试通过")


if __name__ == "__main__":
    run_demo()
```

---

## ④ 技能关联

- **上游协同**：[[Skill-Risk-Based-Internal-Audit-Sampling]]（结合 SoD 冲突聚焦高风险交易抽审）
- **协同岗位**：`AGT-005`（守衡）↔ `AGT-050`（门卫，运行期权限强制）↔ `AGT-045`（合规）
- **延伸参考**：[[Skill-Agent-Runtime-Guardrail-Least-Privilege]]（运行期最小权限拦截）

---

## ⑤ 商业价值评估

- **适用优先级**：补厚 `TP-08`（内控审计与合规治理），消除 ERP/支付后台毒性权限盲区。
- **预期价值**：将季度人工核对角色表转为秒级自动扫描，防范自批自付风险。
- **实施难度**：⭐⭐☆☆☆（导出系统角色权限映射表即可运行）。
