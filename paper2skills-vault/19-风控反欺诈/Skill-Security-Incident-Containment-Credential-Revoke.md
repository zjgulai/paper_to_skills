---
doc_type: skill-card
module: 19-风控反欺诈
topic: 安全事件隔离与跨平台凭证应急吊销
title: Skill-Security-Incident-Containment-Credential-Revoke
domain: 19-风控反欺诈
expert_seats: ["AGT-050"]
tags: [incident-containment, credential-revocation, blast-radius, security-graph, c-016, agt-050]
source: literature-review
created: 2026-12-02
roadmap_phase: phase4
---

# 安全事件爆炸半径隔离与跨平台凭证应急吊销（Incident Containment & Credential Revocation）

> **归属数字专家**：`AGT-050`（门卫 · 信息安全与权限） | **画布定位**：`C-016` / `C-011` 信息安全与权限 · 安全事件处理、最小割隔离与派生凭证级联吊销

## ① 算法原理

跨境电商与多智能体工作台连接着 Amazon SP-API、Shopify Admin Token、广告账户令牌与飞书/ERP 接口。一旦某个员工终端、第三方插件或子 Agent 凭证疑似泄露，传统“人工逐个排查”会导致数小时空窗期；而“一刀切关停全部服务”又会造成正常店铺断流。

参考多智能体在线选择性隔离框架 **Airlock**（最小割爆炸半径界定）与层级派生凭证级联吊销机制，本 Skill 执行确定性安全应急响应：
1. **委托图前向追踪爆炸半径（Blast Radius Forward Trace）**：在凭证与会话有向图 $G=(V, E)$ 上，从受感染节点 $v_0$ 出发做可达性遍历，精准定位所有派生子令牌与可触达敏感数据资产。
2. **级联吊销与选择性断路（Selective Quarantine）**：立即吊销受影响子树中的全部短期/长期 Token、冻结关联席位写权限，同时保留未受污染独立信任域的只读与正常履约链路。

## ② 母婴出海应用场景

1. **离职交接或外包代运营 API Key 疑似泄露秒级止血**：自动遍历该凭证派生的子 Webhook 与报表导出任务，一键级联吊销而不影响其他站点主账号正常发货。
2. **恶意提示注入污染单席位后的横向移动阻断**：当某个外部邮件解析 Agent 触发越权探针告警时，瞬间切断其下游工具凭证，将爆炸半径锁死在单沙箱内。
3. **高危 PII 访问异常自动冻结并留存审计快照**：保护欧美母婴家庭收件地址与儿童关联隐私信息免遭批量拖库。

## ③ 代码模板

```python
from collections import deque
from typing import Dict, List, Set


def contain_incident_and_revoke(
    compromised_roots: List[str],
    delegation_edges: Dict[str, List[str]],
    node_criticality: Dict[str, str],
) -> Dict[str, object]:
    """沿凭证委托有向图追踪完整爆炸半径，生成级联吊销清单与隔离等级."""
    revoked: Set[str] = set()
    queue = deque(compromised_roots)
    while queue:
        curr = queue.popleft()
        if curr in revoked:
            continue
        revoked.add(curr)
        for child in delegation_edges.get(curr, []):
            if child not in revoked:
                queue.append(child)

    pii_or_fund_touched = sorted(
        n for n in revoked if node_criticality.get(n) in ("PII_STORE", "PAYOUT_ADMIN")
    )
    containment_mode = "FULL_TRUST_DOMAIN_LOCKDOWN" if pii_or_fund_touched else "SELECTIVE_SUBTREE_QUARANTINE"
    return {
        "revoked_credentials": sorted(revoked),
        "blast_radius_size": len(revoked),
        "critical_exposures": pii_or_fund_touched,
        "containment_mode": containment_mode,
    }


if __name__ == "__main__":
    graph = {
        "TOKEN-AGENCY-AD": ["SUB-TIKTOK-READ", "SUB-META-UPLOAD"],
        "TOKEN-CORE-ERP": ["SUB-PAYOUT", "SUB-PII-EXPORT"],
    }
    crit = {"SUB-PAYOUT": "PAYOUT_ADMIN", "SUB-PII-EXPORT": "PII_STORE"}

    r_sel = contain_incident_and_revoke(["TOKEN-AGENCY-AD"], graph, crit)
    assert r_sel["containment_mode"] == "SELECTIVE_SUBTREE_QUARANTINE"
    assert r_sel["blast_radius_size"] == 3

    r_lock = contain_incident_and_revoke(["TOKEN-CORE-ERP"], graph, crit)
    assert r_lock["containment_mode"] == "FULL_TRUST_DOMAIN_LOCKDOWN"
    assert r_lock["critical_exposures"] == ["SUB-PAYOUT", "SUB-PII-EXPORT"]
    print(f"[✓] 安全事件隔离与凭证级联吊销测试通过: sel={r_sel['blast_radius_size']} lock={r_lock['critical_exposures']}")
```

## ④ 技能关联

- **事前最小权限**：[Skill-Least-Privilege-Action-Authorization-Gate](Skill-Least-Privilege-Action-Authorization-Gate.md)
- **编排层检查点冻结**：[Skill-Dynamic-Workflow-Triage-Freeze-Recovery](Skill-Dynamic-Workflow-Triage-Freeze-Recovery.md)

## ⑤ 商业价值评估

- **将凭证泄露响应从小时级压缩至秒级确定性隔离**：彻底消灭遗漏派生子令牌导致的二次入侵。
- **最小化误伤正常业务**：精准按信任子树切分，保障无关站点继续平稳出单。
