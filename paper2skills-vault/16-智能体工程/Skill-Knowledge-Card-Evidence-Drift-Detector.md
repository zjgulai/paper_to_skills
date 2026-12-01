---
title: Knowledge Card Evidence Drift Detector — 知识卡实测证据漂移与过期检测
doc_type: knowledge
module: 16-智能体工程
topic: knowledge-card-evidence-drift-detector
status: stable
created: 2026-12-01
updated: 2026-12-01
owner: self
source: arxiv:2611.09802
roadmap_phase: phase4
---

# Skill Card: Knowledge Card Evidence Drift Detector — 知识卡证据漂移与过期检测

> **论文**：When Instruction Files Go Stale: Documentation Debt and Hidden Cost in Coding Agents (2026)
> **arXiv**：2611.09802 | **桥梁**: 16-智能体工程 ↔ 08-知识图谱 ↔ 21-合规决策 | **类型**: 知识库自检治理
> **核心价值**：解决千张 Skill 卡片演进过程中出现的“引用 Skill ID 失效、③ 代码实测数值与 `ps` 描述漂移、长期未复核过期”等文档债问题，直接服务 `AGT-047`（知识图谱构建）与 `AGT-048`（知识工程供给 `CVS-02`）。

---

## ① 算法原理

### 核心思想

Agent 依赖的 Skill 卡片与指令文件一旦陈旧失真，会导致检索路由错配甚至静默失败：

```
逐卡巡检四类漂移信号:
  1. 断链漂移 (Dangling Link):  ④ 关联的 [[Skill-...]] 不在有效卡集合中
  2. 口径漂移 (Evidence Drift): 真值表 evidence_refs 无法在卡片正文中匹配（仅锚在 ps 上）
  3. 过时债 (Staleness Debt):   距离 updated 日期超过 TTL (如 180 天) 且无近期复核记录
  4. 代码失活 (Code3 Decay):    ③ 块缺少 [✓] 或存在非确定性调用

输出治理工单级别: CRITICAL_REPAIR (断链/失活) / DRIFT_WARNING (口径漂移) / STALE_REVIEW (过期复核)
```

---

## ② 母婴出海应用场景

### 场景：1,380+ 张 Skill 卡片常态化知识巡检与文档债清理（`CVS-02`）

**业务痛点**：随着业务节点重组、退役卡归档（如批 17 退役 21 张）以及 ③ 代码持续重写，部分旧卡可能残留断链、`ps` 模板残句或失效参数。`AGT-048` 需要自动化巡检器定期识别漂移卡片并排入修复队列。

### 3+50 岗位职责边界与不越权红线

- **主责岗位**：`AGT-048`（知识工程供给）与 `AGT-047`（知识图谱）。
- **不越权红线（只读告警门控）**：**本 Skill 仅标记漂移原因与待复核队列，严禁未经人工/门禁审核自动删除、重写或覆盖既有 Skill 卡片正文与真值表裁决**。

---

## ③ 代码模板

```python
"""
Knowledge Card Evidence Drift Detector
知识卡断链、证据口径漂移与过期债巡检器
"""
from dataclasses import dataclass
from typing import Dict, List, Set


@dataclass(frozen=True)
class CardAuditInput:
    skill_id: str
    body_text: str
    evidence_refs: List[str]
    linked_skills: Set[str]
    days_since_update: int


def detect_card_drift(card: CardAuditInput, valid_ids: Set[str], max_ttl_days: int = 180) -> Dict[str, object]:
    issues = []
    dangling = sorted(card.linked_skills - valid_ids)
    if dangling:
        issues.append(f"DANGLING_LINKS:{dangling}")

    unanchored = [ref for ref in card.evidence_refs if ref not in card.body_text]
    if unanchored:
        issues.append(f"EVIDENCE_NOT_IN_BODY:{len(unanchored)}")

    if card.days_since_update > max_ttl_days:
        issues.append(f"STALE_OVER_{max_ttl_days}D")

    severity = "CRITICAL_REPAIR" if dangling else ("DRIFT_WARNING" if unanchored else ("STALE_REVIEW" if issues else "HEALTHY"))
    return {"skill_id": card.skill_id, "severity": severity, "issues": issues}


def run_demo():
    valid = {"Skill-A", "Skill-B", "Skill-C"}
    cards = [
        CardAuditInput("Skill-A", "实测 F1=0.92", ["实测 F1=0.92"], {"Skill-B"}, days_since_update=15),
        CardAuditInput("Skill-B", "正文已改写", ["旧口径提升35%"], {"Skill-Retired"}, days_since_update=210),
    ]
    print("Knowledge Card Evidence Drift Detector — 知识卡漂移巡检")
    r1 = detect_card_drift(cards[0], valid)
    r2 = detect_card_drift(cards[1], valid)
    print(f"  -> {r1}")
    print(f"  -> {r2}")
    assert r1["severity"] == "HEALTHY"
    assert r2["severity"] == "CRITICAL_REPAIR" and len(r2["issues"]) == 3
    print("[✓] Knowledge Card Evidence Drift Detector 测试通过")


if __name__ == "__main__":
    run_demo()
```

---

## ④ 技能关联

- **上游协同**：[[Skill-Agent-Runtime-Guardrail-Least-Privilege]]（运行期拦截使用已过期/失效 Skill）
- **协同岗位**：`AGT-048`（知识工程）↔ `AGT-047`（知识图谱）↔ `AGT-005`（守衡，证据真实性抽审）
- **延伸参考**：[[Skill-Schema-Evolution-Data-Contract]]（结构化数据契约漂移检测）

---

## ⑤ 商业价值评估

- **适用优先级**：直接服务 `CVS-02`（`paper2skills` 自身知识供应链核心闭环）。
- **预期价值**：把人工偶发排查 `ps` 循环引用与断链升级为自动化持续巡检。
- **实施难度**：⭐⭐☆☆☆（直接读取 Vault Markdown 与 `skill_biz_map.yaml` 即可运行）。
