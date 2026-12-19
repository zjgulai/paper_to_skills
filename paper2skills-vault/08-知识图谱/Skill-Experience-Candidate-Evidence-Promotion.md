---
doc_type: skill-card
module: 08-知识图谱
topic: 经营反馈经验候选与证据隔离晋升
title: Skill-Experience-Candidate-Evidence-Promotion
domain: 08-知识图谱
expert_seats: ["AGT-048", "MGT-002"]
tags: [experience-candidate, knowledge-governance, provenance, c-050, c-051, agt-048, mgt-002]
source: arxiv:2607.02579
created: 2026-12-01
roadmap_phase: phase4
---

# 经营反馈经验候选与证据隔离晋升（Experience Candidate & Evidence-Gated Promotion）

> **归属数字专家**：`AGT-048`（积知 · 知识技能与 Playbook 治理） / `MGT-002`（地利 · 首席增长官） | **画布定位**：`C-050` 经营反馈与经验候选 · `C-051` 共用知识整理与维护

## ① 算法原理

三宝画布 `C-050` 与 `C-051` 强调：**“候选与正式知识分开；原始知识与来源仍可追溯；每次成功、失败或未知都可能带来候选；按用途评估，不等待全部结案。”** 若直接把单次爆款广告或局部促销经验写入正式 Playbook，极易发生 **“伪晋升（False Promotion）”** 与 **“来源洗白（Provenance Laundering）”**。

参考智能体记忆写入治理 **GovMem**（`arXiv:2607.02579`）与来源防火墙（`arXiv:2607.29167`），本 Skill 对每一条经营反馈经验候选执行三道晋升门禁：
1. **来源与情境锁定（Provenance & Context Lock）**：必须绑定原始站点、类目、时间窗口与可追溯单据 ID，保留原证据有效范围，禁止去情境化泛化。
2. **去相关独立证据计数（Decorrelated Support Count）**：同一批相关联的重复执行轨迹只计为 1 次独立支持；晋升为正式规则需满足独立样本数 $N_{\text{ind}} \ge N_{\min}$。
3. **反证检索与人工审定隔离**：若存在反例（Counterevidence）比例超过阈值或来源置信度不足，候选保持 `CANDIDATE_QUARANTINE` 或 `NEEDS_REVIEW`，绝不自动覆盖正式知识。

## ② 母婴出海应用场景

1. **Amazon 与独立站大促打法经验沉淀**：将“Prime Day 某站点的限时折扣+达人视频组合”先记为 `C-050` 经验候选并锁定类目与客单价范围，经跨月份/跨站点独立复现且无严重反例后，才晋升入 `C-051` 正式 Playbook。
2. **局部失败与异常复盘不等待全案结案**：在新品试销期发现某渠道材质认知偏差时，立即局部提交候选条目供研发与运营参考，同时保留未完责任与反证追踪。
3. **防止单一爆单经验误导全品类**：通过去相关支持度与反证比率门禁，阻止把单一季度的偶然流量红利误写为全公司通用规则。

## ③ 代码模板

```python
from typing import Dict, List


def evaluate_experience_promotion(
    candidate_id: str,
    provenance_refs: List[str],
    independent_campaigns: List[str],
    counterevidence_count: int,
    context_scope: Dict[str, str],
    min_independent_campaigns: int = 3,
    max_counter_ratio: float = 0.25,
) -> Dict[str, object]:
    """执行 C-050 经验候选向 C-051 正式知识的隔离晋升判定."""
    unique_campaigns = sorted(set(independent_campaigns))
    n_ind = len(unique_campaigns)
    has_provenance = len(provenance_refs) > 0 and bool(context_scope.get("market"))
    counter_ratio = round(counterevidence_count / max(n_ind + counterevidence_count, 1), 4)

    if not has_provenance:
        status = "REJECT_MISSING_PROVENANCE"
    elif n_ind >= min_independent_campaigns and counter_ratio <= max_counter_ratio:
        status = "PROMOTE_TO_CANONICAL_KB"
    elif counter_ratio > max_counter_ratio:
        status = "HOLD_CONTESTED_COUNTEREVIDENCE"
    else:
        status = "KEEP_IN_CANDIDATE_POOL"

    return {
        "candidate_id": candidate_id,
        "independent_support": n_ind,
        "counter_ratio": counter_ratio,
        "status": status,
    }


if __name__ == "__main__":
    promote = evaluate_experience_promotion(
        "EXP-2026-001", ["ORD-101", "ADS-205"],
        ["camp-us-q1", "camp-de-q2", "camp-uk-q3"],
        counterevidence_count=0,
        context_scope={"market": "US/EU", "category": "stroller"},
    )
    assert promote["status"] == "PROMOTE_TO_CANONICAL_KB"

    keep = evaluate_experience_promotion(
        "EXP-2026-002", ["ADS-999"],
        ["camp-us-q1"],
        counterevidence_count=0,
        context_scope={"market": "US", "category": "warmer"},
    )
    assert keep["status"] == "KEEP_IN_CANDIDATE_POOL"

    contested = evaluate_experience_promotion(
        "EXP-2026-003", ["ADS-888"],
        ["camp-us-q1", "camp-us-q2", "camp-ca-q2"],
        counterevidence_count=2,
        context_scope={"market": "NA", "category": "monitor"},
    )
    assert contested["status"] == "HOLD_CONTESTED_COUNTEREVIDENCE"
    print(f"[✓] 经营经验候选与证据隔离晋升测试通过: promote={promote['status']} contested={contested['status']}")
```

## ④ 技能关联

- **规则下沉与增长组合**：全局增长组合与规则下沉（`MGT-002`）
- **独立复核与反证**：[Skill-Conflict-Of-Interest-Sampling-Audit](../21-合规决策/Skill-Conflict-Of-Interest-Sampling-Audit.md)
- **候选隔离前置**：[[Skill-Experience-Candidate-Isolation-Quarantine-Workflow]] — 晋升门禁前先隔离审查，同属 C-050 链路

## ⑤ 商业价值评估

- **避免知识库污染**：把“未经多轮复现的局部灵感”与“经过证据核验的正式标准”物理隔离，防止错误经验在团队内放大。
- **加速跨市场经验迁移**：保留原情境边界与出处链接，使德国站或英国站在复用美国站经验时能快速判断适用前提。
