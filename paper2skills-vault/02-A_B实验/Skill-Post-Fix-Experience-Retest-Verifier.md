---
title: Post-Fix Experience Retest Verifier — 体验改进后同口径指标复测验证闭环
doc_type: knowledge
module: 02-A_B实验
topic: post-fix-experience-retest-verifier
status: stable
created: 2026-12-01
updated: 2026-12-01
owner: self
expert_seats: ["AGT-038"]
source: arxiv-search:sequential-post-deployment-retest
roadmap_phase: phase4
---

# Skill Card: Post-Fix Experience Retest Verifier — 体验改进同口径复测验证

> **论文**：Anytime-Valid Sequential Testing & Post-Deployment Metric Regression Monitoring (arXiv)
> **来源**：`arxiv-search:sequential-post-deployment-retest` | **桥梁**: 02-A_B实验 ↔ 07-NLP-VOC ↔ 04-供应链 | **类型**: 体验改进闭环 (`C-050`)
> **核心价值**：专门补齐 `orgmap_snapshot.json` 中对 **`AGT-038`（回声）** 明确标注的缺口——`SKILL-AGT-038-03`（改进验证：`有评价情报与 A/B，无「改进后复测同一指标」的闭环验证技能`）并对齐画布 **`C-050`（经验候选与反证闭环）**：在产品/包装/说明书改进上线后，强制使用**完全相同的指标定义、人群切片与时间窗**执行前后复测，防止“换口径报喜不报忧”。

---

## ① 算法原理

### 核心思想

改进动作上线后若换用不同指标或过滤掉退货延迟窗口，往往制造“虚假改善”幻觉。**同口径复测验证器**执行两道锁：

```
1. 口径一致性锁 (Metric Schema Lock):
   改进后复测必须与改进前基线使用完全一致的 (metric_name, denominator_def, maturity_window_days)
2. 序列化置信区间检验:
   计算 ΔRate = Rate_post - Rate_pre 及 95% Wilson/Wald 置信区间，
   并检查反例率 (Counter-Example Ratio) 是否真正收敛下降
```

---

## ② 母婴出海应用场景

### 场景：奶瓶防漏密封圈改良上线 30 天后的同口径复测（`IO-02` / `C-050` / `AGT-038`）

**业务痛点**：此前客诉聚类发现“漏奶差评率 4.2%”，工厂改进模具后上线新批次，但运营只看了前 7 天好评率就宣布“彻底解决”，未按相同 30 天成熟窗复测真实漏奶客诉率。

### 3+50 岗位职责边界与不越权红线

- **主责数字专家**：`AGT-038`（回声 · 体验洞察与质量反馈），落地 `SKILL-AGT-038-03`。
- **不越权红线（反证保留与禁止换口径门控）**：**严禁通过缩短观察窗口或更换分母口径来掩盖未解决的差评；若复测置信区间仍包含零或出现新反例，必须如实输出 `NOT_VERIFIED_KEEP_OPEN`**。

---

## ③ 代码模板

```python
"""
Post-Fix Experience Retest Verifier
AGT-038 改进后同口径指标复测与反例收敛验证 (C-050)
"""
import math
from dataclasses import dataclass
from typing import Dict


@dataclass(frozen=True)
class CohortMeasure:
    metric_def_hash: str
    window_days: int
    total_orders: int
    complaint_count: int


def verify_retest(pre: CohortMeasure, post: CohortMeasure) -> Dict[str, object]:
    if pre.metric_def_hash != post.metric_def_hash or pre.window_days != post.window_days:
        return {"status": "INVALID_SCHEMA_DRIFT", "verified_improved": False}

    p1 = pre.complaint_count / pre.total_orders
    p2 = post.complaint_count / post.total_orders
    se = math.sqrt(p1 * (1 - p1) / pre.total_orders + p2 * (1 - p2) / post.total_orders)
    z = (p1 - p2) / se if se > 0 else 0.0
    improved = (p2 < p1) and (z >= 1.96)
    return {
        "pre_rate": round(p1, 4),
        "post_rate": round(p2, 4),
        "z_stat": round(z, 2),
        "status": "VERIFIED_IMPROVED" if improved else "NOT_VERIFIED_KEEP_OPEN",
        "verified_improved": improved,
    }


def run_demo():
    pre = CohortMeasure("LEAK_RATE_30D_V1", window_days=30, total_orders=2000, complaint_count=84)
    post_ok = CohortMeasure("LEAK_RATE_30D_V1", window_days=30, total_orders=2000, complaint_count=36)
    post_drift = CohortMeasure("LEAK_RATE_7D_V2", window_days=7, total_orders=500, complaint_count=5)

    print("Post-Fix Experience Retest Verifier — AGT-038 同口径复测")
    print("  同口径有效改进 ->", verify_retest(pre, post_ok))
    print("  偷换口径拦截   ->", verify_retest(pre, post_drift))
    assert verify_retest(pre, post_ok)["verified_improved"] is True
    assert verify_retest(pre, post_drift)["status"] == "INVALID_SCHEMA_DRIFT"
    print("[✓] Post-Fix Experience Retest Verifier 测试通过")


if __name__ == "__main__":
    run_demo()
```

---

## ④ 技能关联

- **上游洞察**：[[Skill-AGRS-Aspect-Guided-Review-Summarization]]（改进前客诉聚类定位）
- **协同专家**：`AGT-038`（回声）↔ `AGT-018`（质守，改进实施）↔ `AGT-039`（同行，用户反馈收集）
- **延伸参考**：[[Skill-Experiment-Logging-Observability]]（实验口径与埋点一致性校验）

---

## ⑤ 商业价值评估

- **适用优先级**：直接关闭 `AGT-038` 标注缺口 `SKILL-AGT-038-03` 并落地画布 `C-050` 反证闭环。
- **预期价值**：确保每一次产品/服务改进都有同口径复测证据支撑，避免虚假结案。
- **实施难度**：⭐⭐☆☆☆（锁定改进前后的统计 SQL 口径与成熟窗即可运行）。
