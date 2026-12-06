---
title: ArrivalBench Pipeline Replay — 数据管道对抗重放静默失败审计
doc_type: knowledge
module: 22-数据采集工程
topic: arrivalbench-pipeline-replay-silent-failure
status: stable
created: 2026-12-07
updated: 2026-12-07
owner: self
source: arxiv:2610.02363
roadmap_phase: phase4
expert_seats:
  - AGT-046
---

# Skill Card: ArrivalBench — 重放审计揭穿数据管道静默错误

> **论文**：ArrivalBench: Agent-Generated Data Pipelines Are Correct Once and Wrong Under Time (2026)
> **arXiv**：2610.02363 | **画布机制**: `C-040 测量与事件质量` | **席位**: `AGT-046`
> **反直觉来源**：单次执行评分认证 86-100% 合格的管道，对抗性重放下 7.0-79.2% 是静默错误——崩溃是团队监控能看见的，错表不能；「跑通一次」与「时间上正确」是完全不同的两件事。
> **业务桥**：数据工程席（AGT-046）的管道验收标准升级；母婴订单/库存/会员管道的迟到重复乱序是日常而非异常。

---

## ① 算法原理

### 核心思想

agent 生成的数据管道普遍用「跑一次快照」评分——这测不出时间维度的正确性。ArrivalBench 改为**对抗性但可重放的投递调度**（迟到、重复、乱序、重试记录）下重新执行管道产物，要求终态等于完整日志的批重算。oracle 设计精妙：因为是重算而非分类，**错表与崩溃是两种不同判决**——崩溃监控可见，错表静默。40 个任务实测 11 个模型：单次评分认证 86-100%（11 家中 10 家 ≥97.9%），重放后静默失败率 7.0-79.2%——十一倍差距。

### 关键机制

- **幂等性是最弱轴**：每个模型都是幂等危害比排序危害失败更多——exactly-once 语义是最难做对的。
- **干预可能搬迁而非消除失败**：危害警告把某模型静默失败从 48.2% 降到 10.5%，但崩溃率从 9.0% 升到 37.0%——总失败仅从 51.0% 改善到 44.0%。
- **重算 oracle**：终态必须等于全量日志批重算——不容忍「看起来差不多」。

### 关键数字

11 模型 8 机构、40 任务：认证率 86-100% vs 静默错误 7.0-79.2%；所有 11 个臂独立重跑，比率漂移至多 5.9 点——结论可复现。

---

## ② 母婴出海应用案例

**数据工程与质量席（AGT-046 清源）的管道验收革命**：母婴数据管道天然活在对抗性调度里——大促订单洪峰的迟到写入、海外仓库存回传的重复报文、跨境支付回调的乱序到达、ERP 重试机制的重复记录。落地三层：第一，**验收标准升级**——所有 agent 生成或人工编写的管道，验收必须通过对抗重放测试而非单次跑通；第二，**幂等性专项审计**——订单去重键、库存扣减幂等、积分入账防重是三大高危面；第三，**错表与崩溃分账监控**——静默错表需要重算对账机制兜底，崩溃告警不能代表数据健康。席位红线：验收报告必须区分「崩溃」与「静默错误」两类失败，混报即不合格；大促前必须对核心管道（订单/库存/会员）跑重放压测；危害警告类 prompt 补丁不算修复——它可能只是把静默错误搬迁成崩溃。

---

## ③ 代码模板

```python
"""ArrivalBench 验收门禁：重放强制、崩溃/静默分账、幂等专项、补丁搬迁检测"""

def acceptance_verdict(single_pass: bool, replay_silent_bad: bool, replay_crash: bool) -> dict:
    """单次跑通不算数，重放才是验收"""
    if replay_silent_bad:
        return {"accept": False, "class": "silent-wrong",
                "reason": "对抗重放静默错误——错表监控不可见，最高危"}
    if replay_crash:
        return {"accept": False, "class": "crash", "reason": "重放崩溃——可见但仍不合格"}
    if not single_pass:
        return {"accept": False, "class": "single-fail", "reason": "单次都未通过"}
    return {"accept": True}

def idempotency_audit(pipeline: dict) -> dict:
    checks = {"order_dedup_key": pipeline.get("dedup_key"),
              "inventory_decrement_once": pipeline.get("exactly_once_inventory"),
              "points_credit_guard": pipeline.get("points_idempotent")}
    missing = [k for k, v in checks.items() if not v]
    return {"pass": not missing, "missing": missing}

def failure_relocation_detect(before: dict, after: dict) -> dict:
    """危害警告可能只是搬迁失败而非消除"""
    silent_drop = before["silent"] - after["silent"]
    crash_rise = after["crash"] - before["crash"]
    allin_gain = (before["silent"] + before["crash"]) - (after["silent"] + after["crash"])
    relocated = silent_drop > 0.1 and crash_rise > 0.5 * silent_drop
    return {"relocated": relocated, "allin_gain": round(allin_gain, 3),
            "verdict": "伪修复" if relocated and allin_gain < 0.1 else "真改善"}

v = acceptance_verdict(True, True, False)
assert not v["accept"] and v["class"] == "silent-wrong"
v2 = acceptance_verdict(True, False, False)
assert v2["accept"]

p = {"dedup_key": True, "exactly_once_inventory": False, "points_idempotent": True}
a = idempotency_audit(p)
assert not a["pass"] and "inventory_decrement_once" in a["missing"]

r = failure_relocation_detect({"silent": 0.482, "crash": 0.090}, {"silent": 0.105, "crash": 0.370})
assert r["relocated"], "48.2→10.5 静默换 9→37 崩溃应检出搬迁"
assert abs(r["allin_gain"] - 0.097) < 0.01
print(f"[✓] ArrivalBench 门禁：静默错误一票否决、幂等缺失检出、"
      f"失败搬迁判定={r['verdict']}（all-in 仅改善 {r['allin_gain']}）")
```

---

## ④ 技能关联

- 数据质量配对：[Skill-Enterprise-Analytics-Asset-Flywheel](../09-DataAgent-LLM/Skill-Enterprise-Analytics-Asset-Flywheel.md)——分析资产飞轮依赖管道层正确性兜底
- 对账哲学呼应：[Skill-TwoLedger-Agentic-Cost-Reconciliation](../21-合规决策/Skill-TwoLedger-Agentic-Cost-Reconciliation.md)——重算 oracle 与双账本对账的「重算而非分类」同源
- 买家长程仿真参照：[Skill-Clickstream-Persona-Pipeline](Skill-Clickstream-Persona-Pipeline.md)——点击流管道是重放审计的首要对象

---

## ⑤ 商业价值评估

| 维度 | 评估 |
|---|---|
| 落地难度 | 低-中——40 任务开源，重放 harness 可移植到自有管道 |
| 效果杠杆 | 高——静默错表是数据团队最贵的事故类别 |
| 风险点 | 重放环境构建成本；「伪修复」识别需要分账监控配套 |
| 母婴适配 | 大促洪峰+跨境回调+ERP 重试三重组，管道对抗性是日常 |
