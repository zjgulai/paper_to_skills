---
title: Context-Aware Capability Drift Detection — 上下文感知能力漂移检测
doc_type: knowledge
module: 12-ML基础
topic: context-aware-capability-drift-detection
status: stable
created: 2026-12-05
updated: 2026-12-05
owner: self
source: arxiv:2203.08644
roadmap_phase: phase4
expert_seats:
  - AGT-048
  - MGT-003
---

# Skill Card: Context-Aware Capability Drift Detection — 上下文感知能力漂移检测

> **论文**：Context-Aware Drift Detection (2022)
> **arXiv**：2203.08644 | **桥梁**: 12-ML基础 ↔ 16-智能体工程 | **画布机制**: `C-055 使用监控` | **席位**: `AGT-048`, `MGT-003`
> **反直觉来源**：分布变化本身不一定是漂移；季节、流量结构、市场 mix 改变时，应该检测“同一上下文内的条件分布变化”，否则会误报或漏报。
> **业务桥**：母婴跨境 Skill/Agent 能力监控不能只看总成功率，要按市场、品类、任务类型分层识别真实能力退化。

---

## ① 算法原理

### 核心思想

传统漂移检测比较历史样本与近期样本的整体分布；上下文感知方法先控制允许变化的上下文变量，再比较条件分布。用于能力监控时，不因“大促任务占比上升”误报 Skill 退化，也不因流量结构掩盖某类任务真实退化。

### 数学直觉

设参考期结果为 `Y0`、近期结果为 `Y1`，上下文为 `C`。不是检验 `P(Y0) ≠ P(Y1)`，而是检验：

`P(Y0 | C=c) ≠ P(Y1 | C=c)`

实现上可按上下文分层计算成功率差 `Δc = p1c - p0c`，再用层样本量与业务成本加权。若负向差异超过阈值且最小样本量满足，则输出 `DRIFT`；否则输出 `WATCH` 或 `STABLE`。

### 关键假设与迁移

- 上下文变量必须允许变化且可观测，例如市场、品类、任务类型、流量来源。
- 分层后样本量会变小，必须设最小样本阈值，避免在小噪声上过度反应。
- 思想来自因果推断启发的条件漂移检测，迁移到组织能力监控可区分“环境变了”和“能力真的退化”。

## ② 母婴出海应用案例

### 场景1：母婴客服回复 Skill 使用监控

- **业务问题**：黑五期间英语咨询占比上升，整体首响成功率下降，但同语言同问题类型内并未退化；如果只看总体会误判 Skill 失效。
- **数据要求**：任务类型、市场语言、日期窗口、成功标记、人工接管原因。
- **预期产出**：按上下文分层输出稳定/预警/漂移，并列出贡献最大的层。
- **三轨验证**：成本是日志字段治理；合规上避免误触发大规模停用；风险是分层过细导致样本稀疏，需要合并上下文桶。

### 场景2：广告投放诊断 Agent 能力监控

- **业务问题**：TikTok 流量增长后，广告诊断 Agent 在 Amazon 搜索广告上仍稳定，但在 TikTok 素材疲劳诊断上错误率上升。
- **数据要求**：渠道、广告类型、诊断建议、实际 ROAS 变化、人工复核结论。
- **预期产出**：只对 TikTok 素材疲劳上下文触发漂移，并进入知识变更评审。
- **三轨验证**：成本是结果回传延迟；合规上避免错误自动调预算；风险是把市场波动误判为能力漂移，需结合上下文控制。

## ③ 代码模板

```python
def layer_stats(rows, key):
    out = {}
    for r in rows:
        bucket = tuple(r[k] for k in key)
        a = out.setdefault(bucket, [0, 0])
        a[0] += int(r["success"])
        a[1] += 1
    return out

def detect(reference, recent, keys=("market", "task_type"), min_n=8, threshold=-0.15):
    ref = layer_stats(reference, keys)
    cur = layer_stats(recent, keys)
    findings = []
    for bucket, (s1, n1) in sorted(cur.items()):
        s0, n0 = ref.get(bucket, (0, 0))
        if n0 < min_n or n1 < min_n:
            verdict = "WATCH"
            delta = 0.0
        else:
            delta = s1 / n1 - s0 / n0
            verdict = "DRIFT" if delta <= threshold else "STABLE"
        findings.append((bucket, round(delta, 3), verdict, n0, n1))
    return findings

keys = ("market", "task_type")
ref = [
    {"market":"US","task_type":"billing","success":1}, {"market":"US","task_type":"billing","success":1},
    {"market":"US","task_type":"billing","success":1}, {"market":"US","task_type":"billing","success":0},
    {"market":"US","task_type":"billing","success":1}, {"market":"US","task_type":"billing","success":1},
    {"market":"US","task_type":"billing","success":1}, {"market":"US","task_type":"billing","success":1},
]
cur = [
    {"market":"US","task_type":"billing","success":0}, {"market":"US","task_type":"billing","success":0},
    {"market":"US","task_type":"billing","success":1}, {"market":"US","task_type":"billing","success":0},
    {"market":"US","task_type":"billing","success":0}, {"market":"US","task_type":"billing","success":1},
    {"market":"US","task_type":"billing","success":0}, {"market":"US","task_type":"billing","success":0},
]
res = detect(ref, cur, keys, min_n=8, threshold=-0.15)
assert res[0][2] == "DRIFT"
for bucket, delta, verdict, n0, n1 in res:
    print(f"{bucket}: delta={delta} verdict={verdict} n={n0}->{n1}")
print("[✓] 上下文感知能力漂移检测测试通过")
```

## ④ 技能关联

- **前置技能**：[Skill-Capability-Lifecycle-Drift-Audit-State-Machine](../21-合规决策/Skill-Capability-Lifecycle-Drift-Audit-State-Machine.md)：提供生命周期状态，本卡补足上下文感知检测方法。
- **可组合**：[Skill-Requirement-Change-Impact-Propagation-Review](../08-知识图谱/Skill-Requirement-Change-Impact-Propagation-Review.md)：漂移确认后进入变更影响评审。
- **延伸技能**：可接入 Skill 调用遥测，形成每日 `C-055` 监控报告。

## ⑤ 商业价值评估

- **ROI 预估（业务假设，非生产事实）**：若每月减少 2 次误停用或漏停用，每次避免 3–5 小时排查与业务损失，可节省 6–10 人时/月；更重要是降低错误自动化扩散。
- **实施难度**：⭐⭐⭐☆☆；需要统一遥测字段和结果回传。
- **优先级**：⭐⭐⭐⭐⭐；`C-055` 是能力闭环中最薄弱的运行证据入口。
