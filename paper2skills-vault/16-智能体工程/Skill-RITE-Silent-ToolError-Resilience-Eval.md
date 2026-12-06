---
title: RITE Silent Tool Error Resilience — 静默工具错误把任务成功率腰斩，而你看不见
doc_type: knowledge
module: 16-智能体工程
topic: rite-silent-tool-error-resilience-eval
status: stable
created: 2026-12-08
updated: 2026-12-08
owner: self
source: arXiv:2610.27777
roadmap_phase: phase4
expert_seats:
  - AGT-047
---

# Skill Card: RITE — 返回 200 但内容是错的：静默工具错误比显性失败致命一个量级

> **论文**：RITE: Evaluating End-to-End Resilience to Silent Tool Errors in E-Commerce Agentic Systems (2026)
> **arXiv**：2610.27777 | **画布机制**: `C-051 集成与工具运行` | **席位**: `AGT-047`
> **反直觉来源**：电商 agent 工具调用的杀手不是报错——报错会被处理；而是**静默错误**：库存查询返回格式正确的陈旧数据、价格接口返回错位 SKU 的价格、物流接口返回他人运单。RITE 构造 167 个匹配单元×9 条电商工作流共 501 个实例（静默错误/正确值/显性失败三配对），10 个前沿 LLM 实测：**静默错误使任务成功率大致腰斩，且一致地比显性失败更难**。因为显性失败触发重试逻辑，静默错误直接被当事实消费。
> **业务桥**：系统集成与业务工具席（AGT-047 接桥）的集成质量观重构——接口监控的「成功率」统计口径里，静默错误被计为成功。

---

## ① 算法原理

### 核心思想

工具型 LLM agent 通过多步工具交互回答电商查询。现有评测无法在同一决策点对比不同 agent 面对同一静默错误的表现，也无法把静默错误与正确值/显性失败配对。RITE 的匹配单元设计使三者严格配对，隔离出「错误形态」本身的因果效应。

### 关键机制

- **三配对设计**：静默错误/正确值/显性失败在同一决策点配对，效应可归因。
- **167 匹配单元×9 工作流**：501 实例覆盖电商主链路。
- **结果一致性**：10 个 LLM 全部静默错误腰斩成功率——是结构现象而非个案。

### 关键数字

167 匹配单元/9 工作流/501 实例/10 LLM；静默错误大致腰斩任务成功率。

---

## ② 母婴出海应用案例

**AGT-047 接桥的静默错误防线**：母婴电商运营的 agent 化越深，静默错误的爆炸半径越大——库存同步延迟导致超卖、汇率接口错位导致报价亏损、变体映射错误导致发错货。操作规约：第一，**接口监控口径重构**——「成功率」必须拆分为：正确值率/显性失败率/静默错误疑似率，纯 HTTP 200 统计禁用；静默疑似检测手段包括跨源交叉校验（库存接口 vs 实物盘点抽样）、值域合理性（价格为负/为零/偏离均值 3σ）、时序新鲜度（数据时间戳超过 TTL 即降级）；第二，**关键路径交叉校验**——价格、库存、运费三类高危接口强制双源或缓存交叉验证，不一致即降级人工；第三，**静默错误演练**——季度 chaos drill：故意在测试环境注入静默错误（改库存数字但保持格式正确），观察 agent 链路是否发现——发现不了意味着生产环境正在裸奔；第四，**下游决策影响评估**——每个接口登记「静默错误的下游爆炸半径」（影响几个决策），半径大的接口校验等级上调。

---

## ③ 代码模板

```python
"""静默错误防线：监控口径三分、值域/时序检测、交叉校验、chaos 演练"""

def monitor_reclassify(records: list) -> dict:
    """HTTP 200 拆分：正确/显性失败/静默疑似"""
    correct = explicit = silent_suspect = 0
    for r in records:
        if r["status"] != 200:
            explicit += 1
        elif r.get("stale") or r.get("out_of_range") or r.get("cross_check_fail"):
            silent_suspect += 1
        else:
            correct += 1
    total = len(records)
    return {"correct_rate": round(correct/total, 4), "silent_suspect_rate": round(silent_suspect/total, 4),
            "rule": "纯 200 统计禁用——静默错误被计为成功"}

def value_freshness_check(data_timestamp_age_s: float, ttl_s: float) -> dict:
    """时序新鲜度：超 TTL 降级"""
    stale = data_timestamp_age_s > ttl_s
    return {"stale": stale, "action": "降级人工或拒绝服务" if stale else "可用"}

def chaos_drill(detected: bool) -> dict:
    """静默错误演练：发现不了=生产裸奔"""
    return {"detected": detected,
            "verdict": "防线有效" if detected else "生产环境正在裸奔——校验链补强"}

def blast_radius_register(api: str, downstream_decisions: int) -> dict:
    """爆炸半径定级"""
    level = "high" if downstream_decisions >= 3 else "standard"
    return {"api": api, "level": level,
            "rule": "半径大接口强制双源交叉校验" if level == "high" else "标准校验"}

# 场景 1：口径拆分
m = monitor_reclassify([
    {"status": 200}, {"status": 500}, {"status": 200, "stale": True}, {"status": 200, "cross_check_fail": True}])
assert m["silent_suspect_rate"] == 0.5 and m["correct_rate"] == 0.25

# 场景 2：TTL 降级
assert value_freshness_check(7200, 3600)["stale"]
assert not value_freshness_check(600, 3600)["stale"]

# 场景 3：演练
assert "裸奔" in chaos_drill(False)["verdict"]

# 场景 4：半径定级
b = blast_radius_register("inventory-sync", 4)
assert b["level"] == "high"
print(f"[✓] RITE 防线：静默疑似 {m['silent_suspect_rate']:.0%}、TTL 降级、chaos 演练、半径定级")
```


---

## ④ 技能关联

- 同席工具链：[Skill-ATAT-Trace-Driven-Toolset-Optimization](Skill-ATAT-Trace-Driven-Toolset-Optimization.md)、[Skill-BRIA-Branch-Inspect-Adopt-Tool-Library](Skill-BRIA-Branch-Inspect-Adopt-Tool-Library.md)——工具优化/采纳之后，静默错误是工具质量的暗面
- 静默失败同族：[Skill-ArrivalBench-Pipeline-Replay-Silent-Failure](../22-数据采集工程/Skill-ArrivalBench-Pipeline-Replay-Silent-Failure.md)——数据管道静默错误重放与接口静默错误的家族呼应
- 审计同族：[Skill-TaskLevel-Verification-Audit-Ready-Pipeline](Skill-TaskLevel-Verification-Audit-Ready-Pipeline.md)——验证嵌入流水线的同构纪律

---

## ⑤ 商业价值评估

| 维度 | 评估 |
|---|---|
| 落地难度 | 低——监控口径与交叉校验是配置级变更 |
| 效果杠杆 | 高——静默错误腰斩成功率有 10 模型一致性证据 |
| 风险点 | 交叉校验成本（按爆炸半径分级控制） |
| 母婴适配 | 库存/价格/变体高频同步场景，静默错误爆炸半径大 |
