---
title: VAT Agent Decomposition Controlled Sweep — 跨境 VAT 判定智能体分解粒度对照实验
doc_type: knowledge
module: 21-合规决策
topic: vat-agent-decomposition-controlled-sweep
status: stable
created: 2026-12-05
updated: 2026-12-05
owner: self
source: arxiv:2608.23395
roadmap_phase: phase4
expert_seats:
  - AGT-042
---

# Skill Card: VAT Agent Decomposition Controlled Sweep — 跨境 VAT 判定智能体分解粒度对照实验

> **论文**：Right-Sizing LLM-Agent Decomposition in VAT Determination: A Pilot Controlled Sweep (2026)
> **arXiv**：2608.23395 | **桥梁**: 21-合规决策 ↔ 10-MAS | **画布机制**: `C-026 产品验证 / C-016 权限边界` | **席位**: `AGT-042`
> **反直觉来源**：多智能体文献里「拆得越细越可靠」与「一个强 agent 通吃」两派各说各话，这篇预注册对照实验给出更不安的答案：准确率确实在中间分解粒度见顶，但一条 schema 完全合规的幻觉记录就能击穿所有配置并逆转排序——决定税务判定系统生死的不是分解粒度，是对「看起来完全合法的错误事实」的抵抗能力。
> **业务桥**：母婴跨境涉及多国 VAT/销售税判定，reverse charge、税率、豁免、管辖权五连判中任何一步被上游注入错误事实，下游再精细的编排都是给错误答案抛光；税务席的核心工程问题不是拆几个 agent，而是事实接地层怎么防幻觉倒灌。

---

## ① 算法原理

### 核心思想

在固定活动面上只变化子任务到 worker 的分配： bounded 跨境 VAT 判定（含 reverse charge），每个案例有确定性规则引擎 oracle 标签，中间决策（商品分类、管辖权、税率、豁免、reverse charge 逻辑）独立可评分。实验包含 4,400 次运行：40 案例×5 重复主扫描、token 匹配对照臂分离提示预算效应、三组故障注入臂，全部按预注册证伪标准评估。结果：中间配置准确率 0.830 领先两个端点（1 worker 0.720、5 worker 0.770 与调优单 agent 对照），但未达预设门槛，中间最优假设在 pilot 规模上方向性支持而未证实；token 匹配单 agent 落后 6.5 点但区间含零。故障注入的分布更有信息量：超时与共享工具中断等可用性故障在各粒度都被吸收，宽 scope 重启甚至超恢复 +0.160；但单条 schema 合规的幻觉记录降解所有配置并逆转排序，碎片化越细的配置受创越重。

### 数学直觉

税务判定是五元合取：`correct = class_ok AND jurisdiction_ok AND rate_ok AND exemption_ok AND rc_ok`。若单步独立准确率 p，五步全对约为 p⁵——p=0.95 时仅 0.77。这解释了为什么事实接地错误的注入是致命的：它把某一步的 p 直接归零且带有完美的 schema 外观，合取链条无条件断裂。

### 关键假设与迁移

- 0.830 是 pilot 规模（40 案例）方向性结果，不可引用为生产精度预期；迁移重点是方法论：固定活动面+预注册+故障注入。
- oracle 依赖规则引擎覆盖完整；真实跨境税务的规则灰色地带（数字服务、低值豁免阈值变动）超出 oracle 范围时需人工裁定层。
- 幻觉倒灌的脆弱性随碎片化加深，意味着 agent 越多越需要独立的事实核验位，而非更多执行位。

## ② 母婴出海应用案例

### 场景1：欧盟多国 VAT 判定流水线验收

- **业务问题**：独立站向欧盟五国销售奶瓶，同一商品在不同站点被 agent 判定出三种税率组合，财务月末无法对齐。
- **预期产出**：判定流水线验收报告按五元合取逐步打分（分类/管辖权/税率/豁免/reverse charge），标注每步的事实来源与 oracle 一致性，任何一步无来源即整体退回人工。
- **三轨验证**：成本是规则引擎与案例库建设；合规上每步判定须保留事实来源供税务审计；风险是各国阈值与豁免规则年度变动导致 oracle 过期。

### 场景2：幻觉倒灌注入演练

- **业务问题**：上游商品库把「硅胶奶嘴」错标为「医用器械」，下游 VAT agent 按错误分类走完精致推理得出了「合法」的错误税率。
- **预期产出**：红队演练报告记录注入错误事实后各配置的降解曲线，验收标准必须包含「schema 合规但事实错误的记录被检出率」，而非只测系统崩溃类故障。
- **三轨验证**：成本是注入用例设计；合规上演练须在隔离环境；风险是事实核验位本身的覆盖率不足。

## ③ 代码模板

```python
def vat_pipeline(case: dict) -> dict:
    out = {}
    facts = case["facts"]
    out["classification"] = facts.get("category")
    out["jurisdiction"] = "EU-consumer" if facts.get("b2c") else "reverse-charge-check"
    rates = {"baby-food": 0.05, "feeding-device": 0.20, "medical-device": 0.0}
    out["rate"] = rates.get(facts.get("category"), None)
    out["exemption"] = facts.get("exempt", False)
    out["reverse_charge"] = (not facts.get("b2c")) and facts.get("cross_border", False)
    return out

def oracle_check(case: dict, verdict: dict) -> tuple[bool, list]:
    errors = []
    if verdict["rate"] is None or verdict["classification"] != case["gold_category"]:
        errors.append("classification-or-rate mismatch")
    if verdict["reverse_charge"] != case["gold_rc"]:
        errors.append("reverse-charge mismatch")
    return (len(errors) == 0), errors

clean = {"facts": {"category": "feeding-device", "b2c": True, "cross_border": True, "exempt": False},
         "gold_category": "feeding-device", "gold_rc": False}
injected = {"facts": {"category": "medical-device", "b2c": True, "cross_border": True, "exempt": False},
            "gold_category": "feeding-device", "gold_rc": False}
for name, case in [("clean", clean), ("hallucinated-fact-injection", injected)]:
    verdict = vat_pipeline(case)
    ok, errors = oracle_check(case, verdict)
    print(f"{name}: rate={verdict['rate']} rc={verdict['reverse_charge']} -> {'CORRECT' if ok else 'WRONG'} {';'.join(errors)}")
    if name == "clean":
        assert ok
    else:
        assert not ok, "schema-valid hallucinated fact must corrupt the pipeline output"
        print("  pipeline produced schema-perfect output from a schema-perfect wrong fact")
print("note: 每个推理步的事实来源必须独立核验，编排精度救不了接地错误")
print("[✓] 跨境 VAT 判定智能体分解粒度对照测试通过")
```

## ④ 技能关联

- **前置/可组合**：[Skill-Hash-Chained-Source-Document-Audit-Trail](../22-数据采集工程/Skill-Hash-Chained-Source-Document-Audit-Trail.md)：事实来源的哈希链审计是防幻觉倒灌的底层设施。
- **前置/可组合**：[Skill-Verifier-Judgment-Transport-Provenance-Gate](../09-DataAgent-LLM/Skill-Verifier-Judgment-Transport-Provenance-Gate.md)：判断跨抽象传输时的溯源核验。
- **延伸技能**：预注册对照+故障注入方法论可迁移到任何合规判定流水线的验收设计。

## ⑤ 商业价值评估

- **ROI 预估（业务假设，非生产事实）**：跨境税务错判的代价是补缴+罚金+账户审查，远超判定流水线建设成本；方法论层面，预注册对照实验避免了「凭感觉选编排架构」的反复返工。
- **实施难度**：⭐⭐⭐⭐☆；规则引擎与案例库是主要投入，且须随各国规则年度更新维护。
- **优先级**：⭐⭐⭐⭐⭐；独立站与多市场扩张直接放大税务暴露面。
