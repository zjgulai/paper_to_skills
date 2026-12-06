---
title: GEO Manipulation Persuasion Defense — 说服结构操纵检测与降级防御
doc_type: knowledge
module: 19-风控反欺诈
topic: geo-manipulation-persuasion-defense
status: stable
created: 2026-12-07
updated: 2026-12-07
owner: self
source: arxiv:2605.21948
roadmap_phase: phase4
expert_seats:
  - AGT-022
  - AGT-029
---

# Skill Card: SCI-Defense — GEO 说服结构操纵防御

> **论文**：SCI-Defense: Detecting Persuasion-Structured Manipulation of LLM-Based Ranking in Generative Engines (2026)
> **arXiv**：2605.21948 | **画布机制**: `C-026 产品验证` | **席位**: `AGT-022`, `AGT-029`
> **反直觉来源**：操纵的本质是说服结构而非语言表面——流畅的操纵内容不缺自然性；降级留痕优于无差别改写，诚实商品误伤从 4.5% 降到 0.6%。
> **业务桥**：母婴类目焦虑营销高发，对内发布前扫描+对外竞品举证双面落地；稀缺/权威宣称有合规含义。

---

## ① 算法原理

### 核心思想

GEO（生成引擎优化）重塑了卖家争夺 LLM 生成排名可见性的竞争——卖家在可控内容中嵌入说服性论证操纵排名。既有防御要么检测有害意图/不自然语言（流畅 GEO 内容恰恰不缺），要么改写全部候选（无差别伤害诚实 listing）。SCI-Defense 的关键洞察：操纵的本质是**说服结构**而非语言表面。框架让 LLM 裁判对五种说服装置评分（权威、社会证明、稀缺紧迫、比较宣称、叙事目的性），辅以两个轻量门（非自然字符串+虚高相关性），**标记候选被降级而非改写**，每个标记带触发 criterion 的完整记录。

### 关键机制

- **降级不改写**：改写会改变合法 listing 且无法指认操纵者；降级+留痕保留了归责与申诉的可能。
- **对照实验优势**：paraphrasing/truncation 防御把 4.0-4.5% 诚实商品挤出前三，SCI-Defense 仅 **0.6%**。

### 关键数字

**1152 个**优化 CORE 攻击（6 个 Amazon 品类+6 个 MS MARCO 域）上：检测推理攻击 **89.6%**、评论攻击 **96.2%**，误报率 **1.2%**，阻断 **96.1%** 把目标推入前三的攻击。

---

## ② 母婴出海应用案例

**Amazon 运营席（AGT-022）与品牌战略席（AGT-029）的双面镜**：母婴类目是 GEO 操纵重灾区——「儿科医生推荐」「10 万妈妈的选择」「仅剩 3 件」这类说服装置在竞品 listing 泛滥；同时，自家运营也可能在 SEO 顾问怂恿下越界。SCI-Defense 范式双面落地：对外，监控类目头部 listing 的说服装置密度，识别操纵性竞品并向平台举证；对内，发布前扫描自家 listing，说服装置评分超阈值的内容打回重写。席位红线：**稀缺紧迫与权威宣称在母婴品类有特殊的合规含义**——「仅剩 X 件」必须与库存系统实时一致（虚假稀缺违反 FTC/平台规则），「医生推荐」类权威宣称无论是否提升排名都需要实证文件；用本框架攻击竞品前必须先通过自家合规扫描，双重标准会把品牌拖入舆论反击。

---

## ③ 代码模板

```python
"""SCI-Defense 说服装置检测：降级留痕、诚实品保护、母婴宣称特殊含义"""

DEVICES = ["authority", "social_proof", "scarcity", "comparative", "narrative"]

def score_persuasion(text: str) -> dict:
    """五说服装置评分（简化规则模拟）"""
    signals = {
        "authority": ["医生推荐", "专家", "认证"],
        "social_proof": ["妈妈的选择", "万人", "销量第一"],
        "scarcity": ["仅剩", "限时", "最后"],
        "comparative": ["比普通", "远超", "最安全"],
        "narrative": ["故事", "为了宝宝"],
    }
    return {d: sum(1 for s in signals[d] if s in text) for d in DEVICES}

def defense_verdict(scores: dict, threshold: int = 2) -> dict:
    """跨装置联合计数：单装置偶发是修辞，多装置联合才是操纵签名"""
    flagged = [d for d, s in scores.items() if s >= 1]
    if len(flagged) >= threshold:
        return {"action": "demote", "flagged": flagged,
                "record": "降级+留痕，不改写原文"}  # 归责与申诉可能
    return {"action": "pass"}

def maternal_claim_gate(text: str, inventory_synced: bool, evidence_on_file: bool) -> dict:
    """母婴特殊红线：稀缺与权威宣称的合规含义"""
    violations = []
    if ("仅剩" in text or "限时" in text) and not inventory_synced:
        violations.append("虚假稀缺：未与库存系统实时一致")
    if "医生推荐" in text and not evidence_on_file:
        violations.append("权威宣称无实证文件")
    return {"violations": violations, "compliant": len(violations) == 0}

honest = "食品级硅胶材质，可机洗，六个月以上适用"
manipulated = "儿科医生推荐！10万妈妈的选择！仅剩3件！比普通奶瓶最安全！"
s1 = score_persuasion(honest)
s2 = score_persuasion(manipulated)
v1 = defense_verdict(s1)
v2 = defense_verdict(s2)
assert v1["action"] == "pass", "诚实 listing 不得误伤"
assert v2["action"] == "demote" and len(v2["flagged"]) >= 3, "操纵内容必须多装置检出"

g = maternal_claim_gate(manipulated, inventory_synced=False, evidence_on_file=False)
assert len(g["violations"]) == 2, "虚假稀缺+无实证权威双违规"
print(f"[✓] SCI-Defense：诚实品放行、操纵品 {len(v2['flagged'])} 装置降级留痕，"
      f"母婴稀缺/权威双违规检出——{len(g['violations'])} 项")
```

---

## ④ 技能关联

- 攻防对：[Skill-Globe-Listing-Behavior-Handbook-Evolution](../06-增长模型/Skill-Globe-Listing-Behavior-Handbook-Evolution.md)——Globe 优化进化必须过本卡合规扫描
- 诚信治理：[Skill-Merchant-Listing-Honesty-Reputation-Penalty](Skill-Merchant-Listing-Honesty-Reputation-Penalty.md)——listing 不诚实的信誉惩罚后端
- 宣称证据：[Skill-TaskLevel-Verification-Audit-Ready-Pipeline](../16-智能体工程/Skill-TaskLevel-Verification-Audit-Ready-Pipeline.md)——权威宣称的实证文件绑定

---

## ⑤ 商业价值评估

| 维度 | 评估 |
|---|---|
| 落地难度 | 低-中——评分器+门禁逻辑工程简单，阈值需品类校准 |
| 效果杠杆 | 中-高——对内防合规事故，对外识别操纵竞品 |
| 风险点 | 说服与合规的边界判定需法律会审；误判诚实品的申诉通道 |
| 母婴适配 | 焦虑营销高发品类，双面镜价值直接 |

