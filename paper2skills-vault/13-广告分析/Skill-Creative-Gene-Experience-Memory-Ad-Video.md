---
title: Creative-Gene Experience-Memory Ad Video — 创意基因驱动与经验自进化的广告视频生产
doc_type: knowledge
module: 13-广告分析
topic: creative-gene-experience-memory-video
status: stable
created: 2026-12-05
updated: 2026-12-05
owner: self
source: arxiv:2611.22418
roadmap_phase: phase4
expert_seats:
  - AGT-032
  - AGT-031
---

# Skill Card: Creative-Gene Ad Video — 创意基因+经验记忆的广告视频生产

> **论文**：CutAgent: Creative-Gene-Driven Planning and Experience-Guided Self-Refinement for High-CTR E-commerce Advertising Video Creation (2026)
> **arXiv**：2611.22418 | **画布机制**: `C-026 产品验证` | **席位**: `AGT-032`, `AGT-031`
> **反直觉来源**：创意失败经验的结构化复用比生成能力本身更稀缺——CutAgent 把「失败-修正对」做成可按类目-基因检索的长期记忆，生产系统在使用中变聪明而不是每次从零犯错；线上 CTR 2.21% 为类目最高。
> **业务桥**：母婴类目创意基因天然存在（碰撞测试/防胀气/人体工学叙事）；基因库审批与经验抽检是防焦虑营销的红线。

---

## ① 算法原理

### 核心思想

电商广告视频创作需要高层创意规划与可靠多模态生产兼备，但既有方法把商品属性直接映射到脚本/剪辑决策，**没有显式建模广告策略、叙事结构与制作风格**，且无法复用过往失败经验。CutAgent 提出双 agent 框架把创作形式化为 Plan–Execute–Self-Evolve 过程：GeneAgent 把多模态商品输入（文本属性+商品图）映射为**创意基因**（creative gene——指定叙事单元与制作规则的结构化表示），VideoAgent 在基因指导下按「类目-基因」双键从长期记忆检索失败-修正经验作为分镜规划约束，协调素材检索、旁白、字幕、音乐与时间线渲染；独立反思环诊断质量缺陷、修订缺陷决策并把验证过的修正写回记忆。

### 关键机制

- **创意基因作为桥梁**：连接商品理解与视频生产的中间表征，使策略显式可学——CutAgent-70K 数据集（约 70K 样本：商品属性/图、反提取创意基因、清洗片段池、真实 CTR）支撑高 CTR 监督微调+CTR 引导 GRPO。
- **经验记忆自进化**：失败-修正对被结构化检索复用，生产系统在使用中变聪明而非每次从零犯错。

### 关键数字

CutAgent-Eval 上超越代表性基线，取得**最高在线 CTR 2.21%**；消融显示 SFT→+Reflection→+GRPO 逐级增益。

---

## ② 母婴出海应用案例

**视觉素材席（AGT-031）与效果广告席（AGT-032）的创意生产进化**：母婴短视频的创意核心不是炫技而是「卖点叙事结构」——安全座椅的碰撞测试叙事、奶瓶的防胀气剖面叙事、背带的人体工学对比叙事，这些是类目级创意基因。落地路径：按类目建创意基因库（每个基因=叙事单元序列+制作规则），VideoAgent 生产时检索同类目失败经验（「碰撞测试特写节奏过快被跳过」「使用前-后对比在前 3 秒完播率更高」）。席位红线：**创意基因库必须由人类创意总监审定入库**，agent 自进化写入的修正经验须经周度抽检——CTR 优化的局部极大会把创意推向标题党/焦虑营销，母婴品牌的信任资产不可逆；婴儿出镜素材的合规审查独立于 CTR 优化环。

---

## ③ 代码模板

```python
"""CutAgent 创意基因+经验记忆：基因入库审批红线、失败经验检索复用"""

def creative_gene(category: str, narrative_units: list, rules: dict, approved_by: str = None) -> dict:
    """创意基因：入库必须经创意总监审批"""
    return {"category": category, "units": narrative_units, "rules": rules,
            "approved": approved_by is not None, "status": "active" if approved_by else "quarantine"}

def retrieve_experience(memory: list, category: str, gene_signature: str) -> list:
    """按类目-基因双键检索失败-修正经验"""
    return [m for m in memory
            if m["category"] == category and m["gene"] == gene_signature and m["verified"]]

def writeback_gate(correction: dict, week_review_passed: bool) -> dict:
    """自进化写回门禁：未过周度抽检的经验不得进入激活记忆"""
    if not week_review_passed:
        return {"written": False, "reason": "反思环产出须周度人工抽检后才入库"}
    return {"written": True, "verified": True}

# 基因库：审批前隔离、审批后激活
g_draft = creative_gene("car-seat", ["crash-test-hook", "isofix-demo", "comfort-closeup"],
                        {"pace": "fast-first-3s"}, approved_by=None)
g_live = creative_gene("car-seat", ["crash-test-hook", "isofix-demo"], {"pace": "fast-first-3s"},
                       approved_by="creative-director")
assert not g_draft["approved"] and g_live["status"] == "active", "未审批基因必须隔离"

memory = [
    {"category": "car-seat", "gene": "crash-test-hook", "verified": True,
     "failure": "碰撞特写节奏过快", "fix": "撞击瞬间降速 0.5x + 婴儿表情反打"},
    {"category": "car-seat", "gene": "crash-test-hook", "verified": False,
     "failure": "未验证的噪声经验", "fix": "不应被检索"},
]
exp = retrieve_experience(memory, "car-seat", "crash-test-hook")
assert len(exp) == 1 and exp[0]["verified"], "只有验证过的经验可复用"

w1 = writeback_gate({"fix": "前3秒加对比"}, week_review_passed=False)
w2 = writeback_gate({"fix": "前3秒加对比"}, week_review_passed=True)
assert not w1["written"] and w2["written"], "抽检未过的经验禁止入库"
print(f"[✓] 创意基因审批隔离生效，经验检索 1 条（未验证经验被滤），"
      f"自进化写回门禁通过——CTR 优化不得触碰合规审查环")
```

---

## ④ 技能关联

- 互补：[Skill-Reward-Guided-Agentic-Ad-Video-Generation](Skill-Reward-Guided-Agentic-Ad-Video-Generation.md)——AgenticGen 奖励监督是训练侧，本卡创意基因+经验记忆是生产侧
- 同链：[Skill-Ad-Creative-Personalization-Bandit](Skill-Ad-Creative-Personalization-Bandit.md)——创意个性化投放是基因库的下游分发
- 治理：[Skill-Listing-Quality-Scoring](Skill-Listing-Quality-Scoring.md)——质量维度可复用到基因规则

---

## ⑤ 商业价值评估

| 维度 | 评估 |
|---|---|
| 落地难度 | 中——基因库建设需创意总监投入，记忆机制工程简单 |
| 效果杠杆 | 高——线上 CTR 2.21% 为类目最高；经验复用直接压缩试错成本 |
| 风险点 | CTR 局部极大化推向焦虑营销（审批+抽检红线已编码） |
| 母婴适配 | 类目化叙事基因天然存在（安全/喂养/出行），适配度极高 |

