---
title: Reward-Guided Agentic Ad Video Generation — 奖励引导的 Agentic 广告视频生成
doc_type: knowledge
module: 13-广告分析
topic: reward-guided-agentic-ad-video
status: stable
created: 2026-12-05
updated: 2026-12-05
owner: self
source: arxiv:2609.09187
roadmap_phase: phase4
expert_seats:
  - AGT-032
  - AGT-031
---

# Skill Card: Reward-Guided Agentic Ad Video Generation — 奖励引导广告视频生成

> **论文**：AgenticGen: Reward-Guided Agentic Video Generation for Advertising (2026)
> **arXiv**：2609.09187 | **画布机制**: `C-026 产品验证` | **席位**: `AGT-032`, `AGT-031`
> **反直觉来源**：把生成拆成「策略选择+草稿生成」两个可训练阶段后，在线业务指标第一次能反向监督创意决策——不可监督的黑箱生成变成了可奖励的推理链，RL 阶段的 CTR/CVR 提升是在已优化系统上的纯增量。
> **业务桥**：母婴短视频素材迭代速度决定创意疲劳期 ROAS 衰减曲线；合规维度必须独立于效果奖励做一票否决。

---

## ① 算法原理

### 核心思想

广告视频生成不只是视频合成任务，而是**以在线业务指标为度量的产品条件推理问题**：视频基座模型能生成逼真片段，但不优化「产品应如何被转译为有效广告」，也不从在线业务反馈中学习改进。AgenticGen 把生成拆成两个可训练推理阶段——**策略选择**（选什么叙事/卖点/结构）与**草稿生成**（具体分镜执行）——从而暴露可被在线反馈监督的优化目标；学习两类奖励：基于效果的奖励（积累的在线反馈 CTR/CVR/Advv）与基于 rubric 的奖励（对齐人类质量标准），先用 DPO 把策略拉向在线偏好，再用 GRPO 以过程+结果奖励精炼两个阶段。

### 关键机制

- **阶段分解暴露监督面**：不可监督的黑箱生成被拆成可奖励的两段推理，在线指标第一次能反向监督创意决策。
- **双奖励互补**：效果奖励防「叫好不叫座」，rubric 奖励防「指标作弊但品质崩坏」。

### 关键数字

**TikTok 广告系统真实线上 A/B**（impression-balanced 投放管道）：DPO+GRPO 后的 AgenticGen 相对 SFT 基线 **CTR +2.72%、CVR +2.63%、Advv（广告主价值）+9.61%**；此前 SFT 相对非 agentic 人工管道已有提升——RL 阶段是在已优化系统上的纯增量。

---

## ② 母婴出海应用案例

**效果广告投放席（AGT-032）与视觉素材席（AGT-031）的协作接口重构**：母婴短视频素材的现行模式是「优化师写 brief → 剪辑师产出 → 投放 → 凭经验复盘」，反馈闭环以周计。AgenticGen 架构对应到母婴场景：策略选择阶段学的是「哪类卖点叙事对哪个市场有效」（美国重安全认证叙事/东南亚重价格促销/日本重细节工艺），草稿生成阶段管分镜执行。落地红线：**rubric 奖励必须包含母婴合规维度**——婴儿产品不得出现危险使用场景（俯卧睡眠/无人看护/小零件误吞风险），效果奖励再高的创意碰合规线一票否决；在线反馈监督的数据管道必须与归因修正（食人校正后的增量转化）对齐，否则 RL 学的是被食人污染的信号。

---

## ③ 代码模板

```python
"""AgenticGen 两阶段奖励监督骨架：效果+rubric 双奖励、合规一票否决"""

def rubric_score(creative: dict) -> float:
    """人类质量标准 rubric：叙事清晰度/卖点聚焦/画面节奏"""
    s = 0.0
    s += 0.4 if creative.get("single_selling_point") else 0.0
    s += 0.3 * min(creative.get("hook_strength", 0) / 5.0, 1.0)
    s += 0.3 * min(creative.get("visual_clarity", 0) / 5.0, 1.0)
    return round(s, 3)

def compliance_veto(creative: dict) -> bool:
    """母婴合规红线：危险场景一票否决"""
    banned = {"prone_sleep", "unattended_infant", "small_parts_choking"}
    return bool(set(creative.get("scenes", [])) & banned)

def reward(creative: dict, online: dict) -> dict:
    """双奖励合成：合规否决 → rubric 与效果加权"""
    if compliance_veto(creative):
        return {"total": -1.0, "vetoed": True}
    perf = 0.5 * online.get("ctr_norm", 0) + 0.5 * online.get("cvr_norm", 0)
    rub = rubric_score(creative)
    return {"total": round(0.6 * perf + 0.4 * rub, 3), "vetoed": False,
            "perf": perf, "rubric": rub}

# 三个候选创意：高效果违规 / 高效果合规 / 低效果高质
creatives = [
    {"name": "viral-danger", "scenes": ["unattended_infant"], "single_selling_point": True,
     "hook_strength": 5, "visual_clarity": 4, "online": {"ctr_norm": 0.95, "cvr_norm": 0.9}},
    {"name": "viral-safe", "scenes": ["parent_supervised"], "single_selling_point": True,
     "hook_strength": 4, "visual_clarity": 4, "online": {"ctr_norm": 0.85, "cvr_norm": 0.8}},
    {"name": "safe-bland", "scenes": ["parent_supervised"], "single_selling_point": False,
     "hook_strength": 2, "visual_clarity": 3, "online": {"ctr_norm": 0.4, "cvr_norm": 0.35}},
]
rs = [reward(c, c.pop("online")) for c in creatives]
assert rs[0]["vetoed"] and rs[0]["total"] == -1.0, "违规创意效果再高也必须否决"
assert not rs[1]["vetoed"] and rs[1]["total"] > rs[2]["total"], "合规高效果创意应胜出"
ranked = sorted(zip([c["name"] for c in creatives], rs), key=lambda x: -x[1]["total"])
assert ranked[0][0] == "viral-safe"
print(f"[✓] 双奖励合成验证：合规否决生效（viral-danger -1.0），"
      f"viral-safe 总分 {rs[1]['total']} 登顶，效果信号须为食人修正后增量口径")
```

---

## ④ 技能关联

- 数据上游：[Skill-Cannibalization-Corrected-Attribution-Calibration](Skill-Cannibalization-Corrected-Attribution-Calibration.md)——在线反馈须用食人修正后增量，否则 RL 学污染信号
- 互补：[Skill-RELATE-RL-Ad-Text-Generation](Skill-RELATE-RL-Ad-Text-Generation.md)——文案侧 RL 生成，本卡为视频侧 agentic 生成
- 创意上游：[Skill-Listing-Quality-Scoring](Skill-Listing-Quality-Scoring.md)——rubric 维度可部分复用

---

## ⑤ 商业价值评估

| 维度 | 评估 |
|---|---|
| 落地难度 | 中-高——需在线反馈管道+奖励建模，但无需从头训练视频基座 |
| 效果杠杆 | 高——TikTok 真实 A/B 的 Advv +9.61% 直接是利润口径 |
| 风险点 | 效果奖励被污染信号带偏；合规必须独立 veto 不可加权（红线已编码） |
| 母婴适配 | 短视频是母婴种草主渠道，素材迭代速度直接决定创意疲劳期的 ROAS 衰减曲线 |

