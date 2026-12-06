---
title: End-to-End Agentic Ad Production — 端到端统筹的广告视频生产与一致性保障
doc_type: knowledge
module: 13-广告分析
topic: endtoend-agentic-ad-production
status: stable
created: 2026-12-05
updated: 2026-12-05
owner: self
source: arxiv:2611.31466
roadmap_phase: phase4
expert_seats:
  - AGT-031
  - AGT-032
---

# Skill Card: End-to-End Agentic Ad Production — AdProducer 一致性统筹

> **论文**：AdProducer: End-to-End Agentic Advertising Video Production (2026)
> **arXiv**：2611.31466 | **画布机制**: `C-026 产品验证` | **席位**: `AGT-031`, `AGT-032`
> **反直觉来源**：广告视频的痛点不是单点质量而是一致性断裂——脚本承诺的卖点在成片里根本没出现；只有全局视角的端到端统筹者能保证创意一致性，PG-Score 从 17.3 到 51.3 的三倍提升证明了这点。
> **业务桥**：母婴广告的卖点-画面一致性是信任命门；自动度量只初筛，婴儿出镜场景必须人工终审。

---

## ① 算法原理

### 核心思想

广告视频生成的主流路径是分模块拼装（脚本→分镜→素材→剪辑各用不同工具），但端到端质量无人负责。AdProducer 提出**端到端 agentic 广告视频生产**：单一 agent 系统统筹从商品理解、创意策划、脚本生成、素材调度到成片渲染的完整链路，并配套 **AdCreation-Bench**（305 条真实电商广告任务）与 **PG-Score**（Production-Grade Score，面向商用投放标准的综合质量度量）做闭环评估。

### 关键机制

- **端到端统筹 vs 模块拼装**：创意一致性（脚本承诺与画面交付的一致性、品牌调性贯穿）只能由全局视角的单一统筹者保证。
- **PG-Score 商用度量**：不同于美学或技术指标，PG-Score 衡量广告是否达到真实投放的生产级标准。

### 关键数字

AdCreation-Bench **305 条**真实广告任务上，AdProducer 把 GPT 系基座的 PG-Score 从 **17.3 提升到 51.3**；接入视频生成模型后 Veo 3.1 的得分从 **28.0 提升到 35.9**——agentic 统筹层的增益在更强生成底座上依然保持。

---

## ② 母婴出海应用案例

**视觉素材席（AGT-031）与效果广告席（AGT-032）的生产链路升级**：母婴广告视频的痛点从来不是单点质量而是**一致性断裂**——脚本说「食品级硅胶」画面却是普通塑料质感、宣称「单手开合」镜头里妈妈用了两只手、前 3 秒 hook 承诺的卖点在成片里根本没出现。AdProducer 范式落地：统筹 agent 在脚本阶段锁定卖点清单，素材检索与生成的每一步对照清单核验，成片前跑一致性终检。席位红线：**PG-Score 类自动度量只做初筛不做放行**——母婴广告的卖点-画面一致性必须人工终审，尤其是涉及婴儿使用场景的镜头（安全性暗示错误比质量差更致命）；端到端统筹不能绕过品类合规审查环节，婴儿出镜素材的合规核验独立于生产链路。

---

## ③ 代码模板

```python
"""AdProducer 端到端统筹：卖点清单锁定、一致性终检、自动度量不做放行"""

def lock_selling_points(script: dict) -> list:
    """脚本阶段锁定卖点清单——后续所有环节的对照基准"""
    return [{"id": sp, "text": script["points"][sp], "delivered": False}
            for sp in script["points"]]

def consistency_check(points: list, shots: list) -> dict:
    """成片前一致性终检：每个卖点必须有画面兑现"""
    for pt in points:
        for shot in shots:
            if pt["id"] in shot["covers"]:
                pt["delivered"] = True
    undelivered = [p["id"] for p in points if not p["delivered"]]
    return {"consistent": len(undelivered) == 0, "undelivered": undelivered}

def release_gate(pg_score: float, human_review: bool, infant_scene: bool) -> dict:
    """自动度量只初筛；婴儿场景必须人工终审"""
    if infant_scene and not human_review:
        return {"decision": "blocked", "reason": "婴儿出镜场景必须人工终审"}
    if pg_score < 40 and not human_review:
        return {"decision": "blocked", "reason": "PG 低分且无人工复核"}
    return {"decision": "release"}

script = {"points": {"food-grade": "食品级硅胶材质", "one-hand": "单手开合设计"}}
pts = lock_selling_points(script)
shots = [
    {"id": 1, "covers": ["food-grade"], "desc": "材质特写+检测报告画面"},
    {"id": 2, "covers": [], "desc": "妈妈抱娃场景"},
]
r = consistency_check(pts, shots)
assert not r["consistent"] and "one-hand" in r["undelivered"], "脚本承诺未兑现必须检出"

shots[1]["covers"] = ["one-hand"]
r2 = consistency_check(pts, shots)
assert r2["consistent"]

g1 = release_gate(pg_score=52.0, human_review=False, infant_scene=True)
assert g1["decision"] == "blocked", "婴儿场景无人工终审必须拦截"
g2 = release_gate(pg_score=52.0, human_review=True, infant_scene=True)
assert g2["decision"] == "release"
print(f"[✓] AdProducer 统筹：卖点未兑现检出→补齐后一致，"
      f"婴儿场景人工终审红线生效——PG-Score 初筛不做放行")
```

---

## ④ 技能关联

- 互补：[Skill-Creative-Gene-Experience-Memory-Ad-Video](Skill-Creative-Gene-Experience-Memory-Ad-Video.md)——CutAgent 创意基因是策划层，本卡端到端统筹是执行层
- 训练侧：[Skill-Reward-Guided-Agentic-Ad-Video-Generation](Skill-Reward-Guided-Agentic-Ad-Video-Generation.md)——AgenticGen 奖励监督闭环
- 评估侧：[Skill-Ad-Analytics-Trajectory-Aware-Eval](Skill-Ad-Analytics-Trajectory-Aware-Eval.md)——投放后轨迹评估回馈生产改进

---

## ⑤ 商业价值评估

| 维度 | 评估 |
|---|---|
| 落地难度 | 中——端到端统筹需要多模态工具链整合 |
| 效果杠杆 | 高——PG-Score 17.3→51.3 的增益直接对应可用素材率 |
| 风险点 | 端到端自动化的合规绕过风险（婴儿场景终审红线已编码） |
| 母婴适配 | 卖点-画面一致性是品类信任命门，适配度极高 |

