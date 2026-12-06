---
title: Globe Listing Behavior Handbook — 字段级行为手册进化的 listing 优化
doc_type: knowledge
module: 06-增长模型
topic: globe-listing-behavior-handbook
status: stable
created: 2026-12-07
updated: 2026-12-07
owner: self
source: arxiv:2610.23709
roadmap_phase: phase4
expert_seats:
  - AGT-022
---

# Skill Card: Globe Handbook — listing 优化行为手册进化

> **论文**：Globe: Evolving Structured Agentic Memory for E-commerce Product Optimization in Generative Search (2026)
> **arXiv**：2610.23709 | **画布机制**: `C-026 产品验证` | **席位**: `AGT-022`
> **反直觉来源**：优化经验散落在老运营脑子里是最大的隐性资产流失——把它们登记为字段级 behavior 手册，配合 Moderator 剔除+Curator 入库+有害停用的治理闭环，记忆进化才能既增值又控险。
> **业务桥**：母婴多 SKU 多站点，字段级记忆复用价值极大；宣称类 behavior 必须人工审+证据绑定。

---

## ① 算法原理

### 核心思想

生成式搜索时代，listing 优化需要语言 agent 不仅能改写，还要**跨类目持续自我改进**——把成功策略沉淀为可复用资产。既有方法把结构化 listing 当自由文本，有效策略隐没在 prompt/搜索轨迹/改写输出里无法积累。Globe 提出把优化知识存入**进化的行为手册（handbook）**：每个 behavior 是显式的字段级编辑策略（标识/名称/编辑指令/允许目标字段/冲突行为/反馈元数据）。每轮 episode 中 Editor 应用相关 behavior 并接受排名反馈，Reflector 把反馈转为 behavior 更新；**Moderator 剔除冗余提案、Curator 提交接受的变更、持续有害的 behavior 被停用**——把 episodic 反馈转化为持久的字段级优化记忆。

### 关键机制

- **字段级作用域**：behavior 限定目标字段子集（title/features/description），编辑冲突显式登记。
- **四角色制衡**：Editor/Reflector 产出与转化，Moderator/Curator 治理入库——记忆进化的代价控制靠治理角色而非单个聪明 agent。
- **跨类目迁移**：学到的 behavior 在未见类目上保持有效，结构化行为优于整体 prompt 优化，反馈驱动进化+治理进一步降下行风险。

---

## ② 母婴出海应用案例

**Amazon 商品与搜索运营席（AGT-022 觅位）的资产化改造**：母婴 listing 优化长期依赖运营个人经验——「标题前 40 字符放核心卖点」「features 第一条写安全认证」「描述埋长尾场景词」散落在老运营的脑子里，人员流动即资产流失。Globe 范式落地：把每条优化经验登记为字段级 behavior（目标字段+编辑指令+冲突登记+效果反馈），A/B 反馈驱动进化，有害 behavior 自动停用。席位红线：**behavior 入库的治理角色必须人类担任或人类抽检**——母婴 listing 的合规宣称（「防胀气」「低敏」）不是纯排名问题，Moderator 若纯按排名反馈治理会把违规但高转化的 behavior 留下来；conflict 登记必须包含合规冲突类型，与宣称证据库联动，未绑证据的功效宣称 behavior 禁止激活（与任务级验证流水线联动）。

---

## ③ 代码模板

```python
"""Globe 字段级 behavior 手册：治理入库、有害停用、合规冲突联动"""

def make_behavior(bid: str, instruction: str, targets: list, conflicts: list | None = None,
                  claim_type: str | None = None) -> dict:
    return {"id": bid, "instruction": instruction, "targets": targets,
            "conflicts": conflicts or [], "claim_type": claim_type,
            "feedback": {"wins": 0, "losses": 0}, "active": False}

def curator_commit(behavior: dict, human_reviewed: bool, evidence_bound: bool) -> dict:
    """治理入库：功效宣称类必须人工审+绑证据"""
    if behavior["claim_type"] and not (human_reviewed and evidence_bound):
        return {"committed": False, "reason": "功效宣称 behavior 须人工审+宣称证据绑定"}
    behavior["active"] = True
    return {"committed": True}

def reflector_update(behavior: dict, rank_delta: float) -> dict:
    if rank_delta > 0:
        behavior["feedback"]["wins"] += 1
    else:
        behavior["feedback"]["losses"] += 1
    # 持续有害自动停用
    if behavior["feedback"]["losses"] >= 3 and behavior["feedback"]["wins"] == 0:
        behavior["active"] = False
        behavior["deactivated"] = True
    return behavior

def conflict_check(new_b: dict, handbook: list) -> list:
    return [b["id"] for b in handbook
            if b["active"] and set(b["targets"]) & set(new_b["targets"])
            and new_b["id"] in b["conflicts"]]

b1 = make_behavior("B-01", "标题前40字符放核心卖点", ["title"])
c = curator_commit(b1, human_reviewed=False, evidence_bound=False)
assert c["committed"], "非宣称类可直接入库"

b2 = make_behavior("B-02", "features首条写防胀气", ["features"], claim_type="efficacy")
c2 = curator_commit(b2, human_reviewed=True, evidence_bound=False)
assert not c2["committed"], "宣称未绑证据必须拦截"
c3 = curator_commit(b2, human_reviewed=True, evidence_bound=True)
assert c3["committed"]

b3 = make_behavior("B-03", "描述堆砌热词", ["description"], conflicts=["B-01"])
for _ in range(3):
    b3 = reflector_update(b3, rank_delta=-0.5)
assert b3.get("deactivated"), "三连负反馈必须自动停用"
print(f"[✓] Globe 手册治理：宣称类未绑证据拦截、绑证放行，"
      f"B-03 三连负反馈自动停用——字段级记忆+治理入库")
```

---

## ④ 技能关联

- 攻防对：[Skill-GEO-Manipulation-Persuasion-Defense](../19-风控反欺诈/Skill-GEO-Manipulation-Persuasion-Defense.md)——本卡是优化进化，SCI-Defense 是操纵检测
- 合规联动：[Skill-TaskLevel-Verification-Audit-Ready-Pipeline](../16-智能体工程/Skill-TaskLevel-Verification-Audit-Ready-Pipeline.md)——宣称证据绑定的流水线门禁
- 参照：[Skill-Merchant-Listing-Honesty-Reputation-Penalty](../19-风控反欺诈/Skill-Merchant-Listing-Honesty-Reputation-Penalty.md)——listing 诚信的后端威慑

---

## ⑤ 商业价值评估

| 维度 | 评估 |
|---|---|
| 落地难度 | 中——behavior  schema 简单，治理流程需运营配合 |
| 效果杠杆 | 高——优化经验资产化，人员流动不再失血；跨类目迁移降低边际成本 |
| 风险点 | 纯排名反馈治理留下违规高转化 behavior（人工红线已编码） |
| 母婴适配 | 多 SKU 多站点，字段级记忆复用价值极大 |

