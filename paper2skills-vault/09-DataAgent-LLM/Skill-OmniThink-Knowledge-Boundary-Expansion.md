---
title: 知识边界扩张 — 什么时候该继续补，什么时候必须停
doc_type: knowledge
module: 09-DataAgent-LLM
topic: omnithink-knowledge-boundary-expansion
status: stable
created: 2026-07-17
updated: 2026-10-04
owner: self
source: human+ai
roadmap_phase: phase1  # 2026-07/08/11 老卡无同族先例，按最保守 phase1 登记（R43）
---

# Skill Card: 知识边界扩张 — 边界不是"知道多少"，是"有没有说清还不知道什么"

> **桥梁**: 09-DataAgent-LLM ↔ 08-知识图谱 ↔ 16-智能体工程 | **类型**: 业务规则型（非论文萃取）
> **反直觉来源**：知识扩充 Agent 最危险的行为不是"扩得不够"，而是**在没有新证据时继续扩**，
> 把复述、推断、甚至一次猜测堆进知识库，让"看起来更全"冒充"更可信"。
> 所以规则是先定义**停止条件**（新增有效事实速率跌破阈值就停）与**冲突处理**（不得静默覆盖已有支持结论），
> 而不是先定义"要扩几轮"。

---

## ① 算法原理

### 四步扩张循环（每一步都必须挂在具体缺口上）

```
1) 定位缺口：本轮要回答的是一个具体的 open question，而不是"再补充一些内容"
2) 收集候选：围绕该缺口取候选事实，每条带来源引用
3) 准入判定：有引用且可核 → supported；无引用 → pending；明确没有答案 → unknown
4) 增益结算：统计本轮「新增 supported」占候选的比例 = 增益速率；低于阈值即停
```

### 三条硬规则

1. **无来源不计为已支持**。一条事实即使看起来对，只要没有引用，就只能记 `pending`。
   这是"边界扩张"与"内容注水"的分界线。
2. **增益递减即停**。当 新增 supported / 候选数 低于阈值（示例取 0.5），说明系统已在
   重复已知内容，继续扩张只会抬高噪声，应当停止并交付当前边界。
3. **冲突不得静默覆盖**。若本轮试图把一条 `supported` 事实降级或改写，
   必须登记为 `conflict` 并交人工核对，**不允许用新说法直接盖掉旧结论**——
   否则同一个问题会在不同轮次得到互相矛盾的"权威"答案。

### 输出必须是"带边界的结论"，不是"看起来完整的百科"

`boundary()` 显式列出 `supported / pending / unknown` 三档，并带
`declared_incomplete=True`。没有这一声明，"我还不知道什么"就会被读成"我都知道"。

---

## ② 母婴出海应用案例

### 场景 A：新品知识库的边界声明

**痛点**：团队为某款婴儿背带建知识库，Agent 自动扩充到几百条后声称"覆盖充分"。
但其中大量条目是复述已有内容，且几条早期结论（如"适用月龄 0-12"）在后轮被
另一次抓取改成了不同数字并被覆盖，导致客服与页面口径打架。

**做法**：每轮扩张先绑定具体缺口（如"最大承重"、"洗涤方式"）；无引用条目一律进 `pending`；
当某轮新增有效事实速率跌破 0.5 即停止并交付。任何试图改写已支持结论的条目记 `conflict`，转人工。
最终输出带 `unknown` 列表，明确"官方未公布 X"。

**量化产出**：把"覆盖充分"换成可核对的三档清单；
客服遇到的"两个版本数字打架"从常态降为该轮就登记的 `conflict` 待办。

### 场景 B：跨境合规要点的持续跟踪

**痛点**：某市场法规更新频繁，Agent 定时扩张"合规要点"。若没有停止条件，
它每天都产出"新内容"，其中多数是把旧条目换措辞重写，看起来活跃实则没有增量。

**做法**：用"新增有效事实速率"作为是否值得继续的判据；连续低增益即停并归档，
只在真正出现新来源时才重新开启一轮。冲突条目（新法规与旧条目冲突）显式登记为
`conflict`，交由合规责任方裁决而不是自动改写。

**量化产出**：把"每天都有产出"的假活跃，换成"有新来源才动"的真增量；
人工复核量与该领域的噪声条目同步下降。

---

## ③ 代码模板

```python
"""知识边界扩张：每轮扩张必须挂在具体缺口上；新增有效事实速率跌破阈值即停；输出显式声明边界外未知。

已支持结论不得被下一轮的新说法静默覆盖——冲突必须显式登记后交人工核对。
"""

SUPPORTED, PENDING, UNKNOWN = "supported", "pending", "unknown"


class Frontier:
    def __init__(self):
        self.facts = {}      # fact_id -> status
        self.history = []    # 每轮：(round, new_supported, rate) 或 (round, "conflict", fact_id)

    def expand(self, rnd, incoming, gain_floor=0.5):
        """incoming: [(fact_id, status, cites)]；返回本轮「是否值得继续扩张」。"""
        new_supported = 0
        for fid, status, cites in incoming:
            if status == SUPPORTED and not cites:
                status = PENDING                         # 无来源不得计为已支持
            if self.facts.get(fid) == SUPPORTED and status != SUPPORTED:
                self.history.append((rnd, "conflict", fid))   # 不许静默降级/覆盖
                continue
            if fid not in self.facts:
                self.facts[fid] = status
                if status == SUPPORTED:
                    new_supported += 1
        rate = new_supported / max(1, len(incoming))
        self.history.append((rnd, new_supported, round(rate, 3)))
        return rate >= gain_floor

    def boundary(self):
        return {"supported": sorted(k for k, v in self.facts.items() if v == SUPPORTED),
                "pending": sorted(k for k, v in self.facts.items() if v == PENDING),
                "unknown": sorted(k for k, v in self.facts.items() if v == UNKNOWN),
                "declared_incomplete": True}


def run_demo():
    f = Frontier()
    # 第 1 轮：全部新增且都有来源 → 高增益，继续
    go = f.expand(1, [("f1", SUPPORTED, ["r1"]), ("f2", SUPPORTED, ["r2"])])
    assert go is True and f.facts["f1"] == SUPPORTED

    # 第 2 轮：无来源的"已支持"必须降级为待验证，且本轮增益为 0 → 停
    go = f.expand(2, [("f3", SUPPORTED, [])])
    assert go is False, "无新增有效事实即应停止扩张"
    assert f.facts["f3"] == PENDING, "无来源不得计为已支持"

    # 第 3 轮：试图把已支持的 f1 降级 → 记为冲突，不覆盖
    f.expand(3, [("f1", UNKNOWN, ["x"])])
    assert f.facts["f1"] == SUPPORTED, "已支持结论不得被静默覆盖"
    assert any(h[1] == "conflict" for h in f.history), "冲突必须显式登记"

    # 第 4 轮：明确标记未知区域
    f.expand(4, [("f9", UNKNOWN, [])])
    b = f.boundary()
    assert b["supported"] == ["f1", "f2"] and b["pending"] == ["f3"] and b["unknown"] == ["f9"]
    assert b["declared_incomplete"] is True, "输出必须声明边界外仍未知"

    print("[✓] 知识边界扩张测试通过（无来源不计已支持；新增有效事实速率跌破阈值即停；"
          "已支持结论不被静默覆盖且冲突登记；输出显式声明未完成边界）")


if __name__ == "__main__":
    run_demo()
```

**接真实检索时**：`incoming` 由检索与抽取模块产出，`cites` 用来源文档 id；
`gain_floor` 按领域噪声水平设定（高噪声领域应更高）；`conflict` 队列接入人工核对工作流，
核对结果回写 `facts` 并保留历史版本。

---

## ④ 技能关联

- **前置**：[[Skill-Agentic-RAG-Active-Retrieval]]（主动检索提供候选事实，本卡决定何时停止扩充）
- **可组合**：[[Skill-LLM-Uncertainty-Quantification-BI]]（把 pending/unknown 的比例量化为不确定性区间）
- **可组合**：[[Skill-LLM-Hallucination-Detection-BI]]（无来源条目正是幻觉的高风险区，两卡互为上下游）
- **延伸**：[[Skill-Agent-Decision-Confidence-Threshold]]（边界外条目占比可用于设定"是否够格自动决策"的门槛）

---

## ⑤ 商业价值评估

- **ROI 预估**（假设性测算）：
  - 知识库注水导致的人工复核：按每月复核 200 条、每条 3 分钟计，**年省约 ¥1.5~3 万人力**；
  - 客服/页面口径打架：一次公开口径冲突的处置成本达四位数，冲突登记把其挡在发布前；
  - 合规要点跟踪的假活跃：停止条件让"无增量"的轮次不再消耗人工与算力；
  - **年化综合 ROI：¥3~7 万**（主要是把"看起来更全"换成"说清还不知道什么"）。
- **实施难度**：⭐⭐☆☆☆（核心是三条规则 + 一个速率阈值；难在说服团队接受"补不动了就该停"）
- **优先级**：⭐⭐⭐☆☆（面向持续扩充的知识库/合规跟踪场景；一次性交付的卡片可后置）
