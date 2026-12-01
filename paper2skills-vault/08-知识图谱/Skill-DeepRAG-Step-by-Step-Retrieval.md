---
title: DeepRAG 逐步检索推理 — 原子检索决策与按需检索成本控制
doc_type: knowledge
module: 08-知识图谱
topic: deeprag-step-by-step-retrieval
status: stable
created: 2026-07-17
updated: 2026-10-02
owner: self
source: human+ai
roadmap_phase: phase3
---

# Skill Card: DeepRAG 按需迭代检索 — 成本旋钮决定覆盖还是省钱

> **论文**：DeepRAG: Thinking to Retrieve Step by Step for Large Language Models
> **arXiv**：2502.01142 | **桥梁**: 08-知识图谱 ↔ CVS-02 知识与Skill供应 | **类型**: 论文萃取
> （存档 PDF：`papers/08-知识图谱/2502.01142/paper.pdf`）
> **反直觉来源**：迭代检索的价值**不在"多检索几步"，而在敢于不检索**。
> ③ 实测：默认成本惩罚下只取 2 段（3 token 档）就覆盖主要概念，固定 top-5 要 14 token 档；
> 而为补最后 1 个概念（"8分钟"）需再付 7 个 token 档——**要不要补，是业务选择，不是算法自动决定的**。

---

## ① 算法原理

### 核心思想

论文用 RL 训练模型在推理链上**逐步决定**是否调用检索（原子检索动作 + 冗余惩罚）。
在生产系统里等价且可落地的形式是一个**边际收益控制器**：

```
每步：对未选段落算 gain = |新覆盖的查询概念| − penalty × cost(段落)
取 gain 最大的段落；最大 gain ≤ 0 就停
```

三条硬约束（③ 逐条断言）：

1. **决策只能用 query 与已选段落**。gold（标准答案）只能出现在评测里，进决策就是数据泄漏——
   这是这类"按需检索"最常见的假实现。
2. **惩罚项是覆盖与成本之间唯一的旋钮**：`penalty=0` 时覆盖全但多付 7 个 token 档；
   惩罚过高则**主动放弃覆盖**。两者都要显式报告，不能只报其一。
3. **无可用证据时返回空并判未覆盖**，而不是继续堆段落凑数；重复段落新增信息为 0，
   不会被当成第二条独立证据（否则上下文里两条同源证据会伪装成"互相印证"）。

### 与固定 top-k 的区别

| 做法 | 停止条件 | 典型失效 |
|---|---|---|
| 固定 top-k | 与问题无关 | 简单问题浪费、复杂问题不够；噪声段挤进上下文 |
| 迭代到覆盖完 | 覆盖全部查询概念 | 为一个边缘概念付出整篇长文档 |
| **边际收益 − 成本（本卡）** | gain ≤ 0 | 需要标定 penalty；未覆盖时必须显式暴露 |

---

## ② 母婴出海应用案例

### 场景 A：安全类问答的"要不要再查一次"

**痛点**：客服问"PP 奶瓶能用蒸汽消毒锅吗"，固定 top-5 会带进品牌故事、物流政策等噪声段，
LLM 在长上下文里把无关条款当成依据；同时首屏延迟与 token 费用一起涨。

**做法**：以查询概念集驱动迭代检索，默认惩罚下只保留"材质+耐温""器具+温度"两段即停；
若最后缺的概念属于**安全相关**（耐温、禁用条件、月龄限制），把该概念标记为必需，
此时不允许放弃覆盖——要么补齐，要么直接转人工。

**量化产出**：③ 的机制实测：按需 2 段 / 3 token 档 vs 固定 top-5 的 5 段 / 14 token 档；
概念缺失时显式判未覆盖，而不是给一个看似完整的答案。

### 场景 B：批量巡检与低置信度转人工的分工

**痛点**：夜间批量跑 SKU 合规问答，全量启用迭代检索时成本失控；关掉又漏问题。

**做法**：按问题分层设定 penalty（高流量、低风险问题用高惩罚只求省钱；
安全与合规问题用低惩罚且必需概念不可缺），把"是否愿意为最后一个概念付钱"变成配置而不是临场决定。

**量化产出**：同一评测集上得到成本-覆盖两点，运营可按预算选点；
未覆盖问题自动进人工队列，成本与风险分离管理。

---

## ③ 代码模板

```python
import re


def terms(text):
    return {t for t in re.findall(r"[0-9a-z\u4e00-\u9fff]{2,}", (text or "").lower())}


def retrieve_until(query_terms, passage_terms, step_budget, penalty=0.15):
    """按需迭代检索：每步取「新覆盖的查询概念数 − 成本」最大的段落，收益 ≤0 就停。

    只用 query 与已选段落，不用 gold——gold 只在评测时出现，进决策就是数据泄漏。
    """
    chosen, covered, spent = [], set(), 0
    costs = {pid: max(1, len(t) // 4) for pid, t in passage_terms.items()}
    while step_budget > 0:
        step_budget -= 1
        best, best_gain = None, 0.0
        for pid, t in passage_terms.items():
            if pid in chosen:
                continue
            gain = len((t & query_terms) - covered) - penalty * costs[pid]
            if gain > best_gain:
                best, best_gain = pid, gain
        if best is None:
            break
        chosen.append(best)
        covered |= passage_terms[best] & query_terms
        spent += costs[best]
    return chosen, spent, query_terms <= covered


def fixed_topk(ranked, passage_terms, k):
    costs = {pid: max(1, len(t) // 4) for pid, t in passage_terms.items()}
    pick = ranked[:k]
    return pick, sum(costs[p] for p in pick)


P = {
    "p-material": terms("奶瓶 PP塑料 耐温 110度 长期 高温 会 变形 释放 有害物质 品牌 历史"),
    "p-sterilizer": terms("奶瓶 蒸汽消毒锅 工作 温度 100度 售后 政策"),
    "p-noise1": terms("品牌故事 创立 2016年 主打 人性化 设计 全球 用户"),
    "p-noise2": terms("物流时效 海外仓 48小时 发货 支持 退换 客服热线"),
    "p-dup": terms("奶瓶 PP塑料 耐温 110度 长期 高温 会 变形 释放 有害物质 品牌 历史"),
    # 只为补最后一个概念而存在的长文档：新增 1 个查询概念，却要付 30 个 token 档的成本
    "p-long": terms(" ".join(["8分钟"] + [f"附件{i}条款" for i in range(30)])),
}
Q = terms("奶瓶 PP塑料 耐温 110度 蒸汽消毒锅 100度 8分钟")
RANKED = sorted(P, key=lambda p: -len(P[p] & Q))


def run_demo():
    picked, spent, full = retrieve_until(Q, P, step_budget=8)
    assert set(picked) == {"p-material", "p-sterilizer"}, f"不该取噪声与重复段落：{picked}"
    assert not full, "默认惩罚下会为最后那个高成本低收益概念放弃覆盖（显式取舍，不是静默失败）"
    fixed, fixed_spent = fixed_topk(RANKED, P, 5)
    assert len(picked) < len(fixed) and spent < fixed_spent, \
        f"按需停止比固定 top-k 更省：{len(picked)}段/{spent} vs {len(fixed)}段/{fixed_spent}token"

    zero, zero_spent, zero_full = retrieve_until(Q, P, 8, penalty=0.0)
    assert zero_full and zero_spent > spent, f"不设惩罚会为最后一个概念多付长文档：{zero}"
    assert spent < zero_spent and not full and zero_full, "惩罚是覆盖与成本之间唯一的旋钮"

    thin = {k: v for k, v in P.items() if k in ("p-noise1", "p-noise2")}
    picked2, _, full2 = retrieve_until(Q, thin, 6)
    assert picked2 == [] and not full2, f"没有可用证据时应返回空并判未覆盖：{picked2}"

    only_dup = {k: v for k, v in P.items() if k in ("p-material", "p-dup")}
    picked3, _, _ = retrieve_until(Q, only_dup, 6)
    assert picked3 == ["p-material"], f"重复段落不该被当作第二条证据：{picked3}"

    picked4, _, _ = retrieve_until(Q, P, step_budget=1)
    assert len(picked4) == 1, "步数预算必须真实生效"
    print(f"[✓] 迭代检索预算控制测试通过（按需 {len(picked)}段/{spent}token；固定 top-5 {len(fixed)}段/{fixed_spent}token；"
          f"penalty=0 时为补最后概念多取 {len(zero)-len(picked)} 段、多付 {zero_spent-spent} token；纯噪声库返回空并判未覆盖；"
          f"重复段落不被当第二条证据；步数预算生效）")


if __name__ == "__main__":
    run_demo()
```

**落地要点**：`penalty` 按问题风险分层配置，并**必须把 `covered=False` 传到下游**
（转人工或降级提示），否则模型会在缺证据时自由发挥。

---

## ④ 技能关联

- **前置**：[[Skill-Agentic-RAG-Active-Retrieval]]（FLARE 式主动检索是本卡停止规则的 RL 版本）
- **可组合**：[[Skill-Self-RAG-Reflective-Retrieval]]（自检判断"够不够"，本卡判断"值不值得再查"）
- **可组合**：[[Skill-FlashRAG-Efficient-RAG-Toolkit]]（把本卡的控制器注册为一种范式，在同一评测台上比成本）
- **延伸**：[[Skill-Adaptive-RAG-Query-Routing]]（按问题难度路由检索强度，本卡给出其成本侧依据）
- **可组合**：[[Skill-DeepSeek-R1-RAG-Reasoning]]（存根期原有关系，重建时按线上图谱回补）
- **可组合**：[[Skill-GNN-Ecommerce-Recommendation]]（存根期原有关系，重建时按线上图谱回补）
- **可组合**：[[Skill-KG-RAG-Structured-Knowledge-Reasoning]]（存根期原有关系，重建时按线上图谱回补）
- **可组合**：[[Skill-PIKE-RAG-Specialized-Knowledge]]（存根期原有关系，重建时按线上图谱回补）

---

## ⑤ 商业价值评估

- **ROI 预估**（假设性测算）：
  - ③ 的机制实测显示按需检索比固定 top-5 少用约 **79% 的上下文档位**（3 vs 14），
    按年 200 万次问答的推理费用估算**省 ¥6~15 万**；
  - 未覆盖显式暴露，减少"证据不足仍作答"造成的错误结论与二次返工；
  - 噪声段落不进上下文，也降低被无关条款误导的合规风险；
  - **年化综合 ROI：¥6~15 万**
- **实施难度**：⭐⭐⭐☆☆（控制器很简单，难在概念抽取质量与 penalty 标定）
- **优先级**：⭐⭐⭐⭐☆（直接决定 RAG 的成本曲线形状，是所有检索类 Skill 的共用闸门）
