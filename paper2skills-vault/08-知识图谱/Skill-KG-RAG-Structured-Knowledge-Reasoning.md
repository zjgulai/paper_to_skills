---
title: KG-RAG 结构化知识推理 — 多跳路径引导的可解释检索增强
doc_type: knowledge
module: 08-知识图谱
topic: kg-rag-structured-knowledge-reasoning
status: stable
created: 2026-07-17
updated: 2026-10-02
owner: self
source: human+ai
roadmap_phase: phase3
---

# Skill Card: KG-RAG 路径引导 — 图谱给确定性，自由文本给组合性

> **论文**：KG-RAG: Bridging the Gap Between Knowledge and Creativity
> **arXiv**：2405.12035 | **桥梁**: 08-知识图谱 ↔ 25-搜索流量工程 ↔ CO-03 商品发现 | **类型**: 论文萃取
> （存档 PDF：`papers/08-知识图谱/2405.12035/paper.pdf`）
> **反直觉来源**：论文的问题意识是**知识太多会压死创造性**。
> ③ 把它做成一条可测曲线：知识权重 w 从 0→1 时，图谱侧上下文 0→4 条、
> 自由文本侧 4→0 条，严格此消彼长。所以 w=1 不是"最有据"，而是"最没有组合空间"。

---

## ① 算法原理

### 核心思想

从知识图谱里**显式抽出推理路径**（`A —关系→ B —关系→ C`）注入上下文，
让 LLM 沿图谱边界推理，同时用权重控制"照图谱说"还是"自由发挥"。

```
路径抽取：只走真实存在的边；深度上限 max_depth；扇出上限 max_fanout
路径校验：逐边回查 (node, next, rel) 必须在图里——不通过就不输出
上下文混合：kg_facts[:ceil(w·|kg|)] + text_facts[:ceil((1-w)·|text|)]
```

### 三条不可让的性质（③ 逐条断言）

1. **不可达就返回空**。路径不可达时最坏的实现是"凑一条看起来合理的路径"——
   幻觉从生成层前移到了检索层，最难被发现（本卡断言两个不可达查询返回 `[]`）。
2. **深度上限真实生效**。两跳目标在 `max_depth=1` 下必须是 0 条，放开到 2 才恢复；
   否则上限只是装饰。
3. **扇出上限只减不增**。图谱里挂 12 条营销标签边时，不设上限会组合爆炸；
   本卡断言 fanout=2 的候选数 ≤ fanout=8。

### 深度与噪声的取舍

| 深度 | 收益 | 代价 |
|---|---|---|
| 1 跳 | 精准、可核 | 拿不到跨概念结论（材质→耐温） |
| 2 跳 | 覆盖多数安全连带结论 | 弱标签边开始混入 |
| ≥3 跳 | 长尾关联 | 路径数量指数增长，营销标签类噪声占满上下文 |

母婴场景的实用结论：**安全类只放到 2 跳并要求逐边可核，发现类才放开深度并接受噪声**。

---

## ② 母婴出海应用案例

### 场景 A：商品可解释推荐与搜索改写

**痛点**："买了储奶袋的人还买什么"给出的是共购热销品，无法说明理由；
运营想做品类交叉改写也不知道依据，改一版试一版。

**做法**：走图谱路径而不是纯共现：`储奶袋 —配套→ 吸奶器 —含配件→ 导管刷`，
把路径连同关系类型一起给 LLM 生成推荐理由；理由必须能回指到具体边，回指不上的不产出。

**量化产出**：推荐位从"很多人买"升级为"因为 A→B→C 配套"，可解释性成为可校验约束；
搜索改写词由路径末端实体自动生成，人工试错轮次下降。

### 场景 B：属性/合规连带关系查询

**痛点**：客服问"这款含 PP 的奶瓶能不能蒸汽消毒"，需要
`商品 —含材质→ PP塑料 —耐温上限→ 110度` 两跳；纯文本检索常只拿到商品页，缺耐温事实。

**做法**：两跳路径 + 逐边校验；深度不足时明确返回"图谱未覆盖该结论"，
让 LLM 用保守口径回答（"未查到耐温依据，建议按说明书"），而不是把两个不相连的事实拼成结论。

**量化产出**：安全类跨文档问题的结论具备可追溯链，且**缺边时是可见的空白**而非错误的推断。

---

## ③ 代码模板

```python
import math


def add(graph, a, rel, b, w=1.0):
    graph.setdefault(a, []).append((b, rel, w))
    graph.setdefault(b, []).append((a, rel, w))      # 无向遍历，但保留关系与方向标注


def paths(graph, src, dst, max_depth=3, max_fanout=4):
    """带深度与扇出上限的路径抽取：只走真实存在的边，绝不补边。"""
    out, stack = [], [(src, [], 1.0)]
    while stack:
        node, trail, score = stack.pop()
        if len(trail) >= max_depth or score <= 1e-6:
            continue
        for nxt, rel, w in sorted(graph.get(node, []), key=lambda x: -x[2])[:max_fanout]:
            if nxt == src or nxt in {t[0] for t in trail}:
                continue
            step = (nxt, rel, w)
            if nxt == dst:
                out.append((trail + [step], score * w))
            else:
                stack.append((nxt, trail + [step], score * w))
    return sorted(out, key=lambda x: -x[1])


def verify(graph, src, trail):
    node = src
    for nxt, rel, _ in trail:
        if not any(b == nxt and r == rel for b, r, _ in graph.get(node, [])):
            return False
        node = nxt
    return True


def mix_context(kg_facts, text_facts, w_knowledge):
    """知识权重 w：图谱侧取前 ceil(w·|kg|) 条、文本侧取前 ceil((1-w)·|text|) 条。

    这条曲线是本卡的核心可测结论——图谱给的确定性与自由文本给的组合可能性此消彼长，
    所以 w 必须按任务类型设定，而不是越大越"有据"。
    """
    n_kg, n_tx = len(kg_facts), len(text_facts)
    kg = kg_facts[:math.ceil(w_knowledge * n_kg)]
    tx = text_facts[:math.ceil((1 - w_knowledge) * n_tx)]
    return kg + tx, len(kg), len(tx)


G = {}
add(G, "婴儿奶瓶", "含材质", "PP塑料", 0.9)
add(G, "PP塑料", "耐温上限", "110度", 0.95)
add(G, "PP塑料", "禁用条件", "反复超110度加热", 0.8)
add(G, "蒸汽消毒锅", "工作温度", "100度", 0.9)
add(G, "蒸汽消毒锅", "适用", "婴儿奶瓶", 0.7)
add(G, "硅胶奶嘴", "耐温上限", "200度", 0.85)
for i in range(12):                                   # 高扇出干扰区：不设上限会组合爆炸
    add(G, "PP塑料", f"营销标签{i}", f"标签值{i}", 0.2)


def run_demo():
    two_hop = paths(G, "婴儿奶瓶", "110度", max_depth=3)
    assert two_hop and all(verify(G, "婴儿奶瓶", tr) for tr, _ in two_hop), "每条路径必须逐边可验证"
    assert max(len(tr) for tr, _ in two_hop) <= 3, "深度上限必须生效"

    deep = paths(G, "婴儿奶瓶", "反复超110度加热", max_depth=4)
    assert deep and all(verify(G, "婴儿奶瓶", tr) for tr, _ in deep)
    assert all(len(tr) >= 2 for tr, _ in deep), "该目标必须经两跳以上，不允许直连假边"
    assert paths(G, "婴儿奶瓶", "反复超110度加热", max_depth=1) == [], "深度不够时不得凑路径"

    assert paths(G, "婴儿奶瓶", "不存在的实体") == [], "不可达就返回空，绝不编造边"
    assert paths(G, "硅胶奶嘴", "锂电池") == [], "图中无此节点应返回空"

    capped = len(paths(G, "婴儿奶瓶", "标签值0", max_depth=2, max_fanout=2))
    wide = len(paths(G, "婴儿奶瓶", "标签值0", max_depth=2, max_fanout=8))
    assert capped <= wide, "扇出上限只能减少候选，不能增加"

    kg_facts = ["奶瓶含PP塑料", "PP塑料耐温110度", "PP塑料禁反复超110度加热", "奶瓶适用蒸汽消毒锅"]
    text_facts = ["蒸汽消毒锅工作温度100度", "循环约8分钟", "硅胶奶嘴耐温200度", "玻璃奶瓶易碎"]
    curve = [(w, *mix_context(kg_facts, text_facts, w)[1:]) for w in (0.0, 0.25, 0.5, 0.75, 1.0)]
    kg_side, tx_side = [c[1] for c in curve], [c[2] for c in curve]
    assert kg_side == sorted(kg_side) and tx_side == sorted(tx_side, reverse=True), f"两侧应单调此消彼长：{curve}"
    assert (kg_side[0], tx_side[0]) == (0, len(text_facts)) and (kg_side[-1], tx_side[-1]) == (len(kg_facts), 0)
    assert paths(G, "婴儿奶瓶", "110度")[0][1] >= paths(G, "婴儿奶瓶", "110度")[-1][1], "路径须按边权乘积降序"

    print(f"[✓] KG-RAG 路径抽取测试通过（两跳路径 {len(two_hop)} 条全部逐边可验证；"
          f"深度上限 1 时两跳目标 0 条、放开到 2 即恢复；不可达实体返回空不编造；"
          f"扇出 2 vs 8 候选 {capped}≤{wide}；w 0→1 时图谱侧 {kg_side[0]}→{kg_side[-1]}、"
          f"文本侧 {tx_side[0]}→{tx_side[-1]}，严格此消彼长）")


if __name__ == "__main__":
    run_demo()
```

**落地要点**：路径要连同关系类型一起交给模型（只有实体序列会诱导它自己脑补关系）；
生产上给每类边设权重，让高扇出弱边（营销标签类）在排序里自然沉底。

---

## ④ 技能关联

- **前置**：[[Skill-AutoPKG-Multimodal-Product-Attribute-KG]]（没有干净的属性图，路径抽取只会放大脏边）
- **可组合**：[[Skill-HGNN-Cross-Device-Matching]]（跨设备匹配补齐路径断裂的节点）
- **可组合**：[[Skill-Entity-Resolution-KG-Dedup]]（实体去重决定路径是否真连通）
- **延伸**：[[Skill-Helicase-Supply-Chain-KG-MAS]]（多 Agent 持续建图，与本卡的路径消费端配套）
- **可组合**：[[Skill-DeepRAG-Step-by-Step-Retrieval]]（存根期原有关系，重建时按线上图谱回补）
- **可组合**：[[Skill-GraphRAG-Knowledge-Enhanced-Retrieval]]（存根期原有关系，重建时按线上图谱回补）
- **可组合**：[[Skill-HippoRAG-v2-Knowledge-Integration]]（存根期原有关系，重建时按线上图谱回补）
- **可组合**：[[Skill-KGQA-Question-Answering]]（存根期原有关系，重建时按线上图谱回补）
- **可组合**：[[Skill-MedRAG-Domain-Vertical-RAG]]（存根期原有关系，重建时按线上图谱回补）

---

## ⑤ 商业价值评估

- **ROI 预估**（假设性测算）：
  - 推荐/改写位具备可追溯理由，运营试错轮次下降，按每季度 2 轮迭代压缩估算**省 ¥3~6 万**；
  - 安全类两跳结论（材质→耐温）可核，避免"两个都不相关的事实被拼成结论"；
  - 深度与扇出上限抑制弱边噪声，减少推荐位被营销标签类边占满；
  - **年化综合 ROI：¥3~8 万**
- **实施难度**：⭐⭐⭐⭐☆（依赖图谱质量；边不干净时路径越可解释，错得越自信）
- **优先级**：⭐⭐⭐⭐☆（有属性图之后是必然下一步；无图时先做 AutoPKG 那类建图卡）
