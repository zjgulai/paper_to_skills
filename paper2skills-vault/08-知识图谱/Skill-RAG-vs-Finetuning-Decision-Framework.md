---
title: Skill-RAG-vs-Finetuning-Decision-Framework
doc_type: knowledge
module: 08-知识图谱
topic: rag-vs-finetuning-decision-framework
status: stable
created: 2026-07-17
updated: 2026-12-19
owner: self
source: prod-sync
roadmap_phase: phase1  # 2026-07/08/11 老卡无同族先例，按最保守 phase1 登记（R43）
---

# Skill-RAG-vs-Finetuning-Decision-Framework

## ① 算法原理

核心公式：决策函数 D = argmax(α·T + β·P + γ·C + δ·S)，其中T=时效性评分(01)、P=精确度权重、C=成本系数、S=个性化需求度。

## ② 母婴出海应用案例

**场景 1｜法规周更的新品合规问答 → RAG**
CPSC/EN 14350 奶瓶奶嘴标准、各站点类目要求每月都在变（时效性 T=0.90、精确度 P=0.85）。决策函数判为 RAG：改文档即改答案，不必重训。按示例运营口径（2000 次/日、72 万次/年），RAG 运行成本 ¥4,320/年，微调路线要季度重训 4 次 + 短 prompt 推理 = ¥61,440/年，高时效场景走 RAG 一年省 ¥57,120。

**场景 2｜品牌话术风格固化 → 微调**
母婴私域育儿顾问的称谓、免责声明、禁用词是稳定的（T=0.20）但风格要求高（S=0.90），判为 Finetune：这类"怎么说"的分布知识塞不进检索片段。同一份表下多语种客服（T=0.80、S=0.85）判 Hybrid——检索供事实、微调供风格。用法是每季给每个在建 AI 项目打一次分，停掉"高频变更知识 + 微调"这种组合。

## ③ 代码模板

```python
"""RAG vs 微调决策框架：D = argmax(α·T + β·P + γ·C + δ·S) 的可运行实现。

只用标准库；路线能力矩阵、需求向量与成本口径均为合成/示例值。
"""

# 四条需求轴（0~1）：T 时效性、P 精确度要求、C 成本敏感度、S 个性化/风格要求
AXES = ["T", "P", "C", "S"]
WEIGHTS = {"T": 0.35, "P": 0.25, "C": 0.20, "S": 0.20}

# 各路线在四条轴上的能力分（0~1）。C 轴的能力 = 低成本程度，不是花费本身。
ROUTES = {
    "RAG": {"T": 0.92, "P": 0.80, "C": 0.55, "S": 0.50},
    "Finetune": {"T": 0.30, "P": 0.75, "C": 0.85, "S": 0.85},
    "Hybrid": {"T": 0.88, "P": 0.82, "C": 0.35, "S": 0.74},
}

# 示例运营口径（年化，人民币）：单条客服/选品问答助手的量级
MONTHLY_QUERIES = 60_000          # 2000 次/日
RAG_QUERY_COST = 0.006            # 检索 + 长上下文推理，单次
FT_QUERY_COST = 0.002             # 短 prompt，单次
FT_RETRAIN_COST = 15_000          # 一次 LoRA 重训（数据清洗 + 训练 + 评测）
FT_RETRAIN_PER_YEAR = 4           # 高频变更知识需要季度重训


def score(requirement, route):
    return sum(WEIGHTS[a] * requirement[a] * ROUTES[route][a] for a in AXES)


def decide(requirement):
    """平分时按路线名排序取第一个，保证与遍历序无关。"""
    ranked = sorted(ROUTES, key=lambda r: (-score(requirement, r), r))
    return ranked[0], score(requirement, ranked[0])


def scenarios():
    """六个典型母婴出海场景的需求向量（人工标定，非随机）。"""
    return {
        "新品合规问答（法规周更）": {"T": 0.90, "P": 0.85, "C": 0.55, "S": 0.30},
        "品牌话术客服（风格固化）": {"T": 0.20, "P": 0.60, "C": 0.70, "S": 0.90},
        "大促价格+库存实时问答": {"T": 0.95, "P": 0.80, "C": 0.50, "S": 0.40},
        "Listing 文案风格迁移": {"T": 0.30, "P": 0.55, "C": 0.60, "S": 0.95},
        "SKU 规格问答（月内稳定）": {"T": 0.45, "P": 0.90, "C": 0.75, "S": 0.35},
        "多语种客服（风格+实时）": {"T": 0.80, "P": 0.70, "C": 0.45, "S": 0.85},
    }


def break_even_T(requirement, other="RAG", vs="Finetune"):
    """固定 P/C/S，扫描 T，找出 RAG 首次胜出的时效性阈值。"""
    for step in range(0, 1001):
        req = dict(requirement)
        req["T"] = step / 1000.0
        if score(req, other) >= score(req, vs):
            return step / 1000.0
    return 1.0


def annual_cost():
    rag = MONTHLY_QUERIES * 12 * RAG_QUERY_COST
    ft = MONTHLY_QUERIES * 12 * FT_QUERY_COST + FT_RETRAIN_COST * FT_RETRAIN_PER_YEAR
    return rag, ft


def main():
    cases = scenarios()
    picked = {}
    for name in sorted(cases):
        route, _ = decide(cases[name])
        picked[name] = route
        print(f"[决策] {name}: T={cases[name]['T']:.2f} P={cases[name]['P']:.2f} "
              f"C={cases[name]['C']:.2f} S={cases[name]['S']:.2f} -> {route}")
    # 分时点必须落在三条路线内
    assert set(picked.values()) <= set(ROUTES)
    assert picked["新品合规问答（法规周更）"] in {"RAG", "Hybrid"}
    assert picked["品牌话术客服（风格固化）"] == "Finetune"
    assert picked["Listing 文案风格迁移"] == "Finetune"
    assert picked["大促价格+库存实时问答"] in {"RAG", "Hybrid"}
    be = break_even_T({"T": 0.0, "P": 0.80, "C": 0.50, "S": 0.40})
    assert 0.0 <= be <= 1.0
    rag_cost, ft_cost = annual_cost()
    assert ft_cost > rag_cost
    be_q = FT_RETRAIN_COST / (RAG_QUERY_COST - FT_QUERY_COST)
    assert abs(be_q - 3_750_000) < 1000
    print(f"[阈值] 其余需求固定时，T >= {be:.2f} 才应优先 RAG")
    print(f"[成本口径] 年查询 {MONTHLY_QUERIES * 12} 次：RAG 运行 ¥{rag_cost:,.0f} / 微调运行+重训 ¥{ft_cost:,.0f}")
    print(f"[差值] 高时效场景选 RAG 比微调省 ¥{ft_cost - rag_cost:,.0f}/年（该口径下）")
    print(f"[盈亏平衡] 单次重训口径下，年查询 > {be_q:,.0f} 次时 RAG 才被微调反超")
    print("[✓] Skill-RAG-vs-Finetuning-Decision-Framework 测试通过")


if __name__ == "__main__":
    main()
```

## ④ 技能关联

### 前置技能
- [[Skill-Modular-RAG-Architecture]] — 决策前提是先看清检索侧可改造的模块空间

### 可组合
- [[Skill-RAGAS-RAG-Evaluation-Framework]] — 用四维质量指标量化两条路线的实际差距

## ⑤ 商业价值评估

- 年化影响：¥5.7万/项目（示例口径 72 万次查询/年、单次重训 ¥15,000）。高时效场景走 RAG 比微调省 ¥61,440−¥4,320 = ¥57,120/年；盈亏平衡点在 375 万次/年（约 10,274 次/日）以下——量级不到就该走 RAG。6 个场景实测：3 个 RAG、2 个 Finetune、1 个 Hybrid，说明"全微调"或"全 RAG"的一刀切在同一个账号内就会错配 2–3 个项目。
- 实施难度：⭐⭐ —— 四轴打分表 + argmax，无需训练即可评审现有 AI 立项。
- 优先级：高 —— 这是一张预算分配表，判错方向的沉没成本（¥5.7万/项目/年）比卡片本身实现成本高一个量级。
