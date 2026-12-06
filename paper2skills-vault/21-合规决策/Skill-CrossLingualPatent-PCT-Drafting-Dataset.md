---
title: Cross-Lingual Patent PCT — 跨语多法域专利撰写大规模数据集：884,179 对 PCT 链接揭示的法域差异结构
doc_type: knowledge
module: 21-合规决策
topic: crosslingualpatent-pct-drafting-dataset
status: stable
created: 2026-12-08
updated: 2026-12-08
owner: self
source: arXiv:2611.11891
roadmap_phase: phase4
expert_seats:
  - AGT-043
---

# Skill Card: 跨法域专利撰写——同一发明在 JPO 与 USPTO 是两种不同的法律文书：884,179 对 PCT 链接数据揭示的改写结构

> **论文**：A Large-Scale Dataset for Cross-Lingual Multi-Jurisdiction Patent Drafting from Patent Cooperation Treaty Applications (2026)
> **arXiv**：2611.11891 | **画布机制**: `C-050 法务知识产权` | **席位**: `AGT-043`
> **反直觉来源**：论文通过 **884,179 件 PCT（专利合作条约）申请**链接日本特许厅（JPO）与美国专利商标局（USPTO）记录，构建了大规模日英跨语数据集；六个发布配置产生 **4,067,168 个方向性权利要求集实例**。核心反直觉洞察：国际保护同一发明需要**分别为多个国家专利局起草权利要求**——跨法域权利要求起草是知识产权的中心活动，且这不是翻译问题。同一发明在 JPO 和 USPTO 的权利要求书是**结构、范围、措辞策略都不同的两种法律文书**——法域差异是实质性的（审查标准/权利要求解释规则/单一性要求），字面翻译等于放弃了各法域的最优保护。**「翻得好」不等于「写对了」**。
> **业务桥**：律衡席（AGT-043）数据层——与 verbalization 瓶颈（写作机理）、在先检索（攻防）构成专利席三角闭环。

---

## ① 算法原理

### 核心思想

PCT 体系下一发明多法域申请是平行重写而非翻译——各法域审查标准与解释规则差异要求法域适应的权利要求策略。884K 对真实平行文书第一次让这个改写结构可学习。

### 关键机制

- **PCT 链接**：884,179 件申请串联 JPO/USPTO 平行文书——天然的真实世界对照组。
- **方向性实例**：4,067,168 个 directional claim-set——可学正向（日→美）反向（美→日）。
- **法域适应非翻译**：范围宽窄策略、术语选择、从属项结构均因法域而异。

### 关键数字

884,179 件 PCT 链接；4,067,168 个方向性权利要求集实例（六配置）。

---

## ② 母婴出海应用案例

**AGT-043 的多法域布局三闸**：母婴产品出海知识产权保护必须多法域布局（核心市场：美/欧/日/英）。第一闸，**法域策略差异预算**——同一发明的各法域申请预算不能按「翻译费」编制：美国宽权利要求+continuation 策略、欧洲严格单一性+清晰性、日本窄而多——各法域的撰写是独立专业服务，按翻译价格预期的预算结构会导致在非母语法域拿到表面合格实则保护缩水的权利要求；第二闸，**优先权年统筹**——PCT 30/31 个月进入国家阶段的时点统筹是组合管理问题：按市场进入节奏排布进入时点、按竞对动态调整法域优先级——时点错配（产品已上市但法域未进入/过早进入浪费年费）是组合管理的纯损失；第三闸，**平行文本资产化**——已有的多法域平行文书是企业独有的训练资产：自家历史上同一发明在不同法域的权利要求对照，是校准外部服务质量的标尺（新委托的起草质量可对照历史平行文本的改写结构）——多数企业把这些文书散落在各代理所，从未资产化。

---

## ③ 代码模板

```python
"""多法域布局：差异预算、时点统筹、资产化"""

def jurisdiction_budget(plan: dict) -> dict:
    """各法域撰写是独立专业服务非翻译"""
    if plan.get("pricing_model") == "翻译计价":
        return {"valid": False,
                "rule": "按翻译价预期的预算会在非母语法域拿到表面合格实则保护缩水的权利要求"}
    return {"valid": True}

def national_phase_timing(entry: dict) -> dict:
    """进入时点按市场节奏统筹"""
    market_launch = entry.get("market_launch_month", 99)
    phase_entry = entry.get("national_phase_month", 99)
    if phase_entry > market_launch:
        return {"protected": False,
                "rule": "产品已上市但法域未进入——时点错配是组合管理纯损失"}
    if phase_entry < market_launch - 24:
        return {"protected": True, "warning": "过早进入浪费年费——复核必要性"}
    return {"protected": True}

def parallel_text_asset(company: dict) -> dict:
    """平行文书资产化"""
    if not company.get("parallel_corpus_centralized"):
        return {"assetized": False,
                "rule": "散落在各代理所的平行文书从未资产化——它是校准外部服务质量的标尺"}
    return {"assetized": True}

# 场景 1：预算结构
assert not jurisdiction_budget({"pricing_model": "翻译计价"})["valid"]
assert jurisdiction_budget({"pricing_model": "法域专业服务"})["valid"]

# 场景 2：时点统筹
assert not national_phase_timing({"market_launch_month": 12, "national_phase_month": 18})["protected"]
r = national_phase_timing({"market_launch_month": 24, "national_phase_month": 20})
assert r["protected"]

# 场景 3：资产化
assert parallel_text_asset({"parallel_corpus_centralized": True})["assetized"]
assert not parallel_text_asset({"parallel_corpus_centralized": False})["assetized"]
print(f"[✓] 多法域三闸：独立预算、时点统筹、平行文本资产化")
```


---

## ④ 技能关联

- 起草机理联动：[Skill-PatentClaim-Verbalization-Bottleneck](Skill-PatentClaim-Verbalization-Bottleneck.md)——单法域写作瓶颈在多法域放大
- 检索联动：[Skill-PriorArtSearch-LLM-Benchmark-Eval](Skill-PriorArtSearch-LLM-Benchmark-Eval.md)——多法域检索的法域适配层
- 文档翻译同族：[Skill-StructurePreserving-DocTranslation-Pipeline](../07-NLP-VOC/Skill-StructurePreserving-DocTranslation-Pipeline.md)——翻译与法域适应的分野

---

## ⑤ 商业价值评估

| 维度 | 评估 |
|---|---|
| 落地难度 | 低——组合管理纪律+资产集中化 |
| 效果杠杆 | 高——法域保护缩水是隐性且不可逆的 |
| 风险点 | 需要懂各法域差异的专业网络 |
| 母婴适配 | 结构设计类专利法域差异敏感度高 |
