---
title: AI Crawler Access — 品牌被 AI 搜索看见的第一道门：569 家初创的 robots.txt 爬虫准入实证
doc_type: knowledge
module: 15-营销投放分析
topic: aicrawleraccess-geo-robots-strategy
status: stable
created: 2026-12-08
updated: 2026-12-08
owner: self
source: arXiv:2611.36714
roadmap_phase: phase4
expert_seats:
  - AGT-029
---

# Skill Card: AI 爬虫准入——GEO 时代品牌的底层入场券：不管理 robots.txt 就是把 AI 搜索可见度交给默认值

> **论文**：AI Crawler Access for AEO and GEO: How Startup Websites Treat AI Search and AI Training Crawlers in robots.txt (2026)
> **arXiv**：2611.36714 | **画布机制**: `C-035 品牌传播` | **席位**: `AGT-029`
> **反直觉来源**：569 个初创网站实证：**仅 17.9% 在 robots.txt 里声明了任何 AI 爬虫**——82.1% 的品牌对 AI 爬虫零管理、全靠默认值。更反直觉的细节：只有 0.5% 屏蔽 AI 搜索爬虫、3.2% 屏蔽训练爬虫——大家不是主动拒绝而是**根本不知道这道门存在**。SEO 时代品牌知道要管 sitemap 和 meta，GEO 时代的对应物是爬虫准入与内容供给结构——AI 搜索引用你的前提是爬虫能读到、读得对、读得全。**绝大多数品牌的 GEO 问题不是优化不够，而是连入场券都没领**。
> **业务桥**：立言席（AGT-029）GEO 基建层——母婴品牌出海，AI 搜索（ChatGPT/Perplexity/Google AI）已是母婴决策入口，爬虫准入是零成本高杠杆动作。

---

## ① 算法原理

### 核心思想

GEO 可见度链条的第一环是爬虫准入：AI 搜索爬虫（检索增强用）与 AI 训练爬虫（模型语料用）是两类不同资产，准入策略应分别设计——搜索爬虫决定「现在被不被引用」，训练爬虫决定「未来模型记不记得你」。

### 关键机制

- **准入三类**：显式欢迎/默认放任/显式屏蔽——82.1% 处于无意识的默认放任。
- **搜索≠训练**：搜索爬虫服务实时检索引用，训练爬虫服务长期模型记忆，策略应分离。
- **零成本杠杆**：robots.txt 是纯声明成本为零，但决定 AI 可见度链条的入口。

### 关键数字

569 家初创网站：17.9% 声明 AI 爬虫、82.1% 零管理、0.5% 屏蔽搜索爬虫、3.2% 屏蔽训练爬虫。

---

## ② 母婴出海应用案例

**AGT-029 的 GEO 准入三闸**：母婴决策（「吸奶器哪个好」「新生儿红屁屁怎么办」）正快速迁移到 AI 问答入口。第一闸，**爬虫准入审计与策略分离**——立即审计品牌站与独立站的 robots.txt：AI 搜索爬虫（GPTBot-检索类/PerplexityBot/ClaudeBot）显式欢迎、训练爬虫按内容资产策略单独决策（公开营销内容欢迎、用户数据与付费内容屏蔽）——搜索可见度是流量资产，训练语料是数据资产，一张 robots.txt 两本账；第二闸，**AI 可读内容结构改造**——爬虫能进来不等于读得懂：母婴产品页的结构化数据（成分/月龄适用/安全认证）必须用 schema.org 标记与清晰语义 HTML——AI 引用的是结构化事实不是营销文案，「食品级硅胶」写成图片就永远进不了 AI 答案；第三闸，**AI 引用监控月报**——每月抽样核心品类问题在主流 AI 搜索的引用情况：品牌被引用率、引用内容准确性、竞品对比位置——GEO 时代的品牌声量测量从「搜索排名」扩展到「AI 引用份额」，不测量就等于 invisible。

---

## ③ 代码模板

```python
"""GEO 准入：爬虫策略分离、结构化改造、引用监控"""

SEARCH_CRAWLERS = ["GPTBot-search", "PerplexityBot", "ClaudeBot-search"]
TRAIN_CRAWLERS = ["GPTBot", "CCBot", "anthropic-ai"]

def crawler_policy(asset_type: str) -> dict:
    """搜索与训练分离决策"""
    if asset_type in ["营销内容", "产品事实页", "帮助中心"]:
        return {"search": "欢迎", "training": "欢迎",
                "rule": "搜索可见度是流量资产——公开内容双欢迎"}
    if asset_type in ["用户数据", "付费内容", "社区私域"]:
        return {"search": "欢迎", "training": "屏蔽",
                "rule": "训练语料是数据资产——robots.txt 一张两本账"}
    return {"search": "待审计", "training": "待审计"}

def structured_gate(page: dict) -> dict:
    """AI 可读性=结构化事实"""
    if not page.get("schema_markup") and page.get("key_facts_in_images"):
        return {"ai_readable": False,
                "rule": "AI 引用的是结构化事实不是营销文案——「食品级硅胶」写成图片就永远进不了 AI 答案"}
    return {"ai_readable": True}

def citation_share_report(citations: dict) -> dict:
    """AI 引用份额月报"""
    total = citations.get("total_queries", 0)
    ours = citations.get("brand_cited", 0)
    share = ours / max(total, 1)
    return {"share": round(share, 3), "measured": True,
            "rule": "GEO 时代品牌声量从搜索排名扩展到 AI 引用份额——不测量就等于 invisible"}

# 场景 1：策略分离
p = crawler_policy("用户数据")
assert p["training"] == "屏蔽" and p["search"] == "欢迎"

# 场景 2：结构化
assert not structured_gate({"schema_markup": False, "key_facts_in_images": True})["ai_readable"]
assert structured_gate({"schema_markup": True})["ai_readable"]

# 场景 3：引用份额
r = citation_share_report({"total_queries": 100, "brand_cited": 23})
assert r["share"] == 0.23
print(f"[✓] GEO 三闸：训练/搜索分离、结构化门禁、引用份额 {r['share']}")
```


---

## ④ 技能关联

- GEO 防御联动：[Skill-GEO-Manipulation-Persuasion-Defense](../19-风控反欺诈/Skill-GEO-Manipulation-Persuasion-Defense.md)——准入是被看见，防御是不被操纵，GEO 一体两面
- 品牌危机联动：[Skill-BrandEval-Crisis-Communication-Dual-Track](../15-营销投放分析/Skill-BrandEval-Crisis-Communication-Dual-Track.md)——AI 引用错误信息是新型品牌危机源
- VOC 联动：[Skill-VOCNeeds-LLM-Extraction-Transform](../07-NLP-VOC/Skill-VOCNeeds-LLM-Extraction-Transform.md)——AI 问答中的品牌表述是新 VOC 渠道

---

## ⑤ 商业价值评估

| 维度 | 评估 |
|---|---|
| 落地难度 | 极低——robots.txt 修改是小时级动作 |
| 效果杠杆 | 高——AI 搜索是母婴决策增长最快的入口 |
| 风险点 | 引用内容准确性不可控，需持续监控 |
| 母婴适配 | 安全/成分事实结构化是母婴 AI 引用关键 |
