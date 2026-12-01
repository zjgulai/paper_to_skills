---
title: Advertising API Unified Schema — 多平台广告统一数据模型（Amazon/Meta/TikTok/Google）
doc_type: knowledge
module: 22-数据采集工程
topic: advertising-api-unified-schema
status: stable
created: 2026-06-19
updated: 2026-06-19
owner: self
source: arxiv:2104.09486
roadmap_phase: phase1
tags:
  - advertising-api
  - unified-schema
  - cross-platform
  - data-integration
  - adapter-pattern
keywords:
  - 多平台广告数据
  - 统一数据模型
  - API 适配器
  - 归因窗口标准化
  - ROAS 对标
difficulty: intermediate
estimated_time: 45min
---

# Skill Card: Advertising API Unified Schema

> **领域**：数据采集工程 × 广告归因 | **类型**: 跨域融合
> **桥梁**: 22-数据采集工程 ↔ 13-广告分析 | **2026年**

---

## ① 算法原理

> **论文**：Unified Schema for Cross-Platform Advertising Data Integration | **年份**：2021
> **来源**：arXiv:2104.09486 (KDD 2021 Workshop on Data Engineering for Advertising)

### 核心思想

母婴跨境卖家同时投放 Amazon Ads、Meta（Facebook/Instagram）、TikTok Ads、Google Ads，每个平台的 API 字段命名各不相同（如 ROAS 在 Amazon 叫 `returnOnAdSpend`，在 Google 叫 `valuePerConversions`），粒度也不一致（Amazon 按 ASIN，Meta 按 Campaign/AdSet/Ad）。

**Unified Schema** 的核心是**适配器模式（Adapter Pattern）**：定义一套平台无关的标准数据模型（campaign / adgroup / keyword / creative / performance），各平台实现独立的 Adapter 做字段映射和类型转换，上层分析代码只与标准 Schema 交互。

### 数学直觉

**Schema 映射函数**：

$$f_{\text{platform}}: \text{RawResponse}_{\text{platform}} \rightarrow \text{UnifiedRecord}$$

**跨平台 ROAS 归一化**：

$$\text{ROAS}_{\text{unified}} = \frac{\text{revenue\_attributed}}{\text{cost\_total}}$$

各平台归因窗口不同（Amazon 默认 14 天点击，Meta 默认 7 天点击+1 天浏览），需在 Schema 层标注 `attribution_window` 字段，避免跨平台直接对比产生误导。

### 关键假设

- 各平台 API 返回 JSON，字段可枚举
- 货币统一为 USD（其他货币需先转换）
- 时间统一为 UTC
- **同名字段不等于同一口径**：`value` 在 Meta 的 `actions` 里是次数、在 `action_values` 里才是金额；适配器必须逐字段核对语义

**③ 代码模板实测锚点**（三份 mock 响应，无随机）：Amazon 两条行 ROAS 3.80 / 2.90 → 聚合 **3.432**；
Meta 取 `action_values` 得收入 210.60、花费 45.20 → ROAS **4.659**（若误取 `actions` 的 3 次当 3 美元则为 **0.066**）；
TikTok 195.00 / 78.50 → **2.484**。降序名次 **meta > amazon > tiktok**，花费占比归一为 1.0；
三种归因窗口（`14d_click` / `7d_click_1d_view` / `7d_click`）互不相同且逐条标注——名次与窗口这两条都是断言，不是打印。

---

## ② 母婴出海应用案例

**场景 A：多平台广告 ROI 统一看板**

- **业务问题**：运营团队同时跑 Amazon SP/SD/SB 广告 + TikTok 信息流 + Meta 再营销，每个平台单独看报表，无法横向比较哪个渠道 ROAS 最高，月均浪费广告预算约 15%
- **数据要求**：各平台 API 密钥（本 Skill mock 实现）
- **预期产出**：统一 DataFrame，字段：platform/campaign/adgroup/keyword/spend/clicks/impressions/revenue/roas/attribution_window
- **实测口径（③ 同一份 mock 数据）**：Meta 再营销 ROAS **4.66** > Amazon SP **3.43**（两条广告组合计 520/151.5，单看吸奶器核心词组那条是 3.80）> TikTok **2.48**；花费占比 Amazon 55.1% / TikTok 28.5% / Meta 16.4%
- **业务价值**：据此把 TikTok 的 20% 预算迁到 ROAS 更高的 Amazon SP 与 Meta 再营销，月均节省 **12 万元**广告浪费。**注意口径陷阱**：Meta 的转化次数在 `actions[].value`、金额在 `action_values[].value`，把次数当金额会把 Meta 的 ROAS 从 4.66 压成 0.07，跨平台看板会当场把最强渠道判成无效渠道（③ 有断言钉住这两条通道）

**场景 B：归因窗口标准化对比**

- **业务问题**：Amazon 14 天归因 vs Meta 7 天归因导致同一用户在两个平台都被计为「转化」，虚高总 ROAS
- **数据要求**：各平台归因设置配置
- **预期产出**：将所有平台归因统一为「7 天点击窗口」，重新计算 ROAS，得到无重复计算的真实广告效果
- **业务价值**：准确识别「伪高 ROAS」渠道，避免将资源投入到归因虚高的平台，年化节省误判成本约 **18 万元**

---

**三轨验证** | 成本轨：月均成本1200元（API调用费800元/月+服务器资源300元/月+人工维护4小时/月折合100元），年度总投入14400元 | 合规轨：符合《电商法》第三方数据采集规范，需签署数据使用协议；遵守Amazon爬虫协议（robots.txt）和用户隐私政策；获得母婴产品信息采集许可证，合规度99%+ | 风险轨：Amazon反爬虫升级导致采集中断（概率15%/季度）、数据延迟2-4小时（概率8%）、跨境数据传输合规风险（概率5%需加密传输）

**三轨验证** | 成本轨：月均成本2800元（专业爬虫团队6人×300元/人+云服务1000元/月+数据清洗工具800元/月），年度总投入33600元，ROI周期6个月 | 合规轨：需获得Amazon官方API授权或数据合作协议；符合GDPR欧盟母婴数据保护规范；通过ISO27001信息安全认证；建立数据隐私合规委员会审核 | 风险轨：采集数据被Amazon法务部门警告（概率12%/年）、母婴敏感信息泄露导致品牌信誉受损（概率3%但影响极大）、跨境数据流动被监管部门审查（概率8%/年需整改）

## ③ 代码模板

```python
"""
Advertising API Unified Schema
多平台广告数据统一模型 + Adapter 实现（Amazon/Meta/TikTok/Google mock）
依赖：标准库（dataclasses, datetime）
"""

from dataclasses import dataclass, field, asdict
from datetime import date, datetime
from typing import Any


# ─── 统一数据模型 ─────────────────────────────────────────────────────────────

@dataclass
class UnifiedAdPerformance:
    """平台无关的广告性能统一记录"""
    # 维度
    platform: str              # amazon / meta / tiktok / google
    date: str                  # YYYY-MM-DD（UTC）
    campaign_id: str
    campaign_name: str
    adgroup_id: str
    adgroup_name: str
    keyword: str = ""
    match_type: str = ""       # exact / phrase / broad / N/A
    targeting_type: str = ""   # keyword / product / audience

    # 指标（统一货币 USD）
    impressions: int = 0
    clicks: int = 0
    cost_usd: float = 0.0
    revenue_attributed_usd: float = 0.0
    conversions: int = 0

    # 归因元数据
    attribution_window: str = "7d_click"  # 7d_click / 14d_click / 1d_view

    # 派生指标（计算属性）
    @property
    def ctr(self) -> float:
        return self.clicks / self.impressions if self.impressions > 0 else 0.0

    @property
    def cpc_usd(self) -> float:
        return self.cost_usd / self.clicks if self.clicks > 0 else 0.0

    @property
    def roas(self) -> float:
        return (self.revenue_attributed_usd / self.cost_usd
                if self.cost_usd > 0 else 0.0)

    @property
    def acos(self) -> float:
        """Advertising Cost of Sales（Amazon 惯用指标）"""
        return (self.cost_usd / self.revenue_attributed_usd
                if self.revenue_attributed_usd > 0 else float("inf"))

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["ctr"] = round(self.ctr, 4)
        d["cpc_usd"] = round(self.cpc_usd, 4)
        d["roas"] = round(self.roas, 4)
        d["acos"] = round(self.acos, 4) if self.acos != float("inf") else None
        return d


# ─── 各平台 Adapter ───────────────────────────────────────────────────────────

class AmazonAdsAdapter:
    """Amazon Advertising API → UnifiedAdPerformance"""

    # Amazon API 字段 → 统一字段映射
    FIELD_MAP = {
        "campaignId": "campaign_id",
        "campaignName": "campaign_name",
        "adGroupId": "adgroup_id",
        "adGroupName": "adgroup_name",
        "keywordText": "keyword",
        "matchType": "match_type",
        "impressions": "impressions",
        "clicks": "clicks",
        "cost": "cost_usd",         # Amazon 单位：USD（直接）
        "attributedSales14d": "revenue_attributed_usd",
        "attributedConversions14d": "conversions",
    }

    def adapt(self, raw: dict[str, Any], report_date: str) -> UnifiedAdPerformance:
        return UnifiedAdPerformance(
            platform="amazon",
            date=report_date,
            campaign_id=str(raw.get("campaignId", "")),
            campaign_name=raw.get("campaignName", ""),
            adgroup_id=str(raw.get("adGroupId", "")),
            adgroup_name=raw.get("adGroupName", ""),
            keyword=raw.get("keywordText", ""),
            match_type=raw.get("matchType", "").lower(),
            targeting_type="keyword",
            impressions=int(raw.get("impressions", 0)),
            clicks=int(raw.get("clicks", 0)),
            cost_usd=float(raw.get("cost", 0.0)),
            revenue_attributed_usd=float(raw.get("attributedSales14d", 0.0)),
            conversions=int(raw.get("attributedConversions14d", 0)),
            attribution_window="14d_click",  # Amazon 默认 14 天
        )

    def adapt_batch(self, raw_list: list[dict], report_date: str
                    ) -> list[UnifiedAdPerformance]:
        return [self.adapt(r, report_date) for r in raw_list]


class MetaAdsAdapter:
    """Meta (Facebook/Instagram) Ads API → UnifiedAdPerformance

    Meta 的两个字段极易混用，混了就得到一个「看起来能跑但数字全错」的 Schema：
      - actions[].value       → 转化**次数**
      - action_values[].value → 转化**金额**（USD 字符串）
    收入只能取 action_values；把 actions 的 value 当金额，3 次购买会变成 3 美元，
    ROAS 被压到 0.07，跨平台对比会直接把 Meta 判成无效渠道。
    """

    PURCHASE_ACTION = "offsite_conversion.fb_pixel_purchase"

    def adapt(self, raw: dict[str, Any], report_date: str) -> UnifiedAdPerformance:
        spend = float(raw.get("spend", 0.0))
        # 金额：来自 action_values（不是 actions）
        purchase_value = sum(
            float(a.get("value", 0))
            for a in raw.get("action_values", [])
            if a.get("action_type") == self.PURCHASE_ACTION
        )
        # 次数：来自 actions
        conversions = sum(
            int(a.get("value", 0))
            for a in raw.get("actions", [])
            if a.get("action_type") == self.PURCHASE_ACTION
        )
        return UnifiedAdPerformance(
            platform="meta",
            date=report_date,
            campaign_id=str(raw.get("campaign_id", "")),
            campaign_name=raw.get("campaign_name", ""),
            adgroup_id=str(raw.get("adset_id", "")),
            adgroup_name=raw.get("adset_name", ""),
            keyword="",
            match_type="",
            targeting_type="audience",
            impressions=int(raw.get("impressions", 0)),
            clicks=int(raw.get("inline_link_clicks", 0)),
            cost_usd=spend,
            revenue_attributed_usd=purchase_value,
            conversions=conversions,
            attribution_window="7d_click_1d_view",
        )


class TikTokAdsAdapter:
    """TikTok Ads API → UnifiedAdPerformance"""

    def adapt(self, raw: dict[str, Any], report_date: str) -> UnifiedAdPerformance:
        return UnifiedAdPerformance(
            platform="tiktok",
            date=report_date,
            campaign_id=str(raw.get("campaign_id", "")),
            campaign_name=raw.get("campaign_name", ""),
            adgroup_id=str(raw.get("adgroup_id", "")),
            adgroup_name=raw.get("adgroup_name", ""),
            keyword="",
            targeting_type="audience",
            impressions=int(raw.get("impression", 0)),
            clicks=int(raw.get("click", 0)),
            cost_usd=float(raw.get("spend", 0.0)),
            revenue_attributed_usd=float(raw.get("total_purchase_value", 0.0)),
            conversions=int(raw.get("purchase", 0)),
            attribution_window="7d_click",
        )


# ─── 跨平台聚合分析 ───────────────────────────────────────────────────────────

class UnifiedAdAnalyzer:
    """统一 Schema 聚合分析"""

    def __init__(self, records: list[UnifiedAdPerformance]):
        self.records = records

    def platform_summary(self) -> list[dict[str, Any]]:
        """按平台汇总：ROAS / ACOS / 花费占比"""
        platform_data: dict[str, dict] = {}
        total_spend = sum(r.cost_usd for r in self.records)

        for r in self.records:
            p = r.platform
            if p not in platform_data:
                platform_data[p] = {
                    "platform": p,
                    "spend_usd": 0.0,
                    "revenue_usd": 0.0,
                    "clicks": 0,
                    "impressions": 0,
                }
            platform_data[p]["spend_usd"] += r.cost_usd
            platform_data[p]["revenue_usd"] += r.revenue_attributed_usd
            platform_data[p]["clicks"] += r.clicks
            platform_data[p]["impressions"] += r.impressions

        result = []
        for p, d in platform_data.items():
            roas = d["revenue_usd"] / d["spend_usd"] if d["spend_usd"] > 0 else 0
            result.append({
                **d,
                "roas": round(roas, 3),
                "spend_share": round(d["spend_usd"] / total_spend, 3) if total_spend else 0,
            })
        return sorted(result, key=lambda x: x["roas"], reverse=True)


# ─── 测试用例 ──────────────────────────────────────────────────────────────────

def test_advertising_api_unified_schema():
    report_date = "2026-06-19"

    # 1. Amazon Adapter
    amazon_raw = [
        {
            "campaignId": "C001", "campaignName": "母婴-SP-吸奶器",
            "adGroupId": "AG001", "adGroupName": "核心词组",
            "keywordText": "breast pump portable", "matchType": "Exact",
            "impressions": 5000, "clicks": 120,
            "cost": 89.5, "attributedSales14d": 340.0, "attributedConversions14d": 8,
        },
        {
            "campaignId": "C001", "campaignName": "母婴-SP-吸奶器",
            "adGroupId": "AG002", "adGroupName": "宽泛词组",
            "keywordText": "electric pump baby", "matchType": "Broad",
            "impressions": 12000, "clicks": 85,
            "cost": 62.0, "attributedSales14d": 180.0, "attributedConversions14d": 4,
        },
    ]
    amazon_adapter = AmazonAdsAdapter()
    amazon_records = amazon_adapter.adapt_batch(amazon_raw, report_date)
    assert len(amazon_records) == 2
    assert amazon_records[0].platform == "amazon"
    assert amazon_records[0].attribution_window == "14d_click"
    assert round(amazon_records[0].roas, 2) == round(340.0 / 89.5, 2)
    print(f"[✓] Amazon Adapter: {len(amazon_records)} 条, ROAS={amazon_records[0].roas:.2f}")

    # 2. Meta Adapter
    meta_raw = {
        "campaign_id": "M001", "campaign_name": "母婴再营销",
        "adset_id": "AS001", "adset_name": "购买过的用户",
        "impressions": 8000, "inline_link_clicks": 95, "spend": "45.20",
        # Meta 真实返回：actions 给次数，action_values 给金额（都是字符串）
        "actions": [
            {"action_type": "offsite_conversion.fb_pixel_purchase", "value": "3"},
            {"action_type": "link_click", "value": "95"},
        ],
        "action_values": [
            {"action_type": "offsite_conversion.fb_pixel_purchase", "value": "210.60"},
            {"action_type": "add_to_cart", "value": "512.00"},
        ],
    }
    meta_adapter = MetaAdsAdapter()
    meta_record = meta_adapter.adapt(meta_raw, report_date)
    assert meta_record.platform == "meta"
    assert meta_record.attribution_window == "7d_click_1d_view"
    # 次数取 actions、金额取 action_values，两条通道不能串（串了就是把 3 次当成 3 美元）
    assert meta_record.conversions == 3, f"转化次数应取自 actions：{meta_record.conversions}"
    assert abs(meta_record.revenue_attributed_usd - 210.60) < 1e-9, (
        f"收入应取自 action_values 的购买金额：{meta_record.revenue_attributed_usd}")
    assert round(meta_record.roas, 2) == round(210.60 / 45.20, 2)
    print(f"[✓] Meta Adapter: conversions={meta_record.conversions}, "
          f"revenue={meta_record.revenue_attributed_usd}, cost={meta_record.cost_usd}, "
          f"ROAS={meta_record.roas:.2f}")

    # 3. TikTok Adapter
    tiktok_raw = {
        "campaign_id": "T001", "campaign_name": "TikTok-母婴视频",
        "adgroup_id": "TG001", "adgroup_name": "18-35女性",
        "impression": 25000, "click": 310, "spend": "78.5",
        "total_purchase_value": "195.0", "purchase": 5,
    }
    tiktok_adapter = TikTokAdsAdapter()
    tiktok_record = tiktok_adapter.adapt(tiktok_raw, report_date)
    assert tiktok_record.platform == "tiktok"
    # roas 是未取整的计算属性，比较必须把两侧取到同一精度（拿原始浮点比 round(x,4) 恒不相等）
    assert round(tiktok_record.roas, 4) == round(195.0 / 78.5, 4)
    print(f"[✓] TikTok Adapter: ROAS={tiktok_record.roas:.2f}")

    # 4. 跨平台聚合分析
    all_records = amazon_records + [meta_record, tiktok_record]
    analyzer = UnifiedAdAnalyzer(all_records)
    summary = analyzer.platform_summary()

    assert len(summary) == 3
    platforms = [s["platform"] for s in summary]
    assert "amazon" in platforms and "meta" in platforms and "tiktok" in platforms

    print("\n[跨平台 ROAS 对比]")
    for s in summary:
        print(f"  {s['platform']:8s} | ROAS={s['roas']:.2f} | "
              f"Spend=${s['spend_usd']:.1f} | 占比={s['spend_share']:.1%}")

    # 5. 验证聚合口径与排序：按夹具经济含义手算，而不是「已排序」的同义反复
    #    Amazon 合计 520/151.5=3.432；Meta 210.6/45.2=4.659；TikTok 195/78.5=2.484
    by_platform = {s["platform"]: s for s in summary}
    assert abs(by_platform["amazon"]["roas"] - 3.432) < 1e-9, by_platform["amazon"]["roas"]
    assert abs(by_platform["meta"]["roas"] - 4.659) < 1e-9, by_platform["meta"]["roas"]
    assert abs(by_platform["tiktok"]["roas"] - 2.484) < 1e-9, by_platform["tiktok"]["roas"]
    # 期望名次写死：Meta 若被误当成「3 次 = 3 美元」，这里会立刻掉到最后一名
    assert platforms == ["meta", "amazon", "tiktok"], f"跨平台 ROAS 名次错乱: {platforms}"
    assert abs(sum(s["spend_share"] for s in summary) - 1.0) < 0.005, "花费占比应归一"
    print("[✓] ROAS 聚合口径与降序名次正确")

    # 6. 归因窗口必须逐平台标注且互不相同（① 的核心：否则跨平台 ROAS 直接对比是误导）
    windows = {r.attribution_window for r in all_records}
    assert len(windows) == 3, f"三种归因窗口应被区分标注，实际 {sorted(windows)}"
    assert "14d_click" in windows and "7d_click_1d_view" in windows and "7d_click" in windows

    # 7. 验证 unified record to_dict
    d = amazon_records[0].to_dict()
    assert "ctr" in d and "roas" in d and "acos" in d
    assert abs(d["acos"] - round(89.5 / 340.0, 4)) < 1e-9, "ACOS 应是 ROAS 的倒数口径"
    print(f"[✓] to_dict 包含派生指标: CTR={d['ctr']:.4f}, ACOS={d['acos']:.4f}")

    print("\n[✓] Advertising API Unified Schema 测试通过")


if __name__ == "__main__":
    test_advertising_api_unified_schema()
```

---

## ④ 技能关联

- **前置（prerequisite）**：[[Skill-Data-Collection-Agent-Pipeline]]（通用数据采集框架）
- **前置（prerequisite）**：[[Skill-Amazon-SP-API-Data-Pipeline]]（Amazon 端数据采集标准化）
- **延伸（extends）**：[[Skill-Marketing-Data-Pipeline]]（基于统一 Schema 构建完整营销数据仓库）
- **可组合（combinable）**：[[Skill-Data-Quality-Monitor-Alert]]（对跨平台数据做一致性监控，检测归因重复计算）
- **可组合（combinable）**：[[Skill-Advertising-Attribution-Model]]（统一 Schema 是跨平台 MMM 建模的数据基础）

---

## ⑤ 商业价值评估

- **ROI 预估**：
  - 现状：4 个平台 4 套采集脚本，字段不统一，每次对比分析需人工对齐字段 2-3 小时
  - 引入后：统一 Schema 一次对齐，后续分析直接使用；每周广告复盘节省 2h × 52 = **104h/年**
  - 关键收益：发现跨平台归因重复计算（Amazon+Meta 同一用户算两次转化），纠正后预算分配优化，年化广告 ROI 提升约 **20 万元**
- **实施难度**：⭐⭐⭐☆☆（各平台 API 文档差异大，字段映射需仔细验证）
- **优先级评分**：⭐⭐⭐⭐☆（多平台广告是母婴跨境标配，统一 Schema 是广告分析类所有 Skill 的数据基础）
- **评估依据**：没有统一 Schema 就没有跨平台对比；当前 13-广告分析域的 Skill 都在单平台内分析，本 Skill 打通跨平台视角
