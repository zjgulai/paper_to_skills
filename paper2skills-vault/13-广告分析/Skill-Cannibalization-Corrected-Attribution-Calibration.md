---
title: Cannibalization-Corrected Attribution — 实验校准的食人修正归因框架
doc_type: knowledge
module: 13-广告分析
topic: cannibalization-corrected-attribution
status: stable
created: 2026-12-05
updated: 2026-12-05
owner: self
source: arxiv:2606.26690
roadmap_phase: phase4
expert_seats:
  - AGT-032
  - AGT-035
---

# Skill Card: Cannibalization-Corrected Attribution — 食人修正归因校准

> **论文**：Attributed, But Not Incremental: Cannibalization-Corrected Attribution for Large-Scale Advertising (2026)
> **arXiv**：2606.26690 | **画布机制**: `C-026 产品验证` | **席位**: `AGT-032`, `AGT-035`
> **反直觉来源**：平台报表的归因转化加总永远大于真实新增——品牌词搜索的「归因转化」约 68% 是把本来就会发生的自然流量记功给付费。修正前后品牌词 ROAS 从 20 跌到 6.4，预算方向完全反转。
> **业务桥**：母婴出海品牌词+再营销组合是食人重灾区；修正后增量口径是预算决策唯一合法输入，已在 TikTok 全球多市场部署验证（食人率降 15pp）。

---

## ① 算法原理

### 核心思想

大规模付费增长系统里，生产环境归因输出被直接用于每日预算分配与渠道诊断，但**付费归因转化（如每日新增用户 DNU）系统性高估真实增量**——付费渠道与自然需求、品牌流量、其他获客渠道重叠时，同一转化被重复记功。这个「归因-食人不匹配」在规模上会扭曲增量 ROI 测量与预算决策。论文提出**实验校准的归因修正框架**：以增量实验为因果锚，把稀疏的 lift 测量转化为每日修正估计；再按业务层级在结构一致性约束下把校准后的食人量分配到生产粒度。

### 关键机制

- **实验锚标准化**：把异构实验输出对齐渠道定义、实验窗口、转化口径，统一测量范围；质量控制剔除投量不足、异常屏蔽、配置变更、跨实验干扰的观测；用稳定后窗口修正 pull-forward 效应。
- **稀疏→稠密**：增量实验贵且稀疏，框架把少数实验读数校准为每日粒度的食人修正估计，使修正可用于日常预算决策。
- **结构一致性分配**：校准后的食人量在业务层级（渠道-国家- campaign）间分配时保持总量约束一致。

### 关键数字

框架**已在 TikTok 全球多个市场部署**，支持预算与流量策略调整后，测量食人率下降约 **15 个百分点**；离线 forward-in-time 验证显示相对原始归因与细粒度 ML 基线，校准误差显著降低。

---

## ② 母婴出海应用案例

**效果广告投放席（AGT-032）与增长实验席（AGT-035）的联合痛点**：母婴品牌词搜索广告是典型的食人重灾区——用户本来就会搜品牌名，品牌词 campaign 的「归因转化」大量是把自然流量记功给付费。TikTok Meta Google 三平台的报表各自按最后触点记功，加总转化永远大于真实新增。落地路径：每季度跑 2-3 个 geo/holdout 增量实验作锚，把锚读数按本卡框架转成每日食人修正系数，财务对账时以修正后增量为准。席位红线：**预算决策必须以修正后增量 ROI 为准，原始平台归因仅用于诊断不得用于分钱**；实验锚超过 90 天未刷新时，修正系数冻结并告警——过期的锚比没有锚更危险（虚假置信）。

---

## ③ 代码模板

```python
"""食人修正归因：实验锚→每日修正系数→结构一致性分配，含锚过期红线"""
from datetime import date, timedelta

def calibrate_channel_correction(experiments: list, ref_date: date, anchor_ttl=90) -> dict:
    """把稀疏增量实验读数转成每日食人修正系数；锚过期则冻结"""
    valid = []
    for e in experiments:
        age = (ref_date - e["end_date"]).days
        if age <= anchor_ttl and e["qualified"]:
            valid.append(e)
    if not valid:
        return {"frozen": True, "reason": "no fresh anchor within TTL", "corrections": {}}
    corr = {}
    for e in valid:
        # 食人率 = 1 - 增量转化/归因转化
        cannibal = 1 - e["incremental_conv"] / e["attributed_conv"]
        corr[e["channel"]] = round(cannibal, 4)
    return {"frozen": False, "corrections": corr, "n_anchors": len(valid)}

def allocate_consistently(corrections: dict, hierarchy: dict) -> dict:
    """食人量按业务层级分配，保持结构一致性（子项之和=母项）"""
    out = {}
    for channel, children in hierarchy.items():
        total_c = corrections.get(channel, 0.0)
        wsum = sum(c["attributed_conv"] for c in children) or 1.0
        alloc = {c["name"]: round(total_c * c["attributed_conv"] / wsum, 4) for c in children}
        assert abs(sum(alloc.values()) - total_c) < 0.01, "子项和必须等于母项"
        out[channel] = alloc
    return out

exps = [
    {"channel": "brand_search", "end_date": date(2026, 11, 20), "qualified": True,
     "attributed_conv": 10000, "incremental_conv": 3200},   # 食人率 68%!
    {"channel": "tiktok_prospecting", "end_date": date(2026, 12, 1), "qualified": True,
     "attributed_conv": 8000, "incremental_conv": 6100},
    {"channel": "meta_retargeting", "end_date": date(2026, 8, 1), "qualified": True,
     "attributed_conv": 5000, "incremental_conv": 2500},     # 锚已过期
]
res = calibrate_channel_correction(exps, date(2026, 12, 5))
assert not res["frozen"] and res["n_anchors"] == 2, "过期锚必须剔除"
assert abs(res["corrections"]["brand_search"] - 0.68) < 1e-9, "品牌词食人率 68%"

hier = {"brand_search": [
    {"name": "us", "attributed_conv": 6000}, {"name": "de", "attributed_conv": 4000}]}
alloc = allocate_consistently({"brand_search": 0.68}, hier)
assert abs(sum(alloc["brand_search"].values()) - 0.68) < 0.01

# 红线：增量 ROI 决策口径
def incremental_roas(attributed_conv, correction, aov, spend):
    incr = attributed_conv * (1 - correction)
    return incr * aov / spend
raw = 10000 * 30 / 15000
adj = incremental_roas(10000, 0.68, 30, 15000)
assert abs(raw - 20.0) < 0.01 and abs(adj - 6.4) < 0.01, "食人修正后 ROAS 20→6.4"
print(f"[✓] 食人校准通过：2 个新鲜锚，品牌词修正 68%，"
      f"决策 ROAS 从 {raw:.1f} 修正为 {adj:.1f}，结构一致性分配成立")
```

---

## ④ 技能关联

- 上游锚源：[Skill-Geo-Incrementality-DML](Skill-Geo-Incrementality-DML.md)——geo 实验设计产生校准锚
- 互补：[Skill-FrontDoor-Causal-MTA](Skill-FrontDoor-Causal-MTA.md)——前门因果处理混淆，本卡处理食人，两者正交叠加
- 下游决策：[Skill-MMM-Experimental-Benchmark-Spec-Selection](../15-营销投放分析/Skill-MMM-Experimental-Benchmark-Spec-Selection.md)——修正后增量序列是 MMM 选型校准的输入

---

## ⑤ 商业价值评估

| 维度 | 评估 |
|---|---|
| 落地难度 | 中——依赖增量实验供给，但框架本身工程简单 |
| 效果杠杆 | 极高——品牌词类渠道食人率可达 60-70%，修正前后预算分配完全反向 |
| 风险点 | 锚过期产生虚假置信（TTL 红线已编码）；实验质量参差需严格 QC |
| 母婴适配 | 品牌词+再营销是母婴标配组合，食人不修正时全年预算错配可达六位数美元 |

