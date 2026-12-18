---
title: Brand Portfolio Halo Effect Attribution — 品牌矩阵光环效应与跨线预算协同
doc_type: knowledge
module: 13-广告分析
topic: brand-portfolio-halo-effect-attribution
status: stable
created: 2026-12-01
updated: 2026-12-01
owner: self
source: arxiv-search:HALO-advertising-spillover
roadmap_phase: phase4
expert_seats:
  - AGT-001
expert_seats_source: "biz_map.role_fallback_agt（Round 39 派生：role_basis=confirmed 且 role_node 非 UNMAPPED；显式 expert_seats 优先，本批不覆盖）"
---

# Skill Card: Brand Portfolio Halo Effect Attribution — 品牌矩阵光环效应归因

> **论文**：HALO: Hindsight-Augmented Learning for Online Auto-Bidding & Cross-Channel Advertising Spillover Studies (arXiv)
> **来源**：`arxiv-search:HALO-advertising-spillover` | **桥梁**: 13-广告分析 ↔ 01-因果推断 ↔ 23-运营财务 | **类型**: 跨线溢出归因
> **核心价值**：修正末次归因（Last-Click）低估品牌引流线（如高颜值推车/品牌词投放）对同品牌高毛利消耗品线（如奶嘴/湿巾自然搜索与复购）的正向光环溢出（Halo Effect），防止“错砍上游引流预算引发全品牌销量死亡螺旋”，补强 `SP-02` 至 3 卡并支撑 `AGT-001`（衡远）。

---

## ① 算法原理

### 核心思想

若只看单品直接 ROAS，高客单耐用母婴品或上层品牌展示广告常显得“直接 ROI 偏低”；但停投后，同品牌其他 SKU 的自然搜索与复购转化率会同步下滑：

```
总增量贡献 True_Contrib(i) = Direct_Margin(i) + Σ_{j≠i} Spillover_Lift(i → j) * Margin(j)
死亡螺旋防线:
  当某品牌引流单元的 Direct_ROAS 略低于线，但包含 Halo 溢出后的 Blended_Incrementality > 门槛时，
  禁止按单品末次 ROAS 机械砍停预算
```

---

## ② 母婴出海应用场景

### 场景：旗舰安全座椅/推车广告对全品牌耗材自然流量的光环测算（`SP-02`）

**业务痛点**：品牌展示广告（SB/DSP）直接 ROAS 仅 1.8，财务一度建议全砍；但停投测试两周后，同品牌湿巾与奶瓶配件的品牌词自然搜索量下降 24%。

### 3+50 岗位职责边界与不越权红线

- **主责岗位**：`AGT-001`（衡远 · 经营目标与资源统筹），协同 `AGT-031`（品牌）与投放团队。
- **不越权红线（L4 人工门控）**：**跨品牌或跨产品线预算倾斜超过既定毛利底线时，必须由 `MGT` 经营例会拍板批准**。

---

## ③ 代码模板

```python
"""
Brand Portfolio Halo Effect Attribution
包含跨产品线光环溢出收益的品牌矩阵真实增量 ROAS 评估
"""
from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class BrandLineMetrics:
    line_id: str
    ad_spend: float
    direct_margin: float
    halo_lift_margin_to_others: float


def evaluate_portfolio_halo(lines: List[BrandLineMetrics], min_true_roas: float = 1.25) -> List[Dict[str, object]]:
    out = []
    for l in lines:
        direct_roas = l.direct_margin / l.ad_spend if l.ad_spend > 0 else 0.0
        true_roas = (l.direct_margin + l.halo_lift_margin_to_others) / l.ad_spend if l.ad_spend > 0 else 0.0
        if direct_roas < min_true_roas and true_roas >= min_true_roas:
            decision = "KEEP_HALO_DRIVER"
        elif true_roas >= min_true_roas:
            decision = "SCALE_PROFITABLE"
        else:
            decision = "TRIM_INEFFICIENT"
        out.append({
            "line_id": l.line_id,
            "direct_roas": round(direct_roas, 2),
            "halo_adjusted_roas": round(true_roas, 2),
            "decision": decision,
        })
    return out


def run_demo():
    lines = [
        BrandLineMetrics("HERO_STROLLER_SB", ad_spend=50.0, direct_margin=45.0, halo_lift_margin_to_others=35.0),
        BrandLineMetrics("GENERIC_WIPES_SP", ad_spend=40.0, direct_margin=62.0, halo_lift_margin_to_others=4.0),
        BrandLineMetrics("LOW_FIT_DISPLAY", ad_spend=30.0, direct_margin=18.0, halo_lift_margin_to_others=3.0),
    ]
    print("Brand Portfolio Halo Effect Attribution — 品牌光环溢出归因")
    res = evaluate_portfolio_halo(lines)
    for r in res:
        print(f"  -> {r}")
    assert res[0]["decision"] == "KEEP_HALO_DRIVER"
    assert res[1]["decision"] == "SCALE_PROFITABLE"
    assert res[2]["decision"] == "TRIM_INEFFICIENT"
    print("[✓] Brand Portfolio Halo Effect Attribution 测试通过")


if __name__ == "__main__":
    run_demo()
```

---

## ④ 技能关联

- **上游组合**：[[Skill-Portfolio-Channel-Resource-Allocation]]（接收光环校准后的真实边际回报）
- **协同岗位**：`AGT-001`（衡远）↔ `AGT-031`（品牌内容）
- **延伸参考**：[[Skill-Geo-Incrementality-DML]]（地理实验实测光环溢出系数）

---

## ⑤ 商业价值评估

- **适用优先级**：将 `SP-02` 推至 3 卡，彻底脱离 `P1 薄` 队列。
- **预期价值**：防止机械砍停上层品牌引流线引发自然流量与复购连锁下滑。
- **实施难度**：⭐⭐☆☆☆（结合品牌词搜索增量与休眠测试即可标定溢出系数）。
