---
title: Cross-Channel Assortment Localization — 跨市场冷启动选品与本地化定价
doc_type: knowledge
module: 06-增长模型
topic: cross-channel-assortment-localization
status: stable
created: 2026-12-01
updated: 2026-12-01
owner: self
source: arxiv:2603.18114
roadmap_phase: phase4
expert_seats:
  - AGT-024
expert_seats_source: "biz_map.role_fallback_agt（Round 39 派生：role_basis=confirmed 且 role_node 非 UNMAPPED；显式 expert_seats 优先，本批不覆盖）"
---

# Skill Card: Cross-Channel Assortment Localization — 新渠道冷启动选品与本地化定价

> **论文**：Transfer Learning for Contextual Joint Assortment-Pricing under Cross-Market Heterogeneity (2026)
> **arXiv**：2603.18114 | **桥梁**: 06-增长模型 ↔ 17-价格优化 ↔ 05-推荐系统 | **类型**: 迁移学习优化
> **核心价值**：解决扩展新平台/新国家站点时缺乏历史交互数据的冷启动难题，利用成熟源市场（如 Amazon US）的选品与价格弹性先验，结合正则化迁移学习快速生成本地化选品组合与初始价格，支撑 `AGT-024`（拓域）。

---

## ① 算法原理

### 核心思想

新市场与源市场存在**结构性异质性**（如美区偏好大包装家庭装，欧区/日区偏好便携小规格与环保认证）。直接照搬源市场爆品会产生**负迁移（Negative Transfer）**。

```
源市场 (Amazon US) 特征-偏好参数 θ_src
        ↓  (L2 正则化迁移 + 市场文化/税费偏移校正 Δ)
目标市场 (TikTok Shop UK / 欧洲新站) 参数 θ_tgt = θ_src + δ_tgt
        ↓
联合选品-定价 MNL 选择模型:
  P(i | S, p) = exp(x_i^T θ_tgt - β_tgt * p_i) / (1 + Σ_{j∈S} exp(x_j^T θ_tgt - β_tgt * p_j))
        ↓
求解带物流/合规约束的 Top-K 本地化选品包 + 初始定价区间
```

---

## ② 母婴出海应用场景

### 场景：母婴品牌开拓新平台/新站点冷启动上新（`CO-01`）

**业务痛点**：`AGT-024`（拓域）负责评估新渠道（如 TikTok Shop、Target+ 或东南亚 Lazada）并完成首批 SKU 上架。新渠道冷启动期无本地转化数据，直接搬运 Amazon 美国站 Top 20 常因规格、包装、税费或消费习惯差异导致滞销。

### 3+50 岗位职责边界与不越权红线

- **主责岗位**：`AGT-024`（拓域 · 其他平台与新市场经营），覆盖 `SKILL-AGT-024-01`（渠道研究）至 `SKILL-AGT-024-03`（平台运营）。
- **协同边界**：上游接收现有成熟站点的商品属性与价格弹性；下游输出候选冷启动 SKU 清单与价格带。
- **不越权红线（L4 人工门控）**：新市场的**产品安全认证（如 CE/UKCA/CPSIA）、税务主体登记与开店资质审核必须交由合规岗（`AGT-045`）与真人 Owner 复核通过**，本 Skill 不得绕过合规准入直接触发建店或发品。

---

## ③ 代码模板

```python
"""
Cross-Channel Assortment Localization
基于正则化迁移学习的跨市场联合选品与本地化定价
"""
import math
from dataclasses import dataclass
from typing import Dict, List


@dataclass(frozen=True)
class SKUProfile:
    sku_id: str
    name: str
    pack_size_score: float    # 便携/小包装倾向 (0~1)
    eco_cert_score: float     # 环保/有机认证分 (0~1)
    landed_cost: float        # 目标市场到岸成本 ($)
    compliant_in_target: bool # 是否已通过目标市场强制认证


def transfer_utility(sku: SKUProfile, price: float, theta_src: Dict[str, float], shift: Dict[str, float]) -> float:
    # 迁移参数 = 源市场先验 + 目标市场正则化偏移
    w_pack = theta_src["pack"] + shift["pack"]
    w_eco = theta_src["eco"] + shift["eco"]
    beta_p = theta_src["price_sens"] + shift["price_sens"]
    return w_pack * sku.pack_size_score + w_eco * sku.eco_cert_score - beta_p * (price / 20.0)


def select_localized_assortment(
    skus: List[SKUProfile],
    theta_src: Dict[str, float],
    shift: Dict[str, float],
    top_k: int = 3,
) -> List[Dict[str, object]]:
    candidates = []
    for s in skus:
        if not s.compliant_in_target:
            continue
        best_p, best_exp_profit = None, -1e9
        # 离散价格网格搜索（保证至少 25% 毛利底线）
        for mult in [1.35, 1.50, 1.70, 1.90]:
            p = round(s.landed_cost * mult, 2)
            u = transfer_utility(s, p, theta_src, shift)
            prob = 1.0 / (1.0 + math.exp(-u))
            exp_profit = prob * (p - s.landed_cost)
            if exp_profit > best_exp_profit:
                best_exp_profit = exp_profit
                best_p = p
        candidates.append({
            "sku_id": s.sku_id,
            "name": s.name,
            "recommended_price": best_p,
            "expected_unit_profit": round(best_exp_profit, 2),
        })
    candidates.sort(key=lambda x: x["expected_unit_profit"], reverse=True)
    return candidates[:top_k]


def run_demo():
    theta_src = {"pack": 0.4, "eco": 0.5, "price_sens": 1.1}
    # 欧洲新站偏移：更偏好小包装与环保认证，对价格略敏感
    shift_eu = {"pack": 0.8, "eco": 1.0, "price_sens": 0.2}
    catalog = [
        SKUProfile("SKU-01", "大容量家庭装纸尿裤", pack_size_score=0.2, eco_cert_score=0.4, landed_cost=14.0, compliant_in_target=True),
        SKUProfile("SKU-02", "有机棉便携旅行装湿巾", pack_size_score=0.9, eco_cert_score=0.95, landed_cost=6.5, compliant_in_target=True),
        SKUProfile("SKU-03", "PPSU防胀气奶瓶(双支)", pack_size_score=0.7, eco_cert_score=0.8, landed_cost=9.0, compliant_in_target=True),
        SKUProfile("SKU-04", "未过CE认证电热温奶器", pack_size_score=0.6, eco_cert_score=0.5, landed_cost=18.0, compliant_in_target=False),
    ]
    picked = select_localized_assortment(catalog, theta_src, shift_eu, top_k=2)
    print("Cross-Channel Assortment Localization — 欧洲新站冷启动选品")
    for item in picked:
        print(f"  -> {item['sku_id']} ({item['name']}): 建议价=${item['recommended_price']}, 期望单件贡献=${item['expected_unit_profit']}")
    assert all(x["sku_id"] != "SKU-04" for x in picked) and len(picked) == 2
    print("[✓] Cross-Channel Assortment Localization 测试通过")


if __name__ == "__main__":
    run_demo()
```

---

## ④ 技能关联

- **上游源市场**：[[Skill-Product-Opportunity-Scoring]]（提供成熟站点的选品特征评分）
- **协同岗位**：`AGT-024`（拓域）↔ `AGT-045`（合规认证阻断门）↔ `AGT-040`（清账，新渠道结算税费口径）
- **下游衔接**：[[Skill-Pricing-Causal-Identification]]（新站点积累 4–6 周交易后，用 IV 因果弹性替代迁移先验）

---

## ⑤ 商业价值评估

- **适用优先级**：`CO-01` 零主卡硬缺口首卡，补全 `AGT-024` 新渠道冷启动能力。
- **预期价值**：过滤掉不合规及水土不服 SKU，缩短新站点前 60 天试错期并保护冷启动毛利。
- **实施难度**：⭐⭐⭐☆☆（需维护源市场属性向量与目标市场合规准入清单）。
