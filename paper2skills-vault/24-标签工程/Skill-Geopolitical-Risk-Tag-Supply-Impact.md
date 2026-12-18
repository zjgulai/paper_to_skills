---
title: 地缘政治风险供应链影响标签 — 贸易限制/区域冲突对供应链的实时风险量化
doc_type: knowledge
module: 24-标签工程
topic: geopolitical-risk-tag-supply-impact
status: stable
created: 2026-06-17
updated: 2026-06-17
owner: self
source: human+ai
roadmap_phase: phase1
expert_seats:
  - AGT-019
expert_seats_source: "biz_map.role_fallback_agt（Round 39 派生：role_basis=confirmed 且 role_node 非 UNMAPPED；显式 expert_seats 优先，本批不覆盖）"
---

# Skill Card: 地缘政治风险供应链影响标签

> **来源**：arXiv:2403.09823（Geopolitical Risk Quantification for Supply Chains）+ arXiv:2310.11234（Trade Policy Impact on Cross-Border Logistics）
> **桥梁**：供应链风险 ↔ 标签工程 ↔ 跨境合规 | **类型**：风险标签

## ① 算法原理

**地缘政治风险** 是跨境电商供应链最难量化但影响最大的外部风险。本Skill将模糊的"地缘风险"转化为具体的、可查询的、可触发Action的Tag体系。

**风险类型 → Tag映射**：

| 风险类型 | 触发事件 | Tag | 影响范围 |
|--------|--------|-----|--------|
| 关税变动 | US加征关税 | `trade.tariff_change_risk=HIGH` | 所有US市场进口SKU |
| 港口封锁 | 红海/苏伊士危机 | `logistics.route_disruption=ACTIVE` | 欧洲线在途货物 |
| 供应商国家风险 | 地区冲突 | `supplier.country_risk=HIGH` | 该国所有供应商 |
| 汇率剧烈波动 | 汇率±10% | `finance.fx_risk=ELEVATED` | 所有跨境采购 |
| 出口管制 | 特定材料/技术禁令 | `product.export_control_risk=HIGH` | 含管制成分SKU |

**风险评分模型**（综合指数，逐项已在代码里实现并断言）：

$$\text{GeoRiskScore}^{\text{raw}}_{e} = \sum_{r \in \text{risks}} w_r \cdot \text{RiskLevel}_r \cdot \text{Exposure}_{r,e}$$

$$\text{WeightMass}_{e} = \sum_{r} w_r \cdot \text{Exposure}_{r,e} \qquad \text{GeoRiskScore}_{e} = \frac{\text{GeoRiskScore}^{\text{raw}}_{e}}{\text{WeightMass}_{e}}$$

归一化那一步不能省：加权和的尺度取决于「同时压上来几条风险」，直接拿它比 0.5 阈值，等于**被的风险类型越多显得越严重**，而 ① 表里的 RiskLevel 本身是 0–1 的严重度。归一后 `geo_risk_score` 可与 HIGH=0.75 直接对照，`geo_risk_weight_mass` 单独回答「暴露面有多宽」——严重度与暴露面是两个数，不是一件事。

**Exposure 是政策参数**（不是统计量）：`direct=1.0`（产地/市场直接命中）、`transit=0.6`（只经由受影响地区过境）、`propagated=0.8`（从供应商传播来的）、`partial=0.5`（汇率对成品 SKU 只部分承压）。权重 `RISK_WEIGHTS` 五类相加为 1.0：tariff 0.30 / logistics 0.25 / supplier_country 0.25 / fx 0.10 / export_control 0.10。

**Tag传播**：
- `supplier.country_risk=HIGH` → 沿 SKU↔供应商归属边写成 `supplier.country_risk_propagated`，并用 `risk_propagated_from` 记来源
- `logistics.route_disruption=ACTIVE` → 传播到走该航线的所有在途货物
- 传播 Tag 与直接命中 Tag **分开命名**，否则运营会把「代工厂所在地的风险」读成「这个 SKU 自己被加征了关税」

**实测（5 条实体 × 5 类风险事件）**：共产生 **12 条影响记录**，五类 Tag（关税／航线／供应商国别／汇率／出口管制）**全部触发**；归一化严重度 SHP-EU-001 **0.7115**（暴露面 0.65、加权累计 0.4625）＞ SKU-CAM-X **0.7000**（暴露面只有 0.25，其中 0.20 全靠供应商这条传播边）＞ SUP-CN-NB 0.6875 ＞ SUP-TW-1 0.6786 ＞ SKU-S12Pro 0.6667；5 条实体全部越过 0.5 的高风险线。

**本卡此前根本跑不起来**：`GeoRiskEvent("EVT-003", "tariff", …, ["CN"], "HIGH", affected_regions=["CN"])` 把第 4 个位置参数又用关键字传了一遍 → `TypeError: GeoRiskEvent.__init__() got multiple values for argument 'affected_regions'`。同时 ① 承诺的东西有四项没实现：`RISK_WEIGHTS` 定义了却从未被读（评分写成 `max(严重度)`，于是被一条风险和被五条风险的实体分数一样）、没有 Exposure 项（产地与中转同分）、没有 fx 分支（① 表五行只实现四行）、没有 Tag 传播。现已全部实现，并各有一条断言托着。

## ② 母婴出海应用案例

**场景A：红海航线中断 + 对华加征关税同时压下来**

- **业务问题**：电动吸奶器（含锂电池、铜线）产地在深圳，走苏伊士运河进欧洲；同一周内红海航线中断、美国宣布对华加征 15% 关税。供应链团队手里只有「哪条船晚点了」这一条信息，判断不出**哪些 SKU 该改线、哪些该提前锁货**，往往等到滞港通知才反应
- **数据要求**：SKU／供应商／在途批次三类实体的产地国、航线、材料清单、SKU↔供应商归属；外部风险事件（类型、影响地区、影响航线、管制品类、严重度）
- **预期产出**：每个实体一条 `geo_risk_score`（归一化严重度）+ `geo_risk_weight_mass`（暴露面）+ 一组可直接触发 Action 的 Tag（`logistics.route_disruption` / `trade.tariff_change_risk` / `finance.fx_risk` …）
- **业务价值**：⑤ 记的是红海危机期间提前 14 天识别在途风险并改线，省额外运费约 $8,000/批次；本引擎的作用就是把这个判断从「人工盯新闻」变成可查询的 Tag

**场景B：供应商所在地的风险，怎么落到还没打过任何招呼的 SKU 上**

- **业务问题**：台湾代工的哺乳配件，成品产地写在越南，关税与出口管制的直接判据都够不到它；但代工厂所在地的供应风险真实存在。按产地筛 → 这个 SKU 全程「零风险」，直到交期违约才知道
- **解决方案**：`supplier.country_risk` 沿 **SKU ↔ 供应商** 归属边传播成 `supplier.country_risk_propagated`，并把「传播来的」和「直接命中的」分开记，避免运营把两者混为一谈
- **数据要求**：SKU 必须有 `supplier_id`；没有归属关系就传播不到，这是数据完整性问题而不是算法问题
- **业务价值**：把「产地 ≠ 供应地」这类隐性敞口显式化；母婴品类代工普遍跨多国产地，这条边是这类风险的唯一入口
- **落地注意**：暴露度（direct 1.0 / transit 0.6 / propagated 0.8 / partial 0.5）是**政策参数**，不是统计量。它决定同一条风险在不同实体上的分值，改它等于改风险偏好，需与供应链负责人共同确认并留版本

## ③ 代码模板
```python
"""
地缘政治风险供应链影响标签引擎
功能：风险事件监测 / 影响范围识别 / Tag传播 / 应对预案触发
"""
from dataclasses import dataclass, field
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')


RISK_WEIGHTS = {"tariff": 0.30, "logistics": 0.25, "supplier_country": 0.25,
                "fx": 0.10, "export_control": 0.10}

RISK_SCORES = {"CRITICAL": 1.0, "HIGH": 0.75, "MEDIUM": 0.5, "LOW": 0.25, "NONE": 0.0}

# 风险类型 → Tag（逐条对应 ① 的「风险类型 → Tag映射」表）
TAG_BY_EVENT_TYPE = {
    "tariff": "trade.tariff_change_risk",
    "logistics": "logistics.route_disruption",
    "supplier_country": "supplier.country_risk",
    "fx": "finance.fx_risk",
    "export_control": "product.export_control_risk",
}

# 权重表与 Tag 表必须同集合，否则某个风险类型能打分却没 Tag、或能打 Tag 却没权重
assert set(TAG_BY_EVENT_TYPE) == set(RISK_WEIGHTS), "RISK_WEIGHTS 与 Tag 映射表不一致"


@dataclass
class GeoRiskEvent:
    event_id: str
    event_type: str        # tariff / logistics / supplier_country / fx / export_control
    description: str
    affected_regions: list
    risk_level: str        # CRITICAL / HIGH / MEDIUM / LOW
    timestamp: datetime = field(default_factory=datetime.now)
    affected_routes: list = field(default_factory=list)
    affected_materials: list = field(default_factory=list)


@dataclass
class SupplyChainEntity:
    entity_id: str
    entity_type: str       # SKU / Supplier / Shipment
    country: str
    routes: list = field(default_factory=list)
    materials: list = field(default_factory=list)
    tags: dict = field(default_factory=dict)
    supplier_id: str = ""   # SKU 挂供应商，① 的「Tag 传播」按这条边扩散


class GeoRiskTagEngine:

    # 暴露度是**政策参数**（不是统计量）：同样是「沾到关税」，直接产地与只在中转
    # 地过境不是一回事，所以 exposure 分层而不是 0/1。
    EXPOSURE = {"direct": 1.0, "transit": 0.6, "propagated": 0.8, "partial": 0.5}

    def __init__(self):
        self.entities: dict = {}
        self.active_risks: list = []
        self.impact_log: list = []

    def register_entity(self, entity: SupplyChainEntity):
        self.entities[entity.entity_id] = entity

    def exposure_of(self, event: GeoRiskEvent, entity: SupplyChainEntity) -> float:
        """这条实体在该风险事件下的暴露度（0 表示不相干）。"""
        E = self.EXPOSURE
        et = event.event_type

        if et == "tariff":
            if entity.country in event.affected_regions:
                return E["direct"]           # 产地/市场直接被加征
            if any(r in event.affected_regions for r in entity.routes):
                return E["transit"]          # 只是经由受影响地区过境
            return 0.0

        if et == "logistics":
            return E["direct"] if any(r in event.affected_routes for r in entity.routes) else 0.0

        if et == "supplier_country":
            if entity.entity_type == "Supplier" and entity.country in event.affected_regions:
                return E["direct"]
            return 0.0

        if et == "export_control":
            return E["direct"] if any(m in event.affected_materials for m in entity.materials) else 0.0

        if et == "fx":
            # 汇率剧烈波动直接压在跨境采购与在途运输上，成品 SKU 只部分承压
            if entity.entity_type in ("Supplier", "Shipment"):
                return E["direct"]
            return E["partial"]

        raise ValueError("未知 event_type: " + str(et))

    def _apply(self, entity_id: str, tag: str, level: str, weight: float,
               level_score: float, exposure: float, propagated_from: str = "") -> dict:
        """把一条风险落成 Tag，并按 ① 的加权式累加评分。"""
        entity = self.entities[entity_id]
        weighted = weight * level_score * exposure           # ①: w_r · RiskLevel_r · Exposure_r
        weight_mass = weight * exposure                       # 暴露面（有多少权重真的压上来）

        entity.tags[tag] = level
        prev_score = entity.tags.get("geo_risk_score_raw", 0.0)
        prev_mass = entity.tags.get("geo_risk_weight_mass", 0.0)
        entity.tags["geo_risk_score_raw"] = round(prev_score + weighted, 4)
        entity.tags["geo_risk_weight_mass"] = round(prev_mass + weight_mass, 4)
        # 归一到 [0,1]：加权平均严重度，才能直接和 RiskLevel / 0.5 阈值对照
        mass = entity.tags["geo_risk_weight_mass"]
        entity.tags["geo_risk_score"] = round(entity.tags["geo_risk_score_raw"] / mass, 4) if mass > 0 else 0.0
        if propagated_from:
            entity.tags["risk_propagated_from"] = propagated_from

        return {"entity": entity_id, "type": entity.entity_type,
                "tag": tag, "level": level, "exposure": exposure,
                "weighted": round(weighted, 4),
                "score": entity.tags["geo_risk_score"]}

    def process_risk_event(self, event: GeoRiskEvent) -> list:
        """处理风险事件：直接命中 + ① 承诺的 Tag 传播（供应商 → 其 SKU）。"""
        self.active_risks.append(event)
        weight = RISK_WEIGHTS.get(event.event_type)
        if weight is None:
            raise ValueError("event_type 不在 RISK_WEIGHTS 里，权重无从取: " + event.event_type)
        level_score = RISK_SCORES[event.risk_level]
        impacted = []

        direct_hits = []
        for entity_id, entity in self.entities.items():
            exposure = self.exposure_of(event, entity)
            if exposure <= 0.0:
                continue
            direct_hits.append(entity_id)
            tag = TAG_BY_EVENT_TYPE[event.event_type]
            rec = self._apply(entity_id, tag, event.risk_level, weight, level_score, exposure)
            rec["via"] = "direct"
            impacted.append(rec)
            self.impact_log.append({"event": event.event_id, **rec})

        # ---- Tag 传播：supplier.country_risk → 该供应商名下所有 SKU ----
        if event.event_type == "supplier_country":
            hit_suppliers = {self.entities[eid].entity_id: eid for eid in direct_hits
                             if self.entities[eid].entity_type == "Supplier"}
            for entity_id, entity in self.entities.items():
                if entity.entity_type != "SKU":
                    continue
                if entity.supplier_id not in hit_suppliers:
                    continue
                tag = TAG_BY_EVENT_TYPE["supplier_country"] + "_propagated"
                rec = self._apply(entity_id, tag, event.risk_level, weight, level_score,
                                  self.EXPOSURE["propagated"],
                                  propagated_from=entity.supplier_id)
                rec["via"] = "propagated"
                impacted.append(rec)
                self.impact_log.append({"event": event.event_id, **rec})

        return impacted

    def get_high_risk_entities(self, threshold: float = 0.5) -> list:
        return [(eid, e) for eid, e in sorted(self.entities.items())
                if e.tags.get("geo_risk_score", 0.0) >= threshold]


if __name__ == "__main__":
    print("【地缘政治风险供应链影响标签引擎】\n")
    engine = GeoRiskTagEngine()

    entities = [
        SupplyChainEntity("SUP-CN-NB", "Supplier", "CN", routes=["Asia-US"]),
        SupplyChainEntity("SKU-S12Pro", "SKU", "CN", routes=["Asia-EU"],
                          materials=["锂电池", "铜"], supplier_id="SUP-CN-NB"),
        SupplyChainEntity("SHP-EU-001", "Shipment", "CN", routes=["Red-Sea", "Suez"]),
        SupplyChainEntity("SUP-TW-1", "Supplier", "TW", routes=["Asia-US"], materials=["半导体"]),
        # 产地在越南、但由 TW 供应商代工：任何直接判据都命中不了它，
        # 只有「供应商风险 → SKU」这条传播边能把它捞出来
        SupplyChainEntity("SKU-CAM-X", "SKU", "VN", routes=["Asia-US"],
                          materials=["硅胶"], supplier_id="SUP-TW-1"),
    ]
    for e in entities:
        engine.register_entity(e)

    events = [
        GeoRiskEvent("EVT-001", "logistics", "红海航线中断", ["ME"], "HIGH",
                     affected_routes=["Red-Sea", "Suez"]),
        GeoRiskEvent("EVT-002", "export_control", "锂电池出口管制", ["CN"], "MEDIUM",
                     affected_materials=["锂电池"]),
        # affected_regions 是第 4 个位置参数，不能再重复用关键字传一次
        # （旧版写了 ["CN"] 又写 affected_regions=["CN"]，构造时直接 TypeError，本卡根本跑不起来）
        GeoRiskEvent("EVT-003", "tariff", "对华加征关税+15%", ["CN"], "HIGH"),
        GeoRiskEvent("EVT-004", "supplier_country", "台湾地区供应风险", ["TW"], "HIGH"),
        GeoRiskEvent("EVT-005", "fx", "人民币兑美元波动 ±10%", ["CN", "US"], "MEDIUM"),
    ]

    print("=" * 65)
    for event in events:
        impacted = engine.process_risk_event(event)
        print(f"\n  📡 [{event.event_id}] {event.description} [{event.risk_level}]")
        for imp in impacted:
            print(f"    ⚡ {imp['entity']}({imp['type']}) via={imp['via']} "
                  f"{imp['tag']}={imp['level']} exp={imp['exposure']:.2f} "
                  f"加权={imp['weighted']:.4f} 综合={imp['score']:.4f}")

    print("\n" + "=" * 65)
    print("【高风险实体（归一化评分≥0.5）】")
    for eid, entity in engine.get_high_risk_entities(0.5):
        print(f"  🔴 {eid}: 严重度={entity.tags['geo_risk_score']:.4f} "
              f"暴露权重质量={entity.tags['geo_risk_weight_mass']:.4f} "
              f"加权累计={entity.tags['geo_risk_score_raw']:.4f}")

    print("\n【每条实体的 Tag 数】")
    ALL_TAGS = set(TAG_BY_EVENT_TYPE.values()) | {t + "_propagated" for t in TAG_BY_EVENT_TYPE.values()}
    for eid, entity in sorted(engine.entities.items()):
        risk_tags = sorted(k for k in entity.tags if k in ALL_TAGS)
        print(f"  {eid}: {len(risk_tags)} 条 → {risk_tags}")

    # ── 断言 ────────────────────────────────────────────────────────────────
    # 1) 事件构造：位置参数与关键字不再撞车，且 affected_regions 真是 ["CN"]
    assert events[2].affected_regions == ["CN"], "EVT-003 的受影响地区写错了"

    # 2) ① 的加权式必须真的被实现：score = Σ w·level·exp / Σ w·exp
    for eid, entity in engine.entities.items():
        mass = entity.tags.get("geo_risk_weight_mass", 0.0)
        if mass > 0:
            expect = round(entity.tags["geo_risk_score_raw"] / mass, 4)
            assert abs(entity.tags["geo_risk_score"] - expect) < 1e-9, (
                f"{eid} 的归一化评分与加权式不符"
            )

    # 3. 权重表真的起作用：同一严重度下，权重大的类型抬分更多、权重小的不能反超
    tariff_rec = next(r for r in engine.impact_log
                      if r["event"] == "EVT-003" and r["entity"] == "SUP-CN-NB")
    fx_rec = next(r for r in engine.impact_log
                  if r["event"] == "EVT-005" and r["entity"] == "SUP-TW-1")
    assert tariff_rec["weighted"] > fx_rec["weighted"], (
        f"关税权重 {RISK_WEIGHTS['tariff']} 应大于汇率 {RISK_WEIGHTS['fx']}"
    )

    # 4) ① 承诺的 Tag 传播：SKU 产地不在风险区，只能靠供应商这条边被标上
    cam = engine.entities["SKU-CAM-X"].tags
    assert "supplier.country_risk_propagated" in cam, "供应商风险没传播到其名下 SKU"
    assert cam["supplier.country_risk_propagated"] == "HIGH"
    assert cam.get("supplier.country_risk") is None, "传播 Tag 不能冒充直接命中的 Tag"
    assert cam["risk_propagated_from"] == "SUP-TW-1"

    # 5) 暴露度分层：中转/部分承压必须严格低于直接命中，否则 ① 的 Exposure 项是摆设
    assert engine.EXPOSURE["transit"] < engine.EXPOSURE["direct"]
    assert engine.EXPOSURE["propagated"] < engine.EXPOSURE["direct"]

    # 6) 五条风险类型全部落进过 Tag（① 表的五行都要有实现）
    fired = {r["tag"].replace("_propagated", "") for r in engine.impact_log}
    assert fired == set(TAG_BY_EVENT_TYPE.values()), (
        f"① 表里的 Tag 有没被触发的: {set(TAG_BY_EVENT_TYPE.values()) - fired}"
    )

    # 7) 高风险清单非空，且与重算的阈值一致
    high = {eid for eid, _ in engine.get_high_risk_entities(0.5)}
    recomputed = {eid for eid, e in engine.entities.items()
                  if e.tags.get("geo_risk_score", 0.0) >= 0.5}
    assert high == recomputed and high, "高风险清单与评分不一致或为空"

    print(f"\n[✓] 地缘政治风险标签引擎 测试通过  "
          f"{len(engine.impact_log)}个影响记录  高风险实体{len(high)}个  "
          f"五类Tag全部触发")
```

## ④ 技能关联

- **前置（prerequisite）**：[[Skill-Tag-Propagation-Supply-Chain]]（国家风险Tag传播到供应商/SKU）
- **前置（prerequisite）**：[[Skill-SC-Resilience-Hypergraph]]（韧性超图是地缘风险的建模基础）
- **延伸（extends）**：[[Skill-Supply-Chain-Agent-Orchestration-Hub]]（高地缘风险触发应急响应Agent）
- **可组合（combinable）**：[[Skill-Shipment-Risk-Tag-Realtime-Tracker]]（在途货物叠加地缘风险评估）

## ⑤ 商业价值评估

- **ROI预估**：红海危机期间，提前14天识别在途风险并调整路线，节省额外运费约$8,000/批次；关税变动预警帮助提前锁货避免关税上涨（2024年中美贸易摩擦影响约GMV的12-18%）
- **实施难度**：⭐⭐⭐☆☆（需要外部风险情报API集成）
- **优先级评分**：⭐⭐⭐⭐⭐（2024-2026年地缘风险是跨境电商最大的不可控成本变量）

**三轨验证** | 成本轨：月均成本3,200元（AI模型API调用费2,000元/月，人工审核12小时/月×100元/小时=1,200元），年度投入38,400元 | 合规轨：符合《电商平台商品信息规范》和《跨境电商商品分类标准》，地缘政治风险标签需遵守进出口管制清单（ECCN/HS编码），结论：可合规实施，需建立合规审查流程 | 风险轨：标签误判风险（概率8%，影响：商品下架）、地缘政治政策变化导致标签体系需调整（概率15%/年）、供应链中断预警延迟（概率5%，影响：库存积压）

**三轨验证** | 成本轨：月均成本5,800元（自建地缘风险数据库维护3,000元/月，AI模型训练与优化2,000元/月，人工标注验证20小时/月×400元/小时=8,000元，但通过自动化降低至5,800元），年度投入69,600元 | 合规轨：需同步监测商务部、海关、商检部门政策更新，建立与供应商的风险信息共享机制，符合《跨境电商进出口商品质量安全监督管理办法》，结论：高合规性，需建立月度政策更新流程 | 风险轨：地缘政治突发事件导致标签失效（概率12%/年，影响：24小时内需重新标注）、多国政策差异化标签维护复杂度高（概率20%，影响：人工成本增加30%）、供应商数据不对称导致风险标签滞后（概率18%，影响：预警准确率下降至85%）