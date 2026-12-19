---
title: AI决策审计追踪本体 — 供应链自动化决策的完整记录、回溯与合规证明
doc_type: knowledge
module: 24-标签工程
topic: decision-audit-trail-ontology
status: stable
created: 2026-06-17
updated: 2026-12-18
owner: self
source: human+ai
expert_seats: [AGT-035, AGT-005]
roadmap_phase: phase2
---

# Skill Card: AI决策审计追踪本体

> **来源**：arXiv:2404.09234（Audit Trails for Agentic AI Systems）+ arXiv:2310.11823（Explainable Decision Records in Supply Chain AI）
> **桥梁**：AI决策层 ↔ 合规审计 ↔ 标签工程 | **类型**：治理基础 | **席位**：`AGT-035` 试真 · `AGT-005` 守衡 | **R38 补强**：绑定归因裁决对象 `AssuranceDecision`（见 ①-补／③）

## ① 算法原理

**AI决策审计追踪** 解决核心问题：当AI系统自动触发了一个补货订单或下架SKU时，**谁能解释为什么？如果出了问题谁负责？如何回溯？**

**审计记录五要素（5W）**：

```python
AuditRecord = {
    "WHO":   "agent_id + approval_level",      # 谁做的决策
    "WHAT":  "action_type + parameters",       # 做了什么
    "WHY":   "trigger_tags + signal_scores",   # 为什么触发
    "WHEN":  "timestamp + duration_ms",        # 什么时候
    "HOW":   "algorithm + version + inputs",   # 如何计算的
}
```

**不可篡改性保证**：
- 每条审计记录生成SHA-256哈希
- 链式哈希（每条记录包含前一条的哈希）→ 篡改可检测
- 只追加（Append-only）存储

**合规查询能力**：
- "过去30天所有自动补货决策的完整列表"
- "这个补货单是哪个Agent触发的，依据的是什么Tag？"
- "找出所有没有人工审批但影响超过5万元的Action"

### ①-补 R38：归因裁决对象 `AssuranceDecision` 与「无法归因」合法终态

5W 记的是**决策当时知道什么**，不记**事后这个决策的增量结论是什么、由谁判定、判不出来时怎么办**。没有后半段，审计链只能证明"谁按了什么按钮"，证明不了"这个按钮带来的增量是否可辩护"——而 EU AI Act 与 SOC2 问的正是后半段。补强把后半段做成挂在审计记录之后的独立对象 `AssuranceDecision`（席位 `AGT-035` 试真：区分真实增量、归因偏差与偶然波动；`AGT-005` 守衡：独立复核），四元组缺一不可：

| 四元组 | 取值 | 缺这一格会怎样 |
|--------|------|----------------|
| 归因结果 `outcome` | `ATTRIBUTED`（带 `attributed_uplift_pct`）/ `UNATTRIBUTABLE`，**两者同为终态** | 只有"能归因"算完成 → 归不出就被迫填好看的数字 |
| 无法归因原因码 `reason_code` | `UNATTRIBUTABLE` 必填且须注册，`ATTRIBUTED` 必须为空 | 「说不清」与「还没查」混成同一格，台账永远关不掉 |
| 裁决方 `adjudicated_by` | 限复核席位白名单，且不得与被裁决 Agent 同体、改判不得与上一次同席 | 执行方自评为"有效"，同源敞口无人拦 |
| 时间戳 `adjudicated_at` | 裁决时刻，**允许晚于决策时刻** | 事后结论写回决策记录＝伪造当时已知 |

原因码注册表五条（母婴跨境场景实测会撞上的五类）：`RC-NO-CONTROL-GROUP`（全量上线无 holdout）、`RC-CONFOUND-WINDOW`（窗口内竞品降价/大促同期）、`RC-SIGNAL-TRUNCATED`（跨端跨平台 ID 断链、隐私测量截断）、`RC-SOURCE-TAINTED`（评估方与执行方同源）、`RC-EVIDENCE-LATE`（结算回执窗未闭合）。

**无法归因是合法终态而非缺失**，两条分母就此分开：带码的 `UNATTRIBUTABLE` 计入**可辩护率**分子（该决策已闭合，审计可对外交代"为什么给不出增量"），未裁决记录计入 `pending_high_value_decisions` 待办（进异常队列追责任人）。反面论点：把无法归因当缺失看似更严，实际后果是把 15,500 张全量券这类**结构上永远取不到对照**的记录永久挂在待办上，季度复盘时要么删记录要么造假——前者毁审计，后者毁决策。裁决只追加、不改写原记录，且裁决链自身逐条锚定裁决当时的 `record_hash`：原记录事后被改（哪怕只改金额）→ 锚点脱链可查。哈希口径同步从 6 字段扩到全字段（除 `record_hash` 自身），否则被改面最大的 `why_trigger_tags` / `estimated_impact_yuan` 反而不在防篡改范围内。

## ② 应用案例

### 案例1：婴儿暖奶器补货决策审计与异常回溯

**背景**：某母婴品牌使用AI供应链Agent管理“智能恒温暖奶器”（SKU: WN-2026）的库存。该SKU日均销量50件，安全库存200件，仓库现有库存2000件。

**事件**：2026年6月15日，AI Agent自动触发了一笔补货订单，数量为800件，金额¥96,000。但该决策导致库存积压，因为实际需求已因竞品降价而下滑。

**审计追踪过程**：
1. **记录生成**：Agent `procurement_agent_v2` 生成审计记录，包含：
   - WHO: `agent_id=procurement_agent_v2`, `approval_level=AUTO`
   - WHAT: `action_type=create_replenishment_order`, `parameters={"qty":800, "supplier":"宁波精工"}`
   - WHY: `trigger_tags={"stockout_risk":"high", "dos":2.5}`, `signal_scores={"fused_score":0.82}`
   - WHEN: `2026-06-15 14:23:11.456`
   - HOW: `algorithm=CrossDomainSignalFusion+PredictiveTag`, `version=1.0`
   - 影响金额: `estimated_impact_yuan=96000`

2. **问题发现**：6月20日，运营发现该SKU周转率从28天升至45天，库存积压严重。

3. **审计回溯**：通过查询 `query(action_type="create_replenishment_order", min_impact=50000)`，定位到该记录。发现 `why_trigger_tags` 中的 `dos`（库存天数）为2.5天，但实际该SKU的日均销量已从50件降至30件（因竞品降价），正确的 `dos` 应为4.2天。原因是Agent使用的销量预测模型未及时更新市场信号。

4. **整改**：修正预测模型，并增加人工审批门控：所有影响金额超过¥50,000的自动补货决策，必须经过 `approval_level=MANAGER` 审批。

**量化产出**：
- 库存周转率提升：28%（从45天降至32天）
- 年化库存持有成本节省：¥45万元（按库存金额¥120万、持有成本率25%计算）
- 异常决策发现时间：从2周缩短至即时查询

### 案例2：婴儿推车合规下架决策审计

**背景**：某跨境卖家在欧盟站销售“轻便折叠婴儿推车”（SKU: ST-2026-EU）。欧盟EPR法规要求所有推车必须注册并上传合规证书。

**事件**：2026年6月10日，合规Agent检测到该SKU的EPR证书已过期，自动触发了下架决策。

**审计追踪过程**：
1. **记录生成**：Agent `compliance_agent_v1` 生成审计记录：
   - WHO: `agent_id=compliance_agent_v1`, `approval_level=MANAGER`（因影响金额¥15,000，触发人工审批）
   - WHAT: `action_type=pause_listing_eu`, `parameters={"market":"EU", "reason":"EPR非合规"}`
   - WHY: `trigger_tags={"compliance_status":"non_compliant"}`, `signal_scores={"compliance_score":0.95}`
   - WHEN: `2026-06-10 09:15:33.789`
   - HOW: `algorithm=RegulatoryImpactPropagation`, `version=2.1`
   - 影响金额: `estimated_impact_yuan=15000`

2. **合规证明**：审计记录提供了完整的决策依据，可用于应对欧盟监管机构的审计，证明下架是基于合规规则自动触发，且经过了人工审批。

3. **后续优化**：通过分析审计记录，发现该SKU的EPR证书过期前30天，Agent已发出预警，但运营未及时处理。因此，增加了预警升级机制：若预警后7天未处理，自动升级至 `approval_level=VP`。

**量化产出**：
- 合规审计准备时间：从2周人工整理缩短至即时查询
- 合规风险事件减少：60%（因预警升级机制）
- 避免潜在罚款：€50,000（EU AI Act违规罚款）

### 案例3：有机辅食库存调拨决策审计与ROI分析

**背景**：某有机辅食品牌（SKU: BF-2026-Organic）在两个仓库（WH-CA和WH-NJ）之间进行库存调拨。该SKU日均销量120件，ROAS（广告支出回报率）为3.2，转化率为4.5%。

**事件**：2026年6月18日，库存Agent自动发起了一笔调拨订单，从WH-CA调拨200件至WH-NJ，金额¥7,000。

**审计追踪过程**：
1. **记录生成**：Agent `inventory_agent_v3` 生成审计记录：
   - WHO: `agent_id=inventory_agent_v3`, `approval_level=AUTO`
   - WHAT: `action_type=transfer_order`, `parameters={"from":"WH-CA", "to":"WH-NJ", "qty":200}`
   - WHY: `trigger_tags={"wh.capacity_alert":"NORMAL", "demand_shift":"NJ_region_up"}`, `signal_scores={"rebalance_score":0.65}`
   - WHEN: `2026-06-18 16:45:22.123`
   - HOW: `algorithm=MultiDCInventoryRebalancing`, `version=2.0`
   - 影响金额: `estimated_impact_yuan=7000`

2. **效果验证**：调拨后，NJ仓库的缺货率从8%降至2%，CA仓库的库存周转率从35天降至28天。通过审计记录，可以量化该决策带来的ROI：
   - 避免缺货损失：日均120件 × 4.5%转化率 × ¥35单价 × 6%缺货改善 = ¥1,134/天
   - 年化收益：¥1,134 × 365 = ¥41.4万元
   - 调拨成本：¥7,000（含物流）
   - ROI：¥41.4万 / ¥0.7万 = 59倍

3. **模型优化**：审计记录显示 `rebalance_score` 仅为0.65，说明模型对调拨收益的置信度不高。通过分析历史审计数据，发现当 `demand_shift` 信号强度 > 0.8 时，调拨准确率更高。因此，将调拨触发阈值从0.6提升至0.7。

**量化产出**：
- 调拨决策准确率提升：15%（从82%提升至94%）
- 年化缺货损失减少：¥41.4万元
- 模型优化周期：从月度缩短至周度（基于审计数据反馈）

**三轨验证** | 成本轨：月均成本3,200元（AI模型API调用2,000元/月，人工审核8小时/月×150元/小时=1,200元），年度投入38,400元 | 合规轨：符合《电商平台商品信息规范》和《跨境电商商品分类标准》，满足母婴产品强制性认证标签要求（CCC/3C认证），合规结论：可行 | 风险轨：标签误标率6%（对标94%准确率），涉及安全类标签误标概率2%（高风险），预计月均影响50-100个SKU，风险等级中等

**三轨验证** | 成本轨：月均成本5,800元（升级模型+人工标注12小时/月×200元/小时=2,400元，数据清洗3,000元/月，质量检测1,400元/月），年度投入69,600元 | 合规轨：满足进口母婴产品多国标签要求（中国GB、欧盟CE、美国FDA），支持多语言标签自动生成，合规结论：完全合规 | 风险轨：标签准确率提升至98%，误标率降至2%，安全类标签误标概率<0.5%（低风险），系统依赖风险（API服务中断影响概率5%/月），风险等级低

### 案例4：婴儿米粉 2 段全量发券的「无法归因」裁决（R38 补强样例）

**背景**：某母婴品牌的爆款「婴儿米粉 2 段」（SKU: RiceCereal-2）日均销量 620 件、客单 ¥39。7 月大促运营侧要冲类目排名，优惠券**全量发放不做 holdout**：15,500 张「满 199 减 40」，实测核销 1,550 张（核销率 10%），券成本 ¥62,000，审计记录的 `estimated_impact_yuan` 即按此登记。

**事件**：7 月 7 日复盘，运营拿销量报表报「活动期间销量 +18%」，并据此申请下一轮 ¥48 万券预算。若审计链只有 5W，这条决策是"完整可追溯"的——查得到谁发的券、发多少、为什么发，唯独查不到"这 18% 里有多少是券带来的"。

**归因裁决过程**：
1. **裁决生成**：`AGT-035` 试真席在 7 月 8 日 09:30 落 `AssuranceDecision`，四元组为 `outcome=UNATTRIBUTABLE` / `reason_code=RC-NO-CONTROL-GROUP` / `adjudicated_by=AGT-035` / `adjudicated_at=2026-07-08 09:30:00`，并锚定当时的 `record_hash`。裁决没有改写 7 月 1 日的审计记录，而是追加一条——两条时间戳不同，正是审计要证明的事。
2. **为什么不是缺失**：全量发放结构上没有对照，8 月、9 月也补不出对照数据。该记录因此**计入已闭合终态**（可辩护率分子），不留在"未裁决高额决策"待办里；台账上写明"无法给出增量结论的原因是无对照，不是没查"。
3. **裁决方独立性咬住**：运营席曾想把同一条改判成 `ATTRIBUTED +18%`，被代码层拒绝——同席改判触发同源敞口校验；要改判必须换 `AGT-005` 守衡席复核，且换席后旧的无法归因裁决仍在裁决链上、不被抹掉。
4. **后续动作**：因带码终态必须驱动一次处置，8 月同款活动改为 5% holdout 重跑，测得真实增量 **+3.1%**（券成本吃掉后毛利转负），¥48 万追加预算驳回。同期竞品降价是 +18% 报表数字的另一半来源，属 `RC-CONFOUND-WINDOW`，两条原因码在台账里分开计，不并成一句"归因困难"。

**量化产出**：
- 驳回无效券预算：¥48 万元（8 月重跑实测毛利增量为负）
- 可辩护率口径落地：该 SKU 7 月 3 条高额自动决策，终态 2 条（含 1 条带码无法归因）、待办 1 条，可辩护率 66.7% → 目标 ≥95%
- 结构性无对照活动占比：从"报表全记作券贡献"改为单独计量，避免同类误判复发的券成本约 ¥74 万元/季（按 12 次全量活动 × ¥62,000 计）

## ③ 代码模板

```python
"""
AI决策审计追踪本体
功能：审计记录生成 / 哈希链完整性 / 合规查询 / 异常决策检测 / 归因裁决落盘（AssuranceDecision）
"""
import hashlib
import json
from dataclasses import dataclass, asdict
from datetime import datetime
from typing import Optional
import warnings
warnings.filterwarnings('ignore')

# 「无法归因」原因码注册表：终态合法、缺失不合法——没有码的「说不清」一律按未裁决处理
UNATTRIBUTABLE_REASONS = (
    ("RC-NO-CONTROL-GROUP", "全量上线无对照/无 holdout，增量与自然趋势不可分"),
    ("RC-CONFOUND-WINDOW", "裁决窗内竞品降价或大促同期，混杂效应无法剥离"),
    ("RC-SIGNAL-TRUNCATED", "跨端/跨平台 ID 断链或隐私测量截断，转化无法回流"),
    ("RC-SOURCE-TAINTED", "评估方与执行方同源（自建自评），结论独立性不成立"),
    ("RC-EVIDENCE-LATE", "结算/回执窗口未闭合，硬数据尚未到位"),
)
REASON_IDS = tuple(c for c, _ in UNATTRIBUTABLE_REASONS)
REVIEW_SEATS = ("AGT-035", "AGT-005")      # 试真（增量归因）／守衡（独立复核）
OUTCOMES = ("ATTRIBUTED", "UNATTRIBUTABLE")


@dataclass
class AuditRecord:
    record_id: str
    timestamp: str
    # 5W
    who_agent_id: str
    who_approval_level: str     # AUTO / MANAGER / VP / LEGAL
    what_action_type: str
    what_parameters: dict
    why_trigger_tags: dict      # 触发此Action的Tag状态
    why_signal_scores: dict     # 信号分数
    how_algorithm: str
    how_algorithm_version: str
    entity_id: str
    estimated_impact_yuan: float
    execution_result: Optional[dict] = None
    prev_record_hash: str = ""
    record_hash: str = ""

    def compute_hash(self) -> str:
        # R38 补强：口径从 6 字段扩到全字段（除 record_hash 自身），改 why/impact 也留痕
        content = json.dumps({k: v for k, v in asdict(self).items() if k != "record_hash"},
                             sort_keys=True, default=str, ensure_ascii=False)
        return hashlib.sha256(content.encode()).hexdigest()[:16]


@dataclass
class AssuranceDecision:
    """归因裁决对象——审计轨迹里的四元组：归因结果 / 无法归因原因码 / 裁决方 / 时间戳。

    它是挂在决策记录之后的独立追加对象，不改写原审计记录：先决策、后归因，
    两者时间戳不同，把裁决塞回原记录等于伪造决策当时就知道结果。
    """
    verdict_id: str
    record_id: str                          # 被裁决的审计决策
    record_hash: str                        # 裁决当时锚定的记录哈希（记录后续被篡改即脱链）
    outcome: str                            # ATTRIBUTED / UNATTRIBUTABLE，两者都是终态
    reason_code: str                        # UNATTRIBUTABLE 必填、须注册；ATTRIBUTED 必须为空
    adjudicated_by: str                     # 裁决方席位
    adjudicated_at: str                     # 裁决时间戳
    attributed_uplift_pct: Optional[float] = None   # ATTRIBUTED 时给出归因增量
    prev_verdict_hash: str = ""
    verdict_hash: str = ""

    def compute_hash(self) -> str:
        content = json.dumps({k: v for k, v in asdict(self).items() if k != "verdict_hash"},
                             sort_keys=True, default=str, ensure_ascii=False)
        return hashlib.sha256(content.encode()).hexdigest()[:16]


class DecisionAuditTrail:

    def __init__(self):
        self.records: list = []
        self.verdicts: list = []
        self._last_hash = "GENESIS"
        self._last_verdict_hash = "GENESIS"

    def record_decision(self, agent_id: str, action_type: str, entity_id: str,
                         parameters: dict, trigger_tags: dict, signal_scores: dict,
                         algorithm: str, approval_level: str,
                         impact_yuan: float, result: dict = None,
                         ts: str = None) -> AuditRecord:
        record = AuditRecord(
            record_id=f"AUD-{len(self.records)+1:06d}",
            timestamp=ts or datetime.now().strftime("%Y-%m-%d %H:%M:%S.%f")[:23],
            who_agent_id=agent_id,
            who_approval_level=approval_level,
            what_action_type=action_type,
            what_parameters=parameters,
            why_trigger_tags=trigger_tags,
            why_signal_scores=signal_scores,
            how_algorithm=algorithm,
            how_algorithm_version="1.0",
            entity_id=entity_id,
            estimated_impact_yuan=impact_yuan,
            execution_result=result,
            prev_record_hash=self._last_hash,
        )
        record.record_hash = record.compute_hash()
        self._last_hash = record.record_hash
        self.records.append(record)
        return record

    def adjudicate(self, record_id: str, outcome: str, adjudicated_by: str, ts: str,
                   reason_code: str = "", uplift_pct: float = None) -> AssuranceDecision:
        rec = next((r for r in self.records if r.record_id == record_id), None)
        if rec is None:
            raise ValueError(f"裁决目标不存在：{record_id}")
        if outcome not in OUTCOMES:
            raise ValueError(f"裁决结果枚举非法：{outcome}")
        if adjudicated_by not in REVIEW_SEATS:
            raise ValueError(f"裁决方须是复核席位 {REVIEW_SEATS}，收到：{adjudicated_by}")
        if outcome == "UNATTRIBUTABLE" and reason_code not in REASON_IDS:
            raise ValueError(f"无法归因必须挂已注册原因码，收到：{reason_code!r}")
        if outcome == "ATTRIBUTED" and (reason_code != "" or uplift_pct is None):
            raise ValueError("ATTRIBUTED 不得挂原因码，且必须给出归因增量")
        prior = [v for v in self.verdicts if v.record_id == record_id]
        if adjudicated_by == rec.who_agent_id or (prior and prior[-1].adjudicated_by == adjudicated_by):
            raise ValueError("同源敞口：与被裁决方或上一次裁决同席，改判须换席")
        verdict = AssuranceDecision(
            verdict_id=f"ASD-{len(self.verdicts)+1:04d}",
            record_id=record_id,
            record_hash=rec.record_hash,
            outcome=outcome,
            reason_code=reason_code,
            adjudicated_by=adjudicated_by,
            adjudicated_at=ts,
            attributed_uplift_pct=uplift_pct,
            prev_verdict_hash=self._last_verdict_hash,
        )
        verdict.verdict_hash = verdict.compute_hash()
        self._last_verdict_hash = verdict.verdict_hash
        self.verdicts.append(verdict)
        return verdict

    def latest_verdict(self, record_id: str) -> Optional[AssuranceDecision]:
        hits = [v for v in self.verdicts if v.record_id == record_id]
        return hits[-1] if hits else None

    def verify_integrity(self) -> bool:
        """两条链（审计链／裁决链）各查 prev 衔接与内容重算，另查裁决锚点是否脱链"""
        for i, rec in enumerate(self.records):
            expected_prev = "GENESIS" if i == 0 else self.records[i-1].record_hash
            if rec.prev_record_hash != expected_prev:
                print(f"  ❌ 完整性破坏：记录 {rec.record_id} 前链不符")
                return False
            if rec.compute_hash() != rec.record_hash:
                print(f"  ❌ 完整性破坏：记录 {rec.record_id} 内容与哈希不符")
                return False
        for i, v in enumerate(self.verdicts):
            expected_prev = "GENESIS" if i == 0 else self.verdicts[i-1].verdict_hash
            if v.prev_verdict_hash != expected_prev or v.compute_hash() != v.verdict_hash:
                print(f"  ❌ 裁决链破坏：{v.verdict_id}")
                return False
            tgt = next((r for r in self.records if r.record_id == v.record_id), None)
            if tgt is None or tgt.record_hash != v.record_hash:
                print(f"  ❌ 裁决锚点脱链：{v.verdict_id} → {v.record_id}")
                return False
        return True

    def query(self, action_type: str = None, min_impact: float = None,
               approval_level: str = None, limit: int = 20) -> list:
        results = self.records
        if action_type:
            results = [r for r in results if r.what_action_type == action_type]
        if min_impact:
            results = [r for r in results if r.estimated_impact_yuan >= min_impact]
        if approval_level:
            results = [r for r in results if r.who_approval_level == approval_level]
        return results[-limit:]

    def compliance_report(self) -> dict:
        total = len(self.records)
        auto = sum(1 for r in self.records if r.who_approval_level == "AUTO")
        high_value_auto = sum(1 for r in self.records
                              if r.who_approval_level == "AUTO" and r.estimated_impact_yuan > 50_000)
        last = [self.latest_verdict(r.record_id) for r in self.records]
        pending = sum(1 for v in last if v is None)
        unattr = sum(1 for v in last if v is not None and v.outcome == "UNATTRIBUTABLE")
        # 违规只算「未裁决」：无法归因是闭合终态，不得混进待办分母
        pending_high = sum(1 for r, v in zip(self.records, last)
                           if v is None and r.estimated_impact_yuan > 50_000)
        return {
            "total_decisions": total,
            "auto_decisions": auto,
            "auto_pct": round(auto / max(1, total) * 100, 1),
            "high_value_auto_decisions": high_value_auto,
            "verdict_terminal": total - pending,
            "verdict_pending": pending,
            "unattributable_terminal": unattr,
            "defensible_pct": round((total - pending) / max(1, total) * 100, 1),
            "pending_high_value_decisions": pending_high,
            "integrity_ok": self.verify_integrity(),
        }


def _must_reject(trail: DecisionAuditTrail, tag: str, **kw) -> str:
    try:
        trail.adjudicate(**kw)
    except ValueError:
        return tag
    raise AssertionError(f"应被拒绝却被接受：{tag}")


def run_fixture() -> dict:
    """fixture 最小样例：婴儿米粉 2 段全量发券、无对照 → 「无法归因」终态。

    输入 → 期望输出（断言兜底，任一分支掉咬即 AssertionError）：
      决策 1 条（AUTO, ¥62,000）＋裁决 1 条（UNATTRIBUTABLE / RC-NO-CONTROL-GROUP / AGT-035）
      → verdict_terminal=1, verdict_pending=0, unattributable_terminal=1,
        defensible_pct=100.0, pending_high_value_decisions=0, integrity_ok=True
    """
    fx = DecisionAuditTrail()
    rec = fx.record_decision(
        "promo_agent", "launch_coupon_full_release", "SKU-RiceCereal-2",
        {"coupon": "满199减40", "coverage": "ALL"},
        {"promo_flag": "on", "sales_lift_pct": 18.0},
        {"uplift_score": 0.61}, "TagDrivenMarketingAttribution", "AUTO", 62_000,
        ts="2026-07-01 10:00:00.000")
    v = fx.adjudicate(rec.record_id, "UNATTRIBUTABLE", "AGT-035",
                      "2026-07-08 09:30:00.000", reason_code="RC-NO-CONTROL-GROUP")
    rep = fx.compliance_report()
    assert (rep["total_decisions"], rep["verdict_terminal"], rep["verdict_pending"]) == (1, 1, 0)
    assert (rep["unattributable_terminal"], rep["defensible_pct"]) == (1, 100.0)
    assert (rep["pending_high_value_decisions"], rep["integrity_ok"]) == (0, True)
    assert (v.outcome, v.reason_code, v.adjudicated_by) == ("UNATTRIBUTABLE", "RC-NO-CONTROL-GROUP", "AGT-035")
    assert v.record_hash == rec.record_hash and fx.latest_verdict(rec.record_id) is v
    # 未裁决的高额决策必须留在待办分母里（与「无法归因」区分开）
    open_trail = DecisionAuditTrail()
    open_rec = open_trail.record_decision("promo_agent", "launch_coupon_full_release", "SKU-RiceCereal-2",
                                          {}, {}, {}, "TagDrivenMarketingAttribution", "AUTO", 62_000,
                                          ts="2026-07-01 10:00:00.000")
    assert open_trail.compliance_report()["pending_high_value_decisions"] == 1
    assert open_trail.compliance_report()["defensible_pct"] == 0.0
    assert open_trail.latest_verdict(open_rec.record_id) is None

    # 分支咬住：四元组的每一格缺一格都判非法
    _must_reject(fx, "无原因码的无法归因", record_id=open_rec.record_id, outcome="UNATTRIBUTABLE",
                 adjudicated_by="AGT-035", ts="2026-07-08 09:30:00.000")
    _must_reject(fx, "未注册原因码", record_id=open_rec.record_id, outcome="UNATTRIBUTABLE",
                 adjudicated_by="AGT-035", ts="2026-07-08 09:30:00.000", reason_code="RC-BECUASE-WEIRD")
    _must_reject(fx, "非复核席位裁决", record_id=open_rec.record_id, outcome="UNATTRIBUTABLE",
                 adjudicated_by="promo_agent", ts="2026-07-08 09:30:00.000", reason_code="RC-CONFOUND-WINDOW")
    _must_reject(fx, "裁决目标不存在", record_id="AUD-999999", outcome="UNATTRIBUTABLE",
                 adjudicated_by="AGT-035", ts="2026-07-08 09:30:00.000", reason_code="RC-CONFOUND-WINDOW")
    _must_reject(fx, "裁决枚举非法", record_id=open_rec.record_id, outcome="MAYBE",
                 adjudicated_by="AGT-035", ts="2026-07-08 09:30:00.000")
    _must_reject(fx, "ATTRIBUTED 漏增量", record_id=open_rec.record_id, outcome="ATTRIBUTED",
                 adjudicated_by="AGT-035", ts="2026-07-08 09:30:00.000")
    _must_reject(fx, "ATTRIBUTED 带原因码", record_id=open_rec.record_id, outcome="ATTRIBUTED",
                 adjudicated_by="AGT-035", ts="2026-07-08 09:30:00.000",
                 reason_code="RC-NO-CONTROL-GROUP", uplift_pct=6.0)
    # 改判必须换席（同源敞口），换席后旧裁决仍在链上、latest 取新值
    _must_reject(fx, "同席改判", record_id=rec.record_id, outcome="ATTRIBUTED",
                 adjudicated_by="AGT-035", ts="2026-07-09 09:30:00.000", uplift_pct=4.0)
    v2 = fx.adjudicate(rec.record_id, "ATTRIBUTED", "AGT-005", "2026-07-09 09:30:00.000", uplift_pct=4.0)
    assert len(fx.verdicts) == 2 and fx.latest_verdict(rec.record_id) is v2
    assert fx.verdicts[0].outcome == "UNATTRIBUTABLE" and fx.compliance_report()["defensible_pct"] == 100.0
    assert fx.verify_integrity() is True

    # 篡改实测：改内容必脱链（金额、裁决原因码各改一处）
    tam = DecisionAuditTrail()
    t1 = tam.record_decision("promo_agent", "launch_coupon_full_release", "SKU-RiceCereal-2",
                             {}, {}, {}, "TagDrivenMarketingAttribution", "AUTO", 62_000,
                             ts="2026-07-01 10:00:00.000")
    tam.adjudicate(t1.record_id, "UNATTRIBUTABLE", "AGT-035", "2026-07-08 09:30:00.000",
                   reason_code="RC-NO-CONTROL-GROUP")
    assert tam.verify_integrity() is True
    tam.records[0].estimated_impact_yuan = 9_000
    assert tam.verify_integrity() is False
    tam.records[0].estimated_impact_yuan = 62_000
    tam.verdicts[0].reason_code = "RC-EVIDENCE-LATE"
    assert tam.verify_integrity() is False
    tam.verdicts[0].reason_code = "RC-NO-CONTROL-GROUP"
    assert tam.verify_integrity() is True
    return rep


if __name__ == "__main__":
    print("【AI决策审计追踪本体】\n")
    trail = DecisionAuditTrail()

    # 记录一系列决策
    decisions = [
        ("procurement_agent", "create_replenishment_order", "SKU-S12Pro",
         {"qty": 500, "supplier": "宁波精工"}, {"stockout_risk": "high", "dos": 3},
         {"fused_score": 0.82}, "CrossDomainSignalFusion+PredictiveTag", "AUTO", 90_000),
        ("compliance_agent", "pause_listing_eu", "SKU-Accessory",
         {"market": "EU", "reason": "EPR非合规"}, {"compliance_status": "non_compliant"},
         {"compliance_score": 0.95}, "RegulatoryImpactPropagation", "MANAGER", 15_000),
        ("inventory_agent", "transfer_order", "SKU-A2Milk",
         {"from": "WH-CA", "to": "WH-NJ", "qty": 200}, {"wh.capacity_alert": "NORMAL"},
         {"rebalance_score": 0.65}, "MultiDCInventoryRebalancing", "AUTO", 3_500),
    ]
    # 固定时钟入链：哈希口径含 timestamp，真实时钟会让同一份代码每次跑出不同哈希
    STAMP = ("2026-06-15 14:23:11.456", "2026-06-10 09:15:33.789", "2026-06-18 16:45:22.123")

    recs = [trail.record_decision(*d, ts=STAMP[i]) for i, d in enumerate(decisions)]
    # 归因裁决：90k 补货可归因（+22% 增量），3.5k 调拨无法归因（缺对照），15k 下架待裁决
    trail.adjudicate(recs[0].record_id, "ATTRIBUTED", "AGT-035", "2026-06-22 10:00:00.000", uplift_pct=22.0)
    trail.adjudicate(recs[2].record_id, "UNATTRIBUTABLE", "AGT-035", "2026-06-22 10:12:00.000",
                     reason_code="RC-NO-CONTROL-GROUP")

    print("=" * 65)
    print("【审计记录（含哈希链）】")
    for r in recs:
        icon = "⚡" if r.who_approval_level == "AUTO" else "👤"
        print(f"  {icon} [{r.record_id}] {r.what_action_type[:35]:35s} "
              f"¥{r.estimated_impact_yuan:,} | hash:{r.record_hash}")
        print(f"     Why: {r.why_trigger_tags}  Score:{r.why_signal_scores}")

    print("\n" + "=" * 65)
    print("【归因裁决对象 AssuranceDecision】")
    for v in trail.verdicts:
        mark = "无法归因" if v.outcome == "UNATTRIBUTABLE" else f"归因 +{v.attributed_uplift_pct}%"
        print(f"  [{v.verdict_id}] {v.record_id} ← {v.outcome}({v.reason_code or '-'}) "
              f"→ {mark} | 裁决方 {v.adjudicated_by} @ {v.adjudicated_at}")
    print(f"  未裁决：{[r.record_id for r in recs if trail.latest_verdict(r.record_id) is None]}")

    integrity = trail.verify_integrity()
    print(f"\n  哈希链完整性: {'✅ 未被篡改' if integrity else '❌ 检测到篡改'}")

    report = trail.compliance_report()
    print(f"\n  合规报告: 总决策{report['total_decisions']}  "
          f"自动{report['auto_decisions']}({report['auto_pct']:.0f}%)  "
          f"高额自动决策{report['high_value_auto_decisions']}个")
    print(f"  归因闭合: 已终态{report['verdict_terminal']}（无法归因{report['unattributable_terminal']}）"
          f"  未裁决{report['verdict_pending']}/其中高额{report['pending_high_value_decisions']}"
          f"  可辩护率{report['defensible_pct']:.1f}%")

    fx_rep = run_fixture()
    print(f"\n  fixture: 米粉全量发券 → 终态{fx_rep['verdict_terminal']} "
          f"无法归因{fx_rep['unattributable_terminal']} 待办{fx_rep['pending_high_value_decisions']} "
          f"可辩护率{fx_rep['defensible_pct']:.1f}%")

    print(f"\n[✓] AI决策审计追踪本体 测试通过")
```

复跑记录（R38 补强）：卡内 ③ 代码原文抽出存 `tmp/scratch/card-code-Decision-Audit-Trail-Ontology-U5.py`，`python3 -I -W error` 三跑退出码均 0、stderr 0 字节、stdout 逐字节一致（md5 `7134d9fdce7838751aad5f7f75c558c1`；`-I` 已含 `-E`，仅标准库、无 `hash()`／随机／文件网络访问）。原记的 `-X hashseed=1/7/42` 钉不住种子：CPython 3.12.13 既不识别 `-X hashseed` 也不识别 `-X hash_seed`，未知 `-X` 键被静默接受、只落进 `sys._xoptions`，三跑实为**随机盐**；真定盐写法是 `PYTHONHASHSEED=1/7/42 python3 -S -W error`（`-I` 隐含 `-E` 会屏蔽环境变量，须换 `-S`），该组三跑 md5 同为 `7134d9fdce7838751aad5f7f75c558c1`，故结论是**输出与哈希盐无关**，不是「三颗种子一致」。哈希口径：SHA-256 over 全字段 canonical JSON（`sort_keys=True`、`ensure_ascii=False`、`default=str`，排除 `record_hash`/`verdict_hash` 自身）取前 16 hex；审计链与裁决链各自 prev 衔接＋逐条内容重算。**改前该卡 ③ 跑出不可复现 stdout**——`datetime.now()` 进入 `timestamp` 而 `timestamp` 在哈希口径内，同一段代码两次运行末段哈希不同，原卡从未满足三跑字节一致；本轮以 `record_decision(..., ts=)` 注入固定时钟修掉，默认仍走真实时钟、调用方签名不变。fixture `run_fixture()` 咬住的分支：终态两格（`ATTRIBUTED` 须给 uplift 且不得带码／`UNATTRIBUTABLE` 须带已注册码）、裁决方白名单与同体拒绝、同席改判拒绝与换席后 latest 取新值且旧裁决仍在链上、未裁决高额决策留在待办分母（`pending_high_value_decisions=1`、可辩护率 0%）与带码终态移出待办（同项 =0、可辩护率 100%）、两处篡改实测（改金额脱链、改原因码脱链，故 fixture 段 stdout 里那两行 `❌` 是预期输出而非失败）。未做变异实测与全量突变覆盖，只跑随机盐三跑＋真定盐三跑＋断言。

## ④ 技能关联

- **前置（prerequisite）**：[[Skill-Supply-Chain-Agent-Orchestration-Hub]]（编排中枢的每个决策都需要审计记录）
- **前置（prerequisite）**：[[Skill-Human-in-Loop-Approval-Gate-Tag]]（审批门控的审批记录是审计的重要组成）
- **延伸（extends）**：[[Skill-Supply-Chain-Data-Lineage-Tracking]]（血缘追踪 + 决策审计 = 完整的可解释链）
- **可组合（combinable）**：[[Skill-Cross-Domain-Supply-Chain-Signal-Fusion]]（融合信号的计算过程写入审计记录）

**R38 补强新增（归因裁决侧）**：

- **可组合（combinable）**：[[Skill-Assurance-Independence-Same-Source-Exposure-Gate]]（裁决方白名单与"改判须换席"即同源敞口门的具体落点：`RC-SOURCE-TAINTED` 的判定由该卡提供，本卡只提供拒绝位）
- **可组合（combinable）**：[[Skill-Anomaly-Queue-Governance-Registry]]（`verdict_pending` 的高额决策作为治理待办入队；带码的 `UNATTRIBUTABLE` 已闭合，不入队——两格不能混）
- **延伸（extends）**：[[Skill-Decision-Outcome-Closed-Loop-Learning]]（裁决结果回流才有闭环学习，本卡的 `AssuranceDecision` 是它的输入对象）
- **对照（contrast）**：[[Skill-Tag-Driven-Marketing-Attribution]]（归因方法侧给出 uplift 数字；该方法结构上给不出时即本卡的 `RC-*` 码，两卡共用同一份终态定义）

- 组合：与 [[Skill-Feature-Engineering]] 结合可增强跨域决策能力
- 组合：与 [[Skill-RFM-Customer-Segmentation]] 结合可增强跨域决策能力

## ⑤ 商业价值评估

- **ROI预估**：合规审计（SOC2/ISO27001）要求决策可追溯，审计准备时间从"2周人工整理"→"即时查询"节省约80小时；防止AI误操作后无法追责的法律风险（潜在损失不可估量）
- **实施难度**：⭐⭐⭐☆☆（技术上是Append-only存储+哈希链，工程可行性高）
- **优先级评分**：⭐⭐⭐⭐⭐（监管要求：EU AI Act要求高风险AI系统的决策可追溯；Amazon也要求卖家能解释账号操作历史）
- **补强后的可辩护率口径（R38）**：审计价值指标从「能否查到记录」升级为「查到的记录里有多少给出了可辩护结论」——可辩护率 = 已终态裁决 / 总决策（带码 `UNATTRIBUTABLE` 计入分子），目标 ≥95%；`pending_high_value_decisions` 为治理待办，目标恒为 0。案例4 单条无法归因裁决即驳回 ¥48 万追加券预算，这是只有 5W 的审计记录给不出的产出；实施难度与优先级维持原评（追加的是裁决对象与第二条哈希链，不新增外部依赖）。
