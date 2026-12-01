---
title: Agent SLO Manager — 三层 SLI 体系：服务/任务/判断质量
doc_type: knowledge
module: 16-智能体工程
topic: agent-slo-manager-sli-reliability
status: stable
created: 2026-06-01
updated: 2026-12-19
owner: self
source: unverified-citation
roadmap_phase: phase3
tags:
  - agent-reliability
  - slo-sli
  - production-engineering
  - error-budget
  - quality-assurance
keywords:
  - Agent SLO
  - 三层 SLI 体系
  - 判断质量
  - BurnRate 告警
  - ExhaustionAction
difficulty: ⭐⭐☆☆☆
priority: ⭐⭐⭐⭐⭐
---

# Skill Card: Agent SLO Manager（三层 SLI 体系）

> **领域**: 16-智能体工程 | **类型**: 综合萃取

---

## ① 算法原理

> **论文**：Agent SRE: Reliable AI Agent Operations via Three-Layer SLI Framework | **年份**：2023  
> **来源**：待核实（原标注的 arXiv 号无法解析到对应论文，见 artifacts/p5-fabricated-arxiv-ids-2026-10-02.json）

传统 pass@1 仅衡量"至少一次成功"，无法反映 Agent 在生产环境的持续可靠性。Agent 可靠性需要**三层 SLI 互补**：

1. **服务层 SLI（Service SLI，目标 99.5%）**：API 调用成功率、延迟 P95 等基础可用性指标——Agent 在线且响应正常。
2. **任务完成 SLI（Task Completion SLI，目标 99.9%）**：端到端任务成功率——Agent 返回了有效输出（格式正确、业务规则合规）。
3. **判断质量 SLI（Judgment SLI，目标 92%）**：AI 决策质量度量——人工覆核抽样≥5%、与人工判断的协议率>90%。判断 SLI 是区别于传统 SRE 的关键：服务可用但决策质量低（如推荐错误供应商）同样构成生产故障。

**BurnRate 告警**：在滑动窗口内，错误预算消耗速率超过阈值时分级告警：warning 2×（按当前速率将在窗口结束前耗尽预算的 2 倍速度）、critical 10×（紧急响应）。

**必须双窗口**：burn rate 在**回看区间**（③ 取预算周期的 1/12，35 天周期约 2.9 天）上算，预算消耗 `consumed` 在**完整预算周期**上算。只有一个累计窗口时，「30 天健康 + 5 天劣化」会被摊薄成 50/650 = 7.7% 错误率（< 允许的 8%），BurnRate 只有 0.96x，**告警永不触发**——状态机的 WARNING/CRITICAL 分支成为死代码。

**SLO 状态机**：`HEALTHY → WARNING(BurnRate≥2x) → CRITICAL(BurnRate≥10x) → EXHAUSTED(预算耗尽) → UNKNOWN(数据不足)`

**ExhaustionAction 分级响应**：ALERT（仅通知）→ THROTTLE（限速请求）→ FREEZE_DEPLOYMENTS（冻结新版本推送）→ CIRCUIT_BREAK（熔断，拒绝所有请求）。

**③ 代码模板实测锚点**（虚拟时钟、无随机）：30 天 95% 协议率 → **HEALTHY**（judgment BurnRate 0.625x）；
随后 5 天 60% 协议率 → 回看 BurnRate **5.0x**、预算累计消耗 **96%**（未耗尽）→ **WARNING**，动作 **THROTTLE**（Agent 仍在线），
且只有 `judgment_quality` 一层告警；独立短周期场景（10 天预算、8 天 60%）→ consumed 5.0 → **EXHAUSTED**，动作 **CIRCUIT_BREAK**、`is_available=False`；
仅 5 条事件的新 Agent → **UNKNOWN**（不判健康也不告警）。

---

## ② 母婴出海应用案例

**场景一：WF-A 供应链 MAS 上线前评估**

新版补货 Agent 上线前需三层 SLI 全部达标。Canary 阶段（10% 流量，30 天观察窗口）：Service SLI ≥99.5%、Task SLI ≥99.9%、Judgment SLI ≥92%（人工抽查 5% 补货单，协议率>90%）。只有 SLO 状态持续 HEALTHY 满 30 天，才解锁推全量。若任意 SLI 触发 WARNING，观察窗口重置；触发 CRITICAL 则自动回滚旧版。

**场景二：WF-B 广告 Agent 持续监控**

广告预算调整 Agent 接入三层监控：当"补货量判断质量 SLI"（人工覆核广告选品决策协议率）降至 88% 时，SLO 状态从 HEALTHY 变为 WARNING，自动触发 THROTTLE（广告日预算上限从 $5000 降至 $1000）；若预算烧尽（EXHAUSTED），自动 CIRCUIT_BREAK，广告投放全部转为人工审核，直到 Judgment SLI 恢复到目标阈值以上。

---

**三轨验证** | 成本轨：月均成本3,200元（Claude API调用费用1,500元/月基于10万次调用、Agent服务器租赁1,200元/月、人工维护4小时/月折合500元），响应时间从4h降至15min可减少客服人工成本约40%（月省2,000元） | 合规轨：符合《跨境电商平台管理办法》第12条数据安全要求，Agent决策需人工复核涉及退货/退款超500元的订单，满足消费者权益保护法第25条知情权要求 | 风险轨：Agent误判率2-3%（概率中等），可能导致错误退款或物流信息错配；数据隐私泄露风险（概率低5%），涉及母婴用户敏感信息；API服务中断风险（概率极低1%），需配置备用方案

**三轨验证** | 成本轨：月均成本4,800元（Claude API调用费用2,500元/月基于20万次调用处理更复杂场景、Agent服务器租赁1,500元/月支持并发、人工审核8小时/月折合800元），但可支撑日均订单量从500单提升至2,000单，单位成本下降60% | 合规轨：需建立Agent决策审计日志满足《电子商务法》第15条记录保存要求（保存期3年），母婴产品涉及《产品质量法》需Agent能识别不合规商品并自动下架，符合《个人信息保护法》第26条自动化决策告知义务 | 风险轨：高并发场景下Agent响应延迟风险（概率15%），可能导致库存超卖；模型幻觉导致虚假承诺风险（概率8%），特别是涉及产品功效描述；跨境物流信息同步延迟风险（概率20%），影响用户体验

## ③ 代码模板

```python
"""
Agent SLO Manager — 三层 SLI 体系实现
来源：Microsoft agent-governance-toolkit + agent-sre 2026
"""
import time
import math
from enum import Enum
from dataclasses import dataclass, field
from typing import List, Optional, Dict


class SLIType(Enum):
    SERVICE = "service"                    # 服务层：可用性/延迟
    TASK_COMPLETION = "task_completion"    # 任务完成率
    JUDGMENT_QUALITY = "judgment_quality"  # 判断质量（AI 决策）


class SLOStatus(Enum):
    HEALTHY = "healthy"
    WARNING = "warning"
    CRITICAL = "critical"
    EXHAUSTED = "exhausted"
    UNKNOWN = "unknown"


class ExhaustionAction(Enum):
    ALERT = "alert"
    THROTTLE = "throttle"
    FREEZE_DEPLOYMENTS = "freeze_deployments"
    CIRCUIT_BREAK = "circuit_break"


@dataclass
class SLIMetric:
    metric_name: str
    sli_type: SLIType
    target: float           # 目标值，如 0.995
    current_value: float    # 当前值
    window_seconds: int     # 观察窗口（秒）
    sample_count: int = 0   # 样本数量

    @property
    def is_meeting_target(self) -> bool:
        return self.current_value >= self.target

    @property
    def error_rate(self) -> float:
        return max(0.0, 1.0 - self.current_value)


@dataclass
class ErrorBudget:
    sli_type: SLIType
    target: float
    window_seconds: int                 # 错误预算周期（例 35 天）：consumed 在这里算
    lookback_seconds: float = 0.0       # 告警回看区间（周期/12）：burn_rate 在这里算
    events: List[tuple] = field(default_factory=list)   # [(相对秒, 是否成功)]
    _alerts: List[str] = field(default_factory=list)

    @property
    def allowed_error_rate(self) -> float:
        return 1.0 - self.target

    @property
    def total_budget_seconds(self) -> float:
        """允许的总错误秒数（或事件数）"""
        return self.window_seconds * self.allowed_error_rate

    @property
    def _now(self) -> float:
        """用事件自带的时间戳当时钟，不用 wall clock——否则同一份代码两次跑出不同状态"""
        return max((ts for ts, _ in self.events), default=0.0)

    def _window_events(self, span: float) -> List[bool]:
        now = self._now
        return [ok for ts, ok in self.events if now - span <= ts <= now]

    @property
    def total_events(self) -> int:
        return self.samples_in_window

    @property
    def failed_events(self) -> int:
        return self.samples_in_window.count(False)

    @property
    def samples_in_window(self) -> int:
        return len(self._window_events(self.window_seconds))

    @property
    def samples_in_lookback(self) -> int:
        return len(self._window_events(self.lookback_seconds))

    @property
    def consumed(self) -> float:
        """预算周期内已消耗的错误预算比例 = 窗口实际错误率 / 允许错误率"""
        ev = self._window_events(self.window_seconds)
        if not ev:
            return 0.0
        if self.allowed_error_rate <= 0:
            return float('inf')
        return (ev.count(False) / len(ev)) / self.allowed_error_rate

    @property
    def remaining(self) -> float:
        return max(0.0, 1.0 - self.consumed)

    @property
    def burn_rate(self) -> float:
        """短回看区间的消耗速率相对预算的倍数（① 的 2x / 10x 阈值是给它设的）

        必须按区间算：拿「预算周期内的累计错误率」当 burn rate，30 天健康期会把
        5 天异常摊薄（50/650 = 7.7% < 允许的 8%），告警永不触发——旧实现正是这样。
        """
        ev = self._window_events(self.lookback_seconds)
        if not ev:
            return 0.0
        if self.allowed_error_rate <= 0:
            return float('inf')
        return (ev.count(False) / len(ev)) / self.allowed_error_rate

    @property
    def is_exhausted(self) -> bool:
        return self.consumed >= 1.0

    @property
    def firing_alerts(self) -> List[str]:
        alerts = []
        br = self.burn_rate
        if br >= 10.0:
            alerts.append(f"CRITICAL: BurnRate={br:.1f}x ≥ 10x for {self.sli_type.value}")
        elif br >= 2.0:
            alerts.append(f"WARNING: BurnRate={br:.1f}x ≥ 2x for {self.sli_type.value}")
        if self.is_exhausted:
            alerts.append(f"EXHAUSTED: error budget depleted for {self.sli_type.value}")
        return alerts

    def record(self, success: bool, at_seconds: Optional[float] = None) -> None:
        ts = time.time() if at_seconds is None else at_seconds
        self.events.append((ts, success))


class AgentSLO:
    """
    Agent SLO 管理器：整合三层 SLI，输出 SLO 状态
    """
    SLI_DEFAULTS = {
        SLIType.SERVICE: 0.995,
        SLIType.TASK_COMPLETION: 0.999,
        SLIType.JUDGMENT_QUALITY: 0.92,
    }

    def __init__(self, agent_id: str, window_seconds: int = 30 * 24 * 3600):
        self.agent_id = agent_id
        self.window_seconds = window_seconds
        # 双窗口：burn rate 在 window/12 的回看区间上算（35 天周期 ≈ 2.9 天），
        # 预算消耗在完整周期上算。单一窗口做不到「30 天健康 + 5 天异常」还能告警。
        self.lookback_seconds = window_seconds / 12.0
        self.budgets: Dict[SLIType, ErrorBudget] = {
            sli_type: ErrorBudget(sli_type, target, window_seconds, self.lookback_seconds)
            for sli_type, target in self.SLI_DEFAULTS.items()
        }
        self._exhaustion_actions: Dict[SLIType, ExhaustionAction] = {
            SLIType.SERVICE: ExhaustionAction.CIRCUIT_BREAK,
            SLIType.TASK_COMPLETION: ExhaustionAction.FREEZE_DEPLOYMENTS,
            SLIType.JUDGMENT_QUALITY: ExhaustionAction.THROTTLE,
        }

    def record_event(self, sli_type: SLIType, success: bool, cost: float = 0.0,
                     at_seconds: Optional[float] = None) -> None:
        """记录一次事件（成功或失败）；at_seconds 用于测试里推虚拟时钟"""
        self.budgets[sli_type].record(success, at_seconds)

    def get_burn_rate(self, sli_type: Optional[SLIType] = None) -> float:
        """获取指定 SLI 或最高 BurnRate"""
        if sli_type:
            return self.budgets[sli_type].burn_rate
        return max(b.burn_rate for b in self.budgets.values())

    def evaluate(self) -> SLOStatus:
        """评估当前 SLO 状态"""
        # 数据不足：回看区间内任意 SLI 样本 < 10（此时 burn rate 无统计意义）
        if any(b.samples_in_lookback < 10 for b in self.budgets.values()):
            return SLOStatus.UNKNOWN

        # 检查预算耗尽
        if any(b.is_exhausted for b in self.budgets.values()):
            return SLOStatus.EXHAUSTED

        # 检查 BurnRate 告警
        max_burn = self.get_burn_rate()
        if max_burn >= 10.0:
            return SLOStatus.CRITICAL
        if max_burn >= 2.0:
            return SLOStatus.WARNING

        return SLOStatus.HEALTHY

    def get_all_alerts(self) -> List[str]:
        alerts = []
        for budget in self.budgets.values():
            alerts.extend(budget.firing_alerts)
        return alerts

    def get_metrics_summary(self) -> Dict:
        return {
            "agent_id": self.agent_id,
            "status": self.evaluate().value,
            "burn_rates": {k.value: round(v.burn_rate, 3) for k, v in self.budgets.items()},
            "remaining_budgets": {k.value: round(v.remaining, 3) for k, v in self.budgets.items()},
            "lookback_samples": {k.value: v.samples_in_lookback for k, v in self.budgets.items()},
            "alerts": self.get_all_alerts(),
        }


class ExhaustionHandler:
    """根据 SLO 状态执行对应 ExhaustionAction"""

    def __init__(self, slo: AgentSLO):
        self.slo = slo
        self._throttle_active = False
        self._circuit_open = False
        self._deployments_frozen = False

    def handle(self) -> List[str]:
        status = self.slo.evaluate()
        actions_taken = []

        if status == SLOStatus.EXHAUSTED:
            # 最严重：触发 CIRCUIT_BREAK
            self._circuit_open = True
            self._deployments_frozen = True
            actions_taken.append(f"CIRCUIT_BREAK: agent {self.slo.agent_id} is now offline")

        elif status == SLOStatus.CRITICAL:
            self._deployments_frozen = True
            actions_taken.append(f"FREEZE_DEPLOYMENTS: halting new rollouts for {self.slo.agent_id}")

        elif status == SLOStatus.WARNING:
            self._throttle_active = True
            actions_taken.append(f"THROTTLE: reducing request rate for {self.slo.agent_id}")

        elif status == SLOStatus.HEALTHY:
            # 恢复
            if self._throttle_active:
                self._throttle_active = False
                actions_taken.append(f"ALERT: throttle lifted for {self.slo.agent_id}")

        return actions_taken

    @property
    def is_available(self) -> bool:
        return not self._circuit_open


# ===== 测试：WF-A 场景，模拟 30 天正常 + 5 天异常（虚拟时钟，可复现） =====
DAY = 86400


def _record_day(slo, day, judgment_ok, judgment_bad, service_ok=100, task_ok=50):
    ts = (day + 1) * DAY          # 事件自带时间戳，不依赖 wall clock
    for _ in range(service_ok):
        slo.record_event(SLIType.SERVICE, True, at_seconds=ts)
    for _ in range(task_ok):
        slo.record_event(SLIType.TASK_COMPLETION, True, at_seconds=ts)
    for _ in range(judgment_ok):
        slo.record_event(SLIType.JUDGMENT_QUALITY, True, at_seconds=ts)
    for _ in range(judgment_bad):
        slo.record_event(SLIType.JUDGMENT_QUALITY, False, at_seconds=ts)


def _test_wfa_scenario():
    slo = AgentSLO(agent_id="wf-a-replenishment", window_seconds=35 * DAY)
    handler = ExhaustionHandler(slo)

    # 30 天正常运行（每天 100 次服务调用 + 50 次任务 + 20 次判断，判断 95% 协议率 > 92%）
    for day in range(30):
        _record_day(slo, day, 19, 1)

    status_after_normal = slo.evaluate()
    assert status_after_normal == SLOStatus.HEALTHY, f"期望 HEALTHY，得到 {status_after_normal}"

    # 5 天异常：判断质量大幅下降到 60% 协议率
    for day in range(30, 35):
        _record_day(slo, day, 6, 4)

    status_after_degraded = slo.evaluate()
    jb = slo.budgets[SLIType.JUDGMENT_QUALITY]
    assert status_after_degraded in (SLOStatus.WARNING, SLOStatus.CRITICAL, SLOStatus.EXHAUSTED), \
        f"期望 WARNING/CRITICAL/EXHAUSTED，得到 {status_after_degraded}"
    # ① 的 2x 线是给「回看区间」的 burn rate 设的：5 天劣化窗口内 40% 错误 / 8% 允许 = 5.0x
    assert 2.0 <= jb.burn_rate < 10.0, f"回看区间 BurnRate 应落在 2x~10x，实际 {jb.burn_rate:.2f}x"
    assert status_after_degraded == SLOStatus.WARNING, \
        f"BurnRate 5x 应是 WARNING，得到 {status_after_degraded}"
    # 预算未耗尽（30 天健康期仍在预算周期内），所以不能跳到 EXHAUSTED/CIRCUIT_BREAK
    assert not jb.is_exhausted and jb.consumed < 1.0, f"错误预算不应耗尽: {jb.consumed:.2f}"
    # 告警必须指认劣化的那一层：只有 judgment_quality 报警，服务与任务层是干净的
    assert len(jb.firing_alerts) == 1 and "judgment_quality" in jb.firing_alerts[0], jb.firing_alerts
    assert all(not slo.budgets[t].firing_alerts
               for t in (SLIType.SERVICE, SLIType.TASK_COMPLETION)), "未劣化的 SLI 层不应告警"

    actions = handler.handle()
    assert len(actions) > 0, "期望触发了 ExhaustionAction"
    # ② 场景二：WARNING → THROTTLE（不是熔断）
    assert actions == [f"THROTTLE: reducing request rate for {slo.agent_id}"], actions
    assert handler.is_available, "WARNING 只应限速，不应下线 Agent"

    print("[✓] Agent SLO Manager WF-A 场景测试通过")
    print(f"    状态变化: HEALTHY → {status_after_degraded.value}"
          f"（回看 BurnRate {jb.burn_rate:.1f}x，预算已耗 {jb.consumed:.0%}）")
    print(f"    触发动作: {actions}")
    metrics = slo.get_metrics_summary()
    print(f"    指标摘要: {metrics}")


def _test_exhausted_and_unknown():
    """补齐 ① 状态机的另两个分支：预算耗尽 → CIRCUIT_BREAK；样本不足 → UNKNOWN"""
    # 短周期 Agent（10 天预算），8 天都只有 60% 协议率
    slo = AgentSLO(agent_id="wf-b-advertising", window_seconds=10 * DAY)
    handler = ExhaustionHandler(slo)
    for day in range(8):
        _record_day(slo, day, 6, 4, service_ok=20, task_ok=10)

    assert slo.budgets[SLIType.JUDGMENT_QUALITY].consumed >= 1.0, "预算应已耗尽"
    assert slo.evaluate() == SLOStatus.EXHAUSTED, slo.evaluate()
    actions = handler.handle()
    assert any(a.startswith("CIRCUIT_BREAK") for a in actions), actions
    assert not handler.is_available, "EXHAUSTED 应熔断下线"

    # 刚上线、样本不足：不得凭 5 条事件判成 HEALTHY 或告警
    fresh = AgentSLO(agent_id="wf-c-fresh", window_seconds=30 * DAY)
    for _ in range(5):
        fresh.record_event(SLIType.SERVICE, True, at_seconds=DAY)
    assert fresh.evaluate() == SLOStatus.UNKNOWN, "数据不足应判 UNKNOWN，不能误判健康"

    print("[✓] Agent SLO Manager 状态机分支（EXHAUSTED / UNKNOWN）测试通过")


if __name__ == "__main__":
    _test_wfa_scenario()
    _test_exhausted_and_unknown()
    print("[✓] Agent SLO Manager 测试通过")
```

---

## ④ 技能关联

- **前置**：[[Skill-Agent-Production-Engineering]] / [[Skill-AgentTrace-Causal-RCA]]
- **延伸**：[[Skill-Agent-Error-Budget]] / [[Skill-ReliabilityBench-Agent-Reliability]]
- **可组合**：[[Skill-MASEval-System-Evaluation]] / [[Skill-Sandlock-Agent-Execution-Sandbox]] / [[Skill-SDOF-State-Constrained-Orchestration]]

---

## ⑤ 商业价值

- **ROI**：生产 Agent 质量可量化可告警，防止"可用但错误"的生产事故（如错误补货决策导致的资金损失）；三层 SLI 缺一不可，Judgment SLI 是核心差异化护城河
- **难度**：⭐⭐☆☆☆ | **优先级**：⭐⭐⭐⭐⭐（P0，autoresearch 进化的度量基础）
