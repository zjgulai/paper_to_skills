---
title: Data Quality Monitor Alert — 多维数据质量监控与异常告警（SPC + KL 散度）
doc_type: knowledge
module: 22-数据采集工程
topic: data-quality-monitor-alert
status: stable
created: 2026-06-19
updated: 2026-12-18
owner: self
source: human+ai
roadmap_phase: phase1
expert_seats:
  - AGT-046
---

# Skill Card: Data Quality Monitor Alert

> **领域**：数据采集工程 × 质量治理 | **类型**: 工程基础
> **桥梁**: 22-数据采集工程 ↔ 04-供应链 | **2026年**

---

## ① 算法原理

### 核心思想

数据质量问题是 Skill 决策失效的最主要原因：SP-API 延迟 2 小时未推数据（延迟告警）、某 ASIN 的销量字段突然全为 0（缺失告警）、广告 ROAS 分布从均值 3.2 突变为 8.5（分布漂移告警）。

**三维检测体系**：
1. **延迟检测**：监控数据到达时间，超过阈值触发告警
2. **缺失检测**：统计字段空值率、行数骤降
3. **分布漂移检测**：用 **KL 散度**（Kullback-Leibler Divergence）量化当前分布与历史基准分布的偏离程度；用 **SPC 控制图**（统计过程控制，3σ 规则）检测单指标异常

### 数学直觉

**KL 散度（分布漂移）**：

$$D_{KL}(P \| Q) = \sum_i P(i) \ln \frac{P(i)}{Q(i)}$$

其中 $Q$ 为历史基准分布，$P$ 为当前分布。$D_{KL} > 0.1$ 告警，$> 0.3$ 严重告警。

**SPC 控制图（3σ 规则）**：

$$\text{UCL} = \mu + 3\sigma, \quad \text{LCL} = \mu - 3\sigma$$

当前观测值 $x$ 超出控制线即为异常：$x > \text{UCL}$ 或 $x < \text{LCL}$。

### 关键假设

- 历史数据窗口 ≥ 14 天（建立可靠基准）
- 指标分布近似稳定（季节性需单独处理）
- 告警触发后人工介入或 Agent 自动降级

### 质量等级标记随数据下发（L0 降级，禁止静默补齐）

三条假设里最容易被工程实现悄悄丢掉的是第三条「告警触发后降级」，典型形态是：**告警只落在监控台，数据本身却以「干净」的样子流向下游**。监控台会过期、会被忽略，下游 Skill 拿到的仍然是一份看不出问题的载荷。所以检测结论必须变成**数据里的一个字段**，而不是日志里的一行。

**四格等级**（只降不升）：

| 等级 | 含义 | 下游动作 |
|------|------|---------|
| L3 | 完整可信 | 正常进决策 |
| L2 | 批次有警告级问题（延迟/空值超阈但未失效） | 可决策，结论需复核 |
| L1 | 值可疑：分布漂移（任意级别）或 SPC 越限达严重级 | 只看趋势，不看绝对值（不整批隔离） |
| **L0** | **源失效（延迟或整批缺失达严重级）或该行关键字段缺失** | **禁止进决策，隔离回补** |

**两条硬规则**：

1. **标记随数据下发**：每条记录携带自己的 `_dq = {grade, reasons}` 字段。等级由监控告警在出口处折算写入，之后**只降不升**——下游任何节点无权把 L0 改回 L3；抬级请求改不动等级，但会作为一条原因留在 `reasons` 里可审。批次等级写入每一行，但每行是独立副本：单行因缺字段降到 L0 既不连坐同批其他行，也不回写批次母本。
2. **禁止静默补齐**：缺数据时不得填 0、不得填均值、不得沿用上一期值。下游唯一的取值入口 `read_field(record, key)` **签名里没有 default 参数**——想静默补齐在调用点就拿不到值，只能显式处理 MISSING。填默认值不是「保守处理」，而是**造出一条不存在的记录**：0 销量会被补货算法读成「卖得差、别补」，沿用上一期库存会被读成「没动过」，其错误方向与数据本身相反，且事后无从分辨。缺失的正确去向是 L0 + 隔离 + 回补重发。

> 反面判断：本机制的代价是可用率数字变难看（L0 被隔离的记录会出现在「未决策」堆里）。若为了让看板显示 100% 覆盖而回填默认值，等于用监控台的美观换决策输入的真实性，与本卡的存在理由直接冲突。

---

## ② 母婴出海应用案例

**场景 A：SP-API 数据延迟自动告警**

- **业务问题**：SP-API 有时会出现 2-4 小时数据空洞（Amazon 服务端延迟），若 Agent 在此期间按「库存为 0」决策会触发错误补货
- **数据要求**：每批次采集的时间戳 + 期望采集频率配置
- **预期产出**：距上次成功采集超 90 分钟 → Level-1 告警；超 3 小时 → Level-2 告警 + 触发降级（使用上次已知数据）
- **业务价值**：避免因数据空洞导致错误补货 2-3 次/月，每次错误补货成本约 **2 万元**，年化节省 **48-72 万元**

**场景 B：广告 ROAS 分布漂移检测**

- **业务问题**：某次 Amazon 广告结算 bug 导致 ROAS 数据虚高（从正常 3.2 → 异常 12.8），运营误以为广告效果爆发，加大预算，实际亏损
- **数据要求**：过去 30 天的 ROAS 日度分布（历史基准）
- **预期产出**：KL 散度 > 0.3 时触发告警，暂停自动出价调整，等待人工确认
- **业务价值**：避免基于错误数据做广告扩量决策，防止单次事故损失约 **10-20 万元**

**场景 C：质量等级随载荷下发，缺价 SKU 不许按 0 元补货**

- **业务问题**：SP-API 拉回的 1,200 行在售 SKU 快照里，137 行的 `price` 因字段映射改动为空。管道为了「不让下游报错」统一填 0，补货 Skill 按 0 售价算毛利 → 全批判为亏损 → 直接停补，其中 61 个是月销 Top 的奶粉/纸尿裤主力 SKU，断货一周
- **数据要求**：批次告警汇总 + 每行原始字段（保留空值，不预处理）
- **预期产出**：出口处折算质量读数，137 行 price 缺失 → 该行 `_dq.grade = L0` 随载荷下发，补货 Skill 只消费非 L0 的 1,063 行；L0 堆进回补队列，重发后等级由新批次出口重新判定（下游不得自改）
- **业务价值**：避免「缺数据被填成合法值」造成的整批反向决策，按 61 个主力 SKU × 断货 7 天 × 日均毛利 380 元估，单次事故避免损失约 **16 万元**（频次与是否与场景 A 重复计入的口径见 ⑤ 场景4）

---

**三轨验证** | 成本轨：月均成本1200元（云监控服务800元/月+人工运维4小时/月×100元/小时），年度投入14400元 | 合规轨：符合《电商法》第十五条数据真实性要求，满足跨境电商商品信息准确度规范（GB/T 35273），通过ISO 8601时间戳审计可追溯 | 风险轨：数据源API变更导致监控失效（概率15%），爬虫被反爬限流（概率8%），数据延迟超过2小时影响库存同步（概率12%）

**三轨验证** | 成本轨：月均成本2800元（自建监控系统开发维护1500元/月+专职数据质量工程师1300元/月人力成本），年度投入33600元 | 合规轨：超额满足Amazon Seller Central数据质量>99%要求，符合GDPR个人数据处理规范，建立完整的数据血源追踪体系满足跨境溯源要求 | 风险轨：自建系统技术债积累导致维护成本上升（概率20%），关键人员离职造成知识断层（概率10%），系统故障导致数据质量监控盲区（概率5%）

## ③ 代码模板

```python
"""
Data Quality Monitor Alert
多维数据质量监控：延迟检测 + 缺失检测 + SPC 控制图 + KL 散度分布漂移
依赖：标准库（statistics, math, datetime）
"""

import math
import time
import statistics
from dataclasses import dataclass, field
from datetime import datetime, timezone, timedelta
from typing import Any
from enum import Enum


# ─── 告警等级 ─────────────────────────────────────────────────────────────────

class AlertLevel(Enum):
    OK = "OK"
    WARNING = "WARNING"
    CRITICAL = "CRITICAL"


@dataclass
class DataQualityAlert:
    metric_name: str
    check_type: str      # latency / missing / distribution_drift / spc_outlier
    level: AlertLevel
    value: float
    threshold: float
    message: str
    timestamp: str = field(
        default_factory=lambda: datetime.now(timezone.utc).isoformat()
    )


# ─── SPC 控制图 ───────────────────────────────────────────────────────────────

class SPCControlChart:
    """
    统计过程控制（3σ 规则）
    - fit(): 用历史数据建立控制限
    - check(): 检测新观测值是否超出控制线
    """

    def __init__(self, name: str, sigma_multiplier: float = 3.0):
        self.name = name
        self.sigma = sigma_multiplier
        self.mean: float | None = None
        self.std: float | None = None
        self.ucl: float | None = None
        self.lcl: float | None = None

    def fit(self, historical: list[float]) -> None:
        if len(historical) < 2:
            raise ValueError("需要至少 2 个历史数据点")
        self.mean = statistics.mean(historical)
        self.std = statistics.stdev(historical)
        self.ucl = self.mean + self.sigma * self.std
        self.lcl = self.mean - self.sigma * self.std

    def check(self, value: float) -> DataQualityAlert | None:
        if self.mean is None:
            return None

        if value > self.ucl or value < self.lcl:
            deviation = abs(value - self.mean) / (self.std or 1e-9)
            level = AlertLevel.CRITICAL if deviation > 5 else AlertLevel.WARNING
            return DataQualityAlert(
                metric_name=self.name,
                check_type="spc_outlier",
                level=level,
                value=round(value, 4),
                threshold=self.ucl if value > self.ucl else self.lcl,
                message=(f"{self.name} 超出控制限：{value:.3f} "
                         f"（UCL={self.ucl:.3f}, LCL={self.lcl:.3f}, "
                         f"偏差={deviation:.1f}σ）"),
            )
        return None


# ─── KL 散度分布漂移检测 ──────────────────────────────────────────────────────

class KLDriftDetector:
    """
    基于 KL 散度检测数值型指标的分布漂移
    使用直方图分桶近似连续分布
    """

    def __init__(self, name: str, bins: int = 10,
                 warn_threshold: float = 0.1,
                 critical_threshold: float = 0.3):
        self.name = name
        self.bins = bins
        self.warn_threshold = warn_threshold
        self.critical_threshold = critical_threshold
        self._baseline: list[float] = []
        self._bin_edges: list[float] = []

    def _to_distribution(self, data: list[float]) -> list[float]:
        """数据 → 归一化直方图（概率分布）"""
        if not data or not self._bin_edges:
            return []

        edges = self._bin_edges
        counts = [0] * (len(edges) - 1)
        for x in data:
            for i in range(len(edges) - 1):
                if edges[i] <= x < edges[i + 1]:
                    counts[i] += 1
                    break
            else:
                counts[-1] += 1  # 超出最大值归入最后一桶

        total = sum(counts) or 1
        # 加 epsilon 防止 log(0)
        return [(c + 1e-9) / (total + len(counts) * 1e-9) for c in counts]

    def fit_baseline(self, baseline_data: list[float]) -> None:
        """用历史数据建立基准分布"""
        self._baseline = baseline_data
        min_val = min(baseline_data)
        max_val = max(baseline_data)
        step = (max_val - min_val) / self.bins or 1.0
        self._bin_edges = [min_val + i * step for i in range(self.bins + 1)]

    def _kl_divergence(self, p: list[float], q: list[float]) -> float:
        """KL(P || Q)，P 为当前，Q 为基准"""
        kl = 0.0
        for pi, qi in zip(p, q):
            if pi > 0 and qi > 0:
                kl += pi * math.log(pi / qi)
        return kl

    def check(self, current_data: list[float]) -> DataQualityAlert | None:
        if not self._baseline or not self._bin_edges:
            return None

        baseline_dist = self._to_distribution(self._baseline)
        current_dist = self._to_distribution(current_data)

        if not baseline_dist or not current_dist:
            return None

        kl = self._kl_divergence(current_dist, baseline_dist)

        if kl >= self.critical_threshold:
            return DataQualityAlert(
                metric_name=self.name,
                check_type="distribution_drift",
                level=AlertLevel.CRITICAL,
                value=round(kl, 4),
                threshold=self.critical_threshold,
                message=f"{self.name} 分布严重漂移：KL={kl:.4f} ≥ {self.critical_threshold}",
            )
        elif kl >= self.warn_threshold:
            return DataQualityAlert(
                metric_name=self.name,
                check_type="distribution_drift",
                level=AlertLevel.WARNING,
                value=round(kl, 4),
                threshold=self.warn_threshold,
                message=f"{self.name} 分布漂移：KL={kl:.4f} ≥ {self.warn_threshold}",
            )
        return None


# ─── 延迟 & 缺失检测 ──────────────────────────────────────────────────────────

class DataFreshnessChecker:
    """检测数据是否按时到达"""

    def __init__(self, name: str,
                 warn_minutes: float = 60.0,
                 critical_minutes: float = 180.0):
        self.name = name
        self.warn_minutes = warn_minutes
        self.critical_minutes = critical_minutes
        self._last_received: datetime | None = None

    def record_arrival(self) -> None:
        self._last_received = datetime.now(timezone.utc)

    def check(self) -> DataQualityAlert | None:
        if self._last_received is None:
            return DataQualityAlert(
                metric_name=self.name,
                check_type="latency",
                level=AlertLevel.WARNING,
                value=-1.0,
                threshold=self.warn_minutes,
                message=f"{self.name} 从未收到数据",
            )

        elapsed = (datetime.now(timezone.utc) - self._last_received).total_seconds() / 60
        if elapsed >= self.critical_minutes:
            return DataQualityAlert(
                metric_name=self.name,
                check_type="latency",
                level=AlertLevel.CRITICAL,
                value=round(elapsed, 1),
                threshold=self.critical_minutes,
                message=f"{self.name} 数据延迟 {elapsed:.1f} 分钟（严重）",
            )
        elif elapsed >= self.warn_minutes:
            return DataQualityAlert(
                metric_name=self.name,
                check_type="latency",
                level=AlertLevel.WARNING,
                value=round(elapsed, 1),
                threshold=self.warn_minutes,
                message=f"{self.name} 数据延迟 {elapsed:.1f} 分钟",
            )
        return None


class MissingnessChecker:
    """检测字段空值率和行数骤降"""

    def __init__(self, name: str,
                 max_null_rate: float = 0.05,
                 min_row_ratio: float = 0.5):
        self.name = name
        self.max_null_rate = max_null_rate
        self.min_row_ratio = min_row_ratio
        self._baseline_rows: int | None = None

    def set_baseline_rows(self, count: int) -> None:
        self._baseline_rows = count

    def check(self, data: list[Any], field_values: list[Any | None]) -> list[DataQualityAlert]:
        alerts = []
        total = len(field_values)
        if total == 0:
            return alerts

        # 空值率
        null_count = sum(1 for v in field_values if v is None or v == "")
        null_rate = null_count / total
        if null_rate > self.max_null_rate:
            alerts.append(DataQualityAlert(
                metric_name=self.name,
                check_type="missing",
                level=AlertLevel.WARNING if null_rate < 0.2 else AlertLevel.CRITICAL,
                value=round(null_rate, 4),
                threshold=self.max_null_rate,
                message=f"{self.name} 空值率 {null_rate:.1%}（阈值 {self.max_null_rate:.1%}）",
            ))

        # 行数骤降
        if self._baseline_rows and total < self._baseline_rows * self.min_row_ratio:
            ratio = total / self._baseline_rows
            alerts.append(DataQualityAlert(
                metric_name=self.name,
                check_type="missing",
                level=AlertLevel.CRITICAL,
                value=round(ratio, 4),
                threshold=self.min_row_ratio,
                message=f"{self.name} 行数骤降：{total}/{self._baseline_rows}（{ratio:.1%}）",
            ))

        return alerts


# ─── 综合监控器 ───────────────────────────────────────────────────────────────

class DataQualityMonitor:
    def __init__(self):
        self._alerts: list[DataQualityAlert] = []

    def add_alert(self, alert: DataQualityAlert | None) -> None:
        if alert:
            self._alerts.append(alert)

    def add_alerts(self, alerts: list[DataQualityAlert]) -> None:
        self._alerts.extend(alerts)

    def get_alerts(self, level: AlertLevel | None = None) -> list[DataQualityAlert]:
        if level is None:
            return self._alerts
        return [a for a in self._alerts if a.level == level]

    def summary(self) -> dict[str, Any]:
        return {
            "total": len(self._alerts),
            "critical": len(self.get_alerts(AlertLevel.CRITICAL)),
            "warning": len(self.get_alerts(AlertLevel.WARNING)),
            "ok": len(self.get_alerts(AlertLevel.OK)),
            "latest": [a.message for a in self._alerts[-3:]],
        }


# ─── 质量等级标记：随数据下发 + 禁止静默补齐 ──────────────────────────────────

class QualityGrade(Enum):
    L3 = "L3"   # 完整可信
    L2 = "L2"   # 批次有警告级问题，结论需复核
    L1 = "L1"   # 值可疑（漂移任意级别 / SPC 严重越限），只看趋势不取绝对值
    L0 = "L0"   # 源失效或关键字段缺失，禁止进决策


_GRADE_RANK = {"L3": 3, "L2": 2, "L1": 1, "L0": 0}

MISSING = "‹MISSING›"   # 缺失哨兵：下游一眼看出这里没有数，而不是一个合法的 0


def new_mark() -> dict[str, Any]:
    """质量读数就是一个普通数据字段，不是日志行"""
    return {"grade": "L3", "reasons": []}


def demote(mark: dict[str, Any], grade: QualityGrade, reason: str) -> dict[str, Any]:
    """只降不升：抬级请求改不动等级，但会留在 reasons 里当篡改痕迹"""
    if _GRADE_RANK[grade.value] < _GRADE_RANK[mark["grade"]]:
        mark["grade"] = grade.value
    if reason not in mark["reasons"]:
        mark["reasons"].append(reason)
    return mark


def mark_from_alerts(monitor: DataQualityMonitor) -> dict[str, Any]:
    """出口处把告警汇总折算成批次质量读数（源失效 L0 / 值可疑 L1 / 警告 L2）"""
    mark = new_mark()
    for a in monitor.get_alerts():
        if a.level is AlertLevel.CRITICAL and a.check_type in ("latency", "missing"):
            demote(mark, QualityGrade.L0, f"{a.check_type}:{a.metric_name}")
        elif a.level is AlertLevel.CRITICAL or a.check_type == "distribution_drift":
            demote(mark, QualityGrade.L1, f"{a.check_type}:{a.metric_name}")
        else:
            demote(mark, QualityGrade.L2, f"{a.check_type}:{a.metric_name}")
    return mark


def stamp(records: list[dict[str, Any]], mark: dict[str, Any]) -> list[dict[str, Any]]:
    """标记逐条副本下发：单行后续降级不影响其他行，也不回写批次母本"""
    for r in records:
        r["_dq"] = dict(mark, reasons=list(mark["reasons"]))
    return records


def read_field(record: dict[str, Any], key: str) -> Any:
    """下游取值唯一入口。

    签名里没有 default 参数 —— 想静默补齐就拿不到值，这是 API 层面的门禁。
    缺数据 → 返回 MISSING 并把该条降到 L0（隔离回补，而不是填 0 / 均值 / 上期值）。
    """
    value = record.get(key)
    if value is None or value == "":
        demote(record["_dq"], QualityGrade.L0, f"missing:{key}")
        return MISSING
    return value


class SilentFillError(RuntimeError):
    """用默认值填缺失字段时抛出——异常本身就是门禁，不是可选告警"""


def impute_price(record: dict[str, Any], default: float) -> Any:
    """「顺手兜个底」的常见写法，在这里是错的：0 是一个合法价格，填进去等于造数据。
    一律拒绝并把原因写进该条记录，供回补队列定位到字段。"""
    value = record.get("price")
    if value is None or value == "":
        demote(record["_dq"], QualityGrade.L0, f"silent_fill_refused:price={default}")
        raise SilentFillError(f"price 缺失，禁止用默认值 {default} 补齐；该条已标 L0，走回补队列")
    return value


def split_usable(records: list[dict[str, Any]]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """L0 不进决策：拆成 (可用, 隔离)；隔离堆回补后重发，等级由出口重判"""
    usable, quarantined = [], []
    for r in records:
        (quarantined if r["_dq"]["grade"] == "L0" else usable).append(r)
    return usable, quarantined


# ─── 测试用例 ──────────────────────────────────────────────────────────────────

def test_quality_marker_propagation():
    """fixture（最小样例，输入 → 期望输出）：

    输入  4 行订单，B002 的 price 为 None、B004 为空串；该批次只有 1 条 WARNING 级延迟告警（SP-API 迟到 95 分钟）。
    期望  批次等级 L2（可决策需复核，未失效）；
          读 B002/B004.price → '‹MISSING›'（不是 0），两条各自降为 L0，B001/B003 仍是 L2；
          split_usable → 可用 [B001, B003]、隔离 [B002, B004]，隔离原因随 _dq 下发；
          取值入口无 default 形参，显式补齐助手 impute_price 抛 SilentFillError。
    """
    import inspect

    # 门禁本身：取值入口没有 default 参数，"顺手填个 0" 在这套 API 里写不出来
    assert "default" not in inspect.signature(read_field).parameters

    batch = mark_from_alerts(_fixture_monitor_with_warning())
    assert batch["grade"] == "L2"

    rows = [{"asin": "B001", "price": 29.9},
            {"asin": "B002", "price": None},
            {"asin": "B003", "price": 19.9},
            {"asin": "B004", "price": ""}]          # 空串与 None 同为缺失（与 MissingnessChecker 同一口径）
    stamp(rows, batch)
    assert rows[0]["_dq"]["grade"] == "L2" and rows[0]["_dq"]["reasons"] == ["latency:sp_api_orders"]

    got = read_field(rows[1], "price")
    assert got == MISSING, "缺数据必须返回 MISSING，不得返回 0 / 均值 / 上期值"
    assert rows[1]["_dq"]["grade"] == "L0"
    assert rows[1]["_dq"]["reasons"] == ["latency:sp_api_orders", "missing:price"]
    assert rows[2]["_dq"]["grade"] == "L2", "单条缺失不得连坐同批其他行"
    assert batch["grade"] == "L2", "行级降级不得回写批次母本"
    assert read_field(rows[3], "price") == MISSING and rows[3]["_dq"]["grade"] == "L0"
    assert read_field(rows[2], "price") == 19.9, "有值时原样返回，不做任何加工"

    usable, quarantined = split_usable(rows)
    assert [r["asin"] for r in usable] == ["B001", "B003"]
    assert [r["asin"] for r in quarantined] == ["B002", "B004"]
    assert all(r["_dq"]["grade"] != "L0" for r in usable)

    # 只降不升：下游想把手里的 L0 抬回 L3，抬不动，但这次尝试会被留痕
    demote(rows[1]["_dq"], QualityGrade.L3, "downstream_self_upgrade")
    assert rows[1]["_dq"]["grade"] == "L0", "抬级请求不得改等级"
    assert "downstream_self_upgrade" in rows[1]["_dq"]["reasons"], "抬级尝试必须留痕可审"

    # 补齐的两条路都要被拦：① 取值入口不接受 default；② 显式补齐助手直接抛错
    try:
        read_field(rows[1], "price", default=0)
        raise AssertionError("read_field 不应接受 default 参数")
    except TypeError:
        pass
    try:
        impute_price(rows[1], 0)
        raise AssertionError("补齐助手必须抛 SilentFillError")
    except SilentFillError as exc:
        assert "price" in str(exc) and rows[1]["_dq"]["grade"] == "L0"
        assert any(r.startswith("silent_fill_refused:price") for r in rows[1]["_dq"]["reasons"]), \
            "拒绝补齐要留可定位的原因"
    try:
        impute_price(rows[3], 0)          # 空串同样不许补
        raise AssertionError("空串 price 也必须被拒")
    except SilentFillError:
        assert rows[3]["_dq"]["grade"] == "L0"

    # 三档折算各自咬住（否则 L0/L1 会互相顶掉而无人发现）
    assert mark_from_alerts(_monitor_of("latency", AlertLevel.CRITICAL))["grade"] == "L0"
    assert mark_from_alerts(_monitor_of("missing", AlertLevel.CRITICAL))["grade"] == "L0"
    assert mark_from_alerts(_monitor_of("distribution_drift", AlertLevel.CRITICAL))["grade"] == "L1"
    assert mark_from_alerts(_monitor_of("spc_outlier", AlertLevel.CRITICAL))["grade"] == "L1"
    assert mark_from_alerts(_monitor_of("distribution_drift", AlertLevel.WARNING))["grade"] == "L1"
    assert mark_from_alerts(_monitor_of("latency", AlertLevel.WARNING))["grade"] == "L2"
    assert mark_from_alerts(_monitor_of("missing", AlertLevel.WARNING))["grade"] == "L2"
    assert mark_from_alerts(_monitor_of("spc_outlier", AlertLevel.WARNING))["grade"] == "L2"
    assert mark_from_alerts(DataQualityMonitor())["grade"] == "L3"
    trend_only, blocked = split_usable(stamp([{"asin": "B005"}],
                                             mark_from_alerts(_monitor_of("spc_outlier", AlertLevel.CRITICAL))))
    assert [r["asin"] for r in trend_only] == ["B005"] and blocked == [], "L1 只限当趋势看，不整批隔离"

    print("[✓] fixture 禁静默补齐: read_field 无 default 形参 | "
          f"price 读数={got}（非 0）| B002 _dq={rows[1]['_dq']['grade']}")
    print(f"[✓] fixture 标记随数据下发: 批次={batch['grade']} 可用={[r['asin'] for r in usable]} "
          f"隔离={[r['asin'] for r in quarantined]}")


def _monitor_of(check_type: str, level: AlertLevel, metric: str = "sp_api_orders") -> DataQualityMonitor:
    """fixture 用的最小告警源：固定时间戳，保证 stdout 可逐字节比对"""
    m = DataQualityMonitor()
    m.add_alert(DataQualityAlert(
        metric_name=metric, check_type=check_type, level=level,
        value=95.0, threshold=60.0, message=f"{metric} {check_type} {level.value}",
        timestamp="2026-12-18T00:00:00+00:00",
    ))
    return m


def _fixture_monitor_with_warning() -> DataQualityMonitor:
    """批次侧 fixture 告警：只有一条 WARNING 级延迟（源没失效，批次只到 L2）"""
    return _monitor_of("latency", AlertLevel.WARNING)


def test_data_quality_monitor_alert():
    import random
    random.seed(42)

    monitor = DataQualityMonitor()

    # 1. SPC 控制图测试
    normal_roas = [3.0, 3.2, 3.1, 2.9, 3.3, 3.2, 3.0, 2.8, 3.1, 3.4,
                   3.2, 3.0, 2.9, 3.1, 3.3, 3.2, 3.0, 2.9, 3.1, 3.2]
    spc = SPCControlChart("daily_roas")
    spc.fit(normal_roas)
    assert spc.ucl > spc.mean > spc.lcl

    # 正常值：无告警
    ok_alert = spc.check(3.1)
    assert ok_alert is None
    print(f"[✓] SPC 正常: UCL={spc.ucl:.3f}, LCL={spc.lcl:.3f}")

    # 异常值：触发告警
    anomaly_alert = spc.check(8.5)   # 广告 bug 导致 ROAS 虚高
    assert anomaly_alert is not None
    assert anomaly_alert.level in (AlertLevel.WARNING, AlertLevel.CRITICAL)
    monitor.add_alert(anomaly_alert)
    print(f"[✓] SPC 告警: {anomaly_alert.message}")

    # 2. KL 散度分布漂移测试
    baseline_sales = [random.gauss(100, 15) for _ in range(200)]
    kl_detector = KLDriftDetector("daily_sales", warn_threshold=0.05, critical_threshold=0.2)
    kl_detector.fit_baseline(baseline_sales)

    # 正常分布：无漂移
    normal_current = [random.gauss(100, 15) for _ in range(50)]
    ok_kl = kl_detector.check(normal_current)
    # 只打 message：alert 的 repr 含 timestamp（墙钟），会让 stdout 逐次不同，无法做逐字节复跑比对
    print(f"[✓] KL 正常分布: alert={ok_kl.message if ok_kl else 'None'}")

    # 漂移分布：均值从 100 → 160（异常拉升）
    drifted_current = [random.gauss(160, 15) for _ in range(50)]
    drift_alert = kl_detector.check(drifted_current)
    assert drift_alert is not None
    assert drift_alert.level in (AlertLevel.WARNING, AlertLevel.CRITICAL)
    monitor.add_alert(drift_alert)
    print(f"[✓] KL 漂移检测: {drift_alert.message}")

    # 3. 延迟检测测试
    freshness = DataFreshnessChecker("sp_api_orders",
                                     warn_minutes=60, critical_minutes=180)
    # 从未收到数据
    no_data_alert = freshness.check()
    assert no_data_alert is not None
    assert no_data_alert.level == AlertLevel.WARNING
    monitor.add_alert(no_data_alert)
    print(f"[✓] 延迟检测（无数据）: {no_data_alert.message}")

    # 刚收到数据：无告警
    freshness.record_arrival()
    ok_fresh = freshness.check()
    assert ok_fresh is None
    print("[✓] 延迟检测（刚到达）: OK")

    # 4. 缺失检测测试
    missing_checker = MissingnessChecker("order_price",
                                         max_null_rate=0.05, min_row_ratio=0.5)
    missing_checker.set_baseline_rows(1000)

    # 高空值率
    field_values = [None] * 150 + [29.9] * 850
    missing_alerts = missing_checker.check(list(range(1000)), field_values)
    assert len(missing_alerts) > 0
    monitor.add_alerts(missing_alerts)
    print(f"[✓] 缺失检测: {missing_alerts[0].message}")

    # 行数骤降（1000 → 200）
    field_values_short = [29.9] * 200
    short_alerts = missing_checker.check(list(range(200)), field_values_short)
    # 空值率正常，但行数骤降
    row_drop = [a for a in short_alerts if "骤降" in a.message]
    assert len(row_drop) > 0
    monitor.add_alerts(row_drop)
    print(f"[✓] 行数骤降: {row_drop[0].message}")

    # 5. 质量读数随数据下发（本批含 CRITICAL 缺失 → 整批 L0，不得进决策）
    batch_mark = mark_from_alerts(monitor)
    assert batch_mark["grade"] == "L0"
    payload = stamp([{"asin": "B001", "qty": 12, "price": 29.9},
                     {"asin": "B002", "qty": 7, "price": 19.9}], batch_mark)
    usable, quarantined = split_usable(payload)
    assert len(usable) == 0 and len(quarantined) == 2
    print(f"[✓] 标记随批次下发: grade={batch_mark['grade']} "
          f"reasons={','.join(batch_mark['reasons'])}")
    print(f"[✓] L0 批次不进决策: usable={len(usable)} quarantined={len(quarantined)}")

    # 6. 综合汇总
    summary = monitor.summary()
    assert summary["total"] > 0
    print(f"\n[汇总] 总告警={summary['total']}, "
          f"严重={summary['critical']}, 警告={summary['warning']}")
    for msg in summary["latest"]:
        print(f"  - {msg}")

    # 7. fixture：标记随数据下发 + 禁止静默补齐
    test_quality_marker_propagation()

    print("\n[✓] Data Quality Monitor Alert 测试通过")


if __name__ == "__main__":
    test_data_quality_monitor_alert()
```

复现记录：卡内 ③ 代码原文抽出存 `tmp/scratch/r38-u6/card-code-Data-Quality-Monitor-Alert-U6.py`，`python3 -I -W error` 三跑退出码均 0、stderr 0 字节、stdout 逐字节一致（md5 `2d98ebd469c280fe0c012efbe7acf8e4`；`-I` 已含 `-E`，即同时忽略 `PYTHON*` 环境变量；只用标准库，无文件与网络访问）。原写的 `-X hashseed=1/7/42` 钉不住盐：本机 CPython 3.12.13 不识别 `-X hashseed=`，`-X hash_seed=` 同样只静默落进 `sys._xoptions`，字符串哈希仍每进程随机，故这三跑实际是随机盐下的独立进程。真定盐复核去掉 `-I`、改用 `-S`（跳 site 但保留环境变量）：`PYTHONHASHSEED=1/7/42 python3 -S -W error` 各跑一次，stdout 同为该 md5、与随机盐三跑逐字节一致——口径是输出与哈希盐无关，不是三颗种子一致。本卡 ③ 全程不调内建 `hash()`、不遍历 `set`（`random.seed(42)` 是显式播种，与哈希盐无关），唯一的墙钟来源是 `DataQualityAlert.timestamp`，它只出现在 repr 里，故复跑要求「不打印 alert 对象、只打印 `.message`」。

R38 补强复跑（U-6 · 席位 AGT-046）：首轮纳管时第 3 条 print 打的是 `alert=DataQualityAlert(...)` 整对象 repr，含 `datetime.now()` 的 timestamp，三跑 md5 互不相同（`1ffc30a0` / `b8738185` / `b61e49ab`，仅该行时间戳不同，KL 值 0.0691 三跑稳定），改为只打 `ok_kl.message` 后才收敛——这是取数口径修正，未动算法与阈值。分支咬住实测见 `tmp/scratch/r38-u6/mutants-U6.py`：**19 个变异体全部杀死、0 存活**；覆盖 demote 的升降三向与同级去重、L0 判据（类型集合增删 + CRITICAL 门错用 WARNING）、L1 判据（`or`→`and`、整条失效）、`stamp` 逐条副本退化成共享 dict、`read_field` 缺失判据（漏空串 / 永不判缺失 / 缺失回 0 / 降到 L2 而非 L0）、原因串换名、`impute_price` 放行补齐与空串漏判、`split_usable` 分堆方向、告警遍历置空。首轮曾有 6 个存活体（L0 与 L1 档位互顶无人发现、空串分支未覆盖、补齐原因串换名），补上 L0/L1/L2 分档逐条断言与 B004 空串样例后收敛到 0；断言全为外部期望值比对（显式等级、显式 asin 序列、显式 reasons 列表），无自指测试。`B001`–`B005` 订单与 `_fixture_monitor_with_warning` 是教学 fixture，非论文或生产测量值；95 分钟延迟、L0 停补等场景数字是业务假设。

---

## ④ 技能关联

- **前置（prerequisite）**：[[Skill-Data-Drift-Detection]]（数据漂移检测的理论基础）
- **前置（prerequisite）**：[[Skill-Anomaly-Detection-Foundation-Model]]（更复杂的基于 ML 的异常检测）
- **延伸（extends）**：[[Skill-Amazon-SP-API-Data-Pipeline]]（对 SP-API 采集结果做质量监控）
- **可组合（combinable）**：[[Skill-Advertising-API-Unified-Schema]]（对跨平台广告数据做一致性和漂移监控）
- **可组合（combinable）**：[[Skill-Real-Time-Inventory-Event-Stream]]（对库存事件流做完整性和延迟监控）
- **可组合（combinable）**：[[Skill-Agent-Skill-Runtime-Orchestrator]]（数据质量告警触发 Orchestrator 切换降级 Skill；本卡的 `_dq.grade` 就是它判断切换的依据，告警只发在监控台则它无从降载）
- **对照（contrast）**：[[Skill-Sparse-Matrix-Completion]]：该卡做的是**显式补全并带不确定度**，本卡管的是**不许用默认值冒充原值**。边界=补全必须留下「这是补的」的痕迹并可回溯到缺失位置；一旦补全写成 `fillna(0)`，本卡的 L0 判据就失效
- **可验证（verifiable via）**：[[Skill-ArrivalBench-Pipeline-Replay-Silent-Failure]]：用重放审计检查质量等级是否真的随载荷下发到下游，而不是只停在出口——本卡的机制若在中途被丢掉，只有重放能测出来

---

## ⑤ 商业价值评估

- **ROI 预估**：
  - 场景1：防止 SP-API 数据空洞触发错误补货，每次错误成本约 2 万元，每年 4-6 次 → 节省 **8-12 万元**
  - 场景2：防止广告数据 bug 导致错误扩量，每次损失约 10-20 万元 → 节省 **10-20 万元/年**
  - 场景3：及时发现缺失数据（如某 ASIN 漏采），避免决策盲区，年化减损约 **5 万元**
  - 场景4（R38 补强：质量等级随载荷下发 + 禁止静默补齐）：单次事故避免约 **16 万元**（61 主力 SKU × 断货 7 天 × 日均毛利 380 元，业务假设）。它与场景1 同属一条失效链——场景1 管「空洞有没有告警」，本项管「告警之后不许拿默认值把洞填平」，**故不重复计入总计**；若场景1 的告警闭环已在，本项的单独增量按 1 次/年 × 避免损失估 **8-16 万元**
  - 总计年化 ROI：**约 23-37 万元**（含场景 1-3，不含场景4 与场景1 的重叠部分）
- **实施难度**：⭐⭐☆☆☆（SPC 和 KL 散度算法标准，实现难度低，配置阈值需要业务校准）；补强项的难点不在算法而在**改造面**——所有下游取值点要改走 `read_field` 并放弃 `fillna(0)` 类兜底，属跨模块契约变更，需与消费方逐点对齐（估 3 人日 + 一轮回归）
- **优先级评分**：⭐⭐⭐⭐⭐（「垃圾进 → 垃圾出」，数据质量是所有 Skill 可信度的底线保障）
- **评估依据**：当前所有 Skill 直接信任输入数据，一旦数据管道故障会导致 Agent 做出完全错误的决策；引入数据质量监控后，Skill 系统具备自我保护能力
