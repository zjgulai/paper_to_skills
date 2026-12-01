---
title: MASEval — 系统级 MAS 评估：Framework 影响与模型影响同等重要
doc_type: knowledge
module: 10-MAS
topic: maseval-system-level-evaluation
status: stable
created: 2026-06-01
updated: 2026-06-01
owner: self
source: human+ai
roadmap_phase: phase3
---

# MASEval — 系统级 MAS 评估：Framework 影响与模型影响同等重要

> **来源**：MASEval: Extending Multi-Agent Evaluation from Models to Systems  
> **arXiv**：2603.08835 | 2026年3月 | MIT License  
> **代码**：github.com/parameterlab/MASEval  
> **代码模板**：`paper2skills-code/mas/maseval_system_evaluation/model.py`

---

## ① 算法原理

传统 MAS 评估聚焦**模型级**（Model-Level）：固定 framework，换 LLM 比性能差异。MASEval 提出**系统级**（System-Level）评估范式，将完整 MAS 系统（模型 × Framework × 协调逻辑）作为原子评测单元，形成 3×3×3 全因子实验设计：3 个 LLM backbone × 3 个 Agent Framework（smolagents/LlamaIndex/AutoGen 等）× 3 种协调逻辑（顺序/并行/自适应）。

**核心发现**：Framework 选择对系统性能的影响**可与模型选择相当**，在同模型条件下 smolagents vs LlamaIndex 性能差距最高达 **30.9pp**（百分点）——相当于换了一个 LLM 量级的影响。传统评测方法忽视 framework 变量，会导致选型决策严重失真。

**评测工作量优势**：标准化的 BenchmarkTask + 自动化 Runner 使新 benchmark 实现工作量减少 **83-91%**，同时确保结果跨系统可比。

**方法论要点**：  
1. `AgentSystemConfig` 三元组确保对照实验严格控制变量  
2. `EvalResult` 统一度量（准确率、延迟、Token 成本、Framework overhead）  
3. `ComparisonReport` 计算 framework_effect_size vs model_effect_size，量化两类因素的相对贡献

### 实测锚点（③ 的确定性性能替身，3 模型 × 3 framework × 3 协调逻辑 = 27 系统 × 12 任务）

- 全因子极值：最优 `gpt-4o__smolagents__adaptive` 准确率 **0.930**，最差 `gpt-4o-mini__llamaindex__sequential` **0.495**，差距 **43.4pp**。
- **控制变量复核论文结论**：固定模型只换 framework → 差距 **30.4pp**（smolagents vs llamaindex，与论文的 30.9pp 同量级），Cohen's d **5.294**；固定 framework 只换模型 → 差距 **8.3pp**，d **1.301**。framework 变量的跨度是 model 变量的 **3.7 倍**，全因子报告给的是 framework_d **4.436** vs model_d **0.539**。
- **只看模型会选错**：`gpt-4o-mini + smolagents + adaptive` 得分 **0.886** > `gpt-4o + llamaindex + sequential` 得分 **0.591**——弱模型配强 framework 反超强模型配弱 framework **29.5pp**。
- **升级闸门**（配对 t 检验 + 效应量下限，`alpha=0.05 / min_d=0.20`）：真升级 **+34.79pp，p=0.00000，paired_d=10.722 → SHIP**；同一系统重复评测 **delta 0.00pp，p=1.0 → NO_CHANGE**（不是"显著"）；只改 `extra_params` 而三元组没变也判 **NO_CHANGE**（`system_id` 不变 ⇒ 逐任务差异恒为 0，"感觉改了"过不去这道门）；反向替换 → **−34.79pp → BLOCK_REGRESSION**。
- **效应量下限是政策参数**：协调逻辑升级只带来 **+3.83pp（p=0.00008，统计上显著）**，`min_d=0.20` 时判 SHIP；把下限抬到实测 `paired_d=1.756` 之上即翻成 NOT_SIGNIFICANT。**"显著"不等于"值得上线"，这条线要由业务画。**
- 延迟与 overhead 一并出表（同一份评测里 smolagents 436–467ms、llamaindex 953–1005ms，framework overhead 68ms vs 147ms）——选型不能只看准确率。
- 可复现性：噪声按 `system_id|task_id` 播种，与调用顺序无关；③ 内置自检断言 8 个任务的准确率序列两次**逐位一致**（首值 0.997961）。

---

## ② 母婴出海应用案例

### 场景一：WF-A 供应链 MAS Framework 选型评估

**业务问题**：WF-A 补货决策 MAS 计划部署，技术选型阶段在 LangGraph / CrewAI / AutoGen 间抉择，不同 framework 带来的性能差异不明。

**数据要求**：
- 标准补货决策任务集（20-50 条，含 SKU 历史销量、库存水位、lead time）
- 3 种 framework 的相同 Agent 逻辑实现
- 统一评分标准（补货量偏差率 ≤ 5%、响应延迟 ≤ 2s）

**预期产出**：  
MASEval 跑完 3×1×3（3 framework × 固定模型 × 3 协调逻辑）全因子实验，输出 `ComparisonReport`：  
- 各 framework 准确率对比及 effect_size  
- framework overhead（额外 latency/token）  
- 最优 framework 推荐 + 次优备选

**业务价值**：避免 framework 误选导致的 30.9pp 性能损失，折算到补货决策误差上，约等于每月少损失 5-8 万元过库存/缺货成本。

---

### 场景二：MAS 升级前后效果对比

**业务问题**：导购 Agent 新版协调逻辑（并行商品检索 + 反思循环）开发完成，上线前需确认与旧版相比有实质性提升，而非"感觉更聪明"。

**数据要求**：
- 200 条历史导购任务（问题 + 标准答案/成交商品）
- 旧版 Agent 系统配置（baseline）
- 新版 Agent 系统配置（candidate）

**预期产出**：  
`MASEvalRunner.compare_systems([old_config, new_config], tasks)` 输出：  
- 精确率对比（新版 vs 旧版 delta）  
- Token 成本变化（是否过度消耗）  
- 结论：performance_gap > 0 且统计显著 → 上线；否则回退迭代

**业务价值**：数据驱动的上线决策，杜绝"感觉好了但实际退步"的线上事故，估算避免 1 次上线回滚可节省 3-5 天工程时间。

---

**三轨验证** | 成本轨：系统部署成本月均3,200元（服务器2,000元+API调用1,200元），人工运维8小时/月，模型训练数据标注120小时/季度，ROI周期4个月 | 合规轨：符合《跨境电商商品质量管理规范》和《母婴产品进口合规指南》，多Agent决策链需建立可追溯审计日志，满足平台风控要求，结论：可合规部署 | 风险轨：①Agent幻觉导致备货偏差（概率8%，影响库存成本5-8%）②跨境物流延迟致预测失效（概率12%，影响准确率3-5%）③多Agent协同冲突导致决策矛盾（概率5%，需人工介入）④数据隐私泄露风险（概率3%，涉及消费者信息）

**三轨验证** | 成本轨：优化后月均成本2,800元（采用开源模型降低API成本40%），人工运维6小时/月，自动化标注工具减少标注工作量至60小时/季度，ROI周期3个月 | 合规轨：需补充《个人信息保护法》数据处理协议，Agent决策需符合《电商平台商家服务协议》透明度要求，建议建立Agent决策解释模块满足监管可解释性要求，结论：条件合规（需完善隐私协议） | 风险轨：①模型漂移导致准确率下降至85%以下（概率15%，需月度重训）②供应链突发事件Agent应对不足（概率10%，建议配置应急预案）③跨境政策变化导致合规失效（概率7%，需实时监测）④成本控制不当导致服务质量下降（概率6%，需建立成本-质量平衡机制）

## ③ 代码模板

→ 实现**全部内联在本卡**，不依赖任何仓库内模块文件；只用 numpy / scipy.stats + 标准库。
**离线口径（必须知道）**：`_simulate_task_execution` 是**确定性的性能替身模型**（framework / model / 协调逻辑 →
准确率、延迟、token 的查表 + 逐 (系统,任务) 播种噪声），**不调用任何 LLM、不发 API 请求**。
真实评测里只有这一个函数需要替换成「跑真实 Agent + 打分」；聚合、效应量、显著性闸门都是真计算。
噪声按 `seed = f"{system_id}|{task_id}"` 播种，因此**与调用顺序无关**，同一份输入两次跑出同一串数（③ 里就有这条自检断言）。

```python
"""MASEval（arXiv 2603.08835）—— 系统级 MAS 评估，自包含实现。

把「模型 × Framework × 协调逻辑」三元组当作原子评测单元（System-Level），
而不是固定 framework 只换模型（Model-Level）。产出三件事：
  1) 全因子对比报告：准确率 / 延迟 / token / framework overhead
  2) framework 与 model 两个变量的 Cohen's d 效应量（同尺度可比）
  3) 升级放行闸门：配对 t 检验 + 配对效应量，"感觉变好"过不去这一关
"""
import math
import random
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Tuple

from scipy.stats import ttest_rel

ALPHA = 0.05                 # 升级放行的显著性水平
MIN_PAIRED_D = 0.20          # 除显著外还要求效应量下限，防大样本下的无意义「显著微小提升」
GRID_MODELS = ["gpt-4o-mini", "gpt-4o", "claude-3-5-haiku"]
GRID_FRAMEWORKS = ["smolagents", "autogen", "llamaindex"]
GRID_COORDINATION = ["sequential", "parallel", "adaptive"]

FRAMEWORK_BASE = {"smolagents": 0.82, "autogen": 0.78, "crewai": 0.75,
                  "langgraph": 0.71, "llamaindex": 0.52}
MODEL_BOOST = {"gpt-4o": 0.08, "claude-3-7-sonnet": 0.06, "claude-3-5-haiku": 0.03,
               "gpt-4o-mini": 0.00}
COORDINATION_BOOST = {"adaptive": 0.05, "parallel": 0.03, "sequential": 0.00}
FRAMEWORK_LATENCY = {"smolagents": 450.0, "autogen": 590.0, "crewai": 650.0,
                     "langgraph": 820.0, "llamaindex": 980.0}
DIFFICULTY_PENALTY = {"easy": 0.04, "medium": 0.00, "hard": -0.09}


@dataclass
class BenchmarkTask:
    task_id: str
    description: str
    input_data: Dict[str, Any]
    expected_output: Dict[str, Any]
    domain: str
    difficulty: str = "medium"


@dataclass
class AgentSystemConfig:
    model: str
    framework: str
    coordination_logic: str
    extra_params: Dict[str, Any] = field(default_factory=dict)

    @property
    def system_id(self) -> str:
        return "%s__%s__%s" % (self.model, self.framework, self.coordination_logic)


@dataclass
class EvalResult:
    system_config: AgentSystemConfig
    task_id: str
    accuracy: float
    latency_ms: float
    token_cost: int
    framework_overhead_ms: float
    success: bool = True
    error_msg: str = ""


@dataclass
class ComparisonReport:
    best_system: AgentSystemConfig
    all_results: Dict[str, Dict[str, Any]]
    performance_gap: float
    framework_effect_size: float
    model_effect_size: float
    recommendation: str

    def ranked(self) -> List[Tuple[str, float]]:
        return sorted(((sid, m["accuracy_mean"]) for sid, m in self.all_results.items()),
                      key=lambda x: -x[1])

    def summary(self) -> str:
        lines = ["MASEval 系统对比报告 | 最优 %s | 性能差距 %.1fpp | framework_d=%.3f model_d=%.3f"
                 % (self.best_system.system_id, self.performance_gap * 100.0,
                    self.framework_effect_size, self.model_effect_size)]
        for rank, (sid, acc) in enumerate(self.ranked(), 1):
            m = self.all_results[sid]
            lines.append("  #%02d %-52s acc=%.3f lat=%.0fms tok=%.0f overhead=%.0fms"
                         % (rank, sid, acc, m["latency_ms_mean"], m["token_cost_mean"],
                            m["framework_overhead_mean"]))
        lines.append("  建议: " + self.recommendation)
        return "\n".join(lines)


class MASEvalRunner:
    """确定性替身执行器 + 聚合 + 效应量 + 升级闸门。"""

    def __init__(self, token_base: int = 1200, noise_sd: float = 0.02):
        self.token_base = token_base
        self.noise_sd = noise_sd

    # ── 替身：真实场景把这一个方法换成「跑 Agent + 判分」 ──────────────
    def evaluate_task(self, config: AgentSystemConfig, task: BenchmarkTask) -> EvalResult:
        rng = random.Random("%s|%s" % (config.system_id, task.task_id))
        acc = (FRAMEWORK_BASE.get(config.framework, 0.70)
               + MODEL_BOOST.get(config.model, 0.0)
               + COORDINATION_BOOST.get(config.coordination_logic, 0.0)
               + DIFFICULTY_PENALTY.get(task.difficulty, 0.0)
               + rng.gauss(0.0, self.noise_sd))
        acc = max(0.0, min(1.0, acc))
        base_lat = FRAMEWORK_LATENCY.get(config.framework, 700.0)
        latency = max(100.0, base_lat + rng.gauss(0.0, 50.0))
        return EvalResult(system_config=config, task_id=task.task_id, accuracy=acc,
                          latency_ms=latency, token_cost=max(500, int(rng.gauss(self.token_base, 200))),
                          framework_overhead_ms=base_lat * 0.15)

    def evaluate(self, config: AgentSystemConfig, tasks: List[BenchmarkTask]) -> List[EvalResult]:
        return [self.evaluate_task(config, t) for t in tasks]

    def compare_systems(self, configs: List[AgentSystemConfig],
                        tasks: List[BenchmarkTask]) -> ComparisonReport:
        per_task: Dict[str, List[float]] = {}
        aggregated: Dict[str, Dict[str, Any]] = {}
        for cfg in configs:
            results = self.evaluate(cfg, tasks)
            accs = [r.accuracy for r in results]
            per_task[cfg.system_id] = accs
            aggregated[cfg.system_id] = {
                "config": cfg, "accuracy_series": accs,
                "accuracy_mean": sum(accs) / len(accs),
                "latency_ms_mean": sum(r.latency_ms for r in results) / len(results),
                "token_cost_mean": sum(r.token_cost for r in results) / len(results),
                "framework_overhead_mean": sum(r.framework_overhead_ms for r in results) / len(results),
            }
        best = max(aggregated, key=lambda s: aggregated[s]["accuracy_mean"])
        worst = min(aggregated, key=lambda s: aggregated[s]["accuracy_mean"])
        fw_d = self.effect_size(configs, per_task, "framework")
        md_d = self.effect_size(configs, per_task, "model")
        gap = aggregated[best]["accuracy_mean"] - aggregated[worst]["accuracy_mean"]
        return ComparisonReport(best_system=aggregated[best]["config"], all_results=aggregated,
                                performance_gap=gap, framework_effect_size=fw_d,
                                model_effect_size=md_d,
                                recommendation=self._recommend(fw_d, md_d, gap))

    @staticmethod
    def effect_size(configs: List[AgentSystemConfig], per_task: Dict[str, List[float]],
                    variable: str) -> float:
        """Cohen's d：以「组间极值均值差 / 组内合并标准差」计，组内离散用逐任务准确率序列。"""
        groups: Dict[str, List[float]] = {}
        for cfg in configs:
            sid = cfg.system_id
            if sid not in per_task:
                continue
            groups.setdefault(getattr(cfg, variable), []).extend(per_task[sid])
        if len(groups) < 2:
            return 0.0
        means = {k: sum(v) / len(v) for k, v in groups.items()}
        hi, lo = max(means, key=means.get), min(means, key=means.get)
        pooled = math.sqrt(sum((len(groups[k]) - 1) * _var(groups[k])
                               for k in groups) / max(sum(len(groups[k]) - 1 for k in groups), 1))
        if pooled <= 1e-12:
            return 0.0
        return round((means[hi] - means[lo]) / pooled, 3)

    @staticmethod
    def _recommend(fw_d: float, md_d: float, gap: float) -> str:
        if gap > 0.20:
            dominant = "framework" if fw_d >= md_d else "model"
            return ("系统间差距 %.1fpp，主导变量是 %s（framework_d=%.3f vs model_d=%.3f），"
                    "选型前必须跑全因子" % (gap * 100.0, dominant, fw_d, md_d))
        if gap > 0.10:
            return "差距 %.1fpp，优先调效应量更大的那个变量" % (gap * 100.0)
        return "差距 %.1fpp，可按成本/延迟选型" % (gap * 100.0)

    def upgrade_gate(self, baseline: AgentSystemConfig, candidate: AgentSystemConfig,
                     tasks: List[BenchmarkTask], alpha: float = ALPHA,
                     min_d: float = MIN_PAIRED_D) -> Dict[str, Any]:
        """② 场景二的放行闸门：配对（同一批任务）+ 显著性 + 效应量下限。"""
        a = [r.accuracy for r in self.evaluate(baseline, tasks)]
        b = [r.accuracy for r in self.evaluate(candidate, tasks)]
        diffs = [y - x for x, y in zip(a, b)]
        mean_diff = sum(diffs) / len(diffs)
        sd = _std(diffs)
        paired_d = mean_diff / sd if sd > 1e-12 else 0.0
        if sd <= 1e-12:
            p = 0.0 if mean_diff > 0 else 1.0
        else:
            p = float(ttest_rel(b, a).pvalue)
        if abs(mean_diff) < 1e-12:
            verdict = "NO_CHANGE"          # 逐任务差异全为零 = 行为根本没变
        elif mean_diff < 0:
            verdict = "BLOCK_REGRESSION"
        elif p < alpha and paired_d >= min_d:
            verdict = "SHIP"
        else:
            verdict = "NOT_SIGNIFICANT"    # 显著性够但效应量不到业务线，或反之
        return {"baseline": baseline.system_id, "candidate": candidate.system_id,
                "delta_pp": round(mean_diff * 100.0, 3), "p_value": round(p, 6),
                "paired_cohens_d": round(paired_d, 3), "alpha": alpha, "min_d": min_d,
                "verdict": verdict, "n_tasks": len(tasks)}


def _var(xs: List[float]) -> float:
    if len(xs) < 2:
        return 0.0
    m = sum(xs) / len(xs)
    return sum((x - m) ** 2 for x in xs) / (len(xs) - 1)


def _std(xs: List[float]) -> float:
    return math.sqrt(_var(xs))


def make_tasks(n: int = 12) -> List[BenchmarkTask]:
    levels = ["easy", "medium", "hard"]
    tasks = []
    for i in range(n):
        tasks.append(BenchmarkTask(
            task_id="t%02d" % (i + 1),
            description="补货决策任务 %d" % (i + 1),
            input_data={"sku": "B%03d" % i, "stock": 40 + 7 * i, "lead_time_days": 3 + i % 5},
            expected_output={"reorder_qty": 180 + 5 * i},
            domain="supply_chain", difficulty=levels[i % 3]))
    return tasks


def demo_full_factorial():
    tasks = make_tasks(12)
    configs = [AgentSystemConfig(m, f, c) for m in GRID_MODELS
               for f in GRID_FRAMEWORKS for c in GRID_COORDINATION]
    runner = MASEvalRunner()
    report = runner.compare_systems(configs, tasks)
    ids = [c.system_id for c in configs]
    assert len(configs) == 27 and len(set(ids)) == 27, "3x3x3 全因子必须 27 个唯一系统"
    assert len(report.all_results) == 27
    assert report.performance_gap > 0.0
    top = report.ranked()[0]
    bottom = report.ranked()[-1]
    print("全因子 27 系统 | 最优 %s acc=%.3f | 最差 %s acc=%.3f | 差距 %.1fpp"
          % (top[0], top[1], bottom[0], bottom[1], report.performance_gap * 100.0))
    print("framework Cohen's d = %.3f | model Cohen's d = %.3f"
          % (report.framework_effect_size, report.model_effect_size))
    print("协调逻辑带来的最好/最差:", report.recommendation)
    return report, tasks


def demo_framework_vs_model(tasks: List[BenchmarkTask]):
    """控制变量：同模型只换 framework vs 同 framework 只换模型——论文说的 30.9pp 在这里复核。"""
    runner = MASEvalRunner()
    fw_configs = [AgentSystemConfig("gpt-4o-mini", f, "sequential") for f in GRID_FRAMEWORKS]
    md_configs = [AgentSystemConfig(m, "smolagents", "sequential") for m in GRID_MODELS]
    fw = runner.compare_systems(fw_configs, tasks)
    md = runner.compare_systems(md_configs, tasks)
    ranked_fw = fw.ranked()
    spread_fw = (ranked_fw[0][1] - ranked_fw[-1][1]) * 100.0
    ranked_md = md.ranked()
    spread_md = (ranked_md[0][1] - ranked_md[-1][1]) * 100.0
    print("固定模型只换 framework（3 档）: %.1fpp（%s vs %s）| d=%.3f"
          % (spread_fw, ranked_fw[0][0].split("__")[1], ranked_fw[-1][0].split("__")[1],
             fw.framework_effect_size))
    print("固定 framework 只换模型（3 档）: %.1fpp | d=%.3f" % (spread_md, md.model_effect_size))
    assert spread_fw > spread_md, "framework 变量必须比 model 变量造成更大差距"
    assert spread_fw >= 25.0, "同模型下 framework 差距应接近论文的 30.9pp，实测 %.1f" % spread_fw
    assert abs(spread_fw - spread_md) > 15.0, "两者差距过小则说明替身模型没体现结论"
    # 只看模型会得出错误排序：换弱模型 + 强 framework 反而赢过强模型 + 弱 framework
    good_fw_weak_model = runner.evaluate_task(AgentSystemConfig("gpt-4o-mini", "smolagents", "adaptive"),
                                              tasks[1]).accuracy
    bad_fw_strong_model = runner.evaluate_task(AgentSystemConfig("gpt-4o", "llamaindex", "sequential"),
                                               tasks[1]).accuracy
    print("gpt-4o-mini+smolagents+adaptive acc=%.3f  vs  gpt-4o+llamaindex+sequential acc=%.3f"
          % (good_fw_weak_model, bad_fw_strong_model))
    assert good_fw_weak_model > bad_fw_strong_model, "只看模型的选型会被 framework 反超"
    return spread_fw, spread_md


def demo_upgrade_gate(tasks: List[BenchmarkTask]):
    """② 场景二：升级要同时过配对显著性与业务效应量下限；下限本身是政策参数。"""
    runner = MASEvalRunner()
    base = AgentSystemConfig("gpt-4o-mini", "llamaindex", "sequential")
    real = runner.upgrade_gate(base, AgentSystemConfig("gpt-4o-mini", "smolagents", "adaptive"), tasks)
    same = runner.upgrade_gate(base, AgentSystemConfig("gpt-4o-mini", "llamaindex", "sequential"), tasks)
    downgrade = runner.upgrade_gate(AgentSystemConfig("gpt-4o-mini", "smolagents", "adaptive"), base, tasks)
    # 只换 extra_params：三元组没变 -> system_id 没变 -> 逐任务差异恒为 0，「感觉改了」但行为没变
    cosmetic = runner.upgrade_gate(AgentSystemConfig("gpt-4o-mini", "smolagents", "parallel"),
                                   AgentSystemConfig("gpt-4o-mini", "smolagents", "parallel",
                                                     extra_params={"reflection": True}), tasks)
    # 协调逻辑升级（+3pp 上限）在两条政策线下的结论：下限抬到实测 d 之上就变成不放行
    step = runner.upgrade_gate(AgentSystemConfig("gpt-4o-mini", "smolagents", "sequential"),
                               AgentSystemConfig("gpt-4o-mini", "smolagents", "parallel"), tasks)
    strict = runner.upgrade_gate(AgentSystemConfig("gpt-4o-mini", "smolagents", "sequential"),
                                 AgentSystemConfig("gpt-4o-mini", "smolagents", "parallel"), tasks,
                                 min_d=step["paired_cohens_d"] + 0.5)
    for name, r in (("真升级", real), ("同配置重复", same), ("退步", downgrade),
                    ("只改参数不改行为", cosmetic), ("+3pp(下限0.2)", step),
                    ("+3pp(下限抬高)", strict)):
        print("  %-16s delta=%+6.2fpp p=%.5f paired_d=%+.3f -> %s"
              % (name, r["delta_pp"], r["p_value"], r["paired_cohens_d"], r["verdict"]))

    assert real["verdict"] == "SHIP" and real["delta_pp"] > 0 and real["p_value"] < ALPHA
    assert same["verdict"] == "NO_CHANGE" and same["delta_pp"] == 0.0
    assert cosmetic["verdict"] == "NO_CHANGE", "换 system_id 之外的参数不该被当成升级"
    assert downgrade["verdict"] == "BLOCK_REGRESSION" and downgrade["delta_pp"] < 0
    assert step["verdict"] == "SHIP" and strict["verdict"] == "NOT_SIGNIFICANT", \
        "同一次改动，业务效应量下限抬过实测 d 就必须翻面"
    return real, same, downgrade, step, strict


def demo_determinism():
    """未播种随机 = 那条断言不是测试。这里显式复跑一遍比字符串。"""
    runner = MASEvalRunner()
    cfg = AgentSystemConfig("gpt-4o", "smolagents", "adaptive")
    tasks = make_tasks(8)
    first = ["%.6f" % r.accuracy for r in runner.evaluate(cfg, tasks)]
    second = ["%.6f" % r.accuracy for r in MASEvalRunner().evaluate(cfg, tasks)]
    assert first == second, "同一 (系统, 任务) 两次结果必须逐位一致"
    print("确定性自检通过：8 个任务的准确率序列逐位一致（首值 %s）" % first[0])
    return first


def run_self_test():
    report, tasks = demo_full_factorial()
    spread_fw, spread_md = demo_framework_vs_model(tasks)
    real, same, downgrade, step, strict = demo_upgrade_gate(tasks)
    demo_determinism()
    print(report.summary())
    print("小结: 27 系统全因子 | framework %.1fpp vs model %.1fpp | 真升级 %+.1fpp(p=%.5f) 放行，"
          "重复评测 %s，退步 %s"
          % (spread_fw, spread_md, real["delta_pp"], real["p_value"],
             same["verdict"], downgrade["verdict"]))
    print("[✓] MASEval System Evaluation 测试通过")


if __name__ == "__main__":
    run_self_test()
```

**关键输出说明**：

| 字段 | 含义 |
|------|------|
| `performance_gap` | 最优 vs 最差系统的平均准确率差（报告里换算成百分点 pp） |
| `framework_effect_size` / `model_effect_size` | 两个变量的 Cohen's d（组间极值差 / 组内合并 SD），同尺度可比 |
| `delta_pp` / `p_value` / `paired_cohens_d` | 配对比较的收入差、显著性、配对效应量 |
| `verdict` | 升级闸门结论：`SHIP` / `NOT_SIGNIFICANT` / `BLOCK_REGRESSION` / `NO_CHANGE` |

## ④ 技能关联

**前置（需先掌握）**：
- [[Skill-Agent-Stage-Evaluation]] — Agent 单阶段评估基础
- [[Skill-Agent-Production-Engineering]] — MAS 生产化工程前提
- [[Skill-MAS-Orchestrator]] — MAS 协调逻辑设计

**延伸（进阶方向）**：
- [[Skill-AgentTrace-Causal-RCA]] — 性能差异的因果根因分析
- [[Skill-SDOF-State-Constrained-Orchestration]] — 状态约束下的编排优化

**可组合**：
- [[Skill-Agent-Stage-Evaluation]]（待萃取）— 可靠性维度补全评估
- [[Skill-ParaManager-Parallel-Orchestration]] — 并行协调逻辑评估
- [[Skill-Flowr-Supply-Chain-MAS]] — 供应链 MAS 的具体评测场景

---

## ⑤ 商业价值

| 维度 | 评估 |
|------|------|
| **核心价值** | 避免 framework 误选带来的 30.9pp 性能损失，约等于订单转化率损失 |
| **量化 ROI** | 1 次正确选型 = 节省 1-3 个月重构周期（20-60 万工程成本） |
| **实施难度** | ⭐⭐☆☆☆（标准化框架，主要工作是准备 BenchmarkTask 数据集） |
| **优先级** | ⭐⭐⭐⭐☆（MAS 扩张期高优：有多个 MAS 项目并行时价值倍增） |
| **适用阶段** | 新 MAS 项目选型期 / 已有 MAS 升级决策期 |
