---
title: Manufacturing Causal Diagnostic Copilot — 制造业因果诊断副驾流水线
doc_type: knowledge
module: 04-供应链
topic: manufacturing-causal-diagnostic-copilot
status: stable
created: 2026-12-05
updated: 2026-12-05
owner: self
source: arxiv:2603.29755
roadmap_phase: phase4
expert_seats:
  - AGT-018
---

# Skill Card: Manufacturing Causal Diagnostic Copilot — 制造业因果诊断副驾流水线

> **论文**：CausalPulse: An Industrial-Grade Neurosymbolic Multi-Agent Copilot for Causal Diagnostics in Smart Manufacturing (2026)
> **arXiv**：2603.29755 | **桥梁**: 04-供应链 ↔ 16-智能体工程 | **画布机制**: `C-026 产品验证 / C-054 阶段验证` | **席位**: `AGT-018`
> **反直觉来源**：传统产线分析把异常检测、因果推断、根因分析当作三个孤立阶段，各自优化却拼不出可解释结论；CausalPulse 的反直觉之处不是用了更新的模型，而是把三段统一进标准化 agentic 协议后，端到端延迟只有 50-60 秒——实时根因诊断的瓶颈从来不是算力，是阶段间的语义断裂。
> **业务桥**：母婴代工厂胎心监测仪产线良率突然下跌，品质工程师跨 MES、传感器、巡检报告三方取证要两天；把「检测-归因-建议」统一成一条可审计流水线后，瓶颈从「找证据」变成「敢不敢信」，这正是为什么评估指标必须包含 self-reflection 与协作质量而非只看检测准确率。

---

## ① 算法原理

### 核心思想

把异常检测、因果发现、因果推理统一进神经符号多 agent 架构，各 agent 通过标准化协议协作并保留人在环卡口。论文在 Robert Bosch 制造工厂真实部署，公开 Future Factories 与私有 Planar Sensor Element 两个数据集上整体成功率 98.0% 与 98.73%；分项成功率规划与工具使用 98.75%、self-reflection 97.3%、协作 99.2%；端到端延迟 50-60 秒每诊断工作流，近线性可扩展 R²=0.97，确认实时就绪。异常检测 agent 本身是多策略 pipeline：按查询与数据模态在跨模态融合模型（时序+图像）、领域测量限值确定性阈值规则、isolation forest 之间选择后端——检测器选型本身是编排决策，不是固定配置。

### 数学直觉

因果诊断的形式化链路：`detect(x) -> graph_discovery(series) -> root_cause(query, graph, evidence)`。关键约束是每一跳都要产出机检 artifact：异常区间、因果边集、根因路径；任何一跳缺失 artifact 就不允许进入下一跳——诊断可信度来自链路完整性而非单点精度。

### 关键假设与迁移

- 98% 成功率是在传感器数据完备、工艺流程标准化的环境测得；跨境 OEM 小厂数据稀疏时应预期显著衰减，部署前先跑数据完备性体检。
- 50-60 秒延迟对离线复盘足够，对在线停机拦截不够——在线场景要把「立即停机」与「完整诊断」解耦成两个 SLA。
- 人在环不是可选项：self-reflection 97.3% 意味着每 40 次诊断约 1 次自检失败，这批必须有人工复核通道。

## ② 母婴出海应用案例

### 场景1：代工厂良率异常根因协同诊断

- **业务问题**：暖奶器代工厂某周不良率从 1.2% 升至 3.8%，厂方归因于「原料批次」，我方质量工程师怀疑是回流焊温度曲线漂移，双方各执一词延误纠正。
- **预期产出**：因果诊断报告包含异常区间定位、候选因果图（温度曲线/物料批次/设备运行时长）、每条因果边的证据链路与置信度，厂我双方在同一 artifact 上对齐争议点。
- **三轨验证**：成本是传感器与工单数据接入；合规上诊断报告须保留完整证据链供质量审计；风险是因果发现把相关当因果，须用领域约束剪枝。

### 场景2：新品导入期检测策略编排评审

- **业务问题**：新品试产阶段没有历史不良数据，纯模型检测器失效，工程师凭经验设阈值漏检率高。
- **预期产出**：检测策略编排方案明确哪些工位用确定性阈值（有测量限值）、哪些用跨模态模型、哪些只能人工巡检，并给出每种选择的预期漏检率与复检成本。
- **三轨验证**：成本是工位级数据盘点；合规上安全关键工位不得使用无 baseline 的纯模型检测；风险是试产数据迁移到量产分布漂移。

## ③ 代码模板

```python
from dataclasses import dataclass, field

@dataclass(frozen=True)
class DiagnosticArtifact:
    stage: str
    payload: dict

@dataclass
class DiagnosticChain:
    artifacts: list = field(default_factory=list)
    def require(self, stage: str) -> dict:
        for a in self.artifacts:
            if a.stage == stage:
                return a.payload
        raise RuntimeError(f"missing artifact: {stage}")

def detect_anomaly(series: list[float], limit: float) -> DiagnosticArtifact:
    spans = [(i, v) for i, v in enumerate(series) if v > limit]
    return DiagnosticArtifact("anomaly", {"spans": spans, "count": len(spans)})

def discover_causes(chain: DiagnosticChain, candidates: dict) -> DiagnosticArtifact:
    spans = chain.require("anomaly")["spans"]
    edges = []
    for cause, signal in candidates.items():
        overlap = sum(1 for i, v in spans if signal[i] > 0)
        edges.append((cause, round(overlap / max(len(spans), 1), 2)))
    return DiagnosticArtifact("causal_edges", {"edges": sorted(edges, key=lambda e: -e[1])})

def root_cause(chain: DiagnosticChain) -> tuple[str, float]:
    edges = chain.require("causal_edges")["edges"]
    if not edges or edges[0][1] == 0:
        return ("undetermined-needs-human-review", 0.0)
    return edges[0]

temps = [220.0]*10 + [231.5, 233.1, 232.4] + [221.0]*7
chain = DiagnosticChain()
chain.artifacts.append(detect_anomaly(temps, 228.0))
candidates = {
    "reflow-temp-drift": [0]*10 + [1, 1, 1] + [0]*7,
    "material-batch":      [0]*15 + [1]*5,
    "equipment-runtime":   [1]*20,
}
chain.artifacts.append(discover_causes(chain, candidates))
cause, conf = root_cause(chain)
print(f"anomaly count: {chain.require('anomaly')['count']}")
for c, s in chain.require("causal_edges")["edges"]:
    print(f"  candidate {c}: evidence overlap {s}")
print(f"root cause: {cause} (overlap {conf})")
assert cause == "reflow-temp-drift" and conf == 1.0
print("note: 没有 artifact 链就没有可审计诊断，置信度归零时必须转人工")
print("[✓] 制造业因果诊断副驾流水线测试通过")
```

## ④ 技能关联

- **前置/可组合**：[Skill-DMAIC-Plan-Judge-Industrial-Anomaly-Detection](Skill-DMAIC-Plan-Judge-Industrial-Anomaly-Detection.md)：检测策略生成与免执行排序，是本卡检测层的策略上游。
- **前置/可组合**：[Skill-Agent-Error-Recovery-Checkpoint-Harness](../16-智能体工程/Skill-Agent-Error-Recovery-Checkpoint-Harness.md)：诊断流水线 agent 的错误恢复与检查点设计。
- **延伸技能**：与需求预测、库存生命周期卡组成「制造质量→供应计划」影响链。

## ⑤ 商业价值评估

- **ROI 预估（业务假设，非生产事实）**：质量异常归因周期从以天计压缩到以分钟计，核心收益是纠正措施提前介入减少的不良品批次与停线时长；更大价值是厂我双方在同一证据链上对齐，压缩争议消耗的工程师工时。
- **实施难度**：⭐⭐⭐⭐☆；主要成本在传感器/工单/巡检数据三源接入与因果图领域约束整理。
- **优先级**：⭐⭐⭐⭐⭐；生产质量是供应链不可逆损失的高频源头。
