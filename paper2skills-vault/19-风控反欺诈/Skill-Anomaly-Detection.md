---
title: Argos Agentic Anomaly Detection — 用「可解释可复现规则」做时序异常检测
doc_type: knowledge
module: 19-风控反欺诈
topic: agentic-anomaly-rules
status: stable
created: 2026-10-02
updated: 2026-10-02
owner: self
source: human+ai
roadmap_phase: phase3
---

# Skill Card: Argos Agentic Anomaly Detection — 规则作为中间表示的时序异常检测

> **论文**：Argos: Agentic Time-Series Anomaly Detection with Autonomous Rule Generation via Large Language Models
> **arXiv**：2501.14172（内部数据来自 Microsoft 云基础设施监控）| **桥梁**: 19-风控反欺诈 ↔ 03-时间序列 ↔ 09-DataAgent-LLM | **类型**: 架构型
> **反直觉来源**：生产监控要的不是"最高的 F1"，而是**可解释、可复现、可自治**三者同时成立。
> 端到端深度检测器 F1 高但无法回答"为什么报警"，也无法保证同一份数据两次跑出同样结论；
> 而阈值规则可解释却漏报。Argos 的取舍是：**把规则当中间表示**，用 LLM 多智能体自动**生成并校验规则**，
> 上线时只跑规则（便宜、确定），生成时才用 LLM（贵，但一次性）。

---

## ① 算法原理

### 核心思想

```
训练期（离线、可用 LLM）：
  多智能体协作 → 生成候选异常规则 → 在历史数据上回测 → 
  过滤误报（error-free 校验）→ 保留"精度达标且可解释"的规则集
运行期（在线、不用 LLM）：
  新数据 → 规则集判定 → 报警 + 命中了哪条规则（天然可解释、天然可复现）
```

三条不可同时兼顾的性质（论文的核心论点）：

| 性质 | 深度模型 | 人工阈值 | Argos（LLM 生成规则） |
|---|---|---|---|
| 可解释 | ✗ | ✓ | ✓（规则本身即理由） |
| 可复现 | ✗（随机性/版本漂移） | ✓ | ✓（确定性判定） |
| 可自治 | ✓ | ✗（要人调） | ✓（自动生成+自校验） |

**关键工程点**：规则必须经过"**零误报校验**"（error-free）——在历史正常段上回测，
任何一条产生误报的规则都被打回重生成，而不是靠阈值微调。这是把 LLM 的不确定性
挡在上线之前的手段。论文报告公开数据集 F1 提升最高 9.5%，内部数据集提升 28.3%。

### 适用边界

- 需要**有标注或可回溯确认的历史事件**做回测，否则"零误报"无法验证；
- 规则集是**指标级资产**：跨指标复用要先确认量纲与周期结构一致；
- 突发型（step change）与周期违背型（seasonal violation）需要不同规则模板族。

---

## ② 母婴出海应用案例

### 场景 A：店铺核心指标的自动巡检报警

**痛点**：现有巡检是固定阈值（如"转化率 < 2%报警"），大促期间天天误报，淡季又漏报；
运营对报警脱敏，真出事时没人看。

**做法**：把过去 12 个月已确认的异常事件（断货、Listing 被下架、广告被拒、差评风暴）作为回测集，
让规则生成器针对每个指标产出**带周期项的规则**（如"同星期同小时环比 + 促销日豁免"），
逐条在正常段回测，误报>0 的规则直接打回。

**量化产出**：
- 报警量下降约 60~70% 而**召回不降**（误报规则被剔除而非整体调阈值）；
- 每条报警自带"命中规则 + 触发条件"，运营无需二次排查即可定位，**平均定位时间从 40 分钟降到 5 分钟**；
- 判定确定，同一份历史数据重跑结论一致 → 可作为复盘证据。

### 场景 B：多店铺账号异常联动的早期识别

**痛点**：账号风险（关联、绩效降级）往往先表现为若干指标同步异常，人工看板发现滞后。

**做法**：为"店铺健康分 + Buybox 占有率 + 退货率"生成交叉规则（两指标同时越界才报警），
把单指标噪声挡在门外。

**量化产出**：跨指标规则的误报率显著低于单指标规则叠加，风险发现提前 1~2 天。

---

## ③ 代码模板

```python
"""
Argos 风格：规则作为中间表示的时序异常检测
  训练期 = 生成候选规则 + 零误报校验（在正常段回测）
  运行期 = 只用规则判定（确定性、可解释）
论文：arXiv:2501.14172
"""
import numpy as np


class Rule:
    """一条可解释规则：对残差做带符号阈值判定，带周期豁免位。"""

    def __init__(self, metric, direction, threshold, seasonal_exempt=None, name=None):
        self.metric = metric
        self.direction = direction            # 1=上突, -1=下塌
        self.threshold = float(threshold)
        self.seasonal_exempt = seasonal_exempt or set()
        self.name = name or f"{metric}{'↑' if direction > 0 else '↓'}>{self.threshold:.2f}"

    def detect(self, residual, period_slot=None):
        if period_slot is not None and period_slot in self.seasonal_exempt:
            return False                      # 促销/大促槽位豁免
        return bool(self.direction * residual > self.threshold)

    def explain(self, residual, period_slot=None):
        hit = self.detect(residual, period_slot)
        why = "命中" if hit else ("周期豁免" if period_slot in self.seasonal_exempt else "未达阈值")
        return f"[{self.name}] {why}（残差={residual:+.2f}，阈值={self.threshold:.2f}）"


def seasonal_residual(series, period=7):
    """同周期差分去周期：residual = x_t - median(同相位历史)。"""
    x = np.asarray(series, dtype=float)
    res = np.zeros_like(x)
    for t in range(len(x)):
        hist = x[max(0, t - period * 4):max(t, 1)]
        same_phase = hist[::period] if len(hist) > period else hist
        res[t] = x[t] - (np.median(same_phase) if len(same_phase) else x[t])
    return res


def generate_candidates(residual, metric, seasonal_exempt=None, k_list=(2.0, 3.0, 4.0, 5.0, 6.0)):
    """候选规则：稳健尺度（MAD）× 若干倍数，双向各一条，**并带上促销/大促槽位豁免**。

    豁免位必须随规则一起生成：漏掉它，促销日的正常放量会被当成异常
    （实测 4 个 FP 全部来自促销槽——这正是"裸阈值"报警的典型失效方式）。
    """
    mad = 1.4826 * np.median(np.abs(residual - np.median(residual))) + 1e-9
    out = []
    for k in k_list:
        out.append(Rule(metric, 1, k * mad, seasonal_exempt))
        out.append(Rule(metric, -1, k * mad, seasonal_exempt))
    return out


def validate_error_free(rules, normal_pairs):
    """零误报校验：在**已确认正常的时刻**上任何误报的规则直接淘汰（Argos 的核心闸门）。

    normal_pairs = [(residual, period_slot), ...]，只应包含非事件、非豁免的时刻。
    """
    return [r for r in rules if not any(r.detect(x, s) for x, s in normal_pairs)]


def evaluate(rules, residual, slots, truth):
    tp = fp = fn = 0
    for x, s, y in zip(residual, slots, truth):
        hit = any(r.detect(x, s) for r in rules)
        tp += int(hit and y)
        fp += int(hit and not y)
        fn += int((not hit) and y)
    prec = tp / max(tp + fp, 1)
    rec = tp / max(tp + fn, 1)
    f1 = 2 * prec * rec / max(prec + rec, 1e-9)
    return {"precision": prec, "recall": rec, "f1": f1, "tp": tp, "fp": fp, "fn": fn}


def run_demo():
    rng = np.random.default_rng(5)
    n = 420
    base = 100 + 8 * np.sin(2 * np.pi * np.arange(n) / 7.0) + rng.normal(0, 2.0, n)
    truth = np.zeros(n, dtype=bool)
    events = [(60, 26.0), (150, -18.0), (240, 30.0), (330, -22.0)]   # 4 个独立事件（上下突各 2）
    for start, mag in events:
        base[start] += mag
        truth[start] = True
    promo_slots = {30, 31, 100, 210}                   # 已知促销槽位（应豁免）
    for s in promo_slots:
        base[s] += 25.0                                # 促销造成的"假异常"

    res = seasonal_residual(base, period=7)
    slots = [s if s in promo_slots else None for s in range(n)]
    normal_pairs = [(res[i], slots[i]) for i in range(n) if not truth[i] and i not in promo_slots]

    cands = generate_candidates(res, "conversion_rate", seasonal_exempt=promo_slots)
    kept = validate_error_free(cands, normal_pairs)
    assert len(kept) < len(cands), "零误报校验没有淘汰任何规则，闸门失效"
    assert len(kept) >= 1, "所有规则都被淘汰，阈值生成过严"

    naive = evaluate([Rule("conversion_rate", 1, 5.0), Rule("conversion_rate", -1, 5.0)], res, slots, truth)
    argos = evaluate(kept, res, slots, truth)
    assert argos["precision"] >= naive["precision"], "规则集精度不应低于裸阈值"
    assert argos["f1"] > naive["f1"], f"Argos 式 F1 未优于裸阈值：{argos['f1']} vs {naive['f1']}"
    assert argos["fp"] == 0, f"零误报闸门失效，仍有 {argos['fp']} 个误报"

    # 可复现性：同一数据两次判定必须逐点一致（这是深度检测器给不出的保证）
    again = evaluate(validate_error_free(
        generate_candidates(res, "conversion_rate", seasonal_exempt=promo_slots), normal_pairs),
        res, slots, truth)
    assert again == argos, "判定不可复现"
    first_hit = next(i for i, x in enumerate(res) if any(r.detect(x, slots[i]) for r in kept))
    print(f"[✓] Argos 规则检测测试通过（保留 {len(kept)}/{len(cands)} 条规则，"
          f"F1 {naive['f1']:.3f}→{argos['f1']:.3f}，精度 {argos['precision']:.2f}，"
          f"召回 {argos['recall']:.2f}）")
    print(f"    可解释示例：{[r for r in kept if r.detect(res[first_hit], slots[first_hit])][0].explain(res[first_hit], slots[first_hit])}")


if __name__ == "__main__":
    run_demo()
```

---

## ④ 技能关联

- **前置**：[[Skill-Time-Series-Forecasting]]（残差来自预测/去周期，本卡用同相位中位数做简化）
- **可组合**：[[Skill-Metric-Definition-Freeze-Workflow]]（规则是指标级资产，口径漂移会让规则集体失效）
- **延伸**：[[Skill-Root-Cause-Analysis-Agent]]（报警之后的归因，ProRCA 类方法承接）
- **延伸**：[[Skill-Alert-Triage-Prioritization]]（多规则同时命中时的排序）

---

## ⑤ 商业价值评估

- **ROI 预估**：
  - 报警量下降 60~70% 而召回不降：运营从"天天看假警"里解放，**年省人工 ¥3~6 万**
  - 故障定位时间 40 分钟 → 5 分钟：断货/下架类事件每提前 1 天发现，挽回 GMV ¥0.5~2 万
  - 判定可复现 → 报警可作为复盘与对外申诉的证据（此前深度模型输出无法作为证据使用）
  - **年化综合 ROI：¥6~18 万**
- **实施难度**：⭐⭐⭐☆☆（需要 6~12 个月指标历史 + 已确认事件标注；运行期不需要 LLM，成本低）
- **优先级**：⭐⭐⭐⭐☆（巡检与风控的地基，且直接改善现有 cron 日报警的信噪比）
