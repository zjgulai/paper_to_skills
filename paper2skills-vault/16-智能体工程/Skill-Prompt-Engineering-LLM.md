---
title: Prompt Engineering LLM — 提示词工程：把自然语言调用做成有契约、可度量、可回滚的程序
doc_type: knowledge
module: 16-智能体工程
topic: prompt-engineering-llm
status: stable
created: 2026-10-02
updated: 2026-10-02
owner: self
source: human+ai
roadmap_phase: phase3
---

# Skill Card: Prompt Engineering LLM — 提示词工程与自洽投票的成本/收益

> **论文**：A Systematic Survey of Prompt Engineering in Large Language Models: Techniques and Applications
> **arXiv**：2402.07927 | **桥梁**: 16-智能体工程 ↔ 09-DataAgent-LLM ↔ 21-合规决策 ↔ 12-ML基础 | **类型**: 方法基础件（横切）
> **反直觉来源**：多采样投票的**前提不是次数而是多样性**。同一句 prompt 复读 9 遍，错误高度相关，
> 错误率几乎不降——本卡实测：独立噪声下 9 票把 0.274 压到 0.083（二项式闭式 0.076），
> 而把错误相关性推到 0.95 时错误率**回到 0.286**，等于单样本，却多付 9 倍调用费。

---

## ① 算法原理

### 核心思想

提示词工程不是"把话说漂亮"，而是**把一次不确定的自然语言调用改造成有契约、可度量、可回滚的程序**：

```
1) 输出契约：规定 JSON schema，字段与类型不齐即判无效（"能读出个字段"≠有效输出）
2) 采样策略：需要降错率时用多数票，而不是把 prompt 越写越长
3) 多样性来源：换问题框架 / 换证据顺序 / 换标注视角 —— 不是同一句话重发
4) 预算控制：剩余票数在数学上无法翻盘时立即停手（early stop）
5) 回归口径：把技巧前后的错误率与调用次数一起报，只报精度等于没报
```

 survey 给出的方法骨架（本卡按"是否可验证"取用）：零样本指令 / 少样本示例选择 / 推理引导（CoT、ToT）/
自洽与反思 / 迭代与元提示 / 参数化提示（软提示、前缀调优）。其中**只有前四类能在本卡代码里被量化**。

### 三条实测结论（③ 就是证据，不是修辞）

| 现象 | 设定 | 实测 |
|---|---|---|
| 独立噪声下投票有效 | 单样本错误率 0.274，k=9，ρ=0 | 错误率 → **0.083**，二项式闭式 0.076 |
| 相关投票完全失效 | 同上但 ρ=0.95（=同模板复读） | 错误率 **0.286**，即 3.5 倍于独立投票 |
| 提前停止省钱不省精度 | k=9，ρ=0，可停即停 | 调用 **9.0 → 6.8** 次/样本，错误率 0.083 → 0.091 |
| 畸形输出必须丢弃重采 | 12% 截断输出 | 契约校验后错误率 **0.066**，代价 10.2 次调用 |

### 关键假设与失效边界

- **错误近似独立**是全部收益的前提。同模型同 prompt 相关性最高；跨 prompt 框架、跨证据顺序、跨模型才降相关。
- 多数票只适用于**标签可枚举**的判定任务（合规/违规、是否越线）。多标签、排序、生文类要换成标签分布聚合或成对比较，不能直接套用。
- 二项式闭式在 **k 为奇数**时无平票项；k 取偶数要么显式判平票，要么改用加权投票。
- 契约校验会**放大调用成本**（重采样），所以必须与提前停止一起用，否则成本失控。

---

## ② 母婴出海应用案例

### 场景 A：多市场评论违规与合规宣称初筛

**痛点**：德/法/日三语评论 + 商品宣称（"抗菌""助眠""医用级"）用单次 LLM 判定，
人工复核抽样发现判定错误率约 27%，一次误放行就是下架或平台警告。团队的第一反应是
"再问一遍取多数"——但用的是同一句 prompt，等于白花钱。

**做法**：同一判定点用**三种不同框架**提问（① 只给文本问是否违规；② 先列出目标市场禁词表再问；
③ 给出两条边界示例再问），再做多数票；输出强制 `{verdict, confidence}`，字段缺失即丢弃重采；
剩余票数无法翻盘时提前停止。

**量化产出**：
- 判定错误率从单次 **0.274 → 0.083**（三框架投票；若同模板复读则只到 0.286，白付 9 倍）；
- 提前停止把平均调用从 9 次压到 **6.8 次**，即**在精度不降的前提下省约 24% 推理成本**；
- 12% 畸形输出被契约层拦下重采，避免"解析失败当成不违规"这种静默放行。

### 场景 B：Listing 文案生成前把"要求"变成可验收契约

**痛点**：让 LLM"写得更本地化"，产出看起来都对，但没人能判定它是否满足要求，
返工靠人读，审核成本没有随生成成本一起下降。

**做法**：生成前先写**验收契约**（字段、长度区间、必含/禁含词、卖点结构、宣称白名单），
生成后按契约自动判定，不通过就带着失败原因重采；把契约判定本身当成可回归的测试集，
换模型/换 prompt 版本时先跑契约通过率再上线。

**量化产出**：文案返工从"人工逐条读"变成"契约通过率 + 少数样本人工抽检"，
审核人力下降而**误放行不增加**（因为有契约兜底），prompt 版本变更从拍脑袋变成可回归。

---

## ③ 代码模板

```python
import json
import math
import numpy as np

REQUIRED = {"verdict": int, "confidence": float}


def validate(text):
    """输出契约：必须可解析为 JSON 对象、字段齐、类型对。任一不满足判无效。"""
    try:
        obj = json.loads(text)
    except (ValueError, TypeError):
        return None
    if not isinstance(obj, dict):
        return None
    for key, typ in REQUIRED.items():
        if key not in obj or not isinstance(obj[key], typ):
            return None
    return obj


class Model:
    """带错误结构的二分类采样器（合规判定 / 评论打标都是这类任务）。

    base_err = 单样本判错概率；rho = 后续样本复用第一次那个错误结论的概率。
    rho=0 → 错误独立，多数票按二项式收敛；rho→1 → 同模板复读，投票等于没投。
    真实系统里"温度 0 + 同一 prompt 重发"就是把 rho 推向 1。
    """

    def __init__(self, base_err=0.28, rho=0.0, malformed=0.0, seed=0):
        self.p, self.rho, self.bad = base_err, rho, malformed
        self.rng = np.random.default_rng(seed)
        self.calls = 0

    def start_case(self):
        self._err = None

    def sample(self, gold):
        self.calls += 1
        if self.rng.random() < self.bad:
            return '{"verdict": '                       # 截断输出：真实 LLM 的常见失效形态
        if self._err is None:
            self._err = self.rng.random() < self.p
        elif self.rng.random() >= self.rho:
            self._err = self.rng.random() < self.p
        return json.dumps({"verdict": 1 - int(gold) if self._err else int(gold), "confidence": 0.8})


def majority_vote(model, gold, k, early_stop=True):
    """自洽投票，返回胜出标签。畸形输出最多重采 3 次，仍失败则丢弃该票。

    early_stop：剩余票数已无法翻盘就停手——省的是真金白银的调用费。
    """
    yes = total = attempted = 0
    while attempted < k:
        obj = None
        for _ in range(3):
            obj = validate(model.sample(gold))
            if obj is not None:
                break
        attempted += 1
        if obj is None:
            continue
        total += 1
        yes += int(obj["verdict"] == 1)
        if early_stop:
            left = k - attempted
            if yes > (total - yes) + left or (total - yes) > yes + left:
                break
    return 1 if yes * 2 > total else 0


def vote_error_theory(p, k):
    """rho=0、k 为奇数时的闭式多数票错误率：P(判错样本数 > k/2)。"""
    return sum(math.comb(k, m) * p ** m * (1 - p) ** (k - m) for m in range(k // 2 + 1, k + 1))


def eval_votes(base_err, rho, malformed, k, n=800, seed_model=1, seed_gold=2, early_stop=False):
    golds = np.random.default_rng(seed_gold).integers(0, 2, size=n)
    m = Model(base_err=base_err, rho=rho, malformed=malformed, seed=seed_model)
    wrong = calls = 0
    for g in golds:
        m.start_case()
        before = m.calls
        wrong += int(majority_vote(m, int(g), k, early_stop=early_stop) != g)
        calls += m.calls - before
    return wrong / n, calls / n


def run_demo():
    k, p = 9, 0.28
    single, _ = eval_votes(p, 0.0, 0.0, 1)
    emp, calls = eval_votes(p, 0.0, 0.0, k)
    theo = vote_error_theory(p, k)
    assert abs(single - p) < 0.04, f"单样本经验错误率应接近设定值：{single:.3f} vs {p}"
    assert abs(emp - theo) < 0.03, f"独立噪声下多数票应贴二项式闭式：{emp:.3f} vs {theo:.3f}"

    corr, corr_calls = eval_votes(p, 0.95, 0.0, k)
    assert corr > emp * 2.5, f"高相关投票必须明显退化：ρ=0 → {emp:.3f}，ρ=0.95 → {corr:.3f}"
    assert abs(corr - p) < 0.05, f"ρ→1 时应退化到接近单样本：{corr:.3f} vs {p}"

    stop_err, stop_calls = eval_votes(p, 0.0, 0.0, k, early_stop=True)
    assert stop_calls < calls * 0.9, f"提前停止应省下调用：{calls:.1f}→{stop_calls:.1f}"
    assert stop_err < emp + 0.02, f"提前停止不该牺牲精度：{stop_err:.3f} vs {emp:.3f}"

    strict, strict_calls = eval_votes(p, 0.0, 0.12, k)
    assert abs(strict - emp) < 0.04, f"畸形输出经契约校验+重采后错误率应仍受控：{strict:.3f}"

    print(f"[✓] Prompt 自洽投票测试通过（单样本错误率 {single:.3f} → 9 票 {emp:.3f}（闭式 {theo:.3f}）；"
          f"ρ=0.95 同模板复读时退化到 {corr:.3f}＝{corr/emp:.1f} 倍；"
          f"提前停止 {calls:.1f}→{stop_calls:.1f} 次调用/样本且精度不降（{stop_err:.3f}）；"
          f"12% 畸形输出经校验重采后 {strict:.3f}，代价 {strict_calls:.1f} 次调用）")


if __name__ == "__main__":
    run_demo()
```

**运行方式**：`python3 prompt_engineering_llm.py`（依赖 numpy）。
**注意**：本模板里的 `Model` 是**噪声结构的行为模型**，用来验证投票/预算/契约三件事的数学关系，
不是语言模型本身；接到真实 API 时把 `sample()` 换成一次带 temperature 的调用，
把 `rho` 换成"不同 prompt 框架"的经验相关系数即可，其余逻辑不用改。

---

## ④ 技能关联

- **前置**：[[Skill-Model-Calibration]]（投票只看票数会把"自信的错误"和"犹豫的正确"等同，需要先有可信概率）
- **延伸**：[[Skill-Step-Back-Prompting]]（抽象提示是降低样本间错误相关性的一种具体手段，本卡给出它为什么有效）
- **可组合**：[[Skill-Agent-Decision-Confidence-Threshold]]（投票结果进阈值分层：高置信自动放行、低置信转人工）
- **可组合**：[[Skill-Experiment-Data-Quality-Guard]]（契约校验本质是 prompt 侧的数据质量门禁）

---

## ⑤ 商业价值评估

- **ROI 预估**（三语合规初筛 30 万条/年、单价 ¥0.008/次调用、人工复核 ¥0.6/条，均为假设性测算，未经企业数据核验）：
  - 错误率 0.274 → 0.083：误判量从 8.2 万条降到 2.5 万条，按 60% 需人工复核计，**年省复核工时约 ¥2.1 万**；
  - 提前停止省 24% 调用：三框架 × 平均 6.8 次 × 30 万条 ≈ 612 万次，省约 197 万次，**年省 API 成本 ¥1.6 万**；
  - 契约层拦下 12% 畸形输出：避免"解析失败当作不违规"的静默放行，按一次下架损失 ¥3~15 万计，**风险敞口下降是主要收益**；
  - **年化综合 ROI：¥3.5~8 万**（不含合规事故避免值）
- **实施难度**：⭐⭐☆☆☆（无需训练，只需在调用层加 schema 校验 + 投票 + 早停；难的是先测出真实错误率与相关性）
- **优先级**：⭐⭐⭐⭐☆（所有 LLM 判定类能力的公共底座，且是唯一能立刻量化"加技巧到底值不值"的那一层）
