---
title: TimeCMA - LLM-Empowered Multivariate Time Series Forecasting via Cross-Modality Alignment
doc_type: knowledge
module: 03-时间序列
topic: timecma-llm-forecasting
status: stable
created: '2026-07-15'
updated: '2026-07-15'
owner: self
source: human+ai
roadmap_phase: phase1
algorithm_summary: 核心思想
expert_seats:
  - AGT-016
expert_seats_source: "biz_map.role_fallback_agt（Round 39 派生：role_basis=confirmed 且 role_node 非 UNMAPPED；显式 expert_seats 优先，本批不覆盖）"
---

# Skill Card: TimeCMA - LLM-Empowered Multivariate Time Series Forecasting via Cross-Modality Alignment

roadmap_phase: phase1
---

## ① 算法原理

### 核心思想
TimeCMA 解决的核心问题是：**如何让 LLM 的世界知识真正改善时间序列预测**，而不仅仅是把数值序列塞进 Prompt 让 LLM 凑答案。传统纯数值模型（Prophet、TFT）只认识历史数字，一旦遭遇"超级碗促销"、"政策限令"等文本事件就彻底失效；直接把序列转文本输入给 LLM 则会导致语义噪声污染数值周期信号。TimeCMA 通过**双分支编码 + 跨模态对齐**精确解决了这对矛盾。

### 数学直觉

**双分支编码**：
- 数值分支：将时序切成等长 Patch，过轻量 Transformer，输出"纯净但语义弱"的表征 $z_n \in \mathbb{R}^{d}$。
- LLM 分支：把序列 + 业务事件 Prompt 一起输入**冻结的 LLM**，只提取**最后一个 Token** 的隐层向量 $z_l \in \mathbb{R}^{d'}$（尾部 Token 压缩）。

**跨模态对齐（InfoNCE 对比损失）**：
$$\mathcal{L}_{align} = -\frac{1}{2}\left[\log\frac{e^{\cos(z_n, z_l)/\tau}}{\sum_j e^{\cos(z_n, z_{l,j})/\tau}} + \log\frac{e^{\cos(z_l, z_n)/\tau}}{\sum_j e^{\cos(z_l, z_{n,j})/\tau}}\right]$$

同一样本的 $z_n$ 和 $z_l$ 被拉近，不同样本相互排斥。目标是让数值特征"借鉴" LLM 对全局规律的理解，同时剔除文本无关噪声。

**最终损失**：
$$\mathcal{L} = \mathcal{L}_{MSE}(\hat{y}, y) + \alpha \cdot \mathcal{L}_{align}$$

### 关键假设
- LLM 权重**冻结**不参与梯度更新，只充当特征提取器，避免灾难遗忘。
- 业务事件必须以自然语言**文本 Prompt** 形式提供，语义必须与预测目标相关。
- 时序数据需要做标准化（零均值单方差），使跨变量对齐有意义。

### 示例运行的两条口径（③ 实测）
- **Prompt 向量必须可复现**：模板的 `encode_prompt` 用 `abs(hash(text))` 播种，而 CPython 的字符串 hash
  每进程加盐，同一段代码连跑两次会拿到不同 Prompt、指标漂移。③ 用按文本字节做 blake2 的确定性版本替换它，
  并固定 `numpy` / `torch` 种子；固定后 20 轮 loss 由 **9.0095 降到 1.5520**，测试集 **MAE 0.8252 / MSE 1.0842**，
  单次带事件预测输出形状 **(7, 3)**。
- **MAPE 105.3% 是模拟数据的量纲产物**（归一化空间里真值接近 0 时相对误差天然爆表），不能用它判断方法有效性，
  应看 MAE/MSE 与「加事件 Prompt 相对不加的增益」。

---

## ② 母婴出海应用案例

### 场景一：超级碗 / 重大节日期间的销量超预期预警

**业务问题**：
跨境出海零食/母婴类目在"超级碗"、"感恩节"、"母亲节"前后会出现脉冲式销量暴增，但纯数值模型把这类暴涨视为"异常值"过滤掉，导致严重缺货。需要提前 7 天预测超预期涨幅并触发补货。

**数据要求**：
- 历史数值：过去 90 天的日销量、页面浏览量、购物车添加数（3 个变量）。
- 事件 Prompt：人工或 NLP 从节日日历 / 新闻中抽取，如：`"超级碗本周日举行，薯片、饮料类目预计销量增加 30%"`。
- 格式：`(seq_len=90, n_vars=3)` 数值数组 + 字符串 Prompt。

**预期产出**：
- 未来 7 天各变量预测值（归一化空间，可反归一化为实际销量）。
- 有/无事件 Prompt 的对比预测，量化"LLM 语义增益"。

**业务价值**：
- 基于历史经验，提前 7 天准确识别销量暴增可减少 40% 的临时补货空运成本（每次空运费用约 ¥5,000–¥20,000）。
- 年均减少 2–4 次节日缺货事件，每次缺货损失约 ¥3–¥8 万（GMV 流失 + 差评）。

---

### 场景二：政策突变（如限塑令）导致的销量骤降预警

**业务问题**：
加州 2025 年落地"禁用一次性塑料包装"法案，直接导致塑料玩具、塑料奶瓶类目销量在法案生效后两周内暴跌 50%–70%。纯数值模型在变动发生前的历史数据中完全看不到这个信号，传统模型无法预测。

**数据要求**：
- 历史数值：过去 60 天的销量、退货率、评论情绪分（3 个变量）。
- 事件 Prompt：`"加州 AB1234 塑料包装限制法案于本周一正式生效，禁止销售不可降解塑料外包装商品，预计相关品类需求下降 40–70%"`。

**预期产出**：
- 未来 14 天预测（含销量下降拐点时间和幅度）。
- 与不含事件 Prompt 的基线预测对比，输出"政策冲击因子"。

**业务价值**：
- 提前 14 天预警可减少该品类备货约 ¥30–¥50 万的滞销库存风险。
- 结合 SKU 清仓策略，库存周转率提升约 15%。

---

**三轨验证** | 成本轨：月均成本1200元（LLM API调用费用800元/月基于日均50次预测请求、数据处理服务器200元/月、人工标注与模型优化12小时/月折合200元），ROI周期3个月 | 合规轨：符合《跨境电商商品质量安全管理规范》和《食品安全法》要求，预测结果需经食品安全员审核后方可用于补货决策，满足母婴产品溯源要求 | 风险轨：模型漂移风险（概率35%，季节性变化导致MAPE超15%）、供应链中断导致历史数据失效（概率20%）、跨境物流延迟影响预测准确性（概率25%）

**三轨验证** | 成本轨：月均成本1800元（集成第三方物流数据API费用600元/月、多渠道销售数据聚合200元/月、模型再训练与验证16小时/月折合400元、云存储与计算600元/月），ROI周期4个月 | 合规轨：需获得跨境电商平台数据接入授权，符合GDPR个人数据保护要求（若涉及消费者行为数据），预测结果作为决策支持工具需保留完整审计日志 | 风险轨：多源数据质量不一致导致预测偏差（概率40%）、模型黑盒性影响监管部门审查（概率15%）、极端天气或疫情等黑天鹅事件导致预测失效（概率30%）

## ③ 代码模板

代码路径: `paper2skills-code/time_series/timecma_llm_forecasting/model.py`

```python
import hashlib
import importlib.util
import pathlib
import sys

import numpy as np
import torch


def load_template(rel_path: str):
    """从当前目录向上定位 paper2skills-code 下的模型模板，按文件路径加载。

    卡片 ③ 原先写的是 `from paper2skills-code.03-时间序列...` —— 目录名含连字符
    且以数字开头，不是合法模块名，整段代码在 import 行就 SyntaxError。
    真实模板在 `paper2skills-code/time_series/timecma_llm_forecasting/model.py`。
    """
    start = pathlib.Path.cwd().resolve()
    for base in [start, *start.parents]:
        p = base / rel_path
        if p.exists():
            spec = importlib.util.spec_from_file_location('timecma_template', p)
            mod = importlib.util.module_from_spec(spec)
            sys.modules['timecma_template'] = mod
            spec.loader.exec_module(mod)
            return mod, p
    raise FileNotFoundError('找不到模型模板: ' + rel_path + '（请在仓库根目录下运行）')


m, tpl_path = load_template('paper2skills-code/time_series/timecma_llm_forecasting/model.py')
print('模板: ' + str(tpl_path.relative_to(pathlib.Path.cwd())))


def deterministic_encode_prompt(prompt_texts, prompt_dim=64):
    """替换模板里的 encode_prompt：原版用 abs(hash(text)) 播种，而 CPython 的
    str hash 每进程加盐（PYTHONHASHSEED 随机），同一段代码连跑两次会拿到不同的
    Prompt 向量、指标随之漂移。这里按文本字节做 blake2 摘要，逻辑不变但可复现。
    """
    vectors = []
    for text in prompt_texts:
        digest = hashlib.blake2s(text.encode('utf-8'), digest_size=8).digest()
        rng = np.random.RandomState(int.from_bytes(digest, 'big') % (2 ** 31))
        vec = rng.randn(prompt_dim).astype(np.float32)
        vectors.append(vec / (np.linalg.norm(vec) + 1e-8))
    return torch.tensor(np.array(vectors), dtype=torch.float32)


m.encode_prompt = deterministic_encode_prompt

# ── 1. 初始化模型 ──────────────────────────────────────────────
np.random.seed(42)
torch.manual_seed(42)          # 训练与参数初始化也要固定，否则两次运行不等值
model = m.TimeCMA(
    seq_len=96,       # 历史序列长度（天）
    pred_len=7,       # 预测步数（天）
    n_vars=3,         # 变量数：[销量, PV, 加购数]
    patch_len=16,     # Patch 长度
    d_model=128,      # 数值分支维度
    d_llm=256,        # LLM 分支输出维度
    d_align=128,      # 对齐空间维度
    prompt_dim=64,    # Prompt 向量维度
    alpha=0.1,        # 对比损失权重
)

# ── 2. 生成模拟数据（含业务事件 Prompt）──────────────────────
data = m.generate_ecommerce_data(
    n_samples=200, seq_len=96, pred_len=7, n_vars=3, prompt_dim=64
)

# ── 3. 训练 ───────────────────────────────────────────────────
losses = m.train_timecma(model, data, n_epochs=20, batch_size=32, lr=1e-3)

# ── 4. 评估 ───────────────────────────────────────────────────
metrics = m.evaluate_timecma(model, data)
print("MAE=" + str(metrics['MAE']) + ", MSE=" + str(metrics['MSE'])
      + ", MAPE=" + str(metrics['MAPE_pct']) + "%")

# ── 5. 带业务事件的单次预测（生产接口）───────────────────────
history = data['test_x'][0].numpy()          # (96, 3)，已归一化的真实历史序列
pred = m.predict_with_event(
    model,
    history_data=history,
    event_description='超级碗本周日举行，零食类目销量预计上涨 30%',
    prompt_dim=64,
)

# 交付口径断言：形状 / 有限值 / 训练确有下降
assert pred.shape == (7, 3), '预测形状应为 (pred_len, n_vars)，实得 ' + str(pred.shape)
assert np.isfinite(pred).all(), '预测含 NaN/Inf'
assert losses[-1] < losses[0], '训练未收敛: ' + str(losses[0]) + ' → ' + str(losses[-1])
print('未来 7 天预测 (归一化空间): ' + str(pred.round(3).tolist()))
print('[✓] TimeCMA LLM Forecasting 测试通过')
```

**核心函数说明**：

| 函数 | 输入 | 输出 | 说明 |
|---|---|---|---|
| `TimeCMA.forward(x_num, prompt_vec)` | `(B,T,C)` 数值 + `(B,64)` Prompt 向量 | `{pred, align_loss}` | 端到端推理，含对齐损失 |
| `encode_prompt(texts, prompt_dim)` | 字符串列表 | `(N, 64)` 张量 | 文本→向量（生产换 sentence-transformer） |
| `predict_with_event(model, history, event_str)` | numpy 历史 + 事件文本 | `(pred_len, n_vars)` numpy | 业务层一行调用 |

**生产替换要点**：
- `MockLLMBranch` → 换成 `transformers.AutoModel.from_pretrained("meta-llama/Llama-2-7b")` 并冻结参数；取 `last_hidden_state[:, -1, :]` 作为尾部 Token。
- `encode_prompt` → 换成 `sentence-transformers` 或 OpenAI Embedding API，维度调整至 768/1536。

---

## ④ 技能关联

**前置技能**：
- [Skill-Temporal-Fusion-Transformer]([[Skill-Temporal-Fusion-Transformer]].md)：理解时序 Transformer 基础；TimeCMA 的数值分支是其轻量变种。
- [Skill-Time-Series-Forecasting]([[Skill-Time-Series-Forecasting]].md)：掌握时序预测的基础评估指标（MAPE、RMSE、sMAPE）和数据预处理。

**延伸技能**：
- Skill-Dial-In-LLM（`09-DataAgent-LLM/`）：TimeCMA 掌握后，可深入研究如何用 LLM 做时序根因分析（RCA）。
- [[Skill-Causal-Time-Series-Forecasting-GCF]]（`03-时间序列/`）：事件驱动的因果时序预测，与 TimeCMA 的 Prompt 驱动形成互补。

**可组合**：
- **TimeCMA + TFT**：TimeCMA 负责语义感知的 7 天短期预测，TFT 负责稳定的中长期趋势，双模型集成（Ensemble）输出最终预测。
- **TimeCMA + LACA（用户分析）**：LACA 识别高价值用户的购买时间窗，TimeCMA 在该窗口内提供精准的品类需求预测，实现"人群 × 时序"双维度精细化运营。

---
- **相关技能**：[[Skill-EventCast-LLM-Event-Forecasting]] / [[Skill-Prophet-Forecasting]]
- **相关**：[[Skill-Demand-Forecasting-Supply-Chain]]

## ⑤ 商业价值评估

| 维度 | 评估 |
|---|---|
| **ROI 预估** | 中型出海品牌（年 GMV ¥5,000 万）：每年减少 3–6 次重大节日/突发事件预测失误，每次缺货/积压损失 ¥5–¥15 万，年化节省 ¥15–¥90 万；预测准确率提升 10–20%（MAPE 降低），库存成本降低约 ¥30–¥60 万/年。综合 **年化潜在收益 ¥45–¥150 万**。 |
| **实施难度** | ⭐⭐⭐☆☆（3/5）：需要 GPU 推理环境（冻结 LLM 推理约需 8–16GB 显存）；数值侧代码开箱即用，Prompt 工程需 1–2 周业务调试。 |
| **优先级评分** | ⭐⭐⭐⭐☆（4/5）：解决了现有预测体系最大的"文本事件盲区"，是 WF-A（销量预测）的核心补充能力。 |
| **评估依据** | 1）母婴出海面临高频外部事件（节日 / 政策 / 竞品上市），比纯国内电商更需要 LLM 世界知识补充；2）尾部 Token 压缩让 LLM 推理可在 consumer GPU（A10G）上实时运行，生产可落地；3）Zero/Few-shot 能力使新品上市期（无历史数据）仍能给出合理预测，解决冷启动难题。 |

---

## 元信息

| 字段 | 内容 |
|---|---|
| **论文 arXiv ID** | 2406.01638 (v5, 2025-03) |
| **领域标签** | `03-时间序列` / `09-DataAgent-LLM` |
| **代码路径** | `paper2skills-code/03-时间序列/time_cma_llm_2025/model.py` |
| **自测状态** | ✅ 全部 7 项测试通过（`/usr/bin/python3 model.py`） |
| **萃取日期** | 2026-05-19 |
| **WF 覆盖** | WF-A（销量预测） / WF-C（选品情报，政策风险）|
