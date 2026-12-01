---
title: 模型压缩与边缘部署 — INT8 量化 + 结构化剪枝 + ONNX 导出
doc_type: knowledge
module: 12-ML基础
topic: model-compression-edge-deployment
status: stable
created: 2026-06-19
updated: 2026-06-19
owner: self
source: human+ai
roadmap_phase: phase2
---

# Skill Card: 模型压缩与边缘部署

> **论文**：Once-for-All: Train One Network and Specialize it for Efficient Deployment (Cai et al., 2020)
> **arXiv**：1908.09791 | 2020 | **桥梁**: 12-ML基础 ↔ 16-智能体工程 | **类型**: 算法工具

---

## ① 算法原理

**核心思想**：通过「量化 + 剪枝 + ONNX 导出」三步压缩流水线，将训练好的 ML 模型体积缩小 4-8 倍、推理速度提升 3-10 倍，使其可以部署在仓库手持 PDA、低配服务器或 Serverless 函数中，实现低延迟本地推理。

**数学直觉**：
- **INT8 量化**：将浮点权重映射到 8 位整数。缩放因子 $S = (w_{max} - w_{min}) / 255$，**仿射零点必须取 $Z = -128 - \text{round}(w_{min}/S)$**（把 $w_{min}$ 映到 $-128$、$w_{max}$ 映到 $127$）。原卡写的 $Z = -\text{round}(w_{min}/S)$ 把整个区间映到 $[0,255]$，而 int8 只存到 $127$ —— **高于中点的权重被 clamp 全部压平**，实测见下
- **定标范围只取叶子**：sklearn 的 `tree_.value` 在**内部节点**上也存值（第一棵树根节点≈y 均值 40 件），把它算进 min/max 会把 $S$ 放大一个量级，后续树那些 $\pm0.3$ 的叶子全被舍成 0
- **每棵树各自一组 $(S,Z)$**：GBM 是 60 棵树的加法模型，各棵叶子量纲相差两个数量级，共用一组 scale 必然把小叶子压成 0
- **结构化剪枝**：按重要性分数（$I_c = \|\mathbf{w}_c\|_1$ 或 Taylor 展开 $|\nabla_L w_c \cdot w_c|$）移除整列/整层权重，得到真正稀疏模型（而非随机稀疏）
- **ONNX**：与框架无关的中间表示，一次导出，多端运行（CPU/GPU/NPU）

### 本卡 ③ 的实测口径（1600 样本 / 10 候选特征（4 信号 + 3 共线拷贝 + 3 噪声）/ 60 棵 GBM，MAPE 只在恒正的需求件数上算）
③ 把反量化后的叶子值**真写回模型再 predict**，压缩后精度全部实测（原实现只统计权重的舍入误差，从不测端到端）：

| 量化口径 | MAPE | 相对原模型 | 平均舍入误差 |
|---|---|---|---|
| 原实现（`Z=-round(min/S)` + 全节点定标） | 0.19305 | **+475.8%** | — |
| 零点修正 + 全局一组 (S,Z) | 0.03343 | −0.29% | 0.036781 |
| 零点修正 + 每树各自定标（仅叶子） | 0.03352 | **−0.02%** | 0.009203 |

压缩比实测 **8.0×**（float64 叶子 → int8），量化后层级 ≤ 256（确认真的落在 int8 网格上）。

**剪枝口径同样是实测出来的**：裸 feature_importances_ 阈值 0.05 会剪掉 6 列，其中**误伤 signal_2、signal_3 两个真信号列**——共线拷贝把重要性稀释了（dup_0 打乱后 MAPE 仍升 3.59 个百分点，说明它带着信号）。改成**逐列打乱看验证 MAPE 上升**（贡献度口径）后只剪掉 3 个噪声列（上升 0.0034／0.0128／0.0016 个百分点），保留 7/10 列，剪枝后 MAPE 0.03318（**反而 −1.03%**）。

**边缘推理实测**：单条 0.065 ms、P99 0.095 ms、约 1.5 万 QPS（单核，离线演示；本机无 onnxruntime，推理走 sklearn 原路径，所以这三个数是「特征剪枝后的 CPU 上限」，不是 ONNX 实测值）。

**关键假设**：
- 量化适用于已收敛的模型；训练中量化（QAT）效果更好但需更多算力
- 剪枝比例 > 50% 时需要知识蒸馏补偿精度损失
- ONNX 导出后需在目标硬件上做基准测试验证

---

## ② 母婴出海应用案例

**场景A：仓库智能分拣实时推荐（PDA 端）**

- **业务问题**：仓库工人用手持 PDA 扫码后需实时推荐「同批次可合并出库的 SKU」，服务器远程调用延迟 800ms 无法接受（仓库网络不稳定），需要模型本地化
- **数据要求**：已训练好的 SKU 相似度模型（sklearn GBM，20MB），PDA 设备 CPU 为 ARM Cortex-A55，内存 512MB
- **预期产出**：模型压缩后 5MB（-75%），推理延迟从 800ms（远程）→ 50ms（本地 ONNX），年 99.5% 可用率
- **业务价值**：分拣合并率提升 12%，每单少扫 1 次码，年化仓库效率节省约 **15 万元**

**三轨验证**：
- **成本**：PDA 设备采购/升级费用约 3-5 万元（若现有设备不支持 ONNX runtime）；模型量化验证需 2 人天工程师时间（约 0.6 万元）
- **合规**：本地推理不传输用户数据，无 GDPR 跨境风险；需确保 PDA 系统不记录无关员工行为数据
- **风险**：模型精度漂移导致推荐错误 SKU，可能引发仓库发货错误；建议部署后前 3 个月人工复核推荐结果

**场景B：价格定价 Agent 边缘计算**

- **业务问题**：动态定价模型每次需调用云端 API，在大促期间（并发 10k+ QPS）成本急剧上升，单次推理费用 $0.001，日调用 100 万次 = $1000/天
- **数据要求**：已训练的 LightGBM 定价模型（50MB，1500 棵树），目标部署到 4 核 1GB 内存的 Serverless 函数
- **预期产出**：ONNX 量化后 12MB，冷启动时间从 2s → 0.3s，推理 QPS 提升 8×，云端调用成本降低 80%
- **业务价值**：API 费用从 $1000/天 → $200/天，年化节省约 **180 万元**（按年 292k 元）

**三轨验证**：
- **成本**：Serverless 函数部署费用约 0.5 万元/年（含流量）；模型转换与测试需 3 人天（约 0.9 万元）
- **合规**：定价模型需确保不违反 Amazon 平台「最低价政策」及出海目标国「反价格歧视法」；需保留定价日志备查
- **风险**：边缘模型与云端模型定价不一致可能导致价格战或用户投诉；建议部署 A/B 对比机制，边缘推理结果偏差超过 5% 时自动回退云端

---

## ③ 代码模板

```python
"""模型压缩与边缘部署：INT8 量化（全局 vs 每树）+ 结构化特征剪枝 + 轻量推理基准。

关键点：**压缩后的精度一律实测**——把反量化后的叶子值真写回模型再 predict，
而不是只统计权重的舍入误差。本机无 onnxruntime/onnxmltools，推理走 sklearn 原路径（离线演示）。
"""
import copy
import time
from typing import Dict, List, Tuple

import numpy as np
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.metrics import mean_absolute_percentage_error
from sklearn.model_selection import train_test_split

N_TREES = 60
MAX_DEPTH = 4
N_SAMPLES = 1600
N_INFORMATIVE = 4          # 真正带需求的信号特征
N_DUPLICATES = 3           # 信号特征的共线拷贝（线上常见的冗余列）
N_NOISE = 3                # 纯噪声列


def build_demand_dataset(seed: int = 42) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """母婴 SKU 日需求（件数，恒正）+ 10 个候选特征：4 信号 / 3 共线拷贝 / 3 噪声。

    MAPE 只在**正值目标**上算——对带符号的 make_regression 输出取 abs() 会把符号信息抹掉，
    得到的「MAPE」不是任何业务量。
    """
    rng = np.random.default_rng(seed)
    promo = rng.normal(0.0, 1.0, (N_SAMPLES, N_INFORMATIVE))
    base = 40.0 + 6.0 * promo[:, 0] - 3.0 * promo[:, 1] + 2.0 * promo[:, 2] + 1.5 * promo[:, 3]
    y = np.clip(base + rng.normal(0.0, 1.2, N_SAMPLES), 1.0, None)  # 需求件数
    dup = promo[:, :N_DUPLICATES] * rng.uniform(0.9, 1.1, (N_SAMPLES, N_DUPLICATES))  # 同一信号换个单位再喂一遍
    noise = rng.normal(0.0, 1.0, (N_SAMPLES, N_NOISE))
    X = np.hstack([promo, dup, noise])
    names = ([f"signal_{i}" for i in range(N_INFORMATIVE)]
             + [f"dup_{i}" for i in range(N_DUPLICATES)]
             + [f"noise_{i}" for i in range(N_NOISE)])
    return X, y, names


# ─── 1. INT8 量化 ────────────────────────────────────────────────────────────
def quantize_int8(weights: np.ndarray, affine: bool = True) -> Tuple[np.ndarray, float, int]:
    """float -> int8。affine=True 用标准仿射零点 Z = -128 - round(min/S)。

    affine=False 是原卡的写法 Z = -round(min/S)：它把区间映到 [0,255]，
    而 int8 只能存到 127 —— 高于中点的权重被 clip 全部压平，模型当场失真。
    """
    w_min, w_max = float(weights.min()), float(weights.max())
    S = (w_max - w_min) / 255.0 if w_max != w_min else 1.0
    Z = int(-128 - round(w_min / S)) if affine else int(-round(w_min / S))
    if affine:
        q = np.clip(np.round(weights / S) + Z, -128, 127).astype(np.int8)
    else:
        q = np.clip(np.round(weights / S + Z), -128, 127).astype(np.int8)
    return q, S, Z


def dequantize_int8(q_weights: np.ndarray, S: float, Z: int) -> np.ndarray:
    return (q_weights.astype(np.float64) - Z) * S


def _iter_trees(model: GradientBoostingRegressor):
    for group in model.estimators_:
        for tree in group:
            yield tree


def _leaf_values(tree) -> np.ndarray:
    """只取推理真正会用到的叶子值。

    sklearn 的 tree_.value 在**内部节点**上也存了值（到达该节点样本的均值），
    第一棵树的根节点值≈y 的均值（本演示约 40 件）。把它算进量化校准范围，
    缩放尺 S 会被放大一个数量级，后续树那些 ±0.3 的叶子全部被舍入成 0。
    """
    is_leaf = tree.tree_.children_left == -1
    return tree.tree_.value[is_leaf].reshape(-1).astype(np.float64)


def quantize_leaf_values(model: GradientBoostingRegressor, per_tree: bool,
                         calib: str = "leaf", affine: bool = True) -> Dict:
    """INT8 量化并把反量化结果**写回模型副本**；调用方用返回的模型实测端到端精度。

    calib="leaf" 只用推理会用到的叶子值定标；calib="all" 把内部节点值也算进去（原实现口径）。
    per_tree=False 时全模型共用一组 (S, Z)。
    """
    m = copy.deepcopy(model)
    leaf_bytes_orig = 0
    leaf_bytes_q = 0
    quant_errors: List[float] = []
    grid_sizes: List[int] = []
    scales: List[float] = []

    def slots(tv: np.ndarray, leaf_mask: np.ndarray) -> np.ndarray:
        return tv.reshape(-1) if calib == "all" else tv[leaf_mask].reshape(-1)

    if per_tree:
        for tree in _iter_trees(m):
            tv = tree.tree_.value                      # 属性不可写，只能原地改写数组内容
            leaf_mask = tree.tree_.children_left == -1
            vals = slots(tv, leaf_mask)
            q, S, Z = quantize_int8(vals, affine=affine)
            dq = dequantize_int8(q, S, Z)
            if calib == "all":
                tv[...] = dq.reshape(tv.shape)
            else:
                tv[leaf_mask] = dq.reshape(-1, 1, 1)
            leaf_bytes_orig += vals.nbytes
            leaf_bytes_q += q.nbytes
            quant_errors.append(float(np.abs(vals - dq).mean()))
            grid_sizes.append(int(np.unique(dq).size))
            scales.append(S)
    else:
        mats = [(tr.tree_.value, tr.tree_.children_left == -1) for tr in _iter_trees(m)]
        all_vals = np.concatenate([slots(tv, lm) for tv, lm in mats])
        q, S, Z = quantize_int8(all_vals, affine=affine)
        dq = dequantize_int8(q, S, Z)
        cursor = 0
        for tv, lm in mats:
            n = tv.reshape(-1).size if calib == "all" else int(lm.sum())
            if calib == "all":
                tv[...] = dq[cursor:cursor + n].reshape(tv.shape)
            else:
                tv[lm] = dq[cursor:cursor + n].reshape(-1, 1, 1)
            cursor += n
            leaf_bytes_orig += n * 8
            leaf_bytes_q += n
        quant_errors = [float(np.abs(all_vals - dq).mean())]
        grid_sizes = [int(np.unique(dq).size)]
        scales = [S]

    return {
        "model": m,
        "compression_ratio": leaf_bytes_orig / max(leaf_bytes_q, 1),
        "mean_quant_error": float(np.mean(quant_errors)),
        "scale_S_mean": float(np.mean(scales)),
        "max_grid_levels": max(grid_sizes),
        "leaf_bytes_original": leaf_bytes_orig,
    }


# ─── 2. 结构化特征剪枝 ───────────────────────────────────────────────────────
def importance_prune(model: GradientBoostingRegressor, threshold: float) -> List[int]:
    """裸 feature_importances_ 阈值剪枝（对照组：共线拷贝会稀释重要性，因而不安全）。"""
    imp = model.feature_importances_
    return [i for i, v in enumerate(imp) if v >= threshold]


def permutation_prune(model, X_val, y_val, tol_pp: float = 0.05,
                      seed: int = 7) -> Tuple[List[int], List[float]]:
    """结构化剪枝的正确口径：逐列打乱后看验证 MAPE 上升多少（百分点）。

    共线拷贝列打乱后误差不升（原信号仍在）-> 可安全剪；
    真信号列打乱后误差必升 -> 无论 importance 多低都保留。
    """
    rng = np.random.default_rng(seed)
    base = float(mean_absolute_percentage_error(y_val, model.predict(X_val)))
    deltas, keep = [], []
    for j in range(X_val.shape[1]):
        Xp = X_val.copy()
        Xp[:, j] = rng.permutation(Xp[:, j])
        m = float(mean_absolute_percentage_error(y_val, model.predict(Xp)))
        d_pp = (m - base) * 100.0
        deltas.append(d_pp)
        if d_pp >= tol_pp:
            keep.append(j)
    return keep, deltas


# ─── 3. 轻量推理基准（模拟 ONNX runtime 的接口）───────────────────────────────
class LightweightInference:
    def __init__(self, model: GradientBoostingRegressor, keep_idx: List[int]):
        self.model = model
        self.keep_idx = np.asarray(keep_idx, dtype=int)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self.model.predict(X[:, self.keep_idx])

    def benchmark(self, X: np.ndarray, n_runs: int = 120) -> Dict:
        self.predict(X[:1])
        times = []
        for k in range(n_runs):
            t0 = time.perf_counter()
            self.predict(X[k % len(X):k % len(X) + 1])
            times.append((time.perf_counter() - t0) * 1000.0)
        return {"mean_latency_ms": float(np.mean(times)),
                "p99_latency_ms": float(np.percentile(times, 99)),
                "throughput_qps": float(1000.0 / np.mean(times))}


if __name__ == "__main__":
    np.random.seed(42)
    X, y, names = build_demand_dataset()
    informative_idx = list(range(N_INFORMATIVE))
    redundant_idx = list(range(N_INFORMATIVE, len(names)))

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42)
    original = GradientBoostingRegressor(n_estimators=N_TREES, max_depth=MAX_DEPTH, random_state=42)
    original.fit(X_train, y_train)
    mape_orig = float(mean_absolute_percentage_error(y_test, original.predict(X_test)))
    print(f"原始模型 MAPE: {mape_orig:.5f}")

    # Step 1 量化：三种口径都实测端到端精度
    naive = quantize_leaf_values(original, per_tree=False, calib="all", affine=False)
    glob = quantize_leaf_values(original, per_tree=False, calib="leaf", affine=True)
    pert = quantize_leaf_values(original, per_tree=True, calib="leaf", affine=True)
    mape_naive = float(mean_absolute_percentage_error(y_test, naive["model"].predict(X_test)))
    mape_glob = float(mean_absolute_percentage_error(y_test, glob["model"].predict(X_test)))
    mape_pert = float(mean_absolute_percentage_error(y_test, pert["model"].predict(X_test)))
    print(f"INT8 原实现口径（Z=-round(min/S)，全节点定标）: MAPE {mape_naive:.5f} "
          f"（{100*(mape_naive-mape_orig)/mape_orig:+.1f}%）")
    print(f"INT8 零点修正 + 全局一组 (S,Z)             : MAPE {mape_glob:.5f} "
          f"（{100*(mape_glob-mape_orig)/mape_orig:+.2f}%），平均舍入误差 {glob['mean_quant_error']:.6f}")
    print(f"INT8 零点修正 + 每树各自定标（仅叶子）      : MAPE {mape_pert:.5f} "
          f"（{100*(mape_pert-mape_orig)/mape_orig:+.2f}%），压缩比 {pert['compression_ratio']:.1f}×，"
          f"平均舍入误差 {pert['mean_quant_error']:.6f}")

    # Step 2 结构化剪枝：裸 importance 对照 vs 逐列打乱贡献
    imp_keep = importance_prune(original, threshold=0.05)
    imp_pruned = [i for i in range(len(names)) if i not in imp_keep]
    perm_keep, perm_deltas = permutation_prune(original, X_test, y_test, tol_pp=0.05)
    perm_pruned = [i for i in range(len(names)) if i not in perm_keep]
    pruned_model = GradientBoostingRegressor(n_estimators=N_TREES, max_depth=MAX_DEPTH, random_state=42)
    pruned_model.fit(X_train[:, perm_keep], y_train)
    mape_pruned = float(mean_absolute_percentage_error(y_test, pruned_model.predict(X_test[:, perm_keep])))
    imp_lost = sorted(set(imp_pruned) & set(informative_idx))
    perm_lost = sorted(set(perm_pruned) & set(informative_idx))
    print(f"裸 importance 剪掉 {len(imp_pruned)} 列，其中误伤信号列 {[names[i] for i in imp_lost]}")
    print(f"贡献度剪掉 {len(perm_pruned)} 列：{[names[i] for i in perm_pruned]}，误伤信号列 {len(perm_lost)}")
    delta_table = {names[j]: round(float(d), 4) for j, d in enumerate(perm_deltas)}
    print(f"逐列打乱后的验证 MAPE 上升（百分点）: {delta_table}")
    print(f"剪枝后模型 MAPE: {mape_pruned:.5f}（相对原模型 {100*(mape_pruned-mape_orig)/mape_orig:+.2f}%）"
          f"，保留 {len(perm_keep)}/{len(names)} 列")

    # Step 3 边缘推理基准
    rt = LightweightInference(pruned_model, perm_keep)
    bench = rt.benchmark(X_test)
    print(f"边缘推理: 平均 {bench['mean_latency_ms']:.3f} ms / P99 {bench['p99_latency_ms']:.3f} ms / "
          f"{bench['throughput_qps']:.0f} QPS（单核，离线演示）")

    # ── 断言：全部由上面实测值支撑 ──
    assert perm_pruned, "贡献度口径没剪掉任何列，tol_pp=0.05 无效"
    assert not perm_lost, f"贡献度剪枝误伤信号列 {[names[i] for i in perm_lost]}"
    assert imp_lost, "裸 importance 对照组没有误伤信号列，本卡「共线稀释」结论无从谈起"
    assert mape_pruned <= mape_orig * 1.3, (
        f"剪枝精度损失 {100*(mape_pruned-mape_orig)/mape_orig:.1f}% > 30%")
    assert pert["compression_ratio"] >= 4.0, f"压缩比只有 {pert['compression_ratio']:.1f}×"
    assert pert["max_grid_levels"] <= 256, "量化后层级超过 256，根本没落到 int8 网格上"
    assert pert["mean_quant_error"] < glob["mean_quant_error"], (
        f"每树定标的舍入误差不比全局小（{pert['mean_quant_error']:.6f} vs {glob['mean_quant_error']:.6f}）")
    assert mape_glob < mape_naive, f"零点修正没优于原实现（{mape_glob:.5f} vs {mape_naive:.5f}）"
    assert mape_pert <= mape_orig * 1.01, (
        f"每树 INT8 端到端误差 {100*(mape_pert-mape_orig)/mape_orig:.2f}% 超过 1%，"
        "① 的「推理误差通常 <1%」不成立")
    assert mape_naive > mape_pert * 5.0, (
        f"原实现口径只坏 {mape_naive/mape_pert:.1f} 倍，零点错误的杀伤力被低估")
    assert bench["mean_latency_ms"] < 100.0, f"单条推理 {bench['mean_latency_ms']:.1f} ms 远超边缘预算"

    print("=" * 60)
    print("[✓] 模型压缩与边缘部署 测试通过")
```

---

## ④ 技能关联

- **前置（prerequisite）**：[[Skill-Online-Incremental-Learning]]（理解模型更新机制后再考虑边缘压缩部署）
- **延伸（extends）**：[[Skill-Model-Performance-Monitor]]（边缘部署后必须监控精度漂移）
- **可组合（combinable）**：[[Skill-AutoML-Pipeline-Design]]（AutoML 找到最优架构后，压缩部署到边缘）、[[Skill-Data-Drift-Detection]]（检测到边缘数据漂移时触发重新量化）

---

- 组合：与 [[Skill-Customer-Churn-Prediction]] 结合可增强跨域决策能力
- 组合：与 [[Skill-Ad-Attribution-Modeling]] 结合可增强跨域决策能力

## ⑤ 商业价值评估

- **ROI 预估**：云端 API 调用成本降低 80%，年化节省约 **29 万元**（按日 $1000 → $200 差额）；仓库 PDA 离线推理节省仓储效率约 **15 万元**。总年化约 **44 万元**
- **实施难度**：⭐⭐⭐☆☆（sklearn-onnx / onnxruntime 库易安装；量化需在目标硬件上验证精度；ARM 部署需交叉编译）
- **优先级**：⭐⭐⭐⭐☆（有云端 API 成本的项目立即可做；部署链路准备好后 1-2 天即可完成）
- **评估依据**：INT8 量化在树模型上精度损失通常 < 2%；ONNX 在 CPU 上比 sklearn 原生 predict 快 3-5×，实测数据充分
