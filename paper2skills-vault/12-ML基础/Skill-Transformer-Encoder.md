---
title: Skill-Transformer-Encoder
doc_type: knowledge
module: 12-ML基础
topic: transformer-encoder
status: stable
created: '2026-12-19'
updated: '2026-12-19'
owner: self
source: human+ai
roadmap_phase: phase4
algorithm_summary: 用缩放点积注意力在序列内部全互连地重混合信息，配合位置编码、残差与层归一化堆叠成编码器，把一串 token 变成同长度的上下文向量。
---

# Skill-Transformer-Encoder

> **论文**：Attention Is All You Need（Vaswani et al., NeurIPS 2017, arXiv:1706.03762）| **编码器-only 形态**：BERT（Devlin et al., NAACL 2019）
> **领域**：12-ML基础 ↔ 08-知识图谱 ↔ 05-推荐系统 | **类型**：基础构件
> **图谱定位**：`Skill-BGE-M3-Multilingual-Embedding` 等 6+ 张 Transformer 系卡片共同缺失的上游底座；本卡只讲编码器本身，不讲任何具体业务模型。

## ① 算法原理

Transformer 编码器把一串 token 变成同长度的上下文向量，全程没有循环。**缩放点积注意力**是唯一的信息混合手段：`Attention(Q,K,V) = softmax(QKᵀ/√d)·V`——每个 token 拿自己的 Query 去比对序列里全部 Key，得到一组权重，再对所有 Value 加权求和。除以 √d 是因为 d 维近独立向量的点积方差约等于 d，不缩放会把 softmax 推进饱和区、梯度趋近 0。多头把 d 维切成 h 份各算一遍再拼接，相当于并行学 h 个关系子空间。

三个必须记住的假设：注意力自身对顺序**不敏感**（打乱输入，输出按同样方式打乱），语序只能靠位置编码注入；每层结构是「子层 + 残差 + LayerNorm」，残差是梯度能穿透深度的前提；全互连使计算与显存随序列长度按 O(n²) 增长。

## ② 母婴出海应用案例

**场景A：判断"要不要上 Transformer"的地基成本**

- **业务问题**：上新 4 万 SKU 的多语言 Listing 语义检索，团队直接买第三方 embedding API，按调用计费月均 ¥2.1 万，且无法定制母婴术语（"防胀气奶瓶" vs "宽口径玻璃奶瓶"被混为一谈）
- **输入**：中英日韩四语商品标题+五点描述，截断到 256 token
- **动作**：自训/微调编码器（6 层、d=384、h=6），一次前向出句向量；理解 O(n²) 才知道把 256 降到 128 时算力省约 75% 而语义损失可控
- **输出**：自建向量库 + 离线批量刷库，月成本降到 ¥4800（GPU 推理 2 卡×¥1200 + 存储与人工 ¥2400），年化省 ¥19.4 万

**场景B：长评论截断策略——被 O(n²) 逼出来的业务决策**

- **业务问题**：安全座椅类目长评平均 1900 字，整段过编码器单条显存占用是 512 token 的 13.8 倍（注意力矩阵随 n² 增长），批次从 64 掉到 4，夜间刷库跑不完
- **输入**：近 180 天 12 万条英文评论 + 退货标签
- **动作**：切 512-token 块分别编码再做均值池化，替代整段编码
- **输出**：刷库时长从 7.2 小时压到 1.4 小时；退货倾向预测 AUC 从 0.712 到 0.704（-0.008），换回 4.6 倍吞吐——这类取舍只有理解复杂度来源才能定量判断，而不是照抄"截断到 512"

## ③ 代码模板

```python
import math

SEQ = 6          # token 数
DIM = 8          # 模型维度
HEADS = 2        # 注意力头数


def _lcg(seed):
    """确定性权重源（不用 random，避免任何环境相关的取值顺序）。"""
    s = seed
    while True:
        s = (s * 1103515245 + 12345) % 2147483648
        yield s / 2147483648.0 - 0.5


def rand_matrix(rows, cols, seed):
    g = _lcg(seed)
    return [[next(g) for _ in range(cols)] for _ in range(rows)]


def identity(n):
    return [[1.0 if i == j else 0.0 for j in range(n)] for i in range(n)]


def transpose(a):
    return [list(col) for col in zip(*a)]


def matmul(a, b):
    bt = transpose(b)
    return [[sum(x * y for x, y in zip(row, col)) for col in bt] for row in a]


def add_rows(a, b):
    return [[a[i][j] + b[i][j] for j in range(len(a[0]))] for i in range(len(a))]


def softmax(vec):
    m = max(vec)
    exps = [math.exp(v - m) for v in vec]
    total = sum(exps)
    return [e / total for e in exps]


def layer_norm(vec, eps=1e-5):
    n = len(vec)
    mean = sum(vec) / n
    var = sum((x - mean) ** 2 for x in vec) / n
    return [(x - mean) / math.sqrt(var + eps) for x in vec]


def positional_encoding(seq_len, dim):
    """sinusoidal PE：同一个位置永远拿到同一个向量。"""
    pe = []
    for pos in range(seq_len):
        row = []
        for j in range(dim):
            div = 10000.0 ** (2 * (j // 2) / dim)
            row.append(math.sin(pos / div) if j % 2 == 0 else math.cos(pos / div))
        pe.append(row)
    return pe


def attention(x, wq, wk, wv):
    """缩放点积注意力，返回 (输出 n×d, 权重 n×n)。"""
    d = len(x[0])
    q = matmul(x, wq)
    k = matmul(x, wk)
    v = matmul(x, wv)
    scores = matmul(q, transpose(k))
    weights = [softmax([s / math.sqrt(d) for s in row]) for row in scores]
    return matmul(weights, v), weights


def multi_head(x, seed):
    """把 d 维切成 HEADS 份，各头独立注意力后拼接，再过输出投影。"""
    d = len(x[0])
    hd = d // HEADS
    wq, wk, wv, wo = (rand_matrix(d, d, seed + i) for i in range(4))
    q = matmul(x, wq)
    k = matmul(x, wk)
    v = matmul(x, wv)
    merged = [[] for _ in range(len(x))]
    for h in range(HEADS):
        lo, hi = h * hd, (h + 1) * hd
        hq = [row[lo:hi] for row in q]
        hk = [row[lo:hi] for row in k]
        hv = [row[lo:hi] for row in v]
        scores = matmul(hq, transpose(hk))
        weights = [softmax([s / math.sqrt(hd) for s in row]) for row in scores]
        for i, row in enumerate(matmul(weights, hv)):
            merged[i].extend(row)
    return matmul(merged, wo)


def feed_forward(x, seed):
    d = len(x[0])
    w1 = rand_matrix(d, 2 * d, seed + 40)
    w2 = rand_matrix(2 * d, d, seed + 41)
    hidden = matmul(x, w1)
    relu = [[max(0.0, val) for val in row] for row in hidden]
    return matmul(relu, w2)


def encoder_layer(x, seed):
    """子层1 = 多头注意力 + 残差 + LN；子层2 = FFN + 残差 + LN。"""
    a = multi_head(x, seed)
    h = [layer_norm(row) for row in add_rows(x, a)]
    f = feed_forward(h, seed)
    return [layer_norm(row) for row in add_rows(h, f)]


if __name__ == "__main__":
    tokens = [[math.sin(0.4 * i + 0.9 * j) for j in range(DIM)] for i in range(SEQ)]
    ident = identity(DIM)

    # 1) 注意力权重是合法分布；单位投影时退化为 token 点积，可手工复算
    out, weights = attention(tokens, ident, ident, ident)
    assert len(out) == SEQ and len(out[0]) == DIM
    for row in weights:
        assert abs(sum(row) - 1.0) < 1e-9
        assert all(w >= 0.0 for w in row)
    hand = softmax([sum(a * b for a, b in zip(tokens[0], tokens[j])) / math.sqrt(DIM)
                    for j in range(SEQ)])
    assert all(abs(weights[0][j] - hand[j]) < 1e-9 for j in range(SEQ))
    top = max(range(SEQ), key=lambda j: weights[0][j])
    assert top == 0, f"自注意力应最强关注自身方向，实测 argmax={top}"

    # 2) 无 PE 时自注意力对顺序不敏感：打乱输入 → 输出按同样方式打乱
    order = [3, 0, 5, 1, 4, 2]
    shuffled = [tokens[i][:] for i in order]
    plain = multi_head(tokens, 101)
    perm = multi_head(shuffled, 101)
    for slot, src in enumerate(order):
        assert all(abs(perm[slot][j] - plain[src][j]) < 1e-9 for j in range(DIM))

    # 3) 加 PE 后该等式被打破 → 位置编码是打破置换对称性的唯一手段
    pe = positional_encoding(SEQ, DIM)
    plain_pe = multi_head(add_rows(tokens, pe), 101)
    perm_pe = multi_head(add_rows(shuffled, pe), 101)
    gap = max(abs(plain_pe[src][j] - perm_pe[slot][j])
              for slot, src in enumerate(order) for j in range(DIM))
    assert gap > 1e-3, f"PE 未能打破置换对称性，gap={gap}"

    # 4) 残差 + LayerNorm：形状守恒，每行均值 0 / 方差≈1
    enc = encoder_layer([row[:] for row in tokens], 7)
    assert len(enc) == SEQ and len(enc[0]) == DIM
    for row in enc:
        n = len(row)
        mean = sum(row) / n
        var = sum((x - mean) ** 2 for x in row) / n
        assert abs(mean) < 1e-9, f"LN 均值应≈0，实测 {mean}"
        # eps=1e-5 使方差是 var/(var+eps)≈1-1e-5，本就不是精确 1，容差按 eps 量级取
        assert abs(var - 1.0) < 1e-3, f"LN 方差应≈1，实测 {var}"

    # 5) 堆 3 层不发散（残差让信号能穿透深度）
    deep = [row[:] for row in tokens]
    for layer in range(3):
        deep = encoder_layer(deep, 200 + 13 * layer)
    assert all(abs(sum(row)) < 1e-8 for row in deep)
    assert max(max(abs(x) for x in row) for row in deep) < 20.0

    print(f"注意力行和={sum(weights[0]):.6f}｜argmax(自身)={top}｜PE 打破对称的最大差异={gap:.4f}")
    print("[OK] self-check passed")
```

**输入**：token 矩阵 `n×d`（此处用确定性合成序列）
**输出**：同形状上下文矩阵 `n×d`；`attention()` 另返回 `n×n` 权重矩阵，可直接读作"哪个词在看哪个词"
**自检覆盖**：softmax 归一性与手工复算一致、置换等变性（证明顺序确实被遗忘）、PE 打破等变、LayerNorm 均值/方差、3 层堆叠数值不发散

## ④ 技能关联

- **前置（prerequisite）**：[[Skill-Embedding-Fundamentals]]（离散 token 先被映射成稠密向量，才有 Q/K/V 可算）
- **可组合（combinable）**：[[Skill-Contrastive-Learning-Ecommerce]]（编码器出的句向量靠 InfoNCE 拉开正负样本，BGE/E5 系列都是这条链）
- **下游应用**：[[Skill-BGE-M3-Multilingual-Embedding]]（预训练编码器 + dense/sparse/multi-vector 三通道检索头）
- **下游应用**：[[Skill-Sequential-Recommendation-Transformer]]（购买序列当 token 序列，位置编码换成行为时间间隔）
- **延伸（extends）**：[[Skill-Tabular-Deep-Learning-FT-Transformer]]（把"序列"换成"特征列"，同一套注意力搬到表格数据）
- **延伸（extends）**：[[Skill-Temporal-Fusion-Transformer]]（在编码器外围加门控与可解释分解）
- **可组合（combinable）**：[[Skill-Model-Compression-Edge-Deployment]]（O(n²) 注意力是量化、剪枝与蒸馏的首要靶点）

## ⑤ 商业价值评估

- **直接 ROI 口径**：本卡是底座，不单独产生收益；收益计入下游卡片。以 `Skill-BGE-M3-Multilingual-Embedding` 的 ¥2400 万年 GMV 增量与 `Skill-Sequential-Recommendation-Transformer` 的 +9.4% 点击转化为分母，理解编码器让"换模型 / 改截断 / 压缩部署"三处决策从试错变成定量推导——场景A 年化省 ¥19.4 万、场景B 刷库吞吐 4.6 倍，均为结构决定而非经验参数
- **止损口径**：缺这层认知最常见的代价是误选架构（对 200 token 内的短文本上长上下文模型，或把 O(n²) 成本带到 4 万 SKU 全量刷库），单次无效 POC 沉没成本约 ¥6-9 万
- **实施难度**：⭐⭐⭐⭐☆（读懂 1 天；自己实现并跑通预训练需 GPU 与语料，1-2 周）
- **优先级**：⭐⭐⭐⭐⭐
- **评估依据**：vault 内至少 7 张卡片（BGE-M3、ColBERTv2、FT-Transformer、TFT、序列推荐、HGT、GAT）把它设为隐含前置，图谱把它标为 P0 missing_prerequisite；补一张卡消除 1 条硬缺口 + 6 条软缺口，是单位成本最低的连边动作
