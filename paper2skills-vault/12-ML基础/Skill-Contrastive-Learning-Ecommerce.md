---
title: Contrastive Learning for Ecommerce — 对比学习用于电商表示学习（SimCLR/MoCo 迁移）
doc_type: knowledge
module: 12-ML基础
topic: contrastive-learning-ecommerce
status: stable
created: 2026-07-17
updated: 2026-10-05
owner: self
source: human+ai
roadmap_phase: phase1  # 2026-07/08/11 老卡无同族先例，按最保守 phase1 登记（R43）
---

# Skill-Contrastive-Learning-Ecommerce

> **依据**：本卡 ③ 自建 InfoNCE 夹具（4 品类 × 8 SKU × 3 条刊登 = 32 单品）实跑，8 个夹具种子取均值，三种 `PYTHONHASHSEED` 下 stdout 逐字节一致；**业务规则型，非论文萃取**，无 arXiv 来源。
> **桥梁**：12-ML基础 ↔ CVS-02 知识与Skill供应（方法基础件）——产出的是「表示学习方法件」，不是某个业务节点的专属交付物。
> **类型**：业务规则型（非论文萃取）
> **反直觉来源**：负样本「随便取」看似公平，实则把同款近重复当负例互相推开；自评口径能到 0.9102，下游只有 0.6602——宽口径把伤害藏起来了。
> **③ 实测**：同款相似度 0.7383→0.7867、单品 top1 0.6602→0.7227；色偏探针 0.7031 vs 0.1367；裁剪探针 0.1953 vs 0.6602；自评落差 0.2500。

## ① 算法原理

对比学习（Contrastive Learning）不依赖人工标签，它只要求一件事：同一个商品的两条不同「视角」（不同主图、不同裁剪、不同色温、不同文案）在嵌入空间里应当靠近，不同商品应当远离。这就是自监督的来源——未标注的亿级商品刊登本身就能提供训练信号。

具体做法是 InfoNCE 目标：把同一商品的两个视角当作正样本对，把候选池里其余商品当作负样本，用带温度的 softmax 计算「正样本在候选里的相对排名」，再取负对数。温度 τ 越小，softmax 越尖锐，训练就越专注于最难分辨的那几个负样本。本卡 ③ 取 τ=0.10、投影维度 K=8（相对 16 维输入是一个瓶颈），全部梯度用手写矩阵运算完成，不依赖深度学习框架。

这一支方法有两个容易被忽略的杠杆，③ 都做了实测：

**第一，增广方式决定学到什么不变性。** ③ 用两种增广各训一个编码器：色偏增广（换一套门店色调）与裁剪增广（丢掉 SKU 细节块）。结果在色偏探针上色偏增广 0.7031 对裁剪增广 0.1367，在裁剪探针上裁剪增广 0.6602 对色偏增广 0.1953——两种增广学出的表示余弦只有 0.2564，几乎不是同一个空间。增广不是「越多越好」，它是在告诉模型「哪种变化应当被忽略」。

**第二，负样本怎么取决定判别粒度，而「随便取」会把同类商品互相推开。** ③ 把第 3 条刊登做成第 1 条的近似重拍（同一个 SKU），它与正样本同源。若把它留在负样本池里（随机取），同款两条刊登的相似度被压到 0.7383，下游单品级同款命中只有 0.6602；把同款近重复从负样本池剔除（同品类排除）之后，相似度回到 0.7867，下游升到 0.7227。

最反直觉的一条是**自评口径会系统性虚高**。同一个「随机取」模型，类目级 top1 有 0.9102，看着快满分；但业务真正要的单品级 top1 只有 0.6602，落差 0.2500。原因是类目级只问「品类对不对」，而同品类的单品本来就已聚在一起——把同款推开的伤害在宽松口径下几乎看不见。所以对比学习必须用**下游任务口径**验收，训练损失与宽松自评都不能当唯一判据。

## ② 母婴出海应用案例

**场景 A：多店铺同款归并（SKU 去重与库存归并）**

同一款吸奶器在 8 个店铺重复上架，主图色温、拍摄角度、裁切范围各不相同，人工看不出是同一款，导致库存各算一份、评论各积一份、比价时当成竞品。做法：把每个店铺的刊登主图/标题当作同一商品的多个视角做自监督预训练，再把刊登嵌入做近邻聚类，输出「候选同款组」交人工确认。

- 数据要求：各店铺的历史刊登（主图 + 标题 + 类目），无需同款标注；需要能取到同一单品在多店铺的刊登以便构造正样本对。
- 量化产出（③ 口径，32 单品 × 3 刊登）：同款两条刊登的相似度从 0.7383 升到 0.7867；下游单品级同款 top1 从 0.6602 升到 0.7227（+9.5% 相对）。注意类目级口径会给到 0.9102，按它汇报会高估真实收益。

**场景 B：图片不全时的相似款召回（新品冷启动）**

新品上架初期只有一条裁切图和标题，没有点击与转化数据，常规召回冷启动失效。做法：用自监督表示直接算与存量刊登的相似度，召回同系列（同品类同系列、不同 SKU）的相似款，支撑搭配推荐、竞品圈定与主图参考。

- 数据要求：存量刊登的表示库；上架资料的最低字段（一张图 + 标题）即可，不依赖行为数据。
- 量化产出（③ 口径）：裁剪探针下裁剪增广的 top1 为 0.6602，而色偏增广只有 0.1953——如果上游主图普遍经过裁切，就必须把裁剪当增广，否则表示在该场景下几乎不可用。这一条是选增广的直接依据，不是调参细节。

## ③ 代码模板

```python
import numpy as np

# 夹具：4 品类 × 8 SKU = 32 单品，每个单品 3 条刊登（跨店铺同款）。
# 每行 16 维 = [品类 0:4 | 系列 4:8 | SKU 细节 8:12 | 门店重拍偏差 12:16]
D = 16
CAT, SER, SKU = slice(0, 4), slice(4, 8), slice(8, 12)
N_ITEM, N_COL = 32, 64
K, TAU, EPOCHS, LR = 8, 0.10, 1500, 0.5
N_HARD, S_HARD = 0.18, 0.60   # 实验一/三：门店偏差大、任务偏难
N_EASY, S_EASY = 0.08, 0.20   # 实验二：画面干净，差异只来自增广口径


def norm(x):
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def build(noise, store, seed):
    r = np.random.default_rng(seed)
    cat_id = np.repeat(np.arange(4), 8)
    ser_id = np.repeat(np.arange(16), 2)
    cat_p = norm(r.normal(size=(4, 4)))
    ser_p = norm(r.normal(size=(16, 4)))
    F = np.zeros((N_ITEM, D))
    F[:, CAT] = cat_p[cat_id]
    F[:, SER] = ser_p[ser_id]
    F[:, SKU] = norm(0.70 * ser_p[ser_id] + 0.70 * norm(r.normal(size=(N_ITEM, 4))))
    F = norm(F)
    sv = norm(r.normal(size=(N_ITEM, 3, 4)))
    L = []
    for k in range(3):
        v = F + store * np.concatenate([np.zeros((N_ITEM, 12)), sv[:, k, :]], 1)
        L.append(norm(v + noise * r.normal(size=(N_ITEM, D))))
    # 第 3 条刊登是第 1 条的近似重拍：它和正样本是同一个 SKU
    L[2] = norm(F + 0.15 * store * np.concatenate(
        [np.zeros((N_ITEM, 12)), sv[:, 0, :]], 1)
        + 0.30 * noise * np.random.default_rng(seed + 1).normal(size=(N_ITEM, D)))
    return L, cat_id, cat_p


def neg_mask(mode, cat_id):
    # 候选列 0..31 = 第 2 条刊登（正样本）；32..63 = 第 3 条刊登（同款重拍）
    keep = np.ones((N_ITEM, N_COL), dtype=bool)
    keep[np.arange(N_ITEM), N_ITEM + np.arange(N_ITEM)] = False  # 剔除同款假负样本
    if mode == 'polluted':
        return np.ones((N_ITEM, N_COL), dtype=bool)   # 随机全取，不剔除
    return keep                                       # 同品类排除：剔掉同款近重复


def train(mode, noise, store, seed, aug=None):
    L, cat_id, cat_p = build(noise, store, seed)
    Xa, Xb = L[0], L[1].copy()
    if aug == 'color':
        Xb[:, CAT] = cat_p[(cat_id + 2) % 4]
    elif aug == 'crop':
        Xb[:, SKU] = 0.0
    Xb = norm(Xb)
    CAND = np.concatenate([Xb, L[2]], 0)
    keep = neg_mask(mode, cat_id)
    W = 0.10 * np.random.default_rng(7).normal(size=(D, K))
    acc = 0.0
    for _ in range(EPOCHS):
        Pa, Pb = Xa @ W, CAND @ W
        Za, Zb = norm(Pa), norm(Pb)
        Lt = (Za @ Zb.T) / TAU + np.where(keep, 0.0, -1e9)
        Lt -= Lt.max(1, keepdims=True)
        P = np.exp(Lt) * keep
        P = P / P.sum(1, keepdims=True)
        acc = float((P.argmax(1) == np.arange(N_ITEM)).mean())
        dL = (P - np.eye(N_ITEM, N_COL)) / N_ITEM
        dZa, dZb = (dL @ Zb) / TAU, (dL.T @ Za) / TAU
        dPa = (dZa - Za * (dZa * Za).sum(1, keepdims=True)) / np.maximum(
            np.linalg.norm(Pa, axis=1, keepdims=True), 1e-12)
        dPb = (dZb - Zb * (dZb * Zb).sum(1, keepdims=True)) / np.maximum(
            np.linalg.norm(Pb, axis=1, keepdims=True), 1e-12)
        W -= LR * (Xa.T @ dPa + CAND.T @ dPb)
    return W, acc


def metrics(W, noise, store, seed):
    L, cat_id, cat_p = build(noise, store, seed)
    Z = [norm(L[k] @ W) for k in range(3)]
    close = float((Z[0] * Z[2]).sum(1).mean())          # 同款两条刊登的相似度
    pred = (Z[2] @ Z[1].T).argmax(1)                    # 查询第 3 条，候选库第 2 条
    sku = float((pred == np.arange(N_ITEM)).mean())     # 下游：单品级同款命中
    cat = float((cat_id[pred] == cat_id).mean())        # 自评：类目级命中
    return close, sku, cat


SEEDS = [int(s) for s in np.random.default_rng(42).integers(0, 10 ** 6, size=8)]

print('=== ① 负样本随便取 vs 同品类排除（剔同款近重复）===')
res = {}
for mode in ['polluted', 'clean']:
    close, sku, cat, acc = [], [], [], []
    for sd in SEEDS:
        W, a = train(mode, N_HARD, S_HARD, sd)
        c, s, g = metrics(W, N_HARD, S_HARD, sd)
        close.append(c), sku.append(s), cat.append(g), acc.append(a)
    res[mode] = (np.mean(close), np.mean(sku), np.mean(cat), np.mean(acc))
    m0, m1, m2, m3 = res[mode]
    print(f'{mode:9s} 同款相似度={m0:.4f} 单品top1={m1:.4f} '
          f'类目top1={m2:.4f} 自评acc={m3:.4f}')
assert res['clean'][0] > res['polluted'][0], '同类被当负样本会把同款刊登互相推开'
assert res['clean'][1] > res['polluted'][1], '剔除同款假负样本后检索应更好'
assert res['clean'][1] - res['polluted'][1] > 0.05, '两种口径的检索 top1 应明显不同'

print('\n=== ③ 自评虚高：类目级口径 vs 单品级下游 ===')
gap = res['polluted'][2] - res['polluted'][1]
p_cat, p_sku = res['polluted'][2], res['polluted'][1]
print(f'自评(类目级)={p_cat:.4f} 下游(单品级)={p_sku:.4f} 落差={gap:.4f}')
assert gap > 0.20, '自评口径应显著虚高于下游'
assert res['polluted'][1] < res['clean'][1], '自评高的模型下游反而更差'

print('\n=== ② 增广方式决定学到什么 ===')
probe, held = {}, {}
for aug in ['color', 'crop']:
    a1, a2 = [], []
    for sd in SEEDS:
        W, _ = train('clean', N_EASY, S_EASY, sd, aug=aug)
        L, cid, cp = build(N_EASY, S_EASY, sd)
        gc = L[1].copy()
        gc[:, CAT] = cp[(cid + 1) % 4]      # 色偏探针：换一套门店色调
        gc = norm(gc)
        gs = L[1].copy()
        gs[:, SKU] = 0.0                    # 裁剪探针：丢掉 SKU 细节
        gs = norm(gs)
        q = norm(L[2] @ W)
        a1.append(float(((q @ norm(gc @ W).T).argmax(1) == np.arange(N_ITEM)).mean()))
        a2.append(float(((q @ norm(gs @ W).T).argmax(1) == np.arange(N_ITEM)).mean()))
        held.setdefault(sd, {})[aug] = norm(gc @ W)
    probe[aug] = (np.mean(a1), np.mean(a2))
p_col, p_crop = probe['color'], probe['crop']
print(f'色偏探针: 色偏增广={p_col[0]:.4f} 裁剪增广={p_crop[0]:.4f}')
print(f'裁剪探针: 色偏增广={p_col[1]:.4f} 裁剪增广={p_crop[1]:.4f}')
assert probe['color'][0] > probe['crop'][0] + 0.20, '色偏增广应在色偏探针上明显更强'
assert probe['crop'][1] > probe['color'][1] + 0.20, '裁剪增广应在裁剪探针上明显更强'
cos = [float((held[sd]['color'] * held[sd]['crop']).sum(1).mean()) for sd in SEEDS]
print(f'两种增广在色偏探针上的表示余弦 = {np.mean(cos):.4f}')
assert np.mean(cos) < 0.90, '两种增广应学出不同表示'

print('[✓] Skill-Contrastive-Learning-Ecommerce 测试通过')
```

实测 stdout（末 3 行）：

```
裁剪探针: 色偏增广=0.1953 裁剪增广=0.6602
两种增广在色偏探针上的表示余弦 = 0.2564
[✓] Skill-Contrastive-Learning-Ecommerce 测试通过
```

## ④ 技能关联

- [[Skill-Embedding-Fundamentals]] — 前置：向量空间、相似度度量与嵌入的几何直觉；本卡的正/负样本距离口径由它定义。
- [[Skill-Causal-Representation-Transfer-Learning]] — 延伸：本卡学的是「相关性表示」，它回答如何把表示推向因果不变、并跨域迁移。
- [[Skill-MultiModal-Product-Rec]] — 可组合：本卡产出的商品表示可直接作为多模态推荐召回的特征输入。
- [[Skill-Contrastive-Sequential-Recommendation]] — 可组合：把同一条 InfoNCE 目标搬到会话序列上，负样本口径的坑完全一致。

## ⑤ 商业价值评估

**ROI 算式与口径**

- 口径：结果一律来自本卡 ③ 的合成夹具（32 单品 × 3 刊登，8 个夹具种子取均值）；下游指标是「查询第 3 条刊登、在 32 个候选里排第 1 命中同一单品」。
- 算式（以 12 个店铺、每店每月 500 条新刊登为例）：
  - 月比对量 = 12 × 500 × 8 个候选 = 48,000 次
  - 需人工复核量按 `(1-0.7227)/(1-0.6602) = 0.8161` 缩放，即降 18.4%
  - 月省 = 48,000 × 18.4% × 3 分钟 ÷ 60 = **441.4 小时/月**
  - 按 60 元/小时 → **2.65 万元/月** → **年化约 31.8 万元**
- **未验证项（不得当成已实现收益）**：① 夹具是合成的，真实同款重复率与门店图像偏差分布未测；② 编码器是 16 维玩具特征 + 线性投影，未验证换成真实多模态嵌入后的增益；③ 品类规模放大到 25 个方法域涉及的量级后是否稳定未测；④ 未做真实 A/B，也没有真实跨店铺同款标注集；⑤ 18.4% 是「按 top1 提升等比例折算复核量」的假设，不是实测的人工工时下降。

- 实施难度：⭐⭐⭐（要搭信息流、增广管道与假负样本挖掘；不含大模型训练）
- 优先级评分：⭐⭐⭐⭐（多店铺同款归并是母婴跨境多店运营的刚需，同一表示还能复用于冷启动召回）
- 评估依据：③ 实跑数字（0.7383→0.7867、0.6602→0.7227、自评落差 0.2500、增广余弦 0.2564）；归属按 HR-9 判为「方法基础件」，走 cvs / CVS-02，不挂具体业务节点。
