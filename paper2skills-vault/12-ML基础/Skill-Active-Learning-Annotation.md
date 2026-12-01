---
title: Active Learning Annotation — 主动学习标注策略（最小标注成本最大化模型性能）
doc_type: knowledge
module: 12-ML基础
topic: active-learning-annotation
status: stable
created: 2026-07-17
updated: 2026-10-04
owner: self
source: human+ai
roadmap_phase: phase1
---

# Skill Card: Active Learning Annotation — 主动学习标注策略（最小标注成本最大化模型性能）

> **依据**：pool-based 主动学习的公开方法共识（不确定性采样 / 代表性采样 / 批次去冗余），**本卡不引用任何具体论文的分数、榜单或模型名**，全部读数都来自下方 ③ 的合成靶场。
> **桥梁**: 12-ML基础 ↔ CVS-02 知识与Skill供应（方法基础件）| **类型**: 业务规则型（非论文萃取）
> **反直觉来源**：直觉是「让模型挑自己最不确定的样本去标，就能用 10–20% 的标注量换到全量效果」。但 ③ 实测这个直觉有三处会翻车：纯熵采样把 **82%** 的预算花在两类之间的灰色样本上，少数类召回 **0.8550** 反而低于随机基线的 **0.9250**；极不平衡时它只标到 **2** 条小类、小类召回 **0.0000**；同一目标精度下容易数据只省 **16.7%**——「省 80%」是上限而不是承诺。
> **③ 实测**：灰色样本预算占比 **0.82 vs 0.35**；少数类召回 **0.8550 vs 0.9250**（精度 0.9483 vs 0.9717）；小类召回 **0.0000 → 1.0000**（代表性项把已标小类从 2 条提到 22 条）；同一 0.95 目标下省标注 **16.7%（易）vs 84.8%（难）**，目标抬到 0.97 时随机基线在 600 条预算内根本没达到。

## ① 算法原理

标注是母婴跨境 AI 落地里最贵的一环：20 万条评论、几十万 SKU 属性、上万条退货记录，全量人工标注不现实，而随机抽样标注的边际收益下降得很快。主动学习（active learning）的思路是：随机样本里大部分是模型「已经会了」的重复模式，真正把精度往上推的是少数「信息量高」的样本。所以在未标注池里按一个 acquisition function 选一批样本送人工标注、训练、再选，循环若干轮，目标是用尽量少的标注达到目标精度。范式宣传里常说这样能用 10–20% 的标注量换到全量随机标注的效果——这个 20% 不是可以照抄的常数，下面三个陷阱就是它失真的地方。

主流 acquisition 分三族，工程上必须混用：

1. **不确定性采样**：二分类用后验熵 H(p) = −p·log p − (1−p)·log(1−p)，多分类用 −Σ p_c·log p_c，也常用 least-confidence 或 margin（次高与最高概率之差）。直觉是「模型拿不准的点最有信息量」。
2. **代表性 / 覆盖式采样**：farthest-first（每次取离已标注集最远的点）、core-set、聚类中心等。它不看模型的不确定度，只看「池子有没有被覆盖」。
3. **批次去冗余**：一轮要选 k 个样本时，纯不确定性会把 k 个名额全给同一个高不确定区域的近邻点，等于只标了一条。做法是先按不确定度取候选，再用多样性在候选内挑 k 条。

三族之所以必须混用，是因为不确定性采样有三个真实陷阱，而这三个都在本卡 ③ 的合成靶场里跑出来了：

**陷阱一：高不确定 ≠ 有信息量。** 两类之间那条带上的样本后验概率接近 0.5、熵最大，所以纯熵采样会反复选中它们；但如果这条带里的样本本身是无效样本（乱码、跨语类、广告、异常值，标签与位置无关），标它们对模型毫无帮助，预算却被烧光。③ 实测：池里放 600 条位于两类之间的灰色样本后，纯熵采样把 **82%**（占比 0.82）的预算花在灰色样本上（随机基线只有 **35%**、0.35），结果是精度 **0.9483** 低于随机基线的 **0.9717**、少数类召回 **0.8550** 低于 **0.9250**——预算花得多，反而学得差。

**陷阱二：类别极不平衡时它完全选不到小类。** 小类样本聚在远离决策边界的地方，模型对它们「自信而错误」（把小类判成多数类），后验熵很低，于是纯熵采样永远不会去标它们。③ 实测：多数类 1200 条、小类 45 条，冷启动种子里唯一那条小类样本恰好是不典型的；纯熵采样 12 轮下来只标到 **2** 条小类、小类召回 **0.0000**，而随机基线标到 10 条、召回 **1.0000**。加一个代表性项（farthest-first）后标到 **22** 条小类、召回 **1.0000**——**同一份数据，改的是「选哪些点」，结论就翻面**，所以「召回上不来」不是数据无解，而是采集规则的问题。

**陷阱三：「省 80% 标注」是上限而不是承诺。** 达到同一精度所需标注量与数据难度强相关：容易数据上随机基线本来就不差，主动学习省不了多少；困难数据上随机基线很吃力，主动学习的相对优势才被放大。③ 实测：同一个 0.95 目标下，容易数据（noise=0.05）熵采样需 25 条、随机需 30 条，只省 **16.7%**；困难数据（noise=0.45）熵采样需 35 条、随机需 230 条，省 **84.8%**；难度再上一档（目标 0.97）时随机基线在 600 条预算内**根本没达到目标**，「省下的比例」这时连定义都没有。所以正确用法是：先用小规模靶场实测「在自家数据上到底省多少」，再拿这个实测值去批人工预算，而不是拿 80% 这个数字去承诺。

工程口径：**不确定性 + 代表性混合 → 批次内去冗余 → 按类别设最小配额（小类强制取样）→ 先做小规模标注试跑校准省幅 → 再定人工预算**。池子还要先做无效样本过滤（规则 + 密度），否则陷阱一一定发生。

## ② 母婴出海应用案例

**场景 A：VOC 评论打标冷启动（正负面 / 物流 / 质量 / 尺码）**

业务背景：母婴品牌在亚马逊北美、日本乐天、德国站共约 20 万条评论，要做多标签打标来驱动差评归因与选品。全量人工标注 20 万条不可行，团队打算先用主动学习冷启动一个打标模型。

痛点与做法：池子里混着大量无效评论——纯表情、跨语种乱码、刷单模板、纯物流单号、与品类无关的广告。这类样本在模型看来后验概率接近 0.5、熵最大，正好是纯熵采样最爱选的。按本卡流程：先按规则 + 密度把无效评论滤出池子（不进主动学习队列，单独归档）；再对剩下的评论做不确定性 + 代表性混合采样，批次内去冗余；对「负面 / 物流 / 尺码」这些少数标签设最小配额。③ 靶场里同一套改动把灰色样本的预算占比从 **0.82** 压到 **0.38**，少数类召回从 **0.8550** 抬到 **0.9700**。

量化产出（口径与未验证项见 ⑤）：按 ③ 实测的省幅区间（容易场景 16.7% ~ 困难场景 84.8%），20 万条评论的人工标注投入对应可省约 ¥4.0 万 ~ ¥20.4 万；关键是**省幅必须先试跑测出来再承诺**，不能直接拿 80% 立项。

**场景 B：商品属性抽取的合规敏感类目复核**

业务背景：婴儿配方食品、玩具、小家电的属性抽取（材质、适用月龄、电池类型、警示语）直接关系到上架准入，错标会带来合规风险，所以必须人工确认。

痛点与做法：这类任务天然不平衡——「电池类型」里锂电只占少数、「警示语」里的高危类别占极少数，纯不确定性采样会把预算都花在常见属性的边界样本上，高危小类一条也标不到（③ 实验中就是**小类召回 0.0000** 那一档）。做法是按类目给小类设定强制配额，并把代表性采样接在不确定性后面：③ 实测代表性项把已标小类从 2 条提到 **22** 条、小类召回升到 **1.0000**。这样「上架准入」相关的少数高危属性才有标注覆盖，抽出来的规则才能覆盖低概率但高后果的情形。

## ③ 代码模板

```python
"""Skill-Active-Learning-Annotation 的离线确定性靶场（仅 numpy + scikit-learn）。

三个实验各证明一个真实陷阱：
  A 纯熵采样把预算烧在「灰色/无效样本」上，真正该标的区域没标到，少数类召回上不来；
  B 类别极不平衡时纯熵采样完全选不到小类，必须加代表性（farthest-first）项才能把它拉出来；
  C 「省 80% 标注」是上限而不是承诺——达到同一精度所需标注量随数据难度剧烈变化。

全程确定性：所有随机源都用 np.random.default_rng(固定种子)，不使用 str 的 hash()。
"""
import numpy as np
from sklearn.datasets import make_moons
from sklearn.neighbors import KNeighborsClassifier

RNG_SEED = 42
K = 5              # kNN 邻居数
STEP = 10          # 每轮新增标注数


def entropy_binary(p):
    p = np.clip(p, 1e-9, 1.0 - 1e-9)
    return -(p * np.log(p) + (1.0 - p) * np.log(1.0 - p))


def fit_knn(X, y):
    return KNeighborsClassifier(n_neighbors=K).fit(X, y)


def pick_entropy(model, X_pool, k):
    # 纯不确定性：取后验熵最大的 k 个（即模型最「拿不准」的样本）
    return list(np.argsort(-entropy_binary(model.predict_proba(X_pool)[:, 1]))[:k])


def pick_diverse(X_pool, X_lab, k):
    # 代表性/多样性：在未标注池里取「离已标注集最远」的 k 个（farthest-first）
    d = np.min(np.linalg.norm(X_pool[:, None, :] - X_lab[None, :, :], axis=2), axis=1)
    chosen = []
    for _ in range(k):
        i = int(np.argmax(d))
        chosen.append(i)
        d[i] = -1.0
        d = np.minimum(d, np.linalg.norm(X_pool - X_pool[i], axis=1))
    return chosen


def run_active(X, y, seed_idx, pool_idx, strategy, rounds, rng, k=STEP):
    labeled = list(seed_idx)
    pool = list(pool_idx)
    for _ in range(rounds):
        model = fit_knn(X[labeled], y[labeled])
        if strategy == "entropy":
            loc = pick_entropy(model, X[pool], k)
        elif strategy == "diverse":
            loc = pick_diverse(X[pool], X[labeled], k)
        else:
            loc = list(rng.choice(len(pool), k, replace=False))
        labeled.extend(pool[i] for i in loc)
        drop = set(loc)
        pool = [p for j, p in enumerate(pool) if j not in drop]
    return np.array(labeled)


# ---------------------------------------------------------------- 实验 A
def experiment_outliers():
    rng = np.random.default_rng(RNG_SEED)
    n0, n1, n_junk = 800, 200, 600
    X0 = rng.normal([0.0, 0.0], 0.7, (n0, 2))
    X1 = rng.normal([3.5, 0.0], 0.7, (n1, 2))
    # 灰色样本：落在两类之间的带里，标签与位置无关（乱码/跨语类/异常值那样的无效样本）
    Xj = np.column_stack([rng.uniform(1.0, 2.5, n_junk), rng.uniform(-3.0, 3.0, n_junk)])
    yj = rng.integers(0, 2, n_junk)
    X = np.vstack([X0, X1, Xj])
    y = np.concatenate([np.zeros(n0, int), np.ones(n1, int), yj])
    is_junk = np.zeros(len(X), bool)
    is_junk[n0 + n1:] = True

    Xt = np.vstack([rng.normal([0.0, 0.0], 0.7, (400, 2)), rng.normal([3.5, 0.0], 0.7, (200, 2))])
    yt = np.concatenate([np.zeros(400, int), np.ones(200, int)])

    real = np.arange(n0 + n1)
    np.random.default_rng(1).shuffle(real)
    seed_idx = real[:8]
    pool_idx = np.concatenate([real[8:], np.arange(n0 + n1, len(X))])
    budget, rounds = 60, 6

    print("=" * 66)
    print("实验 A｜灰色/无效样本吸走预算（kNN，预算 %d 条，种子 8 条真实样本）" % budget)
    print("=" * 66)
    stats = {}
    for name in ("entropy", "random", "diverse"):
        lab = run_active(X, y, seed_idx, pool_idx, name, rounds, np.random.default_rng(7))
        model = fit_knn(X[lab], y[lab])
        pred = model.predict(Xt)
        acc = (pred == yt).mean()
        rec0 = (pred[yt == 0] == 0).mean()
        rec1 = (pred[yt == 1] == 1).mean()
        junk_share = is_junk[lab[len(seed_idx):]].mean()
        stats[name] = dict(acc=acc, rec0=rec0, rec1=rec1, junk=junk_share)
        print("  %-8s 精度=%.4f  多数类召回=%.4f  少数类召回=%.4f  预算花在灰色样本上的占比=%.2f"
              % (name, acc, rec0, rec1, junk_share))
    return stats


# ---------------------------------------------------------------- 实验 B
def experiment_imbalance():
    rng = np.random.default_rng(RNG_SEED)
    n_maj, n_min = 1200, 45
    Xm = rng.normal([0.0, 0.0], 0.8, (n_maj, 2))
    Xn = rng.normal([5.0, 0.0], 0.35, (n_min, 2))
    # 冷启动种子里唯一一条小类样本恰好是「不典型」的（落在多数簇里）
    atypical = np.array([[-2.0, 0.0], [-2.0, 0.3]])
    X = np.vstack([Xm, Xn, atypical])
    y = np.concatenate([np.zeros(n_maj, int), np.ones(n_min + len(atypical), int)])

    Xt = np.vstack([rng.normal([0.0, 0.0], 0.8, (400, 2)), rng.normal([5.0, 0.0], 0.35, (60, 2))])
    yt = np.concatenate([np.zeros(400, int), np.ones(60, int)])

    maj = np.arange(n_maj)
    np.random.default_rng(1).shuffle(maj)
    seed_idx = np.concatenate([maj[:20], np.arange(n_maj + n_min, len(X))])
    pool_idx = np.concatenate([maj[20:], np.arange(n_maj, n_maj + n_min)])

    print("\n" + "=" * 66)
    print("实验 B｜类别极不平衡（多数 1200 / 小类 45），小类召回能否上得来")
    print("=" * 66)
    stats = {}
    for name in ("entropy", "random", "diverse"):
        lab = run_active(X, y, seed_idx, pool_idx, name, 12, np.random.default_rng(11), k=15)
        model = fit_knn(X[lab], y[lab])
        pred = model.predict(Xt)
        rec_min = (pred[yt == 1] == 1).mean()
        n_min_lab = int((y[lab] == 1).sum())
        stats[name] = dict(rec=rec_min, nmin=n_min_lab)
        print("  %-8s 小类召回=%.4f  已标注的小类样本数=%d" % (name, rec_min, n_min_lab))
    return stats


# ---------------------------------------------------------------- 实验 C
def labels_needed(noise, target, seed_n=10, budget=600, step=5, n=2000):
    X, y = make_moons(n_samples=n, noise=noise, random_state=5)
    Xt, yt = make_moons(600, noise=0.05, random_state=9)
    full_acc = (fit_knn(X, y).predict(Xt) == yt).mean()
    pool_all = np.arange(len(X))
    np.random.default_rng(1).shuffle(pool_all)
    seed_idx = pool_all[:seed_n]
    pool_idx = pool_all[seed_n:]

    need = {}
    for name in ("entropy", "random"):
        rng = np.random.default_rng(21)
        labeled = list(seed_idx)
        pool = list(pool_idx)
        hit = -1
        while len(labeled) <= budget and pool:
            if (fit_knn(X[labeled], y[labeled]).predict(Xt) == yt).mean() >= target:
                hit = len(labeled)
                break
            model = fit_knn(X[labeled], y[labeled])
            if name == "entropy":
                loc = pick_entropy(model, X[pool], step)
            else:
                loc = list(rng.choice(len(pool), step, replace=False))
            labeled.extend(pool[i] for i in loc)
            drop = set(loc)
            pool = [p for j, p in enumerate(pool) if j not in drop]
        need[name] = hit
    return full_acc, need


def experiment_difficulty():
    print("\n" + "=" * 66)
    print("实验 C｜达到同一精度（0.95）所需标注量 vs 数据难度（kNN，预算 600）")
    print("=" * 66)
    out = {}
    for noise, tag in ((0.05, "容易"), (0.45, "困难")):
        full, need = labels_needed(noise, target=0.95)
        saved = (need["random"] - need["entropy"]) / need["random"] * 100.0
        out[tag] = dict(full=full, need=need, saved=saved)
        print("  %s(noise=%.2f) 全量精度=%.4f | 熵采样需 %d 条 / 随机需 %d 条 -> 省 %.1f%%"
              % (tag, noise, full, need["entropy"], need["random"], saved))
    full, need = labels_needed(0.45, target=0.97)
    print("  更噪声(noise=0.45, 目标 0.97) 全量精度=%.4f | 熵采样需 %s 条 / 随机在预算内 %s"
          % (full, need["entropy"], "达到" if need["random"] > 0 else "根本没达到"))
    return out, need


# ---------------------------------------------------------------- 断言
if __name__ == "__main__":
    a = experiment_outliers()
    b = experiment_imbalance()
    c, c_hard = experiment_difficulty()

    print("\n" + "=" * 66)
    print("断言（每条都能失败）")
    print("=" * 66)

    # A1 纯熵采样确实把预算压倒性地花在灰色样本上（而随机采样不会）
    assert a["entropy"]["junk"] > a["random"]["junk"] + 0.30, (a["entropy"]["junk"], a["random"]["junk"])
    print("[A1] OK 熵采样灰色占比 %.2f 远高于随机的 %.2f" % (a["entropy"]["junk"], a["random"]["junk"]))

    # A2 代价真实存在：少数类召回与整体精度双双落后于随机基线
    assert a["entropy"]["rec1"] < a["random"]["rec1"] - 0.05, (a["entropy"]["rec1"], a["random"]["rec1"])
    assert a["entropy"]["acc"] < a["random"]["acc"], (a["entropy"]["acc"], a["random"]["acc"])
    print("[A2] OK 熵采样少数类召回 %.4f < 随机 %.4f，精度 %.4f < %.4f"
          % (a["entropy"]["rec1"], a["random"]["rec1"], a["entropy"]["acc"], a["random"]["acc"]))

    # A3 换成代表性采样后，灰色样本占比回落（说明「选哪些点」是可控的，不是数据本身无解）
    assert a["diverse"]["junk"] < a["entropy"]["junk"] - 0.30, (a["diverse"]["junk"], a["entropy"]["junk"])
    print("[A3] OK 代表性采样把灰色占比从 %.2f 压到 %.2f" % (a["entropy"]["junk"], a["diverse"]["junk"]))

    # B1 不平衡下纯熵采样几乎选不到小类 -> 小类召回为 0
    assert b["entropy"]["rec"] < 0.20, b["entropy"]["rec"]
    assert b["entropy"]["nmin"] <= 2, b["entropy"]["nmin"]
    print("[B1] OK 熵采样只标到 %d 条小类，小类召回 %.4f" % (b["entropy"]["nmin"], b["entropy"]["rec"]))

    # B2 加入代表性项后小类被拉出来 -> 召回大幅抬升
    assert b["diverse"]["rec"] > b["entropy"]["rec"] + 0.50, (b["diverse"]["rec"], b["entropy"]["rec"])
    assert b["diverse"]["nmin"] > b["entropy"]["nmin"], (b["diverse"]["nmin"], b["entropy"]["nmin"])
    print("[B2] OK 代表性采样标到 %d 条小类，小类召回升到 %.4f"
          % (b["diverse"]["nmin"], b["diverse"]["rec"]))

    # C1 「省 80%」不是承诺：容易数据上省下的比例很窄，远达不到 80%
    assert c["容易"]["saved"] < 25.0, c["容易"]["saved"]
    assert abs(c["容易"]["saved"] - c["困难"]["saved"]) > 30.0, (c["容易"]["saved"], c["困难"]["saved"])
    print("[C1] OK 容易数据只省 %.1f%%（不是 80%%），困难数据省 %.1f%% —— 同一目标下差异 %0.1f 个百分点"
          % (c["容易"]["saved"], c["困难"]["saved"], abs(c["困难"]["saved"] - c["容易"]["saved"])))

    # C2 难度再上一档时，随机基线在预算内根本达不到目标 -> 「省下的比例」失去定义
    assert c_hard["random"] < 0, c_hard["random"]
    print("[C2] OK 目标 0.97/噪声 0.45 时随机采样在 600 条预算内未达目标（熵采样需 %d 条）" % c_hard["entropy"])

    print("\n[✓] Skill-Active-Learning-Annotation 测试通过")
```

## ④ 技能关联

- **前置（先会处理不平衡与评测口径）**：[[Skill-Class-Imbalance-Handling]]、[[Skill-Imbalanced-Data-Handling]]
- **延伸（拿标注去训下游并调参）**：[[Skill-AutoML-Pipeline-Design]]、[[Skill-Hyperparameter-Optimization]]
- **平行（同域相邻方法）**：[[Skill-Feature-Selection]]、[[Skill-Embedding-Fundamentals]]
- **可组合**：与 [[Skill-Class-Imbalance-Handling]] 组合可把「小类配额选样」与「不平衡训练策略」串成一条冷启动链路；代表性采样需要的样本表示可复用 [[Skill-Embedding-Fundamentals]] 的嵌入；采样效果一律按 [[Skill-Model-Evaluation-Metrics]] 的召回/精度口径评，不要只看整体精度——③ 里熵采样的整体精度只差 0.0234，但少数类召回差 0.0700。

## ⑤ 商业价值评估

**ROI 算式（口径与未验证项在下方）**

- 分母（一次性投入）：选样脚本 + 批次去冗余 + 小类配额 + 无效样本过滤的工程实现 ≈ 1 人 × 3 天 ≈ ¥0.7 万；每轮人工标注按单价计（下按 ¥1.2/条）。
- 分子（省下的标注）：VOC 池 20 万条 × ¥1.2/条 = 全量人工 ≈ ¥24.0 万。按 ③ 实测的省幅区间（容易场景 16.7% ~ 困难场景 84.8%）对应可省 **¥4.0 万 ~ ¥20.4 万**（24.0 × 0.167 ≈ 4.01 万、24.0 × 0.848 ≈ 20.35 万）。
- 口径说明：③ 的「省幅」定义是**达到同一测试精度所需标注条数之比**（(随机所需 − 熵采样所需) / 随机所需），不是业务上能省的人工费比例；人工还有质检与返工成本。
- 结论口径：真正可交付的不是「省 80%」这个数字，而是**把「到底省多少」变成可试跑测出来的量**；在 ③ 靶场上容易数据只省 16.7%，说明不试跑就承诺省幅一定失真。

**未验证项（本卡不承诺）**

1. 上述 ¥ 数字是**基于常见人力/标注单价的示意口径**，非本项目实测账单；实际以团队报价与质检成本为准。
2. ③ 是**合成靶场**（两个高斯 + 灰色带 / make_moons），用来演示判定规则，**不代表任何真实业务语料上的精度或省幅**。
3. 「省幅 16.7% ~ 84.8%」是**两个合成难度端点的实测值**，不是区间保证；换语料、换模型、换 K 值都会变，真实项目必须自己试跑。
4. 本卡只覆盖「选哪些样本去标」；无效样本过滤的规则、小类配额的具体比例、以及去冗余的候选倍数（本卡用 3k 思路但 ③ 里只实现了 farthest-first）都需要按业务单独标定。
5. 不平衡场景下 ③ 的结论依赖「冷启动种子里小类样本不典型」这一设定；若种子已含代表性小类样本，纯熵采样的表现会好转——本卡因此把「小类配额」列为必做项而不是可选项。

- 实施难度：⭐⭐（选样与去冗余实现不难，难在难度未知时无法预知省幅、以及无效样本边界要人来定）
- 优先级：⭐⭐⭐（标注成本是母婴 VOC 打标与属性抽取的共同瓶颈，且失败模式是「花更多钱、学得更差」）
- 评估依据：③ 靶场实测——灰色样本预算占比 0.82 vs 0.35（随机）、少数类召回 0.8550 vs 0.9250、整体精度 0.9483 vs 0.9717；小类召回 0.0000（只标到 2 条）→ 1.0000（代表性项标到 22 条）；同一 0.95 目标下省幅 16.7%（易）vs 84.8%（难），目标 0.97 时随机基线在 600 条预算内未达标。
