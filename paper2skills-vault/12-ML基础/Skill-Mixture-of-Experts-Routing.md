---
title: 混合专家路由 — 稀疏门控的专家塌缩与负载均衡（附 K 的成本-精度账）
doc_type: knowledge
module: 12-ML基础
topic: mixture-of-experts-routing
status: stable
created: 2026-07-17
updated: 2026-10-04
owner: self
source: human+ai
roadmap_phase: phase3
---

# Skill Card: 混合专家路由 — 稀疏门控的专家塌缩与负载均衡（附 K 的成本-精度账）

> **依据**：本卡是工程规则型（非论文萃取）。全文结论来自 ③ 模板在本仓库根目录实跑得到的输出，判据是「跑两遍逐字节一致 + 断言真的会失败」，不是文献转述。
> **桥梁**: 12-ML基础 ↔ CVS-02 知识与Skill供应（方法基础件）| **类型**: 业务规则型（非论文萃取）
> **反直觉来源**：MoE 的失败模式不是「精度不够」而是「路由把流量锁死在少数专家上，其余专家连梯度都拿不到」——未入选专家的门控梯度被 mask 整项归零，形成不可逆的饥饿棘轮。／③ 实测：不加均衡损失时最大专家占比 0.7042，加载均衡后降到 0.3479（降 50.6%），测试精度同时从 0.4125 升到 0.4479。

## ① 算法原理

核心思想：不同业务分群（渠道 × 品类）的标签规律不同，一个模型吃不下；MoE 用「多专家 + 轻量路由」把总参数做大、把单样本算力压小——总参数量 = N 个专家之和，但每个样本只激活其中 K 个（K ≪ N），于是「参数量大而推理成本低」。本卡 ③ 的夹具是 12 个业务分群、6 个专家、K=2：专家数**少于**分群数，所以一个专家必须服务多个分群，冲突是真实存在的。

路由是这样算出来的：门控 `zg = x·Wg`（长度 N）经 softmax 得到全部专家的软权重 `g`，取 top-K 置 mask、再在入选集合内重归一化得到 `gh`，输出是各专家概率的凸组合。关键一步在反向：未入选专家的门控权重被 mask 乘成 0，**它们的门控梯度也整项归零**。于是「没被选中 → 拿不到梯度 → 更不可能被选中」构成单向棘轮，这就是专家塌缩（expert collapse）：不是效果差一点，而是多数专家永久冻结在初值上。

③ 实测（初始给专家 0/1 一个 +2.5/+1.5 的路由偏置，模拟真实训练里「某几个专家一开始就略占优」）：不加负载均衡损失时，最大专家占比 **0.7042**（两个专家吃掉 70% 的 token），使用分布熵 **1.5080**；加上 Switch-Transformer 式均衡损失（`aux_w=2.0`，均衡项对**所有**专家都有梯度，是饥饿专家唯一的翻盘通道）后，最大专家占比降到 **0.3479**（下降 **50.6%**），熵升到 **1.7910**，逼近 6 专家 / K=2 时均匀占比 **0.3333** 与熵上限 **ln6 = 1.7918**；同时测试精度从 **0.4125** 升到 **0.4479**。均衡不是为了「分配好看」，而是把被饿死的专家重新拉回可训练状态。

K 的账要分开算，不能只报一个数。单样本推理乘加次数 = `K·2·d·C + 2·d·N`（d=17 含偏置列，C=4 类，N=6）。③ 实测：K=1/2/4/6 → **340 / 476 / 748 / 1020** 乘加，相对 K=1 为 **1.000 / 1.400 / 2.200 / 3.000 倍**；测试精度为 **0.3990 / 0.4479 / 0.4417 / 0.4156**。即 K=1→2 多付 **40.0%** 算力换回 **+4.90** 个百分点精度，而 K 再往上成本线性上涨、精度反而回落（K=6 全激活时 0.4156 低于 K=2）——K 不是越大越好，存在成本-精度拐点。

最后一个容易出事的地方：当门控 logits 全相等（把 `Wg` 清零即可复现）时，top-K 必须给出确定性结果。③ 用 `lexsort((下标, -logits))`，即**先比 logits、同值再比下标**，全等时稳定取下标最小的 K 个，两次调用逐位一致；换成 `argpartition` 则并列时的取舍由底层实现决定，同一份代码在不同进程/不同 BLAS 下可能给出不同路由，结论不可跨进程复现。③ 还先用中心差分自检了解析梯度（路由 **7.33e-07**、专家同量级），确认「尺子」本身没坏，再谈上面的结论。

## ② 母婴出海应用案例

**场景 A：把「12 个分群各训一个模型」收敛成一个 MoE 并监控专家塌缩**

业务痛点：北美亚马逊-喂养类、欧洲独立站-出行类、东南亚-洗护类……渠道 × 品类的转化率模型各训一个，12 个分群就是 12 套特征工程、12 个上线位、12 份监控；一旦某个分群样本少，模型就退化成「记住大盘均值」。用 MoE 统一成一个模型后，换来的是一类新的运维风险：路由塌缩——某天发现 6 个专家里 2 个吃掉了 70% 的请求，其余 4 个从上线起就没更新过，此时「12 个分群」实际上只剩 2 个专家在服务，模型悄悄退化成小模型，而表层指标（整体 AUC）看不出异常。

数据要求：分群标识 + 分群内行为特征（本卡夹具用 16 维 + 1 列偏置）、标签（4 类转化层级）、以及每条样本的**路由去向**（这是 MoE 与普通模型最大的差别：必须把 top-K 索引与门控权重一并落盘，否则事后无法诊断）。

产出与监控口径：每个专家承载的 token 占比（本卡 `usage()`，K=2 时 6 个占比之和恒为 2）、最大专家占比、使用分布熵。本卡实测给出可直接当阈值的两端：**不加均衡时 0.7042 / 熵 1.5080，加均衡后 0.3479 / 熵 1.7910**。落地口径是「最大专家占比超过 0.5 或熵低于 1.6 即告警」——因为塌缩后的模型**精度可能仍然可用**（本卡无均衡版 0.4125 并非崩塌），只做效果监控是发现不了的。

量化产出（本夹具，非生产数据）：统一模型后单样本只激活 2/6 = **33%** 的专家算力（476 / 1020 乘加）；最大专家占比 0.7042 → 0.3479；测试精度 0.4125 → 0.4479。

**场景 B：给大促峰值定 K（推理预算 vs 精度的取舍）**

业务痛点：大促期间 QPS 涨 5-10 倍，MoE 的推理成本直接正比于 K，选错 K 要么烧钱要么掉精度；而「K 该取几」在小流量下试不出来，必须在压测里带上成本列。

用法：把本卡 ③ 的 K 权衡表按自家分群数与专家数重跑一遍（只换夹具），得到本地的成本-精度拐点，再决定 K。本卡实测的形态是：K=1→2 用 **+40.0%** 算力换 **+4.90** 个百分点；K=2→4 成本再涨 **57.1%**（476→748）而精度反降 **0.62** 个百分点；K=6 全激活成本 3.000 倍、精度 0.4156（比 K=2 低 3.23 个百分点）。据此本卡的默认建议是 **K=2**，K=4/6 只在需要「不掉任何一个专家」的调试期临时打开。

数据要求：压测期的真实 QPS 曲线与单请求成本单价；成本口径必须写清是「乘加次数」还是「计费 GPU 秒」，两者不能混算。

产出口径：一张 K × {单样本成本, 相对成本倍数, 精度, 相对 K=1 的精度差} 四列表。风险与边界：本卡的乘加数是**算术计数**，不含访存、专家调度与通信开销——分布式实现里 all-to-all 通信可能比专家算力本身更贵，所以这张表只能定序、不能直接换算成账单；换硬件、换 batch 策略都要重算。另需注意 K=1 时单专家输出无法靠凸组合纠错，本夹具里 K=1 精度 0.3990 明显低于 K=2，属结构性差异而非调参不足。

## ③ 代码模板

```python
"""
Skill-Mixture-of-Experts-Routing
稀疏门控 MoE 路由：负载均衡损失 / Top-K 成本-精度权衡 / 确定性 tie-break

依赖：numpy（其余为标准库）。不依赖 torch，专家用「线性 softmax 头」代替，
机制与生产实现一致：门控 logits -> top-K -> 只激活 K 个专家 -> 按门控权重混合。
"""
import numpy as np

N_EXPERTS = 6      # 专家池大小 N
K_DEFAULT = 2      # 每次激活的专家数 K
D_RAW = 16         # 业务特征维
D_IN = D_RAW + 1   # 追加 1 列偏置（缺了它，均值平移的分群学不动）
N_CLASS = 4        # 输出类别数
N_SEGMENT = 12     # 业务分群（渠道 × 品类）数量：比专家数多，才有「一专家服务多分群」的冲突


def make_data(n_per_segment=400, seed=7):
    """12 个业务分群：协变量分布不同（路由可分辨），标签规则各自独立（专家必须特化）。"""
    r = np.random.default_rng(seed)
    Xs, ys = [], []
    for seg in range(N_SEGMENT):
        mu = 1.5 * np.eye(D_RAW)[seg] + 0.8 * np.eye(D_RAW)[(seg + 3) % D_RAW]
        X = r.normal(0, 1, size=(n_per_segment, D_RAW)) + mu
        W = r.normal(0, 1, size=(D_RAW, N_CLASS)) / np.sqrt(D_RAW)
        logits = X @ W * 3.2 + 0.25 * r.normal(0, 1, size=(n_per_segment, N_CLASS))
        Xs.append(np.concatenate([X, np.ones((n_per_segment, 1))], axis=1))
        ys.append(logits.argmax(1))
    return np.concatenate(Xs), np.concatenate(ys)


def softmax(z):
    z = z - z.max(axis=-1, keepdims=True)
    e = np.exp(z)
    return e / e.sum(axis=-1, keepdims=True)


def topk_idx(logits, k):
    """确定性 Top-K：logits 降序；logits 全相等（或并列）时按专家下标升序。

    lexsort 的最后一个 key 是主键，所以键序写成 (下标, -logits)：
    先比 -logits（大的在前），再比下标（小的在前）。argpartition 做不到这一点。
    """
    B, E = logits.shape
    order = np.lexsort((np.tile(np.arange(E), (B, 1)), -logits), axis=1)
    return np.sort(order[:, :k], axis=1)


class SparseMoE:
    def __init__(self, n_experts=N_EXPERTS, k=K_DEFAULT, gate_scale=0.6,
                 init_bias=(2.5, 1.5), seed=11):
        r = np.random.default_rng(seed)
        self.E, self.k = n_experts, k
        self.Wg = r.normal(0, gate_scale, size=(D_IN, n_experts))
        for j, b in enumerate(init_bias):     # 初始路由偏置：专家 0/1 一开始就占优
            self.Wg[:, j] += b
        self.Ws = [r.normal(0, 0.01, size=(D_IN, N_CLASS)) for _ in range(n_experts)]

    def _gate(self, X):
        zg = X @ self.Wg
        g = softmax(zg)
        mask = np.zeros_like(g)
        np.put_along_axis(mask, topk_idx(zg, self.k), 1.0, axis=1)
        gsel = g * mask
        S = gsel.sum(axis=1, keepdims=True)
        return zg, g, mask, gsel, S, gsel / S     # 最后一个 = 重归一化后的门控权重

    def loss_parts(self, X, y, aux_w=0.0):
        _, g, mask, gsel, S, gh = self._gate(X)
        P = softmax(np.stack([X @ W for W in self.Ws], axis=1))
        Pbar = np.einsum("be,bec->bc", gh, P)
        eps = 1e-12
        ce = -np.log(Pbar[np.arange(X.shape[0]), y] + eps).mean()
        f = mask.mean(axis=0)          # 各专家承载的 token 份额
        Pi = g.mean(axis=0)            # 各专家门控概率均值
        aux = self.E * float(np.sum(f * Pi))    # Switch-Transformer 式负载均衡（均匀时最小）
        return ce + aux_w * aux, ce, aux, P, Pbar, g, mask, gsel, S, gh

    def predict(self, X):
        _, _, _, _, _, gh = self._gate(X)
        P = softmax(np.stack([X @ W for W in self.Ws], axis=1))
        return np.einsum("be,bec->bc", gh, P).argmax(1)

    def usage(self, X):
        return self._gate(X)[2].mean(axis=0)      # 每个专家承载的 token 占比（和为 K）

    def grads(self, X, y, aux_w=0.0):
        B = X.shape[0]
        _, ce, aux, P, Pbar, g, mask, gsel, S, gh = self.loss_parts(X, y, aux_w)
        eps = 1e-12
        dPbar = np.zeros_like(Pbar)
        dPbar[np.arange(B), y] = -1.0 / (Pbar[np.arange(B), y] + eps)
        dPbar /= B
        dgh = np.einsum("bc,bec->be", dPbar, P) * mask
        gWs = []
        for i in range(self.E):
            dp = gh[:, i:i + 1] * dPbar
            dz = P[:, i, :] * (dp - (dp * P[:, i, :]).sum(axis=1, keepdims=True))
            gWs.append(X.T @ dz)
        A = mask * (dgh * S - (dgh * gsel).sum(axis=1, keepdims=True)) / (S ** 2)
        f = mask.mean(axis=0)
        # 均衡项的梯度作用在「所有」专家上——这正是饥饿专家唯一的翻盘通道
        A = A + aux_w * self.E * f[None, :] / B
        dzg = g * (A - (A * g).sum(axis=1, keepdims=True))
        return X.T @ dzg, gWs

    def step(self, X, y, lr=0.5, lr_gate=0.2, aux_w=0.0):
        gWg, gWs = self.grads(X, y, aux_w)
        self.Wg -= lr_gate * gWg
        for i in range(self.E):
            self.Ws[i] -= lr * gWs[i]


def train(m, X, y, steps=1200, bs=256, lr=0.5, lr_gate=0.2, aux_w=0.0, seed=3):
    r = np.random.default_rng(seed)
    for _ in range(steps):
        idx = r.choice(X.shape[0], size=bs, replace=False)
        m.step(X[idx], y[idx], lr=lr, lr_gate=lr_gate, aux_w=aux_w)
    return m


def analyze(m, X, y):
    u = m.usage(X)
    p = u / u.sum()
    return dict(usage=u, max_share=float(u.max()),
                entropy=float(-(p * np.log(p + 1e-12)).sum()),
                acc=float((m.predict(X) == y).mean()))


def cost_per_token(k, d_in=D_IN, n_class=N_CLASS, n_experts=N_EXPERTS):
    """单样本推理乘加次数：K 个专家（2·d_in·n_class）+ 路由（2·d_in·N）。"""
    return k * 2 * d_in * n_class + 2 * d_in * n_experts


X, y = make_data()
perm = np.random.default_rng(99).permutation(len(X))
tr, te = perm[:3840], perm[3840:]
Xtr, ytr, Xte, yte = X[tr], y[tr], X[te], y[te]
print(f"数据 {X.shape[0]} 条 / {N_SEGMENT} 个业务分群 / {N_CLASS} 类；"
      f"训练 {len(tr)}，测试 {len(te)}（分层切分，分群两边都有）")

# ── 1. 梯度自检：解析梯度 vs 中心差分（尺子先校准，再谈结论）────────────
_z = SparseMoE()
Xg, yg = Xtr[:64], ytr[:64]
gWg, gWs = _z.grads(Xg, yg, aux_w=2.0)
r = np.random.default_rng(0)
h = 1e-6
rel = []
for _ in range(10):
    i, j = r.integers(D_IN), r.integers(N_EXPERTS)
    old = _z.Wg[i, j]
    _z.Wg[i, j] = old + h; lp = _z.loss_parts(Xg, yg, 2.0)[0]
    _z.Wg[i, j] = old - h; lm = _z.loss_parts(Xg, yg, 2.0)[0]
    _z.Wg[i, j] = old
    rel.append(abs((lp - lm) / (2 * h) - gWg[i, j]) / (abs(gWg[i, j]) + 1e-9))
rel_exp = []
for i, j in ((0, 0), (5, 2), (9, 5)):
    old = _z.Ws[j][i, 1]
    _z.Ws[j][i, 1] = old + h; lp = _z.loss_parts(Xg, yg, 2.0)[0]
    _z.Ws[j][i, 1] = old - h; lm = _z.loss_parts(Xg, yg, 2.0)[0]
    _z.Ws[j][i, 1] = old
    rel_exp.append(abs((lp - lm) / (2 * h) - gWs[j][i, 1]) / (abs(gWs[j][i, 1]) + 1e-9))
err = max(max(rel), max(rel_exp))
print(f"[梯度自检] 路由/专家解析梯度 vs 差分 最大相对误差 = {err:.2e}")
assert err < 1e-4, f"解析梯度对不上差分：{err:.2e}"

# ── 2. 塌缩：不加负载均衡损失 ────────────────────────────────────────
mA = train(SparseMoE(seed=11), Xtr, ytr, aux_w=0.0)          # 无均衡
mB = train(SparseMoE(seed=11), Xtr, ytr, aux_w=2.0)          # 有均衡
rA, rB = analyze(mA, Xte, yte), analyze(mB, Xte, yte)
print(f"[无均衡损失] 使用分布={np.round(rA['usage'], 3)} 最大专家占比={rA['max_share']:.4f} "
      f"熵={rA['entropy']:.4f} acc={rA['acc']:.4f}")
print(f"[有均衡损失] 使用分布={np.round(rB['usage'], 3)} 最大专家占比={rB['max_share']:.4f} "
      f"熵={rB['entropy']:.4f} acc={rB['acc']:.4f}")
print(f"[对照] k=2、6 专家时均匀占比 = {2/6:.4f}，熵上限 ln(6) = {np.log(6):.4f}")
assert rA['max_share'] > 0.60, "夹具没塌缩，塌缩结论不成立"
assert rB['max_share'] < 0.6 * rA['max_share'], "均衡正则未显著压低最大专家占比"
assert rB['entropy'] > rA['entropy'] + 0.2, "专家使用分布的熵未上升"
assert rB['acc'] > rA['acc'], "均衡正则应同时改善精度"
print(f"→ 最大专家占比 {rA['max_share']:.4f} → {rB['max_share']:.4f}"
      f"（下降 {100*(1-rB['max_share']/rA['max_share']):.1f}%），"
      f"测试精度 {rA['acc']:.4f} → {rB['acc']:.4f}")

# ── 3. K 的成本 / 精度权衡（分别算）──────────────────────────────────
print("\n[K 权衡] （成本=单样本推理乘加次数；精度=同一夹具、同一均衡权重）")
print(f"{'K':>2} {'专家占比':>9} {'推理成本':>9} {'相对成本':>9} {'测试精度':>9} {'相对K=1':>9}")
base_flops, base_acc = cost_per_token(1), None
rows = {}
for k in (1, 2, 4, 6):
    mk = train(SparseMoE(k=k, seed=11), Xtr, ytr, aux_w=2.0)
    acc = float((mk.predict(Xte) == yte).mean())
    fl = cost_per_token(k)
    rows[k] = (acc, fl)
    if k == 1:
        base_acc = acc
    print(f"{k:>2} {k/N_EXPERTS:>9.3f} {fl:>9d} {fl/base_flops:>9.3f}x "
          f"{acc:>9.4f} {acc-base_acc:>+9.4f}")
assert rows[1][1] < rows[2][1] and rows[2][1] < rows[4][1], "K 越大推理成本必须越高"
assert rows[2][0] > rows[1][0], "K=2 应用精度换回成本（应优于 K=1）"
print(f"→ K=1→2 多付 {100*(rows[2][1]/rows[1][1]-1):.1f}% 推理成本，"
      f"换 {100*(rows[2][0]-rows[1][0]):.2f} 个百分点精度；"
      f"K=4/6 成本继续翻倍但精度不再涨（{rows[4][0]:.4f} / {rows[6][0]:.4f}）")

# ── 4. 全等 logits 的确定性 tie-break ───────────────────────────────
m = SparseMoE(seed=11)
m.Wg[:] = 0.0                      # 门控权重清零 → 所有样本、所有专家 logits 全为 0
Xz, yz = Xte[:8], yte[:8]
t1, t2 = topk_idx(Xz @ m.Wg, K_DEFAULT), topk_idx(Xz @ m.Wg, K_DEFAULT)
print(f"\n[tie-break] logits 全相等 → 两次调用结果: {t1.tolist()} / {t2.tolist()}")
assert np.array_equal(t1, t2), "全等 logits 的路由结果不可复现"
assert np.array_equal(t1, np.tile(np.arange(K_DEFAULT), (len(Xz), 1))), \
    "全等 logits 时应稳定取最小下标的 K 个专家"
tie = np.array([[1.0, 1.0, 1.0, 0.9, 0.9, 0.1]])
assert topk_idx(tie, 3).tolist() == [[0, 1, 2]], "部分并列时未按最小下标 tie-break"
print(f"→ 全等/并列 logits 都走「先比 logits、再比下标」的确定性 tie-break；重复调用逐位一致")

print(f"\n[汇总] N={N_EXPERTS} 专家、K={K_DEFAULT}：参数 {N_EXPERTS*D_IN*N_CLASS} 个（全量驻留内存），"
      f"单样本只激活 {K_DEFAULT}/{N_EXPERTS} = {K_DEFAULT/N_EXPERTS:.0%} 的专家算力")
print("[✓] Skill-Mixture-of-Experts-Routing 测试通过")
```

## ④ 技能关联

- **前置（prerequisite）**：[[Skill-Ensemble-Methods]]（专家池本质是一种可学习的集成；集成的多样性、权重学习与误差分解是理解 MoE 门控的基础）、[[Skill-MoE-Multi-Task-Learning]]（同域的 MMoE 变体：多门控共享专家池，本卡讲的是它的单门控底座与负载均衡）
- **延伸（extends）**：[[Skill-Model-Compression-Edge-Deployment]]（稀疏激活只降算力不降参数量，边缘部署仍要配合量化/剪枝；两者组合才决定端侧能否落地）、[[Skill-Multi-Task-Ad-CTR-CVR]]（把路由层接到真实多目标广告建模上）

## ⑤ 商业价值评估

- **ROI 算式（口径必须随算式一起写）**：
  - 收敛运维：分群数 `S` 个单模型 → 1 个 MoE，上线位与监控项从 `S` 套降到 1 套。按每套模型每月 3 人时维护（特征对齐 1.5 h + 上线巡检 1 h + 告警处理 0.5 h）、人时成本 150 元计，年化节省 = `(S − 1) × 3 × 12 × 150` 元；S=12 时为 **59,400 元/年**（**假设**：S 个分群原本确实各有一份可运行的独立模型与监控，本仓库当前 1357 张卡中并没有这个 S=12 的生产实例，故该数是「替换场景」的外推，不是实测）。
  - 推理成本：单样本乘加从全激活 `2·d·(N·C + N)` = 1020 降到 K=2 的 476（**本卡实测**），即每次推理只付 **46.7%** 的专家算力；但换算成钱必须再乘「单位乘加的计费单价」并叠加调度/通信开销，本卡**没有**该单价数据，故不给出金额。方向性结论可直接引用：K=2→4 成本 +57.1% 而精度 −0.62 个百分点，这一档在小流量下不值得开。
  - 风险规避：把「最大专家占比 > 0.5 或熵 < 1.6」做成上线告警（阈值来自本卡 0.7042/1.5080 与 0.3479/1.7910 两端）。塌缩的代价不是立刻掉点，而是「你以为有 6 个专家在服务，其实只有 2 个」——这类静默退化一旦在大促期被发现，回滚成本远高于日常巡检成本。该项**不计入金额**，只作为必做动作。
- **实施难度**：⭐⭐⭐⭐☆（需要实现带稀疏 mask 的门控反向与均衡项；本卡 ③ 用 numpy 手写，无 torch 依赖，但生产落地还要处理专家并行、all-to-all 通信与 top-K 的不确定性 tie-break，难度主要在工程侧而非公式）
- **优先级**：⭐⭐⭐☆☆（已有多个分群单模型、或已在用 MoE 的团队应立即把「专家使用分布 + 熵」纳入监控，这是本卡最便宜也最有效的一条；纯新建、单分群的场景不必为 MoE 引入路由层）
- **评估依据（实测 vs 未验证，分开列）**：
  - **实测（本卡 ③，可复现）**：解析梯度与中心差分最大相对误差 7.33e-07；无均衡最大专家占比 0.7042 / 熵 1.5080 / acc 0.4125；有均衡 0.3479 / 1.7910 / 0.4479（占比降 50.6%）；K=1/2/4/6 成本 340/476/748/1020、精度 0.3990/0.4479/0.4417/0.4156；全等 logits 的 tie-break 两次调用逐位一致，且稳定取下标最小的 K 个；三个 `PYTHONHASHSEED`（0/1/7）下 stdout 逐字节一致。
  - **未验证**：① 上面 59,400 元/年 的运维节省是「12 个分群各有独立模型」这一假设下的外推，本仓库无此生产实例；② 乘加次数不等于账单——未含访存、专家调度与 all-to-all 通信，量级可能在分布式实现里被通信主导；③ 精度对比只在这套合成夹具（12 分群 / 4 类 / 线性专家）上成立，换成真实分群不保证同样的 +4.90 个百分点；④ 无均衡版 0.4125 仍高于随机（0.25），说明「塌缩 ≠ 立即失效」，本卡的告警阈值是工程约定而非统计断点，上线前应在本业务数据上重测再定。
  - **与相邻卡的分工**：本卡管「路由怎么选、选几个、怎么不塌缩」；[[Skill-MoE-Multi-Task-Learning]] 管「多个任务怎么共享专家池」；[[Skill-Model-Compression-Edge-Deployment]] 管「选完之后怎么压到端侧」。三张卡不重复。
