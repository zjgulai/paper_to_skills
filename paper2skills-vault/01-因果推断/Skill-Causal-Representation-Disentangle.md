---
title: 因果解耦表示学习 — 解耦的判据是干预，不是指标
doc_type: knowledge
module: 01-因果推断
topic: causal-representation-disentangle
status: stable
created: 2026-07-17
updated: 2026-10-04
owner: self
source: human+ai
roadmap_phase: phase3
expert_seats:
  - AGT-035
expert_seats_source: "biz_map.role_fallback_agt（Round 39 派生：role_basis=confirmed 且 role_node 非 UNMAPPED；显式 expert_seats 优先，本批不覆盖）"
---

# Skill-Causal-Representation-Disentangle

> **依据**: Schölkopf et al. 2021（Towards Causal Representation Learning）与 von Kügelgen et al. 2022 的可识别性结论（线性混合 + 非高斯因子经白化后可用正交旋转解混）／**桥梁**: 01-因果推断 ↔ AD-07 效果评估（方法基础件）／**类型**: 业务规则型（非论文萃取）／**反直觉来源**: 「重构得好」与「解耦得好」是两件事 —— ③ 里纠缠表示与解耦表示的重构 R² 都是 1.0000，看着一样好；一个真实因子都没被解出来时指标照样不报警。／**③ 实测**: 干预串扰 纠缠 1.1921/5.1618/14.2417 → 解耦 0.0325/0.0100/0.0198；因子数设错 k=2 时重构仍有 0.9356 却漏掉一个因子；相关因子 rho=0.97 时对齐含糊度 0.9733、干预串扰回升 4.2497。

## ① 算法原理

标准表示学习（VAE、对比学习）学到的潜在向量 z 通常是**纠缠的**（entangled）：z 的每个维度同时编码多个语义，且对干预不稳定 —— 改变一个特征会影响其它特征的表示。**因果解耦表示学习**的目标是把 z 拆成互不影响的因果因子：每个潜在维度对应一个独立的生成因子。在线性可识别设定下，观测 $X = Z A^{\top}$，$A$ 可逆、因子 $Z$ 非高斯，做法是**白化**（去掉二阶相关）再用正交旋转最大化非高斯性，从而把因子恢复出来；而 PCA 给出的只是方差最大的方向，也就是**纠缠方向**。

本卡最想钉住的一句话是：**解耦的判据是干预，不是指标。** ③ 在因子独立、因子数正确（k=3）时实测：纠缠表示（PCA）与解耦表示（ICA）的重构 R² **都是 1.0000** —— 光看重构根本分不出谁好。做了干预实验（把某个因子整体 +1，看其它表示分量跟着位移多少，串扰比 = 其它位移 / 自身位移）才见分晓：PCA 的三个因子串扰是 **1.1921 / 5.1618 / 14.2417**，解耦后（ICA）只有 **0.0325 / 0.0100 / 0.0198**，相差 40 倍以上。也就是说，**一个从来没被解开的表示，在重构这门考试上可以拿满分**。

第二条：**解耦需要先知道有几个因子，而因子数只能来自业务。** ③ 把因子数设错（k=2 而真值 3）实测：重构 R² 仍有 **0.9356**、两个分量各自都能找到对口因子（0.60 与 0.73，不会触发任何报警），但**代言因子数只有 2** —— 被漏掉的那个真实因子被代言强度只有 **0.596**，任何针对它的干预都没有落点。所以「解几个因子」等价于「有哪几个可分别拨动的经营杠杆」，必须来自业务侧，不能靠「重构够好了」倒推。

第三条：**相关因子本身不可解耦。** ③ 构造两个高相关真实因子（rho=0.97）实测：重构仍是 **1.0000**，但一个分量同时强相关两个因子（对齐含糊度二/一比 **0.9733**），且有一个分量的最弱代言仅 **0.2297**；干预串扰回升到 **4.2497**（对比独立因子时的 0.03，差两个数量级）。此时正确做法是抛 `FACTORS_DEPENDENT` 告警、去补干预或环境标签，**不能拿「重构看起来干净」冒充解耦成功**。

## ② 母婴出海应用案例

### 场景 A：把「新品转化差」拆成可分别拨动的经营杠杆

**痛点**：新品冷启动期访客转化率掉，团队手上有价格、Listing 图文、评价情感、物流时效四条动作，但埋点里它们高度混在一起。用纠缠表示（PCA 那一类）读出来的因子，任何一次干预都会带动其它指标 —— 团队于是把相关当因果，改一个动全身却说不清是哪个起作用。

**做法**：把可分别干预的四个杠杆当成因子，走白化 + 正交旋转解混，再对每个因子做一次单杠杆干预实验，用串扰比验收（③ 的口径）。纠缠表示串扰在 1.19~14.24 量级（改价格把评价侧的分量也推走），解耦后压到 0.05 以下，才敢下「改这一个、预期动这么多」的结论。

**量化产出**：给出「可分别拨动的杠杆数」这一个硬数字（③ 里 k 对时 coverage=3、k 错时只有 2）；把「相关当因果」的错误干预挡在实验阶段，而不是等投放花完才发现。

### 场景 B：跨市场偏好迁移，以及相关因子必须告警

**痛点**：用美国站行为学到的偏好表示迁到德国站。真实数据里两个因子常常高相关（如价格敏感与促销响应），而高相关因子下解耦不可识别。若照着「重构很干净」就迁移，会把两件事当成一件事。

**做法**：迁移前先查对齐含糊度与最弱代言（③ 的 `ambiguity` / 最弱代言口径）。rho=0.97 时含糊度 0.9733、最弱代言 0.2297，③ 直接给出 `FACTORS_DEPENDENT` 告警 —— 团队据此判断「必须补干预实验或环境标签才能解耦」，而不是硬迁。

**量化产出**：把一个隐蔽失败从「迁移后效果不达标」提前到「迁移前就报出不可识别」，省掉一轮无效迁移与重训。

## ③ 代码模板

```python
"""Skill-Causal-Representation-Disentangle —— 解耦表示学习：干预才算数。

只依赖 numpy（无 torch）：线性混合 + 白化 + 正交旋转搜索，做一个可解析的小模型。
三条会让人「以为解耦成功」的错误，逐条用能失败的断言钉住：
  1) 指标好看 != 干预有效：重构 R^2 与对角优势分数都高，纠缠表示（PCA）照样
     在「改一个因子」时把位移串到别的因子；解耦后（ICA）串扰才掉下来。
  2) 解耦需要知道有几个因子：因子数设错（k=2 而真值 3）时重构 0.936 看着够好、
     每个分量都有对口因子，但有一个真实因子完全无人代言，针对它的干预无从下手。
  3) 相关因子本身不可解耦：两个高相关真实因子（rho=0.97）下，一个分量会同时
     强相关两个因子（二/一比 0.97），只能报 FACTORS_DEPENDENT，不能假装成功。
"""

import numpy as np

RNG = np.random.default_rng(42)          # 固定种子，禁 hash(str)
K_TRUE = 3
N = 4000
MIX = np.array([[1.0, 0.6, 0.2],
                [0.3, 1.1, 0.5],
                [0.2, 0.4, 1.3]])        # 固定混合矩阵（可逆）


def make_factors(n, k, rho=0.0):
    """非高斯（均匀）因子；rho>0 时让因子0与因子1高相关。"""
    z = RNG.uniform(-np.sqrt(3.0), np.sqrt(3.0), size=(n, k))
    if rho != 0.0:
        e = RNG.uniform(-np.sqrt(3.0), np.sqrt(3.0), size=(n, k))
        z[:, 1] = rho * z[:, 0] + np.sqrt(1.0 - rho ** 2) * e[:, 1]
    z = z - z.mean(axis=0)
    return z / z.std(axis=0)


def sym_pow(C, p):
    w, V = np.linalg.eigh(C)
    return V @ np.diag(np.clip(w, 1e-12, None) ** p) @ V.T


def whiten(X):
    mu = X.mean(axis=0)
    C = np.cov((X - mu).T)
    return mu, sym_pow(C, -0.5), sym_pow(C, 0.5)


def fit_pca(X, k):
    mu = X.mean(axis=0)
    w, V = np.linalg.eigh(np.cov((X - mu).T))
    return mu, V[:, np.argsort(-w)[:k]].T


def kurt_obj(S):
    S = (S - S.mean(axis=0)) / S.std(axis=0)
    return float(np.sum((np.mean(S ** 4, axis=0) - 3.0) ** 2))


def givens(k, i, j, theta):
    G = np.eye(k)
    c, s = np.cos(theta), np.sin(theta)
    G[i, i], G[j, j], G[i, j], G[j, i] = c, c, -s, s
    return G


def ica_rotation(Xw, passes=5, angles=361):
    """在正交群上用坐标上升最大化非高斯性，得到解混旋转 B（S = Xw @ B）。"""
    k = Xw.shape[1]
    B = np.eye(k)
    grid = np.linspace(-np.pi / 4, np.pi / 4, angles)
    for _ in range(passes):
        for i in range(k):
            for j in range(i + 1, k):
                best, best_th = -np.inf, 0.0
                for th in grid:
                    obj = kurt_obj(Xw @ (B @ givens(k, i, j, th)))
                    if obj > best:
                        best, best_th = obj, th
                B = B @ givens(k, i, j, best_th)
    return B


def r2(X, rec):
    return float(1.0 - np.sum((X - rec) ** 2) / np.sum((X - X.mean(axis=0)) ** 2))


def corr_mat(S, Z):
    return np.abs(np.corrcoef(S.T, Z.T)[:S.shape[1], S.shape[1]:])


def coverage(S, Z):
    """被代言到的真实因子个数（每个分量认领一个因子）。"""
    return int(len(set(np.argmax(corr_mat(S, Z), axis=1))))


def ambiguity(S, Z):
    """对角优势的二/一比：越大越说明一个分量同时挂在两个因子上。"""
    srt = np.sort(corr_mat(S, Z), axis=1)[:, ::-1]
    return float((srt[:, 1] / np.clip(srt[:, 0], 1e-9, None)).max()), float(srt[:, 0].min())


def crosstalk(rec_fn, j, base, delta=1.0):
    """改因子 j，看其它因子是否跟着动；返回串扰比 = 其它位移 / 自身位移。"""
    z1 = base.copy()
    z1[:, j] += delta
    step = rec_fn(z1) - rec_fn(base)
    own = np.abs(step[:, j]).sum()
    other = sum(np.abs(step[:, i]).sum() for i in range(step.shape[1]) if i != j)
    return float(other / max(own, 1e-12))


def run_demo():
    # ---- 场景 1：因子独立、因子数正确 ----
    Z_ind = make_factors(N, K_TRUE, rho=0.0)
    X_ind = Z_ind @ MIX.T
    mu_p, Vk = fit_pca(X_ind, K_TRUE)
    S_pca = (X_ind - mu_p) @ Vk.T
    rec_pca = S_pca @ Vk + mu_p
    mu_w, Wz, Cinv = whiten(X_ind)
    B_ica = ica_rotation((X_ind - mu_w) @ Wz)
    S_ica = ((X_ind - mu_w) @ Wz) @ B_ica
    rec_ica = S_ica @ (B_ica.T @ Cinv) + mu_w
    rep_pca = lambda Zz: ((Zz @ MIX.T) - mu_p) @ Vk.T
    rep_ica = lambda Zz: (((Zz @ MIX.T) - mu_w) @ Wz) @ B_ica

    ct_pca = [crosstalk(rep_pca, j, Z_ind) for j in range(K_TRUE)]
    ct_ica = [crosstalk(rep_ica, j, Z_ind) for j in range(K_TRUE)]
    print("== 场景 1：因子独立，因子数正确（k=3）==")
    print("重构 R^2: pca=%.4f  ica=%.4f" % (r2(X_ind, rec_pca), r2(X_ind, rec_ica)))
    print("干预串扰: pca=%s  ica=%s" % (np.round(ct_pca, 4).tolist(), np.round(ct_ica, 4).tolist()))
    assert r2(X_ind, rec_pca) > 0.99 and r2(X_ind, rec_ica) > 0.99
    assert min(ct_pca) > 0.5, ct_pca
    assert max(ct_ica) < 0.05, ct_ica
    assert min(ct_pca) > 10 * max(ct_ica), (ct_pca, ct_ica)
    assert coverage(S_ica, Z_ind) == K_TRUE

    # ---- 场景 2：因子数设错 ----
    K_WRONG = 2
    mu_p2, Vk2 = fit_pca(X_ind, K_WRONG)
    S_k2 = (X_ind - mu_p2) @ Vk2.T
    rec_k2 = S_k2 @ Vk2 + mu_p2
    per_comp = corr_mat(S_k2, Z_ind).max(axis=1)
    per_factor = corr_mat(S_k2, Z_ind).max(axis=0)
    print("\n== 场景 2：因子数设错（k=2，真实 3）==")
    print("重构 R^2=%.4f  有对口因子的分量数=%d/%d  代言因子数=%d"
          % (r2(X_ind, rec_k2), int((per_comp > 0.5).sum()), K_WRONG, coverage(S_k2, Z_ind)))
    print("每个真实因子被代言强度=%s" % np.round(per_factor, 4).tolist())
    assert r2(X_ind, rec_k2) > 0.80
    assert (per_comp > 0.5).all(), per_comp
    assert coverage(S_k2, Z_ind) == 2 < K_TRUE
    assert min(per_factor) < 0.80, per_factor

    # ---- 场景 3：相关因子 ----
    Z_cor = make_factors(N, K_TRUE, rho=0.97)
    X_cor = Z_cor @ MIX.T
    mu_w3, Wz3, Cinv3 = whiten(X_cor)
    B3 = ica_rotation((X_cor - mu_w3) @ Wz3)
    S3 = ((X_cor - mu_w3) @ Wz3) @ B3
    rec3 = S3 @ (B3.T @ Cinv3) + mu_w3
    rep3 = lambda Zz: (((Zz @ MIX.T) - mu_w3) @ Wz3) @ B3
    ct3 = [crosstalk(rep3, j, Z_cor) for j in range(K_TRUE)]
    amb3, weak3 = ambiguity(S3, Z_cor)
    amb_ind, _ = ambiguity(S_ica, Z_ind)
    print("\n== 场景 3：真实因子高相关（rho=0.97）==")
    print("重构 R^2=%.4f  对齐含糊度=%.4f  最弱代言=%.4f  干预串扰=%s"
          % (r2(X_cor, rec3), amb3, weak3, np.round(ct3, 4).tolist()))
    warning = ("FACTORS_DEPENDENT: 一个分量同时强相关两个因子（二/一比=%.2f），解耦不可识别"
               % amb3) if amb3 > 0.8 else None
    print("warning:", warning)
    assert r2(X_cor, rec3) > 0.99
    assert warning is not None and warning.startswith("FACTORS_DEPENDENT")
    assert amb3 > 0.8 and amb3 > 10 * amb_ind, (amb3, amb_ind)
    assert weak3 < 0.5, weak3
    assert max(ct3) > 0.2 and max(ct3) > 10 * max(ct_ica), (ct3, ct_ica)

    print("\n[✓] Skill-Causal-Representation-Disentangle 测试通过")


if __name__ == "__main__":
    run_demo()
```

## ④ 技能关联

- **前置（prerequisite）**：[[Skill-Embedding-Fundamentals]] —— 表示学习基础；本卡是「表示里哪些方向可分别干预」的下一步
- **前置（prerequisite）**：[[Skill-Causal-Representation-Learning]] —— 同族方法；那张卡讲环境不变的因果潜变量，本卡把「不变」收紧成「不串扰」
- **可组合（combinable）**：[[Skill-Causal-Discovery-PC-Algorithm]] —— 先有因果图结构（谁是谁的父节点），再谈因子级解耦才不空转
- **延伸（extends）**：[[Skill-Automated-Causal-Discovery]] —— 解耦给出因子后，可用自动因果发现把因子间的结构与方向补上
- **延伸（extends）**：[[Skill-Uplift-Modeling]] —— 解耦后的可分别干预因子，正好是增量建模的输入特征口径

## ⑤ 商业价值评估

- **ROI 算式（口径：以「可分别干预的经营杠杆数 × 单杠杆干预的边际收益」估）**：
  设可解耦杠杆数为 $m$（③ 场景 1 的口径下 $m=3$），单个杠杆一次干预的年化边际收益记为 $g$。
  纠缠表示下每次干预的串扰比在 1.19~14.24（③ 实测），意味着「改一个动全身」，
  单次错误归因造成的投放/库存损失按 $c=5\sim20$ 万元计、一年按 $n=2\sim5$ 次避免，
  则避免损失约 $n\times c\approx 10\sim100$ 万元/年；再叠加 $m$ 个杠杆可安全做单杠杆实验带来的增益 $\sum g$。
  合计口径 **¥10~100 万/年**（区间宽，因为 $n$ 与 $c$ 依赖具体业务，不可由本卡核验）。
- **未验证项**：① 真实埋点是否满足「线性可逆混合 + 因子非高斯」这两个可识别性前提（③ 用构造的均匀因子与固定矩阵，rho=0.97 是人为设定，不代表真实相关水平）；② 真实业务里高相关因子占比多少、能否补到干预/环境标签；③ 串扰从 >1 降到 <0.05 换算成 GMV/ROI 的换算系数未做实测；④ 因子数 $m$ 由业务认定，本卡只给了「数错就漏因子」的证据，未给选 $m$ 的判据。
- **实施难度**：⭐⭐⭐⭐☆（方法本身是线性代数，难在「把经营杠杆定义成可分别干预的因子」并设计能落地的单杠杆干预实验）
- **优先级**：⭐⭐⭐☆☆（是表示学习/归因类工作的方法基础件；决定「相关当因果」这类系统性错误能不能在上线前被拦住，但不直接产生单次决策收益）
- **依据**：Schölkopf et al. 2021 与 von Kügelgen et al. 2022 的可识别性结论给出方法边界；本卡全部数字来自 ③ 在 cwd=仓库根、`PYTHONPATH=.` 下的实测 stdout（三个 `PYTHONHASHSEED` 下逐字节一致），未引用外部实验值。
