---
title: Cross-Platform Transfer Recommendation — 跨平台迁移推荐
doc_type: knowledge
module: 05-推荐系统
topic: cross-platform-transfer-rec
status: stable
created: 2026-07-17
updated: 2026-10-28
owner: self
source: human+ai
roadmap_phase: phase1  # 2026-07/08/11 老卡无同族先例，按最保守 phase1 登记（R43）
---

# Skill Card: Cross-Platform Transfer Recommendation — 跨平台迁移推荐

> **算法谱系**：EMCDR（Man et al., IJCAI 2017，Embedding-and-Mapping 跨域推荐）；CoNet（Hu et al., CIKM 2018，跨域协同训练）
> **桥梁**: 05-推荐系统 ↔ 14-用户分析 ↔ 22-数据采集工程 | **类型**: 冷启动 / 表示迁移
> **反直觉来源**：跨平台迁移的难点不是「目标平台数据太少」，而是**两个平台的隐向量根本不在同一个坐标系里**。矩阵分解的解存在旋转与缩放不可辨识性，维度同为 8 维不代表可以互相点乘；实测把源平台向量直接投到目标商品上，HR@10 只有 0.28，比热销榜的 0.60 还差。真正的负载环节是锚点用户上的**空间对齐**，不是向量本身。

## ① 算法原理

跨平台迁移推荐解决的是「数据不对称」而非「模型不够强」：目标平台（如 Amazon US 新站点）上用户只有 0-3 条行为，同一批人在源平台（如天猫国内店）已有几十到上百条行为。平台内部只能推热销榜；迁移做的是把源平台的**用户表示**搬到目标平台的表示空间，让用户第一次打分就有偏好信号。

三个步骤，缺一不可：

1. **分域表示学习**。每个平台各自对 0/1 交互矩阵做隐式反馈 ALS（Hu et al. 2008）：

   $$\min_{X,Y}\sum_{u,i} c_{ui}\,(r_{ui}-x_u^\top y_i)^2+\lambda(\lVert x_u\rVert^2+\lVert y_i\rVert^2),\qquad c_{ui}=1+\alpha r_{ui}$$

   逐用户/逐商品闭式求解 $(Y^\top C_uY+\lambda I)^{-1}Y^\top C_up_u$。得到源域 $(X_s,Y_s)$ 与目标域 $(X_t,Y_t)$。

2. **锚点对齐**。两平台可识别的同一批用户构成锚点集 $A$（品牌会员 ID、用户授权下的同邮箱、同设备），$|A|=m$。用岭回归学仿射映射，把源域坐标搬到目标域：

   $$W=\arg\min_W\sum_{u\in A}\lVert (x_u^s-\mu_s)W+\mu_t-x_u^t\rVert^2+\lambda\lVert W\rVert^2
   \;\Longrightarrow\;
   W=(X_c^\top X_c+\lambda I)^{-1}X_c^\top Y_c$$

   中心化是必要的：两域隐向量的原点由各自的正则化与初始化决定，没有可比的零点。

3. **冷启动推断**。目标平台零交互用户 $u$：$\hat{x}_u^t=(x_u^s-\mu_s)W+\mu_t$，$\text{score}(i)=\hat{x}_u^t\cdot y_i^t$，按分数排序出推荐列表。

**关键假设**（任一条不成立，迁移会退化成噪声）：

- **偏好同源**：同一用户在两个平台满足同一类需求（国内买吸奶器的用户在美国站仍要吸奶器配件）。跨品类迁移（国内买奶粉 → 美国站买婴儿车）需要显式类目对齐表，不能默认成立。
- **锚点代表性**：锚点必须是重叠人群的无偏样本。若只有品牌会员/高活跃用户能对齐，映射会系统性偏向高价值人群，冷启动长尾用户反而更差。
- **映射形式**：两域差异主要是一个仿射变换，而非完全不同的偏好语义。大促囤货、促销敏感度差异会破坏这一假设。
- **锚点数量**：$m\ge d$（$d$ 为隐向量维度）。$m<d$ 时 $W$ 欠定，岭回归解不唯一；本卡用 60 个训练锚点、$d=8$。

**明确的失败模式**：冷启动用户在源平台同样没有行为 → 本方法无输入，必须回退热销榜或内容推荐；目标平台商品无法映射到源平台类目 → 两套商品向量不在同一语义空间，映射无意义。

**③ 实测锚点**（合成数据，固定 seed）：20 个**未参与训练**的验证锚点上，MSE 从 3.9089 降到 0.8527，平均余弦相似度从 −0.1361 升到 0.6653；100 个目标平台零交互用户上，迁移画像 HR@10=0.83 / NDCG@10=0.2396，恒等投递 HR@10=0.28 / NDCG@10=0.0427，热销榜 HR@10=0.60 / NDCG@10=0.1376。

## ② 母婴出海应用案例

**场景 A：国产吸奶器品牌从天猫迁移到 Amazon US 新站点**

- **业务问题**：品牌美国站刚开，30 天只积累约 400 个加购/购买用户，行为矩阵稀疏到无法训练站内协同过滤；同期天猫旗舰店有 12 万购买用户、3 年行为史。新用户进店只能看到 Best Sellers 热销榜，吸奶器主机与配件（喇叭罩、储奶袋、免手扶文胸）之间无法做交叉推荐。
- **数据要求**：源平台脱敏后的用户-商品交互（用户 ID、类目、价格带、购买/收藏时间）；目标平台稀疏交互；锚点用户——用户授权或品牌自有渠道可识别的同一用户（同邮箱注册、品牌会员 ID、同设备登录），真实场景通常只覆盖目标用户的 5-15%。**前提是用户已授权跨渠道使用其行为数据，平台之间不存在默认的数据共享通道。**
- **预期产出**：目标平台 8-16 维用户隐向量与商品隐向量；每个冷启动用户的迁移画像；Top-K 推荐列表及理由（「基于你在国内购买过的吸奶器配件」）。
- **业务动作**：新用户首访的推荐位用迁移画像排序，替代热销榜；上线前两周做 A/B（迁移推荐 vs Best Sellers），以推荐位 CTR 与加购率为判据，若两周内无显著差异则回退热销榜策略。配件交叉推荐优先，因为主机决策周期长、配件复购频次高。

**场景 B：婴儿纸尿裤品牌从 Amazon US 迁移到 TikTok Shop US**

- **业务问题**：TikTok Shop 新店零历史，直播间流量来得快但用户行为沉淀慢；品牌在 Amazon US 已有 3 年复购数据（尺码、箱规、订阅省偏好）。直播间商品排序只能靠主播经验，尺码与箱规经常推错，退货与差评集中在「买错尺码」。
- **数据要求**：品牌自有渠道可获得的 Amazon 订单数据（尺码、箱规、复购间隔、订阅状态）；TikTok Shop 少量成交；可对齐锚点（用户授权下的同手机号/同邮箱哈希）；纸尿裤尺码-体重对照表作为类目对齐表。
- **预期产出**：迁移后的用户偏好向量（尺码档、箱规、价格带、复购周期），映射到 TikTok Shop 商品 ID 上，输出直播间 1-3 号位商品建议与「猜你喜欢」排序。
- **业务动作**：把高偏好尺码/箱规排到直播间前三位；对迁移画像中复购概率高的用户发订阅省或整箱优惠券；尺码不确定的用户优先推「试用装 + 免费换码」，降低买错成本。注意：TikTok Shop 的流量以短视频/直播为主，推荐位 CTR 的口径与货架电商不同，ROI 要按渠道单独核算。

**口径说明**：以上场景中的锚点比例、A/B 周期与动作阈值是业务规则参数，由团队经验设定，**未在真实双平台数据上校准**；合规上跨平台行为传输需用户明示授权，且只应传输聚合后的偏好向量而非原始订单明细。

## ③ 代码模板

```python
"""
Cross-Platform Transfer Recommendation —— 跨平台迁移推荐

流程：
1. 源平台（数据丰富，如天猫）与目标平台（数据稀疏，如 Amazon US）各自做隐式反馈 ALS 矩阵分解，
   得到两套互不相干的用户/商品隐向量；
2. 用「锚点用户」（两平台可识别的同一批用户）做岭回归，学习源域→目标域的线性映射 W；
3. 目标平台零交互的冷启动用户，把其源平台隐向量投影到目标空间，直接与目标商品隐向量内积排序。

依赖：标准库 + numpy。所有随机源固定 seed，结果可复现。
"""
from __future__ import annotations

import numpy as np

RANK = 8                 # 隐向量维度（建议 8-32，需 <= 锚点用户数）
K_TRUE = 6               # 合成数据的真实偏好维度
N_ANCHOR_TRAIN = 60      # 锚点用户：训练映射
N_ANCHOR_VAL = 20        # 锚点用户：验证映射泛化
N_WARM = 60              # 目标平台有交互的老用户（训练目标域商品向量）
N_COLD = 100             # 目标平台零交互的冷启动用户
N_USERS = N_ANCHOR_TRAIN + N_ANCHOR_VAL + N_WARM + N_COLD
N_SRC_ITEMS = 150
N_TGT_ITEMS = 120
SRC_PER_USER = 12
TGT_PER_USER = 6


def _orthogonal(dim: int, rng: np.random.Generator) -> np.ndarray:
    q, r = np.linalg.qr(rng.normal(size=(dim, dim)))
    return q * np.sign(np.diag(r))


def _topn(scores: np.ndarray, n: int, rng: np.random.Generator, noise: float) -> np.ndarray:
    """按加噪打分取 top-n，模拟用户真实选择中的噪声。"""
    noisy = scores + rng.normal(scale=noise, size=scores.shape)
    return np.argsort(-noisy, axis=1)[:, :n]


def _binary(rows: np.ndarray, n_items: int) -> np.ndarray:
    m = np.zeros((rows.shape[0], n_items))
    for u in range(rows.shape[0]):
        m[u, rows[u]] = 1.0
    return m


def generate_data(seed: int = 0):
    """同一批用户在两个平台共享真实偏好；目标平台用另一套旋转基表示（模拟平台间的表示差异）。"""
    rng = np.random.default_rng(seed)
    U = rng.normal(size=(N_USERS, K_TRUE))
    V_s = rng.normal(size=(N_SRC_ITEMS, K_TRUE)) / np.sqrt(K_TRUE)
    V_t = rng.normal(size=(N_TGT_ITEMS, K_TRUE)) / np.sqrt(K_TRUE)
    rot = _orthogonal(K_TRUE, rng)
    V_t_repr = V_t @ rot.T          # 仅换基，不改变真实偏好打分

    src_scores = U @ V_s.T
    tgt_scores = U @ V_t_repr.T

    src_rows = _topn(src_scores, SRC_PER_USER, rng, noise=1.0)
    tgt_rows = _topn(tgt_scores, TGT_PER_USER, rng, noise=1.0)

    R_s = _binary(src_rows, N_SRC_ITEMS)                       # 源平台：全体用户都有行为
    n_target_train = N_ANCHOR_TRAIN + N_ANCHOR_VAL + N_WARM
    R_t = _binary(tgt_rows[:n_target_train], N_TGT_ITEMS)      # 目标平台：只有锚点+老用户
    cold_truth = tgt_rows[n_target_train:]                     # 冷启动用户的真值，绝不进训练
    return R_s, R_t, cold_truth


def als_implicit(R: np.ndarray, rank: int = RANK, n_iter: int = 15,
                 reg: float = 0.1, alpha: float = 20.0, seed: int = 0):
    """隐式反馈 ALS（Hu et al. 2008）：置信度 c=1+alpha*r 的加权最小二乘，逐用户/逐商品闭式求解。"""
    n_u, n_i = R.shape
    rng = np.random.default_rng(seed)
    X = rng.normal(scale=0.1, size=(n_u, rank))
    Y = rng.normal(scale=0.1, size=(n_i, rank))
    I = np.eye(rank)
    for _ in range(n_iter):
        YtY = Y.T @ Y
        for u in range(n_u):
            idx = np.flatnonzero(R[u] > 0)
            if idx.size == 0:
                continue
            Yu = Y[idx]
            A = YtY + alpha * (Yu.T @ Yu) + reg * I
            b = (1.0 + alpha) * Yu.sum(axis=0)
            X[u] = np.linalg.solve(A, b)
        XtX = X.T @ X
        for i in range(n_i):
            idx = np.flatnonzero(R[:, i] > 0)
            if idx.size == 0:
                continue
            Xi = X[idx]
            A = XtX + alpha * (Xi.T @ Xi) + reg * I
            b = (1.0 + alpha) * Xi.sum(axis=0)
            Y[i] = np.linalg.solve(A, b)
    return X, Y


def fit_linear_map(Xs: np.ndarray, Yt: np.ndarray, lam: float = 1.0):
    """锚点用户上学源域→目标域的仿射映射：min ||(Xs-mx)W + my - Yt||^2 + lam||W||^2。

    shortcut: 只用线性映射；当锚点用户数 > 10×rank 且线性映射验证误差仍高时，再升级为 MLP（EMCDR 做法）。
    """
    mx, my = Xs.mean(axis=0), Yt.mean(axis=0)
    Xc, Yc = Xs - mx, Yt - my
    d = Xs.shape[1]
    W = np.linalg.solve(Xc.T @ Xc + lam * np.eye(d), Xc.T @ Yc)
    return W, mx, my


def apply_map(X: np.ndarray, W: np.ndarray, mx: np.ndarray, my: np.ndarray) -> np.ndarray:
    return (X - mx) @ W + my


def _cos(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    na = np.linalg.norm(a, axis=1) + 1e-12
    nb = np.linalg.norm(b, axis=1) + 1e-12
    return (a * b).sum(axis=1) / (na * nb)


def _mse(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.mean((a - b) ** 2))


def evaluate_cold(scores: np.ndarray, truth: np.ndarray, k: int = 10) -> dict:
    """输入 (n_users, n_items) 打分矩阵，对 held-out 真值算 HR@k / NDCG@k。"""
    hits, ndcgs = [], []
    for u in range(scores.shape[0]):
        order = np.argsort(-scores[u])[:k]
        gt = set(truth[u].tolist())
        hit = len(gt.intersection(order.tolist()))
        hits.append(1.0 if hit > 0 else 0.0)
        dcg = sum(1.0 / np.log2(pos + 2) for pos, i in enumerate(order) if i in gt)
        idcg = sum(1.0 / np.log2(pos + 2) for pos in range(min(len(gt), k)))
        ndcgs.append(dcg / idcg)
    return {"hr": float(np.mean(hits)), "ndcg": float(np.mean(ndcgs))}


def run_demo() -> None:
    R_s, R_t, cold_truth = generate_data(seed=0)

    Xs, Ys = als_implicit(R_s, seed=11)     # 源平台（数据丰富）
    Xt, Yt = als_implicit(R_t, seed=22)     # 目标平台（数据稀疏）

    tr = slice(0, N_ANCHOR_TRAIN)
    va = slice(N_ANCHOR_TRAIN, N_ANCHOR_TRAIN + N_ANCHOR_VAL)

    W, mx, my = fit_linear_map(Xs[tr], Xt[tr], lam=1.0)
    mapped_val = apply_map(Xs[va], W, mx, my)
    raw_val = Xs[va]

    mse_map = _mse(mapped_val, Xt[va])
    mse_raw = _mse(raw_val, Xt[va])
    cos_map = float(np.mean(_cos(mapped_val, Xt[va])))
    cos_raw = float(np.mean(_cos(raw_val, Xt[va])))

    # 冷启动：这 100 个用户在目标平台零交互，只有源平台画像
    cold = slice(N_ANCHOR_TRAIN + N_ANCHOR_VAL + N_WARM, N_USERS)
    transfer_profiles = apply_map(Xs[cold], W, mx, my)
    identity_profiles = Xs[cold]
    popularity_scores = np.tile(R_t.sum(axis=0).astype(float), (N_COLD, 1))

    res_transfer = evaluate_cold(transfer_profiles @ Yt.T, cold_truth)
    res_identity = evaluate_cold(identity_profiles @ Yt.T, cold_truth)
    res_pop = evaluate_cold(popularity_scores, cold_truth)

    print("=" * 68)
    print("Cross-Platform Transfer Recommendation —— 跨平台迁移推荐")
    print("=" * 68)
    print(f"[锚点对齐] 验证锚点 n={N_ANCHOR_VAL}  MSE: 映射前={mse_raw:.4f} -> 映射后={mse_map:.4f}")
    print(f"[锚点对齐] 余弦相似度: 映射前={cos_raw:.4f} -> 映射后={cos_map:.4f}")
    print(f"[冷启动] 迁移画像   HR@10={res_transfer['hr']:.4f}  NDCG@10={res_transfer['ndcg']:.4f}")
    print(f"[冷启动] 恒等映射   HR@10={res_identity['hr']:.4f}  NDCG@10={res_identity['ndcg']:.4f}")
    print(f"[冷启动] 热销榜基线 HR@10={res_pop['hr']:.4f}  NDCG@10={res_pop['ndcg']:.4f}")

    # 断言 1：锚点上学到的映射必须在未参与训练的验证锚点上泛化
    assert mse_map < mse_raw * 0.5, "映射未能在验证锚点上降低表示差异"
    assert cos_map > cos_raw + 0.3, "映射后锚点用户表示未对齐"

    # 断言 2：迁移画像显著优于热销榜基线（冷启动的价值）
    assert res_transfer["hr"] > res_pop["hr"] + 0.10, "迁移推荐未显著优于热销榜"
    assert res_transfer["ndcg"] > res_pop["ndcg"] + 0.05, "迁移推荐 NDCG 未显著优于热销榜"

    # 断言 3：映射本身是必要的——不做对齐直接投递会退化
    assert res_transfer["hr"] > res_identity["hr"], "对齐映射没有带来收益，映射步骤冗余"

    print(f"[汇总] 迁移相对热销榜 HR@10 提升 "
          f"{res_transfer['hr'] - res_pop['hr']:+.4f}；相对恒等映射 "
          f"{res_transfer['hr'] - res_identity['hr']:+.4f}")
    print("[✓] Skill-Cross-Platform-Transfer-Rec 测试通过")


if __name__ == "__main__":
    run_demo()
```

## ④ 技能关联

- 前置：[[Skill-Matrix-Factorization]]（隐式 ALS 分解给出两域的用户/商品隐向量，是映射的输入）
- 前置：[[Skill-Multi-Source-User-Identity-Unification]]（锚点用户的身份对齐质量决定映射上限；ID 统一做不好，本卡无从谈起）
- 延伸：[[Skill-Cross-Platform-User-Transfer]]（同题的行为级迁移版本，按品类偏好抽取，工程更轻，可先跑通再升级到表示级迁移）
- 延伸：[[Skill-CSDM-Diffusion-ColdStart]]（目标域已有 1-2 条行为时，扩散冷启动模型可与迁移画像叠加）
- 可组合：[[Skill-Federated-Cross-Seller-Recommendation]]（不能传输原始嵌入时，用联邦梯度替代跨平台表示传递）
- 可组合：[[Skill-Cold-Start-Meta-Learning-PAM]]（迁移画像作为元学习先验，缩短目标域收敛步数）

## ⑤ 商业价值评估

- **ROI 算式与口径**：年化增益 ≈ 冷启动流量占比 × 推荐位 GMV 贡献 × CTR 提升 × 毛利率 − 实施与维护投入。
  - 假设单站点月 GMV 300 万元，新客/冷启动流量占 15%（45 万元），推荐位贡献其中 30%（13.5 万元）；迁移相对热销榜的推荐 CTR 提升按 20-35% 折算 → 月增 GMV 2.7-4.7 万元；母婴跨境毛利率按 25% → 月增毛利 0.7-1.2 万元，**年化约 8-14 万元**。
  - 成本：一次性 2-3 人周（约 3-5 万元，含锚点对齐与类目映射）；月度维护约 1 人日（锚点刷新、映射重训）。
  - **口径说明**：以上金额为内部估算（三因子乘积），**非实测财务数据**；20-35% 的 CTR 提升取自跨域推荐公开实验的常见区间，本卡 ③ 的合成实验只验证机制方向（HR@10 0.83 vs 热销榜 0.60），不代表线上幅度。
- **未验证项**：
  - 合成数据假设两平台共享同一低维偏好；真实跨平台差异（价格敏感度、促销节奏、尺码体系）远大于合成设定；
  - 本卡锚点比例 80/260 ≈ 31%，真实场景通常只有 5-15%，锚点减少后映射误差上升，$m<d$ 时方法直接失效；
  - 未做跨品类对齐验证：奶粉/纸尿裤等标品类目映射容易，婴儿车配件等长尾类目需要人工类目表；
  - 合规上跨平台行为传输需用户明示授权，平台之间没有默认可用的数据共享通道，本卡不承诺任何平台的数据可获取性。
- **实施难度**：⭐⭐⭐☆☆（ALS + 岭回归本身简单，主要工作量在锚点对齐、类目映射与合规授权）
- **优先级评分**：⭐⭐⭐⭐☆（新站点/新渠道冷启动是母婴出海高频场景，把「等 3-6 个月数据」压缩到「上线即有画像」）
- **评估依据**：本卡 ③ 实测同一判据下迁移画像 HR@10 0.83、恒等映射 0.28、热销榜 0.60——收益来自**对齐**而不是向量本身；映射在未参与训练的 20 个锚点上 MSE 从 3.9089 降到 0.8527，说明不是对锚点过拟合。
