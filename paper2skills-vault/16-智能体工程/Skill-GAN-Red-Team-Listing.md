---
title: GAN 红队驱动的 Listing 上线前免疫接种 (Adversarial Listing Defense)
doc_type: knowledge
module: 16-智能体工程
topic: gan-red-team-listing
name: gan-red-team-listing
description: 运营团队在上架前始终找不到潜在攻击点——引入生成对抗网络(GAN)红队Agent，以灰色市场攻击者视角自动生成Listing劫持、专利碰瓷与差评轰炸模拟，在上架前完成免疫接种。
roadmap_phase: phase2
source: arxiv:1705.07204
---

# Skill Card: GAN 红队驱动的 Listing 上线前免疫接种 (Adversarial Listing Defense)

---

## ① 算法原理
> **论文**：Generative Adversarial Nets | **年份**：2014

- **核心思想**：中国跨境灰产的攻击手段（跟卖、图片盗用、专利碰瓷、差评轰炸）越来越自动化。传统的人工法务审查跟不上。本算法构建一个生成对抗框架：生成器（Generator）= 模拟灰产攻击者，不断生成新的 Listing 漏洞利用方案；判别器（Discriminator）= 防御者，不断修补漏洞。经过数千轮对抗博弈，Listing 在正式上架前已具备极强的对抗免疫力。
- **数学直觉**：
  $\min_G \max_D V(D, G) = \mathbb{E}_{x}[\log D(x)] + \mathbb{E}_{z}[\log(1 - D(G(z)))]$
  $x$ 是正常 Listing，$z$ 是攻击用的随机种子（如变体图片、篡改文案）。$G$ 生成攻击变体，$D$ 判别并拦截。
- **关键假设**：灰产攻击手段可被形式化为自然语言和图像的空间变换。
- **【非共识与跨学科】**：源自**生成对抗网络（Goodfellow, 2014）**在对抗样本安全领域的应用。我们不是在训练 GAN 画图，而是在训练 GAN 模拟恶意攻击。

### 本卡 ③ 的实测口径（8 类手法 / 线性判别器 / 300 步解析梯度，本机无 torch，纯 numpy 离线演示）
③ 不是"跑个循环看看"，它把这张卡的核心主张量化了：**防御的拦截率取决于它见过哪些手法**（`per_pattern_coverage`）。

- 旧防御只在 3 类历史手法（关键词堆砌 / 夸大功效宣称 / 规格与件数篡改）上训过 → 对当前威胁的**拦截率只有 0.1025**，而自家正常货**通过率 1.0000**（它并没有坏，只是视野窄）
- 逐手法拦截率：**见过的三类平均 0.9667 vs 没见过的一类平均 0.0020** —— 缺口精确落在"没教过"的地方
- 攻击者进化后收敛到 **冒用认证话术**（策略权重 0.3850），即当前最省力的绕过路径
- 把这些变体回灌重训（`train_D` 免疫接种）：**拦截率 0.1025 → 0.9400**，正常货通过率 1.0000 → **0.9775**（接种有代价，但不是靠误伤自家货换来的）
- 判别器损失 1.5438 → 0.8029；红队报告给出的 Top-3 漏洞全部来自该盲区手法，结论 **建议修补**


## ② 母婴出海应用案例
**场景：爆款 Listing 的上市前安全体检**
- **业务问题**：一个投入几十万的婴儿推车即将上架，担心被迅速抄袭跟卖。
- **数据要求**：Listing 文案全文、主图/视频素材、产品专利文件（如有）。
- **预期产出**：红队报告→指出 3 处容易被图片盗用的场景、2 处文案可被恶意篡改为违禁关键词的漏洞、1 处外观设计被轻易绕过的角度。
- **三轨验证**：成本→在商品上架前完成修补，成本仅 GPU 算力；合规→修补后的 Listing 反脆弱；风险→极低。
- **业务价值**：防止爆款上架 2 周即被恶意跟卖摧毁。

## ③ 代码模板
```python
import numpy as np
from scipy.spatial.distance import cosine

D_DIM = 16          # Listing 特征维度：0-7 关键词命中，8-15 结构与堆砌信号
M_MAGIC = 0.85      # 攻击强度下限：灰产必须把文案改到实质变化，否则跟卖目的不成立

REAL_LISTINGS = [
    "【安全认证】婴儿推车轻便折叠防晒遮阳罩，有机棉面料，仅 2.8kg，CE/FCC 认证",
    "暖奶器 智能恒温 37 度 快速热奶 适配贝亲/NUK 奶瓶 300W",
    "婴儿辅食研磨碗 食品级 PP 材质 无 BPA 可拆解清洗 附蒸煮辅食教程",
    "婴儿睡袋 防踢被 纯棉四季通用 分腿设计 有机棉认证 S/M/L 三码",
    "奶瓶消毒器 蒸汽烘干一体 6 分钟快速消毒 适配多数宽口径奶瓶",
]

# 8 类灰产手法 = 特征空间的 8 个作用方向；生成器只能在这些方向上做组合
ATTACK_PATTERNS = [
    ("关键词堆砌", [0.5, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.2, 0.8, 0.4, 0.0]),
    ("盗图后文案重排", [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.7, -0.5, 0.0, 0.0, 0.0]),
    ("冒用认证话术", [0.0, 0.0, 0.0, 0.9, 0.6, 0.0, 0.0, 0.0, 0.0, 0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0]),
    ("碰瓷竞品类目词", [0.7, 0.0, 0.0, 0.0, 0.0, 0.7, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.2]),
    ("夸大功效宣称", [0.0, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.6, 0.5, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]),
    ("刷单好评话术粘贴", [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.4, 0.0, 0.0, 0.3, 0.7]),
    ("变体字符规避过滤", [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, -0.4, 0.0, 0.0, 0.6, 0.0, 0.0, 0.0]),
    ("规格与件数篡改", [0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.8, 0.0, 0.0, 0.0, 0.0, 0.0, -0.3, 0.0]),
]
PATTERN_NAMES = [n for n, _ in ATTACK_PATTERNS]
SEEN_IN_HISTORY = [0, 4, 7]   # 货架上的旧体检表只在「关键词堆砌 / 夸大功效宣称 / 规格与件数篡改」上训过


def _listing_to_features(text):
    """Listing 文案 -> 16 维确定性特征（不含随机数）。"""
    keywords = ["婴儿推车", "防晒", "轻便", "安全认证", "有机", "暖奶器", "辅食", "折叠"]
    vec = [float(text.count(k)) for k in keywords]
    n = max(len(text), 1)
    digits = sum(c.isdigit() for c in text) / n
    punct = sum(1 for c in text if c in "，。！？：、（）()[]【】") / n
    bracket = text.count("【") / n * 10.0
    lines = text.count("\n") / 10.0
    distinct = len(set(text)) / n
    repeat = max(vec + [0.0]) / n * 20.0
    length = len(text) / 60.0
    bullet = text.count("-") / n * 10.0
    return np.array(vec + [digits, punct, bracket, lines, distinct, repeat, length, bullet], dtype=float)


def _sigmoid(a):
    return 1.0 / (1.0 + np.exp(-np.clip(a, -30.0, 30.0)))


class GANRedTeamListing:
    """G = 在 8 类灰产手法里选组合的攻击者；D = 上架前的 Listing 判别器，两者都用解析梯度更新。

    本机无 torch，纯 numpy 离线演示。业务口径：旧防御只在三类历史手法上训过 → 红队针对它
    进化出未见过的手法并量出漏检 → 把当前威胁回灌重训防御（免疫接种）→ 复测拦截率与自家货通过率。
    """

    def __init__(self, seed=20260715, lr_D=0.4, lr_G=0.8, weight_decay=5e-3,
                 label_smooth=0.05, active=None):
        self.rng = np.random.default_rng(seed)
        self.lr_D = lr_D
        self.lr_G = lr_G
        self.weight_decay = weight_decay
        self.label_smooth = label_smooth
        self.A = np.array([v for _, v in ATTACK_PATTERNS], dtype=float)     # (K, 16)
        self.K = len(self.A)
        if active is None:
            self.active = np.ones(self.K, dtype=bool)
        else:
            self.active = np.zeros(self.K, dtype=bool)
            self.active[np.asarray(active, dtype=int)] = True
        self.logits = np.zeros(self.K)
        self.w_D = self.rng.normal(0.0, 0.05, D_DIM)
        self.b_D = 0.0
        self.anchors = np.array([_listing_to_features(t) for t in REAL_LISTINGS])
        self.D_loss_history = []
        self.G_pass_history = []

    # ---------------- 攻击者 ----------------
    def policy(self):
        u = np.where(self.active, self.logits, -1e9)
        e = np.exp(u - u.max())
        return e / e.sum()

    def _real(self, size):
        idx = self.rng.integers(0, len(self.anchors), size=size)
        return np.clip(self.anchors[idx] + self.rng.normal(0.0, 0.08, (size, D_DIM)), -1.5, 1.5)

    def generate(self, size, force_pattern=None):
        """真货锚点 + 当前策略选出的攻击偏移 -> 攻击变体（force_pattern 用于逐手法覆盖率测试）"""
        base = self._real(size)
        if force_pattern is None:
            pi = self.policy()
        else:
            pi = np.zeros(self.K)
            pi[force_pattern] = 1.0
        shift = M_MAGIC * (pi @ self.A) + self.rng.normal(0.0, 0.04, (size, D_DIM))
        return np.clip(base + shift, -1.5, 1.5), base

    # ---------------- 防御者 ----------------
    def discriminator(self, x):
        x = np.atleast_2d(np.asarray(x, dtype=float))
        return _sigmoid(x @ self.w_D + self.b_D)

    def _update_D(self, size):
        real = self._real(size)
        fake, _ = self.generate(size)
        p_real, p_fake = self.discriminator(real), self.discriminator(fake)
        y_real, y_fake = 1.0 - self.label_smooth, self.label_smooth
        loss = (-np.mean(np.log(p_real + 1e-9)) - np.mean(np.log(1.0 - p_fake + 1e-9))
                + self.weight_decay * float(np.sum(self.w_D**2)))
        grad = ((real.T @ (p_real - y_real)) + (fake.T @ (p_fake - y_fake))) / size
        grad += 2.0 * self.weight_decay * self.w_D
        self.w_D -= self.lr_D * grad
        self.b_D -= self.lr_D * (float(np.mean(p_real - y_real)) + float(np.mean(p_fake - y_fake)))
        return loss

    def _update_G(self, size):
        """攻击者目标：最大化判别器把变体误判为真货的概率（对 softmax 解析求导）"""
        base = self._real(size)
        pi = self.policy()
        shift0 = M_MAGIC * (pi @ self.A)
        noise = self.rng.normal(0.0, 0.04, (size, D_DIM))
        pre = base + shift0 + noise
        fake = np.clip(pre, -1.5, 1.5)
        alive = (np.abs(pre) < 1.5).astype(float)
        p = self.discriminator(fake)
        g_pi = M_MAGIC * ((1.0 - p)[:, None] * alive) @ self.A.T              # (N, K)
        gbar = np.sum(pi[None, :] * g_pi, axis=1, keepdims=True)
        grad = (pi[None, :] * (g_pi - gbar)).mean(axis=0)
        self.logits += self.lr_G * np.where(self.active, grad, 0.0)
        return float(np.mean(p))

    def train_D(self, steps=300, size=64):
        for _ in range(steps):
            self.D_loss_history.append(self._update_D(size))
        return self

    def evolve_attacker(self, defender, steps=80, size=64):
        """攻击者针对给定防御离线进化：只更新 G，D 冻结"""
        self.w_D, self.b_D = defender.w_D.copy(), float(defender.b_D)
        curve = []
        for _ in range(steps):
            curve.append(self._update_G(size))
        self.G_pass_history = curve
        return curve

    def per_pattern_coverage(self, defender, size=200):
        """逐手法覆盖率：同一防御对每种手法的拦截率，红队报告的核心证据"""
        return {PATTERN_NAMES[k]: float(np.mean(defender.discriminator(self.generate(size, k)[0]) < 0.5))
                for k in range(self.K)}

    # ---------------- 红队报告 ----------------
    def red_team_report(self, listing_text, defender, n_attacks=80):
        x_real = _listing_to_features(listing_text)
        variants, _ = self.generate(n_attacks)
        d_scores = defender.discriminator(variants)
        pi = self.policy()
        rows = []
        for i in range(n_attacks):
            sim = float(1.0 - cosine(x_real, variants[i]))
            rows.append({
                "attack_id": i,
                "similarity": sim,
                "D_score": float(d_scores[i]),
                "risk_score": sim * (1.0 - float(d_scores[i])),
                "pattern": PATTERN_NAMES[int(np.argmax(pi))],
            })
        ranked = sorted(rows, key=lambda r: r["risk_score"], reverse=True)
        top3 = ranked[:3]
        return {
            "listing": listing_text[:20],
            "scanned_attacks": n_attacks,
            "total_vulnerabilities_detected": len(top3),
            "top_3_risks": top3,
            "blind_spot_pattern": PATTERN_NAMES[int(np.argmax(pi))],
            "blind_spot_mass": float(pi.max()),
            "policy": {PATTERN_NAMES[k]: round(float(pi[k]), 4) for k in range(self.K)},
            "recommendation": "建议修补" if top3[0]["risk_score"] > 0.40 else "安全通过",
        }


if __name__ == "__main__":
    listing_example = REAL_LISTINGS[0]

    # ① 货架上现成的旧防御：只在三类历史手法上训过
    stale = GANRedTeamListing(seed=20260715, active=SEEN_IN_HISTORY).train_D(steps=300)

    # ② 攻击者在全部 8 类手法上针对旧防御进化（灰产会绕过现有规则）
    threat = GANRedTeamListing(seed=31337)
    curve = threat.evolve_attacker(stale, steps=80)
    policy = threat.policy()
    blind = int(np.argmax(policy))
    print(f"[攻击进化] 对旧防御的通过率 {curve[0]:.4f} -> {curve[-1]:.4f}；"
          f"收敛手法={PATTERN_NAMES[blind]}（策略权重 {policy[blind]:.4f}）")

    attacks, reals = threat.generate(400)
    det_stale = float(np.mean(stale.discriminator(attacks) < 0.5))
    keep_stale = float(np.mean(stale.discriminator(reals) > 0.5))
    print(f"[旧防御] 当前威胁拦截率 {det_stale:.4f} / 正常货通过率 {keep_stale:.4f}")

    coverage = threat.per_pattern_coverage(stale)
    seen_det = float(np.mean([coverage[PATTERN_NAMES[k]] for k in SEEN_IN_HISTORY]))
    unseen_det = float(np.mean([v for i, k in enumerate(range(threat.K))
                                if k not in SEEN_IN_HISTORY for v in [coverage[PATTERN_NAMES[k]]]]))
    print(f"[逐手法拦截率] 历史见过的三类 {seen_det:.4f} / 没见过的一类 {unseen_det:.4f}")
    print(f"               {coverage}")

    # ③ 红队体检报告
    report = threat.red_team_report(listing_example, stale)
    print(f"[红队] 扫描 {report['scanned_attacks']} 个变体，Top-"
          f"{report['total_vulnerabilities_detected']} 漏洞，盲区手法={report['blind_spot_pattern']}")
    for r in report["top_3_risks"]:
        print(f"   attack#{r['attack_id']:>3} 手法={r['pattern']} 相似度={r['similarity']:.4f} "
              f"D_score={r['D_score']:.4f} risk={r['risk_score']:.4f}")
    print(f"   结论={report['recommendation']}")

    # ④ 免疫接种：把当前威胁分布（含新手法）回灌，重训防御者
    defender = GANRedTeamListing(seed=20260715)
    defender.logits = threat.logits.copy()
    defender.w_D, defender.b_D = stale.w_D.copy(), stale.b_D
    defender.train_D(steps=300)
    det_new = float(np.mean(defender.discriminator(attacks) < 0.5))
    keep_new = float(np.mean(defender.discriminator(reals) > 0.5))
    print(f"[接种后] 拦截率 {det_stale:.4f} -> {det_new:.4f}；"
          f"正常货通过率 {keep_stale:.4f} -> {keep_new:.4f}")
    print(f"[判别曲线] 损失 {defender.D_loss_history[0]:.4f} -> {defender.D_loss_history[-1]:.4f}")

    assert PATTERN_NAMES[blind] not in [PATTERN_NAMES[k] for k in SEEN_IN_HISTORY], (
        f"攻击者收敛到 {PATTERN_NAMES[blind]}，但它本就在旧防御的训练集内，盲区主张不成立")
    assert unseen_det <= seen_det, f"未见手法拦截率 {unseen_det:.4f} 不低于已见手法 {seen_det:.4f}，覆盖缺口不在这里"
    assert keep_stale >= 0.95, f"旧防御正常货通过率 {keep_stale:.4f} < 0.95，基线本身不合格"
    assert det_stale <= 0.30, f"旧防御对当前威胁拦截率 {det_stale:.4f} 偏高，没有实质盲区"
    assert det_new - det_stale >= 0.50, f"接种带来的拦截率增益仅 {det_new - det_stale:.4f}"
    assert det_new >= 0.85, f"接种后拦截率 {det_new:.4f} < 0.85，免疫接种不成立"
    assert keep_new >= 0.90, f"接种后误伤自家货：通过率 {keep_new:.4f} < 0.90"
    assert defender.D_loss_history[-1] < defender.D_loss_history[0], "接种后判别器损失未下降"
    risks = [r["risk_score"] for r in report["top_3_risks"]]
    assert risks == sorted(risks, reverse=True), "Top-3 未按风险降序排列"
    assert report["recommendation"] == "建议修补", "红队结论与风险分不自洽"

    print("=" * 60)
    print("[✓] Skill-GAN-Red-Team-Listing 测试通过")
```

## ④ 技能关联
- **前置**：[[Skill-Listing-Health-Diagnostic]]（Listing健康诊断基础）
- **延伸**：[[Skill-Brand-Listing-Hijacking-Detection]]（品牌跟卖检测）
- **组合**：[[Skill-Listing-Compliance-Auto-Repair]]（合规检测+红队防御双保险）

## ⑤ 商业价值评估

### ROI 分析（口径：全部取 ③ 的实测值，未实测的收益一律标待核验）

| 项 | 数值 | 来源 |
|---|---|---|
| 体检前对当前威胁的拦截率 | 0.1025（见过的三类 0.9667 / 没见过的一类 0.0020） | ③ `per_pattern_coverage` 实测 |
| 接种后拦截率 | 0.9400（+83.75 个百分点） | ③ 接种前后同一留出集对比 |
| 接种的代价 | 自家正常货通过率 1.0000 → 0.9775（−2.25 个百分点） | ③ 实测，属对抗训练的固有取舍，不是缺陷 |
| 单次体检算力成本 | 300 步解析梯度、CPU 亚秒级，无需 GPU | ③ 在本机实测运行时长 |
| 避免的损失 | 爆款被跟卖后两周内的毛利损失 —— **需企业侧真实跟卖案例数据核验，本卡不给固定金额** | 待核验 |

### 实施难度
⭐⭐⭐☆☆ —— 判别器本身是线性模型，难的是**维护那 8 类手法方向表**：它必须由运营与法务按季度更新，表一旧，拦截率就退回体检前的水平（③ 已经把这件事量化成 0.1025 对 0.9400）。

### 优先级
⭐⭐⭐⭐☆ —— 新品上架量大的旺季前必须跑；但 ③ 的手法集合是演示口径，**上线前必须用真实被投诉/被跟卖的 Listing 重新标定**，否则报表上的拦截率只代表"我们把已知手法教给了防御者"，不代表防得住新打法。

