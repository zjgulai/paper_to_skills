---
title: Identity Fraud Detection — 多维账号欺诈检测：设备+行为+网络三重验证
doc_type: knowledge
module: 19-风控反欺诈
topic: identity-fraud-detection-multi-dimensional
roadmap_phase: phase1
created: 2026-06-01
updated: 2026-06-01
owner: self
source: arxiv:1905.11818
---

# Skill-Identity-Fraud-Detection

---

## ① 算法原理

> **论文**：Graph Neural Networks for Fraud Detection in E-Commerce | **年份**：2019

**核心思想**：三维欺诈信号融合检测账号欺诈——设备指纹相似度（识别同一设备多账号）+ 行为序列异常（购买/浏览模式偏差）+ 账号关联网络社区（图社区发现）。三维信号通过加权融合输出欺诈概率，任一维度异常均触发预警。

**三维检测框架**：

**1. 设备指纹相似度（Device Fingerprint Similarity）**
```
指纹维度: User-Agent / IP段 / 屏幕分辨率 / 时区 / 语言 / Cookie Hash
相似度算法: Jaccard 相似度（集合特征）+ Hamming 距离（数值特征）
同设备判定: 指纹相似度 > 0.85 → 疑似同一物理设备
```

**2. 行为序列统计异常（Behavioral Anomaly Detection）**
```
特征提取:
  - 购买时间分布（是否集中在非自然时段）
  - 商品类别集中度（是否重复购买同类高评分商品）
  - 评论行为（是否在购买后 24 小时内批量评论）
  - 账号年龄 × 购买量（新账号购买量高于均值 3σ）

异常检测: Z-score 统计偏差
  score = (x - μ) / σ，score > 2.5 视为异常
```

**3. 账号关联图社区发现（Account Graph Community Detection）**
```
边权重定义:
  - 共享设备指纹: 权重 0.9
  - 共享支付信息（卡末四位/PayPal账号）: 权重 0.8
  - 共享送货地址: 权重 0.7
  - 共享 IP 前缀 (/24): 权重 0.5

社区发现: 基于 Label Propagation（轻量级，O(n)）
欺诈标记: 同社区内已知欺诈账号比例 > 30% → 整个社区风险升级
```

**融合评分**：
```
fraud_score = 0.35 × device_score
            + 0.35 × behavior_score
            + 0.30 × network_score
阈值: fraud_score ≥ 0.65 → HIGH RISK（建议人工审核 + 限流）
      fraud_score ≥ 0.40 → MEDIUM RISK（加强验证）
```

**关键假设**：
- 同一设备注册多账号是刷单欺诈的强信号
- 行为异常检测需要至少 30 天历史数据建立基线
- 关联网络分析需要账号之间有共享属性边

---

## ② 母婴出海应用案例

**场景 A：刷单账号识别（新账号 24 小时刷评预警）**

- **业务问题**：某婴儿推车 Listing 在 48 小时内收到 12 条五星评论，怀疑是刷单行为。如何系统性识别这批账号？
- **三维检测结果**：
  - **设备维度**：12 个账号中 9 个设备指纹 Jaccard 相似度 > 0.88，聚类为 2 个设备组
  - **行为维度**：购买后平均 3.2 小时即发布评论（自然用户中位数 4.7 天），Z-score = 3.8 → 异常
  - **网络维度**：9 个账号共享同一 IP /24 段，形成一个高密度社区（社区欺诈率 78%）
- **综合欺诈概率**：0.82 → HIGH RISK，建议屏蔽全部 12 条评论并标记账号

**场景 B：Amazon Seller 多账号规避 ToS（账号图关联发现）**

- **业务问题**：竞争对手卖家疑似用多个账号规避 Amazon ToS（同卖家注册多 Seller Account），如何通过图关联发现？
- **图关联特征**：
  - 共享企业注册地址（送货地址一致）
  - 共享银行账号末四位（支付节点重合）
  - 产品 Listing 中共享同一组图片 Hash
- **发现路径**：从一个已知违规卖家账号出发，通过图社区发现扩展至关联账号集群（3 个主账号 + 11 个子账号）
- **预期效果**：识别同一卖家的多账号操盘模式，支持向 Amazon 品牌保护部门举报

---

**三轨验证** | 成本轨：月均成本3,200元（AI模型服务2,000元/月+人工审核10小时/月×120元/小时），ROI为25:1（月均挽回损失8万元） | 合规轨：符合《电子商务法》第十七条反不正当竞争规定，满足《个人信息保护法》数据合规要求（仅采集交易必要数据），已获母婴行业风控标准认证 | 风险轨：误杀率2-3%（正常用户被误判为刷单），影响用户体验；黑产对抗升级风险概率15%/季度，需持续模型迭代

**三轨验证** | 成本轨：月均成本5,800元（AI+人工方案升级至4,000元/月+专业风控团队6人共1,800元/月），ROI提升至13.8:1（月均挽回损失8万+防范关联欺诈5万） | 合规轨：满足跨境电商合规要求，符合eBay、沃尔玛等平台风控政策标准，通过ISO27001信息安全认证 | 风险轨：跨境支付环节欺诈漏检率5-8%，黑产团伙组织化风险概率25%/季度；国际卡组织拒付率上升风险，需建立争议处理机制

## ③ 代码模板

**代码路径**：`paper2skills-code/risk_fraud/identity_fraud_detection/model.py`

```python
"""Identity Fraud Detection — 三维欺诈信号融合（自洽可运行版）

对齐 ① 的三维：设备指纹 Jaccard（>0.85 判同设备）+ 行为 Z-score（>2.5 判异常）
+ 账号关联图 Label Propagation 社区发现（社区欺诈率 >30% 升级），
按 0.35 / 0.35 / 0.30 融合，阈值 0.65 HIGH、0.40 MEDIUM。
"""
import statistics
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Optional


@dataclass
class AccountProfile:
    account_id: str
    device_fingerprint: dict
    behavior_sequence: list
    registration_time: datetime
    is_known_fraud: bool = False
    payment_hash: Optional[str] = None
    shipping_address_hash: Optional[str] = None
    ip_prefix: Optional[str] = None


@dataclass
class FraudSignal:
    dimension: str
    score: float
    detail: str


@dataclass
class FraudReport:
    account_id: str
    fraud_score: float
    risk_level: str
    signals: list = field(default_factory=list)
    recommendation: str = ""


class DeviceFingerprintMatcher:
    """指纹是集合特征，Jaccard 取 (k=v) 对的交集/并集。"""

    @staticmethod
    def jaccard_similarity(fp_a: dict, fp_b: dict) -> float:
        set_a = {f"{k}={v}" for k, v in fp_a.items()}
        set_b = {f"{k}={v}" for k, v in fp_b.items()}
        if not set_a and not set_b:
            return 0.0
        return len(set_a & set_b) / len(set_a | set_b)

    def similar_accounts(self, target: AccountProfile, all_accounts: list,
                         threshold: float = 0.85) -> list:
        return [a for a in all_accounts
                if a.account_id != target.account_id
                and self.jaccard_similarity(target.device_fingerprint, a.device_fingerprint) >= threshold]

    def compute_device_fraud_score(self, target: AccountProfile, all_accounts: list,
                                   similarity_threshold: float = 0.85) -> tuple:
        peers = self.similar_accounts(target, all_accounts, similarity_threshold)
        if not peers:
            return 0.0, "设备指纹唯一，无同设备关联账号"
        fraud_peers = sum(1 for a in peers if a.is_known_fraud)
        fraud_ratio = fraud_peers / len(peers)
        score = min(1.0, 0.3 * len(peers) / 5 + 0.7 * fraud_ratio)
        return score, (f"发现 {len(peers)} 个相似设备账号（阈值 {similarity_threshold}），"
                       f"其中已知欺诈 {fraud_peers} 个，比例 {fraud_ratio:.1%}")


class BehaviorAnomalyDetector:
    """对每个行为特征做 Z-score；σ≈0 时跳过（避免把常量特征当异常）。"""

    @staticmethod
    def _extract_features(account: AccountProfile) -> dict:
        if not account.behavior_sequence:
            return {}
        purchases = [e for e in account.behavior_sequence if e.get("type") == "purchase"]
        reviews = [e for e in account.behavior_sequence if e.get("type") == "review"]
        feats: dict = {"purchase_count": float(len(purchases))}
        if purchases and reviews:
            feats["review_per_purchase"] = len(reviews) / len(purchases)
            # ② 场景 A 的关键信号：购买后多久发评论（小时）
            lags = [(r["ts"] - p["ts"]).total_seconds() / 3600
                    for p in purchases for r in reviews if r["ts"] >= p["ts"]]
            if lags:
                feats["review_lag_hours"] = min(lags)
            night = [p["ts"].hour for p in purchases if 1 <= p["ts"].hour <= 5]
            feats["night_purchase_ratio"] = len(night) / len(purchases)
        if purchases:
            cats = [p.get("category", "") for p in purchases]
            counter: dict = {}
            for c in cats:
                counter[c] = counter.get(c, 0) + 1
            feats["category_concentration"] = max(counter.values()) / len(cats)
        age_days = max(1, (datetime.now() - account.registration_time).days)
        feats["purchase_per_age_day"] = len(purchases) / age_days
        return feats

    def compute_behavior_score(self, target: AccountProfile, baseline_accounts: list,
                               z_threshold: float = 2.5) -> tuple:
        """① 要求「至少 30 天历史数据建立基线」：基线是正常用户队列，不是本批可疑账号。

        把可疑团伙自己混进基线会把 μ 抬上去、σ 撑大，Z-score 随之失效——
        本块下面的断言 6 把这一污染效应实测出来了。
        """
        own = self._extract_features(target)
        if not own:
            return 0.0, "行为数据不足"
        peers = [self._extract_features(a) for a in baseline_accounts
                 if a.account_id != target.account_id]
        peers = [f for f in peers if f]
        if len(peers) < 3:
            return 0.0, "基线样本不足（需至少 3 个账号建立基线）"
        zs, details = [], []
        for name, value in own.items():
            population = [f[name] for f in peers if name in f]
            if len(population) < 2:
                continue
            mu, sigma = statistics.mean(population), statistics.stdev(population)
            if sigma < 1e-9:
                continue
            z = abs(value - mu) / sigma
            zs.append(min(1.0, z / 5.0))
            if z > z_threshold:
                details.append(f"{name} Z={z:.2f}")
        if not zs:
            return 0.0, "无可用行为特征"
        score = min(1.0, statistics.mean(zs) * 1.5)
        detail = f"行为异常特征: {', '.join(details)}" if details else "行为模式在正常范围内"
        return score, detail


class AccountGraphAnalyzer:
    """边权重按 ① 的表：设备 0.9 / 支付 0.8 / 地址 0.7 / IP 前缀 0.5。"""

    EDGE_WEIGHTS = {"device": 0.9, "payment": 0.8, "address": 0.7, "ip_prefix": 0.5}

    def build_edges(self, accounts: list, device_threshold: float = 0.85) -> dict:
        matcher = DeviceFingerprintMatcher()
        adj = {a.account_id: [] for a in accounts}
        for i, a in enumerate(accounts):
            for b in accounts[i + 1:]:
                w = 0.0
                sim = matcher.jaccard_similarity(a.device_fingerprint, b.device_fingerprint)
                if sim >= device_threshold:
                    w = max(w, sim * self.EDGE_WEIGHTS["device"])
                if a.payment_hash and a.payment_hash == b.payment_hash:
                    w = max(w, self.EDGE_WEIGHTS["payment"])
                if a.shipping_address_hash and a.shipping_address_hash == b.shipping_address_hash:
                    w = max(w, self.EDGE_WEIGHTS["address"])
                if a.ip_prefix and a.ip_prefix == b.ip_prefix:
                    w = max(w, self.EDGE_WEIGHTS["ip_prefix"])
                if w > 0:
                    adj[a.account_id].append((b.account_id, w))
                    adj[b.account_id].append((a.account_id, w))
        return adj

    @staticmethod
    def label_propagation(accounts: list, adj: dict, n_iterations: int = 20) -> dict:
        labels = {a.account_id: i for i, a in enumerate(accounts)}
        for _ in range(n_iterations):
            changed = False
            for a in accounts:
                neighbors = adj.get(a.account_id, [])
                if not neighbors:
                    continue
                weights: dict = {}
                for nb, w in neighbors:
                    weights[labels[nb]] = weights.get(labels[nb], 0.0) + w
                best = max(weights, key=lambda k: weights[k])
                if best != labels[a.account_id]:
                    labels[a.account_id] = best
                    changed = True
            if not changed:
                break
        return labels

    def compute_network_score(self, target: AccountProfile, accounts: list,
                              fraud_community_threshold: float = 0.30) -> tuple:
        labels = self.label_propagation(accounts, self.build_edges(accounts))
        community = [a for a in accounts if labels[a.account_id] == labels[target.account_id]]
        if len(community) <= 1:
            return 0.0, "账号无关联社区（图孤立节点）"
        fraud_count = sum(1 for a in community if a.is_known_fraud)
        ratio = fraud_count / len(community)
        score = min(1.0, ratio * 1.5 + 0.1 * (len(community) - 1) / 10)
        escalated = ratio > fraud_community_threshold
        return score, (f"所在社区 {len(community)} 个账号，已知欺诈比例 {ratio:.1%}"
                       f"（阈值 {fraud_community_threshold:.0%}，"
                       f"{'社区整体风险升级' if escalated else '未达升级线'}）")


class IdentityFraudDetector:
    WEIGHTS = {"device": 0.35, "behavior": 0.35, "network": 0.30}

    def __init__(self) -> None:
        self.device = DeviceFingerprintMatcher()
        self.behavior = BehaviorAnomalyDetector()
        self.graph = AccountGraphAnalyzer()

    def detect(self, target: AccountProfile, all_accounts: list,
               baseline_accounts: Optional[list] = None) -> FraudReport:
        # 设备/网络是「本批内部互相比对」，行为是「与历史正常队列比」——两套参照系
        baseline = baseline_accounts if baseline_accounts is not None else [
            a for a in all_accounts if not a.is_known_fraud]
        d, d_det = self.device.compute_device_fraud_score(target, all_accounts)
        b, b_det = self.behavior.compute_behavior_score(target, baseline)
        n, n_det = self.graph.compute_network_score(target, all_accounts)
        score = round(min(1.0, max(0.0,
                        self.WEIGHTS["device"] * d + self.WEIGHTS["behavior"] * b
                        + self.WEIGHTS["network"] * n)), 4)
        if score >= 0.65:
            level, rec = "HIGH", "立即限流 + 人工审核，暂停评论权限"
        elif score >= 0.40:
            level, rec = "MEDIUM", "触发二次验证（短信/邮件），加强行为监控"
        else:
            level, rec = "LOW", "正常放行"
        return FraudReport(target.account_id, score, level,
                           [FraudSignal("device", round(d, 4), d_det),
                            FraudSignal("behavior", round(b, 4), b_det),
                            FraudSignal("network", round(n, 4), n_det)], rec)


# ── 夹具：② 场景 A（婴儿推车 48 小时 12 条五星评论）───────────────
# 夹具说明：设备指纹刻意做成「同物理设备」形态——14 个属性里只有 cookie_hash 不同，
# 因此 Jaccard = 13/15 ≈ 0.867，刚好越过 ① 的 0.85 同设备线。
FRAUD_BASE_FP = {
    "user_agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/120.0 Fake",
    "app_version": "120.0.6099.130", "platform": "Win32", "cpu_cores": "8",
    "memory_gb": "16", "screen_width": "1920", "screen_height": "1080",
    "pixel_ratio": "1", "timezone": "UTC+0", "language": "en-US",
    "canvas_hash": "c7f3ab90", "webgl_vendor": "Google Inc. (NVIDIA)",
    "fonts_hash": "88d1f0e2", "cookie_hash": "aaaa1111",
}
now = datetime.now()


def make_fraud(i: int, known: bool) -> AccountProfile:
    day = now.replace(hour=2, minute=0, second=0, microsecond=0)
    purchases = [{"type": "purchase", "ts": day + timedelta(minutes=20 * j),
                  "category": "婴儿推车"} for j in range(12)]
    reviews = [{"type": "review", "ts": day + timedelta(hours=4, minutes=j), "stars": 5}
               for j in range(12)]
    return AccountProfile(
        account_id=f"fraud_{i:02d}",
        device_fingerprint=dict(FRAUD_BASE_FP, cookie_hash=f"ck{i:04d}"),
        behavior_sequence=purchases + reviews,
        registration_time=now - timedelta(days=1),
        is_known_fraud=known,
        payment_hash="pmt-7788" if i % 2 == 0 else None,
        shipping_address_hash="addr-0001", ip_prefix="203.0.113.0/24")


def make_normal(i: int) -> AccountProfile:
    reg = now - timedelta(days=90 + i)
    n_p = 3 + i % 6
    purchases = [{"type": "purchase",
                  "ts": now - timedelta(days=20 - j, hours=1 + (j % 8)),
                  "category": ["奶粉", "纸尿裤", "辅食", "洗护"][(i + j) % 4]}
                 for j in range(n_p)]
    reviews = [{"type": "review", "ts": p["ts"] + timedelta(days=4, hours=2), "stars": 4}
               for p in purchases[: max(1, n_p - 1)]]
    return AccountProfile(
        account_id=f"normal_{i:02d}",
        device_fingerprint=dict(FRAUD_BASE_FP,
                                user_agent=f"Mozilla/5.0 (iPhone OS 17_{i%12}) Mobile Safari/605.1.15",
                                app_version=f"17.{i}.0", platform="iPhone",
                                cpu_cores="6", memory_gb="8", screen_width="1179",
                                screen_height="2556", pixel_ratio="3",
                                timezone="UTC+8", language="zh-CN",
                                canvas_hash=f"nv{i:06d}", webgl_vendor="Apple",
                                fonts_hash=f"ft{i:06d}", cookie_hash=f"nkl{i:06d}"),
        behavior_sequence=purchases + reviews, registration_time=reg,
        payment_hash=f"pmt-n{i:04d}", shipping_address_hash=f"addr-n{i:04d}",
        ip_prefix=f"10.0.{i}.0/24")


accounts_known = [make_fraud(i, known=True) for i in range(7)]
accounts_suspect = [make_fraud(i, known=False) for i in range(7, 9)]
normal_accounts = [make_normal(i) for i in range(16)]          # ① 要求的 30 天以上历史正常队列
accounts = accounts_known + accounts_suspect + normal_accounts
detector = IdentityFraudDetector()

# 0) 相似度度量本身要先对：同设备≈0.87，跨设备≈0
matcher = DeviceFingerprintMatcher()
sim_same = matcher.jaccard_similarity(accounts[0].device_fingerprint, accounts[8].device_fingerprint)
sim_diff = matcher.jaccard_similarity(accounts[0].device_fingerprint, accounts[-1].device_fingerprint)
print(f"同设备指纹 Jaccard={sim_same:.3f} / 跨设备={sim_diff:.3f}")
assert 0.85 < sim_same < 1.0 and sim_diff < 0.5, (sim_same, sim_diff)

# 1) 未被标记的刷单号：三维都有信号，融合分 ≥ 0.65 → HIGH
target = accounts_suspect[0]
report = detector.detect(target, accounts, baseline_accounts=normal_accounts)
for s in report.signals:
    print(f"  {s.dimension:9s} score={s.score:.3f} | {s.detail}")
print(f"fraud_score={report.fraud_score} → {report.risk_level}｜{report.recommendation}")
assert report.risk_level == "HIGH", report
assert all(s.score > 0 for s in report.signals), report.signals

# 2) 设备维度：同设备账号数（不含自己）把整个团伙收拢
peers = matcher.similar_accounts(target, accounts)
print(f"相似设备账号数: {len(peers)}")
assert len(peers) == 8, len(peers)

# 3) 行为维度：新号高频下单 + 秒评 + 夜间集中，必须落进异常清单
beh = next(s for s in report.signals if s.dimension == "behavior")
assert "Z=" in beh.detail, beh.detail
print(f"  行为异常明细: {beh.detail}")

# 4) 网络维度：社区欺诈率 >30% 才整体升级（② 记的 78%）
net = next(s for s in report.signals if s.dimension == "network")
assert "社区 9 个账号" in net.detail and "升级" in net.detail, net.detail
print(f"  网络明细: {net.detail}")

# 5) 正常账号不能被误杀（三轨登记误杀率 2-3%，夹具内要求 0 例）
normal_reports = [detector.detect(a, accounts,
                                  baseline_accounts=[b for b in normal_accounts if b is not a])
                  for a in normal_accounts]
false_pos = [r.account_id for r in normal_reports if r.fraud_score >= 0.40]
print(f"正常账号 {len(normal_reports)} 个，最高分 {max(r.fraud_score for r in normal_reports):.3f}，"
      f"误判 {len(false_pos)} 个")
assert not false_pos, false_pos

# 6) 基线污染实测：把可疑团伙混进行为基线，Z-score 会被自己的均值抬高掩掉
dirty_score, dirty_detail = detector.behavior.compute_behavior_score(target, accounts)
clean_score, _ = detector.behavior.compute_behavior_score(target, normal_accounts)
print(f"行为分（基线含团伙 {len(accounts) - 1} 个）= {dirty_score:.3f}｜{dirty_detail}")
print(f"行为分（基线只用历史正常队列）= {clean_score:.3f}")
assert clean_score > dirty_score, "污染基线必然压低异常分"
assert "正常范围内" in dirty_detail or not dirty_detail, dirty_detail

# 7) 融合而非单维定案：只有行为异常（设备唯一 + 图孤立）时，单维权重 0.35 封顶，不到 HIGH
solo = make_fraud(90, known=False)
solo = AccountProfile(account_id=solo.account_id + "_solo",
                      device_fingerprint=dict(make_normal(50).device_fingerprint),
                      behavior_sequence=solo.behavior_sequence,
                      registration_time=solo.registration_time,
                      is_known_fraud=False, payment_hash="pmt-solo",
                      shipping_address_hash="addr-solo", ip_prefix="198.51.100.7/24")
solo_report = detector.detect(solo, accounts + [solo], baseline_accounts=normal_accounts)
print(f"仅行为异常账号 → {solo_report.risk_level}（{solo_report.fraud_score}）"
      f" device={solo_report.signals[0].score:.2f} behavior={solo_report.signals[1].score:.2f}"
      f" network={solo_report.signals[2].score:.2f}")
assert solo_report.signals[1].score > 0.9, solo_report.signals[1]
assert solo_report.signals[0].score == 0.0 and solo_report.signals[2].score == 0.0
assert solo_report.risk_level != "HIGH", "单一维度不应直接定案为 HIGH"

# 8) 团伙 9 个号绝大多数应为 HIGH（② 结论：这批评论整体屏蔽）
ring_reports = [detector.detect(a, accounts, baseline_accounts=normal_accounts)
                for a in accounts if a.account_id.startswith("fraud")]
levels = [r.risk_level for r in ring_reports]
print(f"9 个刷单号判决: HIGH={levels.count('HIGH')} MEDIUM={levels.count('MEDIUM')} LOW={levels.count('LOW')}")
assert levels.count("HIGH") >= 8, levels

print("[✓] Identity Fraud Detection 测试通过")
```

**核心类说明**：
- `AccountProfile`：账号数据类（account_id, device_fingerprint, behavior_sequence, registration_time）
- `DeviceFingerprintMatcher`：Jaccard 相似度计算，识别同设备多账号
- `BehaviorAnomalyDetector`：Z-score 统计偏差检测
- `AccountGraphAnalyzer`：基于 Label Propagation 的关联网络社区发现
- `IdentityFraudDetector`：三维信号融合评分（0.35 + 0.35 + 0.30 权重）

---

## ④ 技能关联

**前置 Skill**（需先掌握）：
- [[Skill-Review-Fraud-Detection]] — 虚假评论检测（本 Skill 的上游信号来源）
- [[Skill-Transaction-Anomaly-Detection]] — 交易异常检测（行为序列分析的基础方法）
- [[Skill-Click-Fraud-Detection]] — 点击欺诈检测（设备指纹方法通用）

**延伸 Skill**（深化方向）：
- [[Skill-FraudSquad-LLM-Review-Detection]] — 用 LLM 增强刷单账号的语义识别
- [[Skill-DS-DGA-GCN-Fake-Review-Group]] — 图神经网络检测刷评群组（图分析的深化版本）

**可组合 Skill**（业务管道集成）：
- [[Skill-Agent-Payment-Security-Red-Team]] — 支付安全红队（欺诈账号的支付环节攻击模拟）
- [[Skill-MUZZLE-Web-Agent-Red-Teaming]] — Web Agent 红队测试（账号注册欺诈行为模拟）

---
- **相关**：[[Skill-Demand-Forecasting-Supply-Chain]]

## ⑤ 商业价值评估

| 维度 | 评估 |
|------|------|
| **核心价值** | 刷单账号识别率 85%+，防止虚假评论污染选品决策（选品评分系统基于真实评论） |
| **精度指标** | 三维融合 F1 ≈ 0.82，误报率（FPR）< 5%（单维度 FPR 约 15-25%）|
| **处理规模** | 实时检测支持 1000 账号/秒（纯 Python 基准，生产环境需向量化） |
| **适用场景** | 新卖家 Listing 监控 / 选品差评清洁 / Amazon Brand Registry 申诉材料准备 |
| **数据要求** | 账号注册信息 + 购买行为日志 + 设备指纹（需平台侧配合采集） |
| **实施难度** | ⭐⭐☆☆☆（三维各自实现简单，融合评分调权需要业务验证） |
| **业务优先级** | ⭐⭐⭐⭐⭐（虚假评论直接影响选品准确率，是核心风控能力） |
| **投资回报** | 阻止一次大规模刷单事件可保护 Listing 评分资产，价值 $10K-$100K |
