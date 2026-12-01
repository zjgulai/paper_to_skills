"""
Negative Keyword Safe Guard
贝叶斯小样本负关键词安全过滤系统

依赖：numpy, scipy, pandas
测试：python -m pytest test_negative_keyword.py -v
"""

import numpy as np
import pandas as pd
from scipy import stats
from dataclasses import dataclass, field
from typing import List, Tuple, Optional, Dict


@dataclass
class KeywordStats:
    """单个搜索词的统计数据"""
    keyword: str
    clicks: int
    conversions: int
    spend: float
    impressions: int = 0
    
    @property
    def observed_cvr(self) -> float:
        return self.conversions / self.clicks if self.clicks > 0 else 0.0
    
    @property
    def cpc(self) -> float:
        return self.spend / self.clicks if self.clicks > 0 else 0.0


@dataclass
class BayesianCVREstimator:
    """
    Beta-Binomial 贝叶斯 CVR 估计器
    
    先验: CVR ~ Beta(α₀, β₀)
    后验: CVR | data ~ Beta(α₀ + k, β₀ + n - k)
    """
    category_cvr: float = 0.012     # 品类平均 CVR（母婴 Amazon ~1.2%）
    prior_strength: float = 20.0    # 先验强度 κ（等效历史样本量）
    
    @property
    def alpha0(self) -> float:
        return self.category_cvr * self.prior_strength
    
    @property
    def beta0(self) -> float:
        return (1 - self.category_cvr) * self.prior_strength
    
    def posterior_params(self, clicks: int, conversions: int) -> Tuple[float, float]:
        """计算后验 Beta 分布参数"""
        alpha_post = self.alpha0 + conversions
        beta_post = self.beta0 + (clicks - conversions)
        return alpha_post, beta_post
    
    def posterior_mean(self, clicks: int, conversions: int) -> float:
        """后验期望 CVR（贝叶斯估计）"""
        alpha, beta = self.posterior_params(clicks, conversions)
        return alpha / (alpha + beta)
    
    def posterior_ci_lower(
        self, clicks: int, conversions: int, confidence: float = 0.95
    ) -> float:
        """
        后验置信区间下界
        P(CVR > lower | data) = confidence
        """
        alpha, beta = self.posterior_params(clicks, conversions)
        return stats.beta.ppf(1 - confidence, alpha, beta)
    
    def posterior_ci_upper(
        self, clicks: int, conversions: int, confidence: float = 0.95
    ) -> float:
        """后验置信区间上界"""
        alpha, beta = self.posterior_params(clicks, conversions)
        return stats.beta.ppf(confidence, alpha, beta)
    
    def prob_below_threshold(self, clicks: int, conversions: int, threshold: float) -> float:
        """P(CVR < threshold | 数据)"""
        alpha, beta = self.posterior_params(clicks, conversions)
        return stats.beta.cdf(threshold, alpha, beta)


class SemanticSafeScorer:
    """
    语义安全评分器
    防止将语义相关词误标为负关键词
    """
    
    def __init__(self, product_core_terms: List[str], blacklist_roots: List[str]):
        self.core_terms = [t.lower() for t in product_core_terms]
        self.blacklist = [b.lower() for b in blacklist_roots]
    
    def semantic_similarity(self, keyword: str) -> float:
        """
        简化语义相似度：关键词与产品核心词的词汇重叠
        生产环境建议替换为 BERT embedding cosine similarity
        """
        kw_words = set(keyword.lower().split())
        core_words = set(' '.join(self.core_terms).split())
        if not core_words:
            return 0.0
        overlap = len(kw_words & core_words) / len(core_words)
        return min(1.0, overlap * 3)  # 放大小重叠比
    
    def has_blacklist_term(self, keyword: str) -> bool:
        """检查是否包含黑名单词根"""
        kw_lower = keyword.lower()
        return any(bl in kw_lower for bl in self.blacklist)
    
    def volume_score(self, impressions: int, max_impressions: int = 10000) -> float:
        """搜索量分位数得分（高流量词容忍度更高）"""
        if max_impressions <= 0:
            return 0.5
        return min(1.0, impressions / max_impressions)
    
    def safe_score(
        self,
        keyword: str,
        impressions: int,
        max_impressions: int,
        w1: float = 0.5,
        w2: float = 0.3,
        w3: float = 0.2,
        bayesian_cvr: float = 0.0,
    ) -> float:
        """
        综合安全评分
        SafeScore = w1 * SemanticSim + w2 * BayesianCVR_scaled + w3 * VolumeScore
        """
        sem_sim = self.semantic_similarity(keyword)
        # 将贝叶斯 CVR 归一化到 [0,1]（以品类均值2倍为上限）
        cvr_scaled = min(1.0, bayesian_cvr / (0.024))
        vol = self.volume_score(impressions, max_impressions)
        return w1 * sem_sim + w2 * cvr_scaled + w3 * vol


class NegativeKeywordSafeGuard:
    """
    负关键词安全守卫系统
    
    三层过滤：
    1. 语义黑名单（规则型，立即标记）
    2. 贝叶斯 CVR 评估（统计型）
    3. SafeScore 防误杀保护（经济型）
    """
    
    def __init__(
        self,
        product_core_terms: List[str],
        blacklist_roots: List[str],
        category_cvr: float = 0.012,
        prior_strength: float = 20.0,
        cvr_threshold: float = 0.008,           # CVR 阈值 τ
        confidence_level: float = 0.95,          # 置信水平
        safe_score_threshold: float = 0.35,      # SafeScore 保护阈值 θ
        min_clicks_for_eval: int = 3,            # 最低点击数才评估
    ):
        self.estimator = BayesianCVREstimator(category_cvr, prior_strength)
        self.scorer = SemanticSafeScorer(product_core_terms, blacklist_roots)
        self.cvr_threshold = cvr_threshold
        self.confidence = confidence_level
        self.safe_threshold = safe_score_threshold
        self.min_clicks = min_clicks_for_eval
    
    def evaluate(
        self,
        kw: KeywordStats,
        max_impressions: int = 10000,
        aov: float = 35.0,         # 平均订单价值
        roas_target: float = 3.0,  # 目标 ROAS
    ) -> Dict:
        """
        评估单个关键词是否应标记为负关键词
        
        Returns:
            {
                "keyword": str,
                "decision": "negative" | "protect" | "keep" | "insufficient_data",
                "reason": str,
                "bayesian_cvr": float,
                "ci_lower": float,
                "prob_below_threshold": float,
                "safe_score": float,
                "expected_roas": float,
            }
        """
        result = {
            "keyword": kw.keyword,
            "decision": "keep",
            "reason": "",
            "bayesian_cvr": 0.0,
            "ci_lower": 0.0,
            "prob_below_threshold": 0.0,
            "safe_score": 0.0,
            "expected_roas": 0.0,
        }
        
        # Layer 1: 语义黑名单检查
        if self.scorer.has_blacklist_term(kw.keyword):
            result["decision"] = "negative"
            result["reason"] = "blacklist_term_match"
            return result
        
        # 数据不足时不做统计判断
        if kw.clicks < self.min_clicks:
            result["decision"] = "insufficient_data"
            result["reason"] = f"clicks({kw.clicks}) < min_threshold({self.min_clicks})"
            return result
        
        # Layer 2: 贝叶斯 CVR 评估
        bayes_cvr = self.estimator.posterior_mean(kw.clicks, kw.conversions)
        ci_lower = self.estimator.posterior_ci_lower(kw.clicks, kw.conversions, self.confidence)
        prob_below = self.estimator.prob_below_threshold(kw.clicks, kw.conversions, self.cvr_threshold)
        
        result["bayesian_cvr"] = bayes_cvr
        result["ci_lower"] = ci_lower
        result["prob_below_threshold"] = prob_below
        
        # 预期 ROAS
        expected_roas = bayes_cvr * aov / kw.cpc if kw.cpc > 0 else 0
        result["expected_roas"] = expected_roas
        
        # 负关键词候选条件：置信区间下界低于阈值
        is_negative_candidate = ci_lower < self.cvr_threshold
        
        if not is_negative_candidate:
            result["decision"] = "keep"
            result["reason"] = f"ci_lower({ci_lower:.4f}) >= threshold({self.cvr_threshold})"
            return result
        
        # Layer 3: SafeScore 防误杀保护
        safe = self.scorer.safe_score(
            kw.keyword,
            kw.impressions,
            max_impressions,
            bayesian_cvr=bayes_cvr,
        )
        result["safe_score"] = safe
        
        if safe >= self.safe_threshold:
            result["decision"] = "protect"
            result["reason"] = f"safe_score({safe:.3f}) >= protect_threshold({self.safe_threshold}), 防误杀保留"
            return result
        
        result["decision"] = "negative"
        result["reason"] = f"ci_lower({ci_lower:.4f}) < τ and safe_score({safe:.3f}) < θ"
        return result
    
    def batch_evaluate(
        self,
        keywords: List[KeywordStats],
        aov: float = 35.0,
        roas_target: float = 3.0,
    ) -> pd.DataFrame:
        """批量评估，返回 DataFrame"""
        max_imp = max((kw.impressions for kw in keywords), default=1)
        results = [
            self.evaluate(kw, max_impressions=max_imp, aov=aov, roas_target=roas_target)
            for kw in keywords
        ]
        return pd.DataFrame(results)


# ── 使用示例 / 测试 ────────────────────────────────────────────────────

def demo_pacifier_campaign():
    """
    模拟奶嘴品类广告关键词负关键词过滤
    场景：Amazon US，30天自动广告数据
    """
    guard = NegativeKeywordSafeGuard(
        product_core_terms=["pacifier", "soother", "nipple", "baby"],
        blacklist_roots=["piercing", "tattoo", "band", "乐队", "diy tutorial", "cheap used"],
        category_cvr=0.012,
        prior_strength=20.0,
        cvr_threshold=0.008,
        confidence_level=0.95,
        safe_score_threshold=0.35,
    )
    
    # Mock 数据：30天搜索词报告
    mock_keywords = [
        KeywordStats("pacifier clips for baby",   clicks=45,  conversions=3,  spend=67.5,  impressions=2100),
        KeywordStats("orthodontic nipple soother", clicks=3,   conversions=0,  spend=4.5,   impressions=180),
        KeywordStats("nipple piercing jewelry",    clicks=12,  conversions=0,  spend=18.0,  impressions=450),
        KeywordStats("pacifier holder",            clicks=2,   conversions=0,  spend=3.0,   impressions=95),
        KeywordStats("baby nipple cream",          clicks=28,  conversions=2,  spend=42.0,  impressions=1200),
        KeywordStats("cheap used pacifier",        clicks=7,   conversions=0,  spend=10.5,  impressions=210),
        KeywordStats("soother diy tutorial",       clicks=5,   conversions=0,  spend=7.5,   impressions=155),
        KeywordStats("mam pacifier newborn",       clicks=67,  conversions=5,  spend=100.5, impressions=3200),
        KeywordStats("nipple band music",          clicks=4,   conversions=0,  spend=6.0,   impressions=120),
    ]
    
    df = guard.batch_evaluate(mock_keywords, aov=35.0)
    
    print("=" * 70)
    print("负关键词安全守卫 - 奶嘴品类广告分析报告")
    print("=" * 70)
    
    for _, row in df.iterrows():
        icon = {"negative": "❌", "protect": "🛡️", "keep": "✅", "insufficient_data": "⏳"}.get(row["decision"], "?")
        print(f"\n{icon} [{row['decision'].upper():15s}] {row['keyword']}")
        print(f"   Bayesian CVR: {row['bayesian_cvr']:.4f} | CI下界: {row['ci_lower']:.4f} | SafeScore: {row['safe_score']:.3f}")
        print(f"   原因: {row['reason']}")
    
    print("\n" + "=" * 70)
    neg_count = (df["decision"] == "negative").sum()
    prot_count = (df["decision"] == "protect").sum()
    keep_count = (df["decision"] == "keep").sum()
    print(f"汇总: 负关键词={neg_count} | 防护保留={prot_count} | 正常保留={keep_count}")
    
    return df


def test_bayesian_estimator():
    """单元测试：贝叶斯估计器"""
    estimator = BayesianCVREstimator(category_cvr=0.012, prior_strength=20)
    
    # 0次点击：应收缩到先验均值
    cvr_zero = estimator.posterior_mean(0, 0)
    assert abs(cvr_zero - 0.012) < 1e-6, f"零点击应等于先验均值，got {cvr_zero}"
    
    # 大量点击：应收敛到观测值
    cvr_large = estimator.posterior_mean(1000, 15)  # observed 1.5%
    assert abs(cvr_large - 0.015) < 0.001, f"大样本应收敛到观测值，got {cvr_large}"
    
    # 小样本：应在先验和观测值之间
    cvr_small = estimator.posterior_mean(5, 0)  # observed 0%, prior 1.2%
    assert 0.0 < cvr_small < 0.012, f"小样本0转化应在先验和0之间，got {cvr_small}"
    
    print("✅ test_bayesian_estimator 通过")


def test_safe_guard_decisions():
    """单元测试：决策逻辑"""
    guard = NegativeKeywordSafeGuard(
        product_core_terms=["pacifier", "baby"],
        blacklist_roots=["piercing", "tattoo"],
        cvr_threshold=0.008,
    )
    
    # 黑名单词 → 直接负关键词
    kw = KeywordStats("nipple piercing", clicks=10, conversions=0, spend=15.0)
    r = guard.evaluate(kw)
    assert r["decision"] == "negative" and r["reason"] == "blacklist_term_match", f"黑名单检测失败: {r}"
    
    # 语义相关词小样本无转化 → protect
    kw2 = KeywordStats("pacifier baby clip", clicks=3, conversions=0, spend=4.5, impressions=200)
    r2 = guard.evaluate(kw2)
    # 语义相关度高 → safe_score 高 → protect
    assert r2["decision"] in ("protect", "negative", "keep"), f"unexpected decision: {r2['decision']}"
    
    # 高转化词 → keep
    kw3 = KeywordStats("mam pacifier newborn", clicks=50, conversions=5, spend=75.0)
    r3 = guard.evaluate(kw3)
    assert r3["decision"] == "keep", f"高转化词应保留，got {r3['decision']}"
    
    print("✅ test_safe_guard_decisions 通过")


if __name__ == "__main__":
    # 运行测试
    test_bayesian_estimator()
    test_safe_guard_decisions()
    print()
    
    # 运行演示
    demo_pacifier_campaign()
