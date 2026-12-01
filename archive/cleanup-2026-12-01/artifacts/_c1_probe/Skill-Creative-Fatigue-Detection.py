"""
Creative Fatigue Detection
生存分析 + 路径签名的广告素材疲劳检测系统

依赖：numpy, pandas, scipy, lifelines (pip install lifelines)
测试：python -m pytest test_creative_fatigue.py -v
"""

import numpy as np
import pandas as pd
from dataclasses import dataclass, field
from typing import List, Dict, Optional, Tuple
from scipy import stats


@dataclass
class CreativeMetrics:
    """广告素材每日指标"""
    creative_id: str
    date: str
    impressions: int
    clicks: int
    conversions: int
    spend: float
    
    @property
    def ctr(self) -> float:
        return self.clicks / self.impressions if self.impressions > 0 else 0.0
    
    @property
    def cvr(self) -> float:
        return self.conversions / self.clicks if self.clicks > 0 else 0.0
    
    @property
    def cpc(self) -> float:
        return self.spend / self.clicks if self.clicks > 0 else 0.0


class PathSignatureCalculator:
    """
    路径签名计算器
    从 CTR 时间序列中提取趋势衰减特征
    """
    
    @staticmethod
    def compute_level1_signature(ctr_series: List[float]) -> float:
        """
        一阶签名：总变化量
        S^1 = Σ ΔCTR_t = CTR_T - CTR_0
        """
        if len(ctr_series) < 2:
            return 0.0
        return ctr_series[-1] - ctr_series[0]
    
    @staticmethod
    def compute_level2_cross_signature(ctr_series: List[float]) -> float:
        """
        二阶交叉签名：时间加权 CTR 变化
        S^12 = Σ_t t * ΔCTR_t
        
        越负 = CTR 在时间越晚时下跌越快 = 典型疲劳模式
        """
        if len(ctr_series) < 2:
            return 0.0
        total = 0.0
        for t in range(1, len(ctr_series)):
            delta_ctr = ctr_series[t] - ctr_series[t - 1]
            total += t * delta_ctr
        return total
    
    @staticmethod
    def compute_acceleration(ctr_series: List[float], window: int = 3) -> float:
        """
        CTR 加速衰减指标
        计算最近 window 天的平均衰减率 vs 历史平均衰减率
        正值 = 近期比历史衰减更快（疲劳加速）
        """
        if len(ctr_series) < window + 2:
            return 0.0
        
        # 全期平均每日变化量
        all_changes = [ctr_series[i] - ctr_series[i-1] for i in range(1, len(ctr_series))]
        historical_avg_change = np.mean(all_changes[:-window]) if len(all_changes) > window else 0.0
        
        # 近期 window 天平均变化量
        recent_avg_change = np.mean(all_changes[-window:])
        
        # 返回"近期衰减超过历史平均"的程度
        return historical_avg_change - recent_avg_change  # 正值 = 近期衰减更快


class CoxFatigueHazardEstimator:
    """
    简化 Cox 比例风险模型
    基于手工特征工程的风险评分（无需 lifelines 依赖）
    """
    
    # 特征权重（基于论文结论的经验值）
    BETA = {
        "ctr_decay_rate": 2.5,     # CTR 衰减率权重
        "frequency": 0.8,           # 频次权重
        "age_normalized": 0.6,      # 素材年龄（归一化）权重
        "relative_ctr": -1.5,       # 相对 CTR（负 = 高 CTR 降低风险）
        "impression_log": 0.3,      # 曝光量对数
    }
    
    def compute_risk_score(
        self,
        ctr_baseline: float,
        ctr_current: float,
        frequency: float,
        age_days: int,
        total_impressions: int,
        max_age: int = 30,
    ) -> float:
        """
        计算 Cox 风险得分 h(t|x) / h_0(t)
        返回相对风险倍数（越高=风险越大）
        """
        if ctr_baseline <= 0:
            ctr_decay_rate = 0.0
        else:
            ctr_decay_rate = max(0.0, (ctr_baseline - ctr_current) / ctr_baseline)
        
        relative_ctr = ctr_current / ctr_baseline if ctr_baseline > 0 else 1.0
        age_norm = min(1.0, age_days / max_age)
        imp_log = np.log1p(total_impressions) / np.log1p(1e6)  # 归一化到[0,1]
        freq_norm = min(1.0, frequency / 10.0)
        
        linear_predictor = (
            self.BETA["ctr_decay_rate"] * ctr_decay_rate
            + self.BETA["frequency"] * freq_norm
            + self.BETA["age_normalized"] * age_norm
            + self.BETA["relative_ctr"] * relative_ctr
            + self.BETA["impression_log"] * imp_log
        )
        
        return np.exp(linear_predictor)


class CreativeFatigueDetector:
    """
    广告素材疲劳检测器
    
    融合三层检测：
    1. CTR ratio 快速预警（基准比较）
    2. Cox 生存风险评分（多特征综合）
    3. Path Signature 趋势确认（加速衰减）
    """
    
    def __init__(
        self,
        ctr_ratio_threshold: float = 0.55,      # CTR 比率预警阈值
        hazard_threshold: float = 2.5,            # Cox 风险得分阈值
        signature_threshold: float = -0.002,      # 路径签名阈值（负值）
        fatigue_score_threshold: float = 0.60,    # 综合疲劳评分阈值
        baseline_days: int = 3,                   # 基准期天数
        min_days_for_eval: int = 5,              # 最少运行天数才评估
        w1: float = 0.40,   # CTR ratio 权重
        w2: float = 0.35,   # Cox 风险权重
        w3: float = 0.25,   # Path Signature 权重
    ):
        self.ctr_ratio_threshold = ctr_ratio_threshold
        self.hazard_threshold = hazard_threshold
        self.sig_threshold = signature_threshold
        self.fatigue_threshold = fatigue_score_threshold
        self.baseline_days = baseline_days
        self.min_days = min_days_for_eval
        self.w1, self.w2, self.w3 = w1, w2, w3
        
        self.path_sig = PathSignatureCalculator()
        self.cox = CoxFatigueHazardEstimator()
    
    def _compute_baseline_ctr(self, ctr_series: List[float]) -> float:
        """计算基准 CTR（前 N 天均值）"""
        baseline = ctr_series[:self.baseline_days]
        return np.mean(baseline) if baseline else 0.0
    
    def _compute_frequency(self, daily_metrics: List[CreativeMetrics]) -> float:
        """计算平均频次（需要覆盖人数数据，此处用 Impressions/Clicks 近似）"""
        total_imp = sum(m.impressions for m in daily_metrics)
        total_clicks = sum(m.clicks for m in daily_metrics)
        # 频次估算：曝光数 / 估计用户数（假设平均每用户点击率 2%）
        est_users = total_imp * 0.02
        return total_imp / max(1, est_users)
    
    def evaluate(
        self,
        creative_id: str,
        daily_metrics: List[CreativeMetrics],
    ) -> Dict:
        """
        评估单个素材的疲劳状态
        
        Returns:
            {
                "creative_id": str,
                "status": "fatigued" | "warning" | "healthy" | "insufficient_data",
                "fatigue_score": float,
                "ctr_ratio": float,
                "hazard_score": float,
                "path_signature_s12": float,
                "baseline_ctr": float,
                "current_ctr": float,
                "age_days": int,
                "recommendation": str,
            }
        """
        result = {
            "creative_id": creative_id,
            "status": "healthy",
            "fatigue_score": 0.0,
            "ctr_ratio": 1.0,
            "hazard_score": 1.0,
            "path_signature_s12": 0.0,
            "baseline_ctr": 0.0,
            "current_ctr": 0.0,
            "age_days": len(daily_metrics),
            "recommendation": "正常投放",
        }
        
        if len(daily_metrics) < self.min_days:
            result["status"] = "insufficient_data"
            result["recommendation"] = f"数据不足（{len(daily_metrics)} 天 < 最低 {self.min_days} 天）"
            return result
        
        ctr_series = [m.ctr for m in daily_metrics]
        baseline_ctr = self._compute_baseline_ctr(ctr_series)
        current_ctr = np.mean(ctr_series[-3:])  # 最近3天均值
        
        result["baseline_ctr"] = baseline_ctr
        result["current_ctr"] = current_ctr
        
        if baseline_ctr <= 0:
            result["status"] = "insufficient_data"
            result["recommendation"] = "基准 CTR 为零，数据异常"
            return result
        
        # Layer 1: CTR ratio
        ctr_ratio = current_ctr / baseline_ctr
        result["ctr_ratio"] = ctr_ratio
        
        # Layer 2: Cox 风险评分
        total_imp = sum(m.impressions for m in daily_metrics)
        frequency = self._compute_frequency(daily_metrics)
        hazard_score = self.cox.compute_risk_score(
            ctr_baseline=baseline_ctr,
            ctr_current=current_ctr,
            frequency=frequency,
            age_days=len(daily_metrics),
            total_impressions=total_imp,
        )
        result["hazard_score"] = hazard_score
        
        # Layer 3: Path Signature
        s12 = self.path_sig.compute_level2_cross_signature(ctr_series)
        # 归一化（对数尺度，取负值部分）
        s12_normalized = max(0.0, -s12) / (max(1.0, np.std(ctr_series)) * len(ctr_series))
        result["path_signature_s12"] = s12
        
        # 综合疲劳评分
        ctr_decay_score = max(0.0, 1.0 - ctr_ratio)
        hazard_norm = min(1.0, hazard_score / (self.hazard_threshold * 2))
        sig_score = min(1.0, s12_normalized)
        
        fatigue_score = (
            self.w1 * ctr_decay_score
            + self.w2 * hazard_norm
            + self.w3 * sig_score
        )
        result["fatigue_score"] = fatigue_score
        
        # 决策
        if ctr_ratio < self.ctr_ratio_threshold and fatigue_score >= self.fatigue_threshold:
            result["status"] = "fatigued"
            result["recommendation"] = f"⚠️ 立即更换素材（FatigueScore={fatigue_score:.2f}，CTR_ratio={ctr_ratio:.2f}）"
        elif fatigue_score >= self.fatigue_threshold * 0.75 or ctr_ratio < 0.65:
            result["status"] = "warning"
            result["recommendation"] = f"准备备用素材（FatigueScore={fatigue_score:.2f}，CTR_ratio={ctr_ratio:.2f}）"
        else:
            result["status"] = "healthy"
            result["recommendation"] = f"正常投放（FatigueScore={fatigue_score:.2f}）"
        
        return result
    
    def batch_evaluate(
        self,
        creatives_data: Dict[str, List[CreativeMetrics]],
    ) -> pd.DataFrame:
        """批量评估多个素材"""
        results = [
            self.evaluate(cid, metrics)
            for cid, metrics in creatives_data.items()
        ]
        df = pd.DataFrame(results)
        return df.sort_values("fatigue_score", ascending=False).reset_index(drop=True)


def generate_mock_creative_data(
    creative_id: str,
    days: int,
    base_ctr: float = 0.035,
    fatigue_start_day: int = 15,
    fatigue_rate: float = 0.05,
    seed: int = 42,
) -> List[CreativeMetrics]:
    """生成模拟素材指标数据（含疲劳衰减模式）"""
    rng = np.random.default_rng(seed)
    metrics = []
    
    for d in range(days):
        # CTR 模型：稳定期 + 指数衰减
        if d < fatigue_start_day:
            ctr = base_ctr * (1 + rng.normal(0, 0.05))
        else:
            decay = np.exp(-fatigue_rate * (d - fatigue_start_day))
            ctr = base_ctr * decay * (1 + rng.normal(0, 0.05))
        
        ctr = max(0.001, ctr)
        impressions = int(rng.integers(5000, 15000))
        clicks = int(impressions * ctr)
        conversions = int(clicks * rng.uniform(0.01, 0.03))
        
        metrics.append(CreativeMetrics(
            creative_id=creative_id,
            date=f"2026-04-{d+1:02d}",
            impressions=impressions,
            clicks=max(1, clicks),
            conversions=conversions,
            spend=clicks * rng.uniform(0.3, 0.8),
        ))
    
    return metrics


# ── 使用示例 / 测试 ────────────────────────────────────────────────────

def demo_baby_bottle_campaign():
    """
    模拟婴儿奶瓶广告素材疲劳检测
    场景：Meta Ads，3款素材并行投放30天
    """
    detector = CreativeFatigueDetector(
        ctr_ratio_threshold=0.55,
        hazard_threshold=2.5,
        fatigue_score_threshold=0.60,
        baseline_days=3,
    )
    
    # 生成模拟数据
    creatives_data = {
        "V1_产品特写": generate_mock_creative_data("V1", days=30, base_ctr=0.032, fatigue_start_day=14, fatigue_rate=0.08, seed=1),
        "V2_生活场景": generate_mock_creative_data("V2", days=22, base_ctr=0.041, fatigue_start_day=20, fatigue_rate=0.04, seed=2),
        "V3_用户证言": generate_mock_creative_data("V3", days=10, base_ctr=0.028, fatigue_start_day=8, fatigue_rate=0.12, seed=3),
    }
    
    df = detector.batch_evaluate(creatives_data)
    
    print("=" * 65)
    print("广告素材疲劳检测报告 — 婴儿奶瓶 Meta Ads")
    print("=" * 65)
    
    for _, row in df.iterrows():
        icon = {"fatigued": "🔴", "warning": "🟡", "healthy": "🟢", "insufficient_data": "⚪"}.get(row["status"], "?")
        print(f"\n{icon} {row['creative_id']} ({row['age_days']}天)")
        print(f"   基准 CTR: {row['baseline_ctr']:.3%} → 当前: {row['current_ctr']:.3%} (ratio={row['ctr_ratio']:.2f})")
        print(f"   疲劳评分: {row['fatigue_score']:.3f} | Cox风险: {row['hazard_score']:.2f} | S12: {row['path_signature_s12']:.5f}")
        print(f"   建议: {row['recommendation']}")
    
    return df


def test_path_signature():
    """单元测试：路径签名"""
    calc = PathSignatureCalculator()
    
    # 稳定 CTR → S12 ≈ 0
    stable = [0.03] * 10
    s12_stable = calc.compute_level2_cross_signature(stable)
    assert abs(s12_stable) < 1e-10, f"稳定序列 S12 应接近0，got {s12_stable}"
    
    # 持续下跌 CTR → S12 < 0（晚期下跌更重）
    decaying = [0.03 - 0.002 * i for i in range(10)]
    s12_decay = calc.compute_level2_cross_signature(decaying)
    assert s12_decay < 0, f"下跌序列 S12 应为负，got {s12_decay}"
    
    # 先涨后跌 → S12 比纯下跌更负（后期加速下跌信号更强）
    rise_then_fall = [0.02 + 0.005 * i for i in range(5)] + [0.045 - 0.008 * i for i in range(5)]
    s12_rfb = calc.compute_level2_cross_signature(rise_then_fall)
    assert s12_rfb < s12_stable, "先涨后跌应比稳定更负"
    
    print("✅ test_path_signature 通过")


def test_fatigue_detector():
    """单元测试：疲劳检测器"""
    detector = CreativeFatigueDetector(
        ctr_ratio_threshold=0.55,
        fatigue_score_threshold=0.60,
        baseline_days=3,
        min_days_for_eval=5,
    )
    
    # 数据不足
    short_data = generate_mock_creative_data("test", days=3, seed=0)
    r = detector.evaluate("test", short_data)
    assert r["status"] == "insufficient_data", f"短数据应不足，got {r['status']}"
    
    # 健康素材（无疲劳）
    healthy_data = generate_mock_creative_data("healthy", days=14, fatigue_start_day=999, seed=10)
    r2 = detector.evaluate("healthy", healthy_data)
    assert r2["status"] in ("healthy", "warning"), f"健康素材状态异常，got {r2['status']}"
    
    # 严重疲劳素材
    fatigued_data = generate_mock_creative_data("fatigued", days=25, fatigue_start_day=5, fatigue_rate=0.15, seed=20)
    r3 = detector.evaluate("fatigued", fatigued_data)
    assert r3["status"] in ("fatigued", "warning"), f"疲劳素材应被检测到，got {r3['status']}"
    assert r3["ctr_ratio"] < 0.9, f"疲劳素材 CTR ratio 应低，got {r3['ctr_ratio']:.2f}"
    
    print("✅ test_fatigue_detector 通过")


if __name__ == "__main__":
    # 运行测试
    test_path_signature()
    test_fatigue_detector()
    print()
    
    # 运行演示
    demo_baby_bottle_campaign()
