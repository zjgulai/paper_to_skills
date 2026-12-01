"""
Market Signal Realtime Collection
整合 EventCast（事件感知信号强度） + RTTP（趋势冷启动检测）
输出：驱动 Skill-Adaptive-Crawl-Scheduling 的动态信号
"""

import math
import re
from dataclasses import dataclass, field
from datetime import date, datetime, timedelta
from typing import Dict, List, Optional, Tuple


# ── 数据结构 ────────────────────────────────────────────────────────────────

@dataclass
class BusinessEvent:
    """业务事件（EventCast 的输入单元）"""
    date: str                    # YYYY-MM-DD
    event_type: str              # "大促" / "节假日" / "flash_sale"
    categories: List[str]        # 受影响品类
    intensity: str               # "high" / "medium" / "low"
    description: str = ""

    @property
    def intensity_score(self) -> float:
        return {"high": 1.0, "medium": 0.6, "low": 0.3}.get(self.intensity, 0.3)


@dataclass
class SocialPost:
    """社交媒体帖子（RTTP 的输入单元）"""
    post_id: str
    content: str
    platform: str           # "tiktok" / "reddit" / "xiaohongshu"
    author_authority: float = 0.5     # 0-1，作者历史母婴内容可信度
    comment_count: int = 0
    like_count: int = 0
    share_count: int = 0
    timestamp: str = ""

    @property
    def engagement_strength(self) -> float:
        """深度参与 > 浅层参与（评论/分享权重高于点赞）"""
        score = (self.comment_count * 3.0 + self.share_count * 2.0 + self.like_count * 0.5)
        # 对数归一化，防止超级帖子垄断
        return min(1.0, math.log1p(score) / math.log1p(10000))


@dataclass
class TrendSignal:
    """趋势信号输出"""
    query: str
    trend_score: float
    source_post_id: str
    detected_at: str
    category_hints: List[str] = field(default_factory=list)

    @property
    def is_alert(self) -> bool:
        return self.trend_score >= 0.75


@dataclass
class CrawlFrequencySignal:
    """爬取频率信号（驱动 Skill-Adaptive-Crawl-Scheduling）"""
    date: str
    signal_strength: float      # 0-1
    recommended_interval_minutes: int
    reason: str

    @property
    def mode(self) -> str:
        if self.signal_strength >= 0.8:
            return "high_freq"   # 5-15 分钟
        elif self.signal_strength >= 0.5:
            return "mid_freq"    # 30 分钟
        return "low_freq"        # 120 分钟


# ── EventCast：事件感知信号强度计算 ────────────────────────────────────────

class EventCastSignalEngine:
    """
    EventCast 核心：将业务事件日历转换为爬取频率信号
    轻量化实现：用规则模拟 LLM 推理层（生产环境替换为真实 LLM API）
    """

    # 事件类型的预警窗口（提前多少天开始提升爬取频率）
    EVENT_LEAD_DAYS = {
        "大促": 5,      # 大促提前 5 天开始预热
        "黑五": 5,
        "prime_day": 5,
        "节假日": 3,
        "flash_sale": 1,
        "新品发布": 2,
        "default": 2,
    }

    # 信号强度随距离衰减的参数（Gaussian 衰减）
    DECAY_SIGMA = 2.0

    def __init__(self, events: List[BusinessEvent], target_categories: Optional[List[str]] = None):
        self.events = events
        self.target_categories = target_categories or []

    def _category_relevance(self, event: BusinessEvent) -> float:
        """事件与目标品类的相关性（0-1）"""
        if not self.target_categories or "all" in event.categories:
            return 1.0
        overlap = set(self.target_categories) & set(event.categories)
        return min(1.0, len(overlap) / max(1, len(self.target_categories)))

    def _gaussian_decay(self, days_to_event: int, lead_days: int) -> float:
        """
        基于距离事件天数的信号强度衰减
        - days_to_event < 0: 事件已过，信号迅速衰减
        - days_to_event = 0: 事件当天，强度最高
        - days_to_event > 0: 事件前，提前预热
        """
        if days_to_event < -2:      # 事件结束超过 2 天，信号归零
            return 0.0
        if days_to_event > lead_days:   # 未进入预警窗口
            return 0.0
        # Gaussian 衰减
        center = 0  # 事件当天强度最高
        sigma = self.DECAY_SIGMA
        return math.exp(-((days_to_event - center) ** 2) / (2 * sigma ** 2))

    def compute_signal(self, target_date: str) -> CrawlFrequencySignal:
        """
        计算目标日期的爬取频率信号强度

        Args:
            target_date: YYYY-MM-DD 格式的目标日期

        Returns:
            CrawlFrequencySignal 对象
        """
        td = date.fromisoformat(target_date)
        max_signal = 0.0
        best_reason = "无近期业务事件，使用低频模式"

        for event in self.events:
            ed = date.fromisoformat(event.date)
            days_delta = (ed - td).days   # 正数=未来，负数=过去

            lead_days = self.EVENT_LEAD_DAYS.get(event.event_type, self.EVENT_LEAD_DAYS["default"])
            decay = self._gaussian_decay(days_delta, lead_days)

            if decay <= 0:
                continue

            category_rel = self._category_relevance(event)
            signal = decay * event.intensity_score * category_rel

            if signal > max_signal:
                max_signal = signal
                days_str = f"还有 {days_delta} 天" if days_delta > 0 else (
                    "今天" if days_delta == 0 else f"已过 {-days_delta} 天"
                )
                best_reason = f"{event.event_type} ({event.date}, {days_str}, 强度={event.intensity})"

        # 映射信号强度 → 爬取间隔（分钟）
        if max_signal >= 0.8:
            interval = 5
        elif max_signal >= 0.6:
            interval = 15
        elif max_signal >= 0.4:
            interval = 30
        elif max_signal >= 0.2:
            interval = 60
        else:
            interval = 120

        return CrawlFrequencySignal(
            date=target_date,
            signal_strength=round(max_signal, 4),
            recommended_interval_minutes=interval,
            reason=best_reason,
        )

    def generate_schedule(self, start_date: str, days: int = 30) -> List[CrawlFrequencySignal]:
        """生成 N 天的爬取频率调度计划"""
        schedule = []
        current = date.fromisoformat(start_date)
        for _ in range(days):
            schedule.append(self.compute_signal(current.isoformat()))
            current += timedelta(days=1)
        return schedule


# ── RTTP：冷启动趋势检测 ────────────────────────────────────────────────────

class RTTPTrendDetector:
    """
    RTTP 核心：从社交帖子生成预测性查询，提前检测母婴爆品趋势
    轻量化实现：用规则模拟 CL-LLM 的查询生成（生产环境替换为 LLaMA 3.3 70B）
    """

    # 母婴品类关键词词典（用于识别相关内容）
    BABY_KEYWORDS = {
        "feeding": ["辅食", "奶瓶", "吸管杯", "婴儿椅", "high chair", "bottle", "sippy cup", "puree"],
        "sleep": ["安抚", "睡眠训练", "婴儿床", "哄睡", "baby monitor", "sleep training", "swaddle"],
        "travel": ["推车", "折叠", "出行", "stroller", "travel", "foldable", "portable", "airplane"],
        "safety": ["婴儿监控", "防护", "围栏", "baby gate", "monitor", "outlet cover"],
        "health": ["消毒", "净化", "体温计", "sterilizer", "thermometer", "humidifier"],
    }

    # 英文场景关键词 → 查询扩展模板
    QUERY_EXPANSION_TEMPLATES = {
        "travel": ["travel {product} {modifier}", "portable {product}", "{product} airplane safe"],
        "safety": ["{product} baby proof", "safe {product} for baby", "best {product} 2025"],
        "feeding": ["best {product} for {age}", "{product} easy clean", "{product} BPA free"],
        "default": ["{product} baby", "best {product} for infant", "{product} review 2025"],
    }

    def __init__(self, alert_threshold: float = 0.75, alpha: float = 0.6):
        self.alert_threshold = alert_threshold
        self.alpha = alpha    # engagement_strength 权重
        self.detected_queries: Dict[str, float] = {}   # 历史检测，防止重复告警

    def _detect_category(self, content: str) -> str:
        """识别帖子所属母婴子品类"""
        content_lower = content.lower()
        for category, keywords in self.BABY_KEYWORDS.items():
            if any(kw in content_lower for kw in keywords):
                return category
        return "default"

    def _extract_product_hints(self, content: str) -> List[str]:
        """从帖子内容提取产品关键词（模拟 LLM 实体提取）"""
        # 提取英文产品名（2-4 词的名词短语）
        en_products = re.findall(r'\b([A-Z][a-z]+(?:\s+[A-Za-z]+){1,3})\b', content)
        # 提取中文产品描述（2-6 字的名词）
        cn_products = re.findall(r'[\u4e00-\u9fff]{2,6}(?:仪|器|椅|架|垫|袋|杯|奶|枕)', content)
        return en_products[:3] + cn_products[:3]

    def _generate_queries(self, post: SocialPost) -> List[str]:
        """
        模拟 CL-LLM 的查询生成：从帖子内容生成预测性搜索查询
        生产环境替换为：llm.generate(prompt=f"从以下帖子生成 3 个 Amazon 搜索查询:\n{post.content}")
        """
        category = self._detect_category(post.content)
        products = self._extract_product_hints(post.content)

        queries = []
        templates = self.QUERY_EXPANSION_TEMPLATES.get(
            category, self.QUERY_EXPANSION_TEMPLATES["default"]
        )

        for product in products[:2]:
            for tpl in templates[:2]:
                query = tpl.format(
                    product=product,
                    modifier="foldable" if category == "travel" else "compact",
                    age="6 months" if "辅食" in post.content else "infant",
                )
                queries.append(query)

        # 兜底：如果没提取到产品，用内容关键词生成通用查询
        if not queries:
            category_keywords = self.BABY_KEYWORDS.get(category, ["baby product"])
            queries = [f"best {category_keywords[0]} 2025", f"{category_keywords[0]} review"]

        return queries[:4]

    def _compute_trend_score(self, post: SocialPost) -> float:
        """
        RTTP 趋势分数：
        TrendScore = α * engagement_strength + (1-α) * creator_authority
        """
        return (
            self.alpha * post.engagement_strength
            + (1 - self.alpha) * post.author_authority
        )

    def process_post(self, post: SocialPost) -> List[TrendSignal]:
        """
        处理单条社交帖子，输出趋势信号列表

        Returns:
            TrendSignal 列表（可能为空）
        """
        trend_score = self._compute_trend_score(post)
        queries = self._generate_queries(post)
        category = self._detect_category(post.content)

        signals = []
        for query in queries:
            # 防重：同一查询 24 小时内只告警一次
            query_key = query.lower().strip()
            if query_key in self.detected_queries:
                prev_score = self.detected_queries[query_key]
                if trend_score <= prev_score * 1.2:   # 分数没有显著提升则跳过
                    continue

            self.detected_queries[query_key] = trend_score

            signals.append(TrendSignal(
                query=query,
                trend_score=round(trend_score, 4),
                source_post_id=post.post_id,
                detected_at=datetime.now().isoformat(),
                category_hints=[category],
            ))

        return signals

    def batch_process(self, posts: List[SocialPost]) -> Tuple[List[TrendSignal], List[TrendSignal]]:
        """
        批量处理帖子
        Returns: (all_signals, alert_signals)
        """
        all_signals = []
        for post in posts:
            all_signals.extend(self.process_post(post))

        # 按 trend_score 降序排列
        all_signals.sort(key=lambda s: s.trend_score, reverse=True)
        alert_signals = [s for s in all_signals if s.is_alert]

        return all_signals, alert_signals


# ── 集成信号系统 ────────────────────────────────────────────────────────────

class MarketSignalCollector:
    """
    统一市场信号入口：EventCast + RTTP 双轨信号融合
    输出供 Skill-Adaptive-Crawl-Scheduling 消费的统一信号接口
    """

    def __init__(
        self,
        events: List[BusinessEvent],
        target_categories: Optional[List[str]] = None,
        trend_alert_threshold: float = 0.75,
    ):
        self.event_engine = EventCastSignalEngine(events, target_categories)
        self.trend_detector = RTTPTrendDetector(alert_threshold=trend_alert_threshold)

    def get_crawl_signal(self, date_str: str) -> CrawlFrequencySignal:
        """获取指定日期的爬取频率建议（EventCast 驱动）"""
        return self.event_engine.compute_signal(date_str)

    def detect_trends(self, posts: List[SocialPost]) -> Tuple[List[TrendSignal], List[TrendSignal]]:
        """从社交帖子批量检测新兴趋势（RTTP 驱动）"""
        return self.trend_detector.batch_process(posts)

    def full_report(self, date_str: str, posts: List[SocialPost]) -> Dict:
        """完整市场信号报告：爬取调度信号 + 趋势预警"""
        crawl_signal = self.get_crawl_signal(date_str)
        all_trends, alert_trends = self.detect_trends(posts)

        return {
            "date": date_str,
            "crawl_schedule": {
                "signal_strength": crawl_signal.signal_strength,
                "mode": crawl_signal.mode,
                "interval_minutes": crawl_signal.recommended_interval_minutes,
                "reason": crawl_signal.reason,
            },
            "trend_alerts": [
                {
                    "query": t.query,
                    "score": t.trend_score,
                    "source": t.source_post_id,
                    "category": t.category_hints,
                }
                for t in alert_trends
            ],
            "total_trends_detected": len(all_trends),
            "alert_count": len(alert_trends),
        }


# ── 测试用例 ────────────────────────────────────────────────────────────────

def test_event_cast_signal():
    """测试用例1：EventCast 事件感知信号计算"""
    events = [
        BusinessEvent("2025-11-11", "大促", ["母婴", "电器"], "high", "双十一大促"),
        BusinessEvent("2025-11-28", "黑五", ["all"], "high", "Black Friday"),
        BusinessEvent("2025-12-25", "节假日", ["玩具", "母婴礼盒"], "medium", "圣诞"),
    ]

    engine = EventCastSignalEngine(events, target_categories=["母婴"])

    # 大促前 3 天（2025-11-08）应进入预警窗口（信号 > 0.2）
    signal_pre = engine.compute_signal("2025-11-08")
    assert signal_pre.signal_strength > 0.2, f"大促前3天应有预警信号，实际: {signal_pre.signal_strength}"
    assert signal_pre.recommended_interval_minutes <= 60, "大促前应进入中低频预警模式"

    # 大促当天（2025-11-11）应为最高信号
    signal_peak = engine.compute_signal("2025-11-11")
    assert signal_peak.signal_strength >= signal_pre.signal_strength, "大促当天信号应 >= 大促前"

    # 平静期（2025-10-01）应为低频
    signal_quiet = engine.compute_signal("2025-10-01")
    assert signal_quiet.signal_strength < 0.3, f"平静期信号应低，实际: {signal_quiet.signal_strength}"
    assert signal_quiet.recommended_interval_minutes >= 60, "平静期应低频爬取"

    print("[PASS] test_event_cast_signal")
    print(f"  大促前3天 signal={signal_pre.signal_strength:.3f}, 间隔={signal_pre.recommended_interval_minutes}min, 模式={signal_pre.mode}")
    print(f"  大促当天  signal={signal_peak.signal_strength:.3f}, 间隔={signal_peak.recommended_interval_minutes}min, 模式={signal_peak.mode}")
    print(f"  平静期    signal={signal_quiet.signal_strength:.3f}, 间隔={signal_quiet.recommended_interval_minutes}min, 模式={signal_quiet.mode}")
    return True


def test_rttp_trend_detection():
    """测试用例2：RTTP 母婴爆品趋势冷启动检测"""
    posts = [
        SocialPost(
            post_id="tiktok_001",
            content="终于找到超好用的 Travel High Chair 了！Inglesina Fast Table Chair 直接夹在餐厅桌上，旅游也能用！安装 30 秒，飞机餐厅都能用",
            platform="tiktok",
            author_authority=0.82,  # 知名母婴 KOL
            comment_count=342,
            like_count=8900,
            share_count=156,
        ),
        SocialPost(
            post_id="reddit_001",
            content="Looking for a foldable baby monitor that works without wifi. Going camping next month with a 6 month old. Any recommendations?",
            platform="reddit",
            author_authority=0.45,
            comment_count=28,
            like_count=67,
            share_count=5,
        ),
        SocialPost(
            post_id="tiktok_002",
            content="今天看到一个超可爱的辅食机，能直接做成宝宝可以抓握的形状，妈妈们一定要看！",
            platform="tiktok",
            author_authority=0.60,
            comment_count=89,
            like_count=2100,
            share_count=43,
        ),
    ]

    detector = RTTPTrendDetector(alert_threshold=0.75)
    all_signals, alert_signals = detector.batch_process(posts)

    assert len(all_signals) > 0, "应检测到趋势信号"

    # 高参与度 + 高权威 KOL 的帖子应触发告警
    kol_signals = [s for s in alert_signals if s.source_post_id == "tiktok_001"]
    assert len(kol_signals) > 0, "KOL 高互动帖子应触发 alert"

    print("[PASS] test_rttp_trend_detection")
    print(f"  共检测到 {len(all_signals)} 个趋势信号，其中 {len(alert_signals)} 个触发告警")
    for sig in alert_signals[:3]:
        print(f"  ⚠️  告警: '{sig.query}' | score={sig.trend_score:.3f} | 来源={sig.source_post_id}")
    return True


def test_full_market_signal_report():
    """测试用例3：集成报告（EventCast + RTTP 双轨融合）"""
    events = [
        BusinessEvent("2025-11-11", "大促", ["母婴"], "high", "双十一"),
    ]
    posts = [
        SocialPost(
            post_id="post_001",
            content="Baby Brezza Formula Pro Advanced 真的太方便了！自动冲奶，温度精准，夜奶不用起来烧水",
            platform="tiktok",
            author_authority=0.75,
            comment_count=215,
            like_count=5600,
            share_count=88,
        )
    ]

    collector = MarketSignalCollector(events, target_categories=["母婴"])
    report = collector.full_report("2025-11-09", posts)

    assert "crawl_schedule" in report
    assert "trend_alerts" in report
    assert report["crawl_schedule"]["signal_strength"] > 0

    print("[PASS] test_full_market_signal_report")
    print(f"  日期: {report['date']}")
    print(f"  爬取模式: {report['crawl_schedule']['mode']} (间隔 {report['crawl_schedule']['interval_minutes']}分钟)")
    print(f"  原因: {report['crawl_schedule']['reason']}")
    print(f"  趋势告警数: {report['alert_count']} / {report['total_trends_detected']}")
    return True


if __name__ == "__main__":
    print("=== Market Signal Realtime Collection 测试 ===\n")
    test_event_cast_signal()
    print()
    test_rttp_trend_detection()
    print()
    test_full_market_signal_report()
    print("\n✅ 全部测试通过")
