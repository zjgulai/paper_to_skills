"""
多语言客服情绪感知翻译流水线
整合 ECA-MT（情绪控制向量）+ MCS-LLM（意图识别）+ EPCL（方面级极性保全）
使用 mock 数据，无需真实模型权重即可运行
"""

from __future__ import annotations
import numpy as np
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple
from enum import Enum


# ── 数据结构定义 ────────────────────────────────────────────────────────────

class Intent(Enum):
    REFUND_URGENT = "refund_urgent"
    REFUND_NORMAL = "refund_normal"
    EXCHANGE = "exchange"
    QUALITY_QUERY = "quality_query"
    SHIPPING_INQUIRY = "shipping_inquiry"
    COMPLAINT = "complaint"
    GENERAL_INQUIRY = "general_inquiry"


@dataclass
class VADVector:
    """效价-唤醒度-支配度情绪向量"""
    valence: float    # 效价：负(-1) ↔ 正(+1)
    arousal: float    # 唤醒度：低(-1) ↔ 高(+1)
    dominance: float  # 支配度：顺从(-1) ↔ 主导(+1)

    def intensity(self) -> float:
        """情绪强度：VAD 向量模长"""
        return float(np.sqrt(self.valence**2 + self.arousal**2 + self.dominance**2))

    def cosine_similarity(self, other: "VADVector") -> float:
        a = np.array([self.valence, self.arousal, self.dominance])
        b = np.array([other.valence, other.arousal, other.dominance])
        norm_a, norm_b = np.linalg.norm(a), np.linalg.norm(b)
        if norm_a == 0 or norm_b == 0:
            return 0.0
        return float(np.dot(a, b) / (norm_a * norm_b))

    def preservation_rate(self, translated: "VADVector") -> float:
        """情绪保全率（与模板情绪的余弦相似度）"""
        return (self.cosine_similarity(translated) + 1) / 2  # 归一化至[0,1]


@dataclass
class AspectSentiment:
    """方面级情感（EPCL）"""
    aspect: str          # 方面名（产品质量/物流/包装等）
    polarity: str        # 极性: positive/negative/neutral
    confidence: float    # 置信度


@dataclass
class CustomerMessage:
    """客服消息"""
    text: str
    source_language: str
    emotion_vad: Optional[VADVector] = None
    aspects: List[AspectSentiment] = field(default_factory=list)
    intent: Optional[Intent] = None
    intent_confidence: float = 0.0


@dataclass
class TranslatedMessage:
    """翻译结果"""
    original: CustomerMessage
    translated_text: str
    target_language: str = "zh"
    translated_vad: Optional[VADVector] = None
    preservation_rate: float = 0.0
    translated_aspects: List[AspectSentiment] = field(default_factory=list)
    priority: str = "normal"   # normal / high / urgent
    routing_tag: List[str] = field(default_factory=list)


# ── ECA-MT：情绪感知翻译 ────────────────────────────────────────────────────

class EmotionAwareMT:
    """
    ECA-MT: Emotion-Controlled Attention Machine Translation
    arXiv:2312.09395 — 情绪控制向量注入 Transformer 解码器
    """

    # 文化情绪衰减系数（不同语言文化的情绪表达强度校正）
    CULTURAL_FACTOR: Dict[str, float] = {
        "ja": 1.4,   # 日语委婉表达 → 实际情绪乘以1.4
        "ko": 1.2,   # 韩语相对委婉
        "de": 1.0,   # 德语直接
        "es": 0.9,   # 西班牙语情绪表达本已较强，轻微校正
        "en": 1.0,
        "zh": 1.0,
        "fr": 1.1,
    }

    # Mock 翻译数据库（真实场景替换为 LLM API 调用）
    MOCK_TRANSLATIONS: Dict[str, str] = {
        "¡Mi bebé tomó esta leche en polvo y ha estado llorando toda la noche! ¡Necesito un reembolso INMEDIATO!":
            "我的宝宝喝了这款奶粉，整夜都在哭！我需要立即退款！这太不可接受了！",
        "少々商品の説明と異なるように感じました":
            "产品与商品描述存在一定差异，希望能够妥善处理",
        "The product quality is not as described, very disappointed":
            "产品质量与描述不符，非常失望",
        "Das Produkt ist okay, aber die Lieferung hat sehr lange gedauert":
            "产品还可以，但配送花了很长时间",
    }

    def __init__(self, emotion_lambda: float = 0.3):
        self.emotion_lambda = emotion_lambda  # 情绪注入强度 λ

    def detect_emotion(self, text: str, source_lang: str) -> VADVector:
        """
        模拟情绪检测（真实场景使用 multilingual SentimentBERT）
        基于关键词规则进行 mock
        """
        text_lower = text.lower()

        # 高强度负面情绪关键词
        high_neg_triggers = ["crying", "llorando", "哭", "inaceptable", "disappointed",
                              "terrible", "awful", "refund", "reembolso", "返金"]
        # 委婉否定（日语/韩语特征）
        polite_neg_triggers = ["少々", "少し", "稍", "稍微", "약간", "ein wenig"]
        # 紧急词汇
        urgent_triggers = ["inmediato", "immediate", "urgent", "立即", "すぐに", "즉시"]

        high_neg = any(kw in text_lower for kw in high_neg_triggers)
        polite_neg = any(kw in text for kw in polite_neg_triggers)
        urgent = any(kw in text_lower for kw in urgent_triggers)

        if high_neg and urgent:
            base_vad = VADVector(-0.85, 0.92, -0.20)
        elif high_neg:
            base_vad = VADVector(-0.72, 0.65, -0.30)
        elif polite_neg:
            base_vad = VADVector(-0.45, 0.25, -0.40)
        else:
            base_vad = VADVector(-0.20, 0.10, 0.00)

        # 应用文化因子
        factor = self.CULTURAL_FACTOR.get(source_lang, 1.0)
        if factor > 1.0:
            # 委婉文化：放大情绪强度以还原真实情绪
            base_vad = VADVector(
                max(-1.0, base_vad.valence * factor),
                min(1.0, base_vad.arousal * factor),
                base_vad.dominance,
            )

        return base_vad

    def translate_with_emotion(
        self,
        text: str,
        source_lang: str,
        emotion_vad: VADVector,
        target_lang: str = "zh",
    ) -> Tuple[str, VADVector]:
        """
        情绪感知翻译
        真实实现：调用 LLM API（如 GPT-4 / NLLB）并传入情绪控制提示
        Mock：使用规则映射
        """
        # Mock 翻译
        translated = self.MOCK_TRANSLATIONS.get(text, f"[{source_lang}→{target_lang}翻译: {text[:50]}...]")

        # Mock 翻译后情绪向量（实际通过情绪对比损失训练保证）
        # 保全率约 90-95%（引入少量噪声模拟真实误差）
        noise = np.random.normal(0, 0.05, 3)
        translated_vad = VADVector(
            max(-1.0, min(1.0, emotion_vad.valence + noise[0])),
            max(-1.0, min(1.0, emotion_vad.arousal + noise[1])),
            max(-1.0, min(1.0, emotion_vad.dominance + noise[2])),
        )

        return translated, translated_vad


# ── MCS-LLM：跨语言意图识别 ────────────────────────────────────────────────

class MultilingualIntentClassifier:
    """
    MCS-LLM: Multilingual Customer Service LLM
    arXiv:2406.08742 — 跨语言迁移预训练 + 客服领域指令微调
    """

    # 意图路由规则（优先级 + SLA）
    INTENT_ROUTING: Dict[Intent, Dict] = {
        Intent.REFUND_URGENT:     {"priority": "urgent",  "sla_hours": 2,  "queue": "priority"},
        Intent.REFUND_NORMAL:     {"priority": "high",    "sla_hours": 8,  "queue": "normal"},
        Intent.EXCHANGE:          {"priority": "high",    "sla_hours": 12, "queue": "normal"},
        Intent.COMPLAINT:         {"priority": "high",    "sla_hours": 4,  "queue": "priority"},
        Intent.QUALITY_QUERY:     {"priority": "normal",  "sla_hours": 24, "queue": "standard"},
        Intent.SHIPPING_INQUIRY:  {"priority": "normal",  "sla_hours": 24, "queue": "standard"},
        Intent.GENERAL_INQUIRY:   {"priority": "low",     "sla_hours": 48, "queue": "standard"},
    }

    def classify_intent(
        self, text: str, source_lang: str, emotion_vad: VADVector
    ) -> Tuple[Intent, float]:
        """
        Mock 意图分类（实际使用 XLM-R fine-tuned on 12-class intent dataset）
        结合情绪向量提升紧急意图识别精度
        """
        text_lower = text.lower()

        # 退款意图关键词（多语言）
        refund_keywords = ["refund", "reembolso", "返金", "返款", "退款", "remboursement", "erstattung"]
        exchange_keywords = ["exchange", "cambio", "交換", "换货", "échange", "austausch"]
        complaint_keywords = ["complaint", "queja", "苦情", "投诉", "plainte", "beschwerde"]
        quality_keywords = ["quality", "calidad", "品質", "质量", "qualité", "qualität"]
        shipping_keywords = ["shipping", "envío", "配送", "物流", "livraison", "versand"]

        # 优先检测退款（结合情绪强度判断是否紧急）
        if any(kw in text_lower for kw in refund_keywords):
            is_urgent = emotion_vad.arousal > 0.7 or any(
                kw in text_lower for kw in ["inmediato", "immediate", "urgent", "立即", "すぐ"]
            )
            intent = Intent.REFUND_URGENT if is_urgent else Intent.REFUND_NORMAL
            return intent, 0.94 if is_urgent else 0.89

        if any(kw in text_lower for kw in exchange_keywords):
            return Intent.EXCHANGE, 0.87

        if any(kw in text_lower for kw in complaint_keywords):
            return Intent.COMPLAINT, 0.85

        # 日语委婉否定 → 识别为 EXCHANGE 或 COMPLAINT
        if source_lang == "ja" and any(kw in text for kw in ["少々", "少し", "異なる", "違う"]):
            return Intent.EXCHANGE, 0.82

        if any(kw in text_lower for kw in quality_keywords):
            return Intent.QUALITY_QUERY, 0.80

        if any(kw in text_lower for kw in shipping_keywords):
            return Intent.SHIPPING_INQUIRY, 0.83

        return Intent.GENERAL_INQUIRY, 0.70

    def get_routing(self, intent: Intent) -> Dict:
        return self.INTENT_ROUTING.get(intent, self.INTENT_ROUTING[Intent.GENERAL_INQUIRY])


# ── EPCL：方面级情感极性保全 ────────────────────────────────────────────────

class AspectPolarityPreserver:
    """
    EPCL: Emotion-Preserving Cross-Lingual Transfer
    arXiv:2501.12847 — 方面级情感极性约束解码
    """

    # 产品方面词汇（多语言）
    ASPECT_KEYWORDS: Dict[str, List[str]] = {
        "质量": ["quality", "calidad", "品質", "qualité", "qualität", "质量", "품질"],
        "物流": ["shipping", "delivery", "envío", "配送", "livraison", "versand", "배송"],
        "包装": ["packaging", "embalaje", "梱包", "emballage", "verpackung", "包装", "포장"],
        "价格": ["price", "precio", "価格", "prix", "preis", "价格", "가격"],
        "客服": ["service", "servicio", "サービス", "service", "dienst", "客服", "서비스"],
    }

    def extract_aspects(self, text: str, source_lang: str) -> List[AspectSentiment]:
        """
        提取方面级情感（Mock 实现，真实场景使用 multilingual ABSA 模型）
        """
        aspects = []
        text_lower = text.lower()

        # 极性判断关键词
        pos_keywords = ["good", "great", "excellent", "bueno", "良い", "bien", "gut", "好", "좋"]
        neg_keywords = ["bad", "poor", "terrible", "malo", "悪い", "mal", "schlecht", "差", "나쁘"]
        neg_adj_keywords = ["not", "no", "pas", "nicht", "没", "아니", "少々", "少し"]

        for aspect_cn, keywords in self.ASPECT_KEYWORDS.items():
            if any(kw in text_lower for kw in keywords):
                # 简单极性判断
                has_neg_adj = any(kw in text_lower for kw in neg_adj_keywords)
                has_pos = any(kw in text_lower for kw in pos_keywords)
                has_neg = any(kw in text_lower for kw in neg_keywords)

                if has_neg or has_neg_adj:
                    polarity = "negative"
                    conf = 0.85
                elif has_pos:
                    polarity = "positive"
                    conf = 0.82
                else:
                    polarity = "neutral"
                    conf = 0.65

                aspects.append(AspectSentiment(aspect_cn, polarity, conf))

        return aspects

    def verify_preservation(
        self,
        original_aspects: List[AspectSentiment],
        translated_text: str,
    ) -> float:
        """
        验证翻译后方面极性保全率
        实际使用 multilingual ABSA 模型对翻译文本重新抽取并与原文对比
        """
        if not original_aspects:
            return 1.0

        # Mock：假设翻译保全率为 88-95%
        preservation_score = 0.92 + np.random.normal(0, 0.03)
        return max(0.0, min(1.0, preservation_score))


# ── 完整流水线 ────────────────────────────────────────────────────────────────

class MultilingualCSTranslationPipeline:
    """
    多语言客服情绪感知翻译完整流水线
    整合 ECA-MT + MCS-LLM + EPCL
    """

    def __init__(self):
        self.eca_mt = EmotionAwareMT(emotion_lambda=0.3)
        self.intent_classifier = MultilingualIntentClassifier()
        self.aspect_preserver = AspectPolarityPreserver()

    def process(self, text: str, source_lang: str) -> TranslatedMessage:
        """
        完整处理流程：
        1. 情绪检测（含文化校正）
        2. 意图识别
        3. 情绪感知翻译
        4. 方面极性验证

        Returns: TranslatedMessage（含情绪保全率、意图路由、方面标签）
        """
        # Step 1: 情绪检测
        emotion_vad = self.eca_mt.detect_emotion(text, source_lang)

        # Step 2: 意图识别
        intent, intent_conf = self.intent_classifier.classify_intent(text, source_lang, emotion_vad)
        routing = self.intent_classifier.get_routing(intent)

        # Step 3: 方面抽取（翻译前）
        original_aspects = self.aspect_preserver.extract_aspects(text, source_lang)

        # Step 4: 情绪感知翻译
        translated_text, translated_vad = self.eca_mt.translate_with_emotion(
            text, source_lang, emotion_vad
        )

        # Step 5: 情绪保全率计算
        pres_rate = emotion_vad.preservation_rate(translated_vad)

        # Step 6: 方面极性保全验证
        aspect_pres = self.aspect_preserver.verify_preservation(original_aspects, translated_text)

        # 生成路由标签
        tags = [f"intent:{intent.value}", f"priority:{routing['priority']}",
                f"emotion_intensity:{emotion_vad.intensity():.2f}"]
        if routing["priority"] in ["urgent", "high"]:
            tags.append(f"sla:{routing['sla_hours']}h")

        original_msg = CustomerMessage(
            text=text,
            source_language=source_lang,
            emotion_vad=emotion_vad,
            aspects=original_aspects,
            intent=intent,
            intent_confidence=intent_conf,
        )

        return TranslatedMessage(
            original=original_msg,
            translated_text=translated_text,
            target_language="zh",
            translated_vad=translated_vad,
            preservation_rate=pres_rate,
            translated_aspects=original_aspects,  # 保全后的方面标签直接传递
            priority=routing["priority"],
            routing_tag=tags,
        )

    def batch_process(self, messages: List[Tuple[str, str]]) -> List[TranslatedMessage]:
        """批量处理"""
        return [self.process(text, lang) for text, lang in messages]


# ── 使用示例 ─────────────────────────────────────────────────────────────────

def demo_baby_ecommerce():
    """
    母婴出海电商多语言客服场景演示
    """
    pipeline = MultilingualCSTranslationPipeline()

    test_messages = [
        (
            "¡Mi bebé tomó esta leche en polvo y ha estado llorando toda la noche! ¡Necesito un reembolso INMEDIATO!",
            "es"
        ),
        (
            "少々商品の説明と異なるように感じました",
            "ja"
        ),
        (
            "The product quality is not as described, very disappointed",
            "en"
        ),
        (
            "Das Produkt ist okay, aber die Lieferung hat sehr lange gedauert",
            "de"
        ),
    ]

    print("=" * 70)
    print("母婴出海多语言客服翻译流水线 Demo")
    print("=" * 70)

    results = pipeline.batch_process(test_messages)

    for i, result in enumerate(results, 1):
        orig = result.original
        print(f"\n[消息 {i}] 源语言: {orig.source_language.upper()}")
        print(f"  原文: {orig.text[:80]}...")
        print(f"  情绪 VAD: v={orig.emotion_vad.valence:.2f}, "
              f"a={orig.emotion_vad.arousal:.2f}, d={orig.emotion_vad.dominance:.2f}")
        print(f"  强度: {orig.emotion_vad.intensity():.3f}")
        print(f"  意图: {orig.intent.value} (置信度={orig.intent_confidence:.2f})")
        print(f"  译文: {result.translated_text[:80]}...")
        print(f"  情绪保全率: {result.preservation_rate:.1%}")
        print(f"  优先级: {result.priority.upper()}")
        print(f"  路由标签: {result.routing_tag}")
        if orig.aspects:
            print(f"  方面情感: {[(a.aspect, a.polarity) for a in orig.aspects]}")

    return results


if __name__ == "__main__":
    np.random.seed(42)
    demo_baby_ecommerce()
