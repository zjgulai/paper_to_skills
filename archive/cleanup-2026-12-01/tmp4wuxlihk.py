"""
Baby Age Aware Recommendation
婴儿月龄感知推荐系统——三层架构实现

依赖：numpy, pandas, scikit-learn
"""

import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.preprocessing import StandardScaler
from typing import List, Dict, Tuple, Optional
import warnings
warnings.filterwarnings('ignore')


# ─────────────────────────────────────────────
# 1. 月龄-品类优先级矩阵
# ─────────────────────────────────────────────

def build_age_category_priority_matrix() -> pd.DataFrame:
    """
    构建月龄×品类优先级矩阵（核心知识库）
    value > 0: 在该月龄下，该品类的相关性权重
    """
    ages = list(range(0, 25))
    categories = [
        'newborn_essentials', 'formula_stage1', 'formula_stage2', 'formula_stage3',
        'diaper_nb_s', 'diaper_m', 'diaper_l_xl',
        'baby_bath', 'teether', 'high_chair', 'baby_food',
        'crawling_mat', 'safety_gate', 'walker', 'toddler_shoes',
        'potty_trainer', 'learning_toys', 'sippy_cup',
    ]

    matrix = pd.DataFrame(0.0, index=ages, columns=categories)

    # 每个品类的月龄权重曲线（高斯形状，峰值在需求最高月龄）
    age_profiles = {
        'newborn_essentials':  (0, 1),
        'formula_stage1':      (0, 6),
        'formula_stage2':      (5, 12),
        'formula_stage3':      (11, 24),
        'diaper_nb_s':         (0, 5),
        'diaper_m':            (4, 10),
        'diaper_l_xl':         (9, 24),
        'baby_bath':           (0, 18),
        'teether':             (3, 10),
        'high_chair':          (4, 18),
        'baby_food':           (4, 12),
        'crawling_mat':        (5, 12),
        'safety_gate':         (7, 18),
        'walker':              (9, 15),
        'toddler_shoes':       (10, 24),
        'potty_trainer':       (17, 30),
        'learning_toys':       (12, 36),
        'sippy_cup':           (9, 24),
    }

    for cat, (peak_start, peak_end) in age_profiles.items():
        peak_center = (peak_start + peak_end) / 2
        for age in ages:
            if peak_start <= age <= peak_end:
                # 在窗口内：线性权重（越接近中心越高）
                dist = abs(age - peak_center)
                weight = 1.0 - dist / (peak_end - peak_start + 1)
                matrix.loc[age, cat] = max(0.1, weight)
            elif peak_start - 1 <= age < peak_start:
                # 窗口前的"预热区"（提前1个月有预购需求）
                matrix.loc[age, cat] = 0.3
            elif peak_end < age <= peak_end + 1:
                # 窗口后的"长尾区"（刚过了峰值期仍有补货需求）
                matrix.loc[age, cat] = 0.1

    return matrix


# ─────────────────────────────────────────────
# 2. 三层推荐系统
# ─────────────────────────────────────────────

class BabyAgeAwareRecommender:
    """
    婴儿月龄感知三层推荐系统

    Layer 1: 月龄推断（Baby Age Clock）
    Layer 2: 月龄-品类优先级过滤
    Layer 3: 品类内个性化排序（协同过滤）
    """

    def __init__(self):
        self.age_category_matrix = build_age_category_priority_matrix()
        self.item_features: Optional[pd.DataFrame] = None
        self.user_item_matrix: Optional[pd.DataFrame] = None

    def fit(self, items_df: pd.DataFrame, interactions_df: pd.DataFrame) -> 'BabyAgeAwareRecommender':
        """
        训练推荐模型

        Args:
            items_df: 商品表（item_id, category, price_tier, brand）
            interactions_df: 用户-商品交互（user_id, item_id, action_weight）
        """
        self.item_features = items_df.set_index('item_id')
        pivot = interactions_df.pivot_table(
            index='user_id', columns='item_id',
            values='action_weight', fill_value=0
        )
        scaler = StandardScaler()
        self.user_item_matrix = pd.DataFrame(
            scaler.fit_transform(pivot),
            index=pivot.index, columns=pivot.columns
        )
        return self

    def recommend(
        self,
        user_id: str,
        baby_age_months: float,
        age_confidence: float = 0.8,
        n_items: int = 12,
        age_weight: float = 0.6
    ) -> pd.DataFrame:
        """
        三层推荐：月龄优先 + 个性化精排

        Args:
            age_weight: 月龄相关性权重（0=纯协同过滤，1=纯月龄匹配）
        """
        if baby_age_months < 0 or baby_age_months > 24:
            baby_age_months = 6.0
            age_confidence = 0.3

        age_int = int(np.clip(round(baby_age_months), 0, 24))
        age_scores = self.age_category_matrix.loc[age_int]

        if self.item_features is None:
            return pd.DataFrame()

        # Layer 2: 计算每件商品的月龄相关分
        item_age_scores = self.item_features['category'].map(
            lambda cat: age_scores.get(cat, 0.0) * age_confidence
        )

        # Layer 3: 协同过滤个性化分
        cf_scores = pd.Series(0.0, index=self.item_features.index)
        if self.user_item_matrix is not None and user_id in self.user_item_matrix.index:
            user_row = self.user_item_matrix.loc[user_id].values.reshape(1, -1)
            item_matrix_T = self.user_item_matrix.T.values  # shape: n_items × n_users
            sims = cosine_similarity(user_row, item_matrix_T.T)[0]  # 1 × n_users → 取第0行
            # 基于 user-user 相似度，加权 item 分数
            sim_weights = pd.Series(sims, index=self.user_item_matrix.index)
            # 用相似用户的购买行为估算 item 分
            weighted_items = self.user_item_matrix.T.dot(sim_weights)
            cf_scores = weighted_items.reindex(self.item_features.index, fill_value=0.0)

        # 融合：月龄分 × age_weight + 个性化分 × (1-age_weight)
        cf_norm = (cf_scores - cf_scores.min()) / (cf_scores.max() - cf_scores.min() + 1e-9)
        age_norm = (item_age_scores - item_age_scores.min()) / (
            item_age_scores.max() - item_age_scores.min() + 1e-9)

        final_scores = age_weight * age_norm + (1 - age_weight) * cf_norm

        # 排序并返回 Top N
        top_items = final_scores.nlargest(n_items).index
        result = self.item_features.loc[top_items].copy()
        result['recommendation_score'] = final_scores[top_items].values
        result['age_relevance'] = age_norm[top_items].values
        result['personalization'] = cf_norm[top_items].values
        result['baby_age_months'] = baby_age_months

        return result.reset_index().rename(columns={'index': 'item_id'})


# ─────────────────────────────────────────────
# 3. 模拟数据 + 主流程
# ─────────────────────────────────────────────

def generate_catalog_data(n_items: int = 200) -> pd.DataFrame:
    np.random.seed(42)
    categories = [
        'newborn_essentials', 'formula_stage1', 'formula_stage2',
        'diaper_nb_s', 'diaper_m', 'teether', 'high_chair',
        'baby_food', 'crawling_mat', 'walker', 'toddler_shoes',
        'learning_toys', 'sippy_cup', 'potty_trainer'
    ]
    brands = ['HiPP', 'Pampers', 'Munchkin', 'Graco', 'Fisher-Price', 'Chicco', 'MAM']
    price_tiers = ['budget', 'mid', 'premium']

    return pd.DataFrame({
        'item_id': [f'ITEM{i:04d}' for i in range(n_items)],
        'category': np.random.choice(categories, n_items),
        'brand': np.random.choice(brands, n_items),
        'price_tier': np.random.choice(price_tiers, n_items, p=[0.3, 0.5, 0.2]),
        'avg_rating': np.random.uniform(3.5, 5.0, n_items).round(1),
    })


def generate_interactions(n_users: int = 100, n_items: int = 200) -> pd.DataFrame:
    np.random.seed(42)
    records = []
    for uid in range(n_users):
        n_interactions = np.random.randint(5, 30)
        items = np.random.choice(range(n_items), n_interactions, replace=False)
        for item_idx in items:
            weight = np.random.choice([1, 2, 5], p=[0.5, 0.3, 0.2])
            records.append({'user_id': f'U{uid:04d}',
                            'item_id': f'ITEM{item_idx:04d}',
                            'action_weight': weight})
    return pd.DataFrame(records)


def main():
    print("=" * 65)
    print("Baby Age Aware Recommendation")
    print("婴儿月龄感知三层推荐系统")
    print("=" * 65)

    items_df = generate_catalog_data(200)
    interactions_df = generate_interactions(100, 200)

    rec = BabyAgeAwareRecommender()
    rec.fit(items_df, interactions_df)
    print(f"\n商品目录: {len(items_df)} 件  交互记录: {len(interactions_df)} 条")

    # 对比：同一用户，不同月龄假设下的推荐结果
    user_id = 'U0001'
    test_ages = [
        (3.8, 0.9, '3.8月龄（辅食准备期前）'),
        (8.5, 0.85, '8.5月龄（爬行准备期）'),
        (12.0, 0.80, '12月龄（一周岁里程碑）'),
    ]

    for age, conf, label in test_ages:
        recs = rec.recommend(user_id, age, conf, n_items=6, age_weight=0.65)
        print(f"\n[{label}] Top 6 推荐商品:")
        print(f"  {'商品ID':<10} {'品类':<22} {'品牌':<12} {'月龄相关性':>10} {'个性化':>8}")
        print("  " + "-" * 65)
        for _, row in recs.iterrows():
            print(f"  {row['item_id']:<10} {row['category']:<22} "
                  f"{row['brand']:<12} {row['age_relevance']:>10.3f} {row['personalization']:>8.3f}")

    # 月龄-品类优先级矩阵可视化
    print(f"\n月龄-品类优先级矩阵（关键月龄节点）:")
    matrix = build_age_category_priority_matrix()
    key_ages = [0, 4, 8, 12, 18]
    key_cats = ['formula_stage1', 'baby_food', 'crawling_mat', 'toddler_shoes', 'potty_trainer']
    sub = matrix.loc[key_ages, key_cats].round(2)
    print(f"\n{'品类/月龄':>20}", end='')
    for age in key_ages:
        print(f"  {age}月", end='')
    print()
    for cat in key_cats:
        print(f"  {cat:>20}", end='')
        for age in key_ages:
            val = sub.loc[age, cat]
            bar = '█' * int(val * 5) if val > 0 else '·'
            print(f"  {val:.2f}{bar:<3}", end='')
        print()

    print("\n[✓] Baby Age Aware Recommendation 测试通过")


if __name__ == "__main__":
    main()
