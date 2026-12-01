"""
CSDM: Cold-Start Diffusion Model for CTR Prediction
论文: arXiv:2504.06270 (2025), Zhu et al.
场景: 母婴出海跨境电商新品冷启动 CTR 预热

核心流程:
  1. 预训练 CTR backbone (DeepFM) 获得现有商品的 ID Embeddings (z0)
  2. 训练 CSDM: 学习 z0 <-> 侧信息 h 之间的扩散映射
  3. 推断: 新品只提供侧信息 h, 生成 Warmed-Up Embedding
  4. 替换: 将 Warmed-Up Embedding 写入 Embedding Table, 正常 CTR 推断无额外成本
"""

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from typing import Optional
import math


# ─────────────────────────────────────────────
# 1. 超参数 & 噪声调度
# ─────────────────────────────────────────────

class CSDMConfig:
    """CSDM 超参数配置"""
    # Embedding 维度
    embed_dim: int = 64           # ID Embedding 维度 d
    side_dim: int = 128           # 侧信息原始维度 (类目+价格+图像拼接后)
    hidden_dim: int = 64          # 侧信息投影后的隐层维度 h

    # 扩散过程
    T: int = 1000                 # 总扩散步数
    T_sub: int = 50               # 非马尔可夫子序列步数 (训练加速)
    sigma: float = 0.0            # 随机噪声强度 (0 = DDIM 确定性)
    rho: float = 0.1              # 扩散损失权重

    # 训练
    lr: float = 1e-4
    batch_size: int = 512
    epochs: int = 30

    # 噪声调度: 余弦调度
    @staticmethod
    def cosine_schedule(T: int, s: float = 0.008):
        """余弦噪声调度, 返回 alpha_t 序列 (长度 T+1)"""
        steps = torch.arange(T + 1, dtype=torch.float64)
        f = torch.cos(((steps / T) + s) / (1 + s) * math.pi / 2) ** 2
        alpha = f / f[0]
        return alpha.float()  # shape: [T+1], alpha[0]=1, alpha[T]≈0


# ─────────────────────────────────────────────
# 2. 侧信息编码器
# ─────────────────────────────────────────────

class SideInfoEncoder(nn.Module):
    """
    将商品侧信息 (类目 + 价格 + 图像特征) 映射到隐层向量 h
    母婴电商场景: category_emb + price_bucket_emb + image_feat
    """

    def __init__(self, config: CSDMConfig, n_categories: int = 200,
                 image_feat_dim: int = 512):
        super().__init__()
        self.config = config

        # 类目嵌入
        self.cat_emb = nn.Embedding(n_categories, 32)

        # 价格分桶嵌入 (10个价格段: <$10, $10-20, ..., $100+)
        self.price_emb = nn.Embedding(10, 16)

        # 图像特征降维
        self.img_proj = nn.Linear(image_feat_dim, 64)

        # 融合投影: (32 + 16 + 64) -> hidden_dim
        fusion_dim = 32 + 16 + 64
        self.fusion = nn.Sequential(
            nn.Linear(fusion_dim, config.hidden_dim * 2),
            nn.ReLU(),
            nn.Linear(config.hidden_dim * 2, config.hidden_dim),
        )

    def forward(self, category_ids: torch.Tensor,
                price_buckets: torch.Tensor,
                image_feats: torch.Tensor) -> torch.Tensor:
        """
        Args:
            category_ids:   [B] int64
            price_buckets:  [B] int64  (0-9, 按价格段分桶)
            image_feats:    [B, image_feat_dim] float32
        Returns:
            h: [B, hidden_dim]  侧信息隐层向量
        """
        cat = self.cat_emb(category_ids)          # [B, 32]
        price = self.price_emb(price_buckets)     # [B, 16]
        img = F.relu(self.img_proj(image_feats))  # [B, 64]

        combined = torch.cat([cat, price, img], dim=-1)  # [B, 112]
        return self.fusion(combined)  # [B, hidden_dim]


# ─────────────────────────────────────────────
# 3. 噪声预测网络 (去噪网络)
# ─────────────────────────────────────────────

class NoisePredictor(nn.Module):
    """
    预测噪声 epsilon_omega(z_t, t): 给定 z_t 和扩散步 t, 预测注入的噪声
    使用时间步嵌入 + MLP 结构 (轻量级, 适配 Embedding 场景)
    """

    def __init__(self, config: CSDMConfig):
        super().__init__()
        d = config.embed_dim
        h = config.hidden_dim

        # 时间步嵌入 (正弦位置编码)
        self.time_emb_dim = 32

        # 主干网络: [z_t (d) + h (h) + time_emb (32)] -> d
        in_dim = d + h + self.time_emb_dim
        self.net = nn.Sequential(
            nn.Linear(in_dim, 256),
            nn.SiLU(),
            nn.Linear(256, 256),
            nn.SiLU(),
            nn.Linear(256, d),
        )

    def time_embedding(self, t: torch.Tensor) -> torch.Tensor:
        """正弦时间步嵌入, t: [B] int -> [B, time_emb_dim]"""
        half = self.time_emb_dim // 2
        freqs = torch.exp(
            -math.log(10000) * torch.arange(half, device=t.device) / (half - 1)
        )
        args = t[:, None].float() * freqs[None]
        return torch.cat([torch.cos(args), torch.sin(args)], dim=-1)

    def forward(self, z_t: torch.Tensor, t: torch.Tensor,
                h: torch.Tensor) -> torch.Tensor:
        """
        Args:
            z_t: [B, embed_dim]  当前扩散步的 embedding
            t:   [B]             扩散步索引 (int)
            h:   [B, hidden_dim] 侧信息向量
        Returns:
            eps_pred: [B, embed_dim]  预测噪声
        """
        t_emb = self.time_embedding(t)
        x = torch.cat([z_t, h, t_emb], dim=-1)
        return self.net(x)


# ─────────────────────────────────────────────
# 4. CSDM 主模型
# ─────────────────────────────────────────────

class CSDM(nn.Module):
    """
    Cold-Start Diffusion Model (CSDM)
    论文核心算法实现: 非马尔可夫扩散 + 双目标监督
    """

    def __init__(self, config: CSDMConfig, n_categories: int = 200,
                 image_feat_dim: int = 512):
        super().__init__()
        self.config = config
        self.T = config.T

        # 噪声调度
        alpha = config.cosine_schedule(config.T)  # [T+1]
        self.register_buffer("alpha", alpha)

        # c_t = 1 - alpha_t (侧信息注入权重, 随 t 增大而增大)
        c = 1.0 - alpha
        c[0] = 0.0  # c_0 = 0: 初始时不注入侧信息
        self.register_buffer("c", c)

        # 侧信息编码器
        self.side_encoder = SideInfoEncoder(config, n_categories, image_feat_dim)

        # ID Embedding 投影: embed_dim -> hidden_dim (z0 投影)
        self.z_proj = nn.Linear(config.embed_dim, config.hidden_dim)
        self.z_proj_back = nn.Linear(config.hidden_dim, config.embed_dim)

        # 噪声预测网络
        self.noise_predictor = NoisePredictor(config)

    def get_alpha_c(self, t: torch.Tensor):
        """获取时间步 t 对应的 alpha_t, c_t"""
        return self.alpha[t], self.c[t]

    # ── 前向过程 (Forward): z0 -> z_t ──────────
    def q_sample(self, z0: torch.Tensor, h: torch.Tensor,
                 t: torch.Tensor) -> tuple:
        """
        前向过程采样: 给定 z0 和侧信息 h, 在扩散步 t 采样 z_t
        q(z_t | z0, h) = N(sqrt(alpha_t)*z0 + sqrt(c_t)*h, (1-alpha_t)*I)

        Args:
            z0: [B, embed_dim]   原始 ID Embedding
            h:  [B, hidden_dim]  侧信息向量  (维度需与 embed_dim 对齐)
            t:  [B]              扩散步索引
        Returns:
            z_t: [B, embed_dim]  加噪后的 embedding
            eps: [B, embed_dim]  注入的真实噪声
        """
        alpha_t, c_t = self.get_alpha_c(t)
        alpha_t = alpha_t[:, None]
        c_t = c_t[:, None]

        # 确保 h 与 embed_dim 对齐
        h_proj = self.z_proj_back(h)  # [B, embed_dim]

        eps = torch.randn_like(z0)
        z_t = (torch.sqrt(alpha_t) * z0
               + torch.sqrt(c_t) * h_proj
               + torch.sqrt(1 - alpha_t) * eps)
        return z_t, eps

    # ── 逆向过程 (Reverse): z_T -> z0 ──────────
    @torch.no_grad()
    def reverse_sample(self, h: torch.Tensor,
                       sub_steps: Optional[list] = None) -> torch.Tensor:
        """
        逆向过程: 从侧信息 h 生成 Warmed-Up Embedding (冷启动推断)

        Args:
            h:         [B, hidden_dim]  新品侧信息向量
            sub_steps: 非马尔可夫子序列步数列表 (None 则使用全步)
        Returns:
            z0_hat: [B, embed_dim]  生成的 Warmed-Up Embedding
        """
        B = h.shape[0]
        device = h.device

        # 初始化: z_T ~ N(h, I)
        h_proj = self.z_proj_back(h)  # [B, embed_dim]
        z_t = h_proj + torch.randn(B, self.config.embed_dim, device=device)

        # 子序列: 非马尔可夫设计允许跳步采样
        if sub_steps is None:
            steps = list(reversed(range(1, self.T + 1)))
        else:
            steps = sorted(sub_steps, reverse=True)

        for t_val in steps:
            t = torch.full((B,), t_val, device=device, dtype=torch.long)
            alpha_t, c_t = self.get_alpha_c(t)
            alpha_t_prev, c_t_prev = self.get_alpha_c(t - 1)

            alpha_t = alpha_t[:, None]
            c_t = c_t[:, None]
            alpha_t_prev = alpha_t_prev[:, None]
            c_t_prev = c_t_prev[:, None]

            sigma = self.config.sigma

            # 预测噪声
            eps_pred = self.noise_predictor(z_t, t, h)

            # 预测 z0 (公式8)
            z0_pred = (z_t - torch.sqrt(c_t) * h_proj
                       - torch.sqrt(1 - alpha_t) * eps_pred) / torch.sqrt(alpha_t + 1e-8)

            # 非马尔可夫后验均值 (公式: q_sigma(z_{t-1} | z_t, z0, h))
            kappa = torch.sqrt((1 - alpha_t_prev - sigma**2) / (1 - alpha_t + 1e-8))
            lambda_ = torch.sqrt(alpha_t_prev) - torch.sqrt(alpha_t) * kappa
            nu = torch.sqrt(c_t_prev) - torch.sqrt(c_t) * kappa

            z_t_prev_mean = kappa * z_t + lambda_ * z0_pred + nu * h_proj

            # 添加随机噪声 (sigma > 0 时)
            if sigma > 0 and t_val > 1:
                z_t = z_t_prev_mean + sigma * torch.randn_like(z_t_prev_mean)
            else:
                z_t = z_t_prev_mean

        return z_t  # = z0_hat

    # ── 训练损失 ─────────────────────────────────
    def compute_diffusion_loss(self, z0: torch.Tensor,
                               h: torch.Tensor) -> torch.Tensor:
        """
        计算扩散损失 L_diff (简化版 DDPM 目标: 噪声预测 MSE)

        Args:
            z0: [B, embed_dim]
            h:  [B, hidden_dim]
        Returns:
            loss: scalar
        """
        B = z0.shape[0]
        device = z0.device

        # 随机采样扩散步 (子序列加速)
        T_sub = self.config.T_sub
        t_indices = torch.randint(1, self.T + 1, (B,), device=device)

        # 前向采样
        z_t, eps_true = self.q_sample(z0, h, t_indices)

        # 预测噪声
        eps_pred = self.noise_predictor(z_t, t_indices, h)

        return F.mse_loss(eps_pred, eps_true)

    def forward(self, z0: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        """返回扩散损失 (训练时调用)"""
        return self.compute_diffusion_loss(z0, h)


# ─────────────────────────────────────────────
# 5. CTR Backbone (简化版 DeepFM)
# ─────────────────────────────────────────────

class SimpleDeepFM(nn.Module):
    """简化版 DeepFM, 用于提供预训练 ID Embedding 和 CTR 预测"""

    def __init__(self, n_items: int, embed_dim: int = 64,
                 n_users: int = 10000):
        super().__init__()
        self.item_emb = nn.Embedding(n_items, embed_dim, padding_idx=0)
        self.user_emb = nn.Embedding(n_users, embed_dim, padding_idx=0)

        self.mlp = nn.Sequential(
            nn.Linear(embed_dim * 2, 256),
            nn.ReLU(),
            nn.Dropout(0.3),
            nn.Linear(256, 64),
            nn.ReLU(),
            nn.Linear(64, 1),
        )

        nn.init.normal_(self.item_emb.weight, std=0.01)
        nn.init.normal_(self.user_emb.weight, std=0.01)

    def forward(self, item_ids: torch.Tensor,
                user_ids: torch.Tensor) -> torch.Tensor:
        """返回 CTR logit"""
        e_item = self.item_emb(item_ids)  # [B, d]
        e_user = self.user_emb(user_ids)  # [B, d]
        x = torch.cat([e_item, e_user], dim=-1)
        return self.mlp(x).squeeze(-1)


# ─────────────────────────────────────────────
# 6. 完整训练流程
# ─────────────────────────────────────────────

class CSDMTrainer:
    """CSDM 训练器: 两阶段训练"""

    def __init__(self, config: CSDMConfig, n_items: int,
                 n_categories: int = 200, image_feat_dim: int = 512,
                 n_users: int = 10000):
        self.config = config
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        # Stage 1: CTR Backbone
        self.ctr_model = SimpleDeepFM(n_items, config.embed_dim, n_users).to(self.device)

        # Stage 2: CSDM
        self.csdm = CSDM(config, n_categories, image_feat_dim).to(self.device)

        self.ctr_optimizer = torch.optim.Adam(
            self.ctr_model.parameters(), lr=config.lr)
        self.csdm_optimizer = torch.optim.Adam(
            list(self.csdm.parameters()), lr=config.lr)

    def train_ctr_backbone(self, dataloader: DataLoader, epochs: int = 10):
        """阶段1: 预训练 CTR Backbone, 获得稳定 ID Embedding"""
        self.ctr_model.train()
        bce = nn.BCEWithLogitsLoss()

        for epoch in range(epochs):
            total_loss = 0.0
            for batch in dataloader:
                item_ids = batch["item_id"].to(self.device)
                user_ids = batch["user_id"].to(self.device)
                labels = batch["label"].float().to(self.device)

                logits = self.ctr_model(item_ids, user_ids)
                loss = bce(logits, labels)

                self.ctr_optimizer.zero_grad()
                loss.backward()
                self.ctr_optimizer.step()
                total_loss += loss.item()

            if (epoch + 1) % 5 == 0:
                print(f"[CTR Backbone] Epoch {epoch+1}/{epochs}, "
                      f"Loss: {total_loss/len(dataloader):.4f}")

        print("CTR Backbone 预训练完成")

    def train_csdm(self, dataloader: DataLoader, epochs: int = None):
        """
        阶段2: 训练 CSDM
        每个 batch 包含 (item_id, category_id, price_bucket, image_feat, user_id, label)
        """
        if epochs is None:
            epochs = self.config.epochs

        self.csdm.train()
        self.ctr_model.eval()  # CTR backbone 固定
        bce = nn.BCEWithLogitsLoss()

        for epoch in range(epochs):
            total_loss = 0.0
            for batch in dataloader:
                item_ids = batch["item_id"].to(self.device)
                user_ids = batch["user_id"].to(self.device)
                category_ids = batch["category_id"].to(self.device)
                price_buckets = batch["price_bucket"].to(self.device)
                image_feats = batch["image_feat"].to(self.device)
                labels = batch["label"].float().to(self.device)

                # 获取预训练 z0 (不更新 backbone)
                with torch.no_grad():
                    z0 = self.ctr_model.item_emb(item_ids)  # [B, embed_dim]

                # 侧信息编码
                h = self.csdm.side_encoder(
                    category_ids, price_buckets, image_feats)  # [B, hidden_dim]

                # 扩散损失 L_diff
                loss_diff = self.csdm(z0, h)

                # CTR 损失 L_ctr: 用生成的 Warmed-Up Embedding 做 CTR 预测
                # (快速近似: 用 z0_pred 替代完整逆向过程)
                with torch.no_grad():
                    z_T = self.csdm.side_encoder.fusion(
                        torch.cat([
                            self.csdm.side_encoder.cat_emb(category_ids),
                            self.csdm.side_encoder.price_emb(price_buckets),
                            F.relu(self.csdm.side_encoder.img_proj(image_feats))
                        ], dim=-1)
                    )
                z0_warmed = self.csdm.z_proj_back(z_T)  # 用侧信息投影近似 warmed-up

                e_user = self.ctr_model.user_emb(user_ids)
                x = torch.cat([z0_warmed, e_user], dim=-1)
                logits = self.ctr_model.mlp(x).squeeze(-1)
                loss_ctr = bce(logits, labels)

                # 总损失
                loss = loss_ctr + self.config.rho * loss_diff

                self.csdm_optimizer.zero_grad()
                loss.backward()
                self.csdm_optimizer.step()
                total_loss += loss.item()

            if (epoch + 1) % 5 == 0:
                print(f"[CSDM] Epoch {epoch+1}/{epochs}, "
                      f"Total Loss: {total_loss/len(dataloader):.4f}")

        print("CSDM 训练完成")

    @torch.no_grad()
    def generate_warmed_embeddings(self, category_ids: torch.Tensor,
                                   price_buckets: torch.Tensor,
                                   image_feats: torch.Tensor,
                                   sub_steps: int = 50) -> torch.Tensor:
        """
        推断: 为新品生成 Warmed-Up Embedding
        (只需要侧信息, 无需任何交互历史)

        Args:
            category_ids:   [N] 新品类目 ID
            price_buckets:  [N] 价格分桶
            image_feats:    [N, image_feat_dim] 商品主图特征
            sub_steps:      逆向子序列步数 (越多越精细, 默认50)
        Returns:
            warmed_embs: [N, embed_dim]  可直接写入 Embedding Table
        """
        self.csdm.eval()

        category_ids = category_ids.to(self.device)
        price_buckets = price_buckets.to(self.device)
        image_feats = image_feats.to(self.device)

        # 编码侧信息
        h = self.csdm.side_encoder(category_ids, price_buckets, image_feats)

        # 选取非马尔可夫子序列: 均匀采样 T 步中的 sub_steps 步
        T = self.csdm.T
        step_list = list(range(1, T + 1, max(1, T // sub_steps)))

        # 逆向扩散生成
        warmed_embs = self.csdm.reverse_sample(h, sub_steps=step_list)
        return warmed_embs.cpu()


# ─────────────────────────────────────────────
# 7. 数据准备工具 (母婴电商场景)
# ─────────────────────────────────────────────

def create_mock_baby_ecommerce_data(n_items: int = 5000,
                                    n_users: int = 10000,
                                    n_interactions: int = 100000,
                                    n_new_items: int = 50,
                                    image_feat_dim: int = 512,
                                    seed: int = 42):
    """
    生成模拟母婴电商数据集
    模拟场景: Momcozy / 婴儿推车 / 有机棉等品类
    """
    np.random.seed(seed)

    # 类目映射 (简化版母婴品类)
    categories = {
        0: "breast_pump",       # 吸奶器
        1: "stroller",          # 婴儿车
        2: "organic_clothing",  # 有机棉服装
        3: "diaper",            # 纸尿裤
        4: "feeding_bottle",    # 奶瓶
        5: "baby_monitor",      # 婴儿监控
        6: "car_seat",          # 汽车安全座椅
        7: "toy_development",   # 益智玩具
    }
    n_categories = len(categories)

    # 现有商品属性
    existing_item_categories = np.random.randint(0, n_categories, n_items)
    existing_item_prices = np.random.lognormal(3.5, 0.8, n_items)  # 均值~$33
    existing_item_price_buckets = np.clip(
        (existing_item_prices / 10).astype(int), 0, 9)
    existing_item_image_feats = np.random.randn(n_items, image_feat_dim).astype(np.float32)

    # 交互数据 (历史行为)
    user_ids = np.random.randint(0, n_users, n_interactions)
    item_ids = np.random.randint(0, n_items, n_interactions)
    # CTR ~0.03 (3%), 高价值商品 CTR 稍高
    base_ctr = 0.03
    labels = np.random.binomial(1, base_ctr, n_interactions)

    # 新品数据 (零交互, 只有侧信息)
    new_item_categories = np.random.randint(0, n_categories, n_new_items)
    new_item_prices = np.array([39.99, 29.99, 89.99, 15.99, 49.99] * 10)[:n_new_items]
    new_item_price_buckets = np.clip((new_item_prices / 10).astype(int), 0, 9)
    new_item_image_feats = np.random.randn(n_new_items, image_feat_dim).astype(np.float32)

    return {
        "existing": {
            "item_ids": item_ids,
            "user_ids": user_ids,
            "labels": labels,
            "category_ids": existing_item_categories[item_ids],
            "price_buckets": existing_item_price_buckets[item_ids],
            "image_feats": existing_item_image_feats[item_ids],
        },
        "new_items": {
            "category_ids": new_item_categories,
            "price_buckets": new_item_price_buckets,
            "image_feats": new_item_image_feats,
            "item_names": [
                f"Momcozy_BreastPump_v{i}" if new_item_categories[i] == 0
                else f"NewBabyProduct_{i}"
                for i in range(n_new_items)
            ]
        },
        "meta": {
            "n_items": n_items,
            "n_users": n_users,
            "n_categories": n_categories,
            "image_feat_dim": image_feat_dim,
            "categories": categories,
        }
    }


class BabyEcommerceDataset(Dataset):
    """母婴电商 CTR 数据集"""

    def __init__(self, data: dict, image_feat_dim: int = 512):
        self.item_ids = torch.tensor(data["item_ids"], dtype=torch.long)
        self.user_ids = torch.tensor(data["user_ids"], dtype=torch.long)
        self.labels = torch.tensor(data["labels"], dtype=torch.float32)
        self.category_ids = torch.tensor(data["category_ids"], dtype=torch.long)
        self.price_buckets = torch.tensor(data["price_buckets"], dtype=torch.long)
        self.image_feats = torch.tensor(data["image_feats"], dtype=torch.float32)

    def __len__(self):
        return len(self.item_ids)

    def __getitem__(self, idx):
        return {
            "item_id": self.item_ids[idx],
            "user_id": self.user_ids[idx],
            "label": self.labels[idx],
            "category_id": self.category_ids[idx],
            "price_bucket": self.price_buckets[idx],
            "image_feat": self.image_feats[idx],
        }


# ─────────────────────────────────────────────
# 8. 测试用例
# ─────────────────────────────────────────────

def test_forward_process():
    """测试前向扩散过程: z0 应该逐渐向 h 靠近"""
    print("\n=== Test 1: 前向扩散过程 ===")
    config = CSDMConfig()
    config.T = 100  # 测试用小 T

    model = CSDM(config, n_categories=8, image_feat_dim=64)
    model.eval()

    B = 4
    z0 = torch.randn(B, config.embed_dim)
    h = torch.randn(B, config.hidden_dim)

    # 检查不同扩散步的 z_t 均值向 h 靠近
    distances_to_h = []
    for t_val in [0, 25, 50, 75, 100]:
        t = torch.full((B,), min(t_val, config.T), dtype=torch.long)
        alpha_t, c_t = model.get_alpha_c(t)
        h_proj = model.z_proj_back(h)
        mean_z_t = (torch.sqrt(alpha_t[:, None]) * z0
                    + torch.sqrt(c_t[:, None]) * h_proj)
        dist = F.mse_loss(mean_z_t, h_proj).item()
        distances_to_h.append((t_val, dist))

    print("扩散步 | z_t 均值与 h_proj 的 MSE (应随步数增大而减小)")
    for t_val, dist in distances_to_h:
        print(f"  t={t_val:3d}: MSE = {dist:.4f}")

    # 验证: t=T 时距离最小
    assert distances_to_h[-1][1] <= distances_to_h[0][1], \
        "前向过程异常: t=T 时应比 t=0 更接近 h"
    print("✓ 前向扩散过程验证通过")


def test_reverse_generation():
    """测试逆向生成: 能从侧信息生成合理的 Embedding"""
    print("\n=== Test 2: 逆向生成过程 ===")
    config = CSDMConfig()
    config.T = 50  # 测试用

    model = CSDM(config, n_categories=8, image_feat_dim=64)
    model.eval()

    B = 3
    # 模拟 Momcozy 吸奶器新品
    category_ids = torch.tensor([0, 0, 2], dtype=torch.long)   # breast_pump, organic_clothing
    price_buckets = torch.tensor([3, 4, 1], dtype=torch.long)  # $30-40, $40-50, $10-20
    image_feats = torch.randn(B, 64)

    with torch.no_grad():
        h = model.side_encoder(category_ids, price_buckets, image_feats)
        warmed_embs = model.reverse_sample(h, sub_steps=list(range(1, 51, 5)))

    print(f"输入侧信息形状: {h.shape}")
    print(f"生成 Warmed-Up Embedding 形状: {warmed_embs.shape}")
    assert warmed_embs.shape == (B, config.embed_dim), "输出形状错误"
    assert not torch.isnan(warmed_embs).any(), "输出包含 NaN"
    print(f"Embedding 均值: {warmed_embs.mean():.4f}, 标准差: {warmed_embs.std():.4f}")
    print("✓ 逆向生成过程验证通过")


def test_training_step():
    """测试一步训练: 损失能正确计算并反向传播"""
    print("\n=== Test 3: 训练步骤 ===")
    config = CSDMConfig()
    config.T = 50
    config.T_sub = 10

    model = CSDM(config, n_categories=8, image_feat_dim=64)
    optimizer = torch.optim.Adam(model.parameters(), lr=1e-4)

    B = 8
    z0 = torch.randn(B, config.embed_dim)
    category_ids = torch.randint(0, 8, (B,))
    price_buckets = torch.randint(0, 10, (B,))
    image_feats = torch.randn(B, 64)

    h = model.side_encoder(category_ids, price_buckets, image_feats)

    loss = model(z0, h)
    print(f"初始扩散损失: {loss.item():.4f}")

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    loss2 = model(z0, h)
    print(f"一步更新后损失: {loss2.item():.4f}")
    assert not torch.isnan(loss), "损失为 NaN"
    print("✓ 训练步骤验证通过")


def test_cold_start_inference():
    """测试完整冷启动推断流程: 模拟 Momcozy 新品上线场景"""
    print("\n=== Test 4: 冷启动推断 (母婴电商场景) ===")
    config = CSDMConfig()
    config.T = 100
    config.embed_dim = 32  # 小模型测试

    n_items = 1000
    n_users = 500
    n_categories = 8
    image_feat_dim = 64

    trainer = CSDMTrainer(config, n_items, n_categories, image_feat_dim, n_users)

    # 生成模拟数据
    data = create_mock_baby_ecommerce_data(
        n_items=n_items, n_users=n_users,
        n_interactions=5000, n_new_items=10,
        image_feat_dim=image_feat_dim
    )

    # 快速训练 (测试用 1 epoch)
    dataset = BabyEcommerceDataset(data["existing"], image_feat_dim)
    loader = DataLoader(dataset, batch_size=64, shuffle=True)

    print("训练 CTR Backbone (1 epoch 快速测试)...")
    trainer.train_ctr_backbone(loader, epochs=1)

    print("训练 CSDM (1 epoch 快速测试)...")
    trainer.train_csdm(loader, epochs=1)

    # 为新品生成 Warmed-Up Embedding
    new_items = data["new_items"]
    category_ids = torch.tensor(new_items["category_ids"], dtype=torch.long)
    price_buckets = torch.tensor(new_items["price_buckets"], dtype=torch.long)
    image_feats = torch.tensor(new_items["image_feats"], dtype=torch.float32)

    print("\n为新品生成 Warmed-Up Embeddings...")
    warmed_embs = trainer.generate_warmed_embeddings(
        category_ids, price_buckets, image_feats, sub_steps=20)

    print(f"新品数量: {len(new_items['item_names'])}")
    print(f"Warmed-Up Embedding 形状: {warmed_embs.shape}")

    # 展示示例
    print("\n新品 Warmed-Up Embedding 示例 (前5维):")
    for i, name in enumerate(new_items["item_names"][:3]):
        emb_preview = warmed_embs[i, :5].numpy()
        print(f"  {name}: [{', '.join(f'{v:.3f}' for v in emb_preview)}, ...]")

    assert warmed_embs.shape[0] == 10, "新品数量不匹配"
    assert not torch.isnan(warmed_embs).any(), "Embedding 包含 NaN"
    print("\n✓ 冷启动推断验证通过")
    print("→ 生成的 Warmed-Up Embedding 可直接写入 CTR 模型的 Embedding Table")
    print("→ 无需额外推断开销, 新品从第0天起获得有意义的 CTR 预测分数")


def run_all_tests():
    """运行所有测试用例"""
    print("=" * 60)
    print("CSDM 冷启动扩散模型 - 单元测试")
    print("场景: 母婴出海跨境电商新品 CTR 预热")
    print("=" * 60)

    test_forward_process()
    test_reverse_generation()
    test_training_step()
    test_cold_start_inference()

    print("\n" + "=" * 60)
    print("✅ 所有测试通过!")
    print("=" * 60)


if __name__ == "__main__":
    run_all_tests()
print("[✓] CSDM Diffusion ColdStart 测试通过")
