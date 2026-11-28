"""
Day 2 核心序列建模模块 (从传统精排走向推荐大模型 Scaling):
  1. MeanPoolEncoder           (Day 1 基线): 无目标感知的 Masked Mean Pooling
  2. DINTargetAttentionEncoder (Day 2 必做): 经典 DIN Target Attention，用候选视频
     (video + author + tag + duration) 作为 Query 精准激活历史序列中的相关兴趣；
     即使候选视频是冷启新视频 (video_id=<OOV>)，依然能通过 author/tag/duration 命中历史！
  3. HSTUTransformerEncoder    (Day 2/3 核心亮点):
     - 使用 PyTorch 2.x 原生 SDPA (在 RTX 4080 BF16 下自动走 FlashAttention / Memory-Efficient 算子)
       对用户超长动作序列做 Causal Self-Attention (带相对位置偏置 + Pre-Norm + SwiGLU FFN)；
     - 顶部接入 Target Cross-Attention，将 User 侧序列编码与 Candidate 侧交互显式解耦！
     - 内置 `encode_user_sequence()` 与 `cross_attend_candidates()` 两个解耦接口，
       Day 3 可直接用于 `1 User × 200 Candidates` KV-Cache 共享推理加速 Benchmark！
"""
from __future__ import annotations

import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class MeanPoolEncoder(nn.Module):
    """Day 1 基线: 忽略候选视频，仅对有效历史 Token 做 Masked Mean Pooling。"""

    def __init__(self, token_dim: int) -> None:
        super().__init__()
        self.out_dim = token_dim

    def forward(
        self,
        seq_tokens: torch.Tensor,
        seq_mask: torch.Tensor,
        target_query: torch.Tensor | None = None,
    ) -> torch.Tensor:
        mask_f = seq_mask.unsqueeze(-1).to(seq_tokens.dtype)
        summed = (seq_tokens * mask_f).sum(dim=1)
        denom = mask_f.sum(dim=1).clamp(min=1.0)
        return summed / denom


class DINTargetAttentionEncoder(nn.Module):
    """
    DIN (Deep Interest Network, KDD 2018) Target Attention 序列编码器:
      给定候选视频表征 q [B, D] 与历史行为序列 K [B, L, D]:
      构造经典四元局部激活特征 [q, k, q - k, q * k] -> Local Activation MLP -> 标量权重 -> 加权池化。
      同时拼接一个全局 Masked Mean Pool 向量 (捕捉用户长期稳定兴趣底色)，输出维度 2 * D。
    """

    def __init__(self, token_dim: int, hidden_dim: int = 64, dropout: float = 0.1) -> None:
        super().__init__()
        self.attn_mlp = nn.Sequential(
            nn.Linear(token_dim * 4, hidden_dim),
            nn.LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )
        self.out_proj = nn.Sequential(
            nn.Linear(token_dim * 2, token_dim),
            nn.LayerNorm(token_dim),
            nn.SiLU(),
        )
        self.out_dim = token_dim

    def forward(
        self,
        seq_tokens: torch.Tensor,
        seq_mask: torch.Tensor,
        target_query: torch.Tensor,
    ) -> torch.Tensor:
        # seq_tokens: [B, L, D], target_query: [B, D], seq_mask: [B, L] (bool)
        B, L, D = seq_tokens.shape
        q_exp = target_query.unsqueeze(1).expand(B, L, D)

        # DIN 经典四元交互特征: 显式刻画候选视频与每条历史记录的相似度与差异度
        din_in = torch.cat([q_exp, seq_tokens, q_exp - seq_tokens, q_exp * seq_tokens], dim=-1)
        scores = self.attn_mlp(din_in).squeeze(-1)  # [B, L]

        # 防止全空历史序列导致 softmax(全 -inf) 出 NaN
        has_hist = seq_mask.any(dim=1, keepdim=True)  # [B, 1]
        masked_scores = scores.masked_fill(~seq_mask, -1e4)
        attn_w = torch.softmax(masked_scores, dim=-1) * has_hist.to(scores.dtype)  # [B, L]

        # 目标激活兴趣向量 [B, D]
        target_interest = torch.bmm(attn_w.unsqueeze(1), seq_tokens).squeeze(1)

        # 同时保留全局平均兴趣作为残差底色 [B, D]
        mask_f = seq_mask.unsqueeze(-1).to(seq_tokens.dtype)
        mean_interest = (seq_tokens * mask_f).sum(dim=1) / mask_f.sum(dim=1).clamp(min=1.0)

        return self.out_proj(torch.cat([target_interest, mean_interest], dim=-1))


class SwiGLUFFN(nn.Module):
    """现代大模型标配 SwiGLU 前馈层 (LLaMA / HSTU 同款)。"""

    def __init__(self, d_model: int, hidden_dim: int, dropout: float = 0.1) -> None:
        super().__init__()
        self.w_gate_up = nn.Linear(d_model, hidden_dim * 2, bias=False)
        self.w_down = nn.Linear(hidden_dim, d_model, bias=False)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gate, up = self.w_gate_up(x).chunk(2, dim=-1)
        return self.w_down(self.dropout(F.silu(gate) * up))


class CausalSelfAttnBlock(nn.Module):
    """
    Pre-Norm Causal Transformer Block (使用 PyTorch 2.x 原生 SDPA，RTX 4080 BF16 自动加速)。
    支持右对齐 Padding 序列的因果自注意力掩码，避免未来历史泄露给早期历史。
    """

    def __init__(self, d_model: int, num_heads: int = 4, dropout: float = 0.1) -> None:
        super().__init__()
        assert d_model % num_heads == 0, f"d_model ({d_model}) 必须能被 num_heads ({num_heads}) 整除"
        self.d_model = d_model
        self.num_heads = num_heads
        self.head_dim = d_model // num_heads
        self.dropout_p = dropout

        self.norm1 = nn.LayerNorm(d_model)
        self.qkv_proj = nn.Linear(d_model, d_model * 3, bias=False)
        self.out_proj = nn.Linear(d_model, d_model, bias=False)
        self.resid_drop = nn.Dropout(dropout)

        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = SwiGLUFFN(d_model, hidden_dim=d_model * 2, dropout=dropout)

    def forward(self, x: torch.Tensor, attn_mask: torch.Tensor | None) -> torch.Tensor:
        # x: [B, L, D]
        B, L, D = x.shape
        h = self.norm1(x)
        qkv = self.qkv_proj(h).view(B, L, 3, self.num_heads, self.head_dim)
        q, k, v = qkv.unbind(dim=2)
        # 转置为 SDPA 期望的 [B, H, L, Dh]
        q = q.transpose(1, 2)
        k = k.transpose(1, 2)
        v = v.transpose(1, 2)

        attn_out = F.scaled_dot_product_attention(
            q,
            k,
            v,
            attn_mask=attn_mask,
            dropout_p=self.dropout_p if self.training else 0.0,
            is_causal=False,  # 已在 attn_mask 中精确融合了因果掩码 + padding 掩码
        )
        attn_out = attn_out.transpose(1, 2).contiguous().view(B, L, D)
        x = x + self.resid_drop(self.out_proj(attn_out))
        x = x + self.resid_drop(self.ffn(self.norm2(x)))
        return x


class HSTUTransformerEncoder(nn.Module):
    """
    推荐大模型风格序列编码器 (Causal Transformer / HSTU-style + 解耦 Target Cross-Attention):
    1. **User 侧自注意力编码 (`encode_user_sequence`)**:
       对用户最近 L 条 Action-Aware 行为序列加可学习近因位置编码，过 N 层 Causal Self-Attention，
       提取高阶兴趣演进表征 `H_seq [B, L, D]`，并预投影出 Cross-Attention 所需的 `(K_cache, V_cache)`！
    2. **Candidate 侧交叉打分 (`cross_attend_candidates`)**:
       用候选视频表征 `target_query` 作为 Query，直接对 `(K_cache, V_cache)` 做 Multi-Head Cross-Attention！
    3. **【Day 3 AI Infra 亮点预埋】**:
       在线精排 `1 User × 200 Candidates` 推理时:
       - `encode_user_sequence` 只需算 **1 次** (O(L^2))，产出 KV-Cache；
       - `cross_attend_candidates` 批量对 200 个候选并行打分 (O(N * L))，
         彻底避免把 User 序列重复复制 200 份过 Transformer 的算力爆炸！
    """

    def __init__(
        self,
        token_dim: int,
        num_layers: int = 2,
        num_heads: int = 4,
        max_pos_len: int = 1024,
        dropout: float = 0.1,
    ) -> None:
        super().__init__()
        self.d_model = token_dim
        self.num_heads = num_heads
        self.head_dim = token_dim // num_heads
        self.max_pos_len = max_pos_len
        self.out_dim = token_dim

        # 近因位置编码 (index 0 表示最近一次行为，index L-1 表示最远一次行为，适配任意动态 seq_len)
        self.recency_pos_emb = nn.Embedding(max_pos_len, token_dim)
        self.in_drop = nn.Dropout(dropout)

        self.blocks = nn.ModuleList(
            [CausalSelfAttnBlock(token_dim, num_heads=num_heads, dropout=dropout) for _ in range(num_layers)]
        )
        self.final_norm = nn.LayerNorm(token_dim)

        # Target Cross-Attention 投影层 (显式拆分 Q 与 K/V，天然支持 KV-Cache 共享)
        self.cross_q_proj = nn.Linear(token_dim, token_dim, bias=False)
        self.cross_kv_proj = nn.Linear(token_dim, token_dim * 2, bias=False)
        self.cross_out_proj = nn.Linear(token_dim, token_dim, bias=False)

        # 融合 [Cross-Attention 兴趣, 最近一次有效行为表征]
        self.fuse_proj = nn.Sequential(
            nn.Linear(token_dim * 2, token_dim),
            nn.LayerNorm(token_dim),
            nn.SiLU(),
        )

    def _build_causal_padding_mask(self, seq_mask: torch.Tensor) -> torch.Tensor:
        """
        构造 [B, 1, L, L] 布尔注意力掩码:
        - 下三角因果约束 (位置 i 只能看 <= i 的历史);
        - Key 侧屏蔽 PAD 位置;
        - 对角线强制置 True，确保即使某行全是 PAD 也不会在 softmax 时产生 NaN。
        """
        B, L = seq_mask.shape
        device = seq_mask.device
        causal = torch.tril(torch.ones((L, L), dtype=torch.bool, device=device))  # [L, L]
        key_valid = seq_mask.unsqueeze(1).unsqueeze(2)  # [B, 1, 1, L]
        mask = causal.unsqueeze(0).unsqueeze(0) & key_valid  # [B, 1, L, L]
        diag = torch.eye(L, dtype=torch.bool, device=device).unsqueeze(0).unsqueeze(0)
        return mask | diag

    def encode_user_sequence(
        self,
        seq_tokens: torch.Tensor,
        seq_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """
        User 侧独立编码器 (精排推理时每个请求仅执行一次！):
        返回:
          - k_cache:   [B, H, L, Dh]  供多候选共享的 Key Cache
          - v_cache:   [B, H, L, Dh]  供多候选共享的 Value Cache
          - last_repr: [B, D]         用户最近一次有效交互的深层状态
        """
        B, L, D = seq_tokens.shape
        # 右对齐序列: 位置 L-1 是最近行为 (recency=0), 位置 0 是最远行为 (recency=L-1)
        pos_ids = torch.arange(L - 1, -1, -1, device=seq_tokens.device).clamp(max=self.max_pos_len - 1)
        x = self.in_drop(seq_tokens + self.recency_pos_emb(pos_ids).unsqueeze(0))

        attn_mask = self._build_causal_padding_mask(seq_mask)
        for blk in self.blocks:
            x = blk(x, attn_mask)
        x = self.final_norm(x)

        # 生成 Cross-Attention 专用的 KV-Cache
        kv = self.cross_kv_proj(x).view(B, L, 2, self.num_heads, self.head_dim)
        k_cache, v_cache = kv.unbind(dim=2)
        k_cache = k_cache.transpose(1, 2).contiguous()  # [B, H, L, Dh]
        v_cache = v_cache.transpose(1, 2).contiguous()  # [B, H, L, Dh]

        # 因为序列右对齐，最后一个位置 x[:, -1, :] 即为最近一次有效交互的上下文表示 (空历史时置零)
        has_hist = seq_mask.any(dim=1, keepdim=True).to(x.dtype)
        last_repr = x[:, -1, :] * has_hist
        return k_cache, v_cache, last_repr

    def cross_attend_candidates(
        self,
        k_cache: torch.Tensor,
        v_cache: torch.Tensor,
        last_repr: torch.Tensor,
        seq_mask: torch.Tensor,
        target_queries: torch.Tensor,
    ) -> torch.Tensor:
        """
        Candidate 侧 Cross-Attention 批量打分:
        - 训练模式: target_queries 形状 [B, D] (每个样本 1 个候选) -> 返回 [B, D]
        - 推理模式 (Day 3 KV-Cache 共享): target_queries 形状 [B, N, D] (每用户 N=200 个候选) -> 返回 [B, N, D]
        """
        single_cand = target_queries.dim() == 2
        if single_cand:
            target_queries = target_queries.unsqueeze(1)  # [B, 1, D]

        B, N, D = target_queries.shape
        L = k_cache.shape[2]

        q = self.cross_q_proj(target_queries).view(B, N, self.num_heads, self.head_dim).transpose(1, 2)  # [B, H, N, Dh]
        # 显式计算 scaled dot-product (N 维度极小，直接 bmm/matmul 稳定处理全空历史 mask)
        scores = torch.matmul(q, k_cache.transpose(-2, -1)) / math.sqrt(self.head_dim)  # [B, H, N, L]

        has_hist = seq_mask.any(dim=1, keepdim=True).unsqueeze(1).unsqueeze(2)  # [B, 1, 1, 1]
        key_mask = seq_mask.unsqueeze(1).unsqueeze(2)  # [B, 1, 1, L]
        scores = scores.masked_fill(~key_mask, -1e4)
        attn_w = torch.softmax(scores, dim=-1) * has_hist.to(scores.dtype)

        ctx = torch.matmul(attn_w, v_cache)  # [B, H, N, Dh]
        ctx = ctx.transpose(1, 2).contiguous().view(B, N, D)
        ctx = self.cross_out_proj(ctx)

        last_exp = last_repr.unsqueeze(1).expand(B, N, D)
        out = self.fuse_proj(torch.cat([ctx, last_exp], dim=-1))
        return out.squeeze(1) if single_cand else out

    def forward(
        self,
        seq_tokens: torch.Tensor,
        seq_mask: torch.Tensor,
        target_query: torch.Tensor,
    ) -> torch.Tensor:
        k_cache, v_cache, last_repr = self.encode_user_sequence(seq_tokens, seq_mask)
        return self.cross_attend_candidates(k_cache, v_cache, last_repr, seq_mask, target_query)


def build_sequence_encoder(
    encoder_name: str,
    token_dim: int,
    train_cfg: dict,
) -> nn.Module:
    """序列编码器工厂: 支持 mean_pool / din / hstu 一键切换消融。"""
    name = encoder_name.lower()
    dropout = float(train_cfg.get("dropout", 0.1))
    if name == "mean_pool":
        return MeanPoolEncoder(token_dim)
    if name == "din":
        return DINTargetAttentionEncoder(token_dim, hidden_dim=max(64, token_dim * 2), dropout=dropout)
    if name == "hstu":
        return HSTUTransformerEncoder(
            token_dim=token_dim,
            num_layers=int(train_cfg.get("hstu_layers", 2)),
            num_heads=int(train_cfg.get("hstu_heads", 4)),
            max_pos_len=int(train_cfg.get("hstu_max_pos", 1024)),
            dropout=dropout,
        )
    raise ValueError(f"未知 seq_encoder: {encoder_name} (支持: mean_pool, din, hstu)")
