"""
精排模型核心积木 (Layers):
  - FeatureEmbedding: 稀疏特征 + 连续分桶 Embedding，且保证候选视频与历史序列共享同一套 ID Embedding 空间
  - ActionAwareMeanPoolEncoder: Day 1 序列基线 (融合 video + author + tag + action + dur_bkt + time_delta)
    -> Day 2 可直接在这里平替扩展为 DIN (Target Attention) 与 Causal Transformer / HSTU + KV-Cache！
  - DCNv2CrossNet: 字节/工业界精排标配的显式高阶特征交叉层
  - MLP: 标准 LayerNorm + SiLU + Dropout 前馈网络
"""
from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn


class MLP(nn.Module):
    """工业级推荐 MLP 模块 (Linear + LayerNorm + SiLU + Dropout)。"""

    def __init__(
        self,
        in_dim: int,
        hidden_dims: list[int],
        dropout: float = 0.1,
        activate_last: bool = True,
    ) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        prev = in_dim
        for i, h in enumerate(hidden_dims):
            layers.append(nn.Linear(prev, h))
            is_last = i == len(hidden_dims) - 1
            if not is_last or activate_last:
                layers.append(nn.LayerNorm(h))
                layers.append(nn.SiLU())
                if dropout > 0:
                    layers.append(nn.Dropout(dropout))
            prev = h
        self.net = nn.Sequential(*layers)
        self.out_dim = prev

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DCNv2CrossNet(nn.Module):
    """
    DCNv2 (Low-Rank Matrix Cross Network):
      x_{l+1} = x_0 * (U_l (V_l^T x_l) + b_l) + x_l
    用低秩分解 U_l, V_l 将参数量和算力从 O(D^2) 降到 O(2*D*r)，
    在精排高维拼接特征上比全连接 MLP 更高效捕捉显式多阶交叉。
    """

    def __init__(self, in_dim: int, num_layers: int = 3, low_rank: int = 64) -> None:
        super().__init__()
        self.num_layers = num_layers
        rank = min(low_rank, in_dim)
        self.v_layers = nn.ModuleList([nn.Linear(in_dim, rank, bias=False) for _ in range(num_layers)])
        self.u_layers = nn.ModuleList([nn.Linear(rank, in_dim, bias=True) for _ in range(num_layers)])
        self.norms = nn.ModuleList([nn.LayerNorm(in_dim) for _ in range(num_layers)])

    def forward(self, x0: torch.Tensor) -> torch.Tensor:
        xl = x0
        for v_layer, u_layer, norm in zip(self.v_layers, self.u_layers, self.norms):
            cross = x0 * u_layer(v_layer(xl))
            xl = norm(xl + cross)
        return xl


class FeatureEmbedding(nn.Module):
    """
    统一特征编码层:
    - 对所有 sparse_cols 与 dense_bkt_cols 建立 Embedding 表；
    - 对历史序列中的 video_id / author_id / primary_tag / duration_sec_bkt **严格共享**
      对应的主 Embedding 表，避免冷启动割裂并大幅减少显存占用！
    - 额外为序列独有的 `action_token` 与 `time_delta_bucket` 建立独立 Embedding 表。
    """

    def __init__(self, meta: dict[str, Any], embed_dim: int = 16) -> None:
        super().__init__()
        self.meta = meta
        self.embed_dim = embed_dim
        self.sparse_cols: list[str] = meta["sparse_cols"]
        self.dense_bkt_cols: list[str] = meta["dense_bkt_cols"]
        self.num_dense_norm = len(meta["dense_norm_cols"])

        # 稀疏特征 Embedding 表 (padding_idx=0 保证 <PAD> 恒为零向量)
        self.sparse_embs = nn.ModuleDict(
            {
                col: nn.Embedding(int(meta["sparse_vocab_sizes"][col]), embed_dim, padding_idx=0)
                for col in self.sparse_cols
            }
        )
        # 连续特征分桶 Embedding 表
        self.dense_bkt_embs = nn.ModuleDict(
            {
                col: nn.Embedding(int(meta["dense_bucket_sizes"][col]), embed_dim, padding_idx=0)
                for col in self.dense_bkt_cols
            }
        )
        # 历史序列专属的动作与相对时间差 Embedding
        self.seq_action_emb = nn.Embedding(int(meta["action_vocab_size"]), embed_dim, padding_idx=0)
        self.seq_time_delta_emb = nn.Embedding(int(meta["time_delta_buckets"]), embed_dim, padding_idx=0)

        # 将单个历史事件 (video + author + tag + dur + action + time_delta) 投影为统一 Token 向量
        self.seq_token_proj = nn.Sequential(
            nn.Linear(embed_dim * 6, embed_dim * 2),
            nn.LayerNorm(embed_dim * 2),
            nn.SiLU(),
        )
        self.seq_token_dim = embed_dim * 2

        # 输出总维度 = 所有稀疏特征 + 所有连续分桶特征 + 原始标准化连续特征 + 序列聚合向量
        self.flat_static_dim = (
            len(self.sparse_cols) * embed_dim
            + len(self.dense_bkt_cols) * embed_dim
            + self.num_dense_norm
        )

        # 记录目标视频关键列索引，供 Day 2 Target Attention (DIN / Cross-Attention) 快速提取 Query
        self.target_video_col_idx = self.sparse_cols.index("video_id")
        self.target_author_col_idx = self.sparse_cols.index("author_id")
        self.target_tag_col_idx = self.sparse_cols.index("primary_tag")

        self._init_weights()

    def _init_weights(self) -> None:
        for emb in list(self.sparse_embs.values()) + list(self.dense_bkt_embs.values()):
            nn.init.normal_(emb.weight, mean=0.0, std=0.02)
            with torch.no_grad():
                emb.weight[0].zero_()
        nn.init.normal_(self.seq_action_emb.weight, mean=0.0, std=0.02)
        nn.init.normal_(self.seq_time_delta_emb.weight, mean=0.0, std=0.02)
        with torch.no_grad():
            self.seq_action_emb.weight[0].zero_()
            self.seq_time_delta_emb.weight[0].zero_()

    def embed_static(
        self,
        sparse_x: torch.Tensor,
        dense_norm_x: torch.Tensor,
        dense_bkt_x: torch.Tensor,
    ) -> torch.Tensor:
        """编码静态与上下文特征，输出 [B, flat_static_dim]。"""
        emb_list = [self.sparse_embs[col](sparse_x[:, i]) for i, col in enumerate(self.sparse_cols)]
        emb_list.extend(
            self.dense_bkt_embs[col](dense_bkt_x[:, i]) for i, col in enumerate(self.dense_bkt_cols)
        )
        emb_list.append(dense_norm_x)
        return torch.cat(emb_list, dim=-1)

    def embed_sequence_tokens(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """
        将用户历史行为序列编码为 Action-Aware Token 序列: [B, L, seq_token_dim]。
        每个历史节点同时包含: (看什么视频, 哪个作者, 什么标签, 多长视频, 做了什么动作, 距今多久)。
        """
        e_vid = self.sparse_embs["video_id"](batch["seq_video"])
        e_auth = self.sparse_embs["author_id"](batch["seq_author"])
        e_tag = self.sparse_embs["primary_tag"](batch["seq_tag"])
        e_dur = self.dense_bkt_embs["duration_sec_bkt"](batch["seq_dur_bkt"])
        e_act = self.seq_action_emb(batch["seq_action"])
        e_td = self.seq_time_delta_emb(batch["seq_time_delta"])

        raw_tok = torch.cat([e_vid, e_auth, e_tag, e_dur, e_act, e_td], dim=-1)
        return self.seq_token_proj(raw_tok)


class ActionAwareMeanPoolEncoder(nn.Module):
    """
    Day 1 序列编码基线: Masked Mean Pooling。
    (Day 2 将在此基础上新增 DIN Target Attention 与 Causal Transformer / HSTU Encoder 进行严格消融对比！)
    """

    def __init__(self, token_dim: int) -> None:
        super().__init__()
        self.out_dim = token_dim

    def forward(self, seq_tokens: torch.Tensor, seq_mask: torch.Tensor) -> torch.Tensor:
        # seq_tokens: [B, L, D], seq_mask: [B, L] (bool)
        mask_f = seq_mask.unsqueeze(-1).to(seq_tokens.dtype)
        summed = (seq_tokens * mask_f).sum(dim=1)
        denom = mask_f.sum(dim=1).clamp(min=1.0)
        return summed / denom
