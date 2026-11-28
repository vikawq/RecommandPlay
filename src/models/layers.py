"""
精排模型核心积木 (Plan A 升级版):
  - FeatureEmbedding:
      * 共享稀疏与连续分桶 Embedding;
      * 序列 Token 升级为 7 维语义融合 (video + author + tag + seq_dur + action + play_ratio_bkt + time_delta);
      * 同时支持短期实时序列 (`embed_sequence_tokens`) 与 SIM 长期检索序列 (`embed_sim_sequence_tokens`);
      * 提供 `embed_domain_context()` 提取多场景/个性化先验向量 (tab + user_active_degree + user_id/author_id)，
        供 PEPNet (EPNet + PPNet) 做逐通道门控调制！
  - GateNU (PEPNet, KDD 2023 快手原厂论文): `2 * sigmoid(MLP(x))` 门控神经单元
  - DCNv2CrossNet & MLP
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


class GateNU(nn.Module):
    """
    【快手 KDD 2023 PEPNet 核心算子: Gate Neural Unit】
      gate = gamma * sigmoid(W2 * SiLU(W1 * prior_emb))  (gamma=2.0)
    初始化末层 bias=0, weight 极小 -> 训练初期 gate ≈ 1.0 (恒等映射)，
    随后平滑学习不同 `tab` 场景和不同活跃度用户对各特征/隐藏通道的个性化放大与抑制！
    """

    def __init__(self, in_dim: int, out_dim: int, hidden_dim: int = 64, gamma: float = 2.0) -> None:
        super().__init__()
        self.gamma = gamma
        self.fc1 = nn.Linear(in_dim, hidden_dim)
        self.act = nn.SiLU()
        self.fc2 = nn.Linear(hidden_dim, out_dim)
        # 末层近零初始化，确保训练起点 gate ≈ 1.0，不破坏预训练/初期梯度流
        nn.init.zeros_(self.fc2.bias)
        nn.init.normal_(self.fc2.weight, mean=0.0, std=0.01)

    def forward(self, prior: torch.Tensor) -> torch.Tensor:
        return self.gamma * torch.sigmoid(self.fc2(self.act(self.fc1(prior))))


class DCNv2CrossNet(nn.Module):
    """DCNv2 (Low-Rank Matrix Cross Network)。"""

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
    """统一特征编码层 (Plan A 升级版: 支持 7 维动作序列 Token + SIM + PEPNet 场景先验)。"""

    def __init__(self, meta: dict[str, Any], embed_dim: int = 16, seq_token_dim: int = 64) -> None:
        super().__init__()
        self.meta = meta
        self.embed_dim = embed_dim
        self.seq_token_dim = seq_token_dim
        self.sparse_cols: list[str] = meta["sparse_cols"]
        self.dense_bkt_cols: list[str] = meta["dense_bkt_cols"]
        self.num_dense_norm = len(meta["dense_norm_cols"])

        self.sparse_embs = nn.ModuleDict(
            {
                col: nn.Embedding(int(meta["sparse_vocab_sizes"][col]), embed_dim, padding_idx=0)
                for col in self.sparse_cols
            }
        )
        self.dense_bkt_embs = nn.ModuleDict(
            {
                col: nn.Embedding(int(meta["dense_bucket_sizes"][col]), embed_dim, padding_idx=0)
                for col in self.dense_bkt_cols
            }
        )

        # 序列专属 Embedding 表
        self.seq_dur_emb = nn.Embedding(int(meta.get("seq_dur_buckets", 16)), embed_dim, padding_idx=0)
        self.seq_action_emb = nn.Embedding(int(meta["action_vocab_size"]), embed_dim, padding_idx=0)
        self.seq_pr_emb = nn.Embedding(int(meta.get("play_ratio_buckets", 11)), embed_dim, padding_idx=0)
        self.seq_time_delta_emb = nn.Embedding(int(meta["time_delta_buckets"]), embed_dim, padding_idx=0)

        # 7 维历史事件融合: (video, author, tag, seq_dur, action, play_ratio_bkt, time_delta)
        self.seq_token_proj = nn.Sequential(
            nn.Linear(embed_dim * 7, seq_token_dim),
            nn.LayerNorm(seq_token_dim),
            nn.SiLU(),
        )

        # 候选视频 Query 投影 (对齐 seq_token_dim 空间)
        self.target_item_proj = nn.Sequential(
            nn.Linear(embed_dim * 4, seq_token_dim),
            nn.LayerNorm(seq_token_dim),
            nn.SiLU(),
        )

        self.flat_static_dim = (
            len(self.sparse_cols) * embed_dim
            + len(self.dense_bkt_cols) * embed_dim
            + self.num_dense_norm
            + 1
        )

        # 关键列索引缓存
        self.col_idx = {c: i for i, c in enumerate(self.sparse_cols)}
        self.target_dur_bkt_idx = self.dense_bkt_cols.index("duration_sec_bkt")

        # PEPNet 场景与个性化先验维度:
        #   - EPNet prior: tab + user_active_degree + hour_bucket (3 * embed_dim)
        #   - PPNet prior: tab + user_active_degree + user_id(sg) + author_id(sg) (4 * embed_dim)
        self.ep_prior_dim = embed_dim * 3
        self.pp_prior_dim = embed_dim * 4

        self._init_weights()

    def _init_weights(self) -> None:
        all_embs = (
            list(self.sparse_embs.values())
            + list(self.dense_bkt_embs.values())
            + [self.seq_dur_emb, self.seq_action_emb, self.seq_pr_emb, self.seq_time_delta_emb]
        )
        for emb in all_embs:
            nn.init.normal_(emb.weight, mean=0.0, std=0.02)
            with torch.no_grad():
                emb.weight[0].zero_()

    def embed_static(
        self,
        sparse_x: torch.Tensor,
        dense_norm_x: torch.Tensor,
        dense_bkt_x: torch.Tensor,
        is_valid_duration: torch.Tensor,
    ) -> torch.Tensor:
        emb_list = [self.sparse_embs[col](sparse_x[:, i]) for i, col in enumerate(self.sparse_cols)]
        emb_list.extend(
            self.dense_bkt_embs[col](dense_bkt_x[:, i]) for i, col in enumerate(self.dense_bkt_cols)
        )
        emb_list.append(dense_norm_x)
        emb_list.append(is_valid_duration.unsqueeze(-1).to(dense_norm_x.dtype))
        return torch.cat(emb_list, dim=-1)

    def embed_pepnet_priors(self, sparse_x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        提取 PEPNet 所需的场景先验 (EPNet) 与个性化先验 (PPNet):
        注意按快手 PEPNet 原论文实践，对高基数 user_id / author_id 在 Gate 支路做 `.detach()` (Stop-Gradient)，
        避免 Gate 分支反向传播放大 ID 过拟合！
        """
        e_tab = self.sparse_embs["tab"](sparse_x[:, self.col_idx["tab"]])
        e_act = self.sparse_embs["user_active_degree"](sparse_x[:, self.col_idx["user_active_degree"]])
        e_hr = self.sparse_embs["hour_bucket"](sparse_x[:, self.col_idx["hour_bucket"]])
        e_uid = self.sparse_embs["user_id"](sparse_x[:, self.col_idx["user_id"]]).detach()
        e_aid = self.sparse_embs["author_id"](sparse_x[:, self.col_idx["author_id"]]).detach()

        ep_prior = torch.cat([e_tab, e_act, e_hr], dim=-1)
        pp_prior = torch.cat([e_tab, e_act, e_uid, e_aid], dim=-1)
        return ep_prior, pp_prior

    def embed_target_item(
        self,
        sparse_x: torch.Tensor,
        dense_bkt_x: torch.Tensor,
    ) -> torch.Tensor:
        e_vid = self.sparse_embs["video_id"](sparse_x[:, self.col_idx["video_id"]])
        e_auth = self.sparse_embs["author_id"](sparse_x[:, self.col_idx["author_id"]])
        e_tag = self.sparse_embs["primary_tag"](sparse_x[:, self.col_idx["primary_tag"]])
        e_dur = self.dense_bkt_embs["duration_sec_bkt"](dense_bkt_x[:, self.target_dur_bkt_idx])
        return self.target_item_proj(torch.cat([e_vid, e_auth, e_tag, e_dur], dim=-1))

    def _embed_seq_fields(
        self,
        vid: torch.Tensor,
        auth: torch.Tensor,
        tag: torch.Tensor,
        dur: torch.Tensor,
        act: torch.Tensor,
        pr: torch.Tensor,
        td: torch.Tensor,
    ) -> torch.Tensor:
        e_vid = self.sparse_embs["video_id"](vid)
        e_auth = self.sparse_embs["author_id"](auth)
        e_tag = self.sparse_embs["primary_tag"](tag)
        e_dur = self.seq_dur_emb(dur.clamp(min=0, max=self.seq_dur_emb.num_embeddings - 1))
        e_act = self.seq_action_emb(act)
        e_pr = self.seq_pr_emb(pr.clamp(min=0, max=self.seq_pr_emb.num_embeddings - 1))
        e_td = self.seq_time_delta_emb(td)
        return self.seq_token_proj(torch.cat([e_vid, e_auth, e_tag, e_dur, e_act, e_pr, e_td], dim=-1))

    def embed_sequence_tokens(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """编码短期实时行为序列: [B, L_short, seq_token_dim]。"""
        return self._embed_seq_fields(
            batch["seq_video"],
            batch["seq_author"],
            batch["seq_tag"],
            batch["seq_dur_bkt"],
            batch["seq_action"],
            batch["seq_pr_bkt"],
            batch["seq_time_delta"],
        )

    def embed_sim_sequence_tokens(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """编码 SIM 长期跨万条历史检索序列: [B, L_sim, seq_token_dim] (共享同一套投影与 Embedding)。"""
        return self._embed_seq_fields(
            batch["sim_video"],
            batch["sim_author"],
            batch["sim_tag"],
            batch["sim_dur_bkt"],
            batch["sim_action"],
            batch["sim_pr_bkt"],
            batch["sim_time_delta"],
        )
