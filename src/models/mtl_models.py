"""
Day 1 多目标精排模型库:
  1. SharedBottomMTL (V0 基线): 共享 DCNv2 + MLP 底座 + 4 个独立任务塔
  2. MMoEMTL (V1 基线): DCNv2 + 多专家混合网络 (Multi-gate Mixture-of-Experts)，
     每个任务通过独立 Gate 动态组合 Expert，缓解多目标梯度冲突

输出 4 个预测头:
  - long_view  : logit (BCEWithLogitsLoss)
  - is_like    : logit (BCEWithLogitsLoss)
  - is_hate    : logit (BCEWithLogitsLoss)
  - watch_time : 标量预测 (HuberLoss / SmoothL1Loss，支持 log_play_time 或 Day 2 的 d2q_quantile)
"""
from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from src.models.layers import ActionAwareMeanPoolEncoder, DCNv2CrossNet, FeatureEmbedding, MLP

TASK_NAMES = ("long_view", "is_like", "is_hate", "watch_time")


class BaseMTLModel(nn.Module):
    """多目标精排基类，封装共享特征嵌入、序列编码与 DCNv2 显式交互。"""

    def __init__(self, meta: dict[str, Any], train_cfg: dict[str, Any]) -> None:
        super().__init__()
        embed_dim = int(train_cfg.get("embed_dim", 16))
        dcn_layers = int(train_cfg.get("dcn_layers", 3))

        self.feature_emb = FeatureEmbedding(meta, embed_dim=embed_dim)
        self.seq_encoder = ActionAwareMeanPoolEncoder(self.feature_emb.seq_token_dim)

        self.input_dim = self.feature_emb.flat_static_dim + self.seq_encoder.out_dim
        self.cross_net = DCNv2CrossNet(self.input_dim, num_layers=dcn_layers, low_rank=64)

    def encode_features(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        static_vec = self.feature_emb.embed_static(
            batch["sparse_x"], batch["dense_norm_x"], batch["dense_bkt_x"]
        )
        seq_tokens = self.feature_emb.embed_sequence_tokens(batch)
        seq_vec = self.seq_encoder(seq_tokens, batch["seq_mask"])
        x = torch.cat([static_vec, seq_vec], dim=-1)
        return self.cross_net(x)


class SharedBottomMTL(BaseMTLModel):
    """V0 基线: Shared-Bottom 多目标网络。"""

    def __init__(self, meta: dict[str, Any], train_cfg: dict[str, Any]) -> None:
        super().__init__(meta, train_cfg)
        expert_dims = list(train_cfg.get("expert_dims", [256, 128]))
        tower_dims = list(train_cfg.get("tower_dims", [64]))
        dropout = float(train_cfg.get("dropout", 0.1))

        self.shared_trunk = MLP(self.input_dim, expert_dims, dropout=dropout)
        trunk_dim = self.shared_trunk.out_dim

        self.towers = nn.ModuleDict(
            {
                task: nn.Sequential(
                    MLP(trunk_dim, tower_dims, dropout=dropout),
                    nn.Linear(tower_dims[-1], 1),
                )
                for task in TASK_NAMES
            }
        )

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        h = self.shared_trunk(self.encode_features(batch))
        return {task: self.towers[task](h).squeeze(-1) for task in TASK_NAMES}


class MMoEMTL(BaseMTLModel):
    """
    V1 基线: MMoE (Multi-gate Mixture-of-Experts, KDD 2018)。
    多个共享 Expert 并行抽取多视角表征，每个任务通过各自的 Softmax Gate 加权求和，
    减少长播 (稠密) 与点赞/负反馈 (极稀疏) 之间的表征冲突。
    """

    def __init__(self, meta: dict[str, Any], train_cfg: dict[str, Any]) -> None:
        super().__init__(meta, train_cfg)
        num_experts = int(train_cfg.get("num_experts", 6))
        expert_dims = list(train_cfg.get("expert_dims", [256, 128]))
        tower_dims = list(train_cfg.get("tower_dims", [64]))
        dropout = float(train_cfg.get("dropout", 0.1))

        self.num_experts = num_experts
        self.experts = nn.ModuleList(
            [MLP(self.input_dim, expert_dims, dropout=dropout) for _ in range(num_experts)]
        )
        expert_out_dim = expert_dims[-1]

        self.gates = nn.ModuleDict(
            {task: nn.Linear(self.input_dim, num_experts) for task in TASK_NAMES}
        )
        self.towers = nn.ModuleDict(
            {
                task: nn.Sequential(
                    MLP(expert_out_dim, tower_dims, dropout=dropout),
                    nn.Linear(tower_dims[-1], 1),
                )
                for task in TASK_NAMES
            }
        )

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        x = self.encode_features(batch)  # [B, D_in]
        # [B, E, D_exp]
        expert_outs = torch.stack([exp(x) for exp in self.experts], dim=1)

        outputs: dict[str, torch.Tensor] = {}
        for task in TASK_NAMES:
            # gate_w: [B, E, 1]
            gate_w = torch.softmax(self.gates[task](x), dim=-1).unsqueeze(-1)
            task_h = (expert_outs * gate_w).sum(dim=1)  # [B, D_exp]
            outputs[task] = self.towers[task](task_h).squeeze(-1)
        return outputs


def build_mtl_model(model_name: str, meta: dict[str, Any], train_cfg: dict[str, Any]) -> nn.Module:
    """模型工厂，Day 2 可在此直接注册 'ple', 'din_ple', 'hstu_ple' 等进阶架构。"""
    name = model_name.lower()
    if name == "shared_bottom":
        return SharedBottomMTL(meta, train_cfg)
    if name == "mmoe":
        return MMoEMTL(meta, train_cfg)
    raise ValueError(f"未知模型名: {model_name} (Day 1 支持: shared_bottom, mmoe)")
