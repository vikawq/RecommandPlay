"""
多目标精排模型库 (Day 1 + Day 2 完整演进体系):
  1. SharedBottomMTL (V0 基线): 共享 DCNv2 + MLP 底座 + 4 个独立任务塔
  2. MMoEMTL         (V1 基线): 全部 Expert 共享，每任务独立 Gate
  3. PLEMTL          (V2 Day 2 核心升级): Progressive Layered Extraction (RecSys 2020)
     - 显式分离「任务独有 Expert (Task-Specific)」与「共享 Expert (Shared)」；
     - 支持多层渐进抽取 (CGC Block)，彻底缓解 Day 1 观察到的多目标跷跷板与极稀疏任务塌缩！

同时，序列编码器与多目标底座**完全解耦**，可通过 `seq_encoder` 自由正交组合:
  - `mean_pool` (Day 1 基线)
  - `din`       (Target Attention 局部兴趣激活)
  - `hstu`      (Causal Transformer + Target Cross-Attention，支持 Day 3 KV-Cache 共享推理)
"""
from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from src.models.layers import DCNv2CrossNet, FeatureEmbedding, MLP
from src.models.sequence_encoders import build_sequence_encoder

TASK_NAMES = ("long_view", "is_like", "is_hate", "watch_time")


class BaseMTLModel(nn.Module):
    """多目标精排基类，封装共享特征嵌入、可插拔序列编码器与 DCNv2 显式交互。"""

    def __init__(self, meta: dict[str, Any], train_cfg: dict[str, Any]) -> None:
        super().__init__()
        embed_dim = int(train_cfg.get("embed_dim", 16))
        seq_token_dim = int(train_cfg.get("seq_token_dim", 64))
        dcn_layers = int(train_cfg.get("dcn_layers", 3))
        seq_encoder_name = str(train_cfg.get("seq_encoder", "mean_pool"))

        self.feature_emb = FeatureEmbedding(meta, embed_dim=embed_dim, seq_token_dim=seq_token_dim)
        self.seq_encoder = build_sequence_encoder(seq_encoder_name, seq_token_dim, train_cfg)

        self.input_dim = self.feature_emb.flat_static_dim + self.seq_encoder.out_dim
        self.cross_net = DCNv2CrossNet(self.input_dim, num_layers=dcn_layers, low_rank=64)

    def encode_features(self, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        static_vec = self.feature_emb.embed_static(
            batch["sparse_x"],
            batch["dense_norm_x"],
            batch["dense_bkt_x"],
            batch["is_valid_duration"],
        )
        seq_tokens = self.feature_emb.embed_sequence_tokens(batch)
        target_query = self.feature_emb.embed_target_item(batch["sparse_x"], batch["dense_bkt_x"])
        seq_vec = self.seq_encoder(seq_tokens, batch["seq_mask"], target_query)
        x = torch.cat([static_vec, seq_vec], dim=-1)
        return self.cross_net(x)

    def split_sparse_dense_params(self) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
        """
        【Day 2 抗 One-Epoch 过拟合工程技巧】
        将高基数 Sparse ID Embedding 参数与 Dense 网络参数分离，
        以便在优化器中对 Sparse 与 Dense 分别设置学习率和 Weight Decay！
        """
        sparse_params: list[nn.Parameter] = []
        dense_params: list[nn.Parameter] = []
        for name, param in self.named_parameters():
            if not param.requires_grad:
                continue
            if "sparse_embs" in name or "dense_bkt_embs" in name:
                sparse_params.append(param)
            else:
                dense_params.append(param)
        return sparse_params, dense_params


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
    """V1 基线: MMoE (Multi-gate Mixture-of-Experts, KDD 2018)。"""

    def __init__(self, meta: dict[str, Any], train_cfg: dict[str, Any]) -> None:
        super().__init__(meta, train_cfg)
        num_experts = int(train_cfg.get("num_experts", 6))
        expert_dims = list(train_cfg.get("expert_dims", [256, 128]))
        tower_dims = list(train_cfg.get("tower_dims", [64]))
        dropout = float(train_cfg.get("dropout", 0.1))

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
        x = self.encode_features(batch)
        expert_outs = torch.stack([exp(x) for exp in self.experts], dim=1)  # [B, E, D_exp]

        outputs: dict[str, torch.Tensor] = {}
        for task in TASK_NAMES:
            gate_w = torch.softmax(self.gates[task](x), dim=-1).unsqueeze(-1)
            task_h = (expert_outs * gate_w).sum(dim=1)
            outputs[task] = self.towers[task](task_h).squeeze(-1)
        return outputs


class CGCLayer(nn.Module):
    """
    PLE 的核心单元: Customized Gate Control (CGC) 层。
    - 每个任务拥有 `n_specific` 个专属 Expert，只接收本任务的梯度更新；
    - 所有任务共享 `n_shared` 个共享 Expert，学习跨任务通用表征；
    - 任务 t 的 Gate 仅在 [本任务专属 Experts + 共享 Experts] 之间加权融合，
      物理阻断任务 A 的梯度去破坏任务 B 的专属表征！
    """

    def __init__(
        self,
        in_dim: int,
        expert_dims: list[int],
        n_specific: int = 2,
        n_shared: int = 2,
        dropout: float = 0.1,
        is_last: bool = False,
    ) -> None:
        super().__init__()
        self.is_last = is_last
        self.out_dim = expert_dims[-1]

        # 每个任务各自拥有 n_specific 个专属 Expert
        self.task_experts = nn.ModuleDict(
            {
                task: nn.ModuleList([MLP(in_dim, expert_dims, dropout=dropout) for _ in range(n_specific)])
                for task in TASK_NAMES
            }
        )
        # 共享 Expert 池
        self.shared_experts = nn.ModuleList(
            [MLP(in_dim, expert_dims, dropout=dropout) for _ in range(n_shared)]
        )

        # 每个任务的 Gate: 维度 = n_specific + n_shared
        self.task_gates = nn.ModuleDict(
            {task: nn.Linear(in_dim, n_specific + n_shared) for task in TASK_NAMES}
        )
        # 如果不是最后一层 CGC，还需要为 Shared 分支构建 Gate (聚合所有任务的 Expert + Shared Experts)
        if not is_last:
            total_experts = len(TASK_NAMES) * n_specific + n_shared
            self.shared_gate = nn.Linear(in_dim, total_experts)

    def forward(
        self,
        task_inputs: dict[str, torch.Tensor],
        shared_input: torch.Tensor,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor | None]:
        # 计算共享 Expert 输出: list of [B, D_out]
        shared_outs = [exp(shared_input) for exp in self.shared_experts]

        all_specific_outs: list[torch.Tensor] = []
        next_task_outs: dict[str, torch.Tensor] = {}

        for task in TASK_NAMES:
            x_t = task_inputs[task]
            spec_outs = [exp(x_t) for exp in self.task_experts[task]]
            all_specific_outs.extend(spec_outs)

            # 任务 t 只看 [自身专属 Experts + 共享 Experts]
            cand = torch.stack(spec_outs + shared_outs, dim=1)  # [B, n_spec + n_shared, D_out]
            gate_w = torch.softmax(self.task_gates[task](x_t), dim=-1).unsqueeze(-1)
            next_task_outs[task] = (cand * gate_w).sum(dim=1)

        if self.is_last:
            return next_task_outs, None

        # 中间层的 Shared 节点融合全部 Experts，为下一层提供跨任务抽象
        all_cand = torch.stack(all_specific_outs + shared_outs, dim=1)
        s_gate_w = torch.softmax(self.shared_gate(shared_input), dim=-1).unsqueeze(-1)
        next_shared = (all_cand * s_gate_w).sum(dim=1)
        return next_task_outs, next_shared


class PLEMTL(BaseMTLModel):
    """
    V2 核心多目标架构: PLE (Progressive Layered Extraction, RecSys 2020)。
    通过多层 CGC 渐进式解耦任务共享表征与任务独有表征，专门解决短视频多目标跷跷板效应。
    """

    def __init__(self, meta: dict[str, Any], train_cfg: dict[str, Any]) -> None:
        super().__init__(meta, train_cfg)
        num_levels = int(train_cfg.get("ple_levels", 2))
        n_specific = int(train_cfg.get("ple_specific_experts", 2))
        n_shared = int(train_cfg.get("ple_shared_experts", 2))
        expert_dims = list(train_cfg.get("expert_dims", [256, 128]))
        tower_dims = list(train_cfg.get("tower_dims", [64]))
        dropout = float(train_cfg.get("dropout", 0.1))

        self.cgc_layers = nn.ModuleList()
        in_d = self.input_dim
        for lvl in range(num_levels):
            is_last = lvl == num_levels - 1
            # 第一层维度从 input_dim -> expert_dims[-1]，后续层保持 expert_dims[-1]
            lvl_dims = expert_dims if lvl == 0 else [expert_dims[-1]]
            layer = CGCLayer(
                in_dim=in_d,
                expert_dims=lvl_dims,
                n_specific=n_specific,
                n_shared=n_shared,
                dropout=dropout,
                is_last=is_last,
            )
            self.cgc_layers.append(layer)
            in_d = layer.out_dim

        self.towers = nn.ModuleDict(
            {
                task: nn.Sequential(
                    MLP(in_d, tower_dims, dropout=dropout),
                    nn.Linear(tower_dims[-1], 1),
                )
                for task in TASK_NAMES
            }
        )

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        x = self.encode_features(batch)
        task_h = {task: x for task in TASK_NAMES}
        shared_h: torch.Tensor | None = x

        for layer in self.cgc_layers:
            assert shared_h is not None
            task_h, shared_h = layer(task_h, shared_h)

        return {task: self.towers[task](task_h[task]).squeeze(-1) for task in TASK_NAMES}


def build_mtl_model(model_name: str, meta: dict[str, Any], train_cfg: dict[str, Any]) -> BaseMTLModel:
    """模型工厂: 支持 shared_bottom / mmoe / ple 与 mean_pool / din / hstu 任意正交组合。"""
    name = model_name.lower()
    if name == "shared_bottom":
        return SharedBottomMTL(meta, train_cfg)
    if name == "mmoe":
        return MMoEMTL(meta, train_cfg)
    if name == "ple":
        return PLEMTL(meta, train_cfg)
    raise ValueError(f"未知模型名: {model_name} (支持: shared_bottom, mmoe, ple)")
