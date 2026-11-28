"""
多目标精排模型库 (Plan A 完整突破版):
  - 多目标底座: SharedBottomMTL / MMoEMTL / PLEMTL
  - 短期序列编码器: mean_pool / din / hstu
  - 【Plan A 新增】SIM 长期跨万条历史 ESU (Target Attention over Top-32 same-tag history)
  - 【Plan A 新增】PEPNet (快手 KDD 2023):
      * EPNet: 用 tab + user_active_degree + hour_bucket 对输入表征做逐通道门控调制，解决多场景割裂；
      * PPNet: 用 tab + user_active_degree + user_id(sg) + author_id(sg) 对每个任务塔做个性化门控调制！
"""
from __future__ import annotations

from typing import Any

import torch
import torch.nn as nn

from src.models.layers import DCNv2CrossNet, FeatureEmbedding, GateNU, MLP
from src.models.sequence_encoders import DINTargetAttentionEncoder, build_sequence_encoder

TASK_NAMES = ("long_view", "is_like", "is_hate", "watch_time")


class BaseMTLModel(nn.Module):
    """多目标精排基类: 集成特征嵌入 + 短期序列 + SIM 长期 ESU + EPNet 场景门控 + DCNv2。"""

    def __init__(self, meta: dict[str, Any], train_cfg: dict[str, Any]) -> None:
        super().__init__()
        embed_dim = int(train_cfg.get("embed_dim", 16))
        seq_token_dim = int(train_cfg.get("seq_token_dim", 64))
        dcn_layers = int(train_cfg.get("dcn_layers", 3))
        dropout = float(train_cfg.get("dropout", 0.1))
        seq_encoder_name = str(train_cfg.get("seq_encoder", "din"))

        self.use_sim = bool(train_cfg.get("use_sim", False))
        self.use_pepnet = bool(train_cfg.get("use_pepnet", False))

        self.feature_emb = FeatureEmbedding(meta, embed_dim=embed_dim, seq_token_dim=seq_token_dim)
        self.seq_encoder = build_sequence_encoder(seq_encoder_name, seq_token_dim, train_cfg)

        total_in = self.feature_emb.flat_static_dim + self.seq_encoder.out_dim

        # 【Plan A 新增】SIM 长期同 Tag 历史兴趣抽取单元 (ESU: Target Attention)
        if self.use_sim:
            self.sim_esu = DINTargetAttentionEncoder(seq_token_dim, hidden_dim=max(64, seq_token_dim * 2), dropout=dropout)
            total_in += self.sim_esu.out_dim
        else:
            self.sim_esu = None

        self.input_dim = total_in

        # 【Plan A 新增】PEPNet - EPNet: 用场景先验对底层拼接特征做逐通道门控调制
        if self.use_pepnet:
            self.ep_gate = GateNU(self.feature_emb.ep_prior_dim, self.input_dim, hidden_dim=64)
        else:
            self.ep_gate = None

        self.cross_net = DCNv2CrossNet(self.input_dim, num_layers=dcn_layers, low_rank=64)

    def encode_features(self, batch: dict[str, torch.Tensor]) -> tuple[torch.Tensor, torch.Tensor | None]:
        static_vec = self.feature_emb.embed_static(
            batch["sparse_x"],
            batch["dense_norm_x"],
            batch["dense_bkt_x"],
            batch["is_valid_duration"],
        )
        seq_tokens = self.feature_emb.embed_sequence_tokens(batch)
        target_query = self.feature_emb.embed_target_item(batch["sparse_x"], batch["dense_bkt_x"])
        seq_vec = self.seq_encoder(seq_tokens, batch["seq_mask"], target_query)

        feats = [static_vec, seq_vec]
        if self.use_sim and self.sim_esu is not None and "sim_video" in batch:
            sim_tokens = self.feature_emb.embed_sim_sequence_tokens(batch)
            sim_vec = self.sim_esu(sim_tokens, batch["sim_mask"], target_query)
            feats.append(sim_vec)

        x = torch.cat(feats, dim=-1)

        pp_prior: torch.Tensor | None = None
        if self.use_pepnet and self.ep_gate is not None:
            ep_prior, pp_prior = self.feature_emb.embed_pepnet_priors(batch["sparse_x"])
            x = x * self.ep_gate(ep_prior)

        return self.cross_net(x), pp_prior

    def split_sparse_dense_params(self) -> tuple[list[nn.Parameter], list[nn.Parameter]]:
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


class PPNetTaskTower(nn.Module):
    """支持可选 PPNet 门控调制的任务输出塔。"""

    def __init__(
        self,
        in_dim: int,
        tower_dims: list[int],
        dropout: float = 0.1,
        pp_prior_dim: int = 0,
    ) -> None:
        super().__init__()
        self.mlp = MLP(in_dim, tower_dims, dropout=dropout)
        self.pp_gate = GateNU(pp_prior_dim, tower_dims[-1], hidden_dim=64) if pp_prior_dim > 0 else None
        self.head = nn.Linear(tower_dims[-1], 1)

    def forward(self, h: torch.Tensor, pp_prior: torch.Tensor | None = None) -> torch.Tensor:
        out = self.mlp(h)
        if self.pp_gate is not None and pp_prior is not None:
            out = out * self.pp_gate(pp_prior)
        return self.head(out).squeeze(-1)


class SharedBottomMTL(BaseMTLModel):
    """V0 基线: Shared-Bottom 多目标网络。"""

    def __init__(self, meta: dict[str, Any], train_cfg: dict[str, Any]) -> None:
        super().__init__(meta, train_cfg)
        expert_dims = list(train_cfg.get("expert_dims", [256, 128]))
        tower_dims = list(train_cfg.get("tower_dims", [64]))
        dropout = float(train_cfg.get("dropout", 0.1))
        pp_dim = self.feature_emb.pp_prior_dim if self.use_pepnet else 0

        self.shared_trunk = MLP(self.input_dim, expert_dims, dropout=dropout)
        trunk_dim = self.shared_trunk.out_dim
        self.towers = nn.ModuleDict(
            {task: PPNetTaskTower(trunk_dim, tower_dims, dropout, pp_dim) for task in TASK_NAMES}
        )

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        x, pp_prior = self.encode_features(batch)
        h = self.shared_trunk(x)
        return {task: self.towers[task](h, pp_prior) for task in TASK_NAMES}


class MMoEMTL(BaseMTLModel):
    """V1 基线: MMoE (Multi-gate Mixture-of-Experts, KDD 2018)。"""

    def __init__(self, meta: dict[str, Any], train_cfg: dict[str, Any]) -> None:
        super().__init__(meta, train_cfg)
        num_experts = int(train_cfg.get("num_experts", 6))
        expert_dims = list(train_cfg.get("expert_dims", [256, 128]))
        tower_dims = list(train_cfg.get("tower_dims", [64]))
        dropout = float(train_cfg.get("dropout", 0.1))
        pp_dim = self.feature_emb.pp_prior_dim if self.use_pepnet else 0

        self.experts = nn.ModuleList(
            [MLP(self.input_dim, expert_dims, dropout=dropout) for _ in range(num_experts)]
        )
        expert_out_dim = expert_dims[-1]
        self.gates = nn.ModuleDict(
            {task: nn.Linear(self.input_dim, num_experts) for task in TASK_NAMES}
        )
        self.towers = nn.ModuleDict(
            {task: PPNetTaskTower(expert_out_dim, tower_dims, dropout, pp_dim) for task in TASK_NAMES}
        )

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        x, pp_prior = self.encode_features(batch)
        expert_outs = torch.stack([exp(x) for exp in self.experts], dim=1)
        outputs: dict[str, torch.Tensor] = {}
        for task in TASK_NAMES:
            gate_w = torch.softmax(self.gates[task](x), dim=-1).unsqueeze(-1)
            task_h = (expert_outs * gate_w).sum(dim=1)
            outputs[task] = self.towers[task](task_h, pp_prior)
        return outputs


class CGCLayer(nn.Module):
    """PLE 的核心单元: Customized Gate Control (CGC) 层。"""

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

        self.task_experts = nn.ModuleDict(
            {
                task: nn.ModuleList([MLP(in_dim, expert_dims, dropout=dropout) for _ in range(n_specific)])
                for task in TASK_NAMES
            }
        )
        self.shared_experts = nn.ModuleList(
            [MLP(in_dim, expert_dims, dropout=dropout) for _ in range(n_shared)]
        )
        self.task_gates = nn.ModuleDict(
            {task: nn.Linear(in_dim, n_specific + n_shared) for task in TASK_NAMES}
        )
        if not is_last:
            total_experts = len(TASK_NAMES) * n_specific + n_shared
            self.shared_gate = nn.Linear(in_dim, total_experts)

    def forward(
        self,
        task_inputs: dict[str, torch.Tensor],
        shared_input: torch.Tensor,
    ) -> tuple[dict[str, torch.Tensor], torch.Tensor | None]:
        shared_outs = [exp(shared_input) for exp in self.shared_experts]
        all_specific_outs: list[torch.Tensor] = []
        next_task_outs: dict[str, torch.Tensor] = {}

        for task in TASK_NAMES:
            x_t = task_inputs[task]
            spec_outs = [exp(x_t) for exp in self.task_experts[task]]
            all_specific_outs.extend(spec_outs)
            cand = torch.stack(spec_outs + shared_outs, dim=1)
            gate_w = torch.softmax(self.task_gates[task](x_t), dim=-1).unsqueeze(-1)
            next_task_outs[task] = (cand * gate_w).sum(dim=1)

        if self.is_last:
            return next_task_outs, None

        all_cand = torch.stack(all_specific_outs + shared_outs, dim=1)
        s_gate_w = torch.softmax(self.shared_gate(shared_input), dim=-1).unsqueeze(-1)
        next_shared = (all_cand * s_gate_w).sum(dim=1)
        return next_task_outs, next_shared


class PLEMTL(BaseMTLModel):
    """V2 核心多目标架构: PLE (RecSys 2020) + 可选 SIM + PEPNet (EPNet/PPNet)。"""

    def __init__(self, meta: dict[str, Any], train_cfg: dict[str, Any]) -> None:
        super().__init__(meta, train_cfg)
        num_levels = int(train_cfg.get("ple_levels", 2))
        n_specific = int(train_cfg.get("ple_specific_experts", 2))
        n_shared = int(train_cfg.get("ple_shared_experts", 2))
        expert_dims = list(train_cfg.get("expert_dims", [256, 128]))
        tower_dims = list(train_cfg.get("tower_dims", [64]))
        dropout = float(train_cfg.get("dropout", 0.1))
        pp_dim = self.feature_emb.pp_prior_dim if self.use_pepnet else 0

        self.cgc_layers = nn.ModuleList()
        in_d = self.input_dim
        for lvl in range(num_levels):
            is_last = lvl == num_levels - 1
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
            {task: PPNetTaskTower(in_d, tower_dims, dropout, pp_dim) for task in TASK_NAMES}
        )

    def forward(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        x, pp_prior = self.encode_features(batch)
        task_h = {task: x for task in TASK_NAMES}
        shared_h: torch.Tensor | None = x

        for layer in self.cgc_layers:
            assert shared_h is not None
            task_h, shared_h = layer(task_h, shared_h)

        return {task: self.towers[task](task_h[task], pp_prior) for task in TASK_NAMES}


def build_mtl_model(model_name: str, meta: dict[str, Any], train_cfg: dict[str, Any]) -> BaseMTLModel:
    name = model_name.lower()
    if name == "shared_bottom":
        return SharedBottomMTL(meta, train_cfg)
    if name == "mmoe":
        return MMoEMTL(meta, train_cfg)
    if name == "ple":
        return PLEMTL(meta, train_cfg)
    raise ValueError(f"未知模型名: {model_name} (支持: shared_bottom, mmoe, ple)")
