#!/usr/bin/env python3
"""
Step 5: Day 1 + Day 2 统一多目标精排训练脚本
支持任意正交消融组合:
  - 多目标底座 (`--model`): shared_bottom / mmoe / ple
  - 序列编码器 (`--seq_encoder`): mean_pool / din / hstu (Causal Transformer + Target Cross-Attention)
  - 序列长度 Scaling (`--seq_len`): 20 / 50 / 100 / 300 / 500
  - 时长去偏目标 (`--watch_time_target`): log_play_time / play_ratio / d2q_quantile
  - 抗冷启与防过拟合:
      * `--video_id_dropout`: 训练时随机置 <OOV>，拯救 77.1% 冷启新视频
      * Sparse / Dense 分离优化器学习率与 Weight Decay，治 One-Epoch Overfitting
      * `--eval_every_fraction 0.25`: Epoch 内高频验证，精准捕获单轮最佳拐点
      * `--mask_zero_duration`: 屏蔽 8.01% 图文/直播卡片 (duration<=0) 对时长头的污染
  - 曝光去偏 (`--debias_mode`):
      * none     : 标准 ERM 训练
      * ips      : Inverse Propensity Scoring，按 (1 + vid_hist_imp)^(-gamma) 逆倾向加权
      * pop_drop : 训练时 50% 概率置零热门曝光特征 (vid_hist_imp/vid_7d_imp)，抑制马太效应
  - 自动硬件混合精度: RTX 4080 自动走原生 BF16，V100 自动降级 FP16 + GradScaler！

示例:
    python scripts/05_train_mtl_nn.py --config configs/1k.yaml \\
        --model ple --seq_encoder hstu --seq_len 300 --watch_time_target d2q_quantile
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from tqdm import tqdm

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.data.dataset import KuaiRandMTLDataset
from src.metrics.evaluator import evaluate_multitask_predictions
from src.models.mtl_models import build_mtl_model
from src.utils.common import Timer, get_logger, load_config, save_json, seed_everything

logger = get_logger("05_mtl_nn")


def move_batch_to_device(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {k: v.to(device, non_blocking=True) for k, v in batch.items()}


def apply_pop_feature_dropout(
    batch: dict[str, torch.Tensor],
    pop_norm_indices: list[int],
    pop_bkt_indices: list[int],
    drop_prob: float = 0.5,
) -> dict[str, torch.Tensor]:
    """
    【曝光去偏技巧: Pop-Feature Dropout】
    训练时随机屏蔽热门统计特征 (vid_hist_imp, vid_7d_imp)，
    降低模型对“历史高曝光=高完播”的伪相关性依赖，提升无偏随机集与冷启视频表现。
    """
    if drop_prob <= 0.0 or (not pop_norm_indices and not pop_bkt_indices):
        return batch
    bs = batch["dense_norm_x"].shape[0]
    drop_mask = torch.rand(bs, device=batch["dense_norm_x"].device) < drop_prob
    if not drop_mask.any():
        return batch
    dense_norm = batch["dense_norm_x"].clone()
    dense_bkt = batch["dense_bkt_x"].clone()
    for idx in pop_norm_indices:
        dense_norm[drop_mask, idx] = 0.0
    for idx in pop_bkt_indices:
        dense_bkt[drop_mask, idx] = 0
    out = dict(batch)
    out["dense_norm_x"] = dense_norm
    out["dense_bkt_x"] = dense_bkt
    return out


def compute_mtl_loss(
    outputs: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    task_weights: dict[str, float],
    bce_loss_none: nn.Module,
    reg_loss_none: nn.Module,
    mask_zero_duration: bool = True,
    debias_mode: str = "none",
    ips_gamma: float = 0.25,
) -> tuple[torch.Tensor, dict[str, float]]:
    """
    计算加权多目标联合损失:
    - 支持 IPS 逆倾向加权: w_i = clip((1 + vid_hist_imp_i)^(-gamma), 0.2, 5.0)，并做 batch 均值归一化；
    - 支持 `mask_zero_duration`: 过滤 duration_ms <= 0 的 8.01% 图文/直播卡片，防止污染时长回归头。
    """
    if debias_mode == "ips":
        # 热门视频历史曝光大 -> 权重调低；长尾/冷启视频曝光小 -> 权重调高
        raw_w = torch.pow(1.0 + batch["vid_hist_imp"].clamp(min=0.0), -ips_gamma)
        sample_w = raw_w.clamp(min=0.2, max=5.0)
        sample_w = sample_w / sample_w.mean().clamp(min=1e-6)
    else:
        sample_w = torch.ones_like(batch["y_long_view"])

    loss_lv = (bce_loss_none(outputs["long_view"], batch["y_long_view"]) * sample_w).mean()
    loss_lk = (bce_loss_none(outputs["is_like"], batch["y_is_like"]) * sample_w).mean()
    loss_ht = bce_loss_none(outputs["is_hate"], batch["y_is_hate"]).mean()

    wt_elem = reg_loss_none(outputs["watch_time"], batch["y_watch_time"]) * sample_w
    if mask_zero_duration:
        valid_mask = batch["is_valid_duration"]
        loss_wt = (wt_elem * valid_mask).sum() / valid_mask.sum().clamp(min=1.0)
    else:
        loss_wt = wt_elem.mean()

    total = (
        float(task_weights["long_view"]) * loss_lv
        + float(task_weights["is_like"]) * loss_lk
        + float(task_weights["is_hate"]) * loss_ht
        + float(task_weights["watch_time"]) * loss_wt
    )
    details = {
        "total": float(total.detach().item()),
        "long_view": float(loss_lv.detach().item()),
        "is_like": float(loss_lk.detach().item()),
        "is_hate": float(loss_ht.detach().item()),
        "watch_time": float(loss_wt.detach().item()),
    }
    return total, details


@torch.no_grad()
def evaluate_loader(
    model: nn.Module,
    loader: DataLoader,
    dataset: KuaiRandMTLDataset,
    device: torch.device,
    amp_dtype: torch.dtype | None,
) -> dict[str, Any]:
    """在指定数据集上执行全量推理并返回 6 维指标与 Slice 分析。"""
    model.eval()
    preds_lv, preds_lk, preds_ht, preds_wt = [], [], [], []
    amp_enabled = amp_dtype is not None and device.type == "cuda"

    for batch in loader:
        batch = move_batch_to_device(batch, device)
        with torch.amp.autocast(
            device_type=device.type,
            dtype=amp_dtype or torch.float32,
            enabled=amp_enabled,
        ):
            out = model(batch)
        preds_lv.append(torch.sigmoid(out["long_view"]).float().cpu().numpy())
        preds_lk.append(torch.sigmoid(out["is_like"]).float().cpu().numpy())
        preds_ht.append(torch.sigmoid(out["is_hate"]).float().cpu().numpy())
        preds_wt.append(out["watch_time"].float().cpu().numpy())

    preds = {
        "long_view": np.concatenate(preds_lv, axis=0),
        "is_like": np.concatenate(preds_lk, axis=0),
        "is_hate": np.concatenate(preds_ht, axis=0),
        "watch_time": np.concatenate(preds_wt, axis=0),
    }
    labels = {
        "long_view": dataset.y_long_view,
        "is_like": dataset.y_is_like,
        "is_hate": dataset.y_is_hate,
    }
    return evaluate_multitask_predictions(
        preds=preds,
        labels=labels,
        user_ids=dataset.raw_user_id,
        duration_ms=dataset.duration_ms,
        play_time_ms=dataset.play_time_ms,
        vid_hist_imp=dataset.vid_hist_imp,
    )


def log_eval_summary(tag: str, metrics: dict[str, Any]) -> None:
    lv = metrics["long_view"]
    lk = metrics["is_like"]
    ht = metrics["is_hate"]
    wt = metrics["watch_time"]
    cold = metrics.get("slices", {}).get("by_popularity", {}).get("cold (imp==0)", {})
    cold_str = f" | Cold_GAUC={cold['lv_gauc']:.5f}" if "lv_gauc" in cold else ""
    logger.info(
        f"[{tag:13s}] "
        f"LV_GAUC={lv['gauc']:.5f} (PCOC={lv['pcoc']:.3f}) | "
        f"Like_GAUC={lk['gauc']:.5f} | "
        f"Hate_GAUC={ht['gauc']:.5f} | "
        f"WT_UserXAUC={wt['user_xauc']:.5f}{cold_str}"
    )


def select_amp_dtype(use_bf16: bool, device: torch.device) -> tuple[torch.dtype | None, bool]:
    """
    自动硬件精度适配:
    - RTX 4080 (Ada) 等原生支持 BF16 的卡 -> (torch.bfloat16, use_scaler=False)
    - V100 (Volta) 等不支持原生 BF16 的卡 -> 自动降级为 (torch.float16, use_scaler=True)
    """
    if device.type != "cuda" or not use_bf16:
        return None, False
    if torch.cuda.is_bf16_supported():
        return torch.bfloat16, False
    logger.info("当前 GPU 不支持原生 BF16 (如 V100)，自动切换为 FP16 + GradScaler 加速！")
    return torch.float16, True


def main() -> None:
    parser = argparse.ArgumentParser(description="Day 1/2 多目标长序列精排训练脚本")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--model", type=str, default=None, help="底座架构: shared_bottom / mmoe / ple")
    parser.add_argument("--seq_encoder", type=str, default=None, help="序列编码器: mean_pool / din / hstu")
    parser.add_argument("--seq_len", type=int, default=None, help="用户历史序列长度 (如 20/50/100/300/500)")
    parser.add_argument("--epochs", type=int, default=None, help="训练轮数 (1K 建议 1~2 轮防 One-Epoch 过拟合)")
    parser.add_argument("--batch_size", type=int, default=None, help="Batch size (如 L=500 显存紧张可降为 2048)")
    parser.add_argument("--watch_time_target", type=str, default=None, help="log_play_time / play_ratio / d2q_quantile")
    parser.add_argument("--video_id_dropout", type=float, default=None, help="训练时候选 video_id 置 OOV 概率 (抗冷启)")
    parser.add_argument("--debias_mode", type=str, default=None, help="曝光去偏模式: none / ips / pop_drop")
    parser.add_argument("--ips_gamma", type=float, default=None, help="IPS 逆倾向指数 gamma (推荐 0.2~0.35)")
    parser.add_argument("--eval_every_fraction", type=float, default=None, help="每多少个 Epoch 验证一次 (如 0.25 / 0.5)")
    parser.add_argument("--mask_zero_duration", type=str, default=None, help="true / false")
    parser.add_argument("--use_sim", type=str, default=None, help="true / false (是否启用 SIM 跨万条同Tag历史检索)")
    parser.add_argument("--sim_seq_len", type=int, default=None, help="SIM 检索历史长度 (默认 32)")
    parser.add_argument("--use_pepnet", type=str, default=None, help="true / false (是否启用 PEPNet 场景与个性化门控)")
    parser.add_argument("--run_name", type=str, default=None, help="自定义实验后缀名")
    args = parser.parse_args()

    cfg = load_config(args.config)
    train_cfg = dict(cfg["train"])
    overrides = {
        "model_name": args.model,
        "seq_encoder": args.seq_encoder,
        "seq_len": args.seq_len,
        "epochs": args.epochs,
        "batch_size": args.batch_size,
        "watch_time_target": args.watch_time_target,
        "video_id_dropout": args.video_id_dropout,
        "debias_mode": args.debias_mode,
        "ips_gamma": args.ips_gamma,
        "eval_every_fraction": args.eval_every_fraction,
        "sim_seq_len": args.sim_seq_len,
    }
    for k, v in overrides.items():
        if v is not None:
            train_cfg[k] = v
    if args.mask_zero_duration is not None:
        train_cfg["mask_zero_duration"] = args.mask_zero_duration.lower() == "true"
    if args.use_sim is not None:
        train_cfg["use_sim"] = args.use_sim.lower() == "true"
    if args.use_pepnet is not None:
        train_cfg["use_pepnet"] = args.use_pepnet.lower() == "true"

    # 兼容旧版配置缺失 Day 2 / Plan A 字段
    train_cfg.setdefault("seq_encoder", "mean_pool")
    train_cfg.setdefault("seq_token_dim", 64)
    train_cfg.setdefault("video_id_dropout", 0.0)
    train_cfg.setdefault("mask_zero_duration", True)
    train_cfg.setdefault("debias_mode", "none")
    train_cfg.setdefault("ips_gamma", 0.25)
    train_cfg.setdefault("eval_every_fraction", 0.5)
    train_cfg.setdefault("use_sim", False)
    train_cfg.setdefault("sim_seq_len", 32)
    train_cfg.setdefault("use_pepnet", False)

    seed_everything(int(train_cfg["seed"]))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype, use_scaler = select_amp_dtype(bool(train_cfg.get("use_bf16", True)), device)
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler)

    logger.info(
        f"设备={device} | AMP={amp_dtype} | 模型={train_cfg['model_name']} | "
        f"序列={train_cfg['seq_encoder']}(L={train_cfg['seq_len']}) | "
        f"时长目标={train_cfg['watch_time_target']} | "
        f"vid_drop={train_cfg['video_id_dropout']} | debias={train_cfg['debias_mode']}"
    )

    processed_dir = Path(cfg["paths"]["processed_dir"])
    report_dir = Path(cfg["paths"]["report_dir"])
    ckpt_dir = Path(cfg["paths"]["checkpoint_dir"])
    seq_store_dir = processed_dir / "seq_store"

    with (processed_dir / "meta.json").open("r", encoding="utf-8") as f:
        meta: dict[str, Any] = json.load(f)

    # 定位热门特征列索引，供 debias_mode='pop_drop' 使用
    pop_norm_indices = [
        i for i, c in enumerate(meta["dense_norm_cols"]) if c in ("vid_hist_imp_norm", "vid_7d_imp_norm")
    ]
    pop_bkt_indices = [
        i for i, c in enumerate(meta["dense_bkt_cols"]) if c in ("vid_hist_imp_bkt", "vid_7d_imp_bkt")
    ]

    # 1. 构建 Dataset & DataLoader
    batch_size = int(train_cfg["batch_size"])
    num_workers = int(train_cfg["num_workers"])
    seq_len = int(train_cfg["seq_len"])
    wt_target = str(train_cfg["watch_time_target"])
    vid_drop = float(train_cfg["video_id_dropout"])
    use_sim = bool(train_cfg["use_sim"])
    sim_seq_len = int(train_cfg["sim_seq_len"])
    use_pepnet = bool(train_cfg["use_pepnet"])

    with Timer("加载 Train / Val / Test_Standard / Test_Random 数据集到内存", logger):
        ds_train = KuaiRandMTLDataset(
            processed_dir / "train.parquet", seq_store_dir, meta, seq_len, wt_target,
            is_train=True, video_id_dropout=vid_drop, use_sim=use_sim, sim_seq_len=sim_seq_len,
        )
        ds_val = KuaiRandMTLDataset(
            processed_dir / "val.parquet", seq_store_dir, meta, seq_len, wt_target,
            is_train=False, use_sim=use_sim, sim_seq_len=sim_seq_len,
        )
        ds_test_std = KuaiRandMTLDataset(
            processed_dir / "test_standard.parquet", seq_store_dir, meta, seq_len, wt_target,
            is_train=False, use_sim=use_sim, sim_seq_len=sim_seq_len,
        )
        ds_test_rnd = KuaiRandMTLDataset(
            processed_dir / "test_random.parquet", seq_store_dir, meta, seq_len, wt_target,
            is_train=False, use_sim=use_sim, sim_seq_len=sim_seq_len,
        )

    loader_kwargs = {
        "batch_size": batch_size,
        "num_workers": num_workers,
        "pin_memory": device.type == "cuda",
        "persistent_workers": num_workers > 0,
    }
    train_loader = DataLoader(ds_train, shuffle=True, drop_last=False, **loader_kwargs)
    val_loader = DataLoader(ds_val, shuffle=False, **loader_kwargs)
    test_std_loader = DataLoader(ds_test_std, shuffle=False, **loader_kwargs)
    test_rnd_loader = DataLoader(ds_test_rnd, shuffle=False, **loader_kwargs)

    # 2. 构建模型与 Sparse/Dense 分离优化器 (针对 One-Epoch Overfitting)
    model = build_mtl_model(train_cfg["model_name"], meta, train_cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    sparse_params, dense_params = model.split_sparse_dense_params()
    n_sparse = sum(p.numel() for p in sparse_params)
    n_dense = sum(p.numel() for p in dense_params)
    logger.info(f"模型总参数: {n_params / 1e6:.2f}M (Sparse={n_sparse / 1e6:.2f}M, Dense={n_dense / 1e6:.2f}M)")

    base_lr = float(train_cfg["lr"])
    sparse_lr = float(train_cfg.get("sparse_lr", base_lr))
    base_wd = float(train_cfg["weight_decay"])
    sparse_wd = float(train_cfg.get("sparse_weight_decay", base_wd * 10.0))

    optimizer = torch.optim.AdamW(
        [
            {"params": dense_params, "lr": base_lr, "weight_decay": base_wd},
            {"params": sparse_params, "lr": sparse_lr, "weight_decay": sparse_wd},
        ]
    )

    epochs = int(train_cfg["epochs"])
    steps_per_epoch = max(1, len(train_loader))
    total_steps = max(1, epochs * steps_per_epoch)
    warmup_steps = max(1, int(0.05 * total_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    bce_loss_none = nn.BCEWithLogitsLoss(reduction="none")
    reg_loss_none = nn.SmoothL1Loss(beta=0.5, reduction="none")
    task_weights = train_cfg["task_weights"]
    grad_clip = float(train_cfg.get("grad_clip", 5.0))
    mask_zero_dur = bool(train_cfg["mask_zero_duration"])
    debias_mode = str(train_cfg["debias_mode"])
    ips_gamma = float(train_cfg["ips_gamma"])

    # Epoch 内高频验证步数 (如每 0.25 或 0.5 Epoch 验证一次)
    eval_frac = float(train_cfg.get("eval_every_fraction", 0.5))
    eval_interval = max(1, int(round(steps_per_epoch * eval_frac)))

    # 清晰可读的实验标识，防止不同消融相互覆盖
    tag_parts = [
        "nn",
        str(train_cfg["model_name"]),
        str(train_cfg["seq_encoder"]),
        f"L{seq_len}",
        wt_target,
    ]
    if vid_drop > 0:
        tag_parts.append(f"vdrop{int(round(vid_drop * 100))}")
    if use_sim:
        tag_parts.append(f"sim{sim_seq_len}")
    if use_pepnet:
        tag_parts.append("pepnet")
    if debias_mode != "none":
        tag_parts.append(debias_mode)
    if args.run_name:
        tag_parts.append(args.run_name)
    run_tag = "_".join(tag_parts)

    best_ckpt_path = ckpt_dir / f"{run_tag}_best.pt"
    best_val_gauc = -1.0
    eval_history: list[dict[str, Any]] = []

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    global_step = 0
    total_train_samples = 0
    total_train_time = 0.0

    # 3. 训练主循环 (含 Intra-Epoch 验证)
    for epoch in range(1, epochs + 1):
        model.train()
        seg_start = time.perf_counter()
        seg_loss = 0.0
        seg_samples = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}", leave=False)
        for step_in_epoch, batch in enumerate(pbar, start=1):
            bs = batch["y_long_view"].shape[0]
            batch = move_batch_to_device(batch, device)
            if debias_mode == "pop_drop":
                batch = apply_pop_feature_dropout(batch, pop_norm_indices, pop_bkt_indices, drop_prob=0.5)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(
                device_type=device.type,
                dtype=amp_dtype or torch.float32,
                enabled=(amp_dtype is not None and device.type == "cuda"),
            ):
                outputs = model(batch)
                loss, details = compute_mtl_loss(
                    outputs, batch, task_weights, bce_loss_none, reg_loss_none,
                    mask_zero_duration=mask_zero_dur, debias_mode=debias_mode, ips_gamma=ips_gamma,
                )

            if use_scaler:
                scaler.scale(loss).backward()
                scaler.unscale_(optimizer)
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                scaler.step(optimizer)
                scaler.update()
            else:
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
                optimizer.step()

            scheduler.step()
            global_step += 1

            seg_loss += details["total"] * bs
            seg_samples += bs
            pbar.set_postfix(loss=f"{details['total']:.4f}", lr=f"{scheduler.get_last_lr()[0]:.2e}")

            # 到达 Intra-Epoch 验证点或本轮结束时执行验证
            is_eval_point = (step_in_epoch % eval_interval == 0) or (step_in_epoch == steps_per_epoch)
            if is_eval_point:
                seg_elapsed = time.perf_counter() - seg_start
                total_train_time += seg_elapsed
                total_train_samples += seg_samples
                throughput = seg_samples / max(seg_elapsed, 1e-6)
                avg_loss = seg_loss / max(seg_samples, 1)
                epoch_prog = round((epoch - 1) + step_in_epoch / steps_per_epoch, 2)

                val_metrics = evaluate_loader(model, val_loader, ds_val, device, amp_dtype)
                val_lv_gauc = val_metrics["long_view"]["gauc"]
                logger.info(
                    f"Epoch {epoch_prog:.2f}/{epochs} | train_loss={avg_loss:.4f} | "
                    f"throughput={throughput:,.0f} samples/s ({seg_elapsed:.1f}s)"
                )
                log_eval_summary("val", val_metrics)

                eval_history.append(
                    {
                        "epoch_progress": epoch_prog,
                        "global_step": global_step,
                        "train_loss": round(avg_loss, 5),
                        "train_throughput_samples_per_sec": round(throughput, 1),
                        "val_long_view_gauc": val_lv_gauc,
                        "val_like_gauc": val_metrics["is_like"]["gauc"],
                        "val_watch_time_xauc": val_metrics["watch_time"]["user_xauc"],
                    }
                )

                if not math.isnan(val_lv_gauc) and val_lv_gauc > best_val_gauc:
                    best_val_gauc = val_lv_gauc
                    torch.save(model.state_dict(), best_ckpt_path)
                    logger.info(f"  ★ 新最佳 Val LV_GAUC={best_val_gauc:.5f}，已保存至 {best_ckpt_path}")

                # 重置下一个片段统计并切回 train 模式
                model.train()
                seg_start = time.perf_counter()
                seg_loss = 0.0
                seg_samples = 0

    # 4. 加载最佳 Checkpoint，在 Standard (有偏) 与 Random (无偏) 双测试集上最终评测
    if best_ckpt_path.exists():
        model.load_state_dict(torch.load(best_ckpt_path, map_location=device, weights_only=True))

    logger.info("=" * 76)
    logger.info(f"最佳模型 [{run_tag}] 双分布最终评测 (Standard Biased vs. Random Unbiased):")
    test_std_metrics = evaluate_loader(model, test_std_loader, ds_test_std, device, amp_dtype)
    log_eval_summary("test_standard", test_std_metrics)

    test_rnd_metrics = (
        evaluate_loader(model, test_rnd_loader, ds_test_rnd, device, amp_dtype)
        if len(ds_test_rnd) > 0
        else {}
    )
    if test_rnd_metrics:
        log_eval_summary("test_random", test_rnd_metrics)
    logger.info("=" * 76)

    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1)
        if device.type == "cuda"
        else 0.0
    )
    avg_throughput = round(total_train_samples / max(total_train_time, 1e-6), 1)

    final_report = {
        "run_tag": run_tag,
        "train_cfg": train_cfg,
        "num_params_million": round(n_params / 1e6, 3),
        "num_sparse_params_million": round(n_sparse / 1e6, 3),
        "num_dense_params_million": round(n_dense / 1e6, 3),
        "avg_train_throughput_samples_per_sec": avg_throughput,
        "peak_vram_mb": peak_vram_mb,
        "best_val_long_view_gauc": best_val_gauc,
        "eval_history": eval_history,
        "test_standard": test_std_metrics,
        "test_random": test_rnd_metrics,
    }
    out_path = report_dir / f"{run_tag}_metrics.json"
    save_json(final_report, out_path)
    logger.info(f"完整多目标评测报告已保存: {out_path} (均速 {avg_throughput:,.0f} samples/s, 峰值显存 {peak_vram_mb} MB)")


if __name__ == "__main__":
    main()
