#!/usr/bin/env python3
"""
Step 5: Day 1 多目标深度精排训练脚本 (SharedBottom / MMoE + RTX 4080 BF16 混合精度)。

核心工程特性 (对齐工业界实践与 RTX 4080 16G 硬件):
1. 支持 BF16 混合精度 (`torch.amp.autocast('cuda', dtype=torch.bfloat16)`):
   RTX 4080 Ada 架构原生支持 BF16 Tensor Core，相比 FP32 提速明显且无需 FP16 GradScaler 溢出担忧；
2. 同时记录 **算法指标** (4 任务 GAUC / LogLoss / PCOC / XAUC + 分群 Slice) 与
   **Infra 指标** (训练吞吐 samples/s、峰值显存 MB)，为 Day 3 性能调优建立精确基线；
3. 最佳权重按 Val `long_view` GAUC 挑选，并自动在 `test_standard (有偏)` 与
   `test_random (无偏)` 双测试集上输出对比报告。

用法:
    python scripts/05_train_mtl_nn.py --config configs/1k.yaml --model shared_bottom
    python scripts/05_train_mtl_nn.py --config configs/1k.yaml --model mmoe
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


def compute_mtl_loss(
    outputs: dict[str, torch.Tensor],
    batch: dict[str, torch.Tensor],
    task_weights: dict[str, float],
    bce_loss: nn.Module,
    reg_loss: nn.Module,
) -> tuple[torch.Tensor, dict[str, float]]:
    """计算加权多目标联合损失: 3 个二分类 BCE + 1 个时长 Huber Loss。"""
    loss_lv = bce_loss(outputs["long_view"], batch["y_long_view"])
    loss_lk = bce_loss(outputs["is_like"], batch["y_is_like"])
    loss_ht = bce_loss(outputs["is_hate"], batch["y_is_hate"])
    loss_wt = reg_loss(outputs["watch_time"], batch["y_watch_time"])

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
    use_bf16: bool,
) -> dict[str, Any]:
    """在指定数据集上执行全量推理并返回 6 维指标与 Slice 分析。"""
    model.eval()
    preds_lv, preds_lk, preds_ht, preds_wt = [], [], [], []
    amp_enabled = use_bf16 and device.type == "cuda"

    for batch in loader:
        batch = move_batch_to_device(batch, device)
        with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=amp_enabled):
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
    logger.info(
        f"[{tag:13s}] "
        f"LV_GAUC={lv['gauc']:.5f} (PCOC={lv['pcoc']:.3f}) | "
        f"Like_GAUC={lk['gauc']:.5f} | "
        f"Hate_GAUC={ht['gauc']:.5f} | "
        f"WT_UserXAUC={wt['user_xauc']:.5f}"
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Day 1 PyTorch 多目标精排训练脚本")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--model", type=str, default=None, help="覆盖配置中的 model_name (shared_bottom / mmoe)")
    parser.add_argument("--seq_len", type=int, default=None, help="覆盖配置中的 seq_len")
    parser.add_argument("--epochs", type=int, default=None, help="覆盖配置中的 epochs")
    parser.add_argument("--watch_time_target", type=str, default=None, help="覆盖时长回归目标: log_play_time / play_ratio / d2q_quantile")
    args = parser.parse_args()

    cfg = load_config(args.config)
    train_cfg = dict(cfg["train"])
    if args.model is not None:
        train_cfg["model_name"] = args.model
    if args.seq_len is not None:
        train_cfg["seq_len"] = args.seq_len
    if args.epochs is not None:
        train_cfg["epochs"] = args.epochs
    if args.watch_time_target is not None:
        train_cfg["watch_time_target"] = args.watch_time_target

    seed_everything(int(train_cfg["seed"]))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_bf16 = bool(train_cfg.get("use_bf16", True)) and device.type == "cuda"

    logger.info(
        f"运行设备: {device} | 模型: {train_cfg['model_name']} | "
        f"seq_len={train_cfg['seq_len']} | watch_time_target={train_cfg['watch_time_target']} | BF16={use_bf16}"
    )

    processed_dir = Path(cfg["paths"]["processed_dir"])
    report_dir = Path(cfg["paths"]["report_dir"])
    ckpt_dir = Path(cfg["paths"]["checkpoint_dir"])
    seq_store_dir = processed_dir / "seq_store"

    with (processed_dir / "meta.json").open("r", encoding="utf-8") as f:
        meta: dict[str, Any] = json.load(f)

    # 1. 构建 Dataset & DataLoader
    batch_size = int(train_cfg["batch_size"])
    num_workers = int(train_cfg["num_workers"])
    seq_len = int(train_cfg["seq_len"])
    wt_target = str(train_cfg["watch_time_target"])

    with Timer("加载 Train / Val / Test_Standard / Test_Random 数据集到内存", logger):
        ds_train = KuaiRandMTLDataset(processed_dir / "train.parquet", seq_store_dir, meta, seq_len, wt_target)
        ds_val = KuaiRandMTLDataset(processed_dir / "val.parquet", seq_store_dir, meta, seq_len, wt_target)
        ds_test_std = KuaiRandMTLDataset(processed_dir / "test_standard.parquet", seq_store_dir, meta, seq_len, wt_target)
        ds_test_rnd = KuaiRandMTLDataset(processed_dir / "test_random.parquet", seq_store_dir, meta, seq_len, wt_target)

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

    # 2. 构建模型、优化器与 Cosine 学习率调度
    model = build_mtl_model(train_cfg["model_name"], meta, train_cfg).to(device)
    n_params = sum(p.numel() for p in model.parameters())
    logger.info(f"模型参数量: {n_params / 1e6:.2f}M")

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_cfg["lr"]),
        weight_decay=float(train_cfg["weight_decay"]),
    )
    epochs = int(train_cfg["epochs"])
    total_steps = max(1, epochs * len(train_loader))
    warmup_steps = max(1, int(0.05 * total_steps))

    def lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return max(0.05, 0.5 * (1.0 + math.cos(math.pi * progress)))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, lr_lambda)
    bce_loss = nn.BCEWithLogitsLoss()
    reg_loss = nn.SmoothL1Loss(beta=0.5)
    task_weights = train_cfg["task_weights"]
    grad_clip = float(train_cfg.get("grad_clip", 5.0))

    run_tag = f"nn_{train_cfg['model_name']}_L{seq_len}_{wt_target}"
    best_ckpt_path = ckpt_dir / f"{run_tag}_best.pt"
    best_val_gauc = -1.0
    epoch_logs: list[dict[str, Any]] = []

    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    # 3. 训练主循环
    for epoch in range(1, epochs + 1):
        model.train()
        t0 = time.perf_counter()
        running_loss = 0.0
        seen_samples = 0

        pbar = tqdm(train_loader, desc=f"Epoch {epoch}/{epochs}", leave=False)
        for batch in pbar:
            bs = batch["y_long_view"].shape[0]
            batch = move_batch_to_device(batch, device)

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_bf16):
                outputs = model(batch)
                loss, details = compute_mtl_loss(outputs, batch, task_weights, bce_loss, reg_loss)

            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()
            scheduler.step()

            running_loss += details["total"] * bs
            seen_samples += bs
            pbar.set_postfix(loss=f"{details['total']:.4f}", lr=f"{scheduler.get_last_lr()[0]:.2e}")

        elapsed = time.perf_counter() - t0
        throughput = seen_samples / max(elapsed, 1e-6)
        avg_train_loss = running_loss / max(seen_samples, 1)

        val_metrics = evaluate_loader(model, val_loader, ds_val, device, use_bf16)
        val_lv_gauc = val_metrics["long_view"]["gauc"]
        logger.info(
            f"Epoch {epoch}/{epochs} | train_loss={avg_train_loss:.4f} | "
            f"throughput={throughput:,.0f} samples/s ({elapsed:.1f}s)"
        )
        log_eval_summary("val", val_metrics)

        epoch_logs.append(
            {
                "epoch": epoch,
                "train_loss": round(avg_train_loss, 5),
                "train_throughput_samples_per_sec": round(throughput, 1),
                "val_long_view_gauc": val_lv_gauc,
                "val_watch_time_xauc": val_metrics["watch_time"]["user_xauc"],
            }
        )

        # 以 Val 主目标 GAUC 作为选模标准 (注意推荐场景极易 One-Epoch Overfitting，保存最佳 checkpoint 极其重要!)
        if not math.isnan(val_lv_gauc) and val_lv_gauc > best_val_gauc:
            best_val_gauc = val_lv_gauc
            torch.save(model.state_dict(), best_ckpt_path)
            logger.info(f"  ★ 新最佳 Val LV_GAUC={best_val_gauc:.5f}，已保存至 {best_ckpt_path}")

    # 4. 加载最佳 Checkpoint，在 Standard (有偏) 与 Random (无偏) 双测试集上最终评测
    if best_ckpt_path.exists():
        model.load_state_dict(torch.load(best_ckpt_path, map_location=device, weights_only=True))

    logger.info("=" * 72)
    logger.info("最佳模型双分布最终评测 (Standard Biased vs. Random Unbiased):")
    test_std_metrics = evaluate_loader(model, test_std_loader, ds_test_std, device, use_bf16)
    log_eval_summary("test_standard", test_std_metrics)

    test_rnd_metrics = (
        evaluate_loader(model, test_rnd_loader, ds_test_rnd, device, use_bf16)
        if len(ds_test_rnd) > 0
        else {}
    )
    if test_rnd_metrics:
        log_eval_summary("test_random", test_rnd_metrics)
    logger.info("=" * 72)

    peak_vram_mb = (
        round(torch.cuda.max_memory_allocated(device) / (1024 ** 2), 1)
        if device.type == "cuda"
        else 0.0
    )

    final_report = {
        "run_tag": run_tag,
        "train_cfg": train_cfg,
        "num_params_million": round(n_params / 1e6, 3),
        "peak_vram_mb": peak_vram_mb,
        "best_val_long_view_gauc": best_val_gauc,
        "epoch_history": epoch_logs,
        "test_standard": test_std_metrics,
        "test_random": test_rnd_metrics,
    }
    out_path = report_dir / f"{run_tag}_metrics.json"
    save_json(final_report, out_path)
    logger.info(f"完整多目标评测报告已保存: {out_path} (峰值显存: {peak_vram_mb} MB)")


if __name__ == "__main__":
    main()
