#!/usr/bin/env python3
"""
Step 0: 无真实数据端到端冒烟自检脚本 (10~20 秒跑完整个第一阶段流水线)。

用途:
在你刚登录远程 SSH 机器、还没下载完几个 GB 的 KuaiRand 数据之前，先运行本脚本:
  1. 在临时目录构造一份完全符合 KuaiRand schema 的微型模拟数据；
  2. 依次自动调用 01_convert_to_parquet -> 02_eda -> 03_preprocess_and_split
     -> 04_train_lgbm_baseline -> 05_train_mtl_nn (MMoE)；
  3. 验证 DuckDB / Polars / PyTorch / LightGBM / CUDA BF16 全部环境与代码零报错！

用法:
    python scripts/00_smoke_test.py
"""
from __future__ import annotations

import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import polars as pl
import yaml

PROJECT_ROOT = Path(__file__).resolve().parent.parent


def generate_synthetic_kuairand(raw_dir: Path) -> None:
    """生成严格对齐 KuaiRand 官方 schema 的微型 CSV 文件用于全链路联调。"""
    rng = np.random.default_rng(42)
    data_dir = raw_dir / "data"
    data_dir.mkdir(parents=True, exist_ok=True)

    n_users = 80
    n_videos = 300
    n_authors = 50

    # 1. user_features_pure.csv
    user_df = pl.DataFrame(
        {
            "user_id": np.arange(1, n_users + 1, dtype=np.int32),
            "user_active_degree": rng.choice(["full_active", "high_active", "middle_active"], size=n_users),
            "is_lowactive_period": rng.integers(0, 2, size=n_users),
            "is_live_streamer": rng.integers(0, 2, size=n_users),
            "is_video_author": rng.integers(0, 2, size=n_users),
            "follow_user_num": rng.integers(0, 500, size=n_users),
            "fans_user_num": rng.integers(0, 1000, size=n_users),
            "friend_user_num": rng.integers(0, 100, size=n_users),
            "register_days": rng.integers(1, 1500, size=n_users),
            **{f"onehot_feat{i}": rng.integers(0, 10, size=n_users) for i in range(12)},
        }
    )
    user_df.write_csv(data_dir / "user_features_pure.csv")

    # 2. video_features_basic_pure.csv
    video_durs = rng.integers(5000, 120000, size=n_videos)
    video_df = pl.DataFrame(
        {
            "video_id": np.arange(1, n_videos + 1, dtype=np.int32),
            "author_id": rng.integers(1, n_authors + 1, size=n_videos),
            "video_type": rng.choice(["NORMAL", "AD"], size=n_videos, p=[0.95, 0.05]),
            "upload_dt": ["2022-04-01"] * n_videos,
            "upload_type": rng.choice(["LongImport", "ShortCamera", "Web"], size=n_videos),
            "visible_status": np.zeros(n_videos, dtype=np.int32),
            "video_duration": video_durs,
            "music_id": rng.integers(1, 80, size=n_videos),
            "music_type": rng.integers(0, 8, size=n_videos),
            "tag": [f"{rng.integers(1, 30)},{rng.integers(1, 30)}" for _ in range(n_videos)],
        }
    )
    video_df.write_csv(data_dir / "video_features_basic_pure.csv")

    def make_logs(dates: list[int], n_rows: int, is_rand: int) -> pl.DataFrame:
        u = rng.integers(1, n_users + 1, size=n_rows)
        v = rng.integers(1, n_videos + 1, size=n_rows)
        d = rng.choice(dates, size=n_rows)
        hourmin = rng.integers(0, 24, size=n_rows) * 100 + rng.integers(0, 60, size=n_rows)
        # 构造随日期单调递增的毫秒时间戳
        base_ts = (d - 20220400).astype(np.int64) * 86_400_000 + hourmin.astype(np.int64) * 60_000
        time_ms = base_ts + rng.integers(0, 50_000, size=n_rows)
        dur = video_durs[v - 1]
        # 人造可学习信号: 用户ID与视频ID同奇偶且非随机曝光时，长播概率更高
        logits = 0.6 * ((u % 2) == (v % 2)).astype(np.float32) - 0.5 * is_rand - 0.3
        prob_lv = 1.0 / (1.0 + np.exp(-logits))
        lv = (rng.random(n_rows) < prob_lv).astype(np.int8)
        play = np.where(lv == 1, dur * rng.uniform(0.7, 1.3, size=n_rows), dur * rng.uniform(0.02, 0.4, size=n_rows)).astype(np.int32)
        like = ((lv == 1) & (rng.random(n_rows) < 0.15)).astype(np.int8)
        hate = ((lv == 0) & (rng.random(n_rows) < 0.03)).astype(np.int8)

        return pl.DataFrame(
            {
                "user_id": u,
                "video_id": v,
                "date": d,
                "hourmin": hourmin,
                "time_ms": time_ms,
                "is_click": lv,
                "is_like": like,
                "is_follow": np.zeros(n_rows, dtype=np.int8),
                "is_comment": np.zeros(n_rows, dtype=np.int8),
                "is_forward": np.zeros(n_rows, dtype=np.int8),
                "is_hate": hate,
                "long_view": lv,
                "play_time_ms": play,
                "duration_ms": dur,
                "profile_stay_time": np.zeros(n_rows, dtype=np.int32),
                "comment_stay_time": np.zeros(n_rows, dtype=np.int32),
                "is_profile_enter": np.zeros(n_rows, dtype=np.int8),
                "is_rand": np.full(n_rows, is_rand, dtype=np.int8),
                "tab": rng.choice([0, 1, 2], size=n_rows, p=[0.7, 0.2, 0.1]),
            }
        )

    dates_p1 = list(range(20220408, 20220422))
    dates_p2 = list(range(20220422, 20220431)) + list(range(20220501, 20220509))
    make_logs(dates_p1, 4000, is_rand=0).write_csv(data_dir / "log_standard_4_08_to_4_21_pure.csv")
    make_logs(dates_p2, 5000, is_rand=0).write_csv(data_dir / "log_standard_4_22_to_5_08_pure.csv")
    make_logs(dates_p2, 2000, is_rand=1).write_csv(data_dir / "log_random_4_22_to_5_08_pure.csv")


def run_step(cmd: list[str]) -> None:
    print(f"\n>>> 运行命令: {' '.join(cmd)}")
    subprocess.run(cmd, cwd=PROJECT_ROOT, check=True)


def main() -> None:
    tmp_root = Path(tempfile.mkdtemp(prefix="kuairand_smoke_"))
    try:
        raw_dir = tmp_root / "raw"
        generate_synthetic_kuairand(raw_dir)

        smoke_cfg = {
            "dataset_name": "smoke",
            "paths": {
                "raw_dir": raw_dir.as_posix(),
                "parquet_dir": (tmp_root / "parquet").as_posix(),
                "processed_dir": (tmp_root / "processed").as_posix(),
                "report_dir": (tmp_root / "reports").as_posix(),
                "checkpoint_dir": (tmp_root / "checkpoints").as_posix(),
            },
            "split": {
                "train_start_date": 20220408,
                "train_end_date": 20220430,
                "val_start_date": 20220501,
                "val_end_date": 20220503,
                "test_start_date": 20220504,
                "test_end_date": 20220508,
            },
            "features": {
                "min_freq": 2,
                "num_dense_buckets": 16,
                "d2q_duration_buckets": 10,
                "max_seq_len": 30,
            },
            "train": {
                "seed": 42,
                "model_name": "mmoe",
                "seq_len": 20,
                "batch_size": 256,
                "num_workers": 0,
                "epochs": 2,
                "lr": 2e-3,
                "weight_decay": 1e-5,
                "grad_clip": 5.0,
                "use_bf16": True,
                "embed_dim": 8,
                "dcn_layers": 2,
                "expert_dims": [64, 32],
                "num_experts": 4,
                "tower_dims": [16],
                "dropout": 0.1,
                "task_weights": {
                    "long_view": 1.0,
                    "is_like": 0.5,
                    "is_hate": 0.3,
                    "watch_time": 0.5,
                },
                "watch_time_target": "log_play_time",
            },
        }
        cfg_path = tmp_root / "smoke.yaml"
        with cfg_path.open("w", encoding="utf-8") as f:
            yaml.safe_dump(smoke_cfg, f)

        py = sys.executable
        run_step([py, "scripts/01_convert_to_parquet.py", "--config", cfg_path.as_posix()])
        run_step([py, "scripts/02_eda.py", "--config", cfg_path.as_posix()])
        run_step([py, "scripts/03_preprocess_and_split.py", "--config", cfg_path.as_posix()])
        run_step([py, "scripts/04_train_lgbm_baseline.py", "--config", cfg_path.as_posix(), "--num_boost_round", "30"])
        run_step([py, "scripts/05_train_mtl_nn.py", "--config", cfg_path.as_posix(), "--model", "mmoe", "--seq_encoder", "din", "--epochs", "1"])
        run_step([
            py, "scripts/05_train_mtl_nn.py", "--config", cfg_path.as_posix(),
            "--model", "ple", "--seq_encoder", "hstu", "--watch_time_target", "d2q_quantile",
            "--video_id_dropout", "0.15", "--debias_mode", "ips", "--epochs", "1",
        ])
        run_step([py, "scripts/06_summarize_experiments.py", "--config", cfg_path.as_posix()])

        print("\n✅ 全链路冒烟测试通过 (含 Day 1 + Day 2 PLE/DIN/HSTU/D2Q/IPS)！")
    finally:
        shutil.rmtree(tmp_root, ignore_errors=True)


if __name__ == "__main__":
    main()
