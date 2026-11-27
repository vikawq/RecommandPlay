#!/usr/bin/env python3
"""
Step 4: Day 1 树模型单目标基线 (LightGBM 预测 long_view)。

为什么在深度精排之前必须先跑一个 LightGBM? (字节算法实战 Sense):
1. 【防穿越安检仪】: 树模型会直接输出 Feature Importance Top-15。如果存在隐蔽的未来穿越，
   往往会在几分钟内通过异常飙高的 AUC (如 0.99) 或异常特征权重立刻暴露；
2. 【工业界强基线】: 在表格静态+统计特征上，GBDT 极难被随手写的 DNN 打败。
   如果深度模型连不带序列的 LightGBM 都打不过，说明深度模型特征/优化器/Embedding 有 Bug；
3. 【有偏 vs 无偏初探】: 提前观察 `test_standard` 与 `test_random` 上的 GAUC 差距，
   建立对曝光选择偏差 (Selection Bias) 的第一手感性认识。

用法:
    python scripts/04_train_lgbm_baseline.py --config configs/1k.yaml
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import lightgbm as lgb
import numpy as np
import polars as pl

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.metrics.evaluator import compute_binary_metrics, compute_slice_analysis
from src.utils.common import Timer, get_logger, load_config, save_json

logger = get_logger("04_lgbm")


def load_tabular_split(
    parquet_path: Path,
    feature_cols: list[str],
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """加载 LightGBM 所需的特征矩阵与评测辅助列。"""
    need_cols = feature_cols + [
        "long_view",
        "raw_user_id",
        "duration_ms",
        "play_time_ms",
        "vid_hist_imp",
    ]
    df = pl.read_parquet(parquet_path, columns=list(dict.fromkeys(need_cols)))
    X = df.select(feature_cols).to_numpy().astype(np.float32, copy=False)
    y = df.get_column("long_view").to_numpy().astype(np.float32, copy=False)
    raw_u = df.get_column("raw_user_id").to_numpy().astype(np.int32, copy=False)
    dur_ms = df.get_column("duration_ms").to_numpy().astype(np.int32, copy=False)
    play_ms = df.get_column("play_time_ms").to_numpy().astype(np.int32, copy=False)
    vid_imp = df.get_column("vid_hist_imp").to_numpy().astype(np.float32, copy=False)
    return X, y, raw_u, dur_ms, play_ms, vid_imp


def main() -> None:
    parser = argparse.ArgumentParser(description="Day 1 LightGBM 单目标基线")
    parser.add_argument("--config", type=str, required=True)
    parser.add_argument("--num_boost_round", type=int, default=600)
    args = parser.parse_args()

    cfg = load_config(args.config)
    processed_dir = Path(cfg["paths"]["processed_dir"])
    report_dir = Path(cfg["paths"]["report_dir"])

    with (processed_dir / "meta.json").open("r", encoding="utf-8") as f:
        meta: dict[str, Any] = json.load(f)

    # LightGBM 使用: 低/中基数类别特征 + 原始连续特征 (树模型对单调缩放不敏感，直接喂 dense_cols + 类别特征)
    # 剔除超高基数 video_id/music_id 防止树模型严重过拟合 ID
    lgb_cat_cols = [
        c for c in meta["sparse_cols"] if c not in ("video_id", "author_id", "music_id")
    ]
    feature_cols = lgb_cat_cols + meta["dense_cols"]

    with Timer("加载 Train / Val / Test_Standard / Test_Random 表格特征", logger):
        X_tr, y_tr, _, _, _, _ = load_tabular_split(processed_dir / "train.parquet", feature_cols)
        X_va, y_va, u_va, dur_va, play_va, imp_va = load_tabular_split(
            processed_dir / "val.parquet", feature_cols
        )
        X_ts, y_ts, u_ts, dur_ts, play_ts, imp_ts = load_tabular_split(
            processed_dir / "test_standard.parquet", feature_cols
        )
        X_trnd, y_trnd, u_trnd, dur_trnd, play_trnd, imp_trnd = load_tabular_split(
            processed_dir / "test_random.parquet", feature_cols
        )

    cat_indices = list(range(len(lgb_cat_cols)))
    dtrain = lgb.Dataset(X_tr, label=y_tr, feature_name=feature_cols, categorical_feature=cat_indices)
    dval = lgb.Dataset(X_va, label=y_va, reference=dtrain, feature_name=feature_cols, categorical_feature=cat_indices)

    params = {
        "objective": "binary",
        "metric": "auc",
        "learning_rate": 0.05,
        "num_leaves": 63,
        "min_data_in_leaf": 100,
        "feature_fraction": 0.8,
        "bagging_fraction": 0.8,
        "bagging_freq": 1,
        "n_jobs": -1,
        "seed": int(cfg["train"]["seed"]),
        "verbose": -1,
    }

    with Timer("训练 LightGBM 单目标 (long_view) 基线", logger):
        model = lgb.train(
            params,
            dtrain,
            num_boost_round=args.num_boost_round,
            valid_sets=[dval],
            callbacks=[
                lgb.early_stopping(stopping_rounds=30, verbose=True),
                lgb.log_evaluation(period=50),
            ],
        )

    # 输出 Top-15 特征重要性，直观检查是否符合业务直觉且无穿越
    importances = model.feature_importance(importance_type="gain")
    top_idx = np.argsort(-importances)[:15]
    logger.info("LightGBM Top-15 特征重要性 (Gain):")
    top_feats = []
    for idx in top_idx:
        name = feature_cols[idx]
        gain = float(importances[idx])
        top_feats.append({"feature": name, "gain": round(gain, 2)})
        logger.info(f"  - {name:28s}: {gain:,.1f}")

    results: dict[str, Any] = {
        "model": "lightgbm_long_view",
        "best_iteration": int(model.best_iteration),
        "top_features": top_feats,
    }

    eval_sets = [
        ("val", X_va, y_va, u_va, dur_va, play_va, imp_va),
        ("test_standard", X_ts, y_ts, u_ts, dur_ts, play_ts, imp_ts),
        ("test_random", X_trnd, y_trnd, u_trnd, dur_trnd, play_trnd, imp_trnd),
    ]
    for name, X, y, u, dur, play, imp in eval_sets:
        if len(y) == 0:
            continue
        pred = model.predict(X, num_iteration=model.best_iteration)
        m = compute_binary_metrics(y, pred, u)
        sl = compute_slice_analysis(y, pred, play, None, u, dur, imp)
        results[name] = {"long_view": m, "slices": sl}
        logger.info(
            f"[{name:13s}] GAUC={m['gauc']:.5f} | GlobalAUC={m['global_auc']:.5f} | "
            f"LogLoss={m['logloss']:.5f} | PCOC={m['pcoc']:.4f} | NDCG@10={m['ndcg@10']:.5f}"
        )

    out_path = report_dir / "lgbm_baseline_metrics.json"
    save_json(results, out_path)
    logger.info(f"LightGBM 评测报告已保存至: {out_path}")


if __name__ == "__main__":
    main()
