#!/usr/bin/env python3
"""
Step 3: 零穿越特征工程 + 严格时间切分 + D2Q 时长分位数标签 + CSR Memmap 行为序列构建。

核心工程与算法设计 (面试高频深挖点):
1. 【严格零穿越滞后统计特征 (Strictly Lagged Historical Stats)】
   - 工业界绝对禁止用全量数据算 video CTR / author CTR！
   - 我们用 DuckDB SQL 按天聚合标准日志，再通过 `ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING`
     (严格 T-1 之前累计) 与 `7 PRECEDING AND 1 PRECEDING` (近 7 天滑动窗口) 计算视频和作者历史表现，
     并使用贝叶斯平滑 (Bayesian Smoothing) 防止低曝光视频统计方差爆炸。
2. 【严格训练集拟合编码器 (Train-Only Fit)】
   - 稀疏 ID 词表 (含 `<PAD>=0`, `<OOV>=1`)、连续特征等频分桶边界、D2Q 时长分位数桶，
     全部**仅在 Train 集上拟合**，再 Transform 到 Val / Test_Standard / Test_Random。
3. 【D2Q (Duration-Deconfounded Quantile) 标签预计算】
   - 提前在预处理阶段按 `duration_ms` 等频划分 20 个时长桶，计算每条样本在同长度视频中的观看时长分位数
     `d2q_quantile ∈ [0, 1]`，Day 2 可以一键切换标签对比 `log_play_time` vs `d2q_quantile`！
4. 【CSR + `seq_end_idx` 高吞吐变长序列存储 (Infra 亮点)】
   - 如果直接给 1100 万条样本各存一份长度为 500 的序列，磁盘会膨胀到 100GB+！
   - 我们把所有用户的标准日志按 `(user_idx, time_ms)` 拼成紧凑的一维 CSR Memmap 数组 (仅 ~200MB)，
     再对每条样本用 `np.searchsorted(user_times, target_time_ms, side='left')` 算出严格 `< target_time_ms`
     的截止游标 `seq_end_idx`。
   - 好处: (a) 数学上 100% 零未来穿越; (b) Day 2 调整 seq_len=20/50/100/300/500 无需重跑预处理！

用法:
    python scripts/03_preprocess_and_split.py --config configs/1k.yaml
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import duckdb
import numpy as np
import polars as pl

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.common import Timer, get_logger, load_config, save_json

logger = get_logger("03_preprocess")

# ------------------------------------------------------------------------------
# 特征清单定义 (清晰区分类别特征与连续特征，方便 LightGBM 与 PyTorch 共享同一份数据)
# ------------------------------------------------------------------------------
SPARSE_USER_COLS = [
    "user_id",
    "user_active_degree",
    "is_lowactive_period",
    "is_live_streamer",
    "is_video_author",
    "onehot_feat0",
    "onehot_feat1",
    "onehot_feat2",
    "onehot_feat3",
    "onehot_feat4",
    "onehot_feat5",
    "onehot_feat6",
    "onehot_feat7",
    "onehot_feat8",
    "onehot_feat9",
    "onehot_feat10",
    "onehot_feat11",
]

SPARSE_VIDEO_COLS = [
    "video_id",
    "author_id",
    "video_type",
    "upload_type",
    "music_id",
    "music_type",
    "primary_tag",
]

SPARSE_CONTEXT_COLS = [
    "tab",
    "hour_bucket",
    "weekday",
]

ALL_SPARSE_COLS = SPARSE_USER_COLS + SPARSE_VIDEO_COLS + SPARSE_CONTEXT_COLS

# 连续特征 (既保留 log1p 数值供树模型/MLP 使用，也生成分桶离散 ID 供 Embedding 查表)
DENSE_COLS = [
    "duration_sec",
    "follow_user_num",
    "fans_user_num",
    "friend_user_num",
    "register_days",
    # 严格 T-1 滞后历史统计特征 (零穿越!)
    "vid_hist_imp",
    "vid_hist_lv_rate",
    "vid_hist_like_rate",
    "vid_hist_avg_play_ratio",
    "vid_7d_imp",
    "vid_7d_lv_rate",
    "author_hist_imp",
    "author_hist_lv_rate",
    "user_hist_imp",
    "user_hist_lv_rate",
    "user_hist_like_rate",
]


def build_joined_base_tables(
    con: duckdb.DuckDBPyConnection,
    parquet_dir: Path,
    split: dict[str, int],
) -> None:
    """
    在 DuckDB 内存中构建干净的特征宽表视图，并计算严格 T-1 滞后统计特征。
    """
    std_pq = (parquet_dir / "log_standard.parquet").as_posix()
    rand_pq = (parquet_dir / "log_random.parquet").as_posix()
    user_pq = (parquet_dir / "user_features.parquet").as_posix()
    video_pq = (parquet_dir / "video_features_basic.parquet").as_posix()

    # 探测 user_features 与 video_features_basic 实际存在的列，避免不同版本报错
    u_cols = {r[0] for r in con.execute(f"DESCRIBE SELECT * FROM read_parquet('{user_pq}')").fetchall()}
    v_cols = {r[0] for r in con.execute(f"DESCRIBE SELECT * FROM read_parquet('{video_pq}')").fetchall()}

    def safe_u(col: str, default: str = "'-1'", cast: str = "VARCHAR") -> str:
        if col in u_cols:
            return f"COALESCE(TRY_CAST(u.{col} AS {cast}), {default}) AS {col}"
        return f"CAST({default} AS {cast}) AS {col}"

    def safe_v(col: str, default: str = "'-1'", cast: str = "VARCHAR") -> str:
        if col in v_cols:
            return f"COALESCE(TRY_CAST(v.{col} AS {cast}), {default}) AS {col}"
        return f"CAST({default} AS {cast}) AS {col}"

    # 1) 清洗后的视频静态属性视图 (处理多值 tag: 取第一个主标签 primary_tag)
    tag_expr = (
        "COALESCE(NULLIF(split_part(CAST(v.tag AS VARCHAR), ',', 1), ''), '-1') AS primary_tag"
        if "tag" in v_cols
        else "'-1' AS primary_tag"
    )
    con.execute(f"""
        CREATE OR REPLACE TEMP VIEW v_video_clean AS
        SELECT
            CAST(v.video_id AS INTEGER) AS video_id,
            {safe_v('author_id', '-1', 'INTEGER')},
            {safe_v('video_type', "'-1'", 'VARCHAR')},
            {safe_v('upload_type', "'-1'", 'VARCHAR')},
            {safe_v('music_id', '-1', 'BIGINT')},
            {safe_v('music_type', "'-1'", 'VARCHAR')},
            {tag_expr}
        FROM read_parquet('{video_pq}') v
        QUALIFY ROW_NUMBER() OVER (PARTITION BY v.video_id) = 1;
    """)

    # 2) 清洗后的用户静态属性视图
    onehot_exprs = [safe_u(f"onehot_feat{i}", "'-1'", "VARCHAR") for i in range(12)]
    con.execute(f"""
        CREATE OR REPLACE TEMP VIEW v_user_clean AS
        SELECT
            CAST(u.user_id AS INTEGER) AS user_id,
            {safe_u('user_active_degree', "'-1'", 'VARCHAR')},
            {safe_u('is_lowactive_period', '0', 'INTEGER')},
            {safe_u('is_live_streamer', '0', 'INTEGER')},
            {safe_u('is_video_author', '0', 'INTEGER')},
            {safe_u('follow_user_num', '0', 'DOUBLE')},
            {safe_u('fans_user_num', '0', 'DOUBLE')},
            {safe_u('friend_user_num', '0', 'DOUBLE')},
            {safe_u('register_days', '0', 'DOUBLE')},
            {", ".join(onehot_exprs)}
        FROM read_parquet('{user_pq}') u
        QUALIFY ROW_NUMBER() OVER (PARTITION BY u.user_id) = 1;
    """)

    # 3) 计算严格 T-1 滞后统计特征 (仅从标准日志 log_standard 按日聚合，杜绝未来穿越!)
    #    使用贝叶斯平滑 (prior_cnt=10, prior_rate=全局先验)，避免新视频 1 次曝光 1 次点赞得出 CTR=1.0 的噪音
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE t_video_daily_stats AS
        WITH daily AS (
            SELECT
                video_id,
                date,
                COUNT(*) AS imp,
                SUM(long_view) AS lv_sum,
                SUM(is_like) AS like_sum,
                SUM(LEAST(play_time_ms * 1.0 / NULLIF(duration_ms, 0), 2.0)) AS ratio_sum
            FROM read_parquet('{std_pq}')
            GROUP BY video_id, date
        ),
        cum AS (
            SELECT
                video_id,
                date,
                -- 严格不包含当天: BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING
                COALESCE(SUM(imp) OVER w_all, 0) AS hist_imp,
                COALESCE(SUM(lv_sum) OVER w_all, 0) AS hist_lv,
                COALESCE(SUM(like_sum) OVER w_all, 0) AS hist_like,
                COALESCE(SUM(ratio_sum) OVER w_all, 0.0) AS hist_ratio,
                -- 近 7 个活跃日窗口 (同样严格 T-1 之前)
                COALESCE(SUM(imp) OVER w_7d, 0) AS imp_7d,
                COALESCE(SUM(lv_sum) OVER w_7d, 0) AS lv_7d
            FROM daily
            WINDOW
                w_all AS (PARTITION BY video_id ORDER BY date ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING),
                w_7d  AS (PARTITION BY video_id ORDER BY date ROWS BETWEEN 7 PRECEDING AND 1 PRECEDING)
        )
        SELECT
            video_id,
            date,
            CAST(hist_imp AS FLOAT) AS vid_hist_imp,
            CAST((hist_lv + 3.0) / (hist_imp + 10.0) AS FLOAT) AS vid_hist_lv_rate,
            CAST((hist_like + 0.2) / (hist_imp + 10.0) AS FLOAT) AS vid_hist_like_rate,
            CAST((hist_ratio + 5.0) / (hist_imp + 10.0) AS FLOAT) AS vid_hist_avg_play_ratio,
            CAST(imp_7d AS FLOAT) AS vid_7d_imp,
            CAST((lv_7d + 3.0) / (imp_7d + 10.0) AS FLOAT) AS vid_7d_lv_rate
        FROM cum;
    """)

    # 4) 作者维度严格 T-1 滞后统计 (当新视频冷启动时，作者历史表现是最强先验!)
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE t_author_daily_stats AS
        WITH daily AS (
            SELECT
                v.author_id,
                l.date,
                COUNT(*) AS imp,
                SUM(l.long_view) AS lv_sum
            FROM read_parquet('{std_pq}') l
            LEFT JOIN v_video_clean v ON l.video_id = v.video_id
            WHERE v.author_id IS NOT NULL
            GROUP BY v.author_id, l.date
        ),
        cum AS (
            SELECT
                author_id,
                date,
                COALESCE(SUM(imp) OVER w_all, 0) AS hist_imp,
                COALESCE(SUM(lv_sum) OVER w_all, 0) AS hist_lv
            FROM daily
            WINDOW w_all AS (PARTITION BY author_id ORDER BY date ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING)
        )
        SELECT
            author_id,
            date,
            CAST(hist_imp AS FLOAT) AS author_hist_imp,
            CAST((hist_lv + 3.0) / (hist_imp + 10.0) AS FLOAT) AS author_hist_lv_rate
        FROM cum;
    """)

    # 5) 用户维度严格 T-1 滞后统计 (刻画用户的历史平均完播/点赞倾向，缓解用户打分基线漂移)
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE t_user_daily_stats AS
        WITH daily AS (
            SELECT
                user_id,
                date,
                COUNT(*) AS imp,
                SUM(long_view) AS lv_sum,
                SUM(is_like) AS like_sum
            FROM read_parquet('{std_pq}')
            GROUP BY user_id, date
        ),
        cum AS (
            SELECT
                user_id,
                date,
                COALESCE(SUM(imp) OVER w_all, 0) AS hist_imp,
                COALESCE(SUM(lv_sum) OVER w_all, 0) AS hist_lv,
                COALESCE(SUM(like_sum) OVER w_all, 0) AS hist_like
            FROM daily
            WINDOW w_all AS (PARTITION BY user_id ORDER BY date ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING)
        )
        SELECT
            user_id,
            date,
            CAST(hist_imp AS FLOAT) AS user_hist_imp,
            CAST((hist_lv + 3.0) / (hist_imp + 10.0) AS FLOAT) AS user_hist_lv_rate,
            CAST((hist_like + 0.2) / (hist_imp + 10.0) AS FLOAT) AS user_hist_like_rate
        FROM cum;
    """)

    # 为随机测试集构造截至 test_start_date 之前最新的历史统计快照 (防止随机集里某视频当天无 standard 日志导致 join 为空)
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE t_video_latest_before_test AS
        SELECT
            video_id,
            CAST(COUNT(*) AS FLOAT) AS vid_hist_imp,
            CAST((SUM(long_view) + 3.0) / (COUNT(*) + 10.0) AS FLOAT) AS vid_hist_lv_rate,
            CAST((SUM(is_like) + 0.2) / (COUNT(*) + 10.0) AS FLOAT) AS vid_hist_like_rate,
            CAST((SUM(LEAST(play_time_ms * 1.0 / NULLIF(duration_ms, 0), 2.0)) + 5.0) / (COUNT(*) + 10.0) AS FLOAT) AS vid_hist_avg_play_ratio,
            CAST(SUM(CASE WHEN date >= {split['val_start_date']} THEN 1 ELSE 0 END) AS FLOAT) AS vid_7d_imp,
            CAST((SUM(CASE WHEN date >= {split['val_start_date']} THEN long_view ELSE 0 END) + 3.0)
                 / (SUM(CASE WHEN date >= {split['val_start_date']} THEN 1 ELSE 0 END) + 10.0) AS FLOAT) AS vid_7d_lv_rate
        FROM read_parquet('{std_pq}')
        WHERE date < {split['test_start_date']}
        GROUP BY video_id;
    """)

    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE t_author_latest_before_test AS
        SELECT
            v.author_id,
            CAST(COUNT(*) AS FLOAT) AS author_hist_imp,
            CAST((SUM(l.long_view) + 3.0) / (COUNT(*) + 10.0) AS FLOAT) AS author_hist_lv_rate
        FROM read_parquet('{std_pq}') l
        LEFT JOIN v_video_clean v ON l.video_id = v.video_id
        WHERE l.date < {split['test_start_date']} AND v.author_id IS NOT NULL
        GROUP BY v.author_id;
    """)

    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE t_user_latest_before_test AS
        SELECT
            user_id,
            CAST(COUNT(*) AS FLOAT) AS user_hist_imp,
            CAST((SUM(long_view) + 3.0) / (COUNT(*) + 10.0) AS FLOAT) AS user_hist_lv_rate,
            CAST((SUM(is_like) + 0.2) / (COUNT(*) + 10.0) AS FLOAT) AS user_hist_like_rate
        FROM read_parquet('{std_pq}')
        WHERE date < {split['test_start_date']}
        GROUP BY user_id;
    """)


def extract_split_polars(
    con: duckdb.DuckDBPyConnection,
    log_parquet: Path,
    start_date: int,
    end_date: int,
    use_snapshot_stats: bool = False,
) -> pl.DataFrame:
    """
    抽取指定时间段的样本并关联全部静态特征与严格 T-1 滞后历史统计特征，返回 Polars DataFrame。
    """
    if use_snapshot_stats:
        v_join = "LEFT JOIN t_video_latest_before_test vs ON l.video_id = vs.video_id"
        a_join = "LEFT JOIN t_author_latest_before_test as_t ON v.author_id = as_t.author_id"
        u_join = "LEFT JOIN t_user_latest_before_test us ON l.user_id = us.user_id"
    else:
        v_join = "LEFT JOIN t_video_daily_stats vs ON l.video_id = vs.video_id AND l.date = vs.date"
        a_join = "LEFT JOIN t_author_daily_stats as_t ON v.author_id = as_t.author_id AND l.date = as_t.date"
        u_join = "LEFT JOIN t_user_daily_stats us ON l.user_id = us.user_id AND l.date = us.date"

    sql = f"""
    SELECT
        -- 标识与时间字段 (用于评测分组 GAUC、构建零穿越序列指针)
        l.user_id AS raw_user_id,
        l.video_id AS raw_video_id,
        l.date,
        l.time_ms,
        l.is_rand,
        l.play_time_ms,
        l.duration_ms,

        -- 多目标标签
        l.long_view,
        l.is_click,
        l.is_like,
        l.is_follow,
        l.is_comment,
        l.is_forward,
        l.is_hate,
        CAST(LN(1.0 + GREATEST(l.play_time_ms, 0) / 1000.0) AS FLOAT) AS log_play_time,
        CAST(LEAST(GREATEST(l.play_time_ms, 0) * 1.0 / GREATEST(l.duration_ms, 1000), 2.0) AS FLOAT) AS play_ratio,

        -- 稀疏类别特征 (统一转 VARCHAR 方便词表编码)
        CAST(l.user_id AS VARCHAR) AS user_id,
        COALESCE(u.user_active_degree, '-1') AS user_active_degree,
        CAST(COALESCE(u.is_lowactive_period, 0) AS VARCHAR) AS is_lowactive_period,
        CAST(COALESCE(u.is_live_streamer, 0) AS VARCHAR) AS is_live_streamer,
        CAST(COALESCE(u.is_video_author, 0) AS VARCHAR) AS is_video_author,
        COALESCE(u.onehot_feat0, '-1') AS onehot_feat0,
        COALESCE(u.onehot_feat1, '-1') AS onehot_feat1,
        COALESCE(u.onehot_feat2, '-1') AS onehot_feat2,
        COALESCE(u.onehot_feat3, '-1') AS onehot_feat3,
        COALESCE(u.onehot_feat4, '-1') AS onehot_feat4,
        COALESCE(u.onehot_feat5, '-1') AS onehot_feat5,
        COALESCE(u.onehot_feat6, '-1') AS onehot_feat6,
        COALESCE(u.onehot_feat7, '-1') AS onehot_feat7,
        COALESCE(u.onehot_feat8, '-1') AS onehot_feat8,
        COALESCE(u.onehot_feat9, '-1') AS onehot_feat9,
        COALESCE(u.onehot_feat10, '-1') AS onehot_feat10,
        COALESCE(u.onehot_feat11, '-1') AS onehot_feat11,

        CAST(l.video_id AS VARCHAR) AS video_id,
        CAST(COALESCE(v.author_id, -1) AS VARCHAR) AS author_id,
        COALESCE(v.video_type, '-1') AS video_type,
        COALESCE(v.upload_type, '-1') AS upload_type,
        CAST(COALESCE(v.music_id, -1) AS VARCHAR) AS music_id,
        COALESCE(v.music_type, '-1') AS music_type,
        COALESCE(v.primary_tag, '-1') AS primary_tag,

        CAST(l.tab AS VARCHAR) AS tab,
        CAST(CAST(l.hourmin / 100 AS INTEGER) AS VARCHAR) AS hour_bucket,
        CAST(DAYOFWEEK(STRPTIME(CAST(l.date AS VARCHAR), '%Y%m%d')) AS VARCHAR) AS weekday,

        -- 连续数值特征 (log1p 变换前保留原始非负尺度)
        CAST(GREATEST(l.duration_ms, 0) / 1000.0 AS FLOAT) AS duration_sec,
        CAST(GREATEST(COALESCE(u.follow_user_num, 0), 0) AS FLOAT) AS follow_user_num,
        CAST(GREATEST(COALESCE(u.fans_user_num, 0), 0) AS FLOAT) AS fans_user_num,
        CAST(GREATEST(COALESCE(u.friend_user_num, 0), 0) AS FLOAT) AS friend_user_num,
        CAST(GREATEST(COALESCE(u.register_days, 0), 0) AS FLOAT) AS register_days,

        COALESCE(vs.vid_hist_imp, 0.0) AS vid_hist_imp,
        COALESCE(vs.vid_hist_lv_rate, 0.3) AS vid_hist_lv_rate,
        COALESCE(vs.vid_hist_like_rate, 0.02) AS vid_hist_like_rate,
        COALESCE(vs.vid_hist_avg_play_ratio, 0.5) AS vid_hist_avg_play_ratio,
        COALESCE(vs.vid_7d_imp, 0.0) AS vid_7d_imp,
        COALESCE(vs.vid_7d_lv_rate, 0.3) AS vid_7d_lv_rate,
        COALESCE(as_t.author_hist_imp, 0.0) AS author_hist_imp,
        COALESCE(as_t.author_hist_lv_rate, 0.3) AS author_hist_lv_rate,
        COALESCE(us.user_hist_imp, 0.0) AS user_hist_imp,
        COALESCE(us.user_hist_lv_rate, 0.3) AS user_hist_lv_rate,
        COALESCE(us.user_hist_like_rate, 0.02) AS user_hist_like_rate
    FROM read_parquet('{log_parquet.as_posix()}') l
    LEFT JOIN v_user_clean u ON l.user_id = u.user_id
    LEFT JOIN v_video_clean v ON l.video_id = v.video_id
    {v_join}
    {a_join}
    {u_join}
    WHERE l.date BETWEEN {start_date} AND {end_date}
    ORDER BY l.date, l.time_ms
    """
    return con.execute(sql).pl()


def fit_sparse_vocabs(train_df: pl.DataFrame, min_freq: int) -> dict[str, dict[str, int]]:
    """
    仅在训练集上拟合稀疏特征词表:
    - 0 固定保留给 <PAD>
    - 1 固定保留给 <OOV> (频次 < min_freq 或测试集新出现的视频/作者均映射到 1)
    - user_id / tab 等核心低基数字段不按 min_freq 截断，避免用户丢失。
    """
    vocabs: dict[str, dict[str, int]] = {}
    no_prune_cols = {"user_id", "tab", "hour_bucket", "weekday"}
    for col in ALL_SPARSE_COLS:
        vc = train_df.get_column(col).value_counts()
        threshold = 1 if col in no_prune_cols else min_freq
        valid_vals = vc.filter(pl.col("count") >= threshold).get_column(col).to_list()
        # 稳定排序保证词表可复现
        valid_vals_sorted = sorted(str(v) for v in valid_vals if v is not None)
        vocabs[col] = {val: idx + 2 for idx, val in enumerate(valid_vals_sorted)}
    return vocabs


def apply_sparse_vocabs(df: pl.DataFrame, vocabs: dict[str, dict[str, int]]) -> pl.DataFrame:
    """用 Polars replace_strict 将字符串类别特征高速映射为 int32 ID (未见值 -> 1 <OOV>)。"""
    exprs = []
    for col in ALL_SPARSE_COLS:
        mapping = vocabs[col]
        exprs.append(
            pl.col(col)
            .cast(pl.String)
            .replace_strict(mapping, default=1, return_dtype=pl.Int32)
            .alias(col)
        )
    return df.with_columns(exprs)


def fit_dense_transforms(train_df: pl.DataFrame, num_buckets: int) -> dict[str, dict[str, Any]]:
    """
    仅在训练集上拟合连续特征的:
    1) log1p 后的均值与标准差 (供 MLP / Dense 支路使用)
    2) 等频分位数边界 (供连续特征离散化 Embedding 使用)
    """
    stats: dict[str, dict[str, Any]] = {}
    quantiles = np.linspace(0.0, 1.0, num_buckets + 1)[1:-1]
    for col in DENSE_COLS:
        arr = np.log1p(np.clip(train_df.get_column(col).to_numpy().astype(np.float64), 0.0, None))
        mean = float(np.mean(arr))
        std = float(np.std(arr))
        if std < 1e-6:
            std = 1.0
        # 去除重复边界点防止 searchsorted 桶退化
        edges = np.unique(np.quantile(arr, quantiles)).astype(np.float32).tolist()
        stats[col] = {"mean": mean, "std": std, "edges": edges, "num_buckets": len(edges) + 2}
    return stats


def apply_dense_transforms(df: pl.DataFrame, dense_stats: dict[str, dict[str, Any]]) -> pl.DataFrame:
    """同时生成标准化连续特征 (f"{col}_norm") 与分桶离散 ID (f"{col}_bkt", 0 保留给 PAD)。"""
    new_cols = []
    for col in DENSE_COLS:
        st = dense_stats[col]
        raw = df.get_column(col).to_numpy().astype(np.float32)
        log_val = np.log1p(np.clip(raw, 0.0, None))
        norm_val = ((log_val - st["mean"]) / st["std"]).astype(np.float32)
        # bucket ID 从 1 开始，0 保留给 padding
        bkt_val = (np.searchsorted(st["edges"], log_val, side="right") + 1).astype(np.int32)
        new_cols.append(pl.Series(name=f"{col}_norm", values=norm_val))
        new_cols.append(pl.Series(name=f"{col}_bkt", values=bkt_val))
    return df.with_columns(new_cols)


def fit_d2q_mapper(train_df: pl.DataFrame, num_dur_buckets: int) -> dict[str, Any]:
    """
    【短视频精排核心算法: D2Q (Duration-Deconfounded Quantile) 去偏拟合】
    思想 (KDD 2022 快手 D2Q):
      1. 按视频总时长 `duration_ms` 在训练集上等频划分为 M 个时长桶；
      2. 在每个时长桶内部，记录 `play_time_ms` 的经验分位点 (100 个分位数)；
      3. 任意一条样本落入对应时长桶后，通过二分查找算出它在“同长度视频”中的观看时长分位数 q ∈ [0, 1]。
    效果: 5 秒视频看 5 秒 (q≈0.9) 与 60 秒视频看 50 秒 (q≈0.9) 地位等价，彻底消除长视频时长偏置！
    """
    dur = train_df.get_column("duration_ms").to_numpy().astype(np.float64)
    play = np.clip(train_df.get_column("play_time_ms").to_numpy().astype(np.float64), 0.0, None)

    dur_edges = np.unique(np.quantile(dur, np.linspace(0.0, 1.0, num_dur_buckets + 1)[1:-1]))
    dur_bucket_ids = np.searchsorted(dur_edges, dur, side="right")
    n_actual_buckets = len(dur_edges) + 1

    grid = np.linspace(0.0, 1.0, 101)
    play_quantiles_per_bucket: list[list[float]] = []
    for b in range(n_actual_buckets):
        mask = dur_bucket_ids == b
        if np.any(mask):
            qs = np.quantile(play[mask], grid).tolist()
        else:
            qs = np.quantile(play, grid).tolist()
        play_quantiles_per_bucket.append(qs)

    return {
        "dur_edges": dur_edges.tolist(),
        "play_quantiles_per_bucket": play_quantiles_per_bucket,
    }


def apply_d2q_label(df: pl.DataFrame, d2q_mapper: dict[str, Any]) -> pl.DataFrame:
    """为任意数据集计算 `dur_bucket_d2q` 与去偏目标 `d2q_quantile ∈ [0, 1]`。"""
    dur = df.get_column("duration_ms").to_numpy().astype(np.float64)
    play = np.clip(df.get_column("play_time_ms").to_numpy().astype(np.float64), 0.0, None)

    dur_edges = np.array(d2q_mapper["dur_edges"], dtype=np.float64)
    bkt_ids = np.searchsorted(dur_edges, dur, side="right").astype(np.int32)
    q_table = [np.array(q, dtype=np.float64) for q in d2q_mapper["play_quantiles_per_bucket"]]

    d2q_q = np.zeros(len(df), dtype=np.float32)
    for b in range(len(q_table)):
        mask = bkt_ids == b
        if np.any(mask):
            # 在 101 个分位点中定位相对排名，映射到 [0, 1]
            ranks = np.searchsorted(q_table[b], play[mask], side="right")
            d2q_q[mask] = np.clip(ranks / 101.0, 0.0, 1.0).astype(np.float32)

    return df.with_columns(
        [
            pl.Series(name="dur_bucket_d2q", values=bkt_ids),
            pl.Series(name="d2q_quantile", values=d2q_q),
        ]
    )


def encode_action_token(df: pl.DataFrame) -> np.ndarray:
    """
    将多维历史交互反馈编码为离散 Action Token (类比 HSTU / Action-Aware Sequence):
      0 = <PAD>
      1 = 极短快滑 (play_time < 3s 且无正向互动，隐式负反馈)
      2 = 普通浏览 (看过但未达 long_view)
      3 = 有效长播 (long_view=1，无强互动)
      4 = 强正向互动 (like / follow / comment / forward 任一为 1)
      5 = 显式负反馈 (is_hate=1，最高优先级)
    """
    play_ms = df.get_column("play_time_ms").to_numpy()
    lv = df.get_column("long_view").to_numpy()
    strong_pos = (
        (df.get_column("is_like").to_numpy() > 0)
        | (df.get_column("is_follow").to_numpy() > 0)
        | (df.get_column("is_comment").to_numpy() > 0)
        | (df.get_column("is_forward").to_numpy() > 0)
    )
    hate = df.get_column("is_hate").to_numpy() > 0

    action = np.full(len(df), 2, dtype=np.int8)
    action[play_ms < 3000] = 1
    action[lv > 0] = 3
    action[strong_pos] = 4
    action[hate] = 5
    return action


def build_csr_sequence_store(
    splits: dict[str, pl.DataFrame],
    user_vocab_size: int,
    processed_dir: Path,
) -> dict[str, pl.DataFrame]:
    """
    【Infra 核心设计: CSR 压缩变长行为序列 + 严格零穿越游标 `seq_end_idx`】

    工作原理:
    1. 将 train + val + test_standard 的所有标准交互日志按 `(user_id, time_ms)` 排序，
       拼接成一维扁平的 NumPy 数组 (仅 ~200MB)，并记录每个 user_id 的起止偏移 `user_offsets`。
    2. 对 train / val / test_standard / test_random 中的每一条样本 (user_id, target_time_ms)，
       用 `np.searchsorted(user_times, target_time_ms, side='left')` 找到该用户所有
       **严格早于 `target_time_ms`** 的历史事件数，记为 `seq_end_idx`。
    3. 训练/推理时，Dataset 只需 O(1) 定位 `[start, start + seq_end_idx]` 并截取最近 L 条，
       既绝无未来穿越，又能随时把 seq_len 从 20 切到 500 而不重跑预处理！
    """
    # 仅使用标准推荐交互流构建用户真实历史轨迹 (不把随机干预测试集混入历史)
    hist_df = pl.concat(
        [
            splits["train"].select(
                ["user_id", "video_id", "author_id", "primary_tag", "duration_sec_bkt", "time_ms",
                 "play_time_ms", "long_view", "is_like", "is_follow", "is_comment", "is_forward", "is_hate"]
            ),
            splits["val"].select(
                ["user_id", "video_id", "author_id", "primary_tag", "duration_sec_bkt", "time_ms",
                 "play_time_ms", "long_view", "is_like", "is_follow", "is_comment", "is_forward", "is_hate"]
            ),
            splits["test_standard"].select(
                ["user_id", "video_id", "author_id", "primary_tag", "duration_sec_bkt", "time_ms",
                 "play_time_ms", "long_view", "is_like", "is_follow", "is_comment", "is_forward", "is_hate"]
            ),
        ],
        how="vertical",
    ).sort(["user_id", "time_ms"])

    seq_user = hist_df.get_column("user_id").to_numpy().astype(np.int32)
    seq_video = hist_df.get_column("video_id").to_numpy().astype(np.int32)
    seq_author = hist_df.get_column("author_id").to_numpy().astype(np.int32)
    seq_tag = hist_df.get_column("primary_tag").to_numpy().astype(np.int32)
    seq_dur_bkt = hist_df.get_column("duration_sec_bkt").to_numpy().astype(np.int16)
    seq_time_ms = hist_df.get_column("time_ms").to_numpy().astype(np.int64)
    seq_action = encode_action_token(hist_df)

    # 构建 CSR offsets: user_offsets[u] ~ user_offsets[u+1] 是用户 u 的全部按时间升序历史
    counts = np.bincount(seq_user, minlength=user_vocab_size)
    user_offsets = np.zeros(user_vocab_size + 1, dtype=np.int64)
    np.cumsum(counts, out=user_offsets[1:])

    seq_dir = processed_dir / "seq_store"
    seq_dir.mkdir(parents=True, exist_ok=True)
    np.save(seq_dir / "user_offsets.npy", user_offsets)
    np.save(seq_dir / "seq_video.npy", seq_video)
    np.save(seq_dir / "seq_author.npy", seq_author)
    np.save(seq_dir / "seq_tag.npy", seq_tag)
    np.save(seq_dir / "seq_dur_bkt.npy", seq_dur_bkt)
    np.save(seq_dir / "seq_time_ms.npy", seq_time_ms)
    np.save(seq_dir / "seq_action.npy", seq_action)

    # 为每个切分集计算每条样本的严格零穿越历史截止位置 `seq_end_idx`
    updated_splits: dict[str, pl.DataFrame] = {}
    for split_name, df in splits.items():
        u_arr = df.get_column("user_id").to_numpy().astype(np.int32)
        t_arr = df.get_column("time_ms").to_numpy().astype(np.int64)
        seq_end = np.zeros(len(df), dtype=np.int32)

        # 按 user_id 分组批量二分查找，1100万行仅需 ~1 秒
        order = np.argsort(u_arr, kind="mergesort")
        u_sorted = u_arr[order]
        t_sorted = t_arr[order]
        uniq_u, start_idx, cnts = np.unique(u_sorted, return_index=True, return_counts=True)

        for u, s, c in zip(uniq_u, start_idx, cnts):
            if u < 2 or u >= user_vocab_size:
                # <PAD>=0 或 <OOV>=1 用户无历史序列
                continue
            lo, hi = int(user_offsets[u]), int(user_offsets[u + 1])
            if lo == hi:
                continue
            user_times = seq_time_ms[lo:hi]
            # side='left' 严格保证返回的历史交互时间 < target_time_ms，绝无同毫秒或未来穿越！
            pos = np.searchsorted(user_times, t_sorted[s : s + c], side="left").astype(np.int32)
            seq_end[order[s : s + c]] = pos

        updated_splits[split_name] = df.with_columns(pl.Series(name="seq_end_idx", values=seq_end))
        avg_hist = float(np.mean(seq_end))
        logger.info(f"  -> {split_name}: rows={len(df):,}, 平均可用零穿越历史长度={avg_hist:.1f}")

    return updated_splits


def main() -> None:
    parser = argparse.ArgumentParser(description="零穿越切分 + 特征工程 + D2Q + CSR 序列构建")
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()

    cfg = load_config(args.config)
    parquet_dir = Path(cfg["paths"]["parquet_dir"])
    processed_dir = Path(cfg["paths"]["processed_dir"])
    split = cfg["split"]
    feat_cfg = cfg["features"]

    con = duckdb.connect(database=":memory:")
    con.execute("PRAGMA memory_limit='64GB';")

    with Timer("1. 构建静态宽表与严格 T-1 滞后统计特征 (DuckDB SQL)", logger):
        build_joined_base_tables(con, parquet_dir, split)

    std_pq = parquet_dir / "log_standard.parquet"
    rand_pq = parquet_dir / "log_random.parquet"

    with Timer("2. 按时间严格切分 Train / Val / Test_Standard / Test_Random", logger):
        splits: dict[str, pl.DataFrame] = {
            "train": extract_split_polars(con, std_pq, split["train_start_date"], split["train_end_date"], False),
            "val": extract_split_polars(con, std_pq, split["val_start_date"], split["val_end_date"], False),
            "test_standard": extract_split_polars(con, std_pq, split["test_start_date"], split["test_end_date"], False),
            # 随机曝光测试集使用截至 test_start_date 的最新历史统计快照，确保无未来穿越
            "test_random": extract_split_polars(con, rand_pq, split["test_start_date"], split["test_end_date"], True),
        }
        for name, df in splits.items():
            logger.info(f"  -> 切分集 {name}: {len(df):,} 行")
    con.close()

    with Timer("3. 仅在 Train 集拟合词表 / 连续特征分桶 / D2Q 去偏映射器", logger):
        vocabs = fit_sparse_vocabs(splits["train"], min_freq=int(feat_cfg["min_freq"]))
        dense_stats = fit_dense_transforms(splits["train"], num_buckets=int(feat_cfg["num_dense_buckets"]))
        d2q_mapper = fit_d2q_mapper(splits["train"], num_dur_buckets=int(feat_cfg["d2q_duration_buckets"]))

    with Timer("4. Transform 全部切分集 (编码稀疏ID + 标准化/分桶连续特征 + D2Q标签)", logger):
        for name in list(splits.keys()):
            df = splits[name]
            df = apply_sparse_vocabs(df, vocabs)
            df = apply_dense_transforms(df, dense_stats)
            df = apply_d2q_label(df, d2q_mapper)
            splits[name] = df

    user_vocab_size = len(vocabs["user_id"]) + 2
    with Timer("5. 构建 CSR Memmap 变长动作序列库 & 零穿越指针 `seq_end_idx`", logger):
        splits = build_csr_sequence_store(splits, user_vocab_size, processed_dir)

    with Timer("6. 落盘处理后的 Parquet 与元数据 meta.json", logger):
        for name, df in splits.items():
            out_file = processed_dir / f"{name}.parquet"
            df.write_parquet(out_file, compression="zstd")

        # 保存元数据 (各特征词表大小、列名清单、D2Q 映射器)，供模型与推理加载
        sparse_vocab_sizes = {col: len(vocabs[col]) + 2 for col in ALL_SPARSE_COLS}
        dense_bucket_sizes = {f"{col}_bkt": dense_stats[col]["num_buckets"] for col in DENSE_COLS}
        meta = {
            "dataset_name": cfg["dataset_name"],
            "sparse_cols": ALL_SPARSE_COLS,
            "dense_cols": DENSE_COLS,
            "dense_norm_cols": [f"{c}_norm" for c in DENSE_COLS],
            "dense_bkt_cols": [f"{c}_bkt" for c in DENSE_COLS],
            "sparse_vocab_sizes": sparse_vocab_sizes,
            "dense_bucket_sizes": dense_bucket_sizes,
            "action_vocab_size": 6,        # 0=PAD, 1~5 行为类型
            "time_delta_buckets": 16,      # 0=PAD, 1~15 相对时间差对数分桶
            "d2q_mapper": d2q_mapper,
            "split_sizes": {k: len(v) for k, v in splits.items()},
        }
        save_json(meta, processed_dir / "meta.json")
        logger.info(f"预处理全部完成！特征与序列目录: {processed_dir}")
        logger.info(
            f"核心词表规模: user={sparse_vocab_sizes['user_id']:,}, "
            f"video={sparse_vocab_sizes['video_id']:,}, "
            f"author={sparse_vocab_sizes['author_id']:,}"
        )


if __name__ == "__main__":
    main()
