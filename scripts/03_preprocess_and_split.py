#!/usr/bin/env python3
"""
Step 3 (Plan A 突破版): 零穿越特征工程 + Session 实时上下文 + User×Author/Tag 交叉统计
                      + D2Q 时长去偏 + CSR 动作序列 + SIM 跨万条历史倒排索引。

Plan A 破局四大升级 (针对 0.7447 瓶颈精准发力，100% 严格零穿越):
1. 【静态内容与时效特征补齐】
   - `video_age_days` (视频发布天数): 短视频强时效性信号；
   - `aspect_ratio` (画幅比 height/width): 区分竖屏(9:16)与横屏(16:9)，单列沉浸页完播差异极大；
   - 补全 `onehot_feat12~17` 全部 18 维用户画像。
2. 【User×Author & User×Tag 严格 T-1 交叉统计 (DuckDB SQL)】
   - 1K 测试集 77.1% 是冷启新视频，`video_id` 失效时，「用户是不是该作者铁粉」「用户对该 Tag 的历史完播率」
     是精排最强的泛化核武器！同样采用 `ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING` + 贝叶斯平滑。
3. 【Session 级实时上下文特征 (Prefix-Sum 向量化 O(1) 构造，全 4 个切分集零穿越对齐)】
   - 利用 CSR `seq_store` 的严格零穿越游标 `seq_end_idx` (保证 t_hist < t_target)，用前缀和 O(1) 计算:
     * `prev_time_gap_sec` (距上一条曝光秒数: 刚进 App vs 深度连刷)
     * `prev_1_play_ratio` / `prev_1_lv` (上一条播放比例与是否长播)
     * `prev_5_lv_rate` / `prev_20_lv_rate` / `prev_50_lv_rate` (即时兴致/准备退出信号)
     * `prev_5_play_ratio` (最近 5 条平均观看进度)
     * `prev_1_same_author` / `prev_1_same_tag` / `prev_1_same_tab` (连续同质疲劳度与场景切换)
4. 【SIM (Search-based Interest Model) 跨万条历史倒排索引 (`sim_store`)】
   - 按 `(user_id, primary_tag)` 建立紧凑 CSR 倒排索引 (仅 ~50MB)，训练/推理时可在 O(log H) 内从用户
     10,000+ 条跨月历史中精准检索最近 32 条同 Tag 行为，突破短期序列截断瓶颈！

用法:
    python scripts/03_preprocess_and_split.py --config configs/1k.yaml
"""
from __future__ import annotations

import argparse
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
# 特征清单定义 (Plan A 升级版)
# ------------------------------------------------------------------------------
SPARSE_USER_COLS = [
    "user_id",
    "user_active_degree",
    "is_lowactive_period",
    "is_live_streamer",
    "is_video_author",
    *[f"onehot_feat{i}" for i in range(18)],  # 补齐全部 18 维用户画像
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

# 连续特征 (既保留 log1p 标准化数值，也生成等频分桶离散 ID)
DENSE_COLS = [
    # 基础与内容属性
    "duration_sec",
    "video_age_days",
    "aspect_ratio",
    "follow_user_num",
    "fans_user_num",
    "friend_user_num",
    "register_days",
    # 严格 T-1 单实体历史统计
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
    # 【Plan A 新增】严格 T-1 User×Author & User×Tag 交叉统计 (冷启核武器)
    "ua_hist_imp",
    "ua_hist_lv_rate",
    "ua_hist_like_cnt",
    "ut_hist_imp",
    "ut_hist_lv_rate",
    "ut_7d_imp",
    "ut_7d_lv_rate",
    # 【Plan A 新增】严格零穿越 Session 实时上下文特征 (毫秒级 < target_time_ms)
    "prev_time_gap_sec",
    "prev_1_play_ratio",
    "prev_1_lv",
    "prev_5_lv_rate",
    "prev_20_lv_rate",
    "prev_50_lv_rate",
    "prev_5_play_ratio",
    "prev_1_same_author",
    "prev_1_same_tag",
    "prev_1_same_tab",
]


def build_joined_base_tables(
    con: duckdb.DuckDBPyConnection,
    parquet_dir: Path,
    split: dict[str, int],
) -> None:
    """在 DuckDB 内存中构建清洗后的静态表、单实体 T-1 统计表、以及 User×Author / User×Tag 交叉统计表。"""
    std_pq = (parquet_dir / "log_standard.parquet").as_posix()
    user_pq = (parquet_dir / "user_features.parquet").as_posix()
    video_pq = (parquet_dir / "video_features_basic.parquet").as_posix()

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

    # 1) 清洗后的视频静态属性视图 (新增 upload_dt 与 aspect_ratio)
    tag_expr = (
        "COALESCE(NULLIF(split_part(CAST(v.tag AS VARCHAR), ',', 1), ''), '-1') AS primary_tag"
        if "tag" in v_cols
        else "'-1' AS primary_tag"
    )
    aspect_expr = (
        "CASE WHEN TRY_CAST(v.server_width AS DOUBLE) > 0 AND TRY_CAST(v.server_height AS DOUBLE) > 0 "
        "THEN LEAST(GREATEST(TRY_CAST(v.server_height AS DOUBLE) / TRY_CAST(v.server_width AS DOUBLE), 0.2), 4.0) "
        "ELSE 1.0 END AS aspect_ratio"
        if ("server_width" in v_cols and "server_height" in v_cols)
        else "1.0 AS aspect_ratio"
    )
    upload_expr = (
        "TRY_CAST(v.upload_dt AS DATE) AS upload_date"
        if "upload_dt" in v_cols
        else "CAST(NULL AS DATE) AS upload_date"
    )
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE t_video_clean AS
        SELECT
            CAST(v.video_id AS INTEGER) AS video_id,
            {safe_v('author_id', '-1', 'INTEGER')},
            {safe_v('video_type', "'-1'", 'VARCHAR')},
            {safe_v('upload_type', "'-1'", 'VARCHAR')},
            {safe_v('music_id', '-1', 'BIGINT')},
            {safe_v('music_type', "'-1'", 'VARCHAR')},
            {tag_expr},
            {aspect_expr},
            {upload_expr}
        FROM read_parquet('{video_pq}') v
        QUALIFY ROW_NUMBER() OVER (PARTITION BY v.video_id) = 1;
    """)

    # 2) 清洗后的用户静态属性视图 (全部 18 维 onehot_feat0~17)
    onehot_exprs = [safe_u(f"onehot_feat{i}", "'-1'", "VARCHAR") for i in range(18)]
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE t_user_clean AS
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

    # 3) 预关联标准日志与视频 author_id / primary_tag，供后续 5 张滞后统计表共享
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE t_std_enriched AS
        SELECT
            l.user_id,
            l.video_id,
            l.date,
            l.long_view,
            l.is_like,
            LEAST(GREATEST(l.play_time_ms, 0) * 1.0 / GREATEST(l.duration_ms, 1000), 2.0) AS play_ratio,
            COALESCE(v.author_id, -1) AS author_id,
            COALESCE(v.primary_tag, '-1') AS primary_tag
        FROM read_parquet('{std_pq}') l
        LEFT JOIN t_video_clean v ON l.video_id = v.video_id;
    """)

    # 4) 视频维度 T-1 滞后统计
    con.execute("""
        CREATE OR REPLACE TEMP TABLE t_video_daily_stats AS
        WITH daily AS (
            SELECT video_id, date, COUNT(*) AS imp, SUM(long_view) AS lv_sum,
                   SUM(is_like) AS like_sum, SUM(play_ratio) AS ratio_sum
            FROM t_std_enriched
            GROUP BY video_id, date
        ),
        cum AS (
            SELECT video_id, date,
                   COALESCE(SUM(imp) OVER w_all, 0) AS hist_imp,
                   COALESCE(SUM(lv_sum) OVER w_all, 0) AS hist_lv,
                   COALESCE(SUM(like_sum) OVER w_all, 0) AS hist_like,
                   COALESCE(SUM(ratio_sum) OVER w_all, 0.0) AS hist_ratio,
                   COALESCE(SUM(imp) OVER w_7d, 0) AS imp_7d,
                   COALESCE(SUM(lv_sum) OVER w_7d, 0) AS lv_7d
            FROM daily
            WINDOW
                w_all AS (PARTITION BY video_id ORDER BY date ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING),
                w_7d  AS (PARTITION BY video_id ORDER BY date ROWS BETWEEN 7 PRECEDING AND 1 PRECEDING)
        )
        SELECT video_id, date,
               CAST(hist_imp AS FLOAT) AS vid_hist_imp,
               CAST((hist_lv + 3.0) / (hist_imp + 10.0) AS FLOAT) AS vid_hist_lv_rate,
               CAST((hist_like + 0.2) / (hist_imp + 10.0) AS FLOAT) AS vid_hist_like_rate,
               CAST((hist_ratio + 5.0) / (hist_imp + 10.0) AS FLOAT) AS vid_hist_avg_play_ratio,
               CAST(imp_7d AS FLOAT) AS vid_7d_imp,
               CAST((lv_7d + 3.0) / (imp_7d + 10.0) AS FLOAT) AS vid_7d_lv_rate
        FROM cum;
    """)

    # 5) 作者维度 T-1 滞后统计
    con.execute("""
        CREATE OR REPLACE TEMP TABLE t_author_daily_stats AS
        WITH daily AS (
            SELECT author_id, date, COUNT(*) AS imp, SUM(long_view) AS lv_sum
            FROM t_std_enriched
            GROUP BY author_id, date
        ),
        cum AS (
            SELECT author_id, date,
                   COALESCE(SUM(imp) OVER w_all, 0) AS hist_imp,
                   COALESCE(SUM(lv_sum) OVER w_all, 0) AS hist_lv
            FROM daily
            WINDOW w_all AS (PARTITION BY author_id ORDER BY date ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING)
        )
        SELECT author_id, date,
               CAST(hist_imp AS FLOAT) AS author_hist_imp,
               CAST((hist_lv + 3.0) / (hist_imp + 10.0) AS FLOAT) AS author_hist_lv_rate
        FROM cum;
    """)

    # 6) 用户维度 T-1 滞后统计
    con.execute("""
        CREATE OR REPLACE TEMP TABLE t_user_daily_stats AS
        WITH daily AS (
            SELECT user_id, date, COUNT(*) AS imp, SUM(long_view) AS lv_sum, SUM(is_like) AS like_sum
            FROM t_std_enriched
            GROUP BY user_id, date
        ),
        cum AS (
            SELECT user_id, date,
                   COALESCE(SUM(imp) OVER w_all, 0) AS hist_imp,
                   COALESCE(SUM(lv_sum) OVER w_all, 0) AS hist_lv,
                   COALESCE(SUM(like_sum) OVER w_all, 0) AS hist_like
            FROM daily
            WINDOW w_all AS (PARTITION BY user_id ORDER BY date ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING)
        )
        SELECT user_id, date,
               CAST(hist_imp AS FLOAT) AS user_hist_imp,
               CAST((hist_lv + 3.0) / (hist_imp + 10.0) AS FLOAT) AS user_hist_lv_rate,
               CAST((hist_like + 0.2) / (hist_imp + 10.0) AS FLOAT) AS user_hist_like_rate
        FROM cum;
    """)

    # 7) 【Plan A 核心新增】User × Author 严格 T-1 交叉统计 (识别用户的“铁粉作者”)
    con.execute("""
        CREATE OR REPLACE TEMP TABLE t_ua_daily_stats AS
        WITH daily AS (
            SELECT user_id, author_id, date, COUNT(*) AS imp, SUM(long_view) AS lv_sum, SUM(is_like) AS like_sum
            FROM t_std_enriched
            GROUP BY user_id, author_id, date
        ),
        cum AS (
            SELECT user_id, author_id, date,
                   COALESCE(SUM(imp) OVER w_all, 0) AS hist_imp,
                   COALESCE(SUM(lv_sum) OVER w_all, 0) AS hist_lv,
                   COALESCE(SUM(like_sum) OVER w_all, 0) AS hist_like
            FROM daily
            WINDOW w_all AS (PARTITION BY user_id, author_id ORDER BY date ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING)
        )
        SELECT user_id, author_id, date,
               CAST(hist_imp AS FLOAT) AS ua_hist_imp,
               CAST((hist_lv + 1.5) / (hist_imp + 5.0) AS FLOAT) AS ua_hist_lv_rate,
               CAST(hist_like AS FLOAT) AS ua_hist_like_cnt
        FROM cum;
    """)

    # 8) 【Plan A 核心新增】User × Tag 严格 T-1 交叉统计 (识别用户的类目偏好与近期兴趣转移)
    con.execute("""
        CREATE OR REPLACE TEMP TABLE t_ut_daily_stats AS
        WITH daily AS (
            SELECT user_id, primary_tag, date, COUNT(*) AS imp, SUM(long_view) AS lv_sum
            FROM t_std_enriched
            GROUP BY user_id, primary_tag, date
        ),
        cum AS (
            SELECT user_id, primary_tag, date,
                   COALESCE(SUM(imp) OVER w_all, 0) AS hist_imp,
                   COALESCE(SUM(lv_sum) OVER w_all, 0) AS hist_lv,
                   COALESCE(SUM(imp) OVER w_7d, 0) AS imp_7d,
                   COALESCE(SUM(lv_sum) OVER w_7d, 0) AS lv_7d
            FROM daily
            WINDOW
                w_all AS (PARTITION BY user_id, primary_tag ORDER BY date ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING),
                w_7d  AS (PARTITION BY user_id, primary_tag ORDER BY date ROWS BETWEEN 7 PRECEDING AND 1 PRECEDING)
        )
        SELECT user_id, primary_tag, date,
               CAST(hist_imp AS FLOAT) AS ut_hist_imp,
               CAST((hist_lv + 1.5) / (hist_imp + 5.0) AS FLOAT) AS ut_hist_lv_rate,
               CAST(imp_7d AS FLOAT) AS ut_7d_imp,
               CAST((lv_7d + 1.5) / (imp_7d + 5.0) AS FLOAT) AS ut_7d_lv_rate
        FROM cum;
    """)

    # 9) 为随机曝光测试集构造截至 test_start_date 之前的严格零穿越最新快照
    test_start = split["test_start_date"]
    val_start = split["val_start_date"]

    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE t_video_latest_before_test AS
        SELECT video_id,
               CAST(COUNT(*) AS FLOAT) AS vid_hist_imp,
               CAST((SUM(long_view) + 3.0) / (COUNT(*) + 10.0) AS FLOAT) AS vid_hist_lv_rate,
               CAST((SUM(is_like) + 0.2) / (COUNT(*) + 10.0) AS FLOAT) AS vid_hist_like_rate,
               CAST((SUM(play_ratio) + 5.0) / (COUNT(*) + 10.0) AS FLOAT) AS vid_hist_avg_play_ratio,
               CAST(SUM(CASE WHEN date >= {val_start} THEN 1 ELSE 0 END) AS FLOAT) AS vid_7d_imp,
               CAST((SUM(CASE WHEN date >= {val_start} THEN long_view ELSE 0 END) + 3.0)
                    / (SUM(CASE WHEN date >= {val_start} THEN 1 ELSE 0 END) + 10.0) AS FLOAT) AS vid_7d_lv_rate
        FROM t_std_enriched WHERE date < {test_start} GROUP BY video_id;
    """)
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE t_author_latest_before_test AS
        SELECT author_id,
               CAST(COUNT(*) AS FLOAT) AS author_hist_imp,
               CAST((SUM(long_view) + 3.0) / (COUNT(*) + 10.0) AS FLOAT) AS author_hist_lv_rate
        FROM t_std_enriched WHERE date < {test_start} GROUP BY author_id;
    """)
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE t_user_latest_before_test AS
        SELECT user_id,
               CAST(COUNT(*) AS FLOAT) AS user_hist_imp,
               CAST((SUM(long_view) + 3.0) / (COUNT(*) + 10.0) AS FLOAT) AS user_hist_lv_rate,
               CAST((SUM(is_like) + 0.2) / (COUNT(*) + 10.0) AS FLOAT) AS user_hist_like_rate
        FROM t_std_enriched WHERE date < {test_start} GROUP BY user_id;
    """)
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE t_ua_latest_before_test AS
        SELECT user_id, author_id,
               CAST(COUNT(*) AS FLOAT) AS ua_hist_imp,
               CAST((SUM(long_view) + 1.5) / (COUNT(*) + 5.0) AS FLOAT) AS ua_hist_lv_rate,
               CAST(SUM(is_like) AS FLOAT) AS ua_hist_like_cnt
        FROM t_std_enriched WHERE date < {test_start} GROUP BY user_id, author_id;
    """)
    con.execute(f"""
        CREATE OR REPLACE TEMP TABLE t_ut_latest_before_test AS
        SELECT user_id, primary_tag,
               CAST(COUNT(*) AS FLOAT) AS ut_hist_imp,
               CAST((SUM(long_view) + 1.5) / (COUNT(*) + 5.0) AS FLOAT) AS ut_hist_lv_rate,
               CAST(SUM(CASE WHEN date >= {val_start} THEN 1 ELSE 0 END) AS FLOAT) AS ut_7d_imp,
               CAST((SUM(CASE WHEN date >= {val_start} THEN long_view ELSE 0 END) + 1.5)
                    / (SUM(CASE WHEN date >= {val_start} THEN 1 ELSE 0 END) + 5.0) AS FLOAT) AS ut_7d_lv_rate
        FROM t_std_enriched WHERE date < {test_start} GROUP BY user_id, primary_tag;
    """)


def extract_split_polars(
    con: duckdb.DuckDBPyConnection,
    log_parquet: Path,
    start_date: int,
    end_date: int,
    use_snapshot_stats: bool = False,
) -> pl.DataFrame:
    """抽取指定时间段样本并关联全部静态特征、单实体 T-1 统计及 User×Author/Tag 交叉统计。"""
    if use_snapshot_stats:
        v_join = "LEFT JOIN t_video_latest_before_test vs ON l.video_id = vs.video_id"
        a_join = "LEFT JOIN t_author_latest_before_test as_t ON COALESCE(v.author_id, -1) = as_t.author_id"
        u_join = "LEFT JOIN t_user_latest_before_test us ON l.user_id = us.user_id"
        ua_join = "LEFT JOIN t_ua_latest_before_test ua ON l.user_id = ua.user_id AND COALESCE(v.author_id, -1) = ua.author_id"
        ut_join = "LEFT JOIN t_ut_latest_before_test ut ON l.user_id = ut.user_id AND COALESCE(v.primary_tag, '-1') = ut.primary_tag"
    else:
        v_join = "LEFT JOIN t_video_daily_stats vs ON l.video_id = vs.video_id AND l.date = vs.date"
        a_join = "LEFT JOIN t_author_daily_stats as_t ON COALESCE(v.author_id, -1) = as_t.author_id AND l.date = as_t.date"
        u_join = "LEFT JOIN t_user_daily_stats us ON l.user_id = us.user_id AND l.date = us.date"
        ua_join = "LEFT JOIN t_ua_daily_stats ua ON l.user_id = ua.user_id AND COALESCE(v.author_id, -1) = ua.author_id AND l.date = ua.date"
        ut_join = "LEFT JOIN t_ut_daily_stats ut ON l.user_id = ut.user_id AND COALESCE(v.primary_tag, '-1') = ut.primary_tag AND l.date = ut.date"

    onehot_select = ",\n        ".join(f"COALESCE(u.onehot_feat{i}, '-1') AS onehot_feat{i}" for i in range(18))

    sql = f"""
    SELECT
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

        -- 稀疏类别特征
        CAST(l.user_id AS VARCHAR) AS user_id,
        COALESCE(u.user_active_degree, '-1') AS user_active_degree,
        CAST(COALESCE(u.is_lowactive_period, 0) AS VARCHAR) AS is_lowactive_period,
        CAST(COALESCE(u.is_live_streamer, 0) AS VARCHAR) AS is_live_streamer,
        CAST(COALESCE(u.is_video_author, 0) AS VARCHAR) AS is_video_author,
        {onehot_select},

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

        -- 基础与内容连续特征
        CAST(GREATEST(l.duration_ms, 0) / 1000.0 AS FLOAT) AS duration_sec,
        CAST(
            CASE WHEN v.upload_date IS NOT NULL THEN
                LEAST(GREATEST(DATE_DIFF('day', v.upload_date, STRPTIME(CAST(l.date AS VARCHAR), '%Y%m%d')), 0), 1000)
            ELSE 30 END
        AS FLOAT) AS video_age_days,
        CAST(COALESCE(v.aspect_ratio, 1.0) AS FLOAT) AS aspect_ratio,
        CAST(GREATEST(COALESCE(u.follow_user_num, 0), 0) AS FLOAT) AS follow_user_num,
        CAST(GREATEST(COALESCE(u.fans_user_num, 0), 0) AS FLOAT) AS fans_user_num,
        CAST(GREATEST(COALESCE(u.friend_user_num, 0), 0) AS FLOAT) AS friend_user_num,
        CAST(GREATEST(COALESCE(u.register_days, 0), 0) AS FLOAT) AS register_days,

        -- 严格 T-1 单实体历史统计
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
        COALESCE(us.user_hist_like_rate, 0.02) AS user_hist_like_rate,

        -- 【Plan A 新增】严格 T-1 User×Author & User×Tag 交叉统计
        COALESCE(ua.ua_hist_imp, 0.0) AS ua_hist_imp,
        COALESCE(ua.ua_hist_lv_rate, 0.3) AS ua_hist_lv_rate,
        COALESCE(ua.ua_hist_like_cnt, 0.0) AS ua_hist_like_cnt,
        COALESCE(ut.ut_hist_imp, 0.0) AS ut_hist_imp,
        COALESCE(ut.ut_hist_lv_rate, 0.3) AS ut_hist_lv_rate,
        COALESCE(ut.ut_7d_imp, 0.0) AS ut_7d_imp,
        COALESCE(ut.ut_7d_lv_rate, 0.3) AS ut_7d_lv_rate
    FROM read_parquet('{log_parquet.as_posix()}') l
    LEFT JOIN t_user_clean u ON l.user_id = u.user_id
    LEFT JOIN t_video_clean v ON l.video_id = v.video_id
    {v_join}
    {a_join}
    {u_join}
    {ua_join}
    {ut_join}
    WHERE l.date BETWEEN {start_date} AND {end_date}
    ORDER BY l.date, l.time_ms
    """
    return con.sql(sql).pl()


def fit_sparse_vocabs(train_df: pl.DataFrame, min_freq: int) -> dict[str, dict[str, int]]:
    vocabs: dict[str, dict[str, int]] = {}
    no_prune_cols = {"user_id", "tab", "hour_bucket", "weekday"}
    for col in ALL_SPARSE_COLS:
        vc = train_df.get_column(col).value_counts()
        threshold = 1 if col in no_prune_cols else min_freq
        valid_vals = vc.filter(pl.col("count") >= threshold).get_column(col).to_list()
        valid_vals_sorted = sorted(str(v) for v in valid_vals if v is not None)
        vocabs[col] = {val: idx + 2 for idx, val in enumerate(valid_vals_sorted)}
    return vocabs


def apply_sparse_vocabs(df: pl.DataFrame, vocabs: dict[str, dict[str, int]]) -> pl.DataFrame:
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
    stats: dict[str, dict[str, Any]] = {}
    quantiles = np.linspace(0.0, 1.0, num_buckets + 1)[1:-1]
    for col in DENSE_COLS:
        arr = np.log1p(np.clip(train_df.get_column(col).to_numpy().astype(np.float64), 0.0, None))
        mean = float(np.mean(arr))
        std = float(np.std(arr))
        if std < 1e-6:
            std = 1.0
        edges = np.unique(np.quantile(arr, quantiles)).astype(np.float32).tolist()
        stats[col] = {"mean": mean, "std": std, "edges": edges, "num_buckets": len(edges) + 2}
    return stats


def apply_dense_transforms(df: pl.DataFrame, dense_stats: dict[str, dict[str, Any]]) -> pl.DataFrame:
    new_cols = []
    for col in DENSE_COLS:
        st = dense_stats[col]
        raw = df.get_column(col).to_numpy().astype(np.float32)
        log_val = np.log1p(np.clip(raw, 0.0, None))
        norm_val = ((log_val - st["mean"]) / st["std"]).astype(np.float32)
        bkt_val = (np.searchsorted(st["edges"], log_val, side="right") + 1).astype(np.int32)
        new_cols.append(pl.Series(name=f"{col}_norm", values=norm_val))
        new_cols.append(pl.Series(name=f"{col}_bkt", values=bkt_val))
    return df.with_columns(new_cols)


def fit_d2q_mapper(train_df: pl.DataFrame, num_dur_buckets: int) -> dict[str, Any]:
    dur = train_df.get_column("duration_ms").to_numpy().astype(np.float64)
    play = np.clip(train_df.get_column("play_time_ms").to_numpy().astype(np.float64), 0.0, None)
    # 仅在有效视频 (duration_ms > 0) 上拟合时长桶，避免 8% 图文卡片扭曲分桶边界
    valid = dur > 0
    dur_fit = dur[valid] if np.any(valid) else dur
    play_fit = play[valid] if np.any(valid) else play

    dur_edges = np.unique(np.quantile(dur_fit, np.linspace(0.0, 1.0, num_dur_buckets + 1)[1:-1]))
    dur_bucket_ids = np.searchsorted(dur_edges, dur_fit, side="right")
    n_actual_buckets = len(dur_edges) + 1

    grid = np.linspace(0.0, 1.0, 101)
    play_quantiles_per_bucket: list[list[float]] = []
    for b in range(n_actual_buckets):
        mask = dur_bucket_ids == b
        qs = np.quantile(play_fit[mask], grid).tolist() if np.any(mask) else np.quantile(play_fit, grid).tolist()
        play_quantiles_per_bucket.append(qs)

    return {
        "dur_edges": dur_edges.tolist(),
        "play_quantiles_per_bucket": play_quantiles_per_bucket,
    }


def apply_d2q_label(df: pl.DataFrame, d2q_mapper: dict[str, Any]) -> pl.DataFrame:
    dur = df.get_column("duration_ms").to_numpy().astype(np.float64)
    play = np.clip(df.get_column("play_time_ms").to_numpy().astype(np.float64), 0.0, None)

    dur_edges = np.array(d2q_mapper["dur_edges"], dtype=np.float64)
    bkt_ids = np.searchsorted(dur_edges, dur, side="right").astype(np.int32)
    q_table = [np.array(q, dtype=np.float64) for q in d2q_mapper["play_quantiles_per_bucket"]]

    d2q_q = np.zeros(len(df), dtype=np.float32)
    for b in range(len(q_table)):
        mask = bkt_ids == b
        if np.any(mask):
            ranks = np.searchsorted(q_table[b], play[mask], side="right")
            d2q_q[mask] = np.clip(ranks / 101.0, 0.0, 1.0).astype(np.float32)

    return df.with_columns(
        [
            pl.Series(name="dur_bucket_d2q", values=bkt_ids),
            pl.Series(name="d2q_quantile", values=d2q_q),
        ]
    )


def encode_action_token(df: pl.DataFrame) -> np.ndarray:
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


def encode_play_ratio_bucket(play_ratio: np.ndarray) -> np.ndarray:
    """将历史视频的观看进度 play_ratio ∈ [0, 2] 离散化为 1~10 桶 (0 保留给 PAD)。"""
    edges = np.array([0.05, 0.15, 0.3, 0.5, 0.7, 0.85, 1.0, 1.2, 1.5], dtype=np.float32)
    return (np.searchsorted(edges, play_ratio, side="right") + 1).astype(np.int8)


def build_csr_and_session_and_sim(
    splits: dict[str, pl.DataFrame],
    user_vocab_size: int,
    tag_vocab_size: int,
    processed_dir: Path,
) -> dict[str, pl.DataFrame]:
    """
    【Plan A Infra 核心引擎】一次遍历同时完成 3 件大事 (100% 严格零穿越):
    1. 构建 CSR Memmap 动作序列库 (`seq_store`，新增 `seq_play_ratio_bkt` 细粒度进度)；
    2. 利用前缀和 + 零穿越游标 `seq_end_idx`，O(1) 为全部 4 个切分集 (含 test_random!)
       构造 10 个 Session 级实时上下文特征；
    3. 按 `(user_id, primary_tag)` 构建紧凑 SIM 倒排索引 (`sim_store`)，支持在 O(log H) 内
       从用户 10,000+ 条跨月历史中精准检索最近 32 条同 Tag 历史交互！
    """
    hist_cols = [
        "user_id", "video_id", "author_id", "primary_tag", "tab",
        "duration_ms", "time_ms", "play_time_ms", "play_ratio",
        "long_view", "is_like", "is_follow", "is_comment", "is_forward", "is_hate",
    ]
    hist_df = pl.concat(
        [splits["train"].select(hist_cols), splits["val"].select(hist_cols), splits["test_standard"].select(hist_cols)],
        how="vertical",
    ).sort(["user_id", "time_ms"])

    seq_user = hist_df.get_column("user_id").to_numpy().astype(np.int32)
    seq_video = hist_df.get_column("video_id").to_numpy().astype(np.int32)
    seq_author = hist_df.get_column("author_id").to_numpy().astype(np.int32)
    seq_tag = hist_df.get_column("primary_tag").to_numpy().astype(np.int32)
    seq_tab = hist_df.get_column("tab").to_numpy().astype(np.int32)
    seq_time_ms = hist_df.get_column("time_ms").to_numpy().astype(np.int64)
    seq_lv = hist_df.get_column("long_view").to_numpy().astype(np.float32)
    seq_pr = hist_df.get_column("play_ratio").to_numpy().astype(np.float32)
    seq_action = encode_action_token(hist_df)
    seq_pr_bkt = encode_play_ratio_bucket(seq_pr)
    # 用简单对数时长桶存序列时长 (1~15, 0 为 PAD)
    dur_sec = np.clip(hist_df.get_column("duration_ms").to_numpy().astype(np.float32) / 1000.0, 0.0, None)
    seq_dur_bkt = np.clip(np.floor(np.log2(dur_sec + 1.0)).astype(np.int16) + 1, 1, 15)

    # 1) 用户级 CSR offsets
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
    np.save(seq_dir / "seq_play_ratio_bkt.npy", seq_pr_bkt)

    # 2) 构建前缀和数组用于 O(1) 实时窗口均值计算
    prefix_lv = np.zeros(len(seq_lv) + 1, dtype=np.float64)
    np.cumsum(seq_lv, out=prefix_lv[1:])
    prefix_pr = np.zeros(len(seq_pr) + 1, dtype=np.float64)
    np.cumsum(seq_pr, out=prefix_pr[1:])

    # 3) 构建 (user_id, primary_tag) SIM 倒排索引 (按时间升序存全局 seq_store 下标)
    # 合并键 key = user_id * tag_vocab_size + primary_tag (1K 下仅 ~1000 * 60 = 60,000 个槽位!)
    total_ut_buckets = user_vocab_size * tag_vocab_size
    ut_keys = seq_user.astype(np.int64) * tag_vocab_size + seq_tag.astype(np.int64)
    # 因为 seq_store 本身按 (user_id, time_ms) 有序，稳定排序 mergesort 按 ut_keys 分组后，桶内天然按 time_ms 升序！
    sim_order = np.argsort(ut_keys, kind="mergesort").astype(np.int32)
    ut_counts = np.bincount(ut_keys, minlength=total_ut_buckets)
    sim_offsets = np.zeros(total_ut_buckets + 1, dtype=np.int64)
    np.cumsum(ut_counts, out=sim_offsets[1:])
    sim_times = seq_time_ms[sim_order]

    sim_dir = processed_dir / "sim_store"
    sim_dir.mkdir(parents=True, exist_ok=True)
    np.save(sim_dir / "sim_offsets.npy", sim_offsets)
    np.save(sim_dir / "sim_indices.npy", sim_order)
    np.save(sim_dir / "sim_times.npy", sim_times)
    logger.info(
        f"  -> SIM (user, tag) 倒排索引构建完成: buckets={total_ut_buckets:,}, entries={len(sim_order):,}"
    )

    # 4) 为每个切分集计算 `seq_end_idx` + `sim_end_idx` + 10 个零穿越 Session 实时特征
    updated_splits: dict[str, pl.DataFrame] = {}
    for split_name, df in splits.items():
        n = len(df)
        u_arr = df.get_column("user_id").to_numpy().astype(np.int32)
        t_arr = df.get_column("time_ms").to_numpy().astype(np.int64)
        auth_arr = df.get_column("author_id").to_numpy().astype(np.int32)
        tag_arr = df.get_column("primary_tag").to_numpy().astype(np.int32)
        tab_arr = df.get_column("tab").to_numpy().astype(np.int32)

        seq_end = np.zeros(n, dtype=np.int32)
        sim_end = np.zeros(n, dtype=np.int32)

        # (a) 批量计算用户级零穿越游标 seq_end_idx
        order = np.argsort(u_arr, kind="mergesort")
        u_sorted = u_arr[order]
        t_sorted = t_arr[order]
        uniq_u, start_idx, cnts = np.unique(u_sorted, return_index=True, return_counts=True)
        for u, s, c in zip(uniq_u, start_idx, cnts):
            if u < 2 or u >= user_vocab_size:
                continue
            lo, hi = int(user_offsets[u]), int(user_offsets[u + 1])
            if lo == hi:
                continue
            pos = np.searchsorted(seq_time_ms[lo:hi], t_sorted[s : s + c], side="left").astype(np.int32)
            seq_end[order[s : s + c]] = pos

        # (b) 批量计算 SIM (user, tag) 零穿越游标 sim_end_idx
        ut_q = u_arr.astype(np.int64) * tag_vocab_size + tag_arr.astype(np.int64)
        ut_order = np.argsort(ut_q, kind="mergesort")
        ut_sorted = ut_q[ut_order]
        t_ut_sorted = t_arr[ut_order]
        uniq_ut, s_ut, c_ut = np.unique(ut_sorted, return_index=True, return_counts=True)
        for key, s, c in zip(uniq_ut, s_ut, c_ut):
            lo, hi = int(sim_offsets[key]), int(sim_offsets[key + 1])
            if lo == hi:
                continue
            pos = np.searchsorted(sim_times[lo:hi], t_ut_sorted[s : s + c], side="left").astype(np.int32)
            sim_end[ut_order[s : s + c]] = pos

        # (c) O(1) 向量化计算 10 个零穿越 Session 实时上下文特征
        base = user_offsets[np.clip(u_arr, 0, user_vocab_size - 1)]
        abs_end = base + seq_end.astype(np.int64)
        has_hist = (u_arr >= 2) & (seq_end > 0)
        last_idx = np.where(has_hist, abs_end - 1, 0)

        prev_gap = np.where(
            has_hist,
            np.clip((t_arr - seq_time_ms[last_idx]) / 1000.0, 0.0, 86400.0),
            3600.0,
        ).astype(np.float32)
        prev_1_lv = np.where(has_hist, seq_lv[last_idx], 0.3).astype(np.float32)
        prev_1_pr = np.where(has_hist, seq_pr[last_idx], 0.5).astype(np.float32)
        prev_1_same_auth = np.where(has_hist & (seq_author[last_idx] == auth_arr), 1.0, 0.0).astype(np.float32)
        prev_1_same_tag = np.where(has_hist & (seq_tag[last_idx] == tag_arr), 1.0, 0.0).astype(np.float32)
        prev_1_same_tab = np.where(has_hist & (seq_tab[last_idx] == tab_arr), 1.0, 0.0).astype(np.float32)

        def window_mean(prefix_arr: np.ndarray, w: int, default_val: float) -> np.ndarray:
            win_start = np.maximum(base, abs_end - w)
            win_cnt = np.maximum(abs_end - win_start, 0)
            s_val = prefix_arr[abs_end] - prefix_arr[win_start]
            return np.where(has_hist & (win_cnt > 0), s_val / np.maximum(win_cnt, 1), default_val).astype(np.float32)

        prev_5_lv = window_mean(prefix_lv, 5, 0.3)
        prev_20_lv = window_mean(prefix_lv, 20, 0.3)
        prev_50_lv = window_mean(prefix_lv, 50, 0.3)
        prev_5_pr = window_mean(prefix_pr, 5, 0.5)

        updated_splits[split_name] = df.with_columns(
            [
                pl.Series(name="seq_end_idx", values=seq_end),
                pl.Series(name="sim_end_idx", values=sim_end),
                pl.Series(name="prev_time_gap_sec", values=prev_gap),
                pl.Series(name="prev_1_play_ratio", values=prev_1_pr),
                pl.Series(name="prev_1_lv", values=prev_1_lv),
                pl.Series(name="prev_5_lv_rate", values=prev_5_lv),
                pl.Series(name="prev_20_lv_rate", values=prev_20_lv),
                pl.Series(name="prev_50_lv_rate", values=prev_50_lv),
                pl.Series(name="prev_5_play_ratio", values=prev_5_pr),
                pl.Series(name="prev_1_same_author", values=prev_1_same_auth),
                pl.Series(name="prev_1_same_tag", values=prev_1_same_tag),
                pl.Series(name="prev_1_same_tab", values=prev_1_same_tab),
            ]
        )
        logger.info(
            f"  -> {split_name:13s}: rows={n:,} | avg_seq={float(np.mean(seq_end)):.1f} | "
            f"avg_sim_same_tag={float(np.mean(sim_end)):.1f}"
        )

    return updated_splits


def main() -> None:
    parser = argparse.ArgumentParser(description="Plan A 升级版零穿越特征工程 + Session + SIM 索引构建")
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()

    cfg = load_config(args.config)
    parquet_dir = Path(cfg["paths"]["parquet_dir"])
    processed_dir = Path(cfg["paths"]["processed_dir"])
    split = cfg["split"]
    feat_cfg = cfg["features"]

    con = duckdb.connect(database=":memory:")
    con.execute("PRAGMA memory_limit='64GB';")

    with Timer("1. 构建静态宽表、T-1 滞后统计及 User×Author/Tag 交叉统计 (DuckDB SQL)", logger):
        build_joined_base_tables(con, parquet_dir, split)

    std_pq = parquet_dir / "log_standard.parquet"
    rand_pq = parquet_dir / "log_random.parquet"

    with Timer("2. 按时间严格切分 Train / Val / Test_Standard / Test_Random", logger):
        splits: dict[str, pl.DataFrame] = {
            "train": extract_split_polars(con, std_pq, split["train_start_date"], split["train_end_date"], False),
            "val": extract_split_polars(con, std_pq, split["val_start_date"], split["val_end_date"], False),
            "test_standard": extract_split_polars(con, std_pq, split["test_start_date"], split["test_end_date"], False),
            "test_random": extract_split_polars(con, rand_pq, split["test_start_date"], split["test_end_date"], True),
        }
        for name, df in splits.items():
            logger.info(f"  -> 切分集 {name}: {len(df):,} 行")
    con.close()

    with Timer("3. 仅在 Train 集拟合稀疏词表与 D2Q 去偏映射器", logger):
        vocabs = fit_sparse_vocabs(splits["train"], min_freq=int(feat_cfg["min_freq"]))
        d2q_mapper = fit_d2q_mapper(splits["train"], num_dur_buckets=int(feat_cfg["d2q_duration_buckets"]))

    with Timer("4. 编码稀疏 ID + D2Q 标签", logger):
        for name in list(splits.keys()):
            df = apply_sparse_vocabs(splits[name], vocabs)
            df = apply_d2q_label(df, d2q_mapper)
            splits[name] = df

    user_vocab_size = len(vocabs["user_id"]) + 2
    tag_vocab_size = len(vocabs["primary_tag"]) + 2

    with Timer("5. 构建 CSR 序列库 + SIM 跨万条倒排索引 + 10 维零穿越 Session 实时特征", logger):
        splits = build_csr_and_session_and_sim(splits, user_vocab_size, tag_vocab_size, processed_dir)

    with Timer("6. 仅在 Train 集拟合全部 35 维连续特征标准化与等频分桶，并 Transform 全集", logger):
        dense_stats = fit_dense_transforms(splits["train"], num_buckets=int(feat_cfg["num_dense_buckets"]))
        for name in list(splits.keys()):
            splits[name] = apply_dense_transforms(splits[name], dense_stats)

    with Timer("7. 落盘处理后的 Parquet 与元数据 meta.json", logger):
        for name, df in splits.items():
            df.write_parquet(processed_dir / f"{name}.parquet", compression="zstd")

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
            "action_vocab_size": 6,
            "play_ratio_buckets": 11,      # 0=PAD, 1~10 观看进度分桶
            "seq_dur_buckets": 16,         # 0=PAD, 1~15 序列对数时长桶
            "time_delta_buckets": 16,      # 0=PAD, 1~15 相对时间差对数分桶
            "tag_vocab_size": tag_vocab_size,
            "d2q_mapper": d2q_mapper,
            "split_sizes": {k: len(v) for k, v in splits.items()},
        }
        save_json(meta, processed_dir / "meta.json")
        logger.info(f"Plan A 预处理全部完成！特征维度: sparse={len(ALL_SPARSE_COLS)}, dense={len(DENSE_COLS)}")


if __name__ == "__main__":
    main()
