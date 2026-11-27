#!/usr/bin/env python3
"""
Step 2: 基于 DuckDB 的高速业务深度 EDA，自动生成 Markdown 洞察报告。

面试 Sense 养成指南:
不要跳过 EDA 直接写模型！字节面试官经常随口问你:
  - "你这个数据集正负样本比例是多少？点赞、负反馈有多稀疏？"
  - "不同视频时长下，完播率和播放时长呈什么分布？你为什么做时长去偏？"
  - "新视频冷启动占比多少？有偏日志和随机曝光日志的分布差距有多大？"
  - "用户历史行为序列长度分布（P50/P90/P99）是多少？你凭什么选 L=500？"
运行完本脚本，把 reports/<dataset>/eda_report.md 里的关键数字记在心里，面试时底气十足。

用法:
    python scripts/02_eda.py --config configs/1k.yaml
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import duckdb

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.common import Timer, get_logger, load_config

logger = get_logger("02_eda")


def df_to_markdown(columns: list[str], rows: list[tuple]) -> str:
    """将 DuckDB 查询结果格式化为简洁的 GitHub Markdown 表格。"""
    header = "| " + " | ".join(columns) + " |"
    sep = "| " + " | ".join(["---"] * len(columns)) + " |"
    body_lines = []
    for r in rows:
        formatted = []
        for val in r:
            if isinstance(val, float):
                formatted.append(f"{val:.4f}")
            elif isinstance(val, int):
                formatted.append(f"{val:,}")
            else:
                formatted.append(str(val))
        body_lines.append("| " + " | ".join(formatted) + " |")
    return "\n".join([header, sep] + body_lines)


def run_query_md(con: duckdb.DuckDBPyConnection, sql: str) -> str:
    rel = con.execute(sql)
    cols = [d[0] for d in rel.description]
    rows = rel.fetchall()
    return df_to_markdown(cols, rows)


def main() -> None:
    parser = argparse.ArgumentParser(description="KuaiRand 业务深度 EDA")
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()

    cfg = load_config(args.config)
    parquet_dir = Path(cfg["paths"]["parquet_dir"])
    report_dir = Path(cfg["paths"]["report_dir"])
    split = cfg["split"]

    std_pq = (parquet_dir / "log_standard.parquet").as_posix()
    rand_pq = (parquet_dir / "log_random.parquet").as_posix()
    user_pq = (parquet_dir / "user_features.parquet").as_posix()
    video_pq = (parquet_dir / "video_features_basic.parquet").as_posix()

    con = duckdb.connect(database=":memory:")
    con.execute("PRAGMA memory_limit='64GB';")

    sections: list[str] = [f"# KuaiRand-{cfg['dataset_name'].upper()} 业务深度 EDA 报告\n"]

    with Timer("1. 基础规模与多目标正样本率对比 (Standard vs Random)", logger):
        sql_overview = f"""
        WITH combined AS (
            SELECT 'standard (is_rand=0)' AS log_type, * FROM read_parquet('{std_pq}')
            UNION ALL
            SELECT 'random (is_rand=1)' AS log_type, * FROM read_parquet('{rand_pq}')
        )
        SELECT
            log_type,
            COUNT(*) AS rows,
            COUNT(DISTINCT user_id) AS n_users,
            COUNT(DISTINCT video_id) AS n_videos,
            MIN(date) AS min_date,
            MAX(date) AS max_date,
            AVG(long_view) AS long_view_rate,
            AVG(is_click) AS click_rate,
            AVG(is_like) AS like_rate,
            AVG(is_follow) AS follow_rate,
            AVG(is_comment) AS comment_rate,
            AVG(is_forward) AS forward_rate,
            AVG(is_hate) AS hate_rate,
            AVG(play_time_ms) / 1000.0 AS avg_play_sec,
            AVG(duration_ms) / 1000.0 AS avg_dur_sec
        FROM combined
        GROUP BY log_type
        ORDER BY log_type DESC;
        """
        sections.append("## 1. 标准日志 vs 随机曝光日志总览（曝光偏差直观证据）\n")
        sections.append(
            "> **面试洞察**: 对比 `standard` 与 `random` 的 `long_view_rate` / `like_rate` / `avg_play_sec`，"
            "可以直观量化线上推荐系统带来的曝光选择偏差（Selection Bias）。\n"
        )
        sections.append(run_query_md(con, sql_overview) + "\n")

    with Timer("2. 短视频核心痛点: 时长偏差 (Duration Bias) 分析", logger):
        sql_duration = f"""
        SELECT
            CASE
                WHEN duration_ms <= 0 THEN '0. 异常(<=0s)'
                WHEN duration_ms <= 10000 THEN '1. 极短(0~10s)'
                WHEN duration_ms <= 20000 THEN '2. 短(10~20s)'
                WHEN duration_ms <= 40000 THEN '3. 中短(20~40s)'
                WHEN duration_ms <= 60000 THEN '4. 中长(40~60s)'
                WHEN duration_ms <= 120000 THEN '5. 长(60~120s)'
                ELSE '6. 超长(>120s)'
            END AS duration_bucket,
            COUNT(*) AS cnt,
            COUNT(*) * 1.0 / SUM(COUNT(*)) OVER () AS ratio,
            AVG(play_time_ms) / 1000.0 AS avg_play_sec,
            AVG(LEAST(play_time_ms * 1.0 / NULLIF(duration_ms, 0), 2.0)) AS avg_play_ratio,
            AVG(long_view) AS long_view_rate,
            AVG(is_like) AS like_rate,
            AVG(is_hate) AS hate_rate
        FROM read_parquet('{std_pq}')
        GROUP BY 1
        ORDER BY 1;
        """
        sections.append("## 2. 时长偏差分析（为什么不能直接回归 play_time 或完播率？）\n")
        sections.append(
            "> **面试洞察**: 观察 `avg_play_sec` 随视频时长单调暴涨，而 `avg_play_ratio` 随视频时长骤降。"
            "这就是短视频精排必须引入 **D2Q (同长度分位数去偏)** 的根本原因。\n"
        )
        sections.append(run_query_md(con, sql_duration) + "\n")

    with Timer("3. 场景 (tab) 分布与行为语义差异", logger):
        sql_tab = f"""
        SELECT
            tab,
            COUNT(*) AS cnt,
            COUNT(*) * 1.0 / SUM(COUNT(*)) OVER () AS traffic_share,
            AVG(is_click) AS click_rate,
            AVG(long_view) AS long_view_rate,
            AVG(is_like) AS like_rate,
            AVG(play_time_ms) / 1000.0 AS avg_play_sec
        FROM read_parquet('{std_pq}')
        GROUP BY tab
        ORDER BY cnt DESC
        LIMIT 10;
        """
        sections.append("## 3. Top-10 业务场景 (`tab`) 流量与行为差异\n")
        sections.append(
            "> **面试洞察**: 注意单列沉浸页和双列发现页在 `click_rate` 与 `long_view_rate` 上的巨大差异，"
            "说明 `tab` 是极强的场景上下文特征。\n"
        )
        sections.append(run_query_md(con, sql_tab) + "\n")

    with Timer("4. 用户历史行为序列长度分布 (指导 Day 2 Scaling 实验)", logger):
        sql_seq = f"""
        WITH user_cnt AS (
            SELECT user_id, COUNT(*) AS seq_len
            FROM read_parquet('{std_pq}')
            GROUP BY user_id
        )
        SELECT
            COUNT(*) AS n_users,
            MIN(seq_len) AS min_len,
            QUANTILE_CONT(seq_len, 0.25) AS p25_len,
            QUANTILE_CONT(seq_len, 0.50) AS p50_len,
            QUANTILE_CONT(seq_len, 0.75) AS p75_len,
            QUANTILE_CONT(seq_len, 0.90) AS p90_len,
            QUANTILE_CONT(seq_len, 0.99) AS p99_len,
            MAX(seq_len) AS max_len,
            AVG(seq_len) AS avg_len
        FROM user_cnt;
        """
        sections.append("## 4. 用户行为序列长度分位数（决定序列 Scaling 区间与 Padding 浪费程度）\n")
        sections.append(run_query_md(con, sql_seq) + "\n")

    with Timer("5. 时间切分后的冷启动率 (新视频占比) 分析", logger):
        sql_cold = f"""
        WITH train_vids AS (
            SELECT DISTINCT video_id
            FROM read_parquet('{std_pq}')
            WHERE date BETWEEN {split['train_start_date']} AND {split['train_end_date']}
        ),
        eval_sets AS (
            SELECT 'val (standard)' AS split_name, video_id
            FROM read_parquet('{std_pq}')
            WHERE date BETWEEN {split['val_start_date']} AND {split['val_end_date']}
            UNION ALL
            SELECT 'test_standard (biased)' AS split_name, video_id
            FROM read_parquet('{std_pq}')
            WHERE date BETWEEN {split['test_start_date']} AND {split['test_end_date']}
            UNION ALL
            SELECT 'test_random (unbiased)' AS split_name, video_id
            FROM read_parquet('{rand_pq}')
            WHERE date BETWEEN {split['test_start_date']} AND {split['test_end_date']}
        )
        SELECT
            e.split_name,
            COUNT(*) AS total_impressions,
            COUNT(DISTINCT e.video_id) AS unique_videos,
            AVG(CASE WHEN t.video_id IS NULL THEN 1.0 ELSE 0.0 END) AS cold_impression_ratio
        FROM eval_sets e
        LEFT JOIN train_vids t ON e.video_id = t.video_id
        GROUP BY e.split_name
        ORDER BY e.split_name;
        """
        sections.append("## 5. 时间切分样本量与新视频冷启动率\n")
        sections.append(
            "> **面试洞察**: `cold_impression_ratio` 代表测试集里完全没在训练集出现过的视频曝光占比。"
            "如果该比例较高，说明模型不能死记 `video_id`，必须依赖 `author_id`、`tag`、内容特征与序列泛化！\n"
        )
        sections.append(run_query_md(con, sql_cold) + "\n")

    with Timer("6. 辅助表覆盖率检查 (User / Video Side Features)", logger):
        sql_cov = f"""
        SELECT
            (SELECT COUNT(*) FROM read_parquet('{user_pq}')) AS user_table_rows,
            (SELECT COUNT(*) FROM read_parquet('{video_pq}')) AS video_table_rows,
            (SELECT AVG(CASE WHEN u.user_id IS NOT NULL THEN 1.0 ELSE 0.0 END)
             FROM read_parquet('{std_pq}') l LEFT JOIN read_parquet('{user_pq}') u ON l.user_id = u.user_id
            ) AS user_join_coverage,
            (SELECT AVG(CASE WHEN v.video_id IS NOT NULL THEN 1.0 ELSE 0.0 END)
             FROM read_parquet('{std_pq}') l LEFT JOIN read_parquet('{video_pq}') v ON l.video_id = v.video_id
            ) AS video_join_coverage;
        """
        sections.append("## 6. 特征表 Join 覆盖率校验\n")
        sections.append(run_query_md(con, sql_cov) + "\n")

    con.close()

    report_text = "\n".join(sections)
    report_path = report_dir / "eda_report.md"
    report_path.write_text(report_text, encoding="utf-8")
    logger.info(f"EDA 报告已生成: {report_path}")
    print("\n" + report_text)


if __name__ == "__main__":
    main()
