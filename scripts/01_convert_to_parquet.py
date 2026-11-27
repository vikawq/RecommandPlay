#!/usr/bin/env python3
"""
Step 1: 使用 DuckDB 将 KuaiRand 原始 CSV 极速转换为压缩 Parquet。

为什么先转 Parquet (Infra 视角)?
1. CSV 逐行解析是纯 CPU 瓶颈，1K 版本原始 CSV ~4GB+，Pandas 每次读取需数分钟；
2. DuckDB 多线程原生读取 CSV 并写 ZSTD 压缩 Parquet，体积缩小 4x~6x，后续任意列裁剪
   (Column Pruning) 与谓词下推 (Predicate Pushdown) 查询都在秒级完成；
3. 在这里统一做数据类型规整 (int32/int8/float32)，避免后续特征工程爆内存。

用法:
    python scripts/01_convert_to_parquet.py --config configs/1k.yaml
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import duckdb

# 确保可以直接从项目根目录导入 src
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.common import Timer, get_logger, load_config

logger = get_logger("01_convert")


def find_csv(raw_dir: Path, pattern: str) -> list[Path]:
    """
    兼容 KuaiRand 不同解压层级:
    支持 raw_dir/data/*.csv 或 raw_dir/*.csv 两种目录放置方式。
    """
    candidates = sorted(raw_dir.glob(f"data/{pattern}"))
    if not candidates:
        candidates = sorted(raw_dir.glob(pattern))
    return candidates


def convert_logs(con: duckdb.DuckDBPyConnection, csv_files: list[Path], out_path: Path, is_rand_default: int) -> int:
    """
    合并同类日志 CSV (如 4_08~4_21 和 4_22~5_08 两段标准日志) 并转为紧凑 Parquet。
    使用统一列类型避免不同日期分片间 schema 推断不一致。
    """
    file_list_sql = ", ".join(f"'{p.as_posix()}'" for p in csv_files)

    # 先探测可用列，兼容不同版本 KuaiRand 可能存在的细微列名差异
    sample_cols = [
        row[0]
        for row in con.execute(
            f"DESCRIBE SELECT * FROM read_csv_auto('{csv_files[0].as_posix()}', sample_size=1000)"
        ).fetchall()
    ]
    col_set = set(sample_cols)

    def col_or_default(col: str, cast_type: str, default_val: str = "0") -> str:
        if col in col_set:
            return f"COALESCE(TRY_CAST({col} AS {cast_type}), {default_val}) AS {col}"
        return f"CAST({default_val} AS {cast_type}) AS {col}"

    select_exprs = [
        col_or_default("user_id", "INTEGER", "-1"),
        col_or_default("video_id", "INTEGER", "-1"),
        col_or_default("date", "INTEGER", "0"),
        col_or_default("hourmin", "SMALLINT", "0"),
        col_or_default("time_ms", "BIGINT", "0"),
        col_or_default("is_click", "TINYINT", "0"),
        col_or_default("is_like", "TINYINT", "0"),
        col_or_default("is_follow", "TINYINT", "0"),
        col_or_default("is_comment", "TINYINT", "0"),
        col_or_default("is_forward", "TINYINT", "0"),
        col_or_default("is_hate", "TINYINT", "0"),
        col_or_default("long_view", "TINYINT", "0"),
        col_or_default("play_time_ms", "INTEGER", "0"),
        col_or_default("duration_ms", "INTEGER", "0"),
        col_or_default("profile_stay_time", "INTEGER", "0"),
        col_or_default("comment_stay_time", "INTEGER", "0"),
        col_or_default("is_profile_enter", "TINYINT", "0"),
        col_or_default("is_rand", "TINYINT", str(is_rand_default)),
        col_or_default("tab", "SMALLINT", "-1"),
    ]

    query = f"""
    COPY (
        SELECT
            {", ".join(select_exprs)}
        FROM read_csv_auto([{file_list_sql}], union_by_name=true)
        ORDER BY user_id, time_ms
    ) TO '{out_path.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD, ROW_GROUP_SIZE 500000);
    """
    con.execute(query)
    row_count = con.execute(f"SELECT COUNT(*) FROM read_parquet('{out_path.as_posix()}')").fetchone()[0]
    return int(row_count)


def convert_side_table(con: duckdb.DuckDBPyConnection, csv_path: Path, out_path: Path) -> int:
    """将用户画像或视频基础特征表直接转为 ZSTD 压缩 Parquet。"""
    query = f"""
    COPY (
        SELECT * FROM read_csv_auto('{csv_path.as_posix()}', ignore_errors=true)
    ) TO '{out_path.as_posix()}' (FORMAT PARQUET, COMPRESSION ZSTD);
    """
    con.execute(query)
    row_count = con.execute(f"SELECT COUNT(*) FROM read_parquet('{out_path.as_posix()}')").fetchone()[0]
    return int(row_count)


def main() -> None:
    parser = argparse.ArgumentParser(description="DuckDB CSV -> Parquet 极速转换脚本")
    parser.add_argument("--config", type=str, required=True, help="配置文件路径，如 configs/1k.yaml")
    args = parser.parse_args()

    cfg = load_config(args.config)
    raw_dir = Path(cfg["paths"]["raw_dir"])
    parquet_dir = Path(cfg["paths"]["parquet_dir"])

    if not raw_dir.exists():
        raise FileNotFoundError(
            f"未找到原始数据目录: {raw_dir}\n"
            f"请先从 https://kuairand.com/ 下载并解压 KuaiRand-{cfg['dataset_name'].upper()} 到该目录。"
        )

    # DuckDB 自动利用全部 CPU 核，128G 内存可放宽 memory_limit
    con = duckdb.connect(database=":memory:")
    con.execute("PRAGMA memory_limit='64GB';")

    # 1. 转换标准推荐曝光日志 (is_rand=0): 通常分为 4_08_to_4_21 和 4_22_to_5_08 两个 CSV
    std_csvs = find_csv(raw_dir, "log_standard_*.csv")
    if not std_csvs:
        raise FileNotFoundError(f"在 {raw_dir} 下未找到 log_standard_*.csv")
    with Timer(f"合并转换 {len(std_csvs)} 个标准曝光日志 CSV -> log_standard.parquet", logger):
        n_std = convert_logs(con, std_csvs, parquet_dir / "log_standard.parquet", is_rand_default=0)
    logger.info(f"  -> log_standard.parquet 行数: {n_std:,}")

    # 2. 转换随机曝光干预日志 (is_rand=1): 用于无偏评估 (Offline A/B 试金石)
    rand_csvs = find_csv(raw_dir, "log_random_*.csv")
    if not rand_csvs:
        raise FileNotFoundError(f"在 {raw_dir} 下未找到 log_random_*.csv")
    with Timer(f"转换 {len(rand_csvs)} 个随机曝光日志 CSV -> log_random.parquet", logger):
        n_rand = convert_logs(con, rand_csvs, parquet_dir / "log_random.parquet", is_rand_default=1)
    logger.info(f"  -> log_random.parquet 行数: {n_rand:,}")

    # 3. 转换用户特征表
    user_csvs = find_csv(raw_dir, "user_features_*.csv")
    if not user_csvs:
        raise FileNotFoundError(f"在 {raw_dir} 下未找到 user_features_*.csv")
    with Timer("转换 user_features -> user_features.parquet", logger):
        n_user = convert_side_table(con, user_csvs[0], parquet_dir / "user_features.parquet")
    logger.info(f"  -> user_features.parquet 行数: {n_user:,}")

    # 4. 转换视频基础特征表
    # 【防穿越提示】注意 KuaiRand 还自带 video_features_statistic_*.csv，
    # 但官方统计表聚合了跨期统计量，直接 join 存在未来信息穿越风险！
    # 因此我们这里只取纯静态基础属性 video_features_basic，动态历史统计量在 03 脚本里严格按日滞后自算。
    video_csvs = find_csv(raw_dir, "video_features_basic_*.csv")
    if not video_csvs:
        raise FileNotFoundError(f"在 {raw_dir} 下未找到 video_features_basic_*.csv")
    with Timer("转换 video_features_basic -> video_features_basic.parquet", logger):
        n_video = convert_side_table(con, video_csvs[0], parquet_dir / "video_features_basic.parquet")
    logger.info(f"  -> video_features_basic.parquet 行数: {n_video:,}")

    con.close()
    logger.info(f"全部 Parquet 转换完成，输出目录: {parquet_dir}")


if __name__ == "__main__":
    main()
