#!/usr/bin/env python3
"""
Step 6: 消融实验自动汇总脚本。
扫描 reports/<dataset>/*_metrics.json，自动生成面试与简历可用的 Markdown 消融总表。

用法:
    python scripts/06_summarize_experiments.py --config configs/1k.yaml
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.utils.common import load_config


def fmt(val: Any, digits: int = 5) -> str:
    if val is None or (isinstance(val, float) and val != val):
        return "-"
    if isinstance(val, float):
        return f"{val:.{digits}f}"
    return str(val)


def main() -> None:
    parser = argparse.ArgumentParser(description="汇总消融实验 JSON 报告为 Markdown 总表")
    parser.add_argument("--config", type=str, required=True)
    args = parser.parse_args()

    cfg = load_config(args.config)
    report_dir = Path(cfg["paths"]["report_dir"])
    json_files = sorted(report_dir.glob("*_metrics.json"))
    if not json_files:
        print(f"未在 {report_dir} 找到任何 *_metrics.json 文件。")
        return

    rows: list[dict[str, Any]] = []
    for jf in json_files:
        with jf.open("r", encoding="utf-8") as f:
            d = json.load(f)

        name = d.get("run_tag", d.get("model", jf.stem))
        ts = d.get("test_standard", {})
        tr = d.get("test_random", {})

        std_lv = ts.get("long_view", {})
        std_lk = ts.get("is_like", {})
        std_wt = ts.get("watch_time", {})
        std_long_wt = ts.get("slices", {}).get("by_duration", {}).get("long (>60s)", {})
        std_cold = ts.get("slices", {}).get("by_popularity", {}).get("cold (imp==0)", {})

        rnd_lv = tr.get("long_view", {})
        rnd_wt = tr.get("watch_time", {})
        rnd_cold = tr.get("slices", {}).get("by_popularity", {}).get("cold (imp==0)", {})

        rows.append(
            {
                "name": name,
                "std_lv_gauc": std_lv.get("gauc"),
                "std_lk_gauc": std_lk.get("gauc"),
                "std_wt_xauc": std_wt.get("user_xauc"),
                "std_long_xauc": std_long_wt.get("wt_xauc"),
                "std_cold_gauc": std_cold.get("lv_gauc"),
                "rnd_lv_gauc": rnd_lv.get("gauc"),
                "rnd_wt_xauc": rnd_wt.get("user_xauc"),
                "rnd_cold_gauc": rnd_cold.get("lv_gauc"),
                "rnd_pcoc": rnd_lv.get("pcoc"),
                "throughput": d.get("avg_train_throughput_samples_per_sec"),
                "vram_mb": d.get("peak_vram_mb"),
            }
        )

    # 按 Standard LV GAUC 降序排列 (None 排末尾)
    rows.sort(key=lambda r: r["std_lv_gauc"] if isinstance(r["std_lv_gauc"], (int, float)) else -1.0, reverse=True)

    header = [
        "实验 / 模型",
        "Std LV GAUC",
        "Std Like GAUC",
        "Std WT XAUC",
        "Std 长视频(>60s) XAUC",
        "Std Cold GAUC",
        "Rnd LV GAUC (无偏)",
        "Rnd WT XAUC (无偏)",
        "Rnd PCOC",
        "吞吐 (samp/s)",
        "显存 (MB)",
    ]
    lines = [
        f"# KuaiRand-{cfg['dataset_name'].upper()} 消融实验总表\n",
        "| " + " | ".join(header) + " |",
        "| " + " | ".join(["---"] * len(header)) + " |",
    ]
    for r in rows:
        vals = [
            f"`{r['name']}`",
            fmt(r["std_lv_gauc"], 5),
            fmt(r["std_lk_gauc"], 5),
            fmt(r["std_wt_xauc"], 5),
            fmt(r["std_long_xauc"], 5),
            fmt(r["std_cold_gauc"], 5),
            fmt(r["rnd_lv_gauc"], 5),
            fmt(r["rnd_wt_xauc"], 5),
            fmt(r["rnd_pcoc"], 3),
            f"{int(r['throughput']):,}" if isinstance(r["throughput"], (int, float)) else "-",
            fmt(r["vram_mb"], 1),
        ]
        lines.append("| " + " | ".join(vals) + " |")

    md = "\n".join(lines) + "\n"
    out_md = report_dir / "ablation_summary.md"
    out_md.write_text(md, encoding="utf-8")
    print(md)
    print(f"已保存消融实验汇总表至: {out_md}")


if __name__ == "__main__":
    main()
