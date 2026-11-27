"""
通用工具模块: 配置加载、随机种子固定、日志与硬件信息打印。
"""
from __future__ import annotations

import json
import logging
import os
import random
import time
from pathlib import Path
from typing import Any

import numpy as np
import yaml


def load_config(config_path: str | Path) -> dict[str, Any]:
    """加载 YAML 配置文件，并自动确保关键输出目录存在。"""
    config_path = Path(config_path)
    if not config_path.exists():
        raise FileNotFoundError(f"配置文件不存在: {config_path}")
    with config_path.open("r", encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    # 自动创建输出目录 (raw_dir 除外，需用户下载数据)
    for key in ("parquet_dir", "processed_dir", "report_dir", "checkpoint_dir"):
        if key in cfg.get("paths", {}):
            Path(cfg["paths"][key]).mkdir(parents=True, exist_ok=True)
    return cfg


def seed_everything(seed: int = 42) -> None:
    """固定 Python / NumPy / PyTorch 随机种子，保证消融实验可复现。"""
    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass


def get_logger(name: str = "kuairand") -> logging.Logger:
    """创建统一格式的控制台日志器。"""
    logger = logging.getLogger(name)
    if not logger.handlers:
        logger.setLevel(logging.INFO)
        handler = logging.StreamHandler()
        formatter = logging.Formatter(
            "[%(asctime)s][%(levelname)s][%(name)s] %(message)s",
            datefmt="%H:%M:%S",
        )
        handler.setFormatter(formatter)
        logger.addHandler(handler)
    return logger


def save_json(data: dict[str, Any], path: str | Path) -> None:
    """将指标或元信息保存为格式化 JSON。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


class Timer:
    """轻量级计时上下文管理器，用于定位数据处理与训练瓶颈。"""

    def __init__(self, desc: str, logger: logging.Logger | None = None):
        self.desc = desc
        self.logger = logger
        self.start = 0.0
        self.elapsed = 0.0

    def __enter__(self) -> "Timer":
        self.start = time.perf_counter()
        if self.logger:
            self.logger.info(f"▶ 开始: {self.desc}")
        return self

    def __exit__(self, *args: Any) -> None:
        self.elapsed = time.perf_counter() - self.start
        if self.logger:
            self.logger.info(f"✔ 完成: {self.desc} (耗时 {self.elapsed:.2f}s)")
