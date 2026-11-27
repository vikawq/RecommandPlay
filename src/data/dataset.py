"""
高吞吐 PyTorch 数据加载模块: Parquet 特征宽表 + CSR Memmap 变长动作序列。

Infra 设计要点 (充分利用 128G 内存 + 多核预取):
1. Parquet 特征列以连续 NumPy 数组驻留内存 (1100万行约占用 2~3GB 内存)，彻底消除磁盘随机 IO；
2. 历史序列 CSR 文件使用 `np.load(..., mmap_mode="r")` 只读内存映射，多个 DataLoader worker
   进程之间共享同一份 OS Page Cache，不重复拷贝内存；
3. 每次 `__getitem__` 仅需 O(L) 切片并即时计算相对时间差桶 `time_delta_bkt`，
   Day 2 切换 `seq_len=20/50/100/300/500` 时零成本生效，无需重跑任何预处理！
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import torch
from torch.utils.data import Dataset


class KuaiRandMTLDataset(Dataset):
    """KuaiRand 多目标精排数据集 (含 Action-Aware 变长历史行为序列)。"""

    def __init__(
        self,
        parquet_path: str | Path,
        seq_store_dir: str | Path,
        meta: dict[str, Any],
        seq_len: int = 50,
        watch_time_target: str = "log_play_time",
    ) -> None:
        super().__init__()
        self.meta = meta
        self.seq_len = int(seq_len)
        self.watch_time_target = watch_time_target

        sparse_cols: list[str] = meta["sparse_cols"]
        dense_norm_cols: list[str] = meta["dense_norm_cols"]
        dense_bkt_cols: list[str] = meta["dense_bkt_cols"]

        # 仅按需读取模型训练/评估需要的列 (Parquet Column Pruning)
        need_cols = (
            sparse_cols
            + dense_norm_cols
            + dense_bkt_cols
            + [
                "raw_user_id",
                "time_ms",
                "seq_end_idx",
                "duration_ms",
                "play_time_ms",
                "vid_hist_imp",
                "long_view",
                "is_like",
                "is_hate",
                "log_play_time",
                "play_ratio",
                "d2q_quantile",
            ]
        )
        df = pl.read_parquet(parquet_path, columns=need_cols)
        self.length = len(df)

        # 合并为连续矩阵，大幅减少 Python 字典/逐列索引开销
        self.sparse_x = np.stack(
            [df.get_column(c).to_numpy().astype(np.int32, copy=False) for c in sparse_cols],
            axis=1,
        )
        self.dense_norm_x = np.stack(
            [df.get_column(c).to_numpy().astype(np.float32, copy=False) for c in dense_norm_cols],
            axis=1,
        )
        self.dense_bkt_x = np.stack(
            [df.get_column(c).to_numpy().astype(np.int32, copy=False) for c in dense_bkt_cols],
            axis=1,
        )

        # 用于序列切片的定位字段
        self.user_idx = df.get_column("user_id").to_numpy().astype(np.int32, copy=False)
        self.time_ms = df.get_column("time_ms").to_numpy().astype(np.int64, copy=False)
        self.seq_end_idx = df.get_column("seq_end_idx").to_numpy().astype(np.int32, copy=False)

        # 多目标标签
        self.y_long_view = df.get_column("long_view").to_numpy().astype(np.float32, copy=False)
        self.y_is_like = df.get_column("is_like").to_numpy().astype(np.float32, copy=False)
        self.y_is_hate = df.get_column("is_hate").to_numpy().astype(np.float32, copy=False)

        if watch_time_target not in ("log_play_time", "play_ratio", "d2q_quantile"):
            raise ValueError(f"不支持的 watch_time_target: {watch_time_target}")
        self.y_watch_time = df.get_column(watch_time_target).to_numpy().astype(np.float32, copy=False)

        # 保留用于评测与 Slice 分群分析的辅助元信息
        self.raw_user_id = df.get_column("raw_user_id").to_numpy().astype(np.int32, copy=False)
        self.duration_ms = df.get_column("duration_ms").to_numpy().astype(np.int32, copy=False)
        self.play_time_ms = df.get_column("play_time_ms").to_numpy().astype(np.int32, copy=False)
        self.vid_hist_imp = df.get_column("vid_hist_imp").to_numpy().astype(np.float32, copy=False)

        # 延迟加载 Memmap 路径 (保证 PyTorch 多进程 fork/spawn 安全)
        self.seq_store_dir = Path(seq_store_dir)
        self._memmaps_loaded = False
        self.user_offsets: np.ndarray | None = None
        self.seq_video: np.ndarray | None = None
        self.seq_author: np.ndarray | None = None
        self.seq_tag: np.ndarray | None = None
        self.seq_dur_bkt: np.ndarray | None = None
        self.seq_time_ms: np.ndarray | None = None
        self.seq_action: np.ndarray | None = None

    def _ensure_memmaps(self) -> None:
        if not self._memmaps_loaded:
            d = self.seq_store_dir
            self.user_offsets = np.load(d / "user_offsets.npy", mmap_mode="r")
            self.seq_video = np.load(d / "seq_video.npy", mmap_mode="r")
            self.seq_author = np.load(d / "seq_author.npy", mmap_mode="r")
            self.seq_tag = np.load(d / "seq_tag.npy", mmap_mode="r")
            self.seq_dur_bkt = np.load(d / "seq_dur_bkt.npy", mmap_mode="r")
            self.seq_time_ms = np.load(d / "seq_time_ms.npy", mmap_mode="r")
            self.seq_action = np.load(d / "seq_action.npy", mmap_mode="r")
            self._memmaps_loaded = True

    def __len__(self) -> int:
        return self.length

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        self._ensure_memmaps()
        assert self.user_offsets is not None

        L = self.seq_len
        seq_vid = np.zeros(L, dtype=np.int32)
        seq_auth = np.zeros(L, dtype=np.int32)
        seq_tag = np.zeros(L, dtype=np.int32)
        seq_dur = np.zeros(L, dtype=np.int32)
        seq_act = np.zeros(L, dtype=np.int32)
        seq_td = np.zeros(L, dtype=np.int32)
        seq_mask = np.zeros(L, dtype=np.bool_)

        u = int(self.user_idx[idx])
        end_rel = int(self.seq_end_idx[idx])

        # 仅当用户存在有效零穿越历史交互时切片 (右对齐或左对齐均可，这里采用右对齐: 最近事件在最右侧，方便因果注意力)
        if u >= 2 and end_rel > 0:
            base = int(self.user_offsets[u])
            abs_end = base + end_rel
            abs_start = max(base, abs_end - L)
            valid_len = abs_end - abs_start
            if valid_len > 0:
                dst_start = L - valid_len
                seq_vid[dst_start:] = self.seq_video[abs_start:abs_end]
                seq_auth[dst_start:] = self.seq_author[abs_start:abs_end]
                seq_tag[dst_start:] = self.seq_tag[abs_start:abs_end]
                seq_dur[dst_start:] = self.seq_dur_bkt[abs_start:abs_end]
                seq_act[dst_start:] = self.seq_action[abs_start:abs_end]

                # 动态计算历史行为距当前请求的相对时间差，并做 log2 分桶 (1~15，0 为 PAD)
                # 这样模型可以区分 "1分钟前看过的" 和 "7天前看过的" 兴趣衰减！
                delta_sec = np.maximum(
                    (self.time_ms[idx] - self.seq_time_ms[abs_start:abs_end]) / 1000.0,
                    0.0,
                )
                td_bkt = np.clip(np.floor(np.log2(delta_sec + 1.0)).astype(np.int32) + 1, 1, 15)
                seq_td[dst_start:] = td_bkt
                seq_mask[dst_start:] = True

        return {
            "sparse_x": torch.from_numpy(self.sparse_x[idx].copy()).long(),
            "dense_norm_x": torch.from_numpy(self.dense_norm_x[idx].copy()),
            "dense_bkt_x": torch.from_numpy(self.dense_bkt_x[idx].copy()).long(),
            "seq_video": torch.from_numpy(seq_vid).long(),
            "seq_author": torch.from_numpy(seq_auth).long(),
            "seq_tag": torch.from_numpy(seq_tag).long(),
            "seq_dur_bkt": torch.from_numpy(seq_dur).long(),
            "seq_action": torch.from_numpy(seq_act).long(),
            "seq_time_delta": torch.from_numpy(seq_td).long(),
            "seq_mask": torch.from_numpy(seq_mask),
            # 4 个多目标标签
            "y_long_view": torch.tensor(self.y_long_view[idx], dtype=torch.float32),
            "y_is_like": torch.tensor(self.y_is_like[idx], dtype=torch.float32),
            "y_is_hate": torch.tensor(self.y_is_hate[idx], dtype=torch.float32),
            "y_watch_time": torch.tensor(self.y_watch_time[idx], dtype=torch.float32),
        }
