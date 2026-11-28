"""
高吞吐 PyTorch 数据加载模块: Parquet 特征宽表 + CSR Memmap 变长动作序列。

Day 2 升级亮点 (针对 Day 1 在 KuaiRand-Pure / 1K 暴露的真实业务痛点):
1. 【抗冷启动: `video_id_dropout`】
   - 1K 测试集新视频冷启率高达 77.1%，Day 1 发现 NN 过度死记 video_id 导致冷启视频崩盘；
   - 训练阶段以一定概率 (如 15%) 随机将候选 video_id 置为 <OOV>=1，强迫模型学会依赖
     author_id / primary_tag / duration 与用户历史序列进行泛化！
2. 【图文/直播卡片隔离: `is_valid_duration`】
   - 1K EDA 发现 8.01% (93.7万条) 样本 duration_ms <= 0，属于图文/直播引流卡；
   - 显式输出 `is_valid_duration` (1.0/0.0): 一方面作为特征输入，另一方面在 watch_time Loss 中
     做 Mask 隔离，防止异常零时长样本污染时长回归头。
3. 【曝光纠偏支持: `vid_hist_imp`】
   - 透传严格 T-1 视频历史曝光量，供训练脚本计算 IPS (Inverse Propensity Scoring) 逆倾向权重。
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import torch
from torch.utils.data import Dataset


class KuaiRandMTLDataset(Dataset):
    """KuaiRand 多目标精排数据集 (含 Action-Aware 变长历史行为序列与 Day 2 抗冷启/去偏字段)。"""

    def __init__(
        self,
        parquet_path: str | Path,
        seq_store_dir: str | Path,
        meta: dict[str, Any],
        seq_len: int = 100,
        watch_time_target: str = "log_play_time",
        is_train: bool = False,
        video_id_dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.meta = meta
        self.seq_len = int(seq_len)
        self.watch_time_target = watch_time_target
        self.is_train = bool(is_train)
        self.video_id_dropout = float(video_id_dropout) if is_train else 0.0

        sparse_cols: list[str] = meta["sparse_cols"]
        dense_norm_cols: list[str] = meta["dense_norm_cols"]
        dense_bkt_cols: list[str] = meta["dense_bkt_cols"]
        self.video_col_idx = sparse_cols.index("video_id")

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

        # 评测与 Day 2 业务掩码/去偏辅助字段
        self.raw_user_id = df.get_column("raw_user_id").to_numpy().astype(np.int32, copy=False)
        self.duration_ms = df.get_column("duration_ms").to_numpy().astype(np.int32, copy=False)
        self.play_time_ms = df.get_column("play_time_ms").to_numpy().astype(np.int32, copy=False)
        self.vid_hist_imp = df.get_column("vid_hist_imp").to_numpy().astype(np.float32, copy=False)
        # 标记是否为正常有总时长的视频 (过滤 8.01% duration_ms <= 0 的图文/直播卡片)
        self.is_valid_duration = (self.duration_ms > 0).astype(np.float32)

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

        # 右对齐填充: 最近一次历史交互始终位于序列最右侧 (index L-1)，天然适配因果注意力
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

                # 动态计算相对时间差的对数分桶 (1~15, 0 为 PAD)
                delta_sec = np.maximum(
                    (self.time_ms[idx] - self.seq_time_ms[abs_start:abs_end]) / 1000.0,
                    0.0,
                )
                td_bkt = np.clip(np.floor(np.log2(delta_sec + 1.0)).astype(np.int32) + 1, 1, 15)
                seq_td[dst_start:] = td_bkt
                seq_mask[dst_start:] = True

        sparse_row = self.sparse_x[idx].copy()
        # 【Day 2 抗冷启核心技巧: video_id Training Dropout】
        # 训练时以 video_id_dropout 概率把候选视频 ID 替换为 <OOV>=1，
        # 既压制高基数 ID 的 One-Epoch 过拟合，又让 <OOV> 向量与泛化特征得到充分训练！
        if self.video_id_dropout > 0.0 and np.random.random() < self.video_id_dropout:
            sparse_row[self.video_col_idx] = 1

        return {
            "sparse_x": torch.from_numpy(sparse_row).long(),
            "dense_norm_x": torch.from_numpy(self.dense_norm_x[idx].copy()),
            "dense_bkt_x": torch.from_numpy(self.dense_bkt_x[idx].copy()).long(),
            "is_valid_duration": torch.tensor(self.is_valid_duration[idx], dtype=torch.float32),
            "vid_hist_imp": torch.tensor(self.vid_hist_imp[idx], dtype=torch.float32),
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
