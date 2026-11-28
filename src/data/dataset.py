"""
高吞吐 PyTorch 数据加载模块 (Plan A 升级版):
  1. Parquet 特征宽表 (含 User×Author/Tag 交叉统计 + 10 维零穿越 Session 实时特征)
  2. CSR Memmap 短期实时行为序列 (`seq_store`, 含细粒度 `seq_play_ratio_bkt` 观看进度)
  3. SIM 跨万条历史倒排检索序列 (`sim_store`, 按 (user_id, primary_tag) O(1) 捞取最近 32 条同 Tag 长期历史)
  4. 抗冷启 `video_id_dropout` + 图文卡片隔离 `is_valid_duration` + 曝光去偏 `vid_hist_imp`
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import torch
from torch.utils.data import Dataset


class KuaiRandMTLDataset(Dataset):
    """KuaiRand 多目标精排数据集 (支持短期实时序列 + SIM 长期同 Tag 检索序列)。"""

    def __init__(
        self,
        parquet_path: str | Path,
        seq_store_dir: str | Path,
        meta: dict[str, Any],
        seq_len: int = 100,
        watch_time_target: str = "d2q_quantile",
        is_train: bool = False,
        video_id_dropout: float = 0.0,
        use_sim: bool = True,
        sim_seq_len: int = 32,
    ) -> None:
        super().__init__()
        self.meta = meta
        self.seq_len = int(seq_len)
        self.watch_time_target = watch_time_target
        self.is_train = bool(is_train)
        self.video_id_dropout = float(video_id_dropout) if is_train else 0.0
        self.use_sim = bool(use_sim)
        self.sim_seq_len = int(sim_seq_len)
        self.tag_vocab_size = int(meta.get("tag_vocab_size", meta["sparse_vocab_sizes"]["primary_tag"]))

        sparse_cols: list[str] = meta["sparse_cols"]
        dense_norm_cols: list[str] = meta["dense_norm_cols"]
        dense_bkt_cols: list[str] = meta["dense_bkt_cols"]
        self.video_col_idx = sparse_cols.index("video_id")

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
        if self.use_sim:
            need_cols.append("sim_end_idx")

        df = pl.read_parquet(parquet_path, columns=need_cols)
        self.length = len(df)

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

        self.user_idx = df.get_column("user_id").to_numpy().astype(np.int32, copy=False)
        self.tag_idx = df.get_column("primary_tag").to_numpy().astype(np.int32, copy=False)
        self.time_ms = df.get_column("time_ms").to_numpy().astype(np.int64, copy=False)
        self.seq_end_idx = df.get_column("seq_end_idx").to_numpy().astype(np.int32, copy=False)
        self.sim_end_idx = (
            df.get_column("sim_end_idx").to_numpy().astype(np.int32, copy=False)
            if self.use_sim
            else None
        )

        self.y_long_view = df.get_column("long_view").to_numpy().astype(np.float32, copy=False)
        self.y_is_like = df.get_column("is_like").to_numpy().astype(np.float32, copy=False)
        self.y_is_hate = df.get_column("is_hate").to_numpy().astype(np.float32, copy=False)

        if watch_time_target not in ("log_play_time", "play_ratio", "d2q_quantile"):
            raise ValueError(f"不支持的 watch_time_target: {watch_time_target}")
        self.y_watch_time = df.get_column(watch_time_target).to_numpy().astype(np.float32, copy=False)

        self.raw_user_id = df.get_column("raw_user_id").to_numpy().astype(np.int32, copy=False)
        self.duration_ms = df.get_column("duration_ms").to_numpy().astype(np.int32, copy=False)
        self.play_time_ms = df.get_column("play_time_ms").to_numpy().astype(np.int32, copy=False)
        self.vid_hist_imp = df.get_column("vid_hist_imp").to_numpy().astype(np.float32, copy=False)
        self.is_valid_duration = (self.duration_ms > 0).astype(np.float32)

        self.seq_store_dir = Path(seq_store_dir)
        self.sim_store_dir = self.seq_store_dir.parent / "sim_store"
        self._memmaps_loaded = False
        self.user_offsets: np.ndarray | None = None
        self.seq_video: np.ndarray | None = None
        self.seq_author: np.ndarray | None = None
        self.seq_tag: np.ndarray | None = None
        self.seq_dur_bkt: np.ndarray | None = None
        self.seq_time_ms: np.ndarray | None = None
        self.seq_action: np.ndarray | None = None
        self.seq_pr_bkt: np.ndarray | None = None
        self.sim_offsets: np.ndarray | None = None
        self.sim_indices: np.ndarray | None = None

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
            pr_path = d / "seq_play_ratio_bkt.npy"
            self.seq_pr_bkt = np.load(pr_path, mmap_mode="r") if pr_path.exists() else None

            if self.use_sim and (self.sim_store_dir / "sim_offsets.npy").exists():
                self.sim_offsets = np.load(self.sim_store_dir / "sim_offsets.npy", mmap_mode="r")
                self.sim_indices = np.load(self.sim_store_dir / "sim_indices.npy", mmap_mode="r")
            self._memmaps_loaded = True

    def __len__(self) -> int:
        return self.length

    def _fill_sequence_by_indices(
        self,
        indices: np.ndarray,
        target_time_ms: int,
        max_len: int,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """根据给定的 seq_store 全局下标数组，右对齐填充序列张量。"""
        vid = np.zeros(max_len, dtype=np.int32)
        auth = np.zeros(max_len, dtype=np.int32)
        tag = np.zeros(max_len, dtype=np.int32)
        dur = np.zeros(max_len, dtype=np.int32)
        act = np.zeros(max_len, dtype=np.int32)
        pr = np.zeros(max_len, dtype=np.int32)
        td = np.zeros(max_len, dtype=np.int32)
        msk = np.zeros(max_len, dtype=np.bool_)

        valid_len = len(indices)
        if valid_len > 0:
            dst = max_len - valid_len
            vid[dst:] = self.seq_video[indices]
            auth[dst:] = self.seq_author[indices]
            tag[dst:] = self.seq_tag[indices]
            dur[dst:] = self.seq_dur_bkt[indices]
            act[dst:] = self.seq_action[indices]
            if self.seq_pr_bkt is not None:
                pr[dst:] = self.seq_pr_bkt[indices]
            delta_sec = np.maximum((target_time_ms - self.seq_time_ms[indices]) / 1000.0, 0.0)
            td[dst:] = np.clip(np.floor(np.log2(delta_sec + 1.0)).astype(np.int32) + 1, 1, 15)
            msk[dst:] = True
        return vid, auth, tag, dur, act, pr, td, msk

    def __getitem__(self, idx: int) -> dict[str, torch.Tensor]:
        self._ensure_memmaps()
        assert self.user_offsets is not None

        L = self.seq_len
        u = int(self.user_idx[idx])
        t_ms = int(self.time_ms[idx])
        end_rel = int(self.seq_end_idx[idx])

        # 1) 短期实时序列 (连续切片，零拷贝高效读取)
        seq_vid = np.zeros(L, dtype=np.int32)
        seq_auth = np.zeros(L, dtype=np.int32)
        seq_tag = np.zeros(L, dtype=np.int32)
        seq_dur = np.zeros(L, dtype=np.int32)
        seq_act = np.zeros(L, dtype=np.int32)
        seq_pr = np.zeros(L, dtype=np.int32)
        seq_td = np.zeros(L, dtype=np.int32)
        seq_mask = np.zeros(L, dtype=np.bool_)

        if u >= 2 and end_rel > 0:
            base = int(self.user_offsets[u])
            abs_end = base + end_rel
            abs_start = max(base, abs_end - L)
            valid_len = abs_end - abs_start
            if valid_len > 0:
                dst = L - valid_len
                seq_vid[dst:] = self.seq_video[abs_start:abs_end]
                seq_auth[dst:] = self.seq_author[abs_start:abs_end]
                seq_tag[dst:] = self.seq_tag[abs_start:abs_end]
                seq_dur[dst:] = self.seq_dur_bkt[abs_start:abs_end]
                seq_act[dst:] = self.seq_action[abs_start:abs_end]
                if self.seq_pr_bkt is not None:
                    seq_pr[dst:] = self.seq_pr_bkt[abs_start:abs_end]
                delta_sec = np.maximum((t_ms - self.seq_time_ms[abs_start:abs_end]) / 1000.0, 0.0)
                seq_td[dst:] = np.clip(np.floor(np.log2(delta_sec + 1.0)).astype(np.int32) + 1, 1, 15)
                seq_mask[dst:] = True

        sparse_row = self.sparse_x[idx].copy()
        if self.video_id_dropout > 0.0 and np.random.random() < self.video_id_dropout:
            sparse_row[self.video_col_idx] = 1

        item: dict[str, torch.Tensor] = {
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
            "seq_pr_bkt": torch.from_numpy(seq_pr).long(),
            "seq_time_delta": torch.from_numpy(seq_td).long(),
            "seq_mask": torch.from_numpy(seq_mask),
            "y_long_view": torch.tensor(self.y_long_view[idx], dtype=torch.float32),
            "y_is_like": torch.tensor(self.y_is_like[idx], dtype=torch.float32),
            "y_is_hate": torch.tensor(self.y_is_hate[idx], dtype=torch.float32),
            "y_watch_time": torch.tensor(self.y_watch_time[idx], dtype=torch.float32),
        }

        # 2) 【Plan A 核心新增】SIM 长期跨万条历史同 Tag 检索序列 (O(L_sim) 零穿越切片)
        if self.use_sim:
            Ls = self.sim_seq_len
            sim_idx_arr = np.empty(0, dtype=np.int32)
            if (
                self.sim_offsets is not None
                and self.sim_indices is not None
                and self.sim_end_idx is not None
                and u >= 2
            ):
                s_end_rel = int(self.sim_end_idx[idx])
                if s_end_rel > 0:
                    key = u * self.tag_vocab_size + int(self.tag_idx[idx])
                    if key + 1 < len(self.sim_offsets):
                        s_base = int(self.sim_offsets[key])
                        s_abs_end = s_base + s_end_rel
                        s_abs_start = max(s_base, s_abs_end - Ls)
                        sim_idx_arr = self.sim_indices[s_abs_start:s_abs_end]

            sv, sa, st, sd, sac, spr, std, smsk = self._fill_sequence_by_indices(sim_idx_arr, t_ms, Ls)
            item.update(
                {
                    "sim_video": torch.from_numpy(sv).long(),
                    "sim_author": torch.from_numpy(sa).long(),
                    "sim_tag": torch.from_numpy(st).long(),
                    "sim_dur_bkt": torch.from_numpy(sd).long(),
                    "sim_action": torch.from_numpy(sac).long(),
                    "sim_pr_bkt": torch.from_numpy(spr).long(),
                    "sim_time_delta": torch.from_numpy(std).long(),
                    "sim_mask": torch.from_numpy(smsk),
                }
            )

        return item
