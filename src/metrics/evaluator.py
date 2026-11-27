"""
工业级推荐精排 6 维评测模块:
  1. GAUC (Group AUC, 按 user_id 曝光量加权): 字节精排第一核心指标
  2. Global AUC & LogLoss & PCOC (校准度 = mean(pred)/mean(label))
  3. NDCG@K (单用户曝光列表内 Top-K 排序质量)
  4. XAUC (观看时长 Pairwise 序对一致性，比 MAE 更贴合排序目标)
  5. 多维度 Slice 分群分析 (视频时长分段 + 视频热度冷启分段)，定位模型收益来源！
"""
from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import log_loss, roc_auc_score


def safe_auc(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    """防止单类别样本导致 sklearn 抛 ValueError。"""
    if len(y_true) == 0 or np.min(y_true) == np.max(y_true):
        return float("nan")
    return float(roc_auc_score(y_true, y_pred))


def compute_gauc(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    user_ids: np.ndarray,
) -> tuple[float, int]:
    """
    计算曝光量加权 Group AUC (GAUC):
      GAUC = sum(n_u * AUC_u) / sum(n_u), 跳过只有全正或全负样本的用户。
    返回: (gauc, valid_user_count)
    """
    order = np.argsort(user_ids, kind="mergesort")
    u_sorted = user_ids[order]
    yt_sorted = y_true[order]
    yp_sorted = y_pred[order]

    _, start_idx, counts = np.unique(u_sorted, return_index=True, return_counts=True)

    weighted_sum = 0.0
    total_weight = 0
    valid_users = 0

    for s, c in zip(start_idx, counts):
        if c < 2:
            continue
        yt_u = yt_sorted[s : s + c]
        if yt_u.min() == yt_u.max():
            continue
        auc_u = roc_auc_score(yt_u, yp_sorted[s : s + c])
        weighted_sum += auc_u * c
        total_weight += c
        valid_users += 1

    if total_weight == 0:
        return float("nan"), 0
    return float(weighted_sum / total_weight), valid_users


def compute_ndcg_at_k(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    user_ids: np.ndarray,
    k: int = 10,
) -> float:
    """按用户计算平均 NDCG@K (忽略全 0 标签的用户)。"""
    order = np.argsort(user_ids, kind="mergesort")
    u_sorted = user_ids[order]
    yt_sorted = y_true[order]
    yp_sorted = y_pred[order]
    _, start_idx, counts = np.unique(u_sorted, return_index=True, return_counts=True)

    discounts = 1.0 / np.log2(np.arange(2, k + 2))
    ndcgs = []
    for s, c in zip(start_idx, counts):
        yt_u = yt_sorted[s : s + c]
        if yt_u.max() <= 0:
            continue
        yp_u = yp_sorted[s : s + c]
        top_k = min(k, c)
        pred_order = np.argsort(-yp_u)[:top_k]
        ideal_order = np.argsort(-yt_u)[:top_k]

        dcg = float(np.sum(yt_u[pred_order] * discounts[:top_k]))
        idcg = float(np.sum(yt_u[ideal_order] * discounts[:top_k]))
        if idcg > 0:
            ndcgs.append(dcg / idcg)

    return float(np.mean(ndcgs)) if ndcgs else float("nan")


def compute_binary_metrics(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    user_ids: np.ndarray,
    k: int = 10,
) -> dict[str, float]:
    """二分类目标全套工业指标: GAUC / Global AUC / LogLoss / PCOC / NDCG@K。"""
    y_pred_clip = np.clip(y_pred.astype(np.float64), 1e-7, 1.0 - 1e-7)
    y_true_f = y_true.astype(np.float64)

    gauc, valid_u = compute_gauc(y_true_f, y_pred_clip, user_ids)
    global_auc = safe_auc(y_true_f, y_pred_clip)
    ll = float(log_loss(y_true_f, y_pred_clip, labels=[0, 1]))
    obs_mean = float(np.mean(y_true_f))
    pred_mean = float(np.mean(y_pred_clip))
    # PCOC (Predicted / Observed): 理想值为 1.0，偏离越大说明校准越差
    pcoc = pred_mean / obs_mean if obs_mean > 1e-9 else float("nan")
    ndcg = compute_ndcg_at_k(y_true_f, y_pred_clip, user_ids, k=k)

    return {
        "gauc": round(gauc, 5),
        "global_auc": round(global_auc, 5),
        "logloss": round(ll, 5),
        "pcoc": round(pcoc, 4),
        f"ndcg@{k}": round(ndcg, 5),
        "pos_rate": round(obs_mean, 5),
        "valid_users": int(valid_u),
    }


def compute_xauc(
    y_true_time: np.ndarray,
    y_pred: np.ndarray,
    user_ids: np.ndarray | None = None,
    num_samples: int = 200_000,
    seed: int = 42,
) -> float:
    """
    计算观看时长排序一致性指标 XAUC (快手/字节短视频时长精排标准指标):
      随机抽取满足 `y_true[i] > y_true[j]` 的样本对，统计模型打分 `y_pred[i] > y_pred[j]` 的比例
      (平局计 0.5)。如果传入 user_ids，则在同一用户内部抽样计算用户内 XAUC (更贴合线上精排！)。
    """
    rng = np.random.default_rng(seed)
    if user_ids is None:
        n = len(y_true_time)
        if n < 2:
            return float("nan")
        idx_a = rng.integers(0, n, size=num_samples)
        idx_b = rng.integers(0, n, size=num_samples)
        diff_t = y_true_time[idx_a] - y_true_time[idx_b]
        valid = diff_t != 0
        if not np.any(valid):
            return float("nan")
        diff_t = diff_t[valid]
        diff_p = y_pred[idx_a[valid]] - y_pred[idx_b[valid]]
        concordant = (diff_t * diff_p) > 0
        ties = diff_p == 0
        return float(np.mean(concordant + 0.5 * ties))

    # 用户分组内 XAUC (按用户有效曝光量加权)
    order = np.argsort(user_ids, kind="mergesort")
    u_sorted = user_ids[order]
    yt_sorted = y_true_time[order]
    yp_sorted = y_pred[order]
    _, start_idx, counts = np.unique(u_sorted, return_index=True, return_counts=True)

    weighted_sum = 0.0
    total_w = 0
    for s, c in zip(start_idx, counts):
        if c < 2:
            continue
        yt_u = yt_sorted[s : s + c]
        yp_u = yp_sorted[s : s + c]
        n_pairs = min(c * 20, 4000)
        ia = rng.integers(0, c, size=n_pairs)
        ib = rng.integers(0, c, size=n_pairs)
        dt = yt_u[ia] - yt_u[ib]
        valid = dt != 0
        if not np.any(valid):
            continue
        dp = yp_u[ia[valid]] - yp_u[ib[valid]]
        score_u = float(np.mean(((dt[valid] * dp) > 0) + 0.5 * (dp == 0)))
        weighted_sum += score_u * c
        total_w += c

    return float(weighted_sum / total_w) if total_w > 0 else float("nan")


def compute_slice_analysis(
    y_lv_true: np.ndarray,
    y_lv_pred: np.ndarray,
    y_play_ms: np.ndarray,
    y_wt_pred: np.ndarray | None,
    user_ids: np.ndarray,
    duration_ms: np.ndarray,
    vid_hist_imp: np.ndarray,
) -> dict[str, dict[str, Any]]:
    """
    【面试加分项: 分群归因分析 (Slice Analysis)】
    按视频时长 (<15s / 15-60s / >60s) 与视频热度 (冷启低曝 / 中腰部 / 热门) 拆分指标，
    帮你精准讲清「你的改动到底在哪些视频和人群上赚到了收益」。
    """
    slices: dict[str, dict[str, Any]] = {"by_duration": {}, "by_popularity": {}}

    dur_groups = {
        "short (<15s)": duration_ms < 15_000,
        "medium (15-60s)": (duration_ms >= 15_000) & (duration_ms <= 60_000),
        "long (>60s)": duration_ms > 60_000,
    }
    for name, mask in dur_groups.items():
        if int(mask.sum()) < 50:
            continue
        gauc, _ = compute_gauc(y_lv_true[mask], y_lv_pred[mask], user_ids[mask])
        entry: dict[str, Any] = {
            "count": int(mask.sum()),
            "lv_gauc": round(gauc, 5),
        }
        if y_wt_pred is not None:
            entry["wt_xauc"] = round(compute_xauc(y_play_ms[mask], y_wt_pred[mask], user_ids[mask]), 5)
        slices["by_duration"][name] = entry

    pop_groups = {
        "cold (imp==0)": vid_hist_imp <= 0.5,
        "tail (1<=imp<=20)": (vid_hist_imp > 0.5) & (vid_hist_imp <= 20.0),
        "head (imp>20)": vid_hist_imp > 20.0,
    }
    for name, mask in pop_groups.items():
        if int(mask.sum()) < 50:
            continue
        gauc, _ = compute_gauc(y_lv_true[mask], y_lv_pred[mask], user_ids[mask])
        slices["by_popularity"][name] = {
            "count": int(mask.sum()),
            "lv_gauc": round(gauc, 5),
            "lv_pos_rate": round(float(np.mean(y_lv_true[mask])), 5),
        }

    return slices


def evaluate_multitask_predictions(
    preds: dict[str, np.ndarray],
    labels: dict[str, np.ndarray],
    user_ids: np.ndarray,
    duration_ms: np.ndarray,
    play_time_ms: np.ndarray,
    vid_hist_imp: np.ndarray,
) -> dict[str, Any]:
    """一站式多目标精排评测入口，同时返回各任务指标与分群 Slice 报告。"""
    report: dict[str, Any] = {}
    for task in ("long_view", "is_like", "is_hate"):
        if task in preds and task in labels:
            report[task] = compute_binary_metrics(labels[task], preds[task], user_ids)

    if "watch_time" in preds:
        # 无论模型训练标签是 log_play_time 还是 d2q_quantile，
        # 均在真实观看时长 play_time_ms 上汇报全局与用户内 XAUC，保证横向绝对公平对比！
        wt_pred = preds["watch_time"]
        report["watch_time"] = {
            "user_xauc": round(compute_xauc(play_time_ms, wt_pred, user_ids), 5),
            "global_xauc": round(compute_xauc(play_time_ms, wt_pred, None), 5),
            "pred_mean": round(float(np.mean(wt_pred)), 4),
            "pred_std": round(float(np.std(wt_pred)), 4),
        }

    if "long_view" in preds:
        report["slices"] = compute_slice_analysis(
            y_lv_true=labels["long_view"],
            y_lv_pred=preds["long_view"],
            y_play_ms=play_time_ms,
            y_wt_pred=preds.get("watch_time"),
            user_ids=user_ids,
            duration_ms=duration_ms,
            vid_hist_imp=vid_hist_imp,
        )
    return report
