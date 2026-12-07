"""Multi-object tracking metrics (same formulas as TrackEval).

With ground truth: HOTA, DetA, AssA, LocA, IDF1, IDP, IDR, MOTA, MOTP, IDSW, FP, FN, MT, ML, Frag.
Without ground truth: approximate stability indicators (see proxy_metrics).

Positions use the MOTChallenge format: frame, id, x, y, w, h, confidence, class, visibility
(frames numbered from 1, (x, y) = top-left corner of the box).
"""

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from vision.detection import EPS, corner_to_xyxy, iou_matrix

HOTA_ALPHAS = np.arange(0.05, 0.99, 0.05)   # 19 IoU thresholds: 0.05 ... 0.95
IOU_THRESHOLD = 0.5                         # threshold for CLEAR (MOTA, IDSW) and Identity (IDF1)

MOT_COLUMNS = ["frame", "id", "x", "y", "w", "h", "conf", "cls", "vis"]


# --------------------------------------------------
# Reading MOT files
# --------------------------------------------------

def load_mot(path):
    """Read a MOT file (comma-, space- or tab-separated) -> DataFrame."""
    df = pd.read_csv(path, header=None)

    if df.shape[1] == 1:
        df = pd.read_csv(path, header=None, sep=r"\s+", engine="python")

    if df.shape[1] < 6:
        raise ValueError(f"{path}: at least 6 columns expected (frame, id, x, y, w, h).")

    names = MOT_COLUMNS + [f"c{i}" for i in range(df.shape[1])]
    df.columns = names[:df.shape[1]]
    df["frame"] = df["frame"].astype(int)
    df["id"] = df["id"].astype(int)

    return df.drop_duplicates(["frame", "id"]).reset_index(drop=True)


def array_to_mot(array):
    """Array (n, >=6): frame, id, x, y, w, h[, conf] -> DataFrame in MOT format."""
    df = pd.DataFrame(np.asarray(array)[:, :len(MOT_COLUMNS)])
    df.columns = MOT_COLUMNS[:df.shape[1]]
    df["frame"] = df["frame"].astype(int)
    df["id"] = df["id"].astype(int)
    return df


def filter_gt(gt, keep_ignored=False, cls=None):
    """MOTChallenge convention: a ground-truth row whose confidence is 0 is ignored."""
    n0 = len(gt)

    if "conf" in gt.columns and not keep_ignored:
        gt = gt[gt["conf"] != 0]

    if cls is not None and "cls" in gt.columns:
        gt = gt[gt["cls"] == cls]

    if len(gt) != n0:
        print(f"[info] GT filtered: {n0} -> {len(gt)} rows")

    return gt.reset_index(drop=True)


# --------------------------------------------------
# Metrics with ground truth
# --------------------------------------------------

def _per_frame(df, frames):
    """For each frame of `frames`: (contiguous ids, xyxy boxes)."""
    empty = (np.empty(0, dtype=int), np.empty((0, 4)))
    by_frame = {
        f: (sub["gid"].to_numpy(), corner_to_xyxy(sub[["x", "y", "w", "h"]].to_numpy(float)))
        for f, sub in df.groupby("frame")
    }
    return [by_frame.get(f, empty) for f in frames]


def evaluate(gt, pred, frames):
    """Compute all tracking metrics.

    gt, pred: DataFrames in MOT format (columns frame, id, x, y, w, h)
    frames:   list of the evaluated frame numbers
    Returns a dict. Percentage metrics are fractions between 0 and 1.
    """
    if len(gt) == 0:
        raise ValueError("The ground truth is empty: nothing to evaluate.")

    gt, pred = gt.copy(), pred.copy()
    gt["gid"] = np.unique(gt["id"], return_inverse=True)[1]
    pred["gid"] = np.unique(pred["id"], return_inverse=True)[1] if len(pred) else []

    n_ids_gt = int(gt["gid"].max()) + 1
    n_ids_pred = int(pred["gid"].max()) + 1 if len(pred) else 0
    n_pred_mat = max(n_ids_pred, 1)     # avoids zero-width matrices
    n_gt, n_pred = len(gt), len(pred)

    G = _per_frame(gt, frames)
    T = _per_frame(pred, frames)

    count_gt = np.zeros(n_ids_gt)
    count_pred = np.zeros(n_pred_mat)
    potential_hota = np.zeros((n_ids_gt, n_pred_mat))   # global alignment (HOTA)
    potential_id = np.zeros((n_ids_gt, n_pred_mat))     # co-occurrences with IoU >= threshold (Identity)

    # CLEAR
    last_pred = np.full(n_ids_gt, -1)        # last predicted id matched to each GT track
    prev_frame_pred = np.full(n_ids_gt, -1)  # same, but at the previous frame only
    n_matches = np.zeros(n_ids_gt)
    tp = fp = fn = idsw = frag = 0
    iou_sum = 0.0

    # ----- Pass 1: CLEAR + potentials (HOTA, Identity) -----
    for (g, boxes_g), (p, boxes_p) in zip(G, T):
        count_gt[g] += 1
        count_pred[p] += 1

        if len(g) == 0 or len(p) == 0:
            fn += len(g)
            fp += len(p)
            prev_frame_pred[:] = -1
            continue

        s = iou_matrix(boxes_g, boxes_p)

        denom = s.sum(0)[None, :] + s.sum(1)[:, None] - s
        potential_hota[g[:, None], p[None, :]] += np.where(denom > EPS, s / np.maximum(denom, EPS), 0.0)

        i, j = np.nonzero(s >= IOU_THRESHOLD - EPS)
        potential_id[g[i], p[j]] += 1

        # Favour id continuity first (bonus 1000), then IoU
        score = 1000.0 * (p[None, :] == last_pred[g][:, None]) + s
        score[s < IOU_THRESHOLD - EPS] = 0
        rows, cols = linear_sum_assignment(-score)
        ok = score[rows, cols] > EPS
        rows, cols = rows[ok], cols[ok]

        g_matched, p_matched = g[rows], p[cols]
        previous = last_pred[g_matched]
        idsw += int(np.sum((previous >= 0) & (previous != p_matched)))
        frag += int(np.sum((prev_frame_pred[g_matched] < 0) & (previous >= 0)))

        n_matches[g_matched] += 1
        prev_frame_pred[:] = -1
        prev_frame_pred[g_matched] = p_matched
        last_pred[g_matched] = p_matched

        tp += len(g_matched)
        fn += len(g) - len(g_matched)
        fp += len(p) - len(p_matched)
        iou_sum += s[rows, cols].sum()

    # ----- Pass 2: HOTA matching (one Hungarian per frame, reused for all thresholds) -----
    alignment = potential_hota / np.maximum(count_gt[:, None] + count_pred[None, :] - potential_hota, EPS)
    pairs_g, pairs_p, pairs_iou = [], [], []

    for (g, boxes_g), (p, boxes_p) in zip(G, T):
        if len(g) == 0 or len(p) == 0:
            continue

        s = iou_matrix(boxes_g, boxes_p)
        rows, cols = linear_sum_assignment(-(alignment[g[:, None], p[None, :]] * s))
        keep = s[rows, cols] >= HOTA_ALPHAS[0] - EPS
        pairs_g.append(g[rows[keep]])
        pairs_p.append(p[cols[keep]])
        pairs_iou.append(s[rows, cols][keep])

    pairs_g = np.concatenate(pairs_g) if pairs_g else np.empty(0, dtype=int)
    pairs_p = np.concatenate(pairs_p) if pairs_p else np.empty(0, dtype=int)
    pairs_iou = np.concatenate(pairs_iou) if pairs_iou else np.empty(0)

    hota = {k: [] for k in ("HOTA", "DetA", "AssA", "LocA")}

    for alpha in HOTA_ALPHAS:
        m = pairs_iou >= alpha - EPS
        tp_h = int(m.sum())
        det_a = tp_h / max(1, n_gt + n_pred - tp_h)       # = TP / (TP + FN + FP)

        if tp_h > 0:
            key = pairs_g[m].astype(np.int64) * n_pred_mat + pairs_p[m]
            keys, counts = np.unique(key, return_counts=True)
            gi, pi = keys // n_pred_mat, keys % n_pred_mat
            ass_a = float(np.sum(counts * counts / (count_gt[gi] + count_pred[pi] - counts)) / tp_h)
            loc_a = float(pairs_iou[m].sum() / tp_h)
        else:
            ass_a, loc_a = 0.0, 1.0

        hota["HOTA"].append(np.sqrt(det_a * ass_a))
        hota["DetA"].append(det_a)
        hota["AssA"].append(ass_a)
        hota["LocA"].append(loc_a)

    # ----- Identity: global matching between GT and predicted tracks -----
    rows, cols = linear_sum_assignment(-potential_id)
    idtp = potential_id[rows, cols].sum()
    idfn, idfp = n_gt - idtp, n_pred - idtp

    # ----- MT / ML: tracks followed more than 80% / less than 20% of their life -----
    followed = n_matches / np.maximum(count_gt, 1)

    result = {k: float(np.mean(v)) for k, v in hota.items()}
    result.update({
        "IDF1": idtp / max(1.0, idtp + 0.5 * idfp + 0.5 * idfn),
        "IDP": idtp / max(1.0, idtp + idfp),
        "IDR": idtp / max(1.0, idtp + idfn),
        "MOTA": (tp - fp - idsw) / max(1, tp + fn),
        "MOTP": iou_sum / max(1, tp),
        "IDSW": idsw, "FP": fp, "FN": fn,
        "MT": int(np.sum(followed > 0.8)),
        "ML": int(np.sum(followed < 0.2)),
        "Frag": frag,
        "n_ids_gt": n_ids_gt,
        "n_ids_pred": n_ids_pred,
    })
    return result


# --------------------------------------------------
# Indicators without ground truth
# --------------------------------------------------

def proxy_metrics(pred, short_track=30, edge_margin=80):
    """Stability indicators that can be computed without ground truth (approximations)."""
    frames_by_id = pred.groupby("id")["frame"]
    length = frames_by_id.size()
    gaps = (frames_by_id.max() - frames_by_id.min() + 1) - length
    n_frames = pred["frame"].nunique()

    # Proxy ID switches: IoU > 0.5 matching between consecutive frames, regardless of ids
    by_frame = {
        f: (corner_to_xyxy(s[["x", "y", "w", "h"]].to_numpy(float)), s["id"].to_numpy())
        for f, s in pred.groupby("frame")
    }
    changes = matches = 0

    for f in sorted(by_frame):
        if f + 1 not in by_frame:
            continue

        (b1, id1), (b2, id2) = by_frame[f], by_frame[f + 1]
        s = iou_matrix(b1, b2)
        rows, cols = linear_sum_assignment(-s)
        ok = s[rows, cols] > 0.5
        rows, cols = rows[ok], cols[ok]
        matches += len(rows)
        changes += int(np.sum(id1[rows] != id2[cols]))

    # ID births far from the image edges (likely fragmentation or false tracks)
    x_max, y_max = (pred["x"] + pred["w"]).max(), (pred["y"] + pred["h"]).max()
    births = pred.sort_values("frame").groupby("id").first()
    births = births[births["frame"] > pred["frame"].min()]
    cx = births["x"] + births["w"] / 2
    cy = births["y"] + births["h"] / 2
    far_from_edges = (
        (cx > edge_margin) & (cx < x_max - edge_margin)
        & (cy > edge_margin) & (cy < y_max - edge_margin)
    )

    return {
        "Unique IDs": int(len(length)),
        "Detections / frame": round(len(pred) / max(1, n_frames), 1),
        "Mean track length (frames)": round(float(length.mean()), 1),
        "Median track length (frames)": float(length.median()),
        f"Tracks < {short_track} frames": int((length < short_track).sum()),
        f"% tracks < {short_track} frames": round(100 * float((length < short_track).mean()), 1),
        "IDs with a gap (disappear then return)": int((gaps > 0).sum()),
        "Frames lost in gaps": int(gaps.sum()),
        "Proxy IDSW (IoU>0.5, t->t+1)": changes,
        "Proxy IDSW per 1000 matches": round(1000 * changes / max(1, matches), 2),
        "% ID births far from edges": (
            round(100 * float(far_from_edges.mean()), 1) if len(births) else float("nan")
        ),
    }
