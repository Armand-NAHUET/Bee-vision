"""Evaluate tracking results that were already computed (MOT files), with or without ground truth.

  - always: approximate stability indicators, without ground truth
  - with --gt: HOTA, DetA, AssA, LocA, IDF1, IDP, IDR, MOTA, MOTP, IDSW, FP, FN, MT, ML, Frag

The result files are those written by compare_trackers.py (output/tracking/predictions/).

Examples:
    python evaluate_trackers.py --trackers output/tracking/predictions/*.txt
    python evaluate_trackers.py --gt data/gt/gt.txt --trackers output/tracking/predictions/*.txt --out output/tracking/report
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

from vision.tracking import evaluate, filter_gt, load_mot, proxy_metrics

ORDER = ["HOTA", "DetA", "AssA", "LocA", "IDF1", "IDP", "IDR", "MOTA", "MOTP",
         "IDSW", "FP", "FN", "MT", "ML", "Frag"]
AS_PERCENT = {"HOTA", "DetA", "AssA", "LocA", "IDF1", "IDP", "IDR", "MOTA", "MOTP"}
LOWER_IS_BETTER = {"IDSW", "FP", "FN", "ML", "Frag"}


def table_with_gt(gt, trackers, frames):
    """One column per tracker, one row per metric (arrow = direction of improvement)."""
    results = {}

    for name, df in trackers.items():
        t0 = time.time()
        results[name] = evaluate(gt, df[df["frame"].isin(set(frames))].reset_index(drop=True), frames)
        print(f"[info] {name} evaluated in {time.time() - t0:.1f}s")

    rows = {}
    for m in ORDER:
        arrow = "↓" if m in LOWER_IS_BETTER else "↑"
        label = f"{m} {arrow}" + (" (%)" if m in AS_PERCENT else "")
        rows[label] = {
            name: f"{100 * r[m]:.2f}" if m in AS_PERCENT else str(int(r[m]))
            for name, r in results.items()
        }
    return pd.DataFrame(rows).T


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--gt", help="ground truth in MOT format (without it: approximate indicators only)")
    ap.add_argument("--trackers", nargs="+", required=True, help="tracker result files")
    ap.add_argument("--min-conf", type=float, default=None,
                    help="ignore tracker outputs whose confidence is < threshold (e.g. 0.4)")
    ap.add_argument("--gt-frames-only", action="store_true",
                    help="only evaluate the frames present in the GT (partially annotated GT)")
    ap.add_argument("--keep-ignored-gt", action="store_true",
                    help="keep the GT rows whose column 7 is 0 (ignored by default)")
    ap.add_argument("--gt-class", type=int, default=None, help="only keep this class in the GT (column 8)")
    ap.add_argument("--out", help="export the tables as CSV (file prefix)")
    args = ap.parse_args()

    try:
        trackers = {}
        for path in args.trackers:
            df = load_mot(path)
            if args.min_conf is not None and "conf" in df.columns:
                n0 = len(df)
                df = df[df["conf"] >= args.min_conf].reset_index(drop=True)
                print(f"[info] {Path(path).stem}: confidence >= {args.min_conf} -> {n0} -> {len(df)} rows")
            trackers[Path(path).stem] = df

        gt = None
        if args.gt:
            gt = filter_gt(load_mot(args.gt), args.keep_ignored_gt, args.gt_class)
    except ValueError as e:
        sys.exit(f"[error] {e}")

    proxy = pd.DataFrame({name: proxy_metrics(df) for name, df in trackers.items()})
    print("\n=== Indicators WITHOUT ground truth (stability approximations) ===")
    print(proxy.map(lambda v: f"{v:g}" if isinstance(v, (int, float, np.integer, np.floating)) else v).to_string())

    if gt is not None:
        if args.gt_frames_only:
            frames = sorted(gt["frame"].unique())
        else:
            frames = list(range(int(gt["frame"].min()), int(gt["frame"].max()) + 1))
        print(f"\n[info] GT: {len(gt)} boxes, {gt['id'].nunique()} identities, {len(frames)} frames evaluated")

        table = table_with_gt(gt, trackers, frames)
        print("\n=== Metrics WITH ground truth ===")
        print(table.to_string())
        print("\nHOTA/DetA/AssA/LocA: mean over 19 IoU thresholds (0.05-0.95). IDF1, MOTA, IDSW...: IoU >= 0.5.")

        if args.out:
            table.to_csv(f"{args.out}_gt.csv")
            print(f"[info] written: {args.out}_gt.csv")

    if args.out:
        proxy.to_csv(f"{args.out}_proxy.csv")
        print(f"[info] written: {args.out}_proxy.csv")


if __name__ == "__main__":
    main()
