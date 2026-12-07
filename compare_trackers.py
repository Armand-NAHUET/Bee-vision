"""Compare several tracking methods on the same video.

For each method, one after the other (new model instance = tracking reset):
  1. an annotated video (ids, boxes, trails)           -> output/tracking/videos/<method>.mp4
  2. the tracked positions in MOTChallenge format      -> output/tracking/predictions/<method>.txt
  3. if a ground truth is provided: HOTA, DetA, AssA, IDF1, MOTA, ID switches
then a summary table output/tracking/metrics.csv.

CLAHE (option --clahe, enabled by default) is applied BEFORE detection; the annotated video
is still drawn on the original image. Images are cropped with config.MARGINS, and positions
are written in the frame of the original video.

Example:
    python compare_trackers.py --max-images 100              # quick test
    python compare_trackers.py --methods bytetrack botsort --no-clahe
"""

import argparse
import gc
import time
from collections import deque
from pathlib import Path

import cv2
import numpy as np
import ultralytics
import yaml
from ultralytics import YOLO

import config
from vision.files import check_weights, write_csv
from vision.images import apply_clahe, crop
from vision.tracking import array_to_mot, evaluate, filter_gt, load_mot

# Compared methods: name -> Ultralytics config file, with optional overridden values
METHODS = {
    "bytetrack": dict(config="bytetrack.yaml"),
    "botsort": dict(config="botsort.yaml"),
    "botsort_reid": dict(config="botsort.yaml", overrides={"with_reid": True}),
}

FONT = cv2.FONT_HERSHEY_SIMPLEX


def id_color(i):
    """Stable, fairly bright color (BGR) for a given id."""
    return (60 + (i * 67) % 196, 60 + (i * 131) % 196, 60 + (i * 197) % 196)


def prepare_tracker_config(name, method, folder):
    """Return the tracker config file, creating it if some values are overridden."""
    if "overrides" not in method:
        return method["config"]

    template = Path(ultralytics.__file__).parent / "cfg" / "trackers" / method["config"]
    params = yaml.safe_load(template.read_text(encoding="utf-8"))
    params.update(method["overrides"])

    folder.mkdir(parents=True, exist_ok=True)
    output = folder / f"{name}.yaml"
    output.write_text(yaml.safe_dump(params, sort_keys=False), encoding="utf-8")
    return str(output)


def annotate(frame, name, number, ids, boxes, trails, trail_length):
    """Draw boxes, ids and trails on a copy of the image."""
    annotated = frame.copy()
    cv2.putText(annotated, f"{name} - frame {number}", (10, 25), FONT, 0.7, (255, 255, 255), 2, cv2.LINE_AA)

    for i, (x1, y1, x2, y2) in zip(map(int, ids), boxes):
        color = id_color(i)
        trail = trails.setdefault(i, deque(maxlen=trail_length))
        trail.append((int((x1 + x2) / 2), int((y1 + y2) / 2)))

        if len(trail) >= 2:
            cv2.polylines(annotated, [np.array(trail, dtype=np.int32).reshape(-1, 1, 2)], False, color, 1)

        cv2.rectangle(annotated, (int(x1), int(y1)), (int(x2), int(y2)), color, 2)
        cv2.putText(annotated, str(i), (int(x1), max(12, int(y1) - 4)), FONT, 0.45, color, 1, cv2.LINE_AA)

    return annotated


def run_method(name, tracker_file, args, video_file):
    """Track all the bees of the video with one tracker.

    Returns (positions: frame, id, x, y, w, h, confidence; number of frames; duration in seconds).
    """
    model = YOLO(str(args.weights))
    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise ValueError(f"Cannot open the video: {args.video}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps != fps or fps <= 0:   # missing, NaN or zero
        fps = 25.0

    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if args.max_images is not None:
        total = min(total, args.max_images) if total > 0 else args.max_images

    video_file.parent.mkdir(parents=True, exist_ok=True)
    writer = None
    trails, rows, number = {}, [], 0
    start = time.time()

    try:
        while args.max_images is None or number < args.max_images:
            ok, frame = cap.read()
            if not ok:
                break

            frame = crop(frame, **config.MARGINS)
            source = apply_clahe(frame, config.CLIP_LIMIT) if args.clahe else frame

            result = model.track(source=source, persist=True, tracker=str(tracker_file),
                                 conf=config.CONF_THRESHOLD, imgsz=config.IMAGE_SIZE,
                                 verbose=False)[0]

            if writer is None:
                h, w = frame.shape[:2]
                writer = cv2.VideoWriter(str(video_file), cv2.VideoWriter_fourcc(*"mp4v"), fps, (w, h))

            ids = boxes = []
            if result.boxes is not None and result.boxes.id is not None:
                ids = result.boxes.id.cpu().numpy().astype(int)
                boxes = result.boxes.xyxy.cpu().numpy()
                confidences = result.boxes.conf.cpu().numpy()

                for i, (x1, y1, x2, y2), c in zip(ids, boxes, confidences):
                    # Positions in the frame of the original video (before cropping)
                    rows.append((number + 1, int(i), x1 + config.MARGINS["l"], y1 + config.MARGINS["t"],
                                 x2 - x1, y2 - y1, float(c)))

            writer.write(annotate(frame, name, number, ids, boxes, trails, args.trail_length))
            number += 1

            if number % 25 == 0:
                print(f"  [{name}] {number}/{total if total > 0 else '?'} frames processed")

    finally:
        cap.release()
        if writer is not None:
            writer.release()
        del model
        gc.collect()

    return np.array(rows, dtype=float).reshape(-1, 7), number, time.time() - start


def load_gt_in_area(path, n_frames, width, height):
    """Filtered GT: processed frames only, and bees whose center is inside the cropped area
    (the model never sees the rest of the image)."""
    gt = filter_gt(load_mot(path))
    m = config.MARGINS
    cx, cy = gt["x"] + gt["w"] / 2, gt["y"] + gt["h"] / 2

    keep = (
        gt["frame"].between(1, n_frames)
        & (cx >= m["l"]) & (cx < width - m["r"])
        & (cy >= m["t"]) & (cy < height - m["b"])
    )
    return gt[keep].reset_index(drop=True)


def write_mot_positions(path, positions):
    """Positions in MOTChallenge format: frame, id, x, y, w, h, conf, -1, -1, -1."""
    path.parent.mkdir(parents=True, exist_ok=True)

    if len(positions) == 0:
        path.write_text("", encoding="utf-8")
        return

    output = np.column_stack((positions, -np.ones((len(positions), 3))))
    np.savetxt(path, output, delimiter=",", fmt="%d,%d,%.2f,%.2f,%.2f,%.2f,%.3f,%d,%d,%d")


def print_summary(results, has_gt, gt_file):
    print("\n" + "=" * 60)
    print("COMPARISON SUMMARY")
    print("=" * 60)

    if not has_gt:
        for r in results:
            print(f"{r['method']:<14} {r['n_frames']} frames in {r['duration_s']} s")
        print(f"\nTo get the metrics, put the ground truth here: {gt_file}")
        return

    print(f"{'method':<14}{'HOTA':>7}{'DetA':>7}{'AssA':>7}{'IDF1':>7}{'MOTA':>8}{'IDsw':>7}{'fps':>8}")
    for r in results:
        print(f"{r['method']:<14}{r['HOTA']:>7.2f}{r['DetA']:>7.2f}{r['AssA']:>7.2f}"
              f"{r['IDF1']:>7.2f}{r['MOTA']:>8.2f}{r['IDSW']:>7d}{r['frames_per_s']:>8}")


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--video", type=Path, default=config.VIDEO)
    ap.add_argument("--weights", type=Path, default=config.WEIGHTS["yolo26s_bee_v1"])
    ap.add_argument("--gt", type=Path, default=config.TRACKING_GT, help="ground truth in MOT format (optional)")
    ap.add_argument("--methods", nargs="+", default=list(METHODS), choices=list(METHODS))
    ap.add_argument("--clahe", action=argparse.BooleanOptionalAction, default=True,
                    help="CLAHE before detection (default: enabled)")
    ap.add_argument("--trail-length", type=int, default=60, help="recent positions drawn behind each bee")
    ap.add_argument("--max-images", type=int, default=None, help="limit the number of frames (quick test)")
    args = ap.parse_args()

    if not args.video.exists():
        raise FileNotFoundError(f"Video not found: {args.video}")
    check_weights(args.weights)

    folder = config.OUTPUT / "tracking"
    cap = cv2.VideoCapture(str(args.video))
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    has_gt = args.gt.exists()

    print("\n" + "=" * 60)
    print(f"Video: {args.video.name} ({width}x{height})")
    print(f"Model: {args.weights.name} | imgsz: {config.IMAGE_SIZE} | confidence: {config.CONF_THRESHOLD}")
    print(f"CLAHE before detection: {args.clahe} | methods: {', '.join(args.methods)}")
    print(f"Ground truth: {args.gt if has_gt else 'MISSING (metrics skipped)'}")
    print("=" * 60)

    results = []

    for name in args.methods:
        print(f"\n>>> Method: {name}")
        video_file = folder / "videos" / f"{name}.mp4"
        tracker_file = prepare_tracker_config(name, METHODS[name], folder / "trackers")

        try:
            positions, n_frames, duration = run_method(name, tracker_file, args, video_file)
        except Exception as e:
            print(f"  Method {name} failed and is skipped: {type(e).__name__}: {e}")
            continue

        pred_file = folder / "predictions" / f"{name}.txt"
        write_mot_positions(pred_file, positions)

        row = {"method": name, "n_frames": n_frames, "duration_s": round(duration, 1),
               "frames_per_s": round(n_frames / duration, 1) if duration > 0 else ""}

        if has_gt:
            gt = load_gt_in_area(args.gt, n_frames, width, height)
            print(f"  Evaluation: {len(gt)} ground-truth boxes, {len(positions)} predicted boxes")
            metrics = evaluate(gt, array_to_mot(positions), range(1, n_frames + 1))
            for key in ("HOTA", "DetA", "AssA", "IDF1", "MOTA"):
                row[key] = round(100 * metrics[key], 2)
            row.update({key: metrics[key] for key in ("IDSW", "n_ids_gt", "n_ids_pred")})

        results.append(row)
        print(f"  Video:     {video_file}\n  Positions: {pred_file}")

    if not results:
        print("\nNo method succeeded.")
        return

    csv_file = folder / "metrics.csv"
    write_csv(csv_file, results)
    print_summary(results, has_gt, args.gt)
    print(f"\nTable: {csv_file}")


if __name__ == "__main__":
    main()
