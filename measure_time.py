"""Measure the execution time of each YOLO model, image by image.

Two times are recorded:
  - the total time around model.predict
  - the Ultralytics breakdown: preprocessing / inference / postprocessing
Reading the image from disk and cropping are NOT counted. Parameters (imgsz, confidence,
margins) are those of the evaluation, so that times are comparable.

Example:
    python measure_time.py --split test --passes 3
"""

import argparse
import time

import numpy as np
import torch
from ultralytics import YOLO

import config
from vision.detection import predict
from vision.files import check_weights, write_csv
from vision.images import crop, list_images, read_image

MODELS = {
    "yolo26n_bee_v1": dict(weights=config.WEIGHTS["yolo26n_bee_v1"], imgsz=1280),
    "yolo26s_bee_v1": dict(weights=config.WEIGHTS["yolo26s_bee_v1"], imgsz=1280),
}


def synchronize():
    """On GPU, wait for the computations to finish so the timer does not stop too early."""
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def load(path):
    """Read and crop the image (outside the timer)."""
    img = read_image(path)
    return None if img is None else crop(img, **config.MARGINS)


def measure(name, model, imgsz, images, args):
    """Return one row per image and per pass, with times in ms."""
    def detect(img):
        return predict(model, img, config.CONF_THRESHOLD, imgsz, device=args.device)

    # The very first prediction is much slower (GPU initialization): warm up
    warmup_img = next((img for img in map(load, images) if img is not None), None)
    if warmup_img is None:
        raise ValueError("No readable image for the warm-up.")
    for _ in range(args.warmup):
        detect(warmup_img)

    rows = []
    total = args.passes * len(images)

    for pass_number in range(1, args.passes + 1):
        for path in images:
            img = load(path)
            if img is None:
                continue

            synchronize()
            start = time.perf_counter()
            result = detect(img)
            synchronize()
            total_ms = (time.perf_counter() - start) * 1000

            rows.append({
                "model": name, "pass": pass_number, "image": path.name,
                "n_predictions": 0 if result.boxes is None else len(result.boxes),
                "preprocess_ms": result.speed["preprocess"],
                "inference_ms": result.speed["inference"],
                "postprocess_ms": result.speed["postprocess"],
                "total_ms": total_ms,
            })

            if len(rows) % 10 == 0 or len(rows) == total:
                print(f"  {name}: {len(rows)}/{total}")

    return rows


def summarize(name, rows):
    total = np.array([r["total_ms"] for r in rows])
    return {
        "model": name,
        "n_measures": len(rows),
        "preprocess_mean_ms": np.mean([r["preprocess_ms"] for r in rows]),
        "inference_mean_ms": np.mean([r["inference_ms"] for r in rows]),
        "postprocess_mean_ms": np.mean([r["postprocess_ms"] for r in rows]),
        "total_mean_ms": total.mean(),
        "total_median_ms": np.median(total),
        "total_std_ms": total.std(),
        "total_min_ms": total.min(),
        "total_max_ms": total.max(),
        "images_per_second": 1000 / total.mean(),
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="test", choices=["test", "val", "training", "full"])
    ap.add_argument("--max-images", type=int, default=None, help="limit the number of images (quick test)")
    ap.add_argument("--passes", type=int, default=1, help="full passes over the split (more = more stable mean)")
    ap.add_argument("--warmup", type=int, default=5, help="dummy predictions before measuring")
    ap.add_argument("--device", default=None, help="default: GPU if available; 'cpu' or 0 to force")
    args = ap.parse_args()

    images = list_images(config.split_dirs(args.split)[0], args.max_images)

    for cfg in MODELS.values():
        check_weights(cfg["weights"])

    hardware = f"GPU: {torch.cuda.get_device_name(0)}" if torch.cuda.is_available() else "CPU (no CUDA GPU detected)"
    print("\n" + "=" * 60)
    print("EXECUTION TIME: " + " vs ".join(MODELS))
    print(f"Split {args.split}: {len(images)} images, {args.passes} pass(es) | hardware: {hardware}")
    print("=" * 60)

    details, summary = [], []

    for name, cfg in MODELS.items():
        print(f"\nModel {name} (imgsz = {cfg['imgsz']})")
        rows = measure(name, YOLO(str(cfg["weights"])), cfg["imgsz"], images, args)
        details += rows
        summary.append(summarize(name, rows))

    print("\n" + "=" * 60)
    print("RESULTS (time per image, in ms)")
    print("=" * 60)
    print(f"{'model':<22}{'preproc.':>10}{'inference':>11}{'postproc.':>11}"
          f"{'total mean':>12}{'median':>9}{'std':>8}{'img/s':>8}")
    for r in summary:
        print(f"{r['model']:<22}{r['preprocess_mean_ms']:>10.1f}{r['inference_mean_ms']:>11.1f}"
              f"{r['postprocess_mean_ms']:>11.1f}{r['total_mean_ms']:>12.1f}{r['total_median_ms']:>9.1f}"
              f"{r['total_std_ms']:>8.1f}{r['images_per_second']:>8.2f}")

    reference, *others = summary
    for r in others:
        diff = r["total_mean_ms"] - reference["total_mean_ms"]
        print(f"\n{r['model']} - {reference['model']}: {diff:+.1f} ms per image "
              f"({diff / reference['total_mean_ms'] * 100:+.1f} %)")

    suffix = f"{'_vs_'.join(MODELS)}_{args.split}"
    write_csv(config.OUTPUT / f"time_per_image_{suffix}.csv", details)
    write_csv(config.OUTPUT / f"time_summary_{suffix}.csv", summary)
    print(f"\nCSV files saved in: {config.OUTPUT}")


if __name__ == "__main__":
    main()
