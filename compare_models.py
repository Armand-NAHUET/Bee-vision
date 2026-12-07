"""Compare several YOLO models on an annotated image set.

For each model: TP, FP, FN, precision, recall and F1 over the whole set (CSV + summary),
then figures of the first images with labels (green) and predictions (red).

The models to compare are described in MODELS below. Each entry accepts:
    weights        path or name of the weights
    imgsz          image size (the value used when THIS model was trained)
    ignore_class   True for a COCO model that does not know "bee": any detection that
                   overlaps a bee well enough then counts as correct
    preprocessing  "original", "gray" or "clahe": applied before detection

Examples:
    python compare_models.py                        # test split, all models
    python compare_models.py --split val --max-images 10 --show
"""

import argparse

import cv2
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from ultralytics import YOLO

import config
from vision.detection import compare, precision_recall_f1, predict, prediction_to_array
from vision.files import check_weights, write_csv
from vision.images import (PREPROCESSING, adjust_labels, crop, list_images, read_image,
                           read_labels)

MODELS = {
    "base": dict(weights="yolo26n.pt", ignore_class=True),
    "yolo26n_bee_v1": dict(weights=config.WEIGHTS["yolo26n_bee_v1"]),
    "yolo26s_bee_v1": dict(weights=config.WEIGHTS["yolo26s_bee_v1"]),
    # Example: same model with and without CLAHE
    # "yolo26s_bee_v1_clahe": dict(weights=config.WEIGHTS["yolo26s_bee_v1"], preprocessing="clahe"),
}


def with_defaults(cfg):
    """Default values of a MODELS entry."""
    return {"imgsz": config.IMAGE_SIZE, "ignore_class": False, "preprocessing": "original", **cfg}


# --------------------------------------------------
# Evaluation
# --------------------------------------------------

def evaluate(models, images, labels_dir, n_shown):
    """Return (one result row per image and per model, images kept for display)."""
    results, shown = [], []

    for i, path in enumerate(images, start=1):
        img = read_image(path)
        if img is None:
            continue

        labels = read_labels(labels_dir / (path.stem + ".txt"))
        h0, w0 = img.shape[:2]
        img = crop(img, **config.MARGINS)
        labels = adjust_labels(labels, w0, h0, **config.MARGINS)

        predictions = {}

        for name, cfg in models.items():
            model_img = PREPROCESSING[cfg["preprocessing"]](img, config.CLIP_LIMIT)
            result = predict(cfg["model"], model_img, config.CONF_THRESHOLD, cfg["imgsz"])
            pred = prediction_to_array(result)
            tp, fp, fn = compare(pred, labels, config.IOU_THRESHOLD, cfg["ignore_class"])
            precision, recall, f1 = precision_recall_f1(tp, fp, fn)

            predictions[name] = (model_img, result)
            results.append({
                "model": name, "image": path.name,
                "n_labels": len(labels), "n_predictions": len(pred),
                "TP": tp, "FP": fp, "FN": fn,
                "precision": precision, "recall": recall, "F1": f1,
            })

        if len(shown) < n_shown:
            shown.append((path, labels, predictions))

        if i % 10 == 0 or i == len(images):
            print(f"  {i}/{len(images)} images processed")

    if not results:
        raise ValueError("No image could be evaluated.")

    return results, shown


def totals_by_model(results, names):
    """Sum of TP / FP / FN per model, then overall precision, recall and F1."""
    totals = {}

    for name in names:
        rows = [r for r in results if r["model"] == name]
        tp, fp, fn = (sum(r[k] for r in rows) for k in ("TP", "FP", "FN"))
        precision, recall, f1 = precision_recall_f1(tp, fp, fn)
        totals[name] = dict(images=len(rows), TP=tp, FP=fp, FN=fn,
                            precision=precision, recall=recall, F1=f1)

    return totals


def print_summary(totals):
    reference, *others = totals
    first = totals[reference]

    print("\n" + "=" * 60)
    print("OVERALL RESULTS")
    print("=" * 60)
    print(f"Annotated bees (in the evaluated area): {first['TP'] + first['FN']}\n")
    print(f"{'model':<22}{'images':>8}{'TP':>8}{'FP':>8}{'FN':>8}{'precision':>11}{'recall':>9}{'F1':>8}")

    for name, g in totals.items():
        print(f"{name:<22}{g['images']:>8}{g['TP']:>8}{g['FP']:>8}{g['FN']:>8}"
              f"{g['precision']:>11.3f}{g['recall']:>9.3f}{g['F1']:>8.3f}")

    for name in others:
        print(f"\n{name} - {reference}:")
        for key in ("precision", "recall", "F1"):
            print(f"  {key:<10}: {totals[name][key] - first[key]:+.3f}")

    print(f"\nBest F1: {max(totals, key=lambda n: totals[n]['F1'])}")


# --------------------------------------------------
# Display: labels (green) and predictions (red), one panel per model
# --------------------------------------------------

def plot(path, labels, predictions, models, with_text):
    h, w = next(iter(predictions.values()))[0].shape[:2]
    fig, axes = plt.subplots(1, len(models), figsize=(7 * len(models), 6), squeeze=False)
    fig.suptitle(path.name)

    for ax, (name, cfg) in zip(axes[0], models.items()):
        img, result = predictions[name]
        ax.imshow(cv2.cvtColor(img, cv2.COLOR_BGR2RGB))   # Matplotlib: RGB, OpenCV: BGR

        for _, x, y, bw, bh in labels:   # normalized labels -> pixels
            ax.add_patch(Rectangle(((x - bw / 2) * w, (y - bh / 2) * h), bw * w, bh * h,
                                   fill=False, edgecolor="lime", linewidth=0.8))

        n_pred = 0
        if result.boxes is not None and len(result.boxes) > 0:
            boxes = zip(result.boxes.xyxy.cpu().numpy(),
                        result.boxes.cls.cpu().numpy(),
                        result.boxes.conf.cpu().numpy())
            for (x1, y1, x2, y2), cls, conf in boxes:
                ax.add_patch(Rectangle((x1, y1), x2 - x1, y2 - y1,
                                       fill=False, edgecolor="red", linewidth=1.5))
                if with_text:
                    ax.text(x1, y1, f"{cfg['model'].names[int(cls)]} {conf:.2f}",
                            color="red", fontsize=7, va="bottom")
                n_pred += 1

        ax.set_title(f"{name}: {len(labels)} labels (green), {n_pred} predictions (red)")
        ax.axis("off")

    plt.tight_layout()
    return fig


# --------------------------------------------------
# Main program
# --------------------------------------------------

def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--split", default="test", choices=["test", "val", "training", "full"],
                    help="evaluated split (default: test, use it only for the final evaluation)")
    ap.add_argument("--max-images", type=int, default=None, help="limit the number of images (quick test)")
    ap.add_argument("--n-figures", type=int, default=5, help="number of images saved as figures")
    ap.add_argument("--no-text", action="store_true", help="figures without class or confidence")
    ap.add_argument("--show", action="store_true", help="open the figures on screen")
    args = ap.parse_args()

    images_dir, labels_dir = config.split_dirs(args.split)
    images = list_images(images_dir, args.max_images)
    models = {name: with_defaults(cfg) for name, cfg in MODELS.items()}

    for cfg in models.values():
        check_weights(cfg["weights"])
        cfg["model"] = YOLO(str(cfg["weights"]))

    print("\n" + "=" * 60)
    print("COMPARISON: " + " vs ".join(models))
    print(f"Split {args.split}: {len(images)} images | confidence {config.CONF_THRESHOLD} | "
          f"IoU {config.IOU_THRESHOLD} | margins {config.MARGINS}")
    for name, cfg in models.items():
        print(f"  {name}: {cfg['weights']} (imgsz {cfg['imgsz']}, {cfg['preprocessing']})")
    print("=" * 60)

    results, shown = evaluate(models, images, labels_dir, args.n_figures)

    csv_file = config.OUTPUT / f"comparison_{'_vs_'.join(models)}_{args.split}.csv"
    write_csv(csv_file, results)

    print_summary(totals_by_model(results, models))
    print(f"\nCSV saved: {csv_file}")

    figures_dir = config.OUTPUT / "visual_comparisons"
    figures_dir.mkdir(parents=True, exist_ok=True)
    for path, labels, predictions in shown:
        fig = plot(path, labels, predictions, models, not args.no_text)
        fig.savefig(figures_dir / f"{path.stem}.png", dpi=150)
        if not args.show:
            plt.close(fig)
    print(f"Figures saved in: {figures_dir}")

    if args.show:
        plt.show()


if __name__ == "__main__":
    main()
