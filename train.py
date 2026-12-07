"""Train a YOLO model on bees, then evaluate it on the test split.

Examples:
    python train.py                                         # yolo26n, 50 epochs
    python train.py --weights yolo26s.pt --batch 4 --name yolo26s_bee_v1
"""

import argparse
from pathlib import Path

from ultralytics import YOLO

import config


def write_yaml(dataset_dir):
    """Write data.yaml at the root of the split dataset (training / val / test)."""
    file = dataset_dir / "data.yaml"
    names = "".join(f"  {k}: {v}\n" for k, v in config.CLASS_NAMES.items())

    file.write_text(
        f'path: "{dataset_dir.resolve().as_posix()}"\n'
        "train: training/images\n"
        "val: val/images\n"
        "test: test/images\n"
        f"names:\n{names}",
        encoding="utf-8",
    )
    return file


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--weights", default="yolo26n.pt", help="starting weights (default: yolo26n.pt)")
    ap.add_argument("--name", default=None,
                    help="run name (output folder). Default: <weights name>_bee_v1, e.g. yolo26s_bee_v1")
    ap.add_argument("--epochs", type=int, default=50)
    ap.add_argument("--batch", type=int, default=8,
                    help="lower to 4 or 2 on out-of-memory errors (the small model needs more)")
    ap.add_argument("--imgsz", type=int, default=config.IMAGE_SIZE)
    args = ap.parse_args()

    name = args.name or f"{Path(args.weights).stem}_bee_v1"
    yaml_file = write_yaml(config.SPLIT_DATASET)
    model = YOLO(args.weights)

    model.train(
        data=str(yaml_file),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        project=str((config.SPLIT_DATASET / "runs").resolve()),
        name=name,
    )

    metrics = model.val(data=str(yaml_file), split="test", imgsz=args.imgsz)
    print("mAP50    :", metrics.box.map50)
    print("mAP50-95 :", metrics.box.map)


if __name__ == "__main__":   # required on Windows (multiprocessing)
    main()
