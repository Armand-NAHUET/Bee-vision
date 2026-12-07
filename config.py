"""Shared configuration for all scripts: paths and common parameters.

Paths are set with two environment variables (or by editing this file):
    VISION_DATA    data folder (datasets, weights, videos). Default: ./data
    VISION_OUTPUT  results folder (CSV, figures, videos). Default: ./output
"""

import os
from pathlib import Path

# --------------------------------------------------
# Paths
# --------------------------------------------------

DATA = Path(os.environ.get("VISION_DATA", "data"))
OUTPUT = Path(os.environ.get("VISION_OUTPUT", "output"))

# Full dataset: images/ + labels/
FULL_DATASET = DATA / "continuous_bee_dataset"

# Split dataset: training|val|test / images + labels
SPLIT_DATASET = DATA / "continuous_bee_dataset_training"

# Trained model weights
WEIGHTS = {
    "yolo26n_bee_v1": DATA / "models" / "yolo26n_bee_v1.pt",
    "yolo26s_bee_v1": DATA / "models" / "yolo26s_bee_v1.pt",
}

VIDEO = DATA / "videos" / "best_video.mp4"
TRACKING_GT = DATA / "gt" / "gt.txt"   # ground truth of the video (MOTChallenge format), optional

# --------------------------------------------------
# Shared parameters
# --------------------------------------------------

CLASS_NAMES = {0: "bee"}
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}

CONF_THRESHOLD = 0.25   # YOLO confidence threshold
IOU_THRESHOLD = 0.5     # minimum IoU for a detection to count as correct
IMAGE_SIZE = 1280       # imgsz: bees are small, a large size helps
CLIP_LIMIT = 2.0        # CLAHE parameter

# Crop margins in pixels, applied before any detection
# (set everything to 0 to work on the whole image)
MARGINS = dict(r=200, t=0, l=200, b=80)


def split_dirs(split):
    """Return (images dir, labels dir) of a split: training, val, test or full."""
    if split == "full":
        return FULL_DATASET / "images", FULL_DATASET / "labels"
    return SPLIT_DATASET / split / "images", SPLIT_DATASET / split / "labels"
