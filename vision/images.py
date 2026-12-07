"""Reading images and YOLO labels, cropping, preprocessing."""

from pathlib import Path

import cv2
import numpy as np

from config import IMAGE_EXTENSIONS


def list_images(folder, max_images=None):
    """Images of the folder, sorted by name. Raises an error if the folder is missing or empty."""
    folder = Path(folder)

    if not folder.is_dir():
        raise FileNotFoundError(f"Folder not found: {folder}")

    images = sorted(
        p for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    )

    if max_images is not None:
        images = images[:max_images]

    if not images:
        raise ValueError(f"No image found in: {folder}")

    return images


def read_image(path):
    """Read a BGR image; return None (with a warning) if it is unreadable."""
    img = cv2.imread(str(path))

    if img is None:
        print(f"Warning: cannot read image: {Path(path).name}")

    return img


# --------------------------------------------------
# YOLO labels
# --------------------------------------------------

def read_labels(file):
    """Read a YOLO label file and return an (n, 5) array: class, x, y, w, h.

    Coordinates are normalized between 0 and 1. Two formats are accepted:
      - detection: class x_center y_center width height
      - polygon:   class x1 y1 x2 y2 ... (converted to its bounding box)
    """
    file = Path(file)

    if not file.exists():
        raise FileNotFoundError(f"Missing label file: {file}")

    boxes = []

    for line in file.read_text(encoding="utf-8").splitlines():
        values = [float(v) for v in line.split()]

        if len(values) == 5:
            boxes.append(values)

        elif len(values) >= 7 and len(values) % 2 == 1:
            xs, ys = values[1::2], values[2::2]
            x_min, x_max, y_min, y_max = min(xs), max(xs), min(ys), max(ys)
            boxes.append([
                values[0],
                (x_min + x_max) / 2, (y_min + y_max) / 2,
                x_max - x_min, y_max - y_min,
            ])

    return np.array(boxes, dtype=float).reshape(-1, 5)


def write_labels(file, labels):
    """Write an (n, 5) array in YOLO detection format."""
    lines = (f"{int(c)} {x:.6f} {y:.6f} {w:.6f} {h:.6f}\n" for c, x, y, w, h in labels)
    Path(file).write_text("".join(lines), encoding="utf-8")


# --------------------------------------------------
# Cropping
# --------------------------------------------------

def crop(img, r=0, t=0, l=0, b=0):
    """Crop the image by r pixels on the right, t at the top, l on the left and b at the bottom."""
    h, w = img.shape[:2]
    new_w, new_h = w - l - r, h - t - b

    if new_w <= 0 or new_h <= 0:
        raise ValueError(f"Crop too large: negative dimensions ({new_w}x{new_h})")

    return img[t:t + new_h, l:l + new_w]


def adjust_labels(labels, w, h, r=0, t=0, l=0, b=0):
    """Recompute labels in the frame of the cropped image.

    w, h: dimensions of the image BEFORE cropping. Boxes that stick out are clipped
    at the edge; boxes entirely outside the cropped area are removed.
    """
    if len(labels) == 0:
        return labels

    new_w, new_h = w - l - r, h - t - b

    x1 = np.clip((labels[:, 1] - labels[:, 3] / 2) * w - l, 0, new_w)
    x2 = np.clip((labels[:, 1] + labels[:, 3] / 2) * w - l, 0, new_w)
    y1 = np.clip((labels[:, 2] - labels[:, 4] / 2) * h - t, 0, new_h)
    y2 = np.clip((labels[:, 2] + labels[:, 4] / 2) * h - t, 0, new_h)

    keep = (x2 > x1) & (y2 > y1)

    return np.column_stack((
        labels[:, 0],
        (x1 + x2) / 2 / new_w,
        (y1 + y2) / 2 / new_h,
        (x2 - x1) / new_w,
        (y2 - y1) / new_h,
    ))[keep]


# --------------------------------------------------
# Preprocessing (BGR image -> 3-channel BGR image, as YOLO expects)
# --------------------------------------------------

def to_grayscale(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    return cv2.cvtColor(gray, cv2.COLOR_GRAY2BGR)


def apply_clahe(img, clip_limit=2.0):
    """CLAHE (contrast-limited adaptive histogram equalization) on the grayscale image."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    clahe = cv2.createCLAHE(clipLimit=float(clip_limit), tileGridSize=(8, 8))
    return cv2.cvtColor(clahe.apply(gray), cv2.COLOR_GRAY2BGR)


PREPROCESSING = {
    "original": lambda img, clip_limit=2.0: img,
    "gray": lambda img, clip_limit=2.0: to_grayscale(img),
    "clahe": apply_clahe,
}
