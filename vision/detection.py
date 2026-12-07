"""Detection evaluation: IoU, matching predictions to labels, precision, recall, F1."""

import numpy as np

EPS = np.finfo(float).eps


# --------------------------------------------------
# Boxes and IoU
# --------------------------------------------------

def center_to_xyxy(boxes):
    """(n, 4) [x_center, y_center, width, height] -> [x1, y1, x2, y2]."""
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
    half = boxes[:, 2:] / 2
    return np.hstack((boxes[:, :2] - half, boxes[:, :2] + half))


def corner_to_xyxy(boxes):
    """(n, 4) [x, y, width, height] (top-left corner, MOT format) -> [x1, y1, x2, y2]."""
    boxes = np.asarray(boxes, dtype=float).reshape(-1, 4)
    return np.hstack((boxes[:, :2], boxes[:, :2] + boxes[:, 2:]))


def iou_matrix(a, b):
    """IoU between two sets of [x1, y1, x2, y2] boxes: (n, 4) x (m, 4) -> (n, m)."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))

    x1 = np.maximum(a[:, None, 0], b[None, :, 0])
    y1 = np.maximum(a[:, None, 1], b[None, :, 1])
    x2 = np.minimum(a[:, None, 2], b[None, :, 2])
    y2 = np.minimum(a[:, None, 3], b[None, :, 3])

    inter = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    union = area_a[:, None] + area_b[None, :] - inter

    return inter / np.maximum(union, EPS)


# --------------------------------------------------
# YOLO predictions
# --------------------------------------------------

def predict(model, img, conf, imgsz, device=None):
    """Run a YOLO detection on one image and return the Ultralytics result."""
    return model.predict(source=img, conf=conf, imgsz=imgsz, device=device, verbose=False)[0]


def prediction_to_array(result):
    """Columns: x, y, width, height (normalized), class, confidence."""
    if result.boxes is None or len(result.boxes) == 0:
        return np.empty((0, 6), dtype=float)

    boxes = result.boxes
    return np.column_stack((
        boxes.xywhn.cpu().numpy(),
        boxes.cls.cpu().numpy(),
        boxes.conf.cpu().numpy(),
    ))


# --------------------------------------------------
# Matching predictions to labels
# --------------------------------------------------

def compare(predictions, labels, iou_threshold=0.5, ignore_class=False):
    """Count TP, FP, FN for one image.

    predictions: (n, 6) = x, y, w, h, class, confidence (normalized, see prediction_to_array)
    labels:      (m, 5) = class, x, y, w, h (normalized, see read_labels)

    Predictions are processed by decreasing confidence; each one is matched to the free
    label with the best IoU.
      TP: IoU >= threshold (and same class, unless ignore_class)
      FP: prediction without a matching label
      FN: label without a matching prediction
    ignore_class is for the base model (COCO classes), which does not know "bee":
    any detection that overlaps a bee well enough then counts as correct.
    """
    iou = iou_matrix(
        center_to_xyxy(predictions[:, :4]),
        center_to_xyxy(labels[:, 1:5]),
    )

    if not ignore_class:
        same_class = predictions[:, 4].astype(int)[:, None] == labels[:, 0].astype(int)[None, :]
        iou = np.where(same_class, iou, 0.0)

    label_free = np.ones(len(labels), dtype=bool)
    tp = 0

    for idx in np.argsort(-predictions[:, 5]):
        candidates = np.where(label_free, iou[idx], 0.0)

        if len(candidates) == 0:
            continue

        j = int(np.argmax(candidates))

        if candidates[j] > 0 and candidates[j] >= iou_threshold:
            label_free[j] = False
            tp += 1

    fp = len(predictions) - tp
    fn = len(labels) - tp

    return tp, fp, fn


def precision_recall_f1(tp, fp, fn):
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1
