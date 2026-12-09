"""Optional YOLOX-Nano boxes for SAM. Detector classes are discarded."""

from functools import lru_cache

import cv2
import numpy as np

SIDE = 416
STRIDES = (8, 16, 32)
CELLS = [np.arange(SIDE // stride) for stride in STRIDES]
GRID = np.concatenate([np.stack(np.meshgrid(cells, cells), axis=-1).reshape(-1, 2) for cells in CELLS])
SCALES = np.concatenate([np.full((cells.size**2, 1), stride) for cells, stride in zip(CELLS, STRIDES)])


@lru_cache(maxsize=1)
def _load_model(path):
    return cv2.dnn.readNetFromONNX(path)


def boxes(image, model_path, limit=3):
    """Return ranked (xyxy, score) prompts using the official 416 px ONNX export."""
    h, w = image.shape[:2]
    scale = SIDE / max(h, w)
    width, height = max(1, round(w * scale)), max(1, round(h * scale))
    padded = np.full((SIDE, SIDE, 3), 114, np.uint8)
    padded[:height, :width] = cv2.resize(image, (width, height))
    net = _load_model(model_path)
    net.setInput(cv2.dnn.blobFromImage(padded))
    output = net.forward()
    if output.shape != (1, len(GRID), 85) or not np.isfinite(output).all():
        raise ValueError("Expected the official YOLOX-Nano 416 px ONNX checkpoint")
    output = output[0]
    centres = (output[:, :2] + GRID) * SCALES / scale
    sizes = np.exp(np.clip(output[:, 2:4], -15, 15)) * SCALES / scale
    top_left = np.clip(centres - sizes / 2, [0, 0], [w, h])
    bottom_right = np.clip(centres + sizes / 2, [0, 0], [w, h])
    extents = bottom_right - top_left
    # Use the largest probability only for ranking, without naming or storing its category.
    scores = output[:, 4] * output[:, 5:].max(axis=1)
    valid = (extents >= 2).all(axis=1)
    top_left, bottom_right, scores = top_left[valid], bottom_right[valid], scores[valid]
    if not len(scores):
        return []
    xywh = np.column_stack((top_left, extents[valid]))
    keep = cv2.dnn.NMSBoxes(xywh.tolist(), scores.tolist(), 0.14, 0.55)
    indices = np.asarray(keep).reshape(-1)
    return [(np.r_[top_left[i], bottom_right[i]], float(scores[i])) for i in indices[:limit]]


def tiled_boxes(detail, shape, model_path, existing, limit=8):
    """Find small objects with four overlapping detector crops, mapped to the SAM frame."""
    height, width = detail.shape[:2]
    crop_w, crop_h = max(1, round(width * 0.62)), max(1, round(height * 0.62))
    if min(crop_w, crop_h) < 16:
        return []
    scale = np.array([shape[1] / width, shape[0] / height] * 2)
    candidates = []
    for top in (0, height - crop_h):
        for left in (0, width - crop_w):
            crop = detail[top : top + crop_h, left : left + crop_w]
            for (x1, y1, x2, y2), score in boxes(crop, model_path, limit=8):
                # A different overlapping crop can see the entire object at an internal seam.
                if ((left and x1 <= 2) or (top and y1 <= 2)
                        or (left + crop_w < width and x2 >= crop_w - 2)
                        or (top + crop_h < height and y2 >= crop_h - 2)):
                    continue
                area = (x2 - x1) * (y2 - y1) / (width * height)
                if 0.0003 <= area <= 0.045:
                    box = np.array([x1 + left, y1 + top, x2 + left, y2 + top]) * scale
                    candidates.append((box, score))
    chosen = []
    for box, score in sorted(candidates, key=lambda item: item[1], reverse=True):
        if any(box_iou(box, other) > 0.55 for other, _ in (*existing, *chosen)):
            continue
        chosen.append((box, score))
        if len(chosen) == limit:
            break
    return chosen


def box_iou(first, second):
    a, b = np.split(first, 2)
    c, d = np.split(second, 2)
    intersection = np.maximum(0, np.minimum(b, d) - np.maximum(a, c)).prod()
    return intersection / ((b - a).prod() + (d - c).prod() - intersection)
