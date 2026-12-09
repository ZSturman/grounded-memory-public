"""Class-agnostic discovery for still photos using a single SAM image encoding."""

from dataclasses import dataclass

import cv2
import numpy as np


@dataclass
class Mask:
    score: float
    box: tuple[int, int, int, int]
    pixels: np.ndarray
    area: int
    quality: float = 0
    stability: float = 0

    def iou(self, other):
        x, y, w, h = self.box
        ox, oy, ow, oh = other.box
        left, right = max(x, ox), min(x + w, ox + ow)
        top, bottom = max(y, oy), min(y + h, oy + oh)
        if left >= right or top >= bottom:
            return 0.0
        shared = np.count_nonzero(
            self.pixels[top - y : bottom - y, left - x : right - x]
            & other.pixels[top - oy : bottom - oy, left - ox : right - ox]
        )
        return shared / (self.area + other.area - shared)


def edge_seeds(gray, salience, grid, limit=15):
    """Offer extra points inside closed edge groups, spread across the photo."""
    h, w = gray.shape
    edges = cv2.Canny(gray, 40, 110)
    closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours, _ = cv2.findContours(closed, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    ranked = []
    for contour in contours:
        x, y, bw, bh = cv2.boundingRect(contour)
        fraction = cv2.contourArea(contour) / gray.size
        if not 0.0007 <= fraction <= 0.20 or min(bw, bh) < 5:
            continue
        score = salience[y : y + bh, x : x + bw].mean() + 0.25 * fraction * gray.size / (bw * bh)
        ranked.append((score, contour, (x, y, bw, bh)))

    seeds = []
    occupied = set()
    for _, contour, (x, y, bw, bh) in sorted(ranked, key=lambda entry: entry[0], reverse=True):
        # An inscribed point remains in the region even for concave outlines.
        tile = (int(5 * (x + bw / 2) / w), int(5 * (y + bh / 2) / h))
        if tile in occupied:
            continue
        local = np.zeros((bh + 2, bw + 2), np.uint8)
        cv2.drawContours(local, [contour - (x - 1, y - 1)], -1, 1, cv2.FILLED)
        _, _, _, (px, py) = cv2.minMaxLoc(cv2.distanceTransform(local, cv2.DIST_L2, 3))
        point = (x + px - 1, y + py - 1)
        if any((point[0] - gx) ** 2 + (point[1] - gy) ** 2 < (0.025 * min(w, h)) ** 2 for gx, gy in grid):
            continue
        seeds.append(point)
        occupied.add(tile)
        if len(seeds) == limit:
            break
    return seeds


def recovery_seeds(gray, represented):
    """Find small closed edges without a similarly sized mask at their interior point."""
    height, width = gray.shape
    seeds = []
    for low, high in ((25, 70), (45, 120)):
        edges = cv2.Canny(gray, low, high)
        closed = cv2.morphologyEx(edges, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        contours, _ = cv2.findContours(closed, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for contour in contours:
            x, y, w, h = cv2.boundingRect(contour)
            area = cv2.contourArea(contour)
            fill = area / (w * h)
            if not 0.00022 <= area / gray.size <= 0.018 or min(w, h) < 5 or fill < 0.30:
                continue
            local = np.zeros((h + 2, w + 2), np.uint8)
            cv2.drawContours(local, [contour - (x - 1, y - 1)], -1, 1, cv2.FILLED)
            _, radius, _, (px, py) = cv2.minMaxLoc(cv2.distanceTransform(local, cv2.DIST_L2, 3))
            px, py = x + px - 1, y + py - 1
            if any(covers_seed(mask, px, py, area) for mask in represented):
                continue
            score = 0.45 * fill + 0.30 * radius / max(w, h) + 0.25 * min(radius / 5, 1)
            seeds.append((score, px, py))
    selected = []
    minimum_distance = (0.018 * min(height, width)) ** 2
    for _, x, y in sorted(seeds, reverse=True):
        if all((x - sx) ** 2 + (y - sy) ** 2 >= minimum_distance for sx, sy in selected):
            selected.append((x, y))
            if len(selected) == 32:
                break
    return selected


def covers_seed(mask, x, y, area):
    left, top, width, height = mask.box
    return (0.35 * area < mask.area < 2 * area
            and left <= x < left + width and top <= y < top + height
            and mask.pixels[y - top, x - left])


def candidates_from_prompts(
    predictor, gray, salience, contours, *, trace=None, minimum_area=0.0012, recovery_points=None,
):
    """Discover small and overlapping objects with bounded point prompts."""
    h, w = gray.shape
    recovery = recovery_points is not None
    if recovery:
        points = recovery_points
        minimum_area = 0.00025
    else:
        lattice = np.linspace(0.08, 0.92, 7)
        grid = [(x * w, y * h) for y in lattice for x in lattice]
        points = grid + edge_seeds(gray, salience, grid)
    points = np.asarray(points, np.float32).reshape(-1, 1, 2)
    maximum_area = 0.022 if recovery else 0.72
    minimum_quality = 0.60 if recovery else 0.63
    minimum_stability = 0.75 if recovery else 0.77
    candidates = []

    def collect(masks, confidence):
        for logits, quality in zip(masks.reshape(-1, h, w), confidence.ravel()):
            fg = (logits > 0).astype(np.uint8)
            if trace:
                trace("raw", fg)
            area = cv2.countNonZero(fg)
            fraction = area / gray.size
            if quality < minimum_quality or not minimum_area <= fraction <= maximum_area:
                continue
            stability = np.count_nonzero(logits > 1) / np.count_nonzero(logits > -1)
            if stability < minimum_stability:
                continue
            x, y, bw, bh = cv2.boundingRect(fg)
            pixels = fg[y : y + bh, x : x + bw]
            # Drop disconnected specks while keeping visible pieces of a partially obscured object.
            n, components, stats, _ = cv2.connectedComponentsWithStats(pixels)
            if n > 2:
                sizes = stats[1:, cv2.CC_STAT_AREA]
                keep = np.r_[False, sizes >= max(5, 0.08 * sizes.max())]
                pixels = keep[components].astype(np.uint8)
                dx, dy, bw, bh = cv2.boundingRect(pixels)
                x, y = x + dx, y + dy
                pixels = pixels[dy : dy + bh, dx : dx + bw]
                area = cv2.countNonZero(pixels)
            if not area:
                continue
            inside = pixels.astype(bool)
            distance = np.hypot((x + bw / 2) / w - 0.5, (y + bh / 2) / h - 0.5)
            borders = sum((x <= 1, y <= 1, x + bw >= w - 1, y + bh >= h - 1))
            score = (
                0.55 * quality
                + 0.20 * stability
                + 0.15 * salience[y : y + bh, x : x + bw][inside].mean()
                + 0.15 * min(1, area / (0.10 * gray.size))
                - 0.35 * distance
                - 0.12 * borders
            )
            candidates.append(Mask(float(score), (x, y, bw, bh), inside, area, float(quality), stability))
            if trace:
                trace("eligible", inside, (x, y))

    for start in range(0, len(points), 5):
        batch = points[start : start + 5]
        masks, scores, _ = predictor.predict(
            point_coords=batch, point_labels=np.ones(batch.shape[:2]), return_logits=True
        )
        collect(masks, scores)
    if contours:
        boxes = np.array([[x, y, x + bw, y + bh] for _, (x, y, bw, bh) in contours])
        masks, scores, _ = predictor.predict(box=boxes, multimask_output=False, return_logits=True)
        collect(masks, scores)
    return candidates


def recover_small_masks(predictor, gray, salience, represented, trace=None):
    points = recovery_seeds(gray, represented)

    def raw_trace(stage, pixels, origin=(0, 0)):
        if stage == "raw":
            trace(stage, pixels, origin)

    candidates = candidates_from_prompts(
        predictor, gray, salience, (), trace=raw_trace if trace else None, recovery_points=points,
    )
    distinct = []
    for candidate in sorted(candidates, key=lambda mask: mask.score, reverse=True):
        if any(candidate.iou(other) >= 0.72 for other in represented) or any(
            candidate.iou(other) >= 0.72 for other in distinct
        ):
            continue
        distinct.append(candidate)
        if trace:
            trace("eligible", candidate.pixels, candidate.box[:2])
    return distinct


def photograph_masks(predictor, gray, salience, contours, limit=3, *, trace=None):
    candidates = candidates_from_prompts(predictor, gray, salience, contours, trace=trace)
    return choose_masks(candidates, gray.shape, limit)


def choose_masks(candidates, shape, limit):
    chosen = []
    for candidate in sorted(candidates, key=lambda entry: entry.score, reverse=True):
        if any(candidate.iou(other) > 0.65 for other in chosen):
            continue
        chosen.append(candidate)
        if len(chosen) == limit:
            break
    result = []
    for candidate in chosen:
        x, y, bw, bh = candidate.box
        full = np.zeros(shape, bool)
        full[y : y + bh, x : x + bw] = candidate.pixels
        result.append((candidate.score, candidate.box, full))
    return result
