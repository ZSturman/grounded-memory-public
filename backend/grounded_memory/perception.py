"""Independent worker: pixels -> regions/features. No semantic vocabulary."""

import hashlib
import os
from pathlib import Path

import cv2
import numpy as np

from .photo_discovery import Mask, candidates_from_prompts, choose_masks, photograph_masks, recover_small_masks
from .proposal_ranking import SIGNATURE_VERSION, PhotoMeasurements, describe, preference_for, ranked
from .spatial import camera_from, world_extent
from .vendor.attention_maps import compute_color_saliency, compute_contrast

_encoder = None
_segmenter = None
PHOTO_INVENTORY_LIMIT = 12
WIDE_PHOTO_INVENTORY_LIMIT = 20


def features(rgb):
    vector, encoder, _ = _encode(rgb)
    return vector, encoder


def _foreground_pool(mask, tokens, resized_edge, crop_shape, patch_size):
    """Map the outline through DINO's resize and center crop, then weight its patch tokens."""
    height, width = mask.shape
    scale = resized_edge / min(height, width)
    resized_height, resized_width = int(height * scale), int(width * scale)
    crop_height, crop_width = crop_shape
    left, top = (resized_width - crop_width) // 2, (resized_height - crop_height) // 2
    x = (np.arange(crop_width, dtype=np.float32) + left + 0.5) * (width / resized_width) - 0.5
    y = (np.arange(crop_height, dtype=np.float32) + top + 0.5) * (height / resized_height) - 0.5
    x, y = np.meshgrid(x, y)
    aligned = cv2.remap(mask.astype(np.float32), x, y, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)
    weights = cv2.resize(aligned, (crop_width // patch_size, crop_height // patch_size),
                         interpolation=cv2.INTER_AREA).reshape(-1)
    if len(weights) != len(tokens) or not weights.any():
        return None
    vector = weights @ tokens
    return (vector / (np.linalg.norm(vector) + 1e-8)).tolist()


def _encode(rgb, foreground=None):
    global _encoder
    try:
        import torch
        from transformers import AutoImageProcessor, AutoModel

        if _encoder is None:
            device = "mps" if torch.backends.mps.is_available() else "cpu"
            _encoder = (
                AutoImageProcessor.from_pretrained("facebook/dinov2-small", local_files_only=True),
                AutoModel.from_pretrained("facebook/dinov2-small", local_files_only=True).to(device).eval(),
                device,
            )
        processor, model, device = _encoder
        with torch.inference_mode():
            inputs = {k: v.to(device) for k, v in processor(images=rgb, return_tensors="pt").items()}
            hidden = model(**inputs).last_hidden_state[0]
            v = hidden[0].cpu().numpy()
            pooled = None
            if foreground is not None:
                pooled = _foreground_pool(foreground, hidden[1:].cpu().numpy(), processor.size["shortest_edge"],
                                          inputs["pixel_values"].shape[-2:], model.config.patch_size)
        revision = getattr(model.config, "_commit_hash", None) or "local"
        return (v / (np.linalg.norm(v) + 1e-8)).tolist(), "dinov2-small:" + revision, pooled
    except (ImportError, OSError, RuntimeError) as e:
        if isinstance(e, RuntimeError) and _encoder is not None and _encoder[2] == "mps":
            _encoder = (_encoder[0], _encoder[1].to("cpu"), "cpu")
            return _encode(rgb, foreground)
        # A visible diagnostic fallback; never fabricate model features or object names.
        hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        v = cv2.calcHist([hsv], [0, 1], None, [16, 8], [0, 180, 0, 256]).flatten()
        return (v / (np.linalg.norm(v) + 1e-8)).tolist(), "color-histogram-v1 (DINO unavailable: " + type(
            e
        ).__name__ + ")", None


def overlap(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    return ix * iy / (aw * ah + bw * bh - ix * iy)


def propose(gray, salience, motion, limit=3):
    """Object-sized, mostly central, non-overlapping boxes from nested edge contours.

    Observed on a phone: outer contours merged whole shelves into one box, while slivers touching
    the frame edge outranked the object in the middle of the view.
    """
    h, w = gray.shape
    edges = cv2.dilate(cv2.Canny(gray, 40, 110), np.ones((5, 5), np.uint8))
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    scored = []
    for contour in contours:
        x, y, bw, bh = cv2.boundingRect(contour)
        if (
            not 0.01 <= bw * bh / (w * h) <= 0.5
            or min(bw, bh) < 0.06 * min(w, h)
            or max(bw / bh, bh / bw) > 4
        ):
            continue
        border = x <= 2 or y <= 2 or x + bw >= w - 2 or y + bh >= h - 2
        dx, dy = (x + bw / 2) / w - 0.5, (y + bh / 2) / h - 0.5
        centrality = 1 - min(1, (dx * dx + dy * dy) ** 0.5 / 0.7)
        score = (
            salience[y : y + bh, x : x + bw].mean()
            + 2 * motion[y : y + bh, x : x + bw].mean()
            + 0.35 * centrality
            - (0.25 if border else 0)
        )
        scored.append((float(score), (x, y, bw, bh)))
    chosen = []
    for score, box in sorted(scored, reverse=True):
        if all(overlap(box, other) < 0.3 for _, other in chosen):
            chosen.append((score, box))
        if len(chosen) == limit:
            break
    return chosen


def _load(frame_path, longest=640):
    image = cv2.imread(frame_path)
    if image is None:
        raise ValueError("Frame cannot be decoded")
    h, w = image.shape[:2]
    scale = min(1, longest / max(h, w))
    return cv2.resize(image, (round(w * scale), round(h * scale)))


def _segment(image):
    """SAM predictor primed with `image`, or None and a visible reason."""
    global _segmenter
    try:
        # Explicit local checkpoint; no background weight downloads during capture.
        from sam2.sam2_image_predictor import SAM2ImagePredictor

        checkpoint = os.getenv("GM_SAM_CHECKPOINT", "")
        if not checkpoint:
            import json

            config = Path(
                os.getenv("GM_DATA_DIR") or Path.home() / "Library/Application Support/Grounded Memory"
            )
            config = config / "models.json"
            if not config.exists():
                config = Path.home() / "Library/Application Support/Grounded Memory/models.json"
            if config.exists():
                checkpoint = json.loads(config.read_text()).get("sam_checkpoint", "")
        if not (checkpoint and Path(checkpoint).is_file()):
            return None, "SAM unavailable; rectangular proposals"
        if _segmenter is None:
            from sam2.build_sam import build_sam2

            _segmenter = SAM2ImagePredictor(
                build_sam2("configs/sam2.1/sam2.1_hiera_t.yaml", checkpoint, device="cpu")
            )
        _segmenter.set_image(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        return _segmenter, "sam2.1-tiny:cpu"
    except (ImportError, OSError, RuntimeError) as e:
        return None, "SAM unavailable: " + str(e)[:120]


def clean(mask, points=()):
    """Tidy a SAM mask: close small gaps, drop specks, fill holes, keep the part the person meant.

    Keeps connected pieces containing an include point; otherwise the largest piece.
    """
    mask = np.asarray(mask, bool).astype(np.uint8)
    if not mask.any():
        return mask.astype(bool)
    h, w = mask.shape
    k = max(3, round(min(h, w) / 160)) | 1
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if count <= 1:
        return _fill_small_holes(mask).astype(bool)
    wanted = {
        labels[min(h - 1, int(y * h)), min(w - 1, int(x * w))]
        for x, y, include in points
        if include and labels[min(h - 1, int(y * h)), min(w - 1, int(x * w))] > 0
    }
    if not wanted:
        wanted = {1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))}
    mask = np.isin(labels, list(wanted)).astype(np.uint8)
    return _fill_small_holes(mask).astype(bool)


def _fill_small_holes(mask):
    """Fill holes under 5% of the object's area (speckle); keep real openings such as a mug handle."""
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return mask
    limit = 0.05 * mask.sum()
    holes = [
        c for c, (*_, parent) in zip(contours, hierarchy[0]) if parent >= 0 and cv2.contourArea(c) < limit
    ]
    if holes:
        mask = mask.copy()
        cv2.drawContours(mask, holes, -1, 1, thickness=cv2.FILLED)
    return mask


def pick_resize(current, candidates, direction):
    """Next distinctly larger (or smaller) outline that still agrees with the current one, or None."""
    area = current.sum()
    best = None
    for mask in candidates:
        size = mask.sum()
        if not size:
            continue
        shared = np.logical_and(mask, current).sum()
        if direction == "larger" and size >= 1.2 * area and shared >= 0.8 * area:
            if best is None or size < best.sum():
                best = mask
        if direction == "smaller" and size <= 0.83 * area and shared >= 0.8 * size:
            if best is None or size > best.sum():
                best = mask
    return best


# Approximate colour words from fixed perceptual bins (OpenCV HSV, hue 0-180). A colour sensor's
# vocabulary, not knowledge of things; they let a teacher's "the brown ones" be checked against
# what was measured.
ACHROMATIC_SATURATION = 45


def colour_words(hsv):
    """One approximate colour word per pixel (N x 3 HSV array)."""
    h, s, v = (hsv[:, i].astype(float) for i in range(3))
    words = np.full(len(hsv), "gray", dtype=object)
    grey = s < ACHROMATIC_SATURATION
    words[grey & (v >= 190)] = "white"
    words[grey & (v < 60)] = "black"
    colour = ~grey & (v >= 40)
    words[~grey & (v < 40)] = "black"
    for name, lo, hi in (("red", 0, 8), ("orange", 8, 20), ("yellow", 20, 33), ("green", 33, 85),
                         ("blue", 85, 130), ("purple", 130, 150), ("pink", 150, 170), ("red", 170, 181)):
        words[colour & (h >= lo) & (h < hi)] = name
    words[colour & (h >= 5) & (h < 30) & (v < 170) & (s >= 60)] = "brown"
    return words


def appearance(crop, mask, frame_area):
    """Measured look of a region: colour, shape, size and texture, from its pixels and outline.

    Numbers first; the few words (a colour, "elongated", "has an opening") are fixed descriptions of
    those numbers. Nothing here names or classifies a thing.
    """
    region = np.ones(crop.shape[:2], bool) if mask is None else mask.astype(bool)
    if region.sum() < 30:
        return None
    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)[region]
    lab = cv2.cvtColor(crop, cv2.COLOR_BGR2LAB)[region].astype(float)
    words = colour_words(hsv)
    names, counts = np.unique(words, return_counts=True)
    order = np.argsort(-counts)
    share = counts[order] / counts.sum()
    colour = dict(
        name=str(names[order[0]]),
        share=round(float(share[0]), 2),
        second=str(names[order[1]]) if len(order) > 1 and share[1] >= 0.25 else None,
        lab=[round(float(lab[:, 0].mean() * 100 / 255), 1), round(float(lab[:, 1].mean() - 128), 1),
             round(float(lab[:, 2].mean() - 128), 1)],
        variation=round(float(lab[:, 0].std() * 100 / 255), 1),
    )
    binary = region.astype(np.uint8)
    contours, hierarchy = cv2.findContours(binary, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    outer = [c for c, (*_, parent) in zip(contours, hierarchy[0]) if parent < 0] if hierarchy is not None else []
    shape = None
    if outer:
        main = max(outer, key=cv2.contourArea)
        area = max(cv2.contourArea(main), 1.0)
        hull = max(cv2.contourArea(cv2.convexHull(main)), 1.0)
        perimeter = max(cv2.arcLength(main, True), 1.0)
        (_, _), (rw, rh), _ = cv2.minAreaRect(main)
        holes = sum(
            1
            for c, (*_, parent) in zip(contours, hierarchy[0])
            if parent >= 0 and cv2.contourArea(c) > 0.02 * area
        )
        shape = dict(
            elongation=round(float(max(rw, rh) / max(min(rw, rh), 1.0)), 2),
            solidity=round(float(area / hull), 2),
            circularity=round(float(min(1.0, 4 * np.pi * area / perimeter**2)), 2),
            fill=round(float(region.sum() / region.size), 2),
            holes=int(holes),
        )
    gray = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    edges = cv2.Canny(gray, 60, 150) > 0
    texture = dict(
        edges=round(float(edges[region].mean()), 3),
        detail=round(float(cv2.Laplacian(gray, cv2.CV_64F)[region].var()), 1),
    )
    return dict(
        method="appearance-v1",
        colour=colour,
        shape=shape,
        size=dict(frame_fraction=round(float(region.sum() / frame_area), 4)),
        texture=texture,
    )


def describe_appearance(measured):
    """A few fixed words for measured appearance, for people to read."""
    if not measured:
        return []
    words = []
    colour = measured.get("colour") or {}
    if colour.get("name"):
        words.append(colour["name"] + (" and " + colour["second"] if colour.get("second") else ""))
    shape = measured.get("shape") or {}
    if shape.get("elongation", 1) >= 2.5:
        words.append("elongated")
    elif shape.get("circularity", 0) >= 0.8:
        words.append("round")
    if shape.get("holes"):
        words.append("has an opening")
    return words


def _region(image, box, mask, score, asset_dir):
    h, w = image.shape[:2]
    x, y, bw, bh = box
    crop = image[y : y + bh, x : x + bw]
    outline = mask[y : y + bh, x : x + bw] if mask is not None else None
    rgba = cv2.cvtColor(crop, cv2.COLOR_BGR2BGRA)
    if mask is not None:
        rgba[:, :, 3] = (outline * 255).astype(np.uint8)
    # Two outlines of the same rectangle can have different alpha and measured appearance.
    content = hashlib.sha256(np.asarray(rgba.shape, dtype=np.int32).tobytes())
    content.update(rgba.tobytes())
    key = content.hexdigest() + ".png"
    path = Path(asset_dir) / key
    if not path.exists():
        cv2.imwrite(str(path), rgba)
    rgb = cv2.cvtColor(crop, cv2.COLOR_BGR2RGB)
    pooled = None
    if outline is not None and outline.any() and os.getenv("GM_OBJECT_FEATURES") == "foreground":
        vector, encoder, pooled = _encode(rgb, outline)
    else:
        vector, encoder = features(rgb)
    measured = appearance(crop, outline, h * w)
    return dict(
        id=key[:16],
        bbox=[x / w, y / h, bw / w, bh / h],
        asset=key,
        salience=score,
        features=vector,
        **({"foreground_v1": pooled} if pooled is not None else {}),
        encoder=encoder,
        mask=mask is not None,
        appearance=measured,
        described=describe_appearance(measured),
    )


def _geometry(geometry):
    """Optional depth stream for a frame: {"depth": .npz path, "camera": pose/intrinsics metadata}."""
    if not geometry:
        return None
    data = np.load(geometry["depth"])
    confidence = data["confidence"] if "confidence" in data else None
    return data["depth"], confidence, camera_from(geometry["camera"])


def _locate(region, mask, geometry):
    if geometry is not None and mask is not None:
        depth, confidence, camera = geometry
        region["extent"] = world_extent(mask, depth, camera, confidence)
    return region


def world_motion(prior, gray):
    """Residual motion after cancelling the camera's own movement between two frames.

    Tracked corners give a homography for the camera's motion; what still differs after warping
    the earlier frame is something moving in the world (or parallax from nearby surfaces). Returns
    None when the motion cannot be modelled, so callers fall back rather than guess.
    """
    corners = cv2.goodFeaturesToTrack(prior, 400, 0.01, 8)
    if corners is None or len(corners) < 30:
        return None
    moved, status, _ = cv2.calcOpticalFlowPyrLK(prior, gray, corners, None, winSize=(31, 31), maxLevel=4)
    tracked = status.ravel() == 1
    if tracked.sum() < 30:
        return None
    homography, inliers = cv2.findHomography(corners[tracked], moved[tracked], cv2.RANSAC, 3.0)
    if homography is None or inliers.mean() < 0.5:
        return None
    h, w = gray.shape
    warped = cv2.warpPerspective(prior, homography, (w, h))
    valid = cv2.warpPerspective(np.full_like(prior, 255), homography, (w, h)) > 0
    valid = cv2.erode(valid.astype(np.uint8), np.ones((15, 15), np.uint8)) > 0
    residual = cv2.absdiff(cv2.GaussianBlur(gray, (5, 5), 0), cv2.GaussianBlur(warped, (5, 5), 0)) / 255
    residual[~valid] = 0
    moving = cv2.morphologyEx((residual > 0.15).astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))
    count, _, stats, _ = cv2.connectedComponentsWithStats(moving)
    flow = np.linalg.norm((moved[tracked] - corners[tracked]).reshape(-1, 2), axis=1)
    result = dict(
        residual=residual,
        camera_motion=float(np.median(flow) / np.hypot(w, h)),
        world_motion=0.0,
        world_motion_box=None,
    )
    if count > 1:
        largest = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        x, y, bw, bh, area = stats[largest]
        result.update(world_motion=float(area / moving.size), world_motion_box=[x / w, y / h, bw / w, bh / h])
    return result


def photo_proposals(predictor, gray, salience, contours, limit=3, *, trace=None):
    """Rank complete, distinct SAM masks from a sparse image grid and edge boxes.

    One encoded image serves all prompts. Bound decoder batches so still uploads do not
    need SAM's full automatic mask generator or another checkpoint.
    """
    h, w = gray.shape
    grid = np.linspace(0.1, 0.9, 5)
    points = np.array([[[x * w, y * h]] for y in grid for x in grid])
    candidates = []

    def collect(masks, confidence):
        for logits, certainty in zip(masks.reshape(-1, h, w), confidence.ravel()):
            mask = logits > 0
            if trace:
                trace("raw", mask)
            area = int(mask.sum())
            if certainty < 0.65 or not 0.008 <= area / gray.size <= 0.65:
                continue
            stability = np.count_nonzero(logits > 1) / np.count_nonzero(logits > -1)
            if stability < 0.8:
                continue
            x, y, bw, bh = cv2.boundingRect(mask.astype(np.uint8))
            if min(bw, bh) < 0.04 * min(w, h):
                continue
            distance = np.hypot((x + bw / 2) / w - 0.5, (y + bh / 2) / h - 0.5)
            borders = sum((x <= 2, y <= 2, x + bw >= w - 2, y + bh >= h - 2))
            score = (
                0.55 * certainty + 0.2 * stability + 0.15 * salience[mask].mean()
                + 0.15 * min(1, area / (0.10 * gray.size)) - 0.35 * distance - 0.12 * borders
            )
            candidates.append((float(score), (x, y, bw, bh), mask, area))
            if trace:
                trace("eligible", mask)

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

    chosen = []
    for score, box, mask, area in sorted(candidates, key=lambda c: c[0], reverse=True):
        if any(
            overlap(box, other_box) > 0
            and np.count_nonzero(mask & other) / min(area, other_area) >= 0.80
            for _, other_box, other, other_area in chosen
        ):
            continue
        mask = clean(mask)
        if mask.any():
            chosen.append((score, cv2.boundingRect(mask.astype(np.uint8)), mask, int(mask.sum())))
        if len(chosen) == limit:
            break
    return [(score, box, mask) for score, box, mask, _ in chosen]


def detector_proposals(predictor, image, model, trace):
    from .photo_detector import boxes

    detected = boxes(image, model)
    if not detected:
        return []
    masks, _, _ = predictor.predict(box=np.array([box for box, _ in detected]), multimask_output=False)
    result = []
    for raw, (_, score) in zip(masks.reshape(-1, *image.shape[:2]), detected):
        raw = raw.astype(bool)
        if trace:
            trace("raw", raw)
        mask = clean(raw)
        if not 0.0012 <= mask.mean() <= 0.72:
            continue
        if trace:
            trace("eligible", mask)
        if all(mask_iou(mask, existing) <= 0.65 for _, _, existing in result):
            result.append((score, cv2.boundingRect(mask.astype(np.uint8)), mask))
    return result


def mask_iou(first, second):
    return np.count_nonzero(first & second) / np.count_nonzero(first | second)


def detector_rank_candidates(predictor, image, gray, salience, model, trace=None):
    from .photo_detector import boxes

    detected = boxes(image, model, limit=5)
    return detected, segment_detector_boxes(predictor, gray, salience, detected, trace)


def segment_detector_boxes(predictor, gray, salience, detected, trace=None, *, small=False):
    detector_masks = []
    minimum_area = 0.0003 if small else 0.0012
    for start in range(0, len(detected), 5):
        masks, qualities, _ = predictor.predict(
            box=np.asarray([box for box, _ in detected[start : start + 5]]),
            multimask_output=False, return_logits=True,
        )
        for logits, quality in zip(masks.reshape(-1, *gray.shape), qualities.ravel()):
            raw = logits > 0
            if trace:
                trace("raw", raw)
            mask = clean(raw)
            fraction = mask.mean()
            if quality < 0.63 or not minimum_area <= fraction <= (0.06 if small else 0.72):
                continue
            if trace:
                trace("eligible", mask)
            x, y, w, h = cv2.boundingRect(mask.astype(np.uint8))
            ratio = np.count_nonzero(logits > 1) / np.count_nonzero(logits > -1)
            local = mask[y : y + h, x : x + w]
            distance = np.hypot((x + w / 2) / gray.shape[1] - 0.5, (y + h / 2) / gray.shape[0] - 0.5)
            border = sum((x <= 1, y <= 1, x + w >= gray.shape[1] - 1, y + h >= gray.shape[0] - 1))
            score = (
                0.55 * quality + 0.20 * ratio + 0.15 * salience[y : y + h, x : x + w][local].mean()
                + 0.15 * min(1, fraction / 0.10) - 0.35 * distance - 0.12 * border
            )
            detector_masks.append(Mask(float(score), (x, y, w, h), local, int(mask.sum()), float(quality), ratio))
    return detector_masks


def rank_pool(
    predictor, image, gray, salience, contours, model=None, *, adaptive=False, detail=None, trace=None,
    question_masks=None, recovery=None,
):
    detected, detector_masks = detector_rank_candidates(
        predictor, image, gray, salience, model, trace
    ) if model else ([], [])
    # A confident detector can supply most of the shortlist. Weak or duplicate masks still get grid coverage.
    strong = []
    for candidate in detector_masks:
        if candidate.quality >= 0.88 and all(candidate.iou(other) <= 0.65 for other in strong):
            strong.append(candidate)
    detector_only = len(strong) >= 3 and len([score for _, score in detected if score >= 0.48]) >= 3
    candidates = [] if adaptive and detector_only and question_masks is None else candidates_from_prompts(
        predictor, gray, salience, contours, trace=trace
    )
    if model and detail is not None:
        from .photo_detector import tiled_boxes

        extra = tiled_boxes(detail, gray.shape, model, detected)
        detector_masks += segment_detector_boxes(predictor, gray, salience, extra, trace, small=True)
        detected += extra
    if question_masks is not None:
        question_masks.extend(choose_masks(candidates, gray.shape, 3))
    represented = candidates + detector_masks
    if recovery is not None:
        extra = recover_small_masks(predictor, gray, salience, represented, trace=trace)
        recovery.extend(describe(image, salience, extra, detected))
    return describe(image, salience, represented, detected), detector_only


def analyze(
    frame_path, previous_path, asset_dir, geometry=None, still=False, preferences=None, *,
    photo_strategy=None, trace=None, proposal_limit=3, question_strategy=None, photo_inventory=None,
    inventory_limit=None, small_object_recovery=None,
):
    question_strategy = question_strategy or os.getenv("GM_PHOTO_QUESTIONS")
    attention = question_strategy if question_strategy in ("attention", "ranked") else None
    if photo_inventory is None:
        setting = os.getenv("GM_PHOTO_INVENTORY")
        photo_inventory = setting in ("1", "20") or attention is not None
        if inventory_limit is None and setting == "20":
            inventory_limit = WIDE_PHOTO_INVENTORY_LIMIT
    inventory = still and photo_inventory
    if inventory:
        proposal_limit = PHOTO_INVENTORY_LIMIT if inventory_limit is None else inventory_limit
        if proposal_limit not in (PHOTO_INVENTORY_LIMIT, WIDE_PHOTO_INVENTORY_LIMIT):
            raise ValueError("Photo inventory limit must be 12 or 20")
    image = _load(frame_path)
    located = _geometry(geometry)
    h, w = image.shape[:2]
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    salience = (compute_contrast(image) + compute_color_saliency(image)) / 2
    motion = np.zeros_like(salience)
    compensated = None
    if previous_path:
        prior = cv2.imread(previous_path)
        if prior is not None:
            prior = cv2.cvtColor(cv2.resize(prior, (w, h)), cv2.COLOR_BGR2GRAY)
            motion = cv2.absdiff(gray, prior) / 255
            compensated = world_motion(prior, gray)
    # Proposals favour what moved in the world, not edges that shifted because the camera did.
    candidates = propose(gray, salience, compensated["residual"] if compensated else motion)
    # Motion blur makes poor evidence; such frames still count for recognition but not for questions.
    sharpness = float(cv2.Laplacian(gray, cv2.CV_64F).var())
    predictor, sam_status = _segment(image) if candidates or still else (None, "no proposals")
    proposals = []
    choices = {}
    question_masks = None
    question_subjects = set()
    scene, encoder = features(cv2.cvtColor(image, cv2.COLOR_BGR2RGB)) if still and preferences else (None, None)
    if still and predictor:
        mode = photo_strategy or os.getenv("GM_PHOTO_RANKER")
        tiled = mode in ("multiscale", "multiscale-small", "multiscale-coverage")
        model = os.getenv("GM_PHOTO_DETECTOR") if tiled or mode in (None, "detector", "hybrid", "adaptive") else None
        if small_object_recovery is None:
            small_object_recovery = os.getenv("GM_PHOTO_RECOVERY") == "1"
        coverage = inventory and mode == "multiscale-coverage"
        recovery = [] if coverage and small_object_recovery else None
        preference = preference_for(preferences, scene, encoder) if photo_strategy is None else None
        if tiled or mode in ("learned", "hybrid", "adaptive") or preference or inventory:
            detail = _load(frame_path, longest=1280) if tiled and model else None
            if question_strategy == "sam":
                question_masks = []
            try:
                pool, detector_only = rank_pool(
                    predictor, image, gray, salience, candidates, model,
                    adaptive=mode == "adaptive", detail=detail, trace=trace,
                    question_masks=question_masks, recovery=recovery,
                )
            except (ValueError, OSError, cv2.error):
                if not model:
                    raise
                model = None
                sam_status += "; detector unavailable"
                if recovery is not None:
                    recovery.clear()
                pool, detector_only = rank_pool(
                    predictor, image, gray, salience, candidates, trace=trace, question_masks=question_masks,
                    recovery=recovery,
                )
            if model:
                sam_status += "+yolox-nano"
                if detail is not None:
                    sam_status += "; tiled detector"
            use_model = tiled or mode in ("hybrid", "adaptive", "learned")
            rank_mode = ("hybrid" if model else "learned") if use_model else "heuristic"
            for number, (score, candidate, signature, terms, adjustment) in enumerate(
                ranked(
                    pool, rank_mode, proposal_limit, preference=None if inventory else preference,
                    small_slot=bool(model and mode in ("multiscale", "multiscale-coverage")),
                    favor_small=bool(model and mode == "multiscale-small"),
                    gallery_diversity=bool(coverage),
                    recovery=recovery or (),
                ), 1
            ):
                x, y, w_box, h_box = candidate.box
                mask = np.zeros(gray.shape, bool)
                mask[y : y + h_box, x : x + w_box] = candidate.pixels
                proposals.append((score, candidate.box, mask))
                if inventory and preference:
                    adjustment = preference(signature)
                choices[id(mask)] = dict(
                    rank=number, basis=rank_mode, preference=bool(adjustment),
                    reason=selection_reason(terms, adjustment if not inventory else 0),
                    signature=signature.tolist(),
                    focus=candidate.score + adjustment,
                )
            for suggestion in question_masks or ():
                mask = suggestion[2]
                same = next((existing for _, _, existing in proposals if mask_iou(mask, existing) >= 0.85), None)
                if same is None:
                    if inventory and len(proposals) == proposal_limit:
                        removed = next(
                            i for i in range(len(proposals) - 1, 2, -1)
                            if id(proposals[i][2]) not in question_subjects
                        )
                        proposals[removed] = suggestion
                    else:
                        proposals.append(suggestion)
                    same = mask
                question_subjects.add(id(same))
            if detector_only and mode == "adaptive" and question_masks is None:
                sam_status += "; detector prompts sufficient"
        elif model:
            try:
                proposals = detector_proposals(predictor, image, model, trace)
                sam_status += "+yolox-nano"
            except (ValueError, OSError, cv2.error) as error:
                message = str(error).strip() or type(error).__name__
                sam_status += "; detector unavailable: " + message.splitlines()[0][:100]
        if len(proposals) < proposal_limit and not choices:
            discover = photo_proposals if photo_strategy == "grid" else photograph_masks
            for suggestion in discover(predictor, gray, salience, candidates, limit=proposal_limit, trace=trace):
                if all(mask_iou(suggestion[2], existing) <= 0.65 for _, _, existing in proposals):
                    proposals.append(suggestion)
                if len(proposals) == proposal_limit:
                    break
    if not proposals:
        for score, (x, y, bw, bh) in candidates:
            mask = None
            if predictor is not None:
                masks, _, _ = predictor.predict(box=np.array([x, y, x + bw, y + bh]), multimask_output=False)
                mask = clean(masks[0])
            proposals.append((score, (x, y, bw, bh), mask))
    regions = []
    measurements = PhotoMeasurements(image) if still and proposals else None
    if inventory:
        proposals = proposals[:proposal_limit]
    for number, (score, box, mask) in enumerate(proposals, 1):
        region = _locate(_region(image, box, mask, score, asset_dir), mask, located)
        if measurements and mask is not None and mask.any():
            choice = choices.get(id(mask))
            if choice:
                signature = choice.pop("signature")
                region["selection"] = choice
            else:
                x, y, w_box, h_box = box
                pixels = mask[y : y + h_box, x : x + w_box]
                if pixels.any():
                    signature = describe_signature(measurements, box, pixels)
                else:
                    regions.append(region)
                    continue
                region["selection"] = dict(
                    rank=number, reason="Outline quality, size and position helped select this region.",
                )
                if predictor and not model and photo_strategy != "grid":
                    region["selection"]["focus"] = score
            region["selection_signature"] = dict(version=SIGNATURE_VERSION, values=signature)
            if question_masks is not None:
                region["selection"]["question_subject"] = id(mask) in question_subjects
        regions.append(region)
    if scene is None:
        scene, encoder = features(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
    return dict(
        regions=regions,
        **({"photo_inventory": True} if inventory else {}),
        **({"photo_attention": True if attention == "attention" else attention} if inventory and attention else {}),
        scene_features=scene,
        encoder=encoder,
        segmentation=sam_status,
        sharpness=sharpness,
        brightness=float(gray.mean() / 255),
        global_motion=float(np.median(motion)),
        local_motion=float(np.quantile(motion, 0.95)),
        **({k: v for k, v in compensated.items() if k != "residual"} if compensated else {}),
        compute_device=_encoder[2] if _encoder else "cpu-fallback",
    )


def describe_signature(measurements, box, pixels):
    candidate = Mask(0, box, pixels, int(pixels.sum()))
    return measurements.measure(candidate)[1].tolist()


def selection_reason(terms, adjustment):
    if adjustment:
        return "This looks like an object you pointed out in a similar photo."
    if terms is None:
        return "Outline quality, size and position helped select this region."
    evidence = {
        1: "SAM rated the outline highly.",
        2: "The outline stayed stable as the mask threshold changed.",
        10: "The outline follows a strong visible boundary.",
        12: "The region contrasts with its immediate surroundings.",
        13: "Several prompts found a similar outline.",
        15: "The foreground detector and the outline agreed.",
    }
    strongest = max(evidence, key=lambda index: terms[index])
    return evidence[strongest] if terms[strongest] > 0.05 else "This outline ranked among the best options in the photo."


def segment(frame_path, prompt, asset_dir, geometry=None):
    """Segment from the person's prompt on a frozen frame, at higher resolution than live analysis.

    prompt: {"points": [[x, y, include], ...] normalized, "box": [x, y, w, h] normalized or None}.
    """
    image = _load(frame_path, longest=960)
    h, w = image.shape[:2]
    predictor, status = _segment(image)
    if predictor is None:
        raise ValueError(status)
    points = prompt.get("points") or []
    box = prompt.get("box")
    masks, scores, _ = predictor.predict(
        point_coords=np.array([[x * w, y * h] for x, y, _ in points]) if points else None,
        point_labels=np.array([1 if include else 0 for _, _, include in points]) if points else None,
        box=np.array([box[0] * w, box[1] * h, (box[0] + box[2]) * w, (box[1] + box[3]) * h]) if box else None,
        multimask_output=True,
    )
    # SAM offers part / object / surroundings; ignore empty masks and ones covering most of the view.
    options = [(float(s), clean(m, points)) for s, m in zip(scores, masks) if 0.002 < m.mean() < 0.85]
    if not options:
        raise ValueError("Nothing distinct there; tap the middle of an object")
    score, mask = max(options, key=lambda o: o[0])
    return _finish(image, mask, score, asset_dir, geometry, dict(points=points, box=box))


def segment_excluding(frame_path, box, known, asset_dir, geometry=None):
    """Outline what is in `box` minus things already known at `known` points (upright normalized).

    A single negative point only nudges SAM, so each known thing is segmented on its own and its whole
    outline removed; the main remaining piece is the unknown thing.
    """
    image = _load(frame_path, longest=960)
    h, w = image.shape[:2]
    predictor, status = _segment(image)
    if predictor is None:
        raise ValueError(status)
    corners = np.array([box[0] * w, box[1] * h, (box[0] + box[2]) * w, (box[1] + box[3]) * h])
    masks, scores, _ = predictor.predict(box=corners, multimask_output=False)
    candidate = clean(masks[0])
    covered = np.zeros_like(candidate)
    for u, v in known:
        options, quality, _ = predictor.predict(
            point_coords=np.array([[u * w, v * h]]), point_labels=np.array([1]), multimask_output=True
        )
        # The known thing: SAM's best outline that is not most of the candidate itself.
        fitting = [(q, m) for q, m in zip(quality, options) if m.sum() < 0.7 * max(candidate.sum(), 1)]
        if fitting:
            covered |= max(fitting, key=lambda o: o[0])[1].astype(bool)
    k = max(3, round(min(h, w) / 120)) | 1
    covered = cv2.dilate(covered.astype(np.uint8), np.ones((k, k), np.uint8)).astype(bool)
    remaining = clean(candidate & ~covered)
    if remaining.sum() < 0.15 * max(candidate.sum(), 1):
        raise ValueError("Only already-known things there")
    region = _finish(image, remaining, float(scores[0]), asset_dir, geometry, dict(points=[], box=list(box)))
    region["excluded_known"] = len(known)
    return region


def resize(frame_path, region, direction, asset_dir, geometry=None, crop_path=None):
    """Find the next distinctly larger or smaller outline around the current one.

    SAM gives only three options per prompt, often nearly identical, so this re-prompts with grown or
    shrunk boxes and the original points, then picks the nearest outline that differs by at least ~20%.
    """
    image = _load(frame_path, longest=960)
    h, w = image.shape[:2]
    predictor, status = _segment(image)
    if predictor is None:
        raise ValueError(status)
    crop = cv2.imread(str(crop_path or Path(asset_dir) / region["asset"]), cv2.IMREAD_UNCHANGED)
    x, y, bw, bh = [round(v * s) for v, s in zip(region["bbox"], (w, h, w, h))]
    current = np.zeros((h, w), bool)
    if crop is not None and crop.shape[2] == 4:
        alpha = cv2.resize(crop[:, :, 3], (max(bw, 1), max(bh, 1)), interpolation=cv2.INTER_NEAREST) > 127
        current[y : y + alpha.shape[0], x : x + alpha.shape[1]] = alpha[: h - y, : w - x]
    else:
        current[y : y + bh, x : x + bw] = True
    prompt = region.get("prompt") or {}
    points = prompt.get("points") or []
    labels = np.array([1 if include else 0 for *_, include in points]) if points else None
    coords = np.array([[px * w, py * h] for px, py, _ in points]) if points else None
    cx, cy = x + bw / 2, y + bh / 2
    factors = (1.4, 1.9, 2.6, 3.5) if direction == "larger" else (0.85, 0.7, 0.55, 0.4)
    candidates = []
    for factor in factors:
        half_w, half_h = bw * factor / 2, bh * factor / 2
        box = np.array([max(0, cx - half_w), max(0, cy - half_h), min(w, cx + half_w), min(h, cy + half_h)])
        masks, _, _ = predictor.predict(
            point_coords=coords, point_labels=labels, box=box, multimask_output=True
        )
        candidates += [clean(m, points) for m in masks if 0.0005 < m.mean() < 0.9]
        chosen = pick_resize(current, candidates, direction)
        if chosen is not None:
            region = _finish(image, chosen, 1.0, asset_dir, geometry, dict(points=points, box=None))
            return region
    raise ValueError(f"That's as {'large' if direction == 'larger' else 'small'} as I can find here")


def _finish(image, mask, score, asset_dir, geometry, prompt):
    ys, xs = np.nonzero(mask)
    box_px = (int(xs.min()), int(ys.min()), int(xs.max() - xs.min() + 1), int(ys.max() - ys.min() + 1))
    region = _locate(_region(image, box_px, mask, score, asset_dir), mask, _geometry(geometry))
    region["prompt"] = prompt
    x, y, bw, bh = box_px
    region["selection_signature"] = dict(
        version=SIGNATURE_VERSION,
        values=describe_signature(PhotoMeasurements(image), box_px, mask[y : y + bh, x : x + bw]),
    )
    return region


def segment_point(frame_path, point, asset_dir, geometry=None):
    """The object under a point the person tapped (normalized x, y)."""
    return segment(frame_path, {"points": [[point[0], point[1], True]]}, asset_dir, geometry)


def preview(frame_path, region, asset_dir, crop_path=None):
    """The frozen frame with the region's outline, for checking and correcting boundaries."""
    image = _load(frame_path)
    h, w = image.shape[:2]
    crop = cv2.imread(str(crop_path or Path(asset_dir) / region["asset"]), cv2.IMREAD_UNCHANGED)
    x, y = round(region["bbox"][0] * w), round(region["bbox"][1] * h)
    mask = np.zeros((h, w), np.uint8)
    if crop is not None and crop.shape[2] == 4:
        # Crops may come from a higher-resolution segmentation than this preview.
        bw, bh = max(1, round(region["bbox"][2] * w)), max(1, round(region["bbox"][3] * h))
        alpha = cv2.resize(crop[:, :, 3], (bw, bh), interpolation=cv2.INTER_LINEAR) > 127
        mask[y : y + bh, x : x + bw] = alpha[: h - y, : w - x]
    else:
        bw, bh = round(region["bbox"][2] * w), round(region["bbox"][3] * h)
        mask[y : y + bh, x : x + bw] = 1
    shaded = (image * 0.45).astype(np.uint8)
    out = np.where(mask[..., None] > 0, image, shaded)
    contours, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(out, contours, -1, (0, 220, 255), 3)
    for px, py, include in (region.get("prompt") or {}).get("points", []):
        centre = (round(px * w), round(py * h))
        cv2.circle(out, centre, 11, (255, 255, 255), -1)
        cv2.circle(out, centre, 8, (80, 200, 80) if include else (60, 60, 230), -1)
    name = hashlib.sha256(out.tobytes()).hexdigest()[:24] + ".preview.jpg"
    cv2.imwrite(str(Path(asset_dir) / name), out, [cv2.IMWRITE_JPEG_QUALITY, 85])
    return name


def sensor_relation(example, region):
    """How two observations' capture devices relate. Different projections are never compared."""
    if example.get("sensor_id") and example.get("sensor_id") == region.get("sensor_id"):
        return "same"
    a, b = example.get("projection", "unknown"), region.get("projection", "unknown")
    if "unknown" in (a, b):
        return "unverified"
    return "compatible" if a == b else "incompatible"


def rank_matches(region, entities, place_id=None):
    """Appearance matches against remembered examples from compatible sensors and the same encoder."""
    ranked = []
    for entity in entities:
        best, sensors = 0.0, None
        for example in entity.get("examples", []):
            relation = sensor_relation(example, region)
            if example.get("encoder") != region.get("encoder") or relation == "incompatible":
                continue
            a = np.asarray(example.get("features", []))
            b = np.asarray(region.get("features", []))
            if a.shape != b.shape or not a.size:
                continue
            similarity = float(np.dot(a, b) / (np.linalg.norm(a) * np.linalg.norm(b) + 1e-8))
            if similarity > best:
                best, sensors = similarity, relation
        if best > 0.5:
            context = 0.03 if any(e.get("place_id") == place_id for e in entity.get("examples", [])) else 0
            ranked.append(
                {
                    "id": entity["id"],
                    "label": entity["label"],
                    "appearance": best,
                    "score": min(1, best + context),
                    "sensors": sensors,
                }
            )
    return sorted(ranked, key=lambda x: x["score"], reverse=True)
