from grounded_memory.perception import rank_matches


def test_photo_discovery_keeps_a_thin_occluded_mask_and_suppresses_repeated_copies():
    import numpy as np
    from grounded_memory.photo_discovery import photograph_masks

    base = np.full((120, 120), -4, np.float32)
    broad, thin = base.copy(), base.copy()
    broad[25:95, 25:95] = 4
    thin[38:51, 58:60] = 4
    thin[62:79, 58:60] = 4
    thin[12, 12] = 4  # unrelated detection speck

    class Predictor:
        def predict(self, *, point_coords, point_labels, return_logits):
            size = len(point_coords)
            logits = np.repeat(np.stack([broad, thin, thin])[None], size, axis=0)
            return logits, np.full((size, 3), 0.91), None

    gray = np.zeros(base.shape, np.uint8)
    masks = photograph_masks(Predictor(), gray, gray, [])
    assert len(masks) == 2
    assert masks[0][1] == (25, 25, 70, 70)
    assert masks[1][1] == (58, 38, 2, 41)
    assert masks[1][2].sum() == 60


def test_photo_detector_returns_pixel_boxes_without_categories(monkeypatch):
    import numpy as np
    from grounded_memory import photo_detector

    output = np.zeros((1, len(photo_detector.GRID), 85), np.float32)
    index = 10 * 52 + 20
    output[0, index, :4] = [0, 0, np.log(4), np.log(6)]
    output[0, index, 4:6] = [0.8, 0.9]

    class Net:
        def setInput(self, blob):
            assert blob.shape == (1, 3, 416, 416)

        def forward(self):
            return output

    monkeypatch.setattr(photo_detector, "_load_model", lambda _: Net())
    image = np.zeros((208, 416, 3), np.uint8)
    [(box, score)] = photo_detector.boxes(image, "unused.onnx")
    np.testing.assert_allclose(box, [144, 56, 176, 104], atol=1e-5)
    assert 0.71 < score < 0.73


def test_unusable_optional_detector_preserves_sam_discovery(tmp_path, monkeypatch):
    import numpy as np
    from grounded_memory import perception

    pixels = np.zeros((40, 40), bool)
    pixels[10:30, 10:30] = True
    monkeypatch.setenv("GM_PHOTO_DETECTOR", str(tmp_path / "missing.onnx"))
    monkeypatch.setattr(perception, "_load", lambda _: np.zeros((40, 40, 3), np.uint8))
    monkeypatch.setattr(perception, "_segment", lambda _: (object(), "sam2:fixture"))
    monkeypatch.setattr(perception, "_encode", lambda *_: ([1.0], "fixture", None))
    monkeypatch.setattr(perception, "photograph_masks", lambda *a, **kw: [(0.8, (10, 10, 20, 20), pixels)])
    result = perception.analyze("fixture.jpg", None, tmp_path, still=True)
    assert "detector unavailable" in result["segmentation"]
    assert result["regions"][0]["bbox"] == [0.25, 0.25, 0.5, 0.5]


def test_context_prior_disambiguates_without_erasing_appearance():
    region = {"features": [1.0, 0.0], "encoder": "fixture"}
    a = {
        "id": "towels",
        "label": "paper towels",
        "examples": [{"features": [1.0, 0.0], "encoder": "fixture", "place_id": "kitchen"}],
    }
    b = {
        "id": "tissue",
        "label": "toilet paper",
        "examples": [{"features": [1.0, 0.0], "encoder": "fixture", "place_id": "bathroom"}],
    }
    assert rank_matches(region, [a, b], "kitchen")[0]["id"] == "towels"
    assert rank_matches(region, [a, b], "bathroom")[0]["id"] == "tissue"
    a["examples"][0]["features"] = [0.6, 0.8]
    assert rank_matches(region, [a, b], "kitchen")[0]["id"] == "tissue"


def test_incompatible_feature_versions_do_not_match():
    assert not rank_matches(
        {"features": [1.0], "encoder": "new"},
        [{"id": "x", "label": "x", "examples": [{"features": [1.0], "encoder": "old"}]}],
    )


def test_proposals_prefer_the_central_object_over_edge_slivers_and_blank_frames():
    import cv2
    import numpy as np
    from grounded_memory.perception import propose

    image = np.full((480, 360, 3), 60, np.uint8)
    cv2.rectangle(image, (130, 180), (230, 320), (240, 240, 240), -1)  # bottle-sized object, center
    cv2.rectangle(image, (345, 100), (359, 400), (255, 255, 255), -1)  # bright sliver on the edge
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    flat = np.full(gray.shape, 0.3)
    x, y, w, h = propose(gray, flat, np.zeros_like(flat))[0][1]
    assert 110 <= x <= 135 and 160 <= y <= 185 and w < 140
    assert propose(np.zeros_like(gray), flat, np.zeros_like(flat)) == []


def test_different_lens_projections_never_match_and_matches_state_sensor_relation():
    region = {"features": [1.0, 0.0], "encoder": "e", "sensor_id": "phone", "projection": "rectilinear"}
    fisheye = {
        "id": "a",
        "label": "mug",
        "examples": [{"features": [1.0, 0.0], "encoder": "e", "projection": "fisheye"}],
    }
    assert rank_matches(region, [fisheye]) == []
    same = {
        "id": "b",
        "label": "mug",
        "examples": [{"features": [1.0, 0.0], "encoder": "e", "sensor_id": "phone"}],
    }
    imported = {"id": "c", "label": "mug", "examples": [{"features": [1.0, 0.0], "encoder": "e"}]}
    assert rank_matches(region, [same])[0]["sensors"] == "same"
    assert rank_matches(region, [imported])[0]["sensors"] == "unverified"


def test_clean_keeps_the_pointed_piece_fills_specks_and_resize_needs_a_real_change():
    import numpy as np
    from grounded_memory.perception import clean, pick_resize

    mask = np.zeros((200, 200), bool)
    mask[20:120, 20:120] = True  # the object
    mask[60:64, 60:64] = False  # a speck hole
    mask[150:190, 150:190] = True  # a separate piece
    mask[5, 190] = True  # a stray pixel
    cleaned = clean(mask, [[0.3, 0.3, True]])
    assert cleaned[62, 62] and not cleaned[170, 170] and not cleaned[5, 190]
    assert clean(mask, [[0.85, 0.85, True]])[170, 170] and not clean(mask, [[0.85, 0.85, True]])[50, 50]
    ring = np.zeros((200, 200), bool)
    ring[20:180, 20:180] = True
    ring[50:150, 50:150] = False  # a large real opening stays open
    assert not clean(ring)[100, 100]

    current = np.zeros((100, 100), bool)
    current[40:60, 40:60] = True
    same = current.copy()
    bigger = np.zeros((100, 100), bool)
    bigger[30:70, 30:70] = True
    elsewhere = np.zeros((100, 100), bool)
    elsewhere[0:40, 0:40] = True
    assert pick_resize(current, [same, elsewhere], "larger") is None
    assert pick_resize(current, [same, bigger], "larger") is bigger
    assert pick_resize(bigger, [same, bigger], "smaller") is same


def test_cutouts_with_same_box_and_pixels_keep_distinct_masks(tmp_path, monkeypatch):
    import cv2
    import numpy as np
    from grounded_memory import perception

    monkeypatch.setattr(perception, "features", lambda _: ([1.0], "fixture"))
    frame = np.full((50, 60, 3), 125, np.uint8)
    box = (0, 0, 60, 50)
    first = np.ones(frame.shape[:2], bool)
    second = first.copy()
    second[20:30, 20:30] = False
    a = perception._region(frame, box, first, 1.0, tmp_path)
    b = perception._region(frame, box, second, 1.0, tmp_path)
    assert a["asset"] != b["asset"]
    assert cv2.imread(str(tmp_path / a["asset"]), cv2.IMREAD_UNCHANGED)[25, 25, 3] == 255
    assert cv2.imread(str(tmp_path / b["asset"]), cv2.IMREAD_UNCHANGED)[25, 25, 3] == 0


def test_object_pool_aligns_the_outline_with_the_encoder_crop():
    import numpy as np
    from grounded_memory.perception import _foreground_pool

    wide = np.zeros((4, 12), dtype=bool)
    wide[:, 4:6] = True
    tokens = np.asarray([[1, 0], [0, 1], [1, 0], [0, 1]], dtype=float)
    assert np.allclose(_foreground_pool(wide, tokens, 4, (4, 4), 2), [1, 0])
    wide[:, :4] = True
    wide[:, 4:] = False
    assert _foreground_pool(wide, tokens, 4, (4, 4), 2) is None


def test_tiled_detector_maps_boxes_and_preserves_distinct_overlapping_objects(monkeypatch):
    import numpy as np
    from grounded_memory import photo_detector

    # The detail frame is twice the size of the analysis frame. The right tile starts at x=38.
    replies = iter([
        [(np.array([44, 20, 54, 30]), 0.8), (np.array([50, 20, 59, 30]), 0.7)],
        [(np.array([6, 20, 16, 30]), 0.9), (np.array([0, 30, 8, 44]), 0.95)],
        [],
        [],
    ])
    monkeypatch.setattr(photo_detector, "boxes", lambda *args, **kwargs: next(replies))
    existing = [(np.array([22, 10, 27, 15]), 0.5)]
    result = photo_detector.tiled_boxes(np.zeros((100, 100, 3), np.uint8), (50, 50), "fixture", existing)
    assert len(result) == 1
    np.testing.assert_array_equal(result[0][0], [25, 10, 29.5, 15])


def test_camera_motion_is_cancelled_and_a_moving_thing_remains():
    # A synthetic regression check; real-recording behaviour is measured by docs/NEXT_STEPS.md.
    import cv2
    import numpy as np
    from grounded_memory.perception import world_motion

    rng = np.random.default_rng(1)
    scene = cv2.GaussianBlur(rng.integers(0, 255, (520, 680), dtype=np.uint8), (5, 5), 0)
    before = scene[20:500, 20:660].copy()
    panned = scene[12:492, 32:672].copy()  # the camera turned; nothing in the world moved
    still = world_motion(before, panned)
    assert still["world_motion"] < 0.02 and still["camera_motion"] > 0.01
    moved = panned.copy()
    moved[200:290, 300:400] = 255  # something entered the view while the camera turned
    found = world_motion(before, moved)
    assert 0.02 <= found["world_motion"] <= 0.25
    x, y, w, h = found["world_motion_box"]
    assert abs(x - 300 / 640) < 0.03 and abs(y - 200 / 480) < 0.03
    assert world_motion(np.zeros((480, 640), np.uint8), moved) is None  # nothing to track: no guess
