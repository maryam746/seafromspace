import numpy as np
from rasterio.transform import from_origin

from seafromspace.indices import baseline_masks, fdi
from seafromspace.vectorize import mask_to_features


def synthetic_scene(size=64, patch=False, cloud=False):
    shape = (size, size)
    b = {k: np.full(shape, v, "float32") for k, v in
         dict(B03=0.06, B04=0.03, B05=0.03, B06=0.02, B08=0.01, B11=0.005).items()}
    b["SCL"] = np.full(shape, 6, "uint8")
    if patch:  # floating matter: bright NIR, dark SWIR
        b["B08"][30:34, 30:34] = 0.15
        b["B06"][30:34, 30:34] = 0.06
        b["B11"][30:34, 30:34] = 0.02
    if cloud:
        b["SCL"][30:34, 30:34] = 9
    return b


def test_clean_water_has_no_detections():
    m = baseline_masks(synthetic_scene())
    assert not m["floating"].any() and not m["algae"].any()


def test_planted_patch_is_found():
    m = baseline_masks(synthetic_scene(patch=True))
    assert m["floating"][30:34, 30:34].all()
    assert m["floating"].sum() < 40


def test_cloud_is_masked():
    m = baseline_masks(synthetic_scene(patch=True, cloud=True))
    assert not m["floating"].any()


def test_fdi_higher_for_floating_matter():
    water = synthetic_scene()
    patch = synthetic_scene(patch=True)
    args = lambda s: (s["B04"], s["B06"], s["B08"], s["B11"])
    assert fdi(*args(patch))[31, 31] > fdi(*args(water))[31, 31]


def test_vectorize_outputs_geojson_polygon():
    mask = np.zeros((64, 64), bool)
    mask[10:20, 10:20] = True
    t = from_origin(300000, 2750000, 10, 10)  # UTM-like, metres
    feats = mask_to_features(mask, t, "EPSG:32642", "floating")
    assert len(feats) == 1
    assert feats[0]["properties"]["area_m2"] == 10 * 10 * 100
    assert feats[0]["geometry"]["type"] == "Polygon"


def test_split_bbox_covers_area():
    from seafromspace.pipeline import split_bbox
    boxes = split_bbox((0, 0, 4, 2), 2)
    assert len(boxes) == 4
    assert min(b[0] for b in boxes) == 0 and max(b[2] for b in boxes) == 4
    assert min(b[1] for b in boxes) == 0 and max(b[3] for b in boxes) == 2


def test_nodata_edge_is_ignored():
    b = synthetic_scene(patch=True)
    b["SCL"][30:34, 30:34] = 0  # outside the scene
    assert not baseline_masks(b)["floating"].any()


def test_land_with_dark_speckle_is_not_flagged():
    shape = (64, 64)
    land = dict(B03=0.10, B04=0.12, B05=0.14, B06=0.20, B08=0.30, B11=0.25)
    b = {k: np.full(shape, v, "float32") for k, v in land.items()}
    b["SCL"] = np.full(shape, 4, "uint8")
    for k, v in dict(B03=0.06, B04=0.03, B05=0.03, B06=0.02, B08=0.01, B11=0.005).items():
        b[k][::5, ::5] = v  # dark pixels that look like water (shadows, roofs)
    m = baseline_masks(b)
    assert not m["floating"].any() and not m["algae"].any()


def test_small_dark_pond_in_land_is_ignored():
    shape = (80, 80)
    land = dict(B03=0.10, B04=0.12, B05=0.14, B06=0.20, B08=0.30, B11=0.25)
    b = {k: np.full(shape, v, "float32") for k, v in land.items()}
    b["SCL"] = np.full(shape, 4, "uint8")
    for k, v in dict(B03=0.06, B04=0.03, B05=0.06, B06=0.02, B08=0.01, B11=0.005).items():
        b[k][20:50, 20:50] = v  # 900 px pond with algae-like signal
    m = baseline_masks(b)
    assert not m["algae"].any()


def test_algae_in_creek_like_water_is_ignored_but_open_sea_is_kept():
    size = 256
    b = synthetic_scene(size)  # open water everywhere
    for k, v in dict(B03=0.10, B04=0.12, B05=0.14, B06=0.20, B08=0.30, B11=0.25).items():
        for c in range(160, size, 24):  # 12 px wide land stripes: water fraction ~0.5
            b[k][:, c:c + 12] = v
    b["B05"][:, :150] = 0.06  # algae-like signal in the open sea (left part)
    b["SCL"][:, 160:] = 4
    m = baseline_masks(b)
    assert m["algae"][:, :100].any()
    assert not m["algae"][:, 190:].any()
