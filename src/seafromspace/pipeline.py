"""Fetch the latest usable scene, detect floating matter and algae, write GeoJSON.

    python -m seafromspace.pipeline --out web/data/latest.geojson

The area is processed in tiles so it fits in memory on a normal laptop.
Polygons that cross a tile edge may be split in two (fine for now).
"""
import argparse
import json
from datetime import date, timedelta
from pathlib import Path

from . import config as C
from .data import read_scene, search_scenes
from .indices import baseline_masks
from .vectorize import mask_to_features


def split_bbox(bbox, n):
    """Cut (lon_min, lat_min, lon_max, lat_max) into n x n sub-boxes."""
    x0, y0, x1, y1 = bbox
    dx, dy = (x1 - x0) / n, (y1 - y0) / n
    return [(x0 + i * dx, y0 + j * dy, x0 + (i + 1) * dx, y0 + (j + 1) * dy)
            for j in range(n) for i in range(n)]


def run(bbox, days, out, max_cloud, tiles=4):
    end = date.today()
    start = end - timedelta(days=days)
    items = search_scenes(bbox, start.isoformat(), end.isoformat(), max_cloud)
    meta = {"method": "spectral-baseline", "bbox": list(bbox), "generated": end.isoformat()}
    feats = []
    if not items:
        meta["status"] = "no usable scene in window"
    else:
        item = items[0]
        for k, sub in enumerate(split_bbox(bbox, tiles), 1):
            bands, transform, crs = read_scene(item, sub)
            for label, mask in baseline_masks(bands).items():
                feats += mask_to_features(mask, transform, crs, label)
            del bands
            print(f"tile {k}/{tiles * tiles} done, {len(feats)} features so far")
        meta.update(status="ok", scene=item.id, scene_date=item.datetime.date().isoformat(),
                    cloud_cover=item.properties.get("eo:cloud_cover"))
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps({"type": "FeatureCollection", "features": feats,
                                     "metadata": meta}))
    print(f"{len(feats)} features -> {out} ({meta['status']})")


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--bbox", type=float, nargs=4, default=C.KARACHI_BBOX)
    p.add_argument("--days", type=int, default=30)
    p.add_argument("--max-cloud", type=float, default=C.MAX_CLOUD)
    p.add_argument("--tiles", type=int, default=4, help="n x n tiles; raise if memory is tight")
    p.add_argument("--out", default="web/data/latest.geojson")
    a = p.parse_args()
    run(tuple(a.bbox), a.days, a.out, a.max_cloud, a.tiles)
