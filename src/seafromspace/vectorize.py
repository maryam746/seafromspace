"""Turn boolean masks into GeoJSON polygons in WGS84."""
from rasterio import features
from rasterio.warp import transform_geom

from . import config as C


def _ring_area(ring):
    s = 0.0
    for (x1, y1), (x2, y2) in zip(ring, ring[1:]):
        s += x1 * y2 - x2 * y1
    return abs(s) / 2.0


def _area(geom):
    rings = geom["coordinates"]
    return _ring_area(rings[0]) - sum(_ring_area(r) for r in rings[1:])


def mask_to_features(mask, transform, crs, label, min_area=C.MIN_AREA_M2):
    out = []
    for geom, _ in features.shapes(mask.astype("uint8"), mask=mask, transform=transform):
        area = _area(geom)  # metres squared, since the CRS is UTM
        if area < min_area:
            continue
        out.append({
            "type": "Feature",
            "geometry": transform_geom(crs, "EPSG:4326", geom),
            "properties": {"class": label, "area_m2": round(area)},
        })
    return out
