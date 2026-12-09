"""Find and read Sentinel-2 scenes from Microsoft Planetary Computer."""
import planetary_computer as pc
import rasterio
from pystac_client import Client
from rasterio.enums import Resampling
from rasterio.warp import transform_bounds
from rasterio.windows import from_bounds

from . import config as C


def search_scenes(bbox, start, end, max_cloud=C.MAX_CLOUD):
    """Newest first. start/end are ISO dates."""
    catalog = Client.open(C.STAC_URL, modifier=pc.sign_inplace)
    search = catalog.search(
        collections=[C.COLLECTION], bbox=bbox, datetime=f"{start}/{end}",
        query={"eo:cloud_cover": {"lt": max_cloud}},
    )
    return sorted(search.item_collection(), key=lambda i: i.datetime, reverse=True)


def read_scene(item, bbox, res=C.RES):
    """Read all bands for bbox onto the 10 m grid of B04.
    Returns (bands, transform, crs). B* are reflectance, SCL is uint8."""
    with rasterio.open(item.assets["B04"].href) as ref:
        l, b, r, t = transform_bounds("EPSG:4326", ref.crs, *bbox)
        win = from_bounds(l, b, r, t, transform=ref.transform).round_offsets().round_lengths()
        shape = (int(win.height), int(win.width))
        transform, crs = ref.window_transform(win), ref.crs

    bands = {}
    for name in (*C.BANDS, "SCL"):
        asset = item.assets[name]
        with rasterio.open(asset.href) as src:
            w = from_bounds(l, b, r, t, transform=src.transform)
            is_scl = name == "SCL"
            inside = (w.col_off >= 0 and w.row_off >= 0
                      and w.col_off + w.width <= src.width
                      and w.row_off + w.height <= src.height)
            # Outside the scene footprint: read blanks instead of stretching the edge
            arr = src.read(1, window=w, out_shape=shape, boundless=not inside, fill_value=0,
                           resampling=Resampling.nearest if is_scl else Resampling.bilinear)
        if is_scl:
            bands[name] = arr.astype("uint8")
        else:
            rb = (asset.extra_fields.get("raster:bands") or [{}])[0]
            bands[name] = arr.astype("float32") * rb.get("scale", 1e-4) + rb.get("offset", 0.0)
    return bands, transform, crs
