"""Spectral indices and the non-AI baseline detector."""
import numpy as np
from scipy import ndimage

from . import config as C

# Band centre wavelengths in nm (Sentinel-2A)
WL = {"B04": 664.6, "B08": 832.8, "B11": 1613.7}


def _nd(a, b):
    den = a + b
    return np.where(den == 0, 0.0, (a - b) / np.where(den == 0, 1.0, den))


def ndwi(green, nir):
    """Water index: positive over open water."""
    return _nd(green, nir)


def ndci(red_edge1, red):
    """Normalised difference chlorophyll index (B05, B04): algae proxy."""
    return _nd(red_edge1, red)


def fdi(b04, b06, b08, b11):
    """Floating Debris Index after Biermann et al. 2020.
    NIR minus a baseline interpolated from red-edge and SWIR.
    Check the constants against the paper before reporting results."""
    k = (WL["B08"] - WL["B04"]) / (WL["B11"] - WL["B04"]) * 10
    return b08 - (b06 + (b11 - b06) * k)


def large_water(water, min_px=C.MIN_WATER_PX):
    """Keep only big connected water bodies (the sea), dropping tiny dark patches."""
    labels, _ = ndimage.label(water)
    keep = np.bincount(labels.ravel()) >= min_px
    keep[0] = False
    return keep[labels]


def open_water_context(water, size=C.CONTEXT_PX, frac=C.OPEN_WATER_FRACTION):
    """True where most of the surrounding window is water. Removes detections on
    land, in cities and along tidal flats, where dark pixels look like water."""
    return ndimage.uniform_filter(water.astype("float32"), size=size) > frac


def baseline_masks(bands, fdi_thr=C.FDI_THRESHOLD, ndci_thr=C.NDCI_THRESHOLD):
    """bands: dict of reflectance arrays (B03,B04,B05,B06,B08,B11) + 'SCL'.
    Returns {'floating': bool mask, 'algae': bool mask}."""
    water = large_water(ndwi(bands["B03"], bands["B08"]) > 0)
    # Debris is bright in NIR so NDWI calls it land; closing fills such holes
    # inside water, giving candidate pixels that are surrounded by water.
    closed = ndimage.binary_closing(water, structure=np.ones((3, 3)), iterations=4)
    candidates = closed & ~water
    context = open_water_context(water)
    valid = ~ndimage.binary_dilation(np.isin(bands["SCL"], C.CLOUD_SCL), iterations=2)
    valid &= bands["SCL"] != 0  # SCL 0 = no data (outside the scene)
    for k in ("B03", "B04", "B08", "B11"):
        valid &= bands[k] > -0.05  # blank pixels become negative after the offset
    f = fdi(bands["B04"], bands["B06"], bands["B08"], bands["B11"])
    floating = candidates & context & (f > fdi_thr) & valid
    algae_ctx = open_water_context(water, C.ALGAE_CONTEXT_PX, C.ALGAE_OPEN_FRAC)
    algae = water & algae_ctx & (ndci(bands["B05"], bands["B04"]) > ndci_thr) & valid
    return {"floating": floating, "algae": algae}
