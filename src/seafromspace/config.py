"""Central settings. Thresholds are starting points: tune them on MARIDA."""
KARACHI_BBOX = (66.8, 24.6, 67.3, 25.0)  # lon_min, lat_min, lon_max, lat_max
STAC_URL = "https://planetarycomputer.microsoft.com/api/stac/v1"
COLLECTION = "sentinel-2-l2a"
BANDS = ("B03", "B04", "B05", "B06", "B08", "B11")
RES = 10               # metres per pixel for the analysis grid
MAX_CLOUD = 30         # scene-level cloud cover limit (%)
FDI_THRESHOLD = 0.01   # floating-matter index threshold (tune!)
NDCI_THRESHOLD = 0.05  # chlorophyll/algae index threshold (tune!)
MIN_AREA_M2 = 300      # drop polygons smaller than ~3 pixels
CLOUD_SCL = (3, 8, 9, 10)  # shadow, cloud medium/high, cirrus
CONTEXT_PX = 31           # window (pixels) used to check we are in open water
OPEN_WATER_FRACTION = 0.6  # share of that window that must be water
MIN_WATER_PX = 2000        # ignore water bodies smaller than ~0.2 km2 (ponds, roofs, shadows)
ALGAE_CONTEXT_PX = 101     # algae must sit in a ~1 km window that is almost all water
ALGAE_OPEN_FRAC = 0.9      # keeps creeks, mangroves and tidal flats out
