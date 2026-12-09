import json
from collections import defaultdict

g = json.load(open("web/data/latest.geojson"))
tot = defaultdict(lambda: [0, 0])
for f in g["features"]:
    c = f["properties"]["class"]
    tot[c][0] += 1
    tot[c][1] += f["properties"]["area_m2"]
for c, (n, a) in tot.items():
    print(f"{c}: {n} polygons, {a / 1e6:.2f} km2")
for f in sorted(g["features"], key=lambda f: -f["properties"]["area_m2"])[:5]:
    x, y = f["geometry"]["coordinates"][0][0]
    print(f["properties"]["class"], f["properties"]["area_m2"], "m2 near lat", round(y, 4), "lon", round(x, 4))