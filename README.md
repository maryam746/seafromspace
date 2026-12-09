# SeaFromSpace

Open-source mapping of floating debris, foam and algae along the Karachi coast from free Sentinel-2 satellite imagery, with a public web map that updates weekly.

**Status: early build.** The data pipeline, spectral-index baseline, vectoriser, map and weekly job are written and the baseline logic is unit-tested on synthetic scenes. The live data fetch and the U-Net training script have **not been run yet**. There are no accuracy results yet, so none are claimed.

## How it works
1. `data.py` finds the newest low-cloud Sentinel-2 L2A scene over the bounding box (Microsoft Planetary Computer, no account needed) and reads bands onto a 10 m grid.
2. `indices.py` runs the non-AI baseline: a Floating Debris Index for floating matter and a chlorophyll index for algae, with water and cloud masks.
3. `vectorize.py` converts masks to polygons in WGS84.
4. `pipeline.py` writes `web/data/latest.geojson`; `web/index.html` shows it on a Leaflet map.
5. `.github/workflows/weekly.yml` reruns the pipeline every Monday and commits the new data. Deploy `web/` on Vercel and it redeploys on each push.

## Run it
```
pip install -r requirements.txt
python -m pytest
python -m seafromspace.pipeline          # set PYTHONPATH=src first (PowerShell: $env:PYTHONPATH="src")
cd web; python -m http.server 8000       # open http://localhost:8000
```

## Train the model (Colab/Kaggle GPU)
Download MARIDA, then `python scripts/train_unet.py --data <patches folder>`. Compare it against the baseline on the official test split and fill in the table below.

## Results (to fill in)
| Method | Test F1 | mIoU | Notes |
|---|---|---|---|
| FDI/NDCI baseline | TBD | TBD | |
| U-Net (MARIDA) | TBD | TBD | |
| U-Net on Karachi, no retraining | TBD | TBD | domain-shift study |

## Roadmap
1. Run the pipeline on real scenes and tune thresholds
2. Train and compare the U-Net
3. Uncertainty on the map (ensembles, calibration)
4. Cross-coast domain-shift study
5. Sentinel-1 radar fusion (cloud cover, oil slicks)
6. Temporal consistency across dates
7. Alerts, open API, feedback loop, write-up

## Limits
Sentinel-2 pixels are 10 m, so only larger floating patches are visible. Clouds block optical imagery. The spectral baseline confuses debris with foam, waves and some sediment. Local ground truth is limited. Verify the FDI constants against the original paper before reporting results.

## References (verify before citing)
- Kikaki et al., MARIDA: a benchmark for marine debris detection from Sentinel-2 (PLOS ONE, 2022)
- Biermann et al., Finding plastic patches in coastal waters using optical satellite data (Scientific Reports, 2020)

MIT licence.
