# nbf-greenscape-geoai-dsn

RGB-to-polygon vegetation segmentation pipeline for the **GreenScape GeoAI Vegetation Segmentation Challenge** (DSN × HOT), maintained by **NICEBOLDFIRM NIG LTD / NICEBOLDFIRM ROYAL COMMUNICATIONS**.

## Quickstart
```bash
python -m venv .venv
source .venv/bin/activate  # or .venv\Scripts\Activate.ps1 on Windows
pip install -r requirements.txt
python src/models/train_segformer.py
python src/inference/inference_and_polygonize.py

