# CUDA Fun: WRI + NAIP Powerplant Detection

This project builds a workflow for detecting power generation sites using NAIP imagery and WRI power plant points, then extends to year-over-year change detection.

## Current Status (Implemented)

### 1) WRI Data Loader
- Loads WRI Global Power Plant Database.
- Can create a georeferenced shapefile (EPSG:3857) for overlay with NAIP/Sentinel outputs.
- Default filter is USA (`country_filter="USA"`).

Key files:
- `src/loaders/wri_powerplants.py`
- `src/loaders/test_wri_loader_df.py`
- `src/loaders/test_wri_shapefile.py`

### 2) Sentinel-2 L2A Loader (Planetary Computer)
- Fetches Sentinel-2 L2A (surface reflectance) with B02/B03/B04/B08 (+ optional B11/B12), SCL masking, and a median composite.
- Writes a georeferenced GeoTIFF.

Key files:
- `src/loaders/sentinel2_pc.py`
- `src/loaders/test_sentinel2_pc.py`

### 3) NAIP Loader (Planetary Computer)
- Fetches NAIP imagery and creates a median composite for a small AOI.
- Writes a georeferenced GeoTIFF aligned to a single grid.

Key files:
- `src/loaders/naip_pc.py`
- `src/loaders/test_naip_pc.py`

### 4) WRI → NAIP Chip Builder
- For each WRI point, downloads a **2 km x 2 km** NAIP chip centered on the plant.
- Skips any chip already on disk.
- Writes to `data/naip/naip_<gppd_id>.tif`.

Key files:
- `src/loaders/wri_naip_chips.py`
- `src/run_wri_naip_chips.py`

## Planned Workflow (High-Level)

1) **Grab chips around WRI points** (positives)
2) **Grab other chips** (negatives)
3) **Train a ViT** to detect categories of power generation sites
4) **Grab next year of NAIP data**
5) **Scan the full area** for power generation sites
6) **Compare with previous year** based on site existence/change

(Training steps and model details to be added later.)

## Next Steps (Detailed Plan)

### 1) Model selection (ViT)
- Target hardware: 16GB VRAM, 32GB RAM, 8-core CPU.
- Choose a **satellite-pretrained ViT** (e.g., small/base variants) with a lightweight classifier head.
- Start with **binary classification** (solar vs non-solar); optionally extend to capacity bins later.

### 2) Chip sizing + preprocessing
- Current NAIP chips are 2 km squares for positives (centered on WRI lat/lon).
- Negatives are stored as **384×384** NAIP tiles.
- **Simplest workflow (current):**
	- Positives: take a **centered 96×96** crop from each 2 km tile.
	- Negatives: take **one random 96×96** crop from each 384×384 tile.
	- Train with **350 positives + 350 negatives** (from 350 negative tiles).
- Model default: **MVRL/satmaepp_ViT-L_pretrain_fmow_rgb** (3-channel ViT-L pretrained at 224×224).
- Normalize by per-band stats; keep RGB (RGB+NIR if available).

### 3) Training dataset
- Positives: WRI solar plants (USA filter), using centered 224×224 crops.
- Negatives: random 224×224 crops from 384×384 NAIP tiles.
- Split by geography (avoid leakage) into train/val/test when scaling up and keep a held-out set of 100 positives/100 negatives for `eval_per_class` statistics.

### 4) Fine-tuning
- Freeze most of the backbone initially; train classifier head.
- Unfreeze later layers if needed.
- Track metrics: precision/recall, ROC-AUC, and false positives per km².

### 5) Detection / scanning
- Run sliding-window inference on NAIP tiles for a target year.
- Post-process with NMS/connected components to merge hits.

### 6) Change detection
- Run the same model on the next year’s NAIP.
- Compare detections to flag **new / removed / expanded** sites.

## Notes
- Data lives in `data/`.
- NAIP chips are stored in `data/naip/`.
- WRI CSV should be placed in `data/wri/global_power_plant_database.csv` (or use a `--wri-url` to download).