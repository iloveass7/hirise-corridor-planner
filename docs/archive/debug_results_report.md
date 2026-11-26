# Blank-Tile Bug — Step-by-Step Debug Results

---

## Step 1 — Confirm Scope (Full Scan)

### Status: ✅ Complete
An optimized parallel scan was run checking all tiles across every location. 

### Findings
- The blank-tile issue is a **whole-location failure** (100% of tiles are blank for affected locations).
- **13 locations in total** are affected: **7 in train, 2 in val, and 4 in test**. 

### Exact Blank Tile Counts
| Split | Location | Blank Tiles / Total Tiles | Blank Percentage |
|---|---|---|---|
| **train** | Canyon Walls_036307 | 377 / 377 | 100.0% |
| **train** | Dunes_017417 | 914 / 914 | 100.0% |
| **train** | Gullies_012241 | 855 / 855 | 100.0% |
| **train** | Gullies_014081 | 424 / 424 | 100.0% |
| **train** | Gullies_048983 | 615 / 615 | 100.0% |
| **train** | Volcanic_024877 | 336 / 336 | 100.0% |
| **train** | Volcanic_046252 | 763 / 763 | 100.0% |
| **val** | Gullies_012459 | 557 / 557 | 100.0% |
| **val** | Valleys_042016 | 617 / 617 | 100.0% |
| **test** | Dunes_020135 | 860 / 860 | 100.0% |
| **test** | Dunes_023106 | 747 / 747 | 100.0% |
| **test** | Gullies_005943 | 1286 / 1286 | 100.0% |
| **test** | Valleys_002814 | 1337 / 1337 | 100.0% |

All other locations across all splits have 0% blank tiles.

---

## Step 2 — Check Raw Source Files

### Status: ✅ Complete
Checked raw browse JP2 files in `data/raw/hirise_browse/` and aligned browse GeoTIFFs in `data/processed/aligned/`.

### Findings
- **Raw JP2 sources are fully intact**: All 50 raw JP2 files exist and range from 39 MB to 679 MB.
- **Aligned TIF files are corrupt/empty**: For the 13 affected locations, the aligned `.tif` files are abnormally small (~171 KB to ~724 KB), indicating they contain almost no data.

---

## Step 3 — Open Raw Source Directly (Bypass Pipeline)

### Status: ✅ Complete
Opened the aligned `.tif` files directly with `rasterio` bypassing `TilePair`.

### Findings
- The raw source files contain valid imagery (with high standard deviation).
- The aligned TIFs for the 13 affected locations are **entirely zeros (mean=0.0, std=0.0)**.
- Therefore, the bug occurs in the alignment step (`gdalwarp` execution in `src/data/hirise_loader.py`).

---

## Step 4 — Compare CRS / Extent (Blank vs Clean)

### Status: ✅ Complete
Compared DEM GeoTIFF vs Browse GeoTIFF CRS projections for working and blank locations.

### Findings
The blank locations use a PDS-style browse JP2 metadata layout where the latitude parallel is encoded incorrectly:
* **Blank Location (e.g., Dunes_020135)**:
  * **DEM CRS**: Uses `standard_parallel_1 = 15`.
  * **Browse CRS**: Uses `latitude_of_origin = 15` and sets `standard_parallel_1 = 0` (equator).
* **Clean Location (e.g., Dunes_003101)**:
  * Both DEM and Browse CRSs match exactly (`standard_parallel_1 = -45`).

Because `gdalwarp` reprojects the browse image using `standard_parallel_1 = 0` literally, it projects the browse data to the equator while the DEM remains at latitude ±15° to ±55°. This causes **zero spatial overlap** between the two grids, forcing `gdalwarp` to silently output an all-zero image.

---

## Step 5 — Trace Tiling Script for Split-Dependent Logic

### Status: ✅ Complete
- Inspected `tile_dataset.py`, `tiling.py`, and `hirise_loader.py`.
- **No split-dependent logic was found**. The bug is not split-dependent; it simply affects any location whose browse JP2 uses PDS-style metadata. 
- The earlier observation that train had "0% blanks" was a scanning artifact of checking only the first 10 tiles (which were rejected due to empty validity/nodata masks). A full check reveals **7 train locations** are also affected.
- *Note*: The trained CNN was therefore trained on 22 clean locations instead of the intended 29.

---

## Step 6 — Fix and Regenerate

### Status: ❌ Pending (Awaiting Fix Implementation)

We need to add a CRS normalization helper in [src/data/hirise_loader.py](file:///D:/Physics%20Aware%20-%20Graphical%20Neural%20Network%20for%20Planetary%20Path%20Planning/pa-gnn/src/data/hirise_loader.py) to check for the PDS-style CRS and override `standard_parallel_1` with `latitude_of_origin`'s value before invoking `gdalwarp`.

### Commands to Run After implementing the Fix:

**1. Clean up the 13 blank aligned files:**
Run this in PowerShell:
```powershell
$bad = @(
    "ESP_020135_2000_RED_A_01_ORTHO_aligned.tif",
    "ESP_023106_1390_RED_A_01_ORTHO_aligned.tif",
    "ESP_016916_1655_RED_A_01_ORTHO_aligned.tif",
    "ESP_042016_1495_RED_A_01_ORTHO_aligned.tif",
    "PSP_002814_2055_RED_A_01_ORTHO_aligned.tif",
    "ESP_011428_1380_RED_C_01_ORTHO_aligned.tif",
    "ESP_012314_1450_RED_A_01_ORTHO_aligned.tif",
    "ESP_012241_1440_RED_A_01_ORTHO_aligned.tif",
    "ESP_048983_1420_RED_A_01_ORTHO_aligned.tif",
    "ESP_014147_1440_RED_B_01_ORTHO_aligned.tif",
    "ESP_024877_1465_RED_A_01_ORTHO_aligned.tif",
    "ESP_046107_1975_RED_A_01_ORTHO_aligned.tif",
    "ESP_036307_1665_RED_A_01_ORTHO_aligned.tif"
)
foreach ($f in $bad) { Remove-Item "data\processed\aligned\$f" -ErrorAction SilentlyContinue }
```

**2. Re-run DEM alignment preprocessing:**
```powershell
conda activate research
python scripts/process_dems.py
```

**3. Regenerate all tile datasets:**
```powershell
python scripts/tile_dataset.py --overwrite
```

---

## Step 7 — Re-Run Scope Scan

### Status: ❌ Pending (Run after Step 6)

### Command to Run:
```powershell
python x.py
```
*Expected Result*: Zero blank locations should be reported.

---

## Step 8 — Re-Verify Existing Checkpoint

### Status: ❌ Pending (Run after Step 7)

### Commands to Run:
```powershell
python scripts/verify_cnn.py --split val
python scripts/verify_cnn.py --split test
```

---

## Step 9 — Retraining Decision

### Status: ❌ Pending (Decide after Step 8)
* Since **7 training locations** were completely blank (representing 24% of the training dataset), the currently trained model (`cnn_epoch_0010.pt` or `cnn_best.pt`) has never seen proper imagery for these locations.
* Once the data is fixed, you should retrain the CNN model using:
```powershell
python scripts/train_cnn.py
```
