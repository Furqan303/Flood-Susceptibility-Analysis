# 🌊 Karachi Flood Susceptibility & Evacuation Routing

A Python geospatial pipeline that maps **where Karachi is likely to flood**, finds **which buildings and roads are at risk**, and plans a **safe evacuation route** on roads that stay passable. The results go into an **interactive web dashboard**.

It combines terrain analysis (DEM, slope, TWI, distance to rivers), land cover, rainfall, and recorded flood locations to train a **Random Forest** model. The model gives every pixel of the city a flood probability.

---

## ✨ What it does

| Phase | Notebook / Script | Output |
|---|---|---|
| **1. Data preparation** | `reproject.py`, `gaza.py` (OSM downloader template) | LULC and rainfall rasters on the same grid as the DEM; OSM buildings, roads and water layers |
| **2. Terrain factors** | `phase2_terrain.ipynb` | `slope.tif`, `distance_to_river.tif`, `twi.tif` |
| **3. ML susceptibility model** | `phase3_terrain.ipynb` | Trained Random Forest + `flood_susceptibility_rf.tif` (probability 0–1) |
| **4. Exposure, routing & dashboard** | `phase4_exposure.ipynb` | `vulnerable_buildings.shp`, flooded/safe road network, evacuation route, `Karachi_Flood_Dashboard.html` |

```mermaid
flowchart LR
    A[DEM / LULC / Rainfall] --> B[reproject.py<br/>align to DEM grid]
    B --> C[Phase 2<br/>Slope · TWI · Dist. to river]
    C --> D[Phase 3<br/>Random Forest training]
    G[Ground-truth flood points] --> D
    D --> E[Flood susceptibility map]
    E --> F[Phase 4<br/>Buildings & roads at risk]
    F --> H[Safe evacuation route]
    F --> I[Interactive HTML dashboard]
```

### Flood conditioning factors
- **Elevation** (DEM)
- **Slope**: Horn method, with edge padding so pixels on the AOI border don't come out as NaN
- **Topographic Wetness Index (TWI)**: `ln(SCA / tan β)`, using `pysheds` (fill pits, fill depressions, resolve flats, D8 flow)
- **Distance to river**: Euclidean distance to rasterized waterways
- **Land use / land cover**: ESA WorldCover classes (10–95), one-hot encoded
- **Rainfall**

### Model performance (847 unique ground-truth locations)
| Validation | Accuracy | ROC-AUC | Brier |
|---|---|---|---|
| 5-fold stratified CV | 90.3 % | 0.959 | 0.084 |
| 5-fold **spatial block** CV (15 K-Means clusters) | 90.4 % | 0.960 | 0.085 |
| 70/30 holdout | 91.4 % | 0.971 | 0.075 |

Top predictors: **TWI** (0.32), **distance to river** (0.29), slope (0.15), elevation (0.13), rainfall (0.08).

### Exposure results
- **Pixels:** 14.4 % high risk (≥ 0.70), 18.7 % medium (0.40–0.70), 66.9 % low
- **Buildings (115,649):** 49,837 High · 29,778 Medium · 33,867 Low
- **Roads:** 41.6 % of segments marked impassable. Elevated bridges and viaducts stay passable. Tunnels and underpasses count as flooded from 0.40 risk.
- **Evacuation:** directed Dijkstra (respects one-way streets) from a high-risk building to the nearest reachable safe zone

---

## 📁 Project structure

```
Flood_susceptibility/
├── data/                         # Input & output rasters / vectors (not tracked, see below)
├── cache/                        # OSMnx Overpass cache (auto-generated)
├── reproject.py                  # Align LULC & rainfall to the DEM grid (EPSG:32642)
├── gaza.py                       # Template: download & clip OSM buildings/roads/water for an AOI
├── phase2_terrain.ipynb          # Slope, distance-to-river, TWI
├── phase3_terrain.ipynb          # Sample predictors, train/validate RF, predict susceptibility map
├── phase4_exposure.ipynb         # Building exposure, flooded roads, evacuation route, dashboard
└── Karachi_Flood_Dashboard.html  # Generated interactive map
```

---

## 🛠️ Setup (step by step)

### 1. Prerequisites
- **Windows, Linux or macOS**
- [**Miniconda**](https://docs.conda.io/en/latest/miniconda.html) or Anaconda (strongly recommended: GDAL/PROJ are hard to install with plain pip)
- [**Git**](https://git-scm.com/)
- ~8 GB RAM or more (city-wide prediction runs on ~4 million pixels)
- (Optional) A free [**MapTiler API key**](https://cloud.maptiler.com/account/keys/) for the dashboard basemap

### 2. Clone the repository
```bash
git clone https://github.com/<your-username>/Flood_susceptibility.git
cd Flood_susceptibility
```

### 3. Create the Conda environment
The project was built with **Python 3.11**. Create the environment in the project folder (`./env`):

```bash
conda create -p ./env -c conda-forge python=3.11 ^
    geopandas=1.1 rasterio=1.4 rioxarray pyogrio osmnx=2.1 ^
    pysheds xarray-spatial scipy scikit-learn rasterstats ^
    momepy networkx shapely matplotlib pandas openpyxl ^
    jupyter ipykernel
```
> On Linux/macOS, replace the `^` line continuations with `\`.

Or create a named environment:
```bash
conda create -n flood -c conda-forge python=3.11 geopandas rasterio rioxarray pyogrio osmnx pysheds xarray-spatial scipy scikit-learn rasterstats momepy networkx shapely matplotlib pandas openpyxl jupyter ipykernel
```

### 4. Activate the environment
```bash
conda activate ./env        # or: conda activate flood
```

> [!NOTE]
> The scripts set `PROJ_LIB`, `PROJ_DATA` and `GDAL_DATA` from `sys.prefix` themselves, so Conda on Windows needs no manual setup.

### 5. Prepare the input data
Put these files in the `data/` folder. All rasters use **NoData = -9999**, and the master grid is **WGS 84 / UTM zone 42N (EPSG:32642)**.

| File | Description | Suggested source |
|---|---|---|
| `DEM.tif` | Master DEM clipped to Karachi, EPSG:32642 | SRTM / Copernicus DEM 30 m |
| `raw_lulc.tif` | Land-cover raster (any CRS) | [ESA WorldCover](https://esa-worldcover.org/) |
| `raw_rainfall.tif` | Rainfall raster (any CRS) | CHIRPS / GPM IMERG |
| `waterway_clipped.shp` | Rivers / nullahs / streams | OpenStreetMap |
| `ground_truth_dataset.xlsx` | Sheet `Sheet1` with columns `Longitude`, `Latitude`, `Flood_Status` (1 = flooded, 0 = safe) | Field / historical flood records |
| `building2_utm42n.shp` | Building footprints with `osm_id` | OpenStreetMap |
| `road.shp` | Road edges with `osm_id, u, v, key, highway, oneway, bridge, tunnel, length_m` | OpenStreetMap (via OSMnx) |
| `karachi.shp` | AOI boundary with `NAME_2` field | GADM |

> [!TIP]
> `gaza.py` is a ready-made OSM downloader: it gets buildings, the drivable road network and hydrography with mirror fallback and retries, clips them strictly to an AOI, and reprojects them to UTM. To use it for Karachi, change `aoi_path`, `dem_path`, the output file names and `target_crs = "EPSG:32642"`, then run `python gaza.py`.

### 6. Run the pipeline (in order)

```bash
# Phase 1 – align LULC & rainfall to the DEM grid
python reproject.py

# Phases 2–4 – open and run each notebook top-to-bottom
jupyter notebook
```
1. `phase2_terrain.ipynb`: makes `slope.tif`, `distance_to_river.tif`, `twi.tif`
2. `phase3_terrain.ipynb`: trains the Random Forest and writes `flood_susceptibility_rf.tif`
3. `phase4_exposure.ipynb`: runs the building/road exposure analysis and evacuation route, and writes `Karachi_Flood_Dashboard.html`

> [!IMPORTANT]
> Run each notebook **in one session from top to bottom**. Later cells use variables from earlier ones (`rf_model`, `G_safe`, `edges`, `buildings`).

### 7. Set your MapTiler key (optional but recommended)
```powershell
# Windows PowerShell
$env:MAPTILER_API_KEY = "your_key_here"
```
```bash
# Linux / macOS
export MAPTILER_API_KEY="your_key_here"
```
Set it **before** you start Jupyter so the dashboard cell can read it.

### 8. View the dashboard
Open `Karachi_Flood_Dashboard.html` in any modern browser. Click a building to see its OSM ID, risk score and risk class.

---

## 🗺️ Risk classes

| Class | Flood probability | Building color |
|---|---|---|
| High | ≥ 0.70 | 🔴 Red |
| Medium | 0.40 – 0.70 | 🟠 Orange |
| Low | < 0.40 | 🟢 Green |

---

## ⚠️ Notes for GitHub

- **Large files:** `data/` (the building shapefile alone is several GB), `cache/`, `env/` and the generated dashboard (~66 MB) should **not** be committed. Suggested `.gitignore`:
  ```gitignore
  env/
  cache/
  data/
  *.html
  .ipynb_checkpoints/
  __pycache__/
  ```
  Use [Git LFS](https://git-lfs.com/) or an external link (Google Drive, Zenodo) if you want to share data.
- **API key:** `phase4_exposure.ipynb` has a fallback MapTiler key hard-coded. Remove it or rotate it before you publish, and use the `MAPTILER_API_KEY` environment variable instead.

---

## 🧰 Tech stack
`geopandas` · `rasterio` · `rioxarray` · `pysheds` · `xarray-spatial` · `scikit-learn` · `osmnx` · `momepy` · `networkx` · `rasterstats` · `shapely` · `MapTiler SDK JS`

## 📜 License
Add a license of your choice (e.g. MIT). OpenStreetMap data © OpenStreetMap contributors, ODbL.
