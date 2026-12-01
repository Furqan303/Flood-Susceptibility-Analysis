import os
import sys
from pathlib import Path

os.environ["PROJ_LIB"] = os.path.join(sys.prefix, "Library", "share", "proj")
os.environ["PROJ_DATA"] = os.environ["PROJ_LIB"]
os.environ["GDAL_DATA"] = os.path.join(sys.prefix, "Library", "share", "gdal")

import numpy as np
import rasterio
from rasterio.crs import CRS
from rasterio.warp import Resampling, reproject

DATA_DIR = Path("data") if Path("data").exists() else Path(r"D:/VS-file/Flood_susceptibility/data")
NODATA = -9999.0
TARGET_CRS = CRS.from_epsg(32642)

def reproject_and_align(src_path, dst_path, template_path, resampling_method):
    # Read the master grid geometry and AOI mask from DEM.tif
    with rasterio.open(template_path) as ref:
        dst_crs = TARGET_CRS
        dst_transform = ref.transform
        dst_width = ref.width
        dst_height = ref.height
        dem_arr = ref.read(1)
        aoi_mask = (dem_arr != NODATA) & np.isfinite(dem_arr)

        if ref.crs != TARGET_CRS:
            raise ValueError(f"Template DEM CRS is {ref.crs}, expected EPSG:32642.")

        out_meta = ref.meta.copy()
        out_meta.update(
            crs=dst_crs,
            dtype=rasterio.float32,
            nodata=NODATA,
            compress="lzw",
            tiled=True,
        )

    # Prepare empty output array filled with NODATA
    dst_arr = np.full((dst_height, dst_width), NODATA, dtype=np.float32)

    # Reproject and snap source raster to match DEM.tif
    with rasterio.open(src_path) as src:
        print(f"Reprojecting {src_path.name} ({src.crs}) -> EPSG:32642...")
        reproject(
            source=rasterio.band(src, 1),
            destination=dst_arr,
            src_transform=src.transform,
            src_crs=src.crs,
            src_nodata=src.nodata,
            dst_transform=dst_transform,
            dst_crs=dst_crs,
            dst_nodata=NODATA,
            resampling=resampling_method,
        )

    # Enforce the exact same AOI mask as DEM.tif
    dst_arr = np.where(aoi_mask & np.isfinite(dst_arr), dst_arr, NODATA).astype(np.float32)

    # Save aligned raster
    with rasterio.open(dst_path, "w", **out_meta) as dst:
        dst.write(dst_arr, 1)

    valid_vals = dst_arr[(dst_arr != NODATA) & np.isfinite(dst_arr)]
    print(
        f"Saved {dst_path.name} | Shape={dst_arr.shape}, Valid={len(valid_vals):,}, "
        f"Range=[{valid_vals.min():.2f}, {valid_vals.max():.2f}]"
    )


dem_path = DATA_DIR / "DEM.tif"

# File 1: Categorical raster (use nearest neighbor)
reproject_and_align(
    src_path=DATA_DIR / "raw_lulc.tif",
    dst_path=DATA_DIR / "lulc.tif",
    template_path=dem_path,
    resampling_method=Resampling.nearest,
)

# File 2: Continuous raster (use bilinear interpolation)
reproject_and_align(
    src_path=DATA_DIR / "raw_rainfall.tif",
    dst_path=DATA_DIR / "rainfall.tif",
    template_path=dem_path,
    resampling_method=Resampling.bilinear,
)
with (
    rasterio.open(DATA_DIR / "DEM.tif") as dem,
    rasterio.open(DATA_DIR / "lulc.tif") as lulc,
    rasterio.open(DATA_DIR / "rainfall.tif") as rain,
):
    for name, r in [("lulc.tif", lulc), ("rainfall.tif", rain)]:
        assert r.crs == CRS.from_epsg(32642), f"{name}: wrong CRS ({r.crs})"
        assert r.shape == dem.shape, f"{name}: shape mismatch ({r.shape} vs {dem.shape})"
        assert r.transform == dem.transform, f"{name}: transform mismatch"
        print(f"OK: {name} perfectly matches DEM.tif (EPSG:32642, {r.shape})")

