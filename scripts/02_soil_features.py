"""Step 2: SoilGrids 2.0 topsoil features at each LUCAS point.

The SoilGrids REST API allows ~5 requests/minute and point-sampling the 250 m
VRTs over HTTP takes ~1.2 s per point per layer (~37 h for our table). As
planned in the proposal's mitigation, we read raster files instead: one
Europe-sized window per layer from ISRIC's 1 km aggregated GeoTIFFs (and the
WRB soil-type map through its overviews), then look up every point locally.

Output: data/processed/soil_features.csv
"""
import os
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio
from rasterio.enums import Resampling
from rasterio.warp import transform
from rasterio.windows import from_bounds

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import PROCESSED, CACHE

os.environ.update(GDAL_DISABLE_READDIR_ON_OPEN="EMPTY_DIR", GDAL_HTTP_MULTIRANGE="YES",
                  GDAL_HTTP_MAX_RETRY="5", GDAL_HTTP_RETRY_DELAY="3")

BASE = "/vsicurl/https://files.isric.org/soilgrids/latest"
PROPS = {  # name: (conversion factor to conventional units, unit)
    "clay": (0.1, "%"), "sand": (0.1, "%"), "silt": (0.1, "%"),
    "phh2o": (0.1, "pH"), "soc": (0.1, "g/kg"), "cec": (0.1, "cmol/kg"),
    "nitrogen": (0.01, "g/kg"), "bdod": (0.01, "kg/dm3"),
}
DEPTHS = ["0-5cm", "15-30cm"]
WIN_CACHE = CACHE / "soilgrids"
WIN_CACHE.mkdir(exist_ok=True)


def lookup(arr, rows, cols, nodata, radius=2):
    """Value at (row, col); if nodata, nearest valid cell within `radius`."""
    out = np.full(len(rows), np.nan)
    H, W = arr.shape
    for i, (r, c) in enumerate(zip(rows, cols)):
        if not (0 <= r < H and 0 <= c < W):
            continue
        v = arr[r, c]
        if v != nodata:
            out[i] = v
            continue
        best = None
        for d in range(1, radius + 1):
            r0, r1, c0, c1 = max(r - d, 0), min(r + d + 1, H), max(c - d, 0), min(c + d + 1, W)
            patch = arr[r0:r1, c0:c1]
            ok = np.argwhere(patch != nodata)
            if len(ok):
                rr, cc = ok[np.argmin(((ok + [r0 - r, c0 - c]) ** 2).sum(1))]
                best = patch[rr, cc]
                break
        if best is not None:
            out[i] = best
    return out


def read_window(url, lon, lat, key, decimate=1):
    """Read (and cache) the window covering all points; return array, rows, cols, nodata."""
    cache = WIN_CACHE / f"{key}.npz"
    with rasterio.open(url) as src:
        xs, ys = transform("EPSG:4326", src.crs, list(lon), list(lat))
        xs, ys = np.asarray(xs), np.asarray(ys)
        pad = 0.1 if src.crs.is_geographic else 10_000  # degrees vs metres
        win = from_bounds(xs.min() - pad, ys.min() - pad, xs.max() + pad, ys.max() + pad,
                          src.transform).round_offsets().round_lengths()
        wt = src.window_transform(win)
        nodata = src.nodata if src.nodata is not None else 255
        if cache.exists():
            arr = np.load(cache)["arr"]
        else:
            shape = (int(win.height // decimate), int(win.width // decimate))
            arr = src.read(1, window=win, out_shape=shape, resampling=Resampling.nearest)
            np.savez_compressed(cache, arr=arr)
        sx = win.width / arr.shape[1]
        sy = win.height / arr.shape[0]
        cols = ((xs - wt.c) / wt.a / sx).astype(int)
        rows = ((ys - wt.f) / wt.e / sy).astype(int)
        return arr, rows, cols, nodata


def main():
    pts = pd.read_csv(PROCESSED / "lucas_points.csv")
    feats = pts[["point_id"]].copy()
    for prop, (k, unit) in PROPS.items():
        for depth in DEPTHS:
            url = f"{BASE}/data_aggregated/1000m/{prop}/{prop}_{depth}_mean_1000.tif"
            arr, rows, cols, nodata = read_window(url, pts.lon, pts.lat, f"{prop}_{depth}")
            v = lookup(arr, rows, cols, nodata) * k
            feats[f"{prop}_{depth.replace('-', '_')}"] = v
            print(f"{prop:9s} {depth:8s} [{unit}] missing={np.isnan(v).mean():.1%} "
                  f"median={np.nanmedian(v):.2f}", flush=True)
    # WRB reference soil group (most probable class), 250 m map read at ~1 km via overviews
    arr, rows, cols, nodata = read_window(f"{BASE}/data/wrb/MostProbable.vrt",
                                          pts.lon, pts.lat, "wrb", decimate=4)
    wrb = lookup(arr, rows, cols, nodata)
    feats["wrb_class"] = wrb
    print("wrb missing:", np.isnan(wrb).mean(), "classes:", pd.Series(wrb).nunique())
    feats.to_csv(PROCESSED / "soil_features.csv", index=False)
    print("saved", feats.shape)


if __name__ == "__main__":
    main()
