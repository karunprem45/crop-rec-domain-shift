"""Step 3: climate features from WorldClim 2.1 monthly normals (1970-2000, 10 arc-min).

Deviation from the proposal: Open-Meteo's free tier weights one year of daily
data at one location as ~26 calls against a 10,000/day limit, so ERA5 for our
~1,500 unique 0.5-degree cells would take days per year of data. WorldClim gives
long-term monthly normals at similar resolution (~18 km vs ERA5 ~25 km), which
also suits the label "crop typically grown here" better than a single year.

Features (10): annual mean temp, Apr-Sep mean temp, coldest-month min temp,
warmest-month max temp, annual temp range, growing degree days (base 10 C),
annual precip, Apr-Sep precip, precip seasonality (CV), driest-month precip.
Output: data/processed/climate_features.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import rasterio

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import RAW, PROCESSED

WC = RAW / "worldclim"
DAYS = np.array([31, 28, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31])
GS = slice(3, 9)  # April..September


def sample_months(var, lon, lat):
    out = []
    for m in range(1, 13):
        with rasterio.open(WC / var / f"wc2.1_10m_{var}_{m:02d}.tif") as src:
            band = src.read(1, masked=True)
            r, c = rasterio.transform.rowcol(src.transform, lon, lat)
            r, c = np.asarray(r), np.asarray(c)
            r, c = np.clip(r, 0, src.height - 1), np.clip(c, 0, src.width - 1)
            v = band[r, c].astype(float).filled(np.nan)
            # coastal points can fall in an ocean cell: use mean of valid 3x3 neighbours
            for i in np.where(np.isnan(v))[0]:
                w = band[max(r[i] - 1, 0):r[i] + 2, max(c[i] - 1, 0):c[i] + 2]
                v[i] = w.mean() if w.count() else np.nan
            out.append(v)
    return np.stack(out, 1)  # (n_points, 12)


def main():
    pts = pd.read_csv(PROCESSED / "lucas_points.csv")
    lon, lat = pts.lon.values, pts.lat.values
    tavg, tmin, tmax, prec = (sample_months(v, lon, lat) for v in ("tavg", "tmin", "tmax", "prec"))
    f = pd.DataFrame({"point_id": pts.point_id})
    f["t_annual_mean"] = tavg.mean(1)
    f["t_gs_mean"] = tavg[:, GS].mean(1)
    f["t_coldest_min"] = tmin.min(1)
    f["t_warmest_max"] = tmax.max(1)
    f["t_annual_range"] = f.t_warmest_max - f.t_coldest_min
    f["gdd_base10"] = (np.clip(tavg - 10, 0, None) * DAYS).sum(1)
    f["p_annual"] = prec.sum(1)
    f["p_gs"] = prec[:, GS].sum(1)
    f["p_seasonality_cv"] = prec.std(1) / (prec.mean(1) + 1e-6)
    f["p_driest_month"] = prec.min(1)
    print(f.describe().T[["mean", "min", "max"]].round(1))
    print("missing per column:\n", f.isna().sum()[f.isna().sum() > 0])
    f.to_csv(PROCESSED / "climate_features.csv", index=False)


if __name__ == "__main__":
    main()
