"""Step 1: extract the five target crops from harmonized LUCAS (ST_LUCAS v2.0.1).

One row per unique LUCAS point. A point surveyed several times can show
different crops (rotation); we keep the rarest target crop seen there so the
rare classes (tomato, potato) are not lost. Large classes are then capped.
Output: data/processed/lucas_points.csv
"""
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import RAW, PROCESSED, LUCAS_CODES, CLASS_CAP, SEED

con = sqlite3.connect(RAW / "lucas" / "lucas_points.gpkg")
codes = ",".join(f"'{c}'" for c in LUCAS_CODES)
df = pd.read_sql(
    f'select point_id, nuts0, nuts2, survey_year, lc1, gps_lat, gps_long, th_lat, th_long '
    f'from "ms.lucas_points" where lc1 in ({codes})', con)
print("raw observations:", len(df))

df["crop"] = df["lc1"].map(LUCAS_CODES)
# theoretical grid coordinates are the stable point location; fall back to GPS
df["lat"] = df["th_lat"].fillna(df["gps_lat"])
df["lon"] = df["th_long"].fillna(df["gps_long"])
df = df.dropna(subset=["lat", "lon"])
df = df[(df.lat.between(27, 72)) & (df.lon.between(-32, 45))]

freq = df["crop"].value_counts()
df["rarity"] = df["crop"].map(freq)
# rarest crop per point, ties -> most recent survey
df = df.sort_values(["point_id", "rarity", "survey_year"], ascending=[True, True, False])
pts = df.groupby("point_id").first().reset_index()
pts["n_crops_seen"] = df.groupby("point_id")["crop"].nunique().values
print("unique points per crop:\n", pts["crop"].value_counts())

rng = np.random.default_rng(SEED)
keep = []
for crop, g in pts.groupby("crop"):
    if len(g) > CLASS_CAP:
        g = g.iloc[rng.choice(len(g), CLASS_CAP, replace=False)]
    keep.append(g)
out = pd.concat(keep).sample(frac=1, random_state=SEED).reset_index(drop=True)
out = out[["point_id", "crop", "nuts0", "nuts2", "survey_year", "lat", "lon", "n_crops_seen"]]
out.to_csv(PROCESSED / "lucas_points.csv", index=False)
print("kept:", len(out), "\n", out["crop"].value_counts(), "\ncountries:", out.nuts0.nunique())
