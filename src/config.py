"""Shared paths and constants for the Group 14 project."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
RAW = DATA / "raw"
CACHE = DATA / "cache"
PROCESSED = DATA / "processed"
RESULTS = ROOT / "results"
FIGS = RESULTS / "figures"
TABLES = RESULTS / "tables"
for p in (CACHE, PROCESSED, FIGS, TABLES):
    p.mkdir(parents=True, exist_ok=True)

SEED = 5644

# LUCAS land-cover codes for the five target crops
CROPS = ["maize", "potato", "tomato", "apple", "grape"]
LUCAS_CODES = {"B16": "maize", "B21": "potato", "B42": "tomato", "B71": "apple", "B82": "grape"}
CLASS_CAP = 1500  # large classes are capped at this many unique points

# PlantVillage folder prefix -> crop
PV_PREFIX = {"Corn_(maize)": "maize", "Potato": "potato", "Tomato": "tomato",
             "Apple": "apple", "Grape": "grape"}
