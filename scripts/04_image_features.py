"""Step 4: extract hand-crafted features from PlantVillage (lab) and PlantDoc (field).

PlantVillage: all 25 classes of the five crops (training domain).
PlantDoc: train + test folders pooled; only classes that map onto one of the 25
PlantVillage classes are kept (field test domain; we never train on it).
Outputs: data/processed/img_features_{plantvillage,plantdoc}.parquet
"""
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import RAW, PROCESSED, PV_PREFIX
from src.image_features import extract, feature_names

# PlantDoc folder -> PlantVillage class
PD_MAP = {
    "Apple Scab Leaf": "Apple___Apple_scab",
    "Apple leaf": "Apple___healthy",
    "Apple rust leaf": "Apple___Cedar_apple_rust",
    "Corn Gray leaf spot": "Corn_(maize)___Cercospora_leaf_spot Gray_leaf_spot",
    "Corn leaf blight": "Corn_(maize)___Northern_Leaf_Blight",
    "Corn rust leaf": "Corn_(maize)___Common_rust_",
    "Potato leaf early blight": "Potato___Early_blight",
    "Potato leaf late blight": "Potato___Late_blight",
    "Tomato Early blight leaf": "Tomato___Early_blight",
    "Tomato Septoria leaf spot": "Tomato___Septoria_leaf_spot",
    "Tomato leaf bacterial spot": "Tomato___Bacterial_spot",
    "Tomato leaf late blight": "Tomato___Late_blight",
    "Tomato leaf mosaic virus": "Tomato___Tomato_mosaic_virus",
    "Tomato leaf yellow virus": "Tomato___Tomato_Yellow_Leaf_Curl_Virus",
    "Tomato leaf": "Tomato___healthy",
    "Tomato mold leaf": "Tomato___Leaf_Mold",
    "Tomato two spotted spider mites leaf": "Tomato___Spider_mites Two-spotted_spider_mite",
    "grape leaf black rot": "Grape___Black_rot",
    "grape leaf": "Grape___healthy",
}
IMG_EXT = {".jpg", ".jpeg", ".png", ".bmp"}


def crop_of(cls):
    return PV_PREFIX[cls.split("___")[0]]


def manifest():
    rows = []
    for d in sorted((RAW / "plantvillage" / "raw" / "color").iterdir()):
        if d.is_dir() and d.name.split("___")[0] in PV_PREFIX:
            rows += [("plantvillage", str(p), d.name) for p in d.iterdir()
                     if p.suffix.lower() in IMG_EXT]
    for split in ("train", "test"):
        for d in sorted((RAW / "plantdoc" / split).iterdir()):
            if d.name in PD_MAP:
                rows += [("plantdoc", str(p), PD_MAP[d.name]) for p in d.iterdir()
                         if p.suffix.lower() in IMG_EXT]
    m = pd.DataFrame(rows, columns=["source", "path", "label"])
    m["crop"] = m["label"].map(crop_of)
    return m


def safe_extract(path):
    try:
        return extract(path)
    except Exception as e:  # corrupt/unreadable file
        print("skip", path, e, file=sys.stderr)
        return None


def main():
    m = manifest()
    print(m.groupby(["source", "crop"]).size().unstack(0))
    with Pool() as pool:
        feats = list(tqdm(pool.imap(safe_extract, m.path, chunksize=32), total=len(m)))
    ok = [f is not None for f in feats]
    X = np.stack([f for f in feats if f is not None])
    m = m[ok].reset_index(drop=True)
    df = pd.concat([m, pd.DataFrame(X, columns=feature_names())], axis=1)
    for src, g in df.groupby("source"):
        g.reset_index(drop=True).to_parquet(PROCESSED / f"img_features_{src}.parquet")
        print(src, g.shape)


if __name__ == "__main__":
    main()
