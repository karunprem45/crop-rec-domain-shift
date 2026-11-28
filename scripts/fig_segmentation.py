"""Figure: leaf segmentation on lab (PlantVillage) vs field (PlantDoc) photos."""
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import PROCESSED, FIGS, SEED
from src.image_features import load, normalize_lightness, segment_leaf

rows = []
for src in ("plantvillage", "plantdoc"):
    d = pd.read_parquet(PROCESSED / f"img_features_{src}.parquet", columns=["path", "label", "crop"])
    rows.append(d.groupby("crop").sample(1, random_state=SEED).assign(source=src))
s = pd.concat(rows).reset_index(drop=True)
fig, ax = plt.subplots(4, 5, figsize=(13, 10.5))
for j, crop in enumerate(sorted(s.crop.unique())):
    for i, src in enumerate(("plantvillage", "plantdoc")):
        r = s[(s.crop == crop) & (s.source == src)].iloc[0]
        raw = load(r.path); m = segment_leaf(raw); rgb = normalize_lightness(raw)
        ax[2 * i, j].imshow(rgb); ax[2 * i, j].set_title(f"{src}\n{r.label.split('___')[-1][:24]}", fontsize=8)
        ov = rgb.copy(); ov[~m] = (ov[~m] * 0.25).astype(np.uint8)
        ax[2 * i + 1, j].imshow(ov); ax[2 * i + 1, j].set_title(f"mask: {m.mean():.0%} of frame", fontsize=8)
for a in ax.ravel(): a.axis("off")
fig.suptitle("Leaf segmentation: lab photos (rows 1-2) vs field photos (rows 3-4)")
fig.tight_layout(); fig.savefig(FIGS / "taskB_segmentation_examples.png", dpi=110)
