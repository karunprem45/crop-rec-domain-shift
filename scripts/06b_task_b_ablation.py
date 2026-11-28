"""Step 6b: Task B single-feature-family baselines (professor's feedback).

Trains the same pipeline (standardize -> PCA -> classifier) on one feature
family at a time to show what texture and lesion features add over colour:
  color   : HSV histograms + Lab mean/std              (38)
  texture : GLCM + LBP                                  (40)
  lesion  : lesion statistics + leaf area               (7)
  all     : everything                                  (85)
Evaluated on the PlantVillage split (lab) and the PlantDoc test half (field),
with the same pool, split and seed as 06_task_b.py.
Output: results/tables/taskB_ablation.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import PROCESSED, TABLES, SEED
from src.evaluation import full_proba, summarize
from src.experiment import fit_tuned
from src.image_features import feature_names

sys.path.insert(0, str(Path(__file__).resolve().parent))
from importlib import import_module
load = import_module("06_task_b").load

F = feature_names()
FAMILIES = {
    "color": [f for f in F if f.split("_")[0] in ("hue", "sat", "val", "L", "a", "b")],
    "texture": [f for f in F if f.startswith(("glcm", "lbp"))],
    "lesion": [f for f in F if f.startswith(("lesion", "leaf"))],
    "all": F,
}
MODELS = ["logreg", "rf"]


def main():
    assert sum(len(v) for k, v in FAMILIES.items() if k != "all") == len(F)
    pool, field = load()
    split = pd.read_csv(PROCESSED / "plantdoc_split.csv").set_index("path").loc[field.path, "split"].to_numpy()
    classes = np.array(sorted(pool.label.unique()))
    field_labels = np.array(sorted(field.label.unique()))
    y = pool["label"].to_numpy(dtype=object)
    yf = field["label"].to_numpy(dtype=object)
    itr, ite = train_test_split(np.arange(len(y)), test_size=0.2, stratify=y, random_state=SEED)
    te = split == "test"
    rows = []
    for fam, cols in FAMILIES.items():
        X, Xf = pool[cols].to_numpy(float), field[cols].to_numpy(float)
        for model in MODELS:
            m_e, _ = fit_tuned(model, X[itr], y[itr], pca=True, seed=SEED)
            easy = summarize(y[ite], full_proba(m_e, X[ite], classes), classes, labels_present=field_labels)
            m_r, _ = fit_tuned(model, X, y, pca=True, seed=SEED)
            fld = summarize(yf[te], full_proba(m_r, Xf[te], classes), classes, labels_present=field_labels)
            rows.append({"family": fam, "n_features": len(cols), "model": model,
                         "lab_macro_f1": easy["macro_f1"], "field_test_macro_f1": fld["macro_f1"],
                         "field_test_bal_acc": fld["balanced_acc"]})
            print(f"{fam:8s} ({len(cols):2d}) {model:7s} lab={easy['macro_f1']:.3f} "
                  f"field={fld['macro_f1']:.3f}", flush=True)
    pd.DataFrame(rows).to_csv(TABLES / "taskB_ablation.csv", index=False)


if __name__ == "__main__":
    main()
