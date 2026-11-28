"""Step 6: Task B - leaf photo features -> disease class (25 PlantVillage classes).

Training pool: PlantVillage, at most CAP images per class (seeded).
  easy      : stratified 80/20 split inside the pool (tune on the 80%).
  realistic : tune + fit on the whole pool, predict PlantDoc field photos.
PlantDoc is split 50/50 (stratified by class, fixed seed) into
  dev  : used ONLY to choose the field model and to estimate D(c)
  test : used ONLY for the reported field scores
so D(c) and model selection never touch the reported test images.
Label space: ONE joint classifier over all 25 crop-disease classes; a
"crop known" variant (argmax restricted to the given crop's classes) is also
reported because it changes what D(c) means.
Pipeline: standardize -> PCA (95% variance, fit on training data) -> classifier.
D(c) = macro-F1 on PlantDoc *dev* photos of crop c (used by the combination step).
Outputs: results/oof/taskB_<protocol>_<model>.npz, results/tables/taskB_*.csv
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score
from sklearn.model_selection import train_test_split

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import PROCESSED, RESULTS, TABLES, CROPS, SEED
from src.evaluation import full_proba, summarize
from src.experiment import fit_tuned
from src.image_features import feature_names

OOF = RESULTS / "oof"
OOF.mkdir(exist_ok=True)
CAP = 500


def load():
    pv = pd.read_parquet(PROCESSED / "img_features_plantvillage.parquet")
    pd_ = pd.read_parquet(PROCESSED / "img_features_plantdoc.parquet")
    rng = np.random.default_rng(SEED)
    idx = np.concatenate([rng.choice(ix, min(len(ix), CAP), replace=False)
                          for _, ix in pv.groupby("label").indices.items()])
    pool = pv.iloc[np.sort(idx)].reset_index(drop=True)
    return pool, pd_


def per_crop_scores(y, P, classes, crops):
    """D(c): macro-F1 on images of crop c. 'global' = argmax over all 25 classes;
    'crop_known' = argmax restricted to crop c's classes (farmer knows the crop)."""
    classes = np.asarray(classes)
    crop_of_class = np.array([c.split("___")[0] for c in classes])
    rows = []
    for crop in CROPS:
        m = crops == crop
        if not m.any():
            continue
        labels = np.unique(y[m])
        pred_g = classes[P[m].argmax(1)]
        prefix = crop_of_class[[list(classes).index(labels[0])]][0]
        Pc = np.where(crop_of_class == prefix, P[m], -1)
        pred_k = classes[Pc.argmax(1)]
        rows.append({"crop": crop, "n": int(m.sum()), "n_classes": len(labels),
                     "D_global": f1_score(y[m], pred_g, labels=labels, average="macro", zero_division=0),
                     "D_crop_known": f1_score(y[m], pred_k, labels=labels, average="macro", zero_division=0),
                     "acc_global": float((pred_g == y[m]).mean()),
                     "acc_crop_known": float((pred_k == y[m]).mean())})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="majority,stratified,logreg,rf,svm,gda,knn")
    args = ap.parse_args()
    feats = feature_names()
    pool, field = load()
    classes = np.array(sorted(pool.label.unique()))
    field_labels = np.array(sorted(field.label.unique()))
    print("pool:", pool.shape, "field:", field.shape, "| classes:", len(classes),
          "| classes present in PlantDoc:", len(field_labels))
    X, y = pool[feats].to_numpy(float), pool["label"].to_numpy(dtype=object)
    Xf, yf = field[feats].to_numpy(float), field["label"].to_numpy(dtype=object)
    crops_f = field["crop"].to_numpy(dtype=object)
    itr, ite = train_test_split(np.arange(len(y)), test_size=0.2, stratify=y, random_state=SEED)
    dev_i, test_i = train_test_split(np.arange(len(yf)), test_size=0.5, stratify=yf,
                                     random_state=SEED)
    split = np.full(len(yf), "test", dtype=object)
    split[dev_i] = "dev"
    field.assign(split=split)[["path", "label", "crop", "split"]].to_csv(
        PROCESSED / "plantdoc_split.csv", index=False)
    print("PlantDoc split:", dict(pd.Series(split).value_counts()))

    rows, crop_rows, params = [], [], {}
    for model in args.models.split(","):
        t = time.time()
        path_e, path_r = OOF / f"taskB_easy_{model}.npz", OOF / f"taskB_field_{model}.npz"
        if path_e.exists() and path_r.exists():
            Pe, Pf = np.load(path_e)["P"], np.load(path_r)["P"]
            meta = np.load(path_r, allow_pickle=True)
            if "params" in meta:
                params[model] = meta["params"].item()
        else:
            m_e, bp_e = fit_tuned(model, X[itr], y[itr], pca=True, seed=SEED)
            Pe = full_proba(m_e, X[ite], classes)
            m_r, bp_r = fit_tuned(model, X, y, pca=True, seed=SEED)
            Pf = full_proba(m_r, Xf, classes)
            params[model] = {"easy": bp_e, "field": bp_r}
            if hasattr(m_r, "named_steps"):
                params[model]["pca_components"] = int(m_r.named_steps["pca"].n_components_)
            np.savez(path_e, P=Pe, y=y[ite])
            np.savez(path_r, P=Pf, y=yf, crop=crops_f,
                     params=np.array(params[model], dtype=object))
        np.savez(path_r, P=Pf, y=yf, crop=crops_f, split=split,
                 params=np.array(params.get(model, {}), dtype=object))
        easy_all = summarize(y[ite], Pe, classes)
        easy_sub = summarize(y[ite], Pe, classes, labels_present=field_labels)
        d, te = split == "dev", split == "test"
        dev = summarize(yf[d], Pf[d], classes, labels_present=field_labels)
        fld = summarize(yf[te], Pf[te], classes, labels_present=field_labels)
        rows.append({"model": model, "protocol": "easy (PV split, 25 cls)", **easy_all})
        rows.append({"model": model, "protocol": "easy (PV split, PlantDoc cls)", **easy_sub})
        rows.append({"model": model, "protocol": "PlantDoc dev", **dev})
        rows.append({"model": model, "protocol": "realistic (PlantDoc test)", **fld})
        for part, mask in (("dev", d), ("test", te)):
            for r in per_crop_scores(yf[mask], Pf[mask], classes, crops_f[mask]):
                crop_rows.append({"model": model, "split": part, **r})
        print(f"{model:10s} easy F1={easy_sub['macro_f1']:.3f}  dev F1={dev['macro_f1']:.3f}  "
              f"test F1={fld['macro_f1']:.3f}  "
              f"gap={easy_sub['macro_f1'] - fld['macro_f1']:.3f}  ({time.time() - t:.0f}s)", flush=True)

    pd.DataFrame(rows).to_csv(TABLES / "taskB_metrics.csv", index=False)
    pd.DataFrame(crop_rows).to_csv(TABLES / "taskB_per_crop_D.csv", index=False)
    if params:
        (TABLES / "taskB_best_params.json").write_text(json.dumps(params, indent=2, default=str))
    cr = pd.DataFrame(crop_rows)
    print(cr[cr.split == "dev"].pivot(index="crop", columns="model", values="D_global").round(3))


if __name__ == "__main__":
    main()
