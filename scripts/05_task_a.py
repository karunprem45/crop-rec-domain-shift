"""Step 5: Task A - soil + climate -> crop typically grown at a LUCAS point.

Protocols (out-of-fold predictions pooled over all test folds):
  random   : stratified 5-fold CV (the "easy" test)
  zone     : leave-one-zone-out, zones = k-means clusters of soil+climate
  country  : leave-one-country-out (28 countries)
Hyperparameters are tuned with an inner CV on the training fold only.
Outputs: results/oof/taskA_<protocol>_<model>.npz, results/tables/taskA_metrics.csv,
         data/processed/taskA_table.csv (merged features + zone)
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import silhouette_score
from sklearn.model_selection import LeaveOneGroupOut, StratifiedKFold
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import PROCESSED, RESULTS, TABLES, CROPS, SEED
from src.evaluation import full_proba, summarize
from src.experiment import fit_tuned
from src.models import SoftmaxRegression

OOF = RESULTS / "oof"
OOF.mkdir(exist_ok=True)


def load_table():
    pts = pd.read_csv(PROCESSED / "lucas_points.csv")
    soil = pd.read_csv(PROCESSED / "soil_features.csv")
    clim = pd.read_csv(PROCESSED / "climate_features.csv")
    df = pts.merge(soil, on="point_id").merge(clim, on="point_id")
    num_cols = [c for c in soil.columns if c not in ("point_id", "wrb_class")] + \
               [c for c in clim.columns if c != "point_id"]
    n0 = len(df)
    df = df.dropna(subset=num_cols + ["wrb_class"]).reset_index(drop=True)
    print(f"dropped {n0 - len(df)} points with no SoilGrids value within 2 km")
    return df, num_cols


def make_zones(df, num_cols, ks=range(4, 13)):
    Z = StandardScaler().fit_transform(df[num_cols])
    rng = np.random.default_rng(SEED)
    sub = rng.choice(len(Z), min(3000, len(Z)), replace=False)
    sil = {}
    for k in ks:
        lab = KMeans(k, n_init=10, random_state=SEED).fit_predict(Z)
        sil[k] = silhouette_score(Z[sub], lab[sub])
    best = max(sil, key=sil.get)
    # very small k gives few, huge folds; require at least 6 zones for a useful protocol
    k = best if best >= 6 else max((kk for kk in sil if kk >= 6), key=sil.get)
    zones = KMeans(k, n_init=10, random_state=SEED).fit_predict(Z)
    return zones, sil, k


def design_matrix(df, num_cols):
    wrb = pd.get_dummies(df["wrb_class"].astype(int), prefix="wrb").astype(float)
    X = pd.concat([df[num_cols], wrb], axis=1)
    return X.values, list(X.columns)


def check_scratch_logreg(X, y):
    """Compare the NumPy softmax regression with scikit-learn on the same objective."""
    Xs = StandardScaler().fit_transform(X)
    ours = SoftmaxRegression(C=1.0).fit(Xs, y)
    sk = LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000, tol=1e-8).fit(Xs, y)
    p1, p2 = ours.predict_proba(Xs), sk.predict_proba(Xs)
    out = {"max_abs_prob_diff": float(np.abs(p1 - p2).max()),
           "pred_agreement": float((ours.predict(Xs) == sk.predict(Xs)).mean()),
           "converged": bool(ours.converged_), "iterations": int(ours.n_iter_)}
    print("scratch-vs-sklearn logistic regression:", out)
    (TABLES / "taskA_logreg_check.json").write_text(json.dumps(out, indent=2))


def run(protocol, model, X, y, df):
    path = OOF / f"taskA_{protocol}_{model}.npz"
    if path.exists():
        return dict(np.load(path, allow_pickle=True))
    if protocol == "random":
        splits = StratifiedKFold(5, shuffle=True, random_state=SEED).split(X, y)
        groups = None
    else:
        groups = (df["zone"] if protocol == "zone" else df["nuts0"]).to_numpy(dtype=object)
        splits = LeaveOneGroupOut().split(X, y, groups)
    P = np.zeros((len(y), len(CROPS)))
    fold = np.full(len(y), -1)
    params = []
    t = time.time()
    for i, (tr, te) in enumerate(splits):
        g = None if groups is None else groups[tr]
        m, bp = fit_tuned(model, X[tr], y[tr], groups=g, seed=SEED)
        P[te] = full_proba(m, X[te], CROPS)
        fold[te] = i
        params.append(bp)
    res = {"P": P, "y": y, "fold": fold, "params": np.array(params, dtype=object)}
    np.savez(path, **res)
    print(f"  {protocol:8s} {model:9s} done in {time.time() - t:.0f}s", flush=True)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="majority,stratified,logreg,rf,svm,gda,knn")
    ap.add_argument("--protocols", default="random,zone,country")
    args = ap.parse_args()

    df, num_cols = load_table()
    zones, sil, k = make_zones(df, num_cols)
    df["zone"] = zones
    print(f"k-means zones: k={k}; silhouette by k:", {kk: round(v, 3) for kk, v in sil.items()})
    pd.Series(sil, name="silhouette").to_csv(TABLES / "taskA_kmeans_silhouette.csv")
    df.to_csv(PROCESSED / "taskA_table.csv", index=False)
    print(pd.crosstab(df.zone, df.crop))

    X, cols = design_matrix(df, num_cols)
    (TABLES / "taskA_feature_names.json").write_text(json.dumps(cols))
    y = df["crop"].to_numpy(dtype=object)
    check_scratch_logreg(X, y)

    rows = []
    for protocol in args.protocols.split(","):
        for model in args.models.split(","):
            res = run(protocol, model, X, y, df)
            s = summarize(res["y"], res["P"], CROPS)
            rows.append({"protocol": protocol, "model": model, **s})
            print(f"{protocol:8s} {model:9s} " + " ".join(f"{k}={v:.3f}" for k, v in s.items()),
                  flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(TABLES / "taskA_metrics.csv", index=False)
    print(out.pivot(index="model", columns="protocol", values="macro_f1").round(3))


if __name__ == "__main__":
    main()
