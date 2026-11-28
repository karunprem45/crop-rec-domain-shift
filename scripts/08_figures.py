"""Step 8: all report figures from the saved results."""
import json
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import confusion_matrix
from sklearn.preprocessing import StandardScaler

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import PROCESSED, RESULTS, FIGS, TABLES, CROPS, SEED
from src.evaluation import risk_coverage, reliability
from src.image_features import feature_names
from src.models import MODEL_LABELS

OOF = RESULTS / "oof"
MODELS = ["logreg", "svm", "rf", "gda", "knn"]
COLORS = {"majority": "#9e9e9e", "logreg": "#1f77b4", "svm": "#d62728", "rf": "#2ca02c",
          "gda": "#9467bd", "knn": "#ff7f0e"}
plt.rcParams.update({"font.size": 9, "axes.spines.top": False, "axes.spines.right": False})
SHORT = {"majority": "Majority\nbaseline", "logreg": "Logistic reg.\n(NumPy)", "svm": "SVM\n(RBF)",
         "rf": "Random\nforest", "gda": "GDA\n(QDA)", "knn": "k-NN"}
B_CLASSES = np.array(sorted(pd.read_parquet(PROCESSED / "img_features_plantvillage.parquet",
                                            columns=["label"]).label.unique()))


def save(fig, name):
    fig.tight_layout()
    fig.savefig(FIGS / f"{name}.png", dpi=150)
    plt.close(fig)
    print("saved", name)


def fig_gap():
    a = pd.read_csv(TABLES / "taskA_metrics.csv")
    b = pd.read_csv(TABLES / "taskB_metrics.csv")
    models = ["majority"] + MODELS
    fig, ax = plt.subplots(1, 2, figsize=(11, 3.8))
    x = np.arange(len(models))
    for j, (prot, lab) in enumerate([("random", "random 5-fold"), ("zone", "leave-one-zone-out"),
                                     ("country", "leave-one-country-out")]):
        v = a[a.protocol == prot].set_index("model").reindex(models).macro_f1
        ax[0].bar(x + (j - 1) * 0.27, v, 0.27, label=lab)
    ax[0].set_title("Task A: crop from soil + climate")
    for j, (prot, lab) in enumerate([("easy (PV split, PlantDoc cls)", "PlantVillage split (lab)"),
                                     ("realistic (PlantDoc)", "PlantDoc (field)")]):
        v = b[b.protocol == prot].set_index("model").reindex(models).macro_f1
        ax[1].bar(x + (j - 0.5) * 0.4, v, 0.4, label=lab)
    ax[1].set_title("Task B: disease from leaf photo")
    for a_ in ax:
        a_.set_xticks(x, [SHORT[m] for m in models], fontsize=8)
        a_.set_ylabel("macro-F1"); a_.legend(fontsize=8); a_.set_ylim(0, 1)
    save(fig, "gap_easy_vs_realistic")


def best(metrics, prot):
    m = metrics[(metrics.protocol == prot) & (metrics.model != "majority")]
    return m.sort_values("macro_f1").iloc[-1].model


def fig_confusion():
    a = pd.read_csv(TABLES / "taskA_metrics.csv")
    fig, ax = plt.subplots(1, 2, figsize=(9, 4))
    for i, prot in enumerate(["random", "country"]):
        m = best(a, prot)
        r = np.load(OOF / f"taskA_{prot}_{m}.npz", allow_pickle=True)
        cm = confusion_matrix(r["y"], np.array(CROPS)[r["P"].argmax(1)], labels=CROPS, normalize="true")
        ax[i].imshow(cm, cmap="Blues", vmin=0, vmax=1)
        for (p, q), v in np.ndenumerate(cm):
            ax[i].text(q, p, f"{v:.2f}", ha="center", va="center", color="white" if v > .5 else "black")
        ax[i].set_xticks(range(5), CROPS, rotation=30); ax[i].set_yticks(range(5), CROPS)
        ax[i].set_xlabel("predicted"); ax[i].set_ylabel("true")
        ax[i].set_title(f"Task A, {prot} protocol\n{MODEL_LABELS[m]} (row-normalized)")
    save(fig, "taskA_confusion")

    b = pd.read_csv(TABLES / "taskB_metrics.csv")
    m = best(b, "realistic (PlantDoc)")
    short = [c.replace("Corn_(maize)", "Maize").replace("___", ": ").replace("_", " ")[:30] for c in B_CLASSES]
    fig, ax = plt.subplots(1, 2, figsize=(16, 7.5))
    for i, (prot, t) in enumerate([("easy", "PlantVillage split (lab)"), ("field", "PlantDoc (field)")]):
        r = np.load(OOF / f"taskB_{prot}_{m}.npz", allow_pickle=True)
        cm = confusion_matrix(r["y"], B_CLASSES[r["P"].argmax(1)], labels=B_CLASSES)
        cm = cm / np.maximum(cm.sum(1, keepdims=True), 1)
        ax[i].imshow(cm, cmap="Blues", vmin=0, vmax=1)
        ax[i].set_xticks(range(len(short)), short, rotation=90, fontsize=6.5)
        ax[i].set_yticks(range(len(short)), short, fontsize=6.5)
        ax[i].set_title(f"Task B, {t}: {MODEL_LABELS[m]}")
    save(fig, "taskB_confusion")


def fig_risk_coverage_and_reliability():
    a = pd.read_csv(TABLES / "taskA_metrics.csv")
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    for m in MODELS:
        r = np.load(OOF / f"taskA_country_{m}.npz", allow_pickle=True)
        cov, acc, _, _ = risk_coverage(r["y"], r["P"], CROPS)
        ax[0].plot(cov, acc, color=COLORS[m], label=MODEL_LABELS[m])
        r = np.load(OOF / f"taskB_field_{m}.npz", allow_pickle=True)
        cov, acc, _, _ = risk_coverage(r["y"], r["P"], B_CLASSES)
        ax[1].plot(cov, acc, color=COLORS[m], label=MODEL_LABELS[m])
    ax[0].set_title("Task A, leave-one-country-out"); ax[1].set_title("Task B, PlantDoc field photos")
    for a_ in ax:
        a_.set_xlabel("coverage (share of cases answered)"); a_.set_ylabel("accuracy on answered cases")
        a_.set_xlim(0, 1); a_.legend(fontsize=7)
    save(fig, "risk_coverage")

    b = pd.read_csv(TABLES / "taskB_metrics.csv")
    panels = [("A", "random", best(a, "random"), CROPS), ("A", "country", best(a, "country"), CROPS),
              ("B", "easy", best(b, "realistic (PlantDoc)"), B_CLASSES),
              ("B", "field", best(b, "realistic (PlantDoc)"), B_CLASSES)]
    fig, ax = plt.subplots(1, 4, figsize=(14, 3.6))
    for i, (task, prot, m, cls) in enumerate(panels):
        r = np.load(OOF / f"task{task}_{prot}_{m}.npz", allow_pickle=True)
        c, acc, mc, cnt, ece = reliability(r["y"], r["P"], cls)
        ok = cnt > 0
        ax[i].bar(c[ok], acc[ok], width=0.09, alpha=0.7, label="accuracy")
        ax[i].plot([0, 1], [0, 1], "k--", lw=1, label="perfect calibration")
        ax[i].set_title(f"Task {task}, {prot}: {MODEL_LABELS[m]}\nECE = {ece:.3f}", fontsize=8.5)
        ax[i].set_xlabel("confidence (max probability)"); ax[i].set_ylabel("accuracy")
        ax[i].set_xlim(0, 1); ax[i].set_ylim(0, 1)
    ax[0].legend(fontsize=7)
    save(fig, "reliability")


def fig_zones():
    df = pd.read_csv(PROCESSED / "taskA_table.csv")
    sil = pd.read_csv(TABLES / "taskA_kmeans_silhouette.csv", index_col=0).iloc[:, 0]
    fig, ax = plt.subplots(1, 3, figsize=(14, 4.2), gridspec_kw={"width_ratios": [1.3, 1, 0.8]})
    sc = ax[0].scatter(df.lon, df.lat, c=df.zone, cmap="tab10", s=3)
    ax[0].set_title(f"k-means soil/climate zones (k={df.zone.nunique()})")
    ax[0].set_xlabel("longitude"); ax[0].set_ylabel("latitude")
    ax[0].legend(*sc.legend_elements(), title="zone", fontsize=7, markerscale=0.8)
    ct = pd.crosstab(df.zone, df.crop)[CROPS]
    ct.div(ct.sum(1), axis=0).plot.bar(stacked=True, ax=ax[1], width=0.8)
    ax[1].set_title("crop mix per zone"); ax[1].set_ylabel("share of points"); ax[1].legend(fontsize=7)
    ax[2].plot(sil.index, sil.values, "o-"); ax[2].set_xlabel("k"); ax[2].set_ylabel("silhouette")
    ax[2].set_title("choosing k")
    save(fig, "taskA_zones")

    fig, ax = plt.subplots(figsize=(6.5, 4.5))
    for crop in CROPS:
        d = df[df.crop == crop]
        ax.scatter(d.lon, d.lat, s=3, label=f"{crop} ({len(d)})")
    ax.set_title("LUCAS points used for Task A"); ax.legend(markerscale=3, fontsize=8)
    ax.set_xlabel("longitude"); ax.set_ylabel("latitude")
    save(fig, "taskA_points_map")


def fig_importance():
    df = pd.read_csv(PROCESSED / "taskA_table.csv")
    cols = json.loads((TABLES / "taskA_feature_names.json").read_text())
    wrb = pd.get_dummies(df["wrb_class"].astype(int), prefix="wrb").astype(float)
    num = [c for c in cols if not c.startswith("wrb_")]
    X = pd.concat([df[num], wrb], axis=1)[cols].to_numpy()
    rf = RandomForestClassifier(500, class_weight="balanced_subsample", min_samples_leaf=5,
                                n_jobs=-1, random_state=SEED).fit(X, df.crop)
    imp = pd.Series(rf.feature_importances_, cols).sort_values().tail(15)
    imp.to_csv(TABLES / "taskA_rf_importance_top15.csv")
    fig, ax = plt.subplots(figsize=(6, 4.5))
    imp.plot.barh(ax=ax); ax.set_xlabel("mean decrease in impurity")
    ax.set_title("Task A: top-15 random-forest feature importances")
    save(fig, "taskA_rf_importance")


def fig_pca():
    pv = pd.read_parquet(PROCESSED / "img_features_plantvillage.parquet")
    pdc = pd.read_parquet(PROCESSED / "img_features_plantdoc.parquet")
    f = feature_names()
    sc = StandardScaler().fit(pv[f])
    pca = PCA(random_state=SEED).fit(sc.transform(pv[f]))
    cum = np.cumsum(pca.explained_variance_ratio_)
    k95 = int(np.searchsorted(cum, 0.95) + 1)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    ax[0].plot(np.arange(1, len(cum) + 1), cum, "o-", ms=2)
    ax[0].axhline(0.95, ls="--", c="gray"); ax[0].axvline(k95, ls="--", c="gray")
    ax[0].set_title(f"PCA on {len(f)} image features: {k95} components keep 95%")
    ax[0].set_xlabel("components"); ax[0].set_ylabel("cumulative explained variance")
    zp = pca.transform(sc.transform(pv[f].sample(3000, random_state=SEED)))[:, :2]
    zd = pca.transform(sc.transform(pdc[f]))[:, :2]
    ax[1].scatter(zp[:, 0], zp[:, 1], s=2, alpha=0.4, label="PlantVillage (lab)")
    ax[1].scatter(zd[:, 0], zd[:, 1], s=2, alpha=0.4, label="PlantDoc (field)")
    ax[1].set_title("domain shift in the first two PCs"); ax[1].set_xlabel("PC1"); ax[1].set_ylabel("PC2")
    ax[1].legend(markerscale=4)
    save(fig, "taskB_pca")


def fig_combination():
    c = pd.read_csv(TABLES / "combination_summary.csv")
    c = c[(c.protocol == "country") & (c.D_variant == "D_global")].iloc[0]
    flow = pd.read_csv(TABLES / "combination_flow_country.csv", index_col=0)
    fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
    bd = pd.read_csv(TABLES / "combination_D_bootstrap.csv")
    x = np.arange(len(CROPS))
    for j, (v, lab) in enumerate([("D_global", "global (25 classes)"),
                                  ("D_crop_known", "crop known (its classes only)")]):
        d = bd[bd.variant == v].set_index("crop").reindex(CROPS)
        ax[0].bar(x + (j - 0.5) * 0.4, d.D, 0.4, label=lab,
                  yerr=[d.D - d.ci_low, d.ci_high - d.D], capsize=3)
    ax[0].set_xticks(x, CROPS); ax[0].set_ylim(0, 1); ax[0].legend(fontsize=8)
    ax[0].set_title(f"D(c) on PlantDoc, {MODEL_LABELS[c.taskB_model]}\n(95% bootstrap CI)", fontsize=9)
    ax[0].set_ylabel("macro-F1 on PlantDoc")
    flow = flow.reindex(index=CROPS, columns=CROPS, fill_value=0)
    ax[1].imshow(flow, cmap="Greens")
    for (p, q), v in np.ndenumerate(flow.values):
        ax[1].text(q, p, int(v), ha="center", va="center", fontsize=8)
    ax[1].set_xticks(range(5), CROPS, rotation=30); ax[1].set_yticks(range(5), CROPS)
    ax[1].set_xlabel("top pick by S x D"); ax[1].set_ylabel("top pick by S")
    ax[1].set_title(f"top pick changed for {c.top_pick_changed:.1%} of points\n(leave-one-country-out, global D)", fontsize=9)
    save(fig, "combination")


if __name__ == "__main__":
    for f in (fig_gap, fig_confusion, fig_risk_coverage_and_reliability, fig_zones,
              fig_importance, fig_pca, fig_combination):
        f()
