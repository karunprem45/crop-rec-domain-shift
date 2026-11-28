"""Step 7: diagnosability-weighted ranking and Chow's reject option.

Combination: score(c | x) = S(c | x) * D(c)
  S = Task A out-of-fold probabilities under a realistic protocol (best model),
  D = Task B macro-F1 on PlantDoc photos of crop c (best model).
Abstention: answer only when max class probability >= tau; risk-coverage
curves, AURC, reliability diagrams and ECE for both tasks.
Outputs: results/tables/combination_*.csv, abstention_*.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import RESULTS, TABLES, CROPS, PROCESSED
from src.evaluation import risk_coverage, reliability, accuracy_at_tau

OOF = RESULTS / "oof"
MODELS = ["logreg", "svm", "rf", "gda", "knn"]
TAUS = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def best_model(metrics, protocol_col, protocol):
    m = metrics[(metrics[protocol_col] == protocol) & (metrics.model != "majority")]
    return m.sort_values("macro_f1", ascending=False).iloc[0]["model"]


def combination(a_metrics, b_crop, b_model, protocol):
    a_model = best_model(a_metrics, "protocol", protocol)
    res = np.load(OOF / f"taskA_{protocol}_{a_model}.npz", allow_pickle=True)
    S, y = res["P"], res["y"]
    rows = []
    for variant in ("D_global", "D_crop_known"):
        D = (b_crop[b_crop.model == b_model].set_index("crop")[variant]
             .reindex(CROPS).fillna(0).to_numpy())
        W = S * D
        top_s, top_w = S.argmax(1), W.argmax(1)
        rows.append({
            "protocol": protocol, "taskA_model": a_model, "taskB_model": b_model, "D_variant": variant,
            **{f"D_{c}": round(d, 3) for c, d in zip(CROPS, D)},
            "top_pick_changed": float((top_s != top_w).mean()),
            "top1_match_lucas_S": float((np.array(CROPS)[top_s] == y).mean()),
            "top1_match_lucas_SxD": float((np.array(CROPS)[top_w] == y).mean()),
            "mean_D_of_pick_S": float(D[top_s].mean()),
            "mean_D_of_pick_SxD": float(D[top_w].mean()),
            "mean_S_of_pick_S": float(S[np.arange(len(S)), top_s].mean()),
            "mean_S_of_pick_SxD": float(S[np.arange(len(S)), top_w].mean()),
        })
        # which crop does the weighting move recommendations from/to?
        if variant == "D_global":
            flow = pd.crosstab(pd.Series(np.array(CROPS)[top_s], name="top pick by S"),
                               pd.Series(np.array(CROPS)[top_w], name="top pick by S x D"))
            flow.to_csv(TABLES / f"combination_flow_{protocol}.csv")
    return rows


def bootstrap_D(b_model, b_classes, n_boot=1000, seed=0):
    """95% bootstrap intervals for D(c): resample PlantDoc images within each crop."""
    from sklearn.metrics import f1_score
    r = np.load(OOF / f"taskB_field_{b_model}.npz", allow_pickle=True)
    P, y, crop = r["P"], r["y"], r["crop"]
    prefix = np.array([c.split("___")[0] for c in b_classes])
    rng = np.random.default_rng(seed)
    rows = []
    for c in CROPS:
        m = np.where(crop == c)[0]
        labels = np.unique(y[m])
        pre = prefix[list(b_classes).index(labels[0])]
        pg = b_classes[P[m].argmax(1)]
        pk = b_classes[np.where(prefix == pre, P[m], -1).argmax(1)]
        for name, pred in (("D_global", pg), ("D_crop_known", pk)):
            stats = []
            for _ in range(n_boot):
                i = rng.integers(0, len(m), len(m))
                stats.append(f1_score(y[m][i], pred[i], labels=labels, average="macro", zero_division=0))
            rows.append({"crop": c, "variant": name, "n_images": len(m),
                         "D": f1_score(y[m], pred, labels=labels, average="macro", zero_division=0),
                         "ci_low": np.percentile(stats, 2.5), "ci_high": np.percentile(stats, 97.5)})
    return pd.DataFrame(rows)


def abstention_rows(task, protocol, model, P, y, classes):
    cov, acc, tau, aurc = risk_coverage(y, P, classes)
    _, _, _, _, ece = reliability(y, P, classes)
    row = {"task": task, "protocol": protocol, "model": model, "aurc": aurc, "ece": ece,
           "acc_full_coverage": float(acc[-1])}
    for q in (0.5, 0.8):
        k = max(int(round(q * len(acc))) - 1, 0)
        row[f"sel_acc_at_{int(q * 100)}pct_cov"] = float(acc[k])
    for t in TAUS:
        c, a = accuracy_at_tau(y, P, classes, t)
        row[f"cov@tau{t}"], row[f"acc@tau{t}"] = c, a
    # success criterion: selective accuracy rises as coverage falls
    row["acc_rises_when_abstaining"] = bool(row["sel_acc_at_50pct_cov"] > row["acc_full_coverage"])
    return row


def main():
    a_metrics = pd.read_csv(TABLES / "taskA_metrics.csv")
    b_metrics = pd.read_csv(TABLES / "taskB_metrics.csv")
    b_crop = pd.read_csv(TABLES / "taskB_per_crop_D.csv")
    b_model = best_model(b_metrics, "protocol", "realistic (PlantDoc)")

    comb = []
    for protocol in ("country", "zone", "random"):
        comb += combination(a_metrics, b_crop, b_model, protocol)
    comb = pd.DataFrame(comb)
    comb.to_csv(TABLES / "combination_summary.csv", index=False)
    print(comb.T.to_string())

    rows = []
    for protocol in ("random", "zone", "country"):
        for m in MODELS:
            r = np.load(OOF / f"taskA_{protocol}_{m}.npz", allow_pickle=True)
            rows.append(abstention_rows("A", protocol, m, r["P"], r["y"], CROPS))
    b_classes = np.array(sorted(pd.read_parquet(
        PROCESSED / "img_features_plantvillage.parquet", columns=["label"]).label.unique()))
    for prot, tag in (("easy", "easy"), ("field", "realistic")):
        for m in MODELS:
            r = np.load(OOF / f"taskB_{prot}_{m}.npz", allow_pickle=True)
            rows.append(abstention_rows("B", tag, m, r["P"], r["y"], b_classes))
    bd = bootstrap_D(b_model, b_classes)
    bd.to_csv(TABLES / "combination_D_bootstrap.csv", index=False)
    print(bd.round(3).to_string())
    ab = pd.DataFrame(rows)
    ab.to_csv(TABLES / "abstention_summary.csv", index=False)
    print(ab[["task", "protocol", "model", "acc_full_coverage", "sel_acc_at_50pct_cov",
              "aurc", "ece", "acc_rises_when_abstaining"]].round(3).to_string())


if __name__ == "__main__":
    main()
