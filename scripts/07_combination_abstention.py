"""Step 7: diagnosability-weighted ranking (as a trade-off analysis) and Chow's reject option.

Combination: score_alpha(c | x) = S(c | x) * D(c)^alpha
  S = Task A out-of-fold probabilities under a realistic protocol (best model),
  D = Task B macro-F1 per crop on the PlantDoc *dev* half (best model chosen on
      the dev half), with 95% bootstrap intervals; the PlantDoc *test* half is
      never used for D or for model selection.
alpha = 0 is location-only ranking, alpha = 1 is the proposal's S x D; sweeping
alpha traces how much location suitability is given up for diagnosability.
This is reported as a decision-support trade-off, not as "better" recommendations.

Abstention: answer only when max class probability >= tau; risk-coverage curves,
AURC, reliability/ECE. Task B field numbers use the PlantDoc test half only.
Outputs: results/tables/combination_*.csv, abstention_summary.csv,
         taskB_field_test_bootstrap.csv
"""
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import f1_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import RESULTS, TABLES, CROPS, PROCESSED, SEED
from src.evaluation import risk_coverage, reliability, accuracy_at_tau
from src.models import BASELINES

OOF = RESULTS / "oof"
MODELS = ["logreg", "svm", "rf", "gda", "knn"]
TAUS = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]
ALPHAS = np.round(np.linspace(0, 3, 31), 2)
N_BOOT = 1000
B_CLASSES = np.array(sorted(pd.read_parquet(
    PROCESSED / "img_features_plantvillage.parquet", columns=["label"]).label.unique()))
PREFIX = np.array([c.split("___")[0] for c in B_CLASSES])


def best_model(metrics, protocol):
    m = metrics[(metrics.protocol == protocol) & (~metrics.model.isin(BASELINES))]
    return m.sort_values("macro_f1", ascending=False).iloc[0]["model"]


def load_field(model):
    r = np.load(OOF / f"taskB_field_{model}.npz", allow_pickle=True)
    return r["P"], r["y"], r["crop"], r["split"]


def crop_predictions(P, y, crop, c):
    """Global and crop-known predictions for the images of crop c."""
    labels = np.unique(y)
    pre = PREFIX[list(B_CLASSES).index(labels[0])]
    pg = B_CLASSES[P.argmax(1)]
    pk = B_CLASSES[np.where(PREFIX == pre, P, -1).argmax(1)]
    return labels, {"D_global": pg, "D_crop_known": pk}


def estimate_D(b_model):
    """D(c) on the dev half with 95% bootstrap CIs; D on the test half for checking."""
    P, y, crop, split = load_field(b_model)
    rng = np.random.default_rng(SEED)
    rows = []
    for c in CROPS:
        out = {}
        for part in ("dev", "test"):
            m = (crop == c) & (split == part)
            labels, preds = crop_predictions(P[m], y[m], crop[m], c)
            out[part] = (m, labels, preds)
        m, labels, preds = out["dev"]
        mt, labels_t, preds_t = out["test"]
        for v, pred in preds.items():
            yd = y[m]
            stats = []
            for _ in range(N_BOOT):
                i = rng.integers(0, len(yd), len(yd))
                stats.append(f1_score(yd[i], pred[i], labels=labels, average="macro", zero_division=0))
            rows.append({"crop": c, "variant": v, "n_dev": int(m.sum()), "n_test": int(mt.sum()),
                         "D": f1_score(yd, pred, labels=labels, average="macro", zero_division=0),
                         "ci_low": np.percentile(stats, 2.5), "ci_high": np.percentile(stats, 97.5),
                         "D_test": f1_score(y[mt], preds_t[v], labels=labels_t, average="macro",
                                            zero_division=0)})
    return pd.DataFrame(rows)


def picks(S, D, alpha):
    return (S * D ** alpha).argmax(1)


def combination(a_metrics, D_tab, b_model, protocol):
    a_model = best_model(a_metrics, protocol)
    res = np.load(OOF / f"taskA_{protocol}_{a_model}.npz", allow_pickle=True)
    S, y = res["P"], res["y"]
    idx = np.arange(len(S))
    rows, curve = [], []
    for v in ("D_global", "D_crop_known"):
        D = D_tab[D_tab.variant == v].set_index("crop").reindex(CROPS)["D"].to_numpy()
        top_s = picks(S, D, 0)
        for a in ALPHAS:
            t = picks(S, D, a)
            curve.append({"protocol": protocol, "D_variant": v, "alpha": a,
                          "top_pick_changed": float((t != top_s).mean()),
                          "S_retained": float(S[idx, t].mean() / S[idx, top_s].mean()),
                          "mean_D_of_pick": float(D[t].mean()),
                          "match_lucas": float((np.array(CROPS)[t] == y).mean())})
        t = picks(S, D, 1)
        rows.append({
            "protocol": protocol, "taskA_model": a_model, "taskB_model": b_model, "D_variant": v,
            **{f"D_{c}": round(d, 3) for c, d in zip(CROPS, D)},
            "top_pick_changed": float((top_s != t).mean()),
            "top1_match_lucas_S": float((np.array(CROPS)[top_s] == y).mean()),
            "top1_match_lucas_SxD": float((np.array(CROPS)[t] == y).mean()),
            "mean_D_of_pick_S": float(D[top_s].mean()),
            "mean_D_of_pick_SxD": float(D[t].mean()),
            "mean_S_of_pick_S": float(S[idx, top_s].mean()),
            "mean_S_of_pick_SxD": float(S[idx, t].mean()),
        })
        if v == "D_global":
            flow = pd.crosstab(pd.Series(np.array(CROPS)[top_s], name="top pick by S"),
                               pd.Series(np.array(CROPS)[t], name="top pick by S x D"))
            flow.to_csv(TABLES / f"combination_flow_{protocol}.csv")
    return rows, curve


def field_test_bootstrap(field_labels):
    """Macro-F1 on the PlantDoc test half with 95% CIs, and the paired difference
    to the stratified random baseline (same resampled images for both)."""
    preds, y_test = {}, None
    for m in ["stratified", "majority"] + MODELS:
        P, y, _, split = load_field(m)
        te = split == "test"
        preds[m], y_test = B_CLASSES[P[te].argmax(1)], y[te]
    rng = np.random.default_rng(SEED)
    boots = {m: [] for m in preds}
    for _ in range(N_BOOT):
        i = rng.integers(0, len(y_test), len(y_test))
        for m, p in preds.items():
            boots[m].append(f1_score(y_test[i], p[i], labels=field_labels, average="macro",
                                     zero_division=0))
    base = np.array(boots["stratified"])
    rows = []
    for m in preds:
        b = np.array(boots[m])
        diff = b - base
        rows.append({"model": m,
                     "macro_f1": f1_score(y_test, preds[m], labels=field_labels, average="macro",
                                          zero_division=0),
                     "ci_low": np.percentile(b, 2.5), "ci_high": np.percentile(b, 97.5),
                     "diff_vs_stratified": float(np.mean(diff)),
                     "diff_ci_low": np.percentile(diff, 2.5), "diff_ci_high": np.percentile(diff, 97.5),
                     "p_not_better": float((diff <= 0).mean())})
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
    row["acc_rises_when_abstaining"] = bool(row["sel_acc_at_50pct_cov"] > row["acc_full_coverage"])
    return row


def main():
    a_metrics = pd.read_csv(TABLES / "taskA_metrics.csv")
    b_metrics = pd.read_csv(TABLES / "taskB_metrics.csv")
    b_model = best_model(b_metrics, "PlantDoc dev")
    print("Task B field model chosen on the PlantDoc dev half:", b_model)

    D_tab = estimate_D(b_model)
    D_tab.to_csv(TABLES / "combination_D_bootstrap.csv", index=False)
    print(D_tab.round(3).to_string())

    comb, curve = [], []
    for protocol in ("country", "zone", "random"):
        r, c = combination(a_metrics, D_tab, b_model, protocol)
        comb += r
        curve += c
    pd.DataFrame(comb).to_csv(TABLES / "combination_summary.csv", index=False)
    pd.DataFrame(curve).to_csv(TABLES / "combination_tradeoff.csv", index=False)
    print(pd.DataFrame(comb).T.to_string())

    field_labels = np.array(sorted(set(load_field("logreg")[1])))
    fb = field_test_bootstrap(field_labels)
    fb.to_csv(TABLES / "taskB_field_test_bootstrap.csv", index=False)
    print(fb.round(3).to_string())

    rows = []
    for protocol in ("random", "zone", "country"):
        for m in MODELS:
            r = np.load(OOF / f"taskA_{protocol}_{m}.npz", allow_pickle=True)
            rows.append(abstention_rows("A", protocol, m, r["P"], r["y"], CROPS))
    for m in MODELS:
        r = np.load(OOF / f"taskB_easy_{m}.npz", allow_pickle=True)
        rows.append(abstention_rows("B", "easy", m, r["P"], r["y"], B_CLASSES))
    for m in MODELS:
        P, y, _, split = load_field(m)
        te = split == "test"
        rows.append(abstention_rows("B", "realistic", m, P[te], y[te], B_CLASSES))
    ab = pd.DataFrame(rows)
    ab.to_csv(TABLES / "abstention_summary.csv", index=False)
    print(ab[["task", "protocol", "model", "acc_full_coverage", "sel_acc_at_50pct_cov",
              "aurc", "ece", "acc_rises_when_abstaining"]].round(3).to_string())


if __name__ == "__main__":
    main()
