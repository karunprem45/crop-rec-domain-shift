"""Metrics, calibration, and risk-coverage utilities shared by both tasks."""
import numpy as np
from sklearn.metrics import balanced_accuracy_score, f1_score


def full_proba(model, X, classes):
    """predict_proba aligned to the full class list (a fold may miss a class)."""
    P = np.zeros((len(X), len(classes)))
    p = model.predict_proba(X)
    idx = [list(classes).index(c) for c in model.classes_]
    P[:, idx] = p
    return P


def topk_acc(y_true_idx, P, k=2):
    top = np.argsort(-P, 1)[:, :k]
    return float((top == y_true_idx[:, None]).any(1).mean())


def summarize(y_true, P, classes, labels_present=None):
    """Macro-F1 / balanced accuracy / top-2 from a probability matrix.

    labels_present: restrict macro averaging to these labels (e.g. classes that
    actually occur in a field test set); predictions of other classes still count
    as errors.
    """
    classes = np.asarray(classes)
    y_idx = np.array([np.where(classes == y)[0][0] for y in y_true])
    y_pred = classes[P.argmax(1)]
    labels = labels_present if labels_present is not None else np.unique(y_true)
    return {
        "macro_f1": f1_score(y_true, y_pred, labels=labels, average="macro", zero_division=0),
        "balanced_acc": balanced_accuracy_score(y_true, y_pred),
        "accuracy": float((y_pred == np.asarray(y_true)).mean()),
        "top2_acc": topk_acc(y_idx, P, 2),
    }


def risk_coverage(y_true, P, classes):
    """Chow's reject rule: answer only if max prob >= tau.

    Returns coverage, selective accuracy and thresholds after sorting by
    confidence (each point of the curve corresponds to one tau).
    """
    classes = np.asarray(classes)
    conf = P.max(1)
    correct = (classes[P.argmax(1)] == np.asarray(y_true)).astype(float)
    order = np.argsort(-conf, kind="stable")
    c_sorted = correct[order]
    n = len(conf)
    k = np.arange(1, n + 1)
    coverage = k / n
    sel_acc = np.cumsum(c_sorted) / k
    tau = conf[order]
    aurc = float(np.mean(1 - sel_acc))  # area under risk-coverage curve
    return coverage, sel_acc, tau, aurc


def accuracy_at_tau(y_true, P, classes, tau):
    classes = np.asarray(classes)
    conf = P.max(1)
    ans = conf >= tau
    if ans.sum() == 0:
        return 0.0, float("nan")
    correct = classes[P.argmax(1)] == np.asarray(y_true)
    return float(ans.mean()), float(correct[ans].mean())


def reliability(y_true, P, classes, n_bins=10):
    """Bin by confidence; return bin centers, accuracy, mean confidence, counts, ECE."""
    classes = np.asarray(classes)
    conf = P.max(1)
    correct = (classes[P.argmax(1)] == np.asarray(y_true)).astype(float)
    edges = np.linspace(0, 1, n_bins + 1)
    b = np.clip(np.digitize(conf, edges[1:-1]), 0, n_bins - 1)
    acc = np.array([correct[b == i].mean() if (b == i).any() else np.nan for i in range(n_bins)])
    mc = np.array([conf[b == i].mean() if (b == i).any() else np.nan for i in range(n_bins)])
    cnt = np.bincount(b, minlength=n_bins)
    ece = float(np.nansum(cnt / len(conf) * np.abs(acc - mc)))
    return (edges[:-1] + edges[1:]) / 2, acc, mc, cnt, ece
