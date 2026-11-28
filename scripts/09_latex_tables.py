"""Step 9: write LaTeX tables (report/tables/*.tex) and key numbers straight from results."""
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import ROOT, TABLES, CROPS
from src.models import MODEL_LABELS

OUT = ROOT / "report" / "tables"
OUT.mkdir(parents=True, exist_ok=True)
ORDER = ["majority", "logreg", "svm", "rf", "gda", "knn"]


def bold_max(col):
    m = col.max()
    return [f"\\textbf{{{v:.3f}}}" if abs(v - m) < 1e-12 else f"{v:.3f}" for v in col]


def table_a():
    a = pd.read_csv(TABLES / "taskA_metrics.csv")
    f1 = a.pivot(index="model", columns="protocol", values="macro_f1").reindex(ORDER)
    ba = a.pivot(index="model", columns="protocol", values="balanced_acc").reindex(ORDER)
    t2 = a.pivot(index="model", columns="protocol", values="top2_acc").reindex(ORDER)
    cols = {}
    for p in ("random", "zone", "country"):
        cols[p] = bold_max(f1[p])
    lines = [r"\begin{tabular}{lccccccc}", r"\toprule",
             r" & \multicolumn{3}{c}{Macro-F1} & \multicolumn{2}{c}{Top-2 acc.} & \multicolumn{2}{c}{Gap (F1)} \\",
             r"\cmidrule(lr){2-4}\cmidrule(lr){5-6}\cmidrule(lr){7-8}",
             r"Model & Random & Zone & Country & Random & Country & Rand$-$Zone & Rand$-$Ctry \\", r"\midrule"]
    for i, m in enumerate(ORDER):
        lines.append(f"{MODEL_LABELS[m]} & {cols['random'][i]} & {cols['zone'][i]} & {cols['country'][i]} & "
                     f"{t2.loc[m, 'random']:.3f} & {t2.loc[m, 'country']:.3f} & "
                     f"{f1.loc[m, 'random'] - f1.loc[m, 'zone']:.3f} & {f1.loc[m, 'random'] - f1.loc[m, 'country']:.3f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "taskA_metrics.tex").write_text("\n".join(lines))


def table_b():
    b = pd.read_csv(TABLES / "taskB_metrics.csv")
    e = b[b.protocol == "easy (PV split, PlantDoc cls)"].set_index("model").reindex(ORDER)
    e25 = b[b.protocol == "easy (PV split, 25 cls)"].set_index("model").reindex(ORDER)
    f = b[b.protocol == "realistic (PlantDoc)"].set_index("model").reindex(ORDER)
    ce, cf = bold_max(e.macro_f1), bold_max(f.macro_f1)
    lines = [r"\begin{tabular}{lcccccc}", r"\toprule",
             r" & \multicolumn{2}{c}{PlantVillage split (lab)} & \multicolumn{3}{c}{PlantDoc (field)} & \\",
             r"\cmidrule(lr){2-3}\cmidrule(lr){4-6}",
             r"Model & F1 (25 cls) & F1 (19 cls) & F1 (19 cls) & Bal.\ acc. & Acc. & Gap (F1) \\", r"\midrule"]
    for i, m in enumerate(ORDER):
        lines.append(f"{MODEL_LABELS[m]} & {e25.loc[m, 'macro_f1']:.3f} & {ce[i]} & {cf[i]} & "
                     f"{f.loc[m, 'balanced_acc']:.3f} & {f.loc[m, 'accuracy']:.3f} & "
                     f"{e.loc[m, 'macro_f1'] - f.loc[m, 'macro_f1']:.3f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "taskB_metrics.tex").write_text("\n".join(lines))


def table_comb():
    c = pd.read_csv(TABLES / "combination_summary.csv")
    bd = pd.read_csv(TABLES / "combination_D_bootstrap.csv")
    lines = [r"\begin{tabular}{l" + "c" * len(CROPS) + "}", r"\toprule",
             "D variant & " + " & ".join(CROPS) + r" \\", r"\midrule"]
    for v, lab in (("D_global", "Global (25 classes)"), ("D_crop_known", "Crop known")):
        d = bd[bd.variant == v].set_index("crop").reindex(CROPS)
        lines.append(lab + " & " + " & ".join(
            f"{r.D:.2f} [{r.ci_low:.2f}, {r.ci_high:.2f}]" for r in d.itertuples()) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "D_values.tex").write_text("\n".join(lines))

    lines = [r"\begin{tabular}{llcccccc}", r"\toprule",
             r"Protocol & D & Changed & Match$_S$ & Match$_{S\times D}$ & $\bar D_S$ & $\bar D_{S\times D}$ & $\bar S_{S\times D}/\bar S_S$ \\",
             r"\midrule"]
    for r in c.itertuples():
        lines.append(f"{r.protocol}, {MODEL_LABELS[r.taskA_model]} & {'global' if r.D_variant == 'D_global' else 'crop known'} & "
                     f"{r.top_pick_changed:.1%} & {r.top1_match_lucas_S:.3f} & {r.top1_match_lucas_SxD:.3f} & "
                     f"{r.mean_D_of_pick_S:.3f} & {r.mean_D_of_pick_SxD:.3f} & "
                     f"{r.mean_S_of_pick_SxD / r.mean_S_of_pick_S:.2f} \\\\".replace("%", r"\%"))
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "combination.tex").write_text("\n".join(lines))


def table_abst():
    ab = pd.read_csv(TABLES / "abstention_summary.csv")
    lines = [r"\begin{tabular}{llcccccc}", r"\toprule",
             r"Task / protocol & Model & Acc@100\% & Acc@80\% & Acc@50\% & AURC & ECE & Rises? \\", r"\midrule"]
    names = {("A", "random"): "A / random", ("A", "zone"): "A / zone", ("A", "country"): "A / country",
             ("B", "easy"): "B / lab", ("B", "realistic"): "B / field"}
    for r in ab.itertuples():
        lines.append(f"{names[(r.task, r.protocol)]} & {MODEL_LABELS[r.model]} & {r.acc_full_coverage:.3f} & "
                     f"{r.sel_acc_at_80pct_cov:.3f} & {r.sel_acc_at_50pct_cov:.3f} & {r.aurc:.3f} & {r.ece:.3f} & "
                     f"{'yes' if r.acc_rises_when_abstaining else 'no'} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "abstention.tex").write_text("\n".join(lines))


def key_numbers():
    chk = json.loads((TABLES / "taskA_logreg_check.json").read_text())
    print("logreg check:", chk)


if __name__ == "__main__":
    table_a(); table_b(); table_comb(); table_abst(); key_numbers()
    print("tables written to", OUT)
