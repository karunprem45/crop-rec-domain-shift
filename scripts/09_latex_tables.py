"""Step 9: write LaTeX tables (report/tables/*.tex) and key numbers straight from results."""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from src.config import ROOT, TABLES, CROPS, PROCESSED
from src.models import MODEL_LABELS

OUT = ROOT / "report" / "tables"
OUT.mkdir(parents=True, exist_ok=True)
ORDER = ["majority", "stratified", "logreg", "svm", "rf", "gda", "knn"]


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
    get = lambda p: b[b.protocol == p].set_index("model").reindex(ORDER)
    e25, e, dv, f = (get("easy (PV split, 25 cls)"), get("easy (PV split, PlantDoc cls)"),
                     get("PlantDoc dev"), get("realistic (PlantDoc test)"))
    ce, cd, cf = bold_max(e.macro_f1), bold_max(dv.macro_f1), bold_max(f.macro_f1)
    lines = [r"\begin{tabular}{lccccccc}", r"\toprule",
             r" & \multicolumn{2}{c}{PlantVillage split (lab)} & PlantDoc dev & \multicolumn{3}{c}{PlantDoc test (field)} & \\",
             r"\cmidrule(lr){2-3}\cmidrule(lr){4-4}\cmidrule(lr){5-7}",
             r"Model & F1 (25 cls) & F1 (19 cls) & F1 (selection) & F1 & Bal.\ acc. & Acc. & Gap (F1) \\", r"\midrule"]
    for i, m in enumerate(ORDER):
        lines.append(f"{MODEL_LABELS[m]} & {e25.loc[m, 'macro_f1']:.3f} & {ce[i]} & {cd[i]} & {cf[i]} & "
                     f"{f.loc[m, 'balanced_acc']:.3f} & {f.loc[m, 'accuracy']:.3f} & "
                     f"{e.loc[m, 'macro_f1'] - f.loc[m, 'macro_f1']:.3f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "taskB_metrics.tex").write_text("\n".join(lines))


def table_field_boot():
    fb = pd.read_csv(TABLES / "taskB_field_test_bootstrap.csv").set_index("model")
    lines = [r"\begin{tabular}{lccc}", r"\toprule",
             r"Model & Macro-F1 [95\% CI] & $\Delta$ vs.\ stratified [95\% CI] & $P(\Delta \le 0)$ \\", r"\midrule"]
    for m in [x for x in ORDER if x in fb.index]:
        r = fb.loc[m]
        d = "--" if m == "stratified" else f"{r.diff_vs_stratified:+.3f} [{r.diff_ci_low:+.3f}, {r.diff_ci_high:+.3f}]"
        pv = "--" if m == "stratified" else f"{r.p_not_better:.3f}"
        lines.append(f"{MODEL_LABELS[m]} & {r.macro_f1:.3f} [{r.ci_low:.3f}, {r.ci_high:.3f}] & {d} & {pv} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "taskB_field_bootstrap.tex").write_text("\n".join(lines))


def table_ablation():
    ab = pd.read_csv(TABLES / "taskB_ablation.csv")
    lines = [r"\begin{tabular}{lccccc}", r"\toprule",
             r" & & \multicolumn{2}{c}{Lab (PV split)} & \multicolumn{2}{c}{Field (PlantDoc test)} \\",
             r"\cmidrule(lr){3-4}\cmidrule(lr){5-6}",
             r"Feature family & \# features & Log.\ reg. & RF & Log.\ reg. & RF \\", r"\midrule"]
    for fam, g in ab.groupby("family", sort=False):
        g = g.set_index("model")
        lines.append(f"{fam} & {int(g.n_features.iloc[0])} & {g.loc['logreg', 'lab_macro_f1']:.3f} & "
                     f"{g.loc['rf', 'lab_macro_f1']:.3f} & {g.loc['logreg', 'field_test_macro_f1']:.3f} & "
                     f"{g.loc['rf', 'field_test_macro_f1']:.3f} \\\\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "taskB_ablation.tex").write_text("\n".join(lines))


def table_mapping():
    sys.path.insert(0, str(ROOT / "scripts"))
    from importlib import import_module
    pd_map = import_module("04_image_features").PD_MAP
    sp = pd.read_csv(PROCESSED / "plantdoc_split.csv")
    pv = pd.read_parquet(PROCESSED / "img_features_plantvillage.parquet", columns=["label"])
    pv_n = pv.label.value_counts()
    inv = {v: k for k, v in pd_map.items()}
    esc = lambda t: t.replace("_", r"\_").replace("&", r"\&")
    lines = [r"\begin{tabular}{llrrr}", r"\toprule",
             r"PlantVillage class (training label) & PlantDoc folder & PV images & PD dev & PD test \\", r"\midrule"]
    for cls in sorted(pv_n.index):
        n_dev = int(((sp.label == cls) & (sp.split == "dev")).sum())
        n_test = int(((sp.label == cls) & (sp.split == "test")).sum())
        pdname = esc(inv[cls]) if cls in inv else r"\emph{none}"
        name = cls.replace("Corn_(maize)", "Maize").replace("___", ": ")
        lines.append(f"{esc(name)} & {pdname} & {pv_n[cls]:,} & {n_dev} & {n_test} \\\\")
    lines += [r"\midrule", f"Total & & {pv_n.sum():,} & {(sp.split == 'dev').sum()} & {(sp.split == 'test').sum()} \\\\",
              r"\bottomrule", r"\end{tabular}"]
    (OUT / "class_mapping.tex").write_text("\n".join(lines))


def table_comb():
    c = pd.read_csv(TABLES / "combination_summary.csv")
    bd = pd.read_csv(TABLES / "combination_D_bootstrap.csv")
    lines = [r"\begin{tabular}{l" + "c" * len(CROPS) + "}", r"\toprule",
             "D variant & " + " & ".join(CROPS) + r" \\", r"\midrule"]
    for v, lab in (("D_global", "Global"), ("D_crop_known", "Crop known")):
        d = bd[bd.variant == v].set_index("crop").reindex(CROPS)
        lines.append(lab + " (dev) & " + " & ".join(
            f"{r.D:.2f} [{r.ci_low:.2f}, {r.ci_high:.2f}]" for r in d.itertuples()) + r" \\")
        lines.append(lab + " (test check) & " + " & ".join(f"{r.D_test:.2f}" for r in d.itertuples()) + r" \\")
    n = bd[bd.variant == "D_global"].set_index("crop").reindex(CROPS)
    lines.append(r"\midrule")
    lines.append("Images (dev / test) & " + " & ".join(f"{r.n_dev} / {r.n_test}" for r in n.itertuples()) + r" \\")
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

    tr = pd.read_csv(TABLES / "combination_tradeoff.csv")
    tr = tr[tr.protocol == "country"]
    lines = [r"\begin{tabular}{lcccccccc}", r"\toprule",
             r" & \multicolumn{4}{c}{Global $D$} & \multicolumn{4}{c}{Crop-known $D$} \\",
             r"\cmidrule(lr){2-5}\cmidrule(lr){6-9}",
             r"$\alpha$ & Changed & $S$ kept & $\bar D$ & Match & Changed & $S$ kept & $\bar D$ & Match \\", r"\midrule"]
    for a in (0.0, 0.5, 1.0, 2.0, 3.0):
        cells = []
        for v in ("D_global", "D_crop_known"):
            r = tr[(tr.D_variant == v) & np.isclose(tr.alpha, a)].iloc[0]
            cells += [f"{r.top_pick_changed:.1%}".replace("%", r"\%"), f"{r.S_retained:.2f}",
                      f"{r.mean_D_of_pick:.3f}", f"{r.match_lucas:.3f}"]
        lines.append(f"{a:g} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}"]
    (OUT / "tradeoff.tex").write_text("\n".join(lines))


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
    table_a(); table_b(); table_field_boot(); table_ablation(); table_mapping()
    table_comb(); table_abst(); key_numbers()
    print("tables written to", OUT)
