"""Build the Group 14 presentation as a PowerPoint file.

Same content as the online slide deck. Layout is written in 1920x1080 "px"
units and converted to inches; font sizes are px / 2 in points.

    pip install python-pptx
    python presentation/make_pptx.py
"""
from pathlib import Path

from lxml import etree
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_CONNECTOR, MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Emu, Pt
from PIL import Image

ROOT = Path(__file__).resolve().parents[1]
FIGS = ROOT / "results" / "figures"
OUT = ROOT / "presentation" / "TPG14-EECE5644_2026Fall_Presentation.pptx"

FOREST, PAPER, CARD = "17302A", "F5F3EA", "FDFCF8"
BODY, RUST, RUST_LIGHT, MIST, LINE, MUTED = "3D4A45", "A94F12", "E59A5C", "BFD2C9", "D9D5C5", "5E6964"
FONT = "Arial"


def px(v):
    return Emu(int(v * 6350))  # 1920 px = 13.333 in = 12,192,000 EMU


def rgb(h):
    return RGBColor.from_string(h)


prs = Presentation()
prs.slide_width, prs.slide_height = px(1920), px(1080)
BLANK = prs.slide_layouts[6]
page = 0


def new_slide(dark=False):
    global page
    page += 1
    s = prs.slides.add_slide(BLANK)
    s.background.fill.solid()
    s.background.fill.fore_color.rgb = rgb(FOREST if dark else PAPER)
    return s


def text(s, x, y, w, h, runs, size=32, color=BODY, bold=False, align=PP_ALIGN.LEFT,
         anchor=MSO_ANCHOR.TOP, spacing=None):
    """runs: str, or list of paragraphs, each a str or a list of (text, bold) pairs."""
    tb = s.shapes.add_textbox(px(x), px(y), px(w), px(h))
    tf = tb.text_frame
    tf.word_wrap = True
    tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
    tf.vertical_anchor = anchor
    paras = [runs] if isinstance(runs, str) else runs
    for i, para in enumerate(paras):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        if i:
            p.space_before = Pt(size * 0.4)
        parts = [(para, bold)] if isinstance(para, str) else para
        for t, b in parts:
            r = p.add_run()
            r.text = t
            f = r.font
            f.name, f.size, f.bold, f.color.rgb = FONT, Pt(size / 2), b, rgb(color)
            if spacing:
                rPr = r._r.get_or_add_rPr()
                rPr.set("spc", str(spacing))
    return tb


def box(s, x, y, w, h, fill=CARD, line=LINE, radius=True, lw=2):
    shp = s.shapes.add_shape(MSO_SHAPE.ROUNDED_RECTANGLE if radius else MSO_SHAPE.RECTANGLE,
                             px(x), px(y), px(w), px(h))
    if radius:
        shp.adjustments[0] = min(16 / min(w, h), 0.5)
    shp.fill.solid()
    shp.fill.fore_color.rgb = rgb(fill)
    if line:
        shp.line.color.rgb = rgb(line)
        shp.line.width = px(lw)
    else:
        shp.line.fill.background()
    shp.shadow.inherit = False
    return shp


def picture(s, name, x, y, w, h, alt):
    """Image fitted inside (x, y, w, h) on a white rounded panel."""
    box(s, x, y, w, h, fill="FFFFFF")
    iw, ih = Image.open(FIGS / name).size
    pad = 16
    bw, bh = w - 2 * pad, h - 2 * pad
    scale = min(bw / iw, bh / ih)
    dw, dh = iw * scale, ih * scale
    pic = s.shapes.add_picture(str(FIGS / name), px(x + pad + (bw - dw) / 2),
                               px(y + pad + (bh - dh) / 2), px(dw), px(dh))
    pic._element.nvPicPr.cNvPr.set("descr", alt)
    return pic


def header(s, eyebrow, title, dark=False, h=80):
    text(s, 128, 128, 1664, 32, eyebrow.upper(), 24, RUST_LIGHT if dark else RUST, True, spacing=300)
    text(s, 128, 168, 1664, h, title, 64, PAPER if dark else FOREST, True)


def footer(s, label="EECE 5644 · Group 14", dark=False):
    c = MIST if dark else "6B7570"
    text(s, 128, 1000, 1400, 32, label, 24, c)
    text(s, 1592, 1000, 200, 32, str(page), 24, c, align=PP_ALIGN.RIGHT)


def card(s, x, y, w, h, tag, title=None, body=None, body_size=28, title_size=44):
    box(s, x, y, w, h)
    text(s, x + 32, y + 32, w - 64, 32, tag.upper(), 24, RUST, True, spacing=200)
    yy = y + 76
    if title:
        text(s, x + 32, yy, w - 64, 56, title, title_size, FOREST, True)
        yy += 70
    if body:
        text(s, x + 32, yy, w - 64, y + h - yy - 24, body, body_size, BODY)


def stat(s, x, y, w, num, label, color=FOREST, size=96):
    text(s, x, y, w, size * 1.2, num, size, color, True)
    text(s, x, y + size * 1.2, w, 34, label, 24, BODY)


def arrow(s, x1, y1, x2, y2, color=FOREST):
    c = s.shapes.add_connector(MSO_CONNECTOR.STRAIGHT, px(x1), px(y1), px(x2), px(y2))
    c.line.color.rgb = rgb(color)
    c.line.width = px(3)
    ln = c.line._get_or_add_ln()
    tail = etree.SubElement(ln, "{http://schemas.openxmlformats.org/drawingml/2006/main}tailEnd")
    tail.set("type", "triangle")


def table(s, x, y, w, rows, widths, row_h=60, size=28):
    shp = s.shapes.add_table(len(rows), len(rows[0]), px(x), px(y), px(w), px(row_h * len(rows)))
    tbl = shp.table
    for j, frac in enumerate(widths):
        tbl.columns[j].width = px(w * frac)
    for i, row in enumerate(rows):
        tbl.rows[i].height = px(row_h)
        for j, val in enumerate(row):
            cell = tbl.cell(i, j)
            cell.fill.solid()
            cell.fill.fore_color.rgb = rgb("E9E6D9" if i == 0 else (CARD if i % 2 else PAPER))
            cell.margin_left = cell.margin_right = px(14)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            tf = cell.text_frame
            tf.word_wrap = True
            p = tf.paragraphs[0]
            r = p.add_run()
            r.text = val
            r.font.name, r.font.size, r.font.bold = FONT, Pt(size / 2), i == 0
            r.font.color.rgb = rgb(FOREST if i == 0 else BODY)
    return tbl


def notes(s, t):
    s.notes_slide.notes_text_frame.text = t


# 1 Cover --------------------------------------------------------------------
s = new_slide(dark=True)
text(s, 128, 128, 1664, 32, "EECE 5644 · MACHINE LEARNING AND PATTERN RECOGNITION · FALL 2026",
     24, RUST_LIGHT, True, spacing=300)
text(s, 128, 330, 1500, 330, "Diagnosability-Weighted Crop Recommendation Under Domain Shift",
     96, PAPER, True)
text(s, 128, 760, 1664, 56, "Project Group 14", 44, PAPER)
text(s, 128, 826, 1664, 44, "Krishna Prasad Selvaraj · Karuniya Premnath · Karishma Premnath", 32, MIST)
text(s, 128, 884, 1664, 34, "Department of Electrical and Computer Engineering, Northeastern University · "
     "December 2026", 24, MIST)
notes(s, "Introduce the team and the title. One sentence: we built two classical machine-learning "
      "models for farmers, one that suggests a crop from soil and climate and one that names a leaf "
      "disease from a photo, and we tested both under the conditions they would actually be used in.")

# 2 Motivation ---------------------------------------------------------------
s = new_slide()
header(s, "Motivation", "Two questions a farmer asks")
card(s, 128, 290, 816, 300, "Task A", "Which crop suits my land?",
     "Soil and climate at a location → one of 5 crops: maize, potato, tomato, apple, grape.", title_size=38)
card(s, 976, 290, 816, 300, "Task B", "What disease does my plant have?",
     "A leaf photo → one of 25 crop–disease classes for the same 5 crops.", title_size=38)
text(s, 128, 660, 1500, 130, [[("Most work tests models on data like their training data. We test both "
                                "tasks the way they would be used: ", False),
                               ("in countries the model never saw", True), (", and ", False),
                               ("on photos taken in the field", True), (".", False)]], 32, BODY)
footer(s)
notes(s, "Two problems. Task A predicts which of five crops is grown at a location from soil and "
      "climate. Task B names a leaf disease from a photo. The point of the project is not just "
      "accuracy, but how much accuracy survives when conditions change: a new country for Task A, "
      "field photos instead of lab photos for Task B. We also link the two tasks and let each model "
      "say “ask an expert”.")

# 3 Data ---------------------------------------------------------------------
s = new_slide()
header(s, "Data", "Five public datasets")
table(s, 128, 290, 1664, [
    ["Source", "Used for", "Size here", "Notes"],
    ["LUCAS (EU land survey)", "Task A labels", "6,606 points, 28 countries", "surveys 2006–2018"],
    ["SoilGrids 2.0", "Task A soil", "16 values + soil type", "1 km rasters"],
    ["WorldClim 2.1", "Task A climate", "10 features", "1970–2000 normals"],
    ["PlantVillage", "Task B training", "31,397 images, 25 classes", "lab photos"],
    ["PlantDoc", "Task B dev and test", "1,747 images, 19 classes", "field photos"],
], [0.26, 0.24, 0.28, 0.22], row_h=64)
text(s, 128, 740, 1664, 44, "No deep learning: every model runs on hand-built features.", 32, BODY)
footer(s)
notes(s, "All data is real and public. LUCAS gives the crop actually grown at surveyed points across "
      "the EU. SoilGrids and WorldClim give soil and climate at those points. PlantVillage is the "
      "standard lab image set; PlantDoc has field photos of the same diseases. PlantDoc is never used "
      "for training.")

# 4 Task A data --------------------------------------------------------------
s = new_slide()
header(s, "Task A data", "One row per surveyed location")
stat(s, 128, 290, 800, "74,694", "LUCAS observations of the five crops")
stat(s, 128, 440, 800, "46,643", "unique points after keeping one row per location")
stat(s, 128, 590, 800, "6,606", "points used: classes capped at 1,500; tomato has 608", RUST)
text(s, 128, 760, 800, 80, "Features: 8 soil properties at 2 depths, WRB soil type, 10 climate "
     "features. Coordinates are not used.", 24, BODY)
picture(s, "taskA_points_map.png", 984, 290, 808, 580,
        "Map of the 6,606 LUCAS points across Europe, coloured by crop")
footer(s)
notes(s, "The same LUCAS point is surveyed in several years. If we kept every visit, the same location "
      "with identical features would land in both training and test folds, which inflates scores. So "
      "we keep one row per point before any split; when the crop changed between years we keep the "
      "rarest crop so small classes survive. The map shows the 6,606 points; tomato is concentrated "
      "in Italy and Spain.")

# 5 Task B data --------------------------------------------------------------
s = new_slide()
header(s, "Task B data", "Train on lab photos, test in the field")
picture(s, "taskB_segmentation_examples.png", 128, 290, 760, 640,
        "Leaf segmentation on lab photos (top two rows) and field photos (bottom two rows), one per crop")
card(s, 924, 290, 868, 196, "PlantVillage · training",
     body="11,723 lab photos (500 per class), one leaf on a plain background.")
card(s, 924, 512, 868, 196, "PlantDoc · never trained on",
     body="1,747 field photos, split once: dev 873 to pick the model, test 874 for reported scores.")
card(s, 924, 734, 868, 196, "85 features per image",
     body="Colour 38 · texture 40 (GLCM, LBP) · lesion 7, computed inside the leaf mask.")
footer(s)
notes(s, "Top rows: lab photos, where the saturation mask finds the leaf cleanly. Bottom rows: field "
      "photos, with several leaves, stems and background, so the mask covers much of the scene. "
      "PlantDoc is split once into a dev half, used only to choose the field model and to estimate "
      "diagnosability D(c), and a test half, used only for the numbers we report. This answers the "
      "proposal feedback about estimating D on separate data. 6 of the 25 classes have no PlantDoc "
      "photos; predicting them counts as an error.")

# 6 Pipeline -----------------------------------------------------------------
s = new_slide()
header(s, "Method", "Two models, one combined decision")
rows = [
    [("LUCAS points", "1 per location"), ("Soil + climate", "26 values + type"),
     ("Task A models", "3 test protocols"), ("S(c | x)", "crop score")],
    [("PlantVillage", "lab photos"), ("Segment leaf", "85 features, PCA"),
     ("Task B models", "tested on PlantDoc"), ("D(c)", "field macro-F1")],
]
BW, BH, GAP = 270, 120, 56
for r, (row, y) in enumerate(zip(rows, (300, 480))):
    for i, (t, sub) in enumerate(row):
        x = 128 + i * (BW + GAP)
        box(s, x, y, BW, BH, line=RUST if i == 3 else FOREST)
        text(s, x + 12, y + 22, BW - 24, 36, t, 26, FOREST, i == 3, align=PP_ALIGN.CENTER)
        text(s, x + 12, y + 64, BW - 24, 32, sub, 24, MUTED, align=PP_ALIGN.CENTER)
        arrow(s, x + BW, y + BH / 2, x + BW + GAP, y + BH / 2)
fx = 128 + 4 * (BW + GAP)
box(s, fx, 300, 1792 - fx, 300, line=RUST)
text(s, fx + 20, 330, 1792 - fx - 40, 240,
     [[("Rank by S · D^α", True)], "trade-off curve", [("Reject option", True)], "“ask an expert” below τ"],
     26, FOREST, align=PP_ALIGN.CENTER)
text(s, 128, 700, 1500, 100, "D(c) is how well Task B diagnoses crop c on field photos. The combination "
     "needs no new training: it re-ranks stored predictions.", 32, BODY)
footer(s)
notes(s, "Each task is trained and tested on its own. S is the Task A probability for each crop. D is "
      "Task B’s macro-F1 on PlantDoc dev photos of that crop. Ranking by S times D to the power alpha "
      "favours crops that can be diagnosed in the field; alpha zero is location only. Separately, each "
      "model can abstain when its top probability is below a threshold tau.")

# 7 Validation ---------------------------------------------------------------
s = new_slide()
header(s, "Validation", "Easy testing vs realistic testing")
table(s, 128, 290, 1664, [
    ["Task", "Easy", "Realistic"],
    ["Task A", "random 5-fold CV", "leave one zone out (6 k-means zones) · leave one country out (28)"],
    ["Task B", "80/20 split inside PlantVillage", "train on PlantVillage, test on the PlantDoc test half"],
], [0.14, 0.32, 0.54], row_h=72)
cw = (1664 - 64) / 3
for i, (tag, body) in enumerate([
        ("No leakage", "Scaling, PCA and tuning are fit inside each training fold only."),
        ("Nested tuning", "Grid search with an inner 3-fold CV, grouped by zone or country for spatial tests."),
        ("Metric", "Macro-F1, so small classes count as much as large ones.")]):
    card(s, 128 + i * (cw + 32), 600, cw, 240, tag, body=body)
footer(s)
notes(s, "For Task A, random cross-validation lets the model train on neighbours of every test point. "
      "Holding out a whole zone or a whole country is closer to using the model somewhere new. The "
      "zones come from k-means on the 26 standardized continuous soil and climate features; the soil "
      "type and coordinates are left out. For Task B, the realistic test is the PlantDoc test half. "
      "Hyperparameters are always chosen inside the training data, so the held-out region or photos "
      "are never seen during tuning.")

# 8 Models -------------------------------------------------------------------
s = new_slide()
header(s, "Models", "Five classifiers, two baselines")
unit = (1664 - 64) / 3.4
for row_y, items in ((290, [(1.4, "From scratch", "Logistic regression",
                             "Written in NumPy, class-weighted, fit with L-BFGS. Agrees with scikit-learn "
                             "on 99.95% of predictions."),
                            (1, "Kernel", "SVM (RBF)", "Probabilities from Platt scaling."),
                            (1, "Ensemble", "Random forest", "300 trees, balanced weights.")]),
                     (610, [(1, "Generative", "GDA (QDA)", "One Gaussian per class, shrunk covariances."),
                            (1, "Non-parametric", "k-NN", "Distance-weighted vote."),
                            (1.4, "Baselines", "Majority and random",
                             "Always the biggest class; or random guesses in proportion to class "
                             "frequencies.")])):
    x = 128
    for flex, tag, title, body in items:
        w = unit * flex
        card(s, x, row_y, w, 290, tag, title, body)
        x += w + 32
footer(s)
notes(s, "We use methods from the course. The logistic regression is our own NumPy implementation of "
      "the class-weighted cross-entropy with an L2 penalty, minimized with L-BFGS using the analytic "
      "gradient; on Task A it matches scikit-learn on 99.95% of predictions. The stratified random "
      "baseline was added after the proposal feedback: it is a stricter test than always predicting "
      "the biggest class.")

# 9 Result A -----------------------------------------------------------------
s = new_slide()
header(s, "Result · Task A", "Crop prediction holds up in new countries")
for i, (n, l, c) in enumerate([("0.61", "random CV · random forest", FOREST),
                                ("0.46", "new zone · random forest", FOREST),
                                ("0.45", "new country · SVM", RUST),
                                ("0.19", "random guessing", "7A847F")]):
    stat(s, 128 + i * 400, 290, 380, n, l, c)
picture(s, "gap_easy_vs_realistic.png", 128, 470, 1300, 470,
        "Bar chart of easy versus realistic macro-F1 for every model, Task A on the left and Task B on the right")
footer(s, "Macro-F1, 5 classes · EECE 5644 · Group 14")
notes(s, "Every model beats both baselines under every protocol. Moving from random CV to a new zone or "
      "country costs between 0.04 and 0.21 macro-F1. k-NN loses the most because it relies on near "
      "neighbours from the same area; GDA and logistic regression lose the least but start lower. "
      "Grape and potato are easiest; maize, grown almost everywhere, and tomato are hardest under "
      "country hold-out. Temperature features carry the most random-forest importance. The right "
      "panel of the chart already shows what happens to Task B.")

# 10 Result B ----------------------------------------------------------------
s = new_slide(dark=True)
text(s, 128, 300, 1664, 32, "RESULT · TASK B", 24, RUST_LIGHT, True, spacing=300)
text(s, 128, 350, 760, 240, "0.90", 200, PAPER, True)
text(s, 128, 600, 760, 44, "lab photos (SVM)", 32, MIST)
text(s, 900, 350, 900, 240, "0.075", 200, RUST_LIGHT, True)
text(s, 900, 600, 900, 44, "field photos (best model)", 32, MIST)
text(s, 128, 700, 1550, 140, [[("Random guessing scores 0.056. The gap of +0.019 (95% CI −0.002 to "
                                "0.042) is ", False), ("not significant", True), (".", False)]],
     44, PAPER)
footer(s, "Macro-F1, PlantDoc test half, 1,000 bootstrap resamples · EECE 5644 · Group 14", dark=True)
notes(s, "This is the main negative result. On held-out lab photos the hand-crafted features work well: "
      "0.77 to 0.90 macro-F1. On field photos every model falls to 0.05 to 0.08. Logistic regression "
      "was chosen on the dev half and scores 0.075 on the test half. Compared with stratified random "
      "guessing on the same resampled images, its advantage is 0.019 with a 95% interval that includes "
      "zero. The SVM, best on lab photos, is level with random in the field.")

# 11 Why B fails -------------------------------------------------------------
s = new_slide()
header(s, "Why Task B fails", "Lab and field photos differ in feature space")
picture(s, "taskB_pca.png", 128, 290, 960, 390,
        "Left: PCA explained variance. Right: lab and field images in the first two principal "
        "components, occupying different regions")
table(s, 1124, 290, 668, [["Features", "Lab", "Field"], ["Colour", "0.64", "0.06"],
                          ["Texture", "0.38", "0.05"], ["Lesion", "0.30", "0.03"],
                          ["All 85", "0.79", "0.075"]], [0.42, 0.29, 0.29], row_h=60)
text(s, 1124, 600, 668, 70, "Logistic regression, macro-F1 over the 19 PlantDoc classes.", 24, MUTED)
text(s, 128, 730, 1600, 200, [
    "• In the field, the leaf mask covers several leaves, stems and background, so the features "
    "describe the scene, not one leaf.",
    "• No feature family transfers on its own."], 32, BODY)
footer(s)
notes(s, "The PCA plot shows lab and field images in largely different regions of feature space, which "
      "is the domain shift. The table is the single-feature-family ablation the professor asked for: "
      "on lab photos colour does most of the work and all three families together add 0.10 to 0.15; "
      "in the field nothing transfers. The fix would be better leaf detection or features learned "
      "from field photos, which was outside the no-deep-learning scope.")

# 12 Combination -------------------------------------------------------------
s = new_slide()
header(s, "Combination", "Ranking by S · D^α is a trade-off")
picture(s, "combination.png", 128, 290, 1500, 440,
        "Left: D(c) per crop with bootstrap intervals. Middle: how top picks move under S times D. "
        "Right: trade-off curve over alpha")
stat(s, 128, 770, 360, "24%", "of top picks change", RUST)
stat(s, 528, 770, 400, "94%", "of the location score kept")
stat(s, 968, 770, 820, "0.40 → 0.48", "mean D of the recommended crop")
footer(s, "Crop-known D, α = 1, leave-one-country-out · EECE 5644 · Group 14")
notes(s, "D is measured on the PlantDoc dev half, with 95% bootstrap intervals; the crosses in the left "
      "panel are the same values on the test half, as a check. When the farmer tells the model which "
      "crop is in the photo, D is cheap to use: at alpha one, a quarter of recommendations change and "
      "they keep 94% of the location score. With the global 25-class D, 43% change, mostly towards "
      "grape, keeping only 83%. We present this as information for a decision-maker, not as better "
      "advice. Grape’s global D fell from 0.48 on dev to 0.28 on test, which is why D must not be "
      "tuned on the test set.")

# 13 Abstention --------------------------------------------------------------
s = new_slide()
header(s, "Abstention", "“Ask an expert” helps only when confidence is meaningful", h=150)
picture(s, "risk_coverage.png", 128, 360, 1020, 420,
        "Risk-coverage curves: accuracy on answered cases against share answered, rising for Task A "
        "and flat for Task B field photos")
card(s, 1180, 360, 612, 200, "Task A · works",
     body="Random forest, new country: accuracy 0.47 → 0.56 when it answers half the cases.")
card(s, 1180, 580, 612, 240, "Task B field · fails",
     body="Accuracy changes by −0.02 to +0.003. Models are overconfident: ECE 0.67 for logistic "
          "regression.")
footer(s)
notes(s, "Chow’s reject option: answer only when the top probability is above a threshold. For Task A, "
      "and for Task B on lab photos, accuracy rises as the model answers fewer cases, and random "
      "forest and SVM are well calibrated. On field photos the models are confidently wrong, so the "
      "cases they keep are no more accurate than the ones they reject. A threshold tuned on lab data "
      "would give false reassurance in the field.")

# 14 Lessons -----------------------------------------------------------------
s = new_slide()
header(s, "Takeaways", "What we learned")
lessons = [
    ("1 · Test where it will be used", "Random CV was optimistic for both tasks: mildly for Task A "
     "(−0.04 to −0.21), severely for Task B (0.90 → 0.075)."),
    ("2 · Remove duplicate locations", "One row per LUCAS point, so the same place is never in both "
     "training and test folds."),
    ("3 · Keep a separate dev split", "Grape’s global D fell from 0.48 (dev) to 0.28 (test). Values "
     "chosen on test data are too optimistic."),
    ("4 · Use a fair baseline", "Task B beats the majority baseline 15-fold, but not random guessing in "
     "proportion to class frequencies."),
]
for i, (tag, body) in enumerate(lessons):
    card(s, 128 + (i % 2) * 848, 290 + (i // 2) * 340, 816, 308, tag, body=body, body_size=32)
footer(s)
notes(s, "Four lessons. First, testing under the conditions of use changed our conclusions. Second, "
      "duplicate survey locations would have leaked between folds. Third, D has to be measured on "
      "data that is not the reported test set. Fourth, a majority-class baseline is too easy to beat "
      "when there are many unbalanced classes. Future work: add some labelled field photos to "
      "training, and calibrate the reject option on field data.")

# 15 Team --------------------------------------------------------------------
s = new_slide(dark=True)
header(s, "Team", "Who did what", dark=True)
for i, (name, role) in enumerate([
        ("Karuniya Premnath", "Task A: LUCAS points, soil and climate features, validation protocols, "
                              "NumPy logistic regression"),
        ("Krishna Prasad Selvaraj", "Task B: image pipelines, segmentation, features, class mapping, "
                                    "dev/test split"),
        ("Karishma Premnath", "Baselines and validation, bootstrap tests, the combination and "
                              "abstention analysis")]):
    x = 128 + i * (cw + 32)
    text(s, x, 290, cw, 56, name, 36, PAPER, True)
    text(s, x, 350, cw, 160, role, 28, MIST)
text(s, 128, 640, 1664, 120, "Questions?", 96, RUST_LIGHT, True)
footer(s, "Code: ./run_all.sh reproduces every number (seed 5644) · EECE 5644 · Group 14", dark=True)
notes(s, "Each member led one component, and the shared stages (data download, optional models, "
      "figures, the report) were done together. Thank the audience and take questions. Likely "
      "questions: why no deep learning (course scope); why WorldClim instead of ERA5 (API limits; "
      "similar resolution); why keep the rarest crop for rotated points (so rare classes survive); "
      "what would fix Task B (field training photos, better leaf detection).")

prs.core_properties.title = "Diagnosability-Weighted Crop Recommendation Under Domain Shift"
prs.core_properties.author = "EECE 5644 Group 14"
OUT.parent.mkdir(exist_ok=True)
prs.save(OUT)
print("wrote", OUT, page, "slides")
