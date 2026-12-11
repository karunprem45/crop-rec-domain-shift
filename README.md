# Diagnosability-Weighted Crop Recommendation Under Domain Shift

EECE 5644 (Machine Learning and Pattern Recognition) term project, Fall 2026, Group 14.

Krishna Prasad Selvaraj, Karuniya Premnath, Karishma Premnath.

## Deliverables

| | File |
|---|---|
| Final report (PDF, course format) | [`report/TPG14-EECE5644_2026Fall_Term_Project_Report.pdf`](report/TPG14-EECE5644_2026Fall_Term_Project_Report.pdf) |
| Presentation slides (PowerPoint, 15 slides with speaker notes) | [`presentation/TPG14-EECE5644_2026Fall_Presentation.pptx`](presentation/TPG14-EECE5644_2026Fall_Presentation.pptx) |
| Project proposal (as submitted) | [`proposal/EECE5644_Project_Proposal_Group14.pdf`](proposal/EECE5644_Project_Proposal_Group14.pdf) |

The report source is `report/report.tex`, the slides are built by `presentation/make_pptx.py`, and the proposal source is `proposal/EECE5644_Project_Proposal_Group14.tex`.

## What the project does

There are two prediction tasks, plus a step that links them.

* **Task A: which crop fits a location.** Input is soil and climate at a LUCAS survey point. Output is one of 5 crops: maize, potato, tomato, apple or grape.
* **Task B: which disease a leaf has.** Input is a leaf photo. Output is one of 25 crop–disease classes. The model is trained on PlantVillage lab photos and tested on PlantDoc field photos.
* **Combination.** Crops are ranked by `S(c|x) × D(c)^α`.
  * `S` is the Task A probability.
  * `D` is how well Task B diagnoses crop `c` in field photos (macro-F1).
  * Sweeping α from 0 to 3 shows how much location suitability is given up to favour crops that can be diagnosed. We report this as a trade-off, not as a better recommender.
* **Abstention.** Either model can answer "ask an expert" when its top probability is below a threshold τ (Chow's reject option). We report risk–coverage curves and calibration.

No deep learning is used.
* Image features are hand-crafted: 38 colour, 40 texture (GLCM and LBP) and 7 lesion features.
* Multinomial logistic regression is written from scratch in NumPy (`src/models.py`). It agrees with scikit-learn on 99.95% of predictions; the largest probability difference is 5e-4.

## Results

All numbers are macro-F1 unless stated. Full tables are in `results/tables/` and in the report.

| | Best model | Score | Stratified random baseline |
|---|---|---|---|
| Task A, random 5-fold | Random forest | 0.61 | 0.19 |
| Task A, leave-one-zone-out | Random forest | 0.46 | 0.19 |
| Task A, leave-one-country-out | RBF SVM | 0.45 | 0.19 |
| Task B, PlantVillage held-out lab photos (25 classes) | RBF SVM | 0.90 | 0.04 |
| Task B, PlantDoc test half (field photos) | Logistic regression | 0.075 | 0.056 |

* **Task A** still works on countries it never saw, although it loses about a quarter of its score.
* **Task B** fails on field photos.
  * Its gain over random guessing is +0.019, with a 95% bootstrap CI of [−0.002, 0.042], so it is not significant.
  * The best lab model, the SVM, scores no better than random in the field.
* **Combination.** We use the crop-known version of `D`: the crop is known and the model only picks the disease. Under the country hold-out, `S × D` changes 24% of top picks and keeps 94% of the location score.
* **Abstention** raises accuracy for Task A and for Task B on lab photos. It does not help on field photos, where the model's confidence carries no information.

## Setup

You need:
* Python 3.12 or newer (developed on 3.14);
* a LaTeX install with `latexmk`, to build the report;
* about 4 GB of free disk space for the raw data.

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
```

`run_all.sh` creates the virtual environment itself if `.venv` does not exist yet.

## Run it

```bash
./run_all.sh
```

A full run from scratch took about 1.5 hours on a 10-core laptop. Most of that is the leave-one-country-out SVM and image feature extraction. Each step caches its output, so reruns skip finished work.
* To recompute features, delete files in `data/processed/`.
* To retrain models, delete files in `results/oof/`.

The random seed is fixed at 5644, and a rerun reproduces every table exactly.

| Step | Script | What it does |
|---|---|---|
| 0 | `00_download.py` | Downloads LUCAS (Zenodo), PlantVillage (5 crops only), PlantDoc and WorldClim into `data/raw/` |
| 1 | `01_lucas_points.py` | Keeps one row per LUCAS point (46,643 unique points), then caps classes at 1,500 → 6,609 points |
| 2 | `02_soil_features.py` | 16 SoilGrids values (8 properties × 0–5 and 15–30 cm) plus the WRB soil group, from 1 km rasters |
| 3 | `03_climate_features.py` | 10 climate features from WorldClim 2.1 monthly normals (1970–2000) |
| 4 | `04_image_features.py` | Leaf segmentation and 85 image features for PlantVillage and PlantDoc |
| 5 | `05_task_a.py` | Task A: 5 models and 2 baselines under 3 CV protocols |
| 6 | `06_task_b.py` | Task B: 5 models and 2 baselines. Splits PlantDoc 50/50 into dev and test |
| 6b | `06b_task_b_ablation.py` | Task B with one feature family at a time (colour, texture, lesion) |
| 7 | `07_combination_abstention.py` | D(c) with bootstrap CIs, the S·D^α trade-off, field-test bootstrap, risk–coverage, calibration |
| 8 | `08_figures.py`, `fig_segmentation.py` | Figures in `results/figures/` |
| 9 | `09_latex_tables.py`, then `latexmk` | LaTeX tables in `report/tables/`; the final report as `report/TPG14-EECE5644_2026Fall_Term_Project_Report.pdf` |

## Method details

**Models.** Five models are trained in both tasks:
* logistic regression (NumPy);
* RBF SVM;
* random forest;
* GDA (QDA with regularization);
* k-NN.

Two baselines are trained alongside them: majority class, and stratified random guessing.

**No leakage.** Scaling, PCA and hyperparameter search all happen inside the training folds, using a nested 3-fold inner CV. For the zone and country protocols the inner CV is grouped too.

**Task A protocols:**
* random 5-fold;
* leave-one-zone-out, with 6 k-means zones fit on the 26 standardized continuous features (soil type and coordinates excluded);
* leave-one-country-out (28 countries).

**Task B setup:**
* PlantVillage is capped at 500 images per class (11,723 images).
* Features go through standardization and then PCA keeping 95% of the variance.
* PlantDoc is split once, stratified by class:
  * **dev** (873 images) is used to pick the field model and to estimate D(c);
  * **test** (874 images) is used for every reported field score.

**Class mapping.** 19 PlantDoc classes map onto the 25 PlantVillage classes (table in the report appendix). Six classes have no PlantDoc photos: apple black rot, maize healthy, grape esca, grape leaf blight, potato healthy and tomato target spot. The model can still predict them, and those predictions count as errors.

## Repository layout

```
src/config.py            paths, crop codes, seed
src/models.py            SoftmaxRegression (NumPy) and the model/grid factory
src/experiment.py        nested tuning and baselines
src/evaluation.py        macro-F1, top-2, risk-coverage, reliability/ECE
src/image_features.py    segmentation and image features
scripts/                 pipeline steps 00-09
data/processed/          feature tables and the PlantDoc dev/test split (committed)
data/raw/, data/cache/   downloads and SoilGrids windows (not committed, ~3.6 GB)
results/oof/             out-of-fold and test-set probabilities for every model
results/tables/          CSV results
results/figures/         PNG figures
report/report.tex        final report source (course format: Times 11 pt, 1.5 spacing, sections I-VII, Appendix)
report/tables/           LaTeX tables generated by step 9
report/TPG14-...pdf      final report PDF
presentation/            slides (.pptx) and make_pptx.py, which builds them from results/figures/
proposal/                project proposal: LaTeX source and the submitted PDF
```

To rebuild the slides after changing results: `pip install python-pptx`, then `python presentation/make_pptx.py`.

## Changes from the proposal

Each change is explained in the report, including a section answering the proposal feedback.

1. **Climate data: WorldClim 2.1 instead of Open-Meteo/ERA5.** Open-Meteo's free tier counts one year of daily data at one location as about 26 calls, against a limit of 10,000 calls per day. ERA5 for all our points would have taken several days per year of data. WorldClim's resolution (about 18 km) is close to ERA5's (about 25 km).
2. **SoilGrids at 1 km instead of 250 m.** The REST API allows about 5 requests per minute. Following the proposal's fallback plan, we read ISRIC's 1 km GeoTIFFs as raster windows instead.
3. **Duplicate LUCAS points removed.** A point surveyed in several years appears once. If the crop changed between years (rotation), we keep the rarest target crop. 3 points with no SoilGrids value within 2 km are dropped (6,606 used).
4. **Image preprocessing.** Gray-world white balance turned leaf images purple, so it was replaced by a lightness-only stretch. The leaf mask is a saturation threshold filled to its convex hull (see `results/figures/taskB_segmentation_examples.png`).
5. **D(c) measured on separate data.** D(c) is estimated on the PlantDoc dev half, never on the test half used for reporting.
6. **Combination reported as a trade-off curve over α**, not as an improvement claim.

## Contributions

* **Karuniya Premnath:** Task A (LUCAS processing, soil and climate features, CV protocols, k-means zones, NumPy logistic regression).
* **Krishna Prasad Selvaraj:** Task B (image pipelines, segmentation, features, class mapping, dev/test split, ablation).
* **Karishma Premnath:** baselines and validation, and the combination and abstention analysis.

All three reviewed the code and results and wrote the report.

## Data sources

* ST_LUCAS v2.0.1, harmonized LUCAS survey points (Zenodo record 15349226)
* SoilGrids 2.0, ISRIC
* WorldClim 2.1, Fick and Hijmans (2017)
* PlantVillage, Hughes and Salathé (2015)
* PlantDoc, Singh et al. (2020)
