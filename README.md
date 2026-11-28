# Diagnosability-Weighted Crop Recommendation Under Domain Shift

EECE 5644 term project, Fall 2026, Group 14.

* **Task A:** soil and climate at a LUCAS point → which of 5 crops is grown there.
* **Task B:** leaf photo → disease class. Trained on PlantVillage lab photos, tested on PlantDoc field photos.
* **Combination:** crops are ranked by `S(c|x) × D(c)`. `S` is the Task A probability; `D` is Task B's macro-F1 on field photos of crop `c`.
* **Abstention:** the model answers "ask an expert" when its maximum probability is below τ (Chow's reject option).

No deep learning is used. The multinomial logistic regression is written from scratch in NumPy (`src/models.py`) and checked against scikit-learn.

## Run it

```bash
./run_all.sh
```

The full run takes about 30–40 min on a 10-core laptop, mostly the leave-one-country-out SVM. Every step caches its output, so reruns are quick.

| Step | Script | Output |
|---|---|---|
| 0 | `00_download.py` | raw LUCAS, PlantVillage (5 crops), PlantDoc, WorldClim |
| 1 | `01_lucas_points.py` | `data/processed/lucas_points.csv`: 6,609 unique points, classes capped at 1,500 |
| 2 | `02_soil_features.py` | 16 SoilGrids values (8 properties × 0–5 and 15–30 cm) + WRB soil type |
| 3 | `03_climate_features.py` | 10 WorldClim climate features |
| 4 | `04_image_features.py` | 85 hand-crafted features per image (colour, GLCM, LBP, lesion) |
| 5 | `05_task_a.py` | Task A: 5 models + majority and stratified baselines × {random 5-fold, leave-one-zone-out, leave-one-country-out} |
| 6 | `06_task_b.py` | Task B: 5 models + 2 baselines; PlantVillage split vs. PlantDoc. PlantDoc is split 50/50 into dev (model choice, D(c)) and test (reported scores) |
| 6b | `06b_task_b_ablation.py` | Task B single-feature-family baselines (colour / texture / lesion) |
| 7 | `07_combination_abstention.py` | S·D^α trade-off curve, D(c) bootstrap CIs, field-test bootstrap vs. random baseline, risk–coverage, calibration |
| 8 | `08_figures.py`, `fig_segmentation.py` | `results/figures/*.png` |
| 9 | `09_latex_tables.py` + `latexmk` | `report/tables/*.tex`, `report/report.pdf` (draft report) |

Out-of-fold probabilities are saved in `results/oof/` and tables in `results/tables/`.

## Code layout

```
src/config.py          paths, crop codes, seed
src/models.py          SoftmaxRegression (NumPy) + model/grid factory
src/experiment.py      nested tuning (hyperparameters picked inside training folds only)
src/evaluation.py      macro-F1, top-2, risk–coverage, reliability/ECE
src/image_features.py  segmentation and hand-crafted image features
```

## Changes from the proposal (explained in the report)

1. **Climate source: WorldClim 2.1 instead of Open-Meteo/ERA5.** Open-Meteo's free tier counts one year of daily data at one location as about 26 calls, against a limit of 10,000 calls per day. ERA5 for our points would have taken several days per year of data. WorldClim gives 1970–2000 monthly normals at about 18 km, close to ERA5's resolution of about 25 km.
2. **SoilGrids resolution: 1 km instead of 250 m.** The REST API allows about 5 requests per minute, and remote point reads took about 1.2 s per point per layer. Following the proposal's fallback plan, we read ISRIC's 1 km aggregated GeoTIFFs as raster windows instead.
3. **LUCAS labels.** Each point appears once. A point surveyed in several years can show different crops (rotation); we keep its rarest target crop so the rare classes survive. 3 points with no SoilGrids value within 2 km are dropped.
4. **Image preprocessing.** We first tried gray-world white balance, but it shifted leaf-dominated images towards purple. It was replaced by a lightness-only stretch, and the leaf mask was changed to a saturation threshold filled to its convex hull. `results/figures/taskB_segmentation_examples.png` shows the result.
5. **PlantDoc classes.** 19 PlantDoc classes map onto the 25 PlantVillage classes for our crops. PlantDoc has no field photos for 6 of them: Apple black rot, Maize healthy, Grape esca, Grape leaf blight, Potato healthy and Tomato target spot. The model can still predict those classes, and such predictions count as errors.
