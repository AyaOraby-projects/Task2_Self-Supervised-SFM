# NIR Calibration Transfer Across Scanners

Predicts `TLC/SUM` and `Starch/SUM` (percentage scale) from near-infrared reflectance spectra, and tests whether a calibration built on five scanners works on another one.

## Contents
- [Recommendation](#recommendation)
- [Data](#data)
- [Method](#method)
- [Results](#results)
- [Blind predictions](#blind-predictions)
- [Limitations](#limitations)
- [Getting started](#getting-started)
- [Project structure](#project-structure)

## Recommendation
Use the **original calibration without bias correction**: SNV + PLS for TLC/SUM and raw PLS for Starch/SUM. Treat this as provisional.

**Main limitation:** scanner 74 has no independent accuracy test, and only 24 samples are labelled.

## Data
| Item | Description |
|---|---|
| Spectra | 7 CSV files, one per scanner, 257 reflectance channels |
| Readings | 30 samples × 3 repeats = 90 per scanner |
| Reference values | `Reference values.xlsx`, 24 labelled samples |
| Blind samples | 2, 4, 13, 18, 21, 27 |
| Reading ID | `303` means sample 30, repeat 3 |
| Shared grid | 3921.57 to 7407.35 cm⁻¹, 257 points, linear interpolation |

| Scanners | Role |
|---|---|
| 3, 4, 11, 22, 52 | Source (training) |
| 41 | Calibration transfer test |
| 74 | Final prediction |

The audit found no missing, unexpected or duplicate readings and no non-positive reflectance. Values above 100% are kept, since a sample can reflect more than the reference tile. Raw data are not included in this repository.

## Method
1. **Preprocessing:** the three repeats are averaged. SNV (standard normal variate) normalises each spectrum using only its own mean and standard deviation.
2. **Models:** training-mean baseline, PLS, and SNV + PLS. The number of components (1 to 12) is tuned by grouped 5-fold cross-validation inside the training data.
3. **Validation:** 24-fold leave-one-physical-sample-out. All repeats and scanners of a sample stay together.
4. **Transfer:** up to six standards are chosen with the Kennard-Stone method from source spectra. The bias offset is the mean paired difference between the new scanner and the source scanners.
5. **Decision rule:** RMSEP on scanner 41 must be at most half the reference standard deviation. Bias correction is used only if the 95% bootstrap interval for the change in MAE is entirely below zero. These limits are project assumptions, not supplied tolerances.
6. **Review flag:** set when repeats disagree strongly, the spectrum shape is unusual (PCA residual from 8 components), or a prediction falls outside 0 to 100.

## Results
All errors are in percentage points, on held-out samples.

### Model selection (mean RMSEP, source scanners)
| Target | PLS | SNV + PLS | Chosen |
|---|---|---|---|
| TLC/SUM | 5.96 | **4.84** | SNV + PLS |
| Starch/SUM | **5.30** | 5.62 | PLS |

### Transfer to scanner 41 (RMSEP)
| Target | Mean baseline | Original | Bias-corrected | Limit |
|---|---|---|---|---|
| TLC/SUM | 15.82 | 4.88 | 4.60 | 7.74 |
| Starch/SUM | 12.98 | 6.08 | 5.68 | 6.35 |

### Is bias correction worth it?
| Target | MAE change | 95% interval |
|---|---|---|
| TLC/SUM | -0.14 | -0.89 to 0.64 |
| Starch/SUM | -0.21 | -0.86 to 0.41 |

Both intervals include zero, so a benefit is not established. Removing one standard moves the offset by at most 0.57 (TLC) and 0.87 (Starch).

### Data leakage check
Fixed 8-component PLS, one split.

| Target | Random scan split (wrong) | Grouped by sample |
|---|---|---|
| TLC/SUM | 4.00 | 8.12 |
| Starch/SUM | 3.78 | 6.05 |

### Largest error
Sample 25 on scanner 22, TLC/SUM: predicted 20.31 against a reference of 3.43. The other scanners do not show a similar error, which points to an instrument-specific problem. The review rule did **not** flag it.

## Blind predictions
[`results/predictions.csv`](results/predictions.csv) has 42 rows (6 samples × 7 scanners):

```
scanner_id,sample_id,TLC/SUM,Starch/SUM,review
```

`review = 1` means at least one prediction needs checking. Ten rows are flagged: all six from scanner 74, and sample 2 on scanners 3, 4, 11 and 41.

Sample 2 has negative Starch/SUM on scanners 3, 4, 11, 41 and 74. These are not valid concentrations. Its values on scanners 22 and 52 (1.39 and 3.95) are not flagged but should be checked too.

## Limitations
- The labelled set is small (24 samples).
- The model type was chosen on the same folds that report its error, so errors are probably optimistic.
- The bootstrap result applies to scanner 41 with these samples only.
- Blind-set accuracy cannot be measured without reference values.
- Passing the review rule does not guarantee an accurate prediction.

## Getting started
Requires Python 3.12.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
pytest -q                        # tests, no data needed
python build_report.py           # rebuild CSV and report from saved notebook outputs
```

To reproduce the analysis, copy `Scanner_{3,4,11,22,41,52,74}.csv` and `Reference values.xlsx` into `data/raw/`, then run:

```bash
jupyter nbconvert --to notebook --execute NIR_Chemometrics_Complete_Analysis_Arabic.ipynb --output-dir outputs --output executed.ipynb --ExecutePreprocessor.timeout=1200
```

This creates `models/model.joblib` and the files in `outputs/`. Predict one sample without retraining:

```bash
python inference.py models/model.joblib data/raw/Scanner_41.csv 2
```

Only load `.joblib` files you trust. See [`Instructions.md`](Instructions.md) for details.

## Project structure
```
.
├── NIR_Chemometrics_Complete_Analysis_Arabic.ipynb   # analysis (English and Arabic)
├── inference.py          # loading and prediction
├── build_report.py       # CSV and report from saved outputs
├── requirements.txt      # pinned dependencies
├── Instructions.md
├── data/raw/             # input files (ignored by git)
├── results/
│   ├── predictions.csv
│   └── report.html       # offline interactive report (download, then open)
└── tests/test_project.py
```
