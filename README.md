# Self-Supervised Spectral Foundation Model for Multi-Gas Analysis

A masked autoencoder is pre-trained on unlabeled spectra, then a small head uses 10% of the training groups to **identify substances** and **estimate their concentration (ppm)**. It is benchmarked against PLSR and CLS.

## Summary
- On clean test spectra, the pre-trained model (SFM) has the best macro-level F1, MAE and R² of the four methods compared.
- **It is not robust to noise or wavenumber shift.** Its MAE rises from 64 to 864 ppm at the highest noise level and to 1118 ppm at the largest shift.
- This is a research prototype, not a certified safety sensor.

## Dataset
| Item | Value |
|---|---|
| Source | `Internship_Spectra_3M`, 100 HDF5 shards (not in this repository) |
| Spectra | 3,000,000 in 1,000,000 groups (3 rows per group) |
| Channels | 257, from 2083.3 to 7142.7 cm⁻¹ |
| Valid channel values | 76.2% |
| Rows usable for concentration | 83.0% |
| Split by `group_id` | train 2,549,724 / validation 150,291 / test 299,985 |
| Labeled share | 254,973 training rows (211,764 with complete ppm) |

**Targets (10 most frequent):** CO2, H2O, CS2, HCN, C2H4, H2S, CO, SO2, NO, NH3.

## Model
| Component | Description |
|---|---|
| Input | 257 channels padded to 272, split into 17 patches of 16, with validity flags |
| Backbone | 1D Transformer: 4 layers, width 128, 4 heads |
| Pre-training | 4 of 17 patches masked; loss on hidden, valid channels only; 7 epochs |
| Masked MSE | 0.193 (epoch 1) to 0.033 (epoch 7), standardised units |
| Head | Frozen backbone, one hidden layer (256), presence and concentration outputs |

**Baselines**
- **Untrained backbone:** same architecture and head, without pre-training.
- **PLSR:** 5 components, selected on validation.
- **CLS:** substance spectra estimated from the labeled rows, with a cubic baseline and non-negative fit.

## Results
### Clean test spectra (30,000 rows)
| Method | F1 | MAE (ppm) | R² |
|---|---|---|---|
| **SFM** | **0.569** | **66.8** | **0.894** |
| Untrained backbone | 0.473 | 100.6 | 0.630 |
| PLSR | 0.291 | 230.1 | 0.241 |
| CLS | 0.304 | 4348.2 | -28.757 |

### Accuracy under degradation (MAE in ppm, lower is better)
Distortions are added to 5,000 test spectra, with no retraining. Noise and drift levels are fractions of the training standard deviation; shift is in channels (about 19.8 cm⁻¹ each).

| Distortion | Level | SFM | Untrained | PLSR | CLS |
|---|---|---|---|---|---|
| None | 0 | **64.3** | 92.5 | 219.5 | 4390.5 |
| Noise | 0.02 | 98.6 | **93.2** | 219.6 | 4390.4 |
| Noise | 0.05 | 232.9 | **98.7** | 220.5 | 4397.6 |
| Noise | 0.2 | 864.1 | **153.3** | 230.5 | 4473.7 |
| Baseline drift | 0.2 | **67.0** | 96.3 | 239.7 | 4390.5 |
| Baseline drift | 0.5 | **95.9** | 113.3 | 291.9 | 4390.5 |
| Wavenumber shift | 0.5 | 160.1 | **105.2** | 221.6 | 4536.1 |
| Wavenumber shift | 4.0 | 1118.0 | **241.7** | 266.4 | 6629.8 |

SFM handles baseline drift best. Under noise and shift, the untrained control is more stable, so pre-training on clean spectra may have made the model sensitive to these distortions. This explanation has not been tested. Training-time noise and shift augmentation is a natural next experiment.

### Physics simulator (bonus, synthetic data only)
HITRAN lines, Beer-Lambert law, 40 cm⁻¹ instrument line shape, 100 cm path, 50,000 spectra with noise, shift and baseline drift. Gases: H2O, CO2, O3, N2O, CO, CH4, NO, SO2, NO2, NH3.

| Method | F1 | MAE (ppm) | R² |
|---|---|---|---|
| PLSR | 0.822 | 68.3 | 0.990 |
| CLS (true library) | 0.785 | 561.4 | -0.478 |

SFM was not evaluated on these data, so do not compare this table with the ones above.

## Limitations
- Only 10 of 5,322 merged substance keys are modeled.
- Some targets also appear under a second key (for example a CAS number) that was not merged.
- Where one substance is listed twice in a row, the ppm values are summed. This is an assumption.
- PLSR selected the smallest number of components tried (5), so this baseline may not be well tuned.
- Degradation tests are artificial distortions; nothing was validated on a physical instrument.
- Results come from one run with seed 42.

## Requirements
The recorded run used Python 3.12.10 and PyTorch 2.14.1 (CUDA 13.0) on a Quadro T2000. A GPU is required by default, and the spectra need about 4 GB of RAM.

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install numpy scipy pandas h5py torch scikit-learn plotly nbformat nbconvert ipykernel hitran-api
pip install anthropic            # optional: plain-language explanations
```

## How to run
1. Place the dataset next to the notebook:
   ```
   SFM_Spectra_3M_updated.ipynb
   Internship_Spectra_3M/
   ├── data/            # spectra_0000.h5 ... spectra_0099.h5
   ├── components.json
   └── manifest.json
   ```
2. Open the notebook and choose **Run All**, or run:
   ```bash
   jupyter nbconvert --to notebook --execute SFM_Spectra_3M_updated.ipynb --output executed.ipynb --ExecutePreprocessor.timeout=-1
   ```
3. Open `outputs/report.html` in a browser.

Settings are in the configuration cell:
- `QUICK = True` runs a small test on 2 shards with demo (not HITRAN) bands.
- `REQUIRE_GPU = False` allows running on the CPU.
- The full run downloads HITRAN data and needs internet access.
- Set `ANTHROPIC_API_KEY` to enable the optional explanation layer.

## Files
| File | Purpose |
|---|---|
| `SFM_Spectra_3M_updated.ipynb` | Full pipeline (English and Arabic notes) |
| `dataset_loader.py` | Data loading and group split (written by the notebook) |
| `model.py` | Autoencoder and head (written by the notebook) |
| `physics.py` | Spectral simulator (written by the notebook) |
| `outputs/report.html` | Interactive report: accuracy tables, reconstructions, t-SNE, degradation plots |
| `outputs/sfm.pt`, `outputs/head.pt` | Saved weights (not committed) |

## Keeping data out of Git
Use this `.gitignore`:
```
Internship_Spectra_3M/
*.h5
*.npy
*.npz
outputs/*.pt
outputs/bonus_cache/
executed.ipynb
__pycache__/
.ipynb_checkpoints/
.venv/
.env
```
Running the notebook rewrites `.gitignore` and `requirements.txt` with shorter versions, so check both before committing.
