# Spectral Foundation Model on Internship_Spectra_3M

## Run
pip install -r requirements.txt, put dataset_loader.py next to the notebook, set DATA_ROOT, run the notebook from top to bottom.
Set QUICK = False for the full run (GPU recommended).

## Files
- model.py: masked autoencoder and head (written by the notebook)
- outputs/report.html: interactive report

## Model
1D Transformer (4 layers, width 128), 257 channels padded to 272, 17 patches of 16, 4 patches hidden in pre-training.
