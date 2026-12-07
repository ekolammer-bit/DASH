# DASH

This directory contains the standalone training pipeline for DASH. The
pretraining neighborhood-bias prompt and the downstream TaskAdapter are always
enabled. Historical prompt variants, tuning scripts, and visualization code are
not included.

## Data

Datasets are stored under `data/`. PyTorch Geometric reuses an existing
processed dataset and downloads it automatically when the requested dataset is
not available.

## Training

Run one dataset at a time:

```bash
python train.py --dataset chameleon
```

The default configuration is `configs/dash.yaml`. Checkpoints and results are
written to `checkpoints/<dataset>/` and `results/<dataset>/`. The training
script uses the default CUDA device when available and falls back to CPU
otherwise.
