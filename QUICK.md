# TS4 temporal aggregation with full training and a reduced test

Run `bash quick.sh --epochs 20` on a GPU node. The default is 20 epochs per stage. Run `bash quick.sh --check-only` to verify window counts and gradients without training. No notebook server is required. The notebook itself keeps the author's interactive defaults, with training off. The shell launcher enables training in a separate process and writes to a new directory on every run.

The launcher expects the existing SatFire installation under `/home/$USER/data/SatFire`. Override `SATFIRE_ROOT` to move that root or set individual paths.

| Environment variable | Default relative to the SatFire root |
|---|---|
| SATFIRE_PYTHON | `envs/boundary-gpu-v1/bin/python` |
| TS_SATFIRE_ROOT | `ts-satfire` |
| FIRMS_CSV | `TS-SatFire/experiments/boundary_gpu/assets/firms.csv.gz` |
| TS_OUTPUT | `professor_quick_runs` |

All 104 training and 13 validation series from `protocol/events.csv` are retained. Only the test split is reduced. The fixed test IDs are in `quick.py`, and `selected_events.csv` records the full run selection. Normalization uses all training series. Previously trained small-sample checkpoints are never loaded.

| Task | Train windows | Validation windows | Scored test windows | Test fires |
|---|---:|---:|---:|---:|
| Active fire | 1,511 | 239 | 5 | 1 |
| Burned area | 1,511 | 239 | 11 | 2 |
| Next-day spread | 1,408 | 226 | 14 | 2 |

Detection requires four consecutive days. Spread also requires the following day as a target. The three-day series 24463187 contributes only to normalization. The four-day series 20777452 also contributes to detection. This leaves 103 training series for detection and 102 for spread. All 13 validation series contribute to both stages.

The BA test has 12 candidate windows. One lacks valid reference pixels, leaving 11 scored windows. Both spread test fires have growth days. Their 14 windows include 11 growth days.

All stages use TS = 4 and batch size 1. The ViT trains once for 20 epochs. Each of the three modes then trains jointly for 20 epochs from a copy of the same validation-selected ViT. The shared U-Net layers use the same initialization seed. Each stage keeps the checkpoint with the highest validation macro IoU.

Daily inputs are cached on disk at full precision when at least 32 GiB is available. The temporary directory uses `SATFIRE_CACHE_DIR`, then `SLURM_TMPDIR`, then the run directory. It is cleaned up on normal exit. With insufficient space, the loader streams rasters directly. Only the rolling window needs to stay in memory.

- `mean` averages the deep features over four days.
- `mean_last` concatenates the mean and the last day.
- `mean_last_previous` concatenates the mean, the last day and the previous day as separate inputs.

The extra projections initially pass through the mean. Section 8.2 of [Wildfire.ipynb](Wildfire.ipynb) implements all three modes. The diagram illustrates the mean baseline.

The run prints its output directory. Read `comparison.csv` for event-macro spread IoU and F1 on all windows and growth windows. The runner verifies that each mode uses identical event dates and reference pixel counts. The standalone ViT results are in `detection.csv`. Each mode has its own checkpoint, history and daily predictions summarized as pixel counts. The shared ViT and normalization are in the subdirectory named in each mode's configuration.

This reduced test is exploratory. Use the full test split for performance claims. Keep the test set out of model selection.
