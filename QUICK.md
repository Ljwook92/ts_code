# Four-day temporal aggregation check

Run `bash quick.sh` on a GPU node. Use `bash quick.sh --epochs 2` for two epochs per stage. No notebook server is required. The notebook itself keeps the author's interactive defaults, with training off. The shell launcher enables training in a separate process and writes to a new directory on every run.

The launcher expects the existing SatFire installation under `/home/$USER/data/SatFire`. Override `SATFIRE_ROOT` to move that root or set individual paths.

| Environment variable | Default relative to the SatFire root |
|---|---|
| SATFIRE_PYTHON | `envs/boundary-gpu-v1/bin/python` |
| TS_SATFIRE_ROOT | `ts-satfire` |
| FIRMS_CSV | `TS-SatFire/experiments/boundary_gpu/assets/firms.csv.gz` |
| TS_OUTPUT | `professor_quick_runs` |

The script inventories the archive and selects eight short series from the existing protocol. It checks their roles before generating windows. The fixed IDs are in `quick.py` and the run records them in `selected_events.csv`. Daily arrays are cached in host memory for the duration of the check. Only training series contribute normalization statistics.

| Task | Train windows | Validation windows | Test windows | Test fires |
|---|---:|---:|---:|---:|
| Active fire | 17 | 5 | 5 | 1 |
| Burned area | 17 | 5 | 11 | 2 |
| Next-day spread | 13 | 4 | 14 | 2 |

The BA test has 12 candidate windows. One has no valid reference pixels, leaving 11 scored windows. The test series were chosen for short duration and label coverage.

All stages use TS = 4 and batch size 1. The default is one epoch of ViT training on four fires and one epoch of joint training per mode. A single validation fire is used throughout. Each mode starts from a copy of the same ViT with the same initialization seed for the shared U-Net layers.

- `mean` averages the deep features over four days.
- `mean_last` concatenates the mean and the last day.
- `mean_last_previous` concatenates the mean, the last day and the previous day as separate inputs.

The extra projections initially pass through the mean. Section 8.2 of [Wildfire.ipynb](Wildfire.ipynb) implements all three modes. The diagram illustrates the mean baseline.

The run prints its output directory. Read `comparison.csv` for event-macro spread IoU and F1 on all windows and growth windows. The runner verifies that each mode uses identical event dates and reference pixel counts. The standalone ViT results are in `detection.csv`. Each mode has its own checkpoint, history and daily predictions summarized as pixel counts. The shared ViT and normalization are in the subdirectory named in each mode's configuration.

This sample checks execution and data alignment. Use the full split for performance claims. Keep the test set out of model selection.
