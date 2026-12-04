# Wildfire mapping and next-day spread

Open [Wildfire.ipynb](Wildfire.ipynb) for an executed, English-language walkthrough. It starts with the architecture diagram, inspects real TS-SatFire observations, constructs predictors, and trains a spatiotemporal ViT and a boundary-gated spread U-Net. The saved outputs show a small input and gradient check. Full training is opt-in.

[Study comparison (PDF)](figures/comparison.pdf) · [Observation duration](figures/duration.png) · [Window counts](protocol/window_counts.csv) · [Architecture](figures/architecture.png)

![Reported IoU and F1 for three wildfire tasks](figures/comparison.png)

## Run locally

Use Python 3.11. On a CUDA machine, install the appropriate [PyTorch wheel](https://pytorch.org/get-started/locally/) for the machine before installing the remaining requirements. A CPU is enough for the default demonstration.

```bash
git clone https://github.com/Ljwook92/ts_code.git
cd ts_code
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
export TS_SATFIRE_ROOT="/absolute/path/to/ts-satfire"
export FIRMS_CSV="/absolute/path/to/viirs_snpp.csv.gz"
jupyter lab Wildfire.ipynb
```

Select the environment's Python kernel. Run the cells from the top. To rebuild only the study chart, install pandas, NumPy and matplotlib, then run `python compare.py`. The chart needs no satellite files or GPU.

## External data

1. Download and extract the [TS-SatFire GeoTIFF release](https://www.kaggle.com/datasets/z789456sx/ts-satfire) linked by the [dataset authors](https://github.com/zhaoyutim/TS-SatFire). Use the raw event directories, not preprocessed model tensors. Set TS_SATFIRE_ROOT to their parent. Keep the dataset outside the checkout.
2. For D6 and D7, obtain [NASA FIRMS VIIRS S-NPP archive](https://firms.modaps.eosdis.nasa.gov/download/) detections covering the study regions and dates, including the preceding UTC day and a 50 km spatial buffer. Combine non-overlapping exports into one CSV or gzipped CSV with acq_date (YYYY-MM-DD), longitude and latitude in decimal degrees. The optional event column restricts points to a specific folder ID. Without it, the file is treated as a common point catalog. Avoid duplicate detections across overlapping exports. An empty covered date is interpreted as zero detections. Confirm coverage before fitting. Archive versions and spatial filtering can change these features.
3. Without FIRMS_CSV, omit that export command. The example marks D6 and D7 missing, uses zero standardized placeholders for the wiring check, and blocks full training. With no external data at all, the saved notebook, figures and comparison script remain usable.

Expected layout for one example date

```text
ts-satfire/
  21748801/
    VIIRS_Day/2018-05-31_VIIRS_Day.tif
    VIIRS_Night/2018-05-31_VIIRS_Night.tif
    FirePred/2018-05-31_FirePred.tif
```

The repository contains protocol metadata, figure previews and aggregate results. It excludes raw imagery, FIRMS rows, raster arrays and model weights. The data providers' terms apply to their respective products.

## What gets counted

The inspected release has 179 event folders with FirePred, including 178 with daytime imagery and 3,556 daytime scenes. Event 24332700 has no daytime series. A series ID can represent one part of a larger incident. The histogram measures the inclusive date span of each available series. The notebook exports a complete per-event CSV with dates, observations and gaps.

The project keeps 104 training and 13 validation series, excludes 20 overlapping series, and uses separate tests for 17 AF and 24 BA/spread series. Reconstruction uses contiguous calendar days and a single output date for each window. These are the counts produced by this walkthrough, not a claim about the number of training iterations in every earlier experiment.

| TS | Detection train / val | AF test | BA test | Spread train / val | Spread test |
|---:|---:|---:|---:|---:|---:|
| 2 | 1,719 / 265 | 85 | 699 | 1,615 / 252 | 792 |
| 4 | 1,511 / 239 | 85 | 699 | 1,408 / 226 | 730 |
| 6 | 1,306 / 213 | 85 | 699 | 1,208 / 200 | 668 |

The 35-panel gallery contains 27 raw predictors, seven derived predictors and one reference overlay. B1–B3 appear separately. AF/BA test windows use shared end dates across TS. A spread window ends one day before its target. The last-day boundary record must be available when the forecast is issued.

## Fit a new experiment

Set TS to 2, 4 or 6 and TRAIN to True in Section 1. Restart the kernel and run all cells for each length. The notebook fits training-only normalization, trains the two ViT heads, selects a validation checkpoint, and jointly fine-tunes a copy with the U-Net. Default settings are 20 epochs per stage and batch size one. The reference implementation streams GeoTIFFs each epoch and prioritizes readability over training speed. For a new run set TS_OUTPUT to an external directory, or use the ignored runs directory. Each run saves its own normalization, configuration, checkpoint files, epoch histories, per-window test counts and summary.

## Interpret the comparison

[Archived results](protocol/archived_results.csv) summarize three previous task-specific models. They are separate from the illustrated 13-channel ViT and 24-channel U-Net implemented here. For HM_both, the same 730 spread windows yield 39.95% event-macro IoU and 25.26% pooled IoU. The first averages windows within each event and weights events equally. The second pools confusion counts over all pixels. The archived file supports an independent pooled-score check. Rebuilding event means requires the original window records.

The [literature table](protocol/literature.csv) identifies the model, source table, sequence length where applicable and URL for each bar. Reported protocols differ. Missing results are left blank. The published rows are contextual references, not a common re-evaluation.

- [TS-SatFire, Scientific Data](https://doi.org/10.1038/s41597-025-06271-3), Tables 3 and 5. Highest IoU by task across the two tables.
- [SpaSE-UNet3D, Sensors](https://www.mdpi.com/1424-8220/26/16/5116), Tables 5 and 6. Two-day results, five runs, 15 annotated AF fires and 24 spread fires.
- [SMA-UNet, arXiv preprint](https://arxiv.org/abs/2607.16472), Table 1. TS-SatFire AF only.

The [event file](protocol/events.csv) fixes the project split, overlap groups and reference selectors. Selector 2 identifies the AF-only test. Selectors 0 and 1 control the perimeter/AF rules in Section 5. Thresholds in protocol/af_thresholds.json and checksums in protocol/official_af_hashes.csv support the [upstream AF reference procedure](https://github.com/zhaoyutim/TS-SatFire/blob/da7573219967edfe17e317310b66fd8a913f4a2e/satimg_dataset_processor/satimg_dataset_processor.py). They contain no pixel masks.
