# Wildfire mapping and next-day spread

## Dataset

[TS-SatFire on Kaggle](https://www.kaggle.com/datasets/z789456sx/ts-satfire)

## What gets counted

The inspected release has 179 event folders with FirePred, including 178 with daytime imagery and 3,556 daytime scenes. Event 24332700 has no daytime series. A series ID can represent one part of a larger incident. The histogram measures the inclusive date span of each available series. The notebook exports a complete per-event CSV with dates, observations and gaps.

The project keeps 104 training and 13 validation series, excludes 20 overlapping series, and uses separate tests for 17 AF and 24 BA/spread series. Each window uses consecutive calendar days and has one target date. TS is the number of input days. AF means active fire and BA means burned area.

| TS | Detection train / val | AF test | BA test | Spread train / val | Spread test |
|---:|---:|---:|---:|---:|---:|
| 2 | 1,719 / 265 | 85 | 699 | 1,615 / 252 | 792 |
| 4 | 1,511 / 239 | 85 | 699 | 1,408 / 226 | 730 |
| 6 | 1,306 / 213 | 85 | 699 | 1,208 / 200 | 668 |

The 35-panel gallery contains 27 raw predictors, seven derived predictors and one reference overlay. B1–B3 appear separately. AF/BA test windows use shared end dates across TS. A spread window ends one day before its target. The last-day boundary record must be available when the forecast is issued.

## Metrics

For next-day spread, a positive pixel is a location where the reference records fire for the first time on the target day. We score only eligible pixels. The same formulas apply to active fire and burned area using their respective reference masks.

| Pixel count | Meaning |
|---|---|
| True positive (TP) | The prediction and the reference both mark the pixel as positive. |
| False positive (FP) | Only the prediction marks the pixel as positive. |
| False negative (FN) | Only the reference marks the pixel as positive. |

| Metric | Formula | Interpretation |
|---|---|---|
| Intersection over Union (IoU) | TP / (TP + FP + FN) | The share of the combined area where the prediction and reference overlap. Each pixel in the union is counted once. |
| Dice / F1 | 2TP / (2TP + FP + FN) | The harmonic mean of precision and recall. Binary Dice and F1 give the same score for the same mask pair. |
| Precision | TP / (TP + FP) | Of the pixels predicted as positive, how many were correct? |
| Recall | TP / (TP + FN) | Of the positive reference pixels, how many did the model detect? |

Correctly predicted background pixels (true negatives) do not enter these formulas. Precision and recall are undefined when their respective denominators are zero.

## Aggregation methods

**Event macro — each fire counts equally.** Compute IoU and F1 for each evaluated day. Average each metric within a fire, then average those fire-level scores across fires. A fire with five evaluated days has the same weight as one with fifty.

**Pooled — combine pixel counts before scoring.** Sum TP, FP and FN across all fires and days, then apply each formula once. For pooled IoU, a fire with a larger combined predicted and reference area has more influence.

### Days with no new spread

**On a day with no recorded spread, IoU and F1 are 100% only if the model also predicts no spread.** This is the scoring convention in [Section 9.1 of the notebook](Wildfire.ipynb). We skip windows with no eligible pixels.

| New spread in the reference | Predicted spread | IoU | F1 |
|---|---|---:|---:|
| None | None | 100% | 100% |
| None | Some | 0% | 0% |
| Some | None | 0% | 0% |
| Some | Some | Depends on overlap | Depends on overlap |

### Example from the four-day spread model

The archived **HM_both (TS = 4)** test run covered **24 fires and 730 forecast windows**. Each window represents one fire on one target date. Different fires can share a calendar date.

- **551 windows (75.5%)** had at least one newly recorded fire pixel.
- **179 windows (24.5%)** had no newly recorded fire pixels. The model correctly predicted no spread in **159** of them and predicted spread in the other **20**.

The 159 correct no-spread forecasts each scored 100% in their fire's daily average. They contributed zero TP, FP and FN, so they had no effect on pooled IoU or F1. The 20 false alarms scored 0% individually and added false positives to the pooled counts.

This helps explain why **event-macro IoU was 39.95%** and **pooled IoU was 25.26%** for the same predictions. The two methods also give different weights to fires and days with different amounts of spread. The pooled IoU was 19,683 / (19,683 + 31,736 + 26,488). These figures describe the archived run. The notebook reports event-macro scores and saves the counts needed to calculate pooled scores.

## References

1. Dosovitskiy, A., et al. (2021). [An Image is Worth 16x16 Words: Transformers for Image Recognition at Scale](https://openreview.net/forum?id=YicbFdNTTy). *ICLR*.
2. Çiçek, Ö., Abdulkadir, A., Lienkamp, S. S., Brox, T., & Ronneberger, O. (2016). [3D U-Net: Learning Dense Volumetric Segmentation from Sparse Annotation](https://arxiv.org/abs/1606.06650). *MICCAI*.
3. Zhao, Y., Gerard, S., & Ban, Y. (2025). [TS-SatFire: A Multi-Task Satellite Image Time-Series Dataset for Wildfire Detection and Prediction](https://doi.org/10.1038/s41597-025-06271-3). *Scientific Data*, 12, 1817.
4. Mavros, N., & Katsaros, D. (2026). [SpaSE-UNet3D: Sensor-Driven Wildfire Detection and Progression Prediction from VIIRS Multispectral Imagery](https://doi.org/10.3390/s26165116). *Sensors*, 26(16), 5116.
5. Zeng, Y., & Wu, J. (2026). [Spectral-Morphological Attention U-Net: An Efficient Network for Active Wildfire Detection](https://arxiv.org/abs/2607.16472). *arXiv preprint*, 2607.16472.
