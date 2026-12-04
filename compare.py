"""Render the comparison from aggregate tables only. No imagery or GPU required."""

from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
TASKS = ["Active Fire", "Burned Area", "Fire Progress"]
SOURCES = [
    "TS-SatFire",
    "SpaSE-UNet3D",
    "SMA-UNet",
    "Ours · event macro",
    "Ours · pooled",
]
COLORS = ["#455976", "#8564a9", "#ae592c", "#006965", "#359b97"]


def results():
    paper = pd.read_csv(ROOT / "protocol/literature.csv")
    ours = pd.read_csv(ROOT / "protocol/archived_results.csv")
    rows = []
    for _, r in ours.iterrows():
        tp, fp, fn = r.TP, r.FP, r.FN
        assert np.isclose(tp / (tp + fp + fn), r["Pooled IoU"])
        assert np.isclose(2 * tp / (2 * tp + fp + fn), r["Pooled F1"])
        for method in ["Event macro", "Pooled"]:
            rows.append(
                dict(
                    source="Ours · " + method.lower(),
                    task=r.Task,
                    model=r.Model,
                    IoU=r[method + " IoU"],
                    F1=r[method + " F1"],
                    protocol=f"{r.Events} events, {r.Windows} windows",
                )
            )
    return pd.concat([paper, pd.DataFrame(rows)], ignore_index=True)


def compare():
    data = results().set_index(["task", "source"])
    fig, axes = plt.subplots(2, 3, figsize=(15.6, 8.4))
    fig.subplots_adjust(
        left=0.16, right=0.97, bottom=0.20, top=0.81, wspace=0.25, hspace=0.45
    )
    fig.text(
        0.025,
        0.94,
        "Wildfire detection and next-day spread",
        size=23,
        weight="bold",
        color="#172b42",
    )
    fig.text(
        0.025,
        0.885,
        "Reported test scores by task   /   Studies use different labels, windows and averaging methods.",
        size=13,
        color="#42556b",
    )
    for j, task in enumerate(TASKS):
        for i, metric in enumerate(["IoU", "F1"]):
            ax = axes[i, j]
            ax.set(xlim=(0, 1), ylim=(4.6, -0.6), xticks=[0, 0.25, 0.5, 0.75, 1])
            ax.xaxis.set_major_formatter(PercentFormatter(1, 0))
            ax.set_yticks(range(5), SOURCES if j == 0 else [""] * 5)
            ax.tick_params(length=0, pad=8, labelcolor="#324961", labelsize=11)
            ax.set_axisbelow(True)
            ax.grid(axis="x", color="#e2e8ef")
            ax.spines[:].set_visible(False)
            label = ["Active fire", "Burned area", "Next-day spread"][j]
            ax.set_title(
                f"{label}   /   {metric}",
                loc="left",
                fontsize=14,
                weight="bold",
                pad=10,
                color="#172b42",
            )
            for k, s in enumerate(SOURCES):
                if (task, s) not in data.index:
                    ax.text(
                        0.015,
                        k,
                        "Not reported",
                        va="center",
                        fontsize=10,
                        color="#687786",
                    )
                    continue
                row = data.loc[(task, s)]
                v = row[metric]
                ax.barh(k, v, height=0.60, color=COLORS[k])
                sd = row[metric + "_sd"]
                if pd.notna(sd):
                    ax.errorbar(
                        v, k, xerr=sd, fmt="none", capsize=3, color="#342147", lw=1.3
                    )
                inside = v > 0.82
                ax.text(
                    v - 0.018 if inside else v + 0.016 + (0 if pd.isna(sd) else sd),
                    k,
                    f"{v:.2%}",
                    ha="right" if inside else "left",
                    va="center",
                    weight="bold",
                    fontsize=10.5,
                    color="white" if inside else "#1b3044",
                )
    for y, line in zip(
        [0.107, 0.069, 0.031],
        [
            "TS-SatFire uses SwinUNETR-3D (2 days) for detection and U-Net-3D (6 days) for spread. SpaSE uses 2 days and reports mean ± SD across five runs.",
            "SMA-UNet is a preprint. Our archived models use ViT + Conv (17 fires), ViT (24 fires) and HM_both (24 fires), respectively.",
            "Event macro gives each fire equal weight. Pooled scores combine pixel counts. Neither row measures the new architecture in this notebook.",
        ],
    ):
        fig.text(0.025, y, line, size=10.7, color="#40536a")
    return fig


if __name__ == "__main__":
    fig = compare()
    for ext in ["png", "pdf"]:
        fig.savefig(ROOT / "figures" / f"comparison.{ext}", dpi=210, facecolor="white")
