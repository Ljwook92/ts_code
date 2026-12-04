"""Run the trusted local Wildfire notebook with a fixed, small event split."""
import argparse
import hashlib
import json
import os
import warnings
from functools import lru_cache
from pathlib import Path

import pandas as pd
import torch

MODES = ("mean", "mean_last", "mean_last_previous")
EVENTS = {
    "train": ["20777487", "20901127", "21889717", "21889992"],
    "val": ["20562846"],
    "test_af": ["camp_fire"],
    "test_ba": ["US_2021_CA4086312235520210630", "US_2021_CA3451712013120211011"],
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", action="store_true", help="Allow a local CPU test")
    parser.add_argument("--epochs", type=int, default=1, choices=range(1, 6))
    args = parser.parse_args()
    if not torch.cuda.is_available() and not args.cpu:
        parser.error("No CUDA device. Run quick.sh inside a GPU allocation.")
    if not torch.cuda.is_available():
        torch.set_num_threads(4)
    else:
        print("GPU", torch.cuda.get_device_name())
    # Avoid differing fused inference paths between torch releases.
    torch.backends.mha.set_fastpath_enabled(False)
    out = Path(os.environ["TS_OUTPUT"]).resolve()
    notebook = Path("Wildfire.ipynb").read_bytes()
    cells = [c for c in json.loads(notebook)["cells"] if c["cell_type"] == "code"]
    ns = {"__name__": "__main__"}

    def execute(cell):
        code = compile("".join(cell["source"]), "Wildfire.ipynb#" + cell["id"], "exec")
        exec(code, ns)

    setup, *body, pretrain, joint, test = cells
    if [c["id"] for c in (setup, pretrain, joint, test)] != [
        "7add87a8", "57379a96", "9bd6e3bb", "47593dba"
    ]:
        raise RuntimeError("Review the notebook training cells before running.")
    execute(setup)
    roles = ns["roles"]
    ids = [e for group in EVENTS.values() for e in group]
    for role, events in EVENTS.items():
        if not roles.loc[events, "role"].eq(role).all():
            raise ValueError(f"Unexpected protocol split for {events}")
    subset = roles.loc[ids]
    subset.to_csv(out / "selected_events.csv")
    warnings.filterwarnings("ignore", message="FigureCanvasAgg is non-interactive.*")
    # Inventory the full release first. All windows and statistics use the subset.
    inventory, *body = body
    if inventory["id"] != "4a55ab7c":
        raise RuntimeError("Review inventory cell before running.")
    execute(inventory)
    ns.update(roles=subset, TRAIN=True, TS=4, BATCH=1, EPOCHS=args.epochs,
              SPREAD_TEMPORAL="mean", display=print)
    print("Quick test only. Selected events per role", subset.role.value_counts().to_dict())
    for cell in body:
        execute(cell)
        ns["plt"].close("all")
    for role in EVENTS:
        observed = {s.event for s in ns["windows"](role, 4, role != "test_af")}
        if observed != set(EVENTS[role]):
            raise ValueError(f"Missing consecutive windows in {role}")
    # The notebook already checked gradients for mean in section 8.4.
    for mode in MODES[1:]:
        ns["smoke_test"](ns["demo"], ns["demo_stats"], 4, ns["DEVICE"], mode)
    # Reuse deterministic daily rasters across epochs and modes (about 1 GiB
    # of host RAM for these eight events). Window construction stays unchanged.
    original_frames = ns["frames"]

    @lru_cache(maxsize=len(ids))
    def cached_frames(event):
        if event not in ids:
            raise ValueError(f"Unexpected event {event}")
        print("Reading", event, subset.at[event, "role"])
        return tuple(original_frames(event))

    ns["frames"] = cached_frames
    execute(pretrain)
    shared = ns["run"]
    config = dict(ns["config"], quick_test=True, events=EVENTS,
                  notebook_sha256=hashlib.sha256(notebook).hexdigest())
    config.pop("spread_temporal")
    (shared / "config.json").write_text(json.dumps(config, indent=2))
    print("Shared ViT and normalization", shared)
    summaries = []
    reference = None
    for mode in MODES:
        print("Spread mode", mode)
        run = out / mode
        run.mkdir()
        cfg = dict(config, spread_temporal=mode, shared_vit=shared.name)
        (run / "config.json").write_text(json.dumps(cfg, indent=2))
        ns.update(run=run, config=cfg, SPREAD_TEMPORAL=mode)
        torch.manual_seed(ns["SEED"])
        execute(joint)
        execute(test)
        rows = pd.read_csv(run / "spread.csv")
        keys = rows[["event", "date"]].assign(actual=rows.tp + rows.fn)
        if reference is None:
            reference = keys
        else:
            pd.testing.assert_frame_equal(reference, keys)
        report = ns["report"]
        for task, expected in {"AF": 1, "BA": 2, "Spread": 2}.items():
            row = report[(report.task == task) & (report.cohort == "all")].iloc[0]
            if row.events != expected or row.tp + row.fn == 0:
                raise ValueError(f"Check {task} test labels and event coverage")
        summaries.append(report[report.task == "Spread"].assign(mode=mode))
        if mode == "mean":
            report[report.task != "Spread"].to_csv(out / "detection.csv", index=False)
        del ns["joint"], ns["model"]
    result = pd.concat(summaries, ignore_index=True)
    result.to_csv(out / "comparison.csv", index=False)
    print("Quick check only. Do not use for model selection.")
    print(result[["mode", "cohort", "events", "windows", "macro_iou", "macro_f1"]].to_string(index=False))
    print("Results:", out)


if __name__ == "__main__":
    main()
