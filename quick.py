"""Train on the complete protocol split and restrict only the held-out tests."""
import argparse
import hashlib
import json
import os
import shutil
import warnings
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
import torch

MODES = ("mean", "mean_last", "mean_last_previous")
TEST_EVENTS = {
    "test_af": ["camp_fire"],
    "test_ba": ["US_2021_CA4086312235520210630", "US_2021_CA3451712013120211011"],
}


def cached_reader(frames, root, dates_by_event):
    """Keep full-precision daily arrays on scratch disk, with a rolling RAM buffer."""
    ready = set()
    enabled = True

    def read(event):
        nonlocal enabled
        if event not in ready:
            if enabled:
                print("Preparing daily inputs", event, flush=True)
            for index, frame in enumerate(frames(event)):
                if enabled:
                    try:
                        np.savez(root / f"{event}-{index}.npz", **frame)
                    except OSError as error:
                        print("Cache unavailable, streaming remaining inputs", error)
                        enabled = False
                yield frame
            if enabled:
                ready.add(event)
            return
        for index in range(len(dates_by_event[event])):
            with np.load(root / f"{event}-{index}.npz", allow_pickle=False) as archive:
                yield dict(archive)

    return read


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cpu", action="store_true", help="Allow a local CPU test")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--check-only", action="store_true",
                        help="Check real windows, input files and gradients without training")
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error("--epochs must be positive")
    if not torch.cuda.is_available() and not (args.cpu or args.check_only):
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
    events_by_role = {
        role: roles.index[roles.role == role].tolist() for role in ("train", "val")
    }
    if [len(events_by_role[r]) for r in ("train", "val")] != [104, 13]:
        raise ValueError("Expected all 104 train and 13 validation series")
    events_by_role.update(TEST_EVENTS)
    ids = [e for group in events_by_role.values() for e in group]
    for role, events in events_by_role.items():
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
    print("Full training and validation, reduced test", subset.role.value_counts().to_dict())
    print(f"TS=4, batch=1, epochs per stage={args.epochs}", flush=True)
    for cell in body:
        execute(cell)
        ns["plt"].close("all")
    missing = set(ids) - set(ns["dates"])
    if missing:
        raise ValueError(f"Missing series: {sorted(missing)}")
    points = ns["points"]
    if points is None:
        raise ValueError("Set FIRMS_CSV")
    if "event" in points:
        missing = set(subset.index[subset.role != "test_af"]) - set(points.event)
        if missing:
            raise ValueError(f"Missing FIRMS coverage: {sorted(missing)}")
    # A TS4 spread window needs four inputs plus a next-day label.
    # Some short training series contribute only to normalization or detection.
    expected = [
        ("train", False, 103, 1511), ("val", False, 13, 239),
        ("train", True, 102, 1408), ("val", True, 13, 226),
        ("test_af", False, 1, 5), ("test_ba", False, 2, 12),
        ("test_ba", True, 2, 14),
    ]
    for role, spread, n_events, n_windows in expected:
        samples = list(ns["windows"](role, 4, spread))
        used = {sample.event for sample in samples}
        task = "spread" if spread else "detection"
        print(role, task, len(used), "series,", len(samples), "candidate windows")
        if (len(used), len(samples)) != (n_events, n_windows):
            raise ValueError(f"Check {role} {task} dates against the TS4 protocol")
    # The notebook already checked gradients for mean in section 8.4.
    for mode in MODES[1:]:
        ns["smoke_test"](ns["demo"], ns["demo_stats"], 4, ns["DEVICE"], mode)
    if args.check_only:
        print("Checks passed. No training requested.")
        return

    scratch = Path(os.environ.get("SATFIRE_CACHE_DIR") or os.environ.get("SLURM_TMPDIR") or out)
    scratch.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix="ts4-frames-", dir=scratch) as tmp:
        if shutil.disk_usage(tmp).free >= 32 * 1024**3:
            print("Temporary daily cache", tmp)
            ns["frames"] = cached_reader(ns["frames"], Path(tmp), ns["dates"])
        else:
            print("Less than 32 GiB free. Streaming daily inputs directly from GeoTIFFs.")
        train(ns, execute, pretrain, joint, test, events_by_role, notebook, out)


def train(ns, execute, pretrain, joint, test, events_by_role, notebook, out):
    execute(pretrain)
    shared = ns["run"]
    config = dict(ns["config"], full_training=True, reduced_test=True, events=events_by_role,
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
    print("Reduced test only. Use validation for model selection.")
    print(result[["mode", "cohort", "events", "windows", "macro_iou", "macro_f1"]].to_string(index=False))
    print("Results:", out)


if __name__ == "__main__":
    main()
