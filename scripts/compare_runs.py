"""Score several runs on several flows and put every number in one table.

Run from the StreamfuncCNN folder (nothing is trained, no run folder is changed):
    python -m scripts.compare_runs
    python -m scripts.compare_runs --runs outputs/run_..._B outputs/run_..._D --files datasets/high_re_test.h5

Defaults: every outputs/run_*/ that finished training a super-resolution model
(4x and 8x), on each of datasets/{fukami_re,decaying,high_re}_test.h5 that exists.
A run is always fed the pooling factor it was trained with. Runs whose network
collapsed to plain upsampling stay in the table; their error matches "fourier".

checkpoint_final.pt is used, not checkpoint_best.pt: "best" is chosen on velocity
error alone, which for F can pick an epoch from before its physics term is on.

Columns: the metrics of scripts/evaluate.py, plus
    residual        rms(vorticity-equation residual) / rms(true omega_t), using the
                    viscosity of the flow being scored
    residual_truth  the same for the true data (the finite-difference floor)
    error_vs_fourier  velocity error / Fourier upsampling's velocity error on the
                    same flow and factor (below 1: the network helps). Use this
                    to compare across flows and factors, whose difficulty differs.
Results go to outputs/comparison_<time>.csv.
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
from pathlib import Path

import h5py
import torch

from models.SuperResCNN import build_model, fourier_upsample
from scripts.evaluate import BASE_DIR, evaluate, physics_residual

FLOWS = ("fukami_re", "decaying", "high_re")


class FourierBaseline(torch.nn.Module):
    """Fourier upsampling as a model, so it can be given a physics residual."""

    def __init__(self, scale: int) -> None:
        super().__init__()
        self.scale = scale
        self.dummy = torch.nn.Parameter(torch.zeros(1))  # tells the scorer the dtype

    def forward(self, coarse: torch.Tensor) -> torch.Tensor:
        return fourier_upsample(coarse, self.scale)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", type=Path, nargs="*", help="Run folders (default: all finished ones).")
    parser.add_argument("--files", type=Path, nargs="*", help="Test files (default: those that exist).")
    parser.add_argument("--stride", type=int, default=10, help="Score every Nth frame.")
    parser.add_argument("--out", type=Path, default=None, help="CSV path (must not exist).")
    args = parser.parse_args()

    files = args.files or [p for p in (BASE_DIR / "datasets" / f"{n}_test.h5" for n in FLOWS) if p.is_file()]
    runs = args.runs or sorted((BASE_DIR / "outputs").glob("run_*"))
    if not files:
        raise FileNotFoundError("No test files found; pass --files.")
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    models = []
    for run in runs:
        path = run / "checkpoint_final.pt"
        if not path.is_file():
            print(f"Skipping {run}: no checkpoint_final.pt")
            continue
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        training = checkpoint.get("training_config", {})
        if checkpoint["model_config"].get("type") != "superres" or training.get("dataset") == "pdebench":
            print(f"Skipping {run}: not a super-resolution run on the decaying flows")
            continue
        model = build_model(checkpoint["model_config"])
        model.load_state_dict(checkpoint["model_state_dict"])
        models.append((run.name, model.to(device), training, checkpoint["epochs_completed"]))
    if not models:
        raise FileNotFoundError("No finished super-resolution runs found; pass --runs.")

    rows = []

    def add(run, trained_on, seed, epochs, scale, flow, metrics, residual, fourier_error) -> None:
        rows.append({"run": run, "trained_on": trained_on, "seed": seed, "epochs": epochs, "scale": scale,
                     "flow": flow, **metrics, "residual": residual["model"],
                     "residual_truth": residual["truth"],
                     "error_vs_fourier": metrics["rel_l2_velocity"] / fourier_error})
        print(f"{flow:>16} {scale}x {run:<44} velocity {100 * metrics['rel_l2_velocity']:6.2f}%  "
              f"vorticity {100 * metrics['rel_l2_vorticity']:6.2f}%  residual {residual['model']:.3g} "
              f"(truth {residual['truth']:.3g})  vs Fourier {rows[-1]['error_vs_fourier']:.2f}", flush=True)

    for file in files:
        with h5py.File(file, "r") as hdf:
            missing = [name for name in ("dx", "dy", "dt", "nu") if name not in hdf.attrs]
            if missing or hdf.attrs.get("boundary") != "periodic":
                raise ValueError(f"{file} was not written by generate_decaying_turbulence.py.")
            dx, dy, dt, nu = (float(hdf.attrs[name]) for name in ("dx", "dy", "dt", "nu"))
            n_times = hdf["velocity"].shape[1]
        frames = list(range(0, n_times, args.stride))
        centers = [min(max(f, 1), n_times - 2) for f in frames]
        flow = file.stem.removesuffix("_test")
        fourier_errors: dict[int, float] = {}
        for name, model, training, epochs in models:
            scale = int(training["input_downsample_factor"])
            common = dict(series=None, input_factor=scale, target_factor=1,
                          swap_velocity_channels=False, dx=dx, dy=dy, device=device)
            result = evaluate(model, file, frame_indices=frames, periodic=True, **common)
            if scale not in fourier_errors:
                fourier_errors[scale] = result["fourier"]["rel_l2_velocity"]
                floor = physics_residual(FourierBaseline(scale), file, center_frames=centers, dt=dt, nu=nu,
                                         **{**common, "device": "cpu"})
                add("fourier upsampling", "", "", "", scale, flow, result["fourier"], floor, fourier_errors[scale])
            residual = physics_residual(model, file, center_frames=centers, dt=dt, nu=nu, **common)
            add(name, training.get("dataset", ""), training.get("seed", ""), epochs, scale, flow,
                result["model"], residual, fourier_errors[scale])

    out = args.out or BASE_DIR / "outputs" / f"comparison_{datetime.now():%Y%m%d_%H%M%S}.csv"
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("x", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
