"""Train one run of the super-resolution comparison (runs B, C, D, F), 4x or 8x.

Run from the StreamfuncCNN folder:
    python -m scripts.train --experiment D          # psi output, velocity loss only
    python -m scripts.train --experiment F          # psi output + vorticity residual
    python -m scripts.train --experiment B          # u, v output, velocity loss only
    python -m scripts.train --experiment D --scale 8                      # 16x16 -> 128x128
    python -m scripts.train --experiment D --scale 8 --dataset high_re    # train on another flow
    python -m scripts.train --inspect               # list the HDF5 datasets
Then score a run against bicubic on the held-out file:
    python -m scripts.evaluate --checkpoint outputs/run_..._F/checkpoint_best.pt

Experiments (same network body, data, schedule and budget; only these differ):
    B  network outputs u, v      loss: velocity MSE                 plain data-driven SR
    C  network outputs u, v      loss: velocity MSE + divergence    soft mass conservation
    D  network outputs psi       loss: velocity MSE                 hard mass conservation
    F  network outputs psi       loss: velocity MSE + residual      hard mass + vorticity equation
Run A (bicubic interpolation) needs no training: python -m scripts.evaluate --baseline-only

Data (--dataset, default "decaying"): unforced periodic 2D turbulence from
scripts/generate_decaying_turbulence.py, stored at 128x128. The target is that
128x128 field; the input is it average-pooled 4x to 32x32, so the network learns
4x super-resolution 32 -> 128. --scale 8 pools 8x to 16x16 instead (16 -> 128);
the network gets one more PixelShuffle stage, everything else is unchanged.
"fukami_re" and "high_re" are the same kind of data at other viscosities.
dx, dy, dt and nu come from the file. The
"pdebench" preset keeps the earlier forced data (512 pooled to 128, channels
swapped, first 50 frames skipped).

Loss: every term is divided by the RMS of the true quantity, measured per series
(u, v, velocity gradients, omega_t), so lambda = 1 means "equal weight". For F
the momentum weight is 0 for physics_warmup_epochs, then ramps linearly to its
final value over physics_ramp_epochs. The decaying data satisfies the unforced
vorticity equation to rms(R)/rms(omega_t) ~ 0.05 with these finite differences;
the PDEBench data does not (R^2 ~ 0.2), so F is only meaningful on the former.

Training: Adam with a cosine learning-rate decay, gradient-norm clipping, and a
validation pass after every epoch on validation_file. Two checkpoints are saved
per run: checkpoint_best.pt (lowest validation velocity error) and
checkpoint_final.pt. history.csv records the per-epoch numbers.

To reload a saved model:
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    model = build_model(checkpoint["model_config"])
    model.load_state_dict(checkpoint["model_state_dict"])
"""

from __future__ import annotations

import argparse
import copy
import csv
import math
from datetime import datetime
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import torch

from models.SuperResCNN import build_model, count_parameters
from scripts.evaluate import evaluate, physics_residual
from training.Series_loader import inspect_hdf5, pooled_spatial_shape, train_hdf5_series


BASE_DIR = Path(__file__).resolve().parent.parent

# Dataset presets; pick one with CONFIG["dataset"] or --dataset.
DATASETS: dict[str, dict[str, Any]] = {
    # Unforced, periodic decaying turbulence from scripts/generate_decaying_turbulence.py.
    # The file is already 128x128 (the target); the input is pooled 4x to 32x32.
    # dx, dy, dt and nu are read from the file's attributes.
    "decaying": {
        "file_path": str(BASE_DIR / "datasets" / "decaying_train.h5"),
        "validation_file": str(BASE_DIR / "datasets" / "decaying_val.h5"),
        "test_file": str(BASE_DIR / "datasets" / "decaying_test.h5"),  # scored by evaluate.py only
        "time_key": "t",                  # lets the loader check dt against the file
        "target_downsample_factor": 1,
        "input_downsample_factor": 4,
        "swap_velocity_channels": False,  # written as [y, x] with (u, v)
        "time_start": 0,                  # spin-up already discarded
        "padding_mode": "circular",       # periodic domain
        "baseline": "fourier",            # smooth periodic upsampling for the global skip
    },
    # "fukami_re" and "high_re" (same settings, other files) are added below.
    # PDEBench ns_incom_inhom (FORCED, walls). 512x512 pooled 4x to a 128x128
    # target, input 32x32. The file stores [x, y] arrays, so channel 0 is read
    # as v; frames 0-49 are a start-up transient.
    "pdebench": {
        "file_path": str(BASE_DIR / "datasets" / "ns_incom_inhom_2d_512-0.h5"),
        "validation_file": str(BASE_DIR / "datasets" / "ns_incom_inhom_2d_512-1.h5"),
        "test_file": str(BASE_DIR / "datasets" / "ns_incom_inhom_2d_512-1.h5"),  # no separate split
        "time_key": None,
        "target_downsample_factor": 4,
        "input_downsample_factor": 4,
        "swap_velocity_channels": True,
        "time_start": 50,
        "padding_mode": "replicate",
        "baseline": "bicubic",
        "dx": 1 / 512, "dy": 1 / 512, "dt": 0.005, "nu": 0.01,
    },
}

# The same flow at other viscosities (generate_decaying_turbulence.py --nu ...).
# Initial Reynolds number Re0 = u* l* / nu with u*^2 = <|u|^2> and
# l*^2 = 2 <|u|^2> / <omega^2> (Taira, Nair & Brunton 2016); Fukami et al. (2019)
# trained at Re0 = 74.6 and tested at 87.7.
#     fukami_re  nu = 6.4e-4  Re0 ~ 75
#     decaying   nu = 3e-4    Re0 ~ 160
#     high_re    nu = 1e-4    Re0 ~ 475   (needs --solve-n 512)
for _name in ("fukami_re", "high_re"):
    DATASETS[_name] = {
        **DATASETS["decaying"],
        "file_path": str(BASE_DIR / "datasets" / f"{_name}_train.h5"),
        "validation_file": str(BASE_DIR / "datasets" / f"{_name}_val.h5"),
        "test_file": str(BASE_DIR / "datasets" / f"{_name}_test.h5"),
    }

# Edit these settings for your experiment. Dataset-specific values come from
# DATASETS above (and, when present, from the HDF5 file's dx/dy/dt/nu attributes).
CONFIG: dict[str, Any] = {
    "dataset": "decaying",
    "velocity_key": "velocity",
    "series_indices": None,  # Training series in file_path; None = all.
    "validation_series": [0],
    "validation_stride": 50,  # every 50th frame: quick; use scripts/evaluate for the full score
    # Optional HDF5 key of a steady body force; its curl enters the residual.
    # The decaying data is unforced; PDEBench's "force" barely helped there.
    "force_key": None,

    "experiment": "F",   # B, C, D or F; overridden by --experiment
    "epochs": 30,
    "batch_size": 1,             # triplets per update (1 triplet = 3 frames)
    "learning_rate": 2e-4,       # start of the cosine decay; at 1e-3 runs B, D and F
                                 # all collapsed to plain Fourier upsampling
    "min_learning_rate": 1e-5,   # end of the cosine decay
    "max_grad_norm": 0.005,      # same for every experiment; typical norms are 0.003-0.012,
                                 # and the physics switch-on spikes them to 6-20
    "physics_warmup_epochs": 5,  # F only: momentum weight 0 for these epochs
    "physics_ramp_epochs": 5,    # then linear ramp to the experiment's weight
    "lambda_momentum": None,     # F's final weight; None = the value in EXPERIMENTS

    # The network learns a correction to the dataset's baseline upsampling (psi
    # models: to the streamfunction of it). padding_mode and baseline come from
    # the dataset preset.
    "model": {"channels": 64, "num_blocks": 8},

    "shuffle_series": True,
    "shuffle_triplets": True,
    "seed": 42,
    "device": "auto",
    "output_dir": str(BASE_DIR / "outputs"),
}

EXPERIMENTS: dict[str, dict[str, Any]] = {
    "B": {"output": "velocity", "lambda_u": 1.0, "lambda_v": 1.0, "lambda_div": 0.0, "lambda_momentum": 0.0},
    "C": {"output": "velocity", "lambda_u": 1.0, "lambda_v": 1.0, "lambda_div": 1.0, "lambda_momentum": 0.0},
    "D": {"output": "psi", "lambda_u": 1.0, "lambda_v": 1.0, "lambda_momentum": 0.0},
    # F's weight. 6-epoch tests on the sharper decaying data (32 ch, 4 blocks,
    # clip 0.005): D 1.40% velocity error, validation residual 0.69;
    # F 0.003 1.51%, residual 0.27; F 0.01 1.70%, residual 0.22 (truth 0.15).
    # With the old clip of 1.0, 0.01 and above stalled at the physics switch-on.
    # Sweep (0.001, 0.003, 0.01) with --lambda-momentum to see the trade-off.
    "F": {"output": "psi", "lambda_u": 1.0, "lambda_v": 1.0, "lambda_momentum": 0.003},
}


def momentum_weight(epoch: int, final: float, warmup: int, ramp: int) -> float:
    """0 during warm-up, then a linear ramp to `final` (epoch counts from 0)."""
    if final == 0 or epoch < warmup:
        return 0.0
    if ramp <= 0:
        return final
    return final * min(1.0, (epoch - warmup + 1) / ramp)


def cosine_learning_rate(epoch: int, epochs: int, start: float, end: float) -> float:
    return end + 0.5 * (start - end) * (1 + math.cos(math.pi * epoch / max(epochs, 1)))


def measure_shapes_and_scale(config: dict[str, Any]) -> tuple[tuple, tuple, float]:
    """Return (input_shape, target_shape) per frame [C,H,W] and the RMS velocity
    of the training data (from a few frames of the first training series)."""
    with h5py.File(config["file_path"], "r") as hdf:
        if config["velocity_key"] not in hdf:
            raise KeyError(f"Dataset {config['velocity_key']!r} not found. Run with --inspect.")
        data = hdf[config["velocity_key"]]
        if data.ndim != 5 or data.shape[-1] != 2:
            raise ValueError("velocity must have shape [series, time, H, W, 2].")
        _, n_times, height, width, _ = data.shape
        series = (config["series_indices"] or [0])[0]
        frames = list(range(config["time_start"], n_times, max((n_times - config["time_start"]) // 10, 1)))
        sample = data.astype("float32")[series, frames]
    rms = float(np.sqrt(np.mean(np.square(sample, dtype=np.float64))))
    t_h, t_w = pooled_spatial_shape(height, width, config["target_downsample_factor"])
    i_h, i_w = pooled_spatial_shape(t_h, t_w, config["input_downsample_factor"])
    return (2, i_h, i_w), (2, t_h, t_w), rms


def apply_dataset(config: dict[str, Any]) -> dict[str, Any]:
    """Merge the dataset preset into config (explicit config keys win), then
    take dx/dy/dt/nu from the training file's attributes when it has them."""
    preset = dict(DATASETS[config["dataset"]])
    config["model"] = {"padding_mode": preset.pop("padding_mode"),
                       "baseline": preset.pop("baseline"), **config["model"]}
    config = {**preset, **config}
    path = Path(config["file_path"]).expanduser()
    if config["dataset"] != "pdebench":
        for name in ("file_path", "validation_file", "test_file"):
            other = Path(config[name]).expanduser()
            if other.is_file():
                with h5py.File(other, "r") as hdf:
                    if "solve_n" not in hdf.attrs:
                        raise ValueError(f"{other} was made by the first generator version (smooth "
                                         "128^2 data). Delete it and regenerate with the current defaults.")
    if path.is_file():
        with h5py.File(path, "r") as hdf:
            for name in ("dx", "dy", "dt", "nu"):
                if name in hdf.attrs:
                    config[name] = float(hdf.attrs[name])
    missing = [name for name in ("dx", "dy", "dt", "nu") if config.get(name) is None]
    if missing and path.is_file():
        raise ValueError(f"Set {', '.join(missing)} in the dataset preset; the file has no such attributes.")
    return config


def main(config: dict[str, Any], *, inspect_only: bool = False) -> list[dict[str, float]] | None:
    config = apply_dataset(copy.deepcopy(config))
    data_path = Path(config["file_path"]).expanduser().resolve()
    if not data_path.is_file():
        raise FileNotFoundError(f"HDF5 file not found: {data_path}\nSet CONFIG['file_path'] or pass --file.")
    config["file_path"] = str(data_path)
    if inspect_only:
        inspect_hdf5(data_path)
        return None

    experiment = config["experiment"]
    if experiment not in EXPERIMENTS:
        raise ValueError(f"experiment must be one of {sorted(EXPERIMENTS)}.")
    setup = dict(EXPERIMENTS[experiment])
    output = setup.pop("output")
    final_momentum = setup.pop("lambda_momentum")
    if experiment == "F" and config.get("lambda_momentum") is not None:
        final_momentum = float(config["lambda_momentum"])
    config["lambda_momentum"] = final_momentum  # saved in training_config with the checkpoint

    # 1. Shapes, grid spacings and the velocity scale of the training data.
    input_shape, target_shape, velocity_rms = measure_shapes_and_scale(config)
    target_factor = config["target_downsample_factor"]
    input_factor = config["input_downsample_factor"]
    loss_dx, loss_dy = config["dx"] * target_factor, config["dy"] * target_factor
    domain_length = target_shape[2] * loss_dx
    # psi ~ U * L / (2 pi) for a flow with velocity U varying over length L.
    output_scale = velocity_rms * domain_length / (2 * math.pi) if output == "psi" else velocity_rms
    model_config = {
        "type": "superres",
        "in_channels": 2,
        "out_channels": 1 if output == "psi" else 2,
        "scale": input_factor,
        "input_scale": velocity_rms,
        "output_scale": output_scale,
        "grid_spacing": loss_dx,
        **config["model"],
    }

    # 2. One model and one optimizer for the whole run.
    torch.manual_seed(config["seed"])
    device_name = config["device"]
    if device_name == "auto":
        device_name = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_name)
    model = build_model(model_config).to(device=device, dtype=torch.float32)
    optimizer = torch.optim.Adam(model.parameters(), lr=config["learning_rate"])

    output_root = Path(config["output_dir"]).expanduser().resolve()
    tag = f"{experiment}_lam{final_momentum:g}" if experiment == "F" else experiment
    if input_factor != 4:
        tag += f"_x{input_factor}"
    if config["dataset"] != "decaying":
        tag += f"_{config['dataset']}"
    run_dir = output_root / datetime.now().strftime(f"run_%Y%m%d_%H%M%S_{tag}")
    run_dir.mkdir(parents=True, exist_ok=False)
    config["output_dir"] = str(output_root)

    with h5py.File(config["validation_file"], "r") as hdf:
        n_val_times = hdf[config["velocity_key"]].shape[1]
    val_frames = list(range(config["time_start"], n_val_times, config["validation_stride"]))

    print(f"Experiment {experiment}: output={output}, final lambda_momentum={final_momentum}")
    print(f"Device: {device}; model weights: {count_parameters(model):,}")
    print(f"Input {input_shape} -> target {target_shape}; loss dx={loss_dx:g}; RMS velocity {velocity_rms:.4g}")
    print(f"Validation: {config['validation_file']} series {config['validation_series']}, {len(val_frames)} frames")
    print(f"Results: {run_dir}", flush=True)

    def checkpoint(history: list[dict[str, float]]) -> dict[str, Any]:
        return {
            "epochs_completed": len(history),
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "model_config": model_config,
            "training_config": config,
            "input_shape": input_shape,
            "target_shape": target_shape,
            "history": history,
        }

    history: list[dict[str, float]] = []
    best = math.inf
    for epoch in range(config["epochs"]):
        # 3. Per-epoch schedule: learning rate and (for F) the physics weight.
        lr = cosine_learning_rate(epoch, config["epochs"], config["learning_rate"], config["min_learning_rate"])
        for group in optimizer.param_groups:
            group["lr"] = lr
        lam = momentum_weight(epoch, final_momentum, config["physics_warmup_epochs"], config["physics_ramp_epochs"])
        cost_params = {**setup, "output": output, "lambda_momentum": lam}

        # 4. One pass over every training series (existing loop, unchanged order).
        train_cost = train_hdf5_series(
            model=model, optimizer=optimizer, file_path=data_path,
            velocity_key=config["velocity_key"], input_key=None,
            target_downsample_factor=target_factor, downsample_factor=input_factor,
            swap_velocity_channels=config["swap_velocity_channels"],
            time_start=config["time_start"], time_key=config["time_key"],
            series_indices=config["series_indices"],
            dx=loss_dx, dy=loss_dy, dt=config["dt"], nu=config["nu"],
            epochs=1, device=device, batch_size=config["batch_size"],
            shuffle_series=config["shuffle_series"], shuffle_triplets=config["shuffle_triplets"],
            seed=config["seed"] + epoch, cost_params=cost_params, log_every=0,
            compute_loss_scales=True, force_key=config["force_key"],
            max_grad_norm=config["max_grad_norm"],
        )[0]

        # 5. Validation on the held-out file, scored on velocity (all runs alike).
        val = evaluate(
            model, config["validation_file"], series=config["validation_series"],
            frame_indices=val_frames, input_factor=input_factor, target_factor=target_factor,
            swap_velocity_channels=config["swap_velocity_channels"],
            dx=config["dx"], dy=config["dy"], device=device, velocity_key=config["velocity_key"],
            periodic=config["model"]["padding_mode"] == "circular",
        )
        residual = physics_residual(
            model, config["validation_file"], series=config["validation_series"],
            center_frames=[max(f, config["time_start"] + 1) for f in val_frames],
            input_factor=input_factor, target_factor=target_factor,
            swap_velocity_channels=config["swap_velocity_channels"],
            dx=config["dx"], dy=config["dy"], dt=config["dt"], nu=config["nu"],
            device=device, velocity_key=config["velocity_key"],
        )
        # Stop a dead network: once the activations blow up, the learned
        # correction is constant and the score is stuck at the baseline.
        collapsed = not val["model"]["rel_l2_velocity"] < 0.98 * val["fourier"]["rel_l2_velocity"]
        row = {"epoch": epoch + 1, "learning_rate": lr, "lambda_momentum": lam,
               "train_cost": train_cost, **{f"val_{k}": v for k, v in val["model"].items()},
               "val_residual": residual["model"], "val_residual_truth": residual["truth"]}
        history.append(row)
        print(f"Epoch {epoch + 1:3d}/{config['epochs']} | lr {lr:.2e} | lambda_mom {lam:.3g} | "
              f"train cost {train_cost:.4g} | val rel L2 velocity {row['val_rel_l2_velocity']:.4f} "
              f"(bicubic {val['bicubic']['rel_l2_velocity']:.4f}) | vorticity {row['val_rel_l2_vorticity']:.4f} "
              f"| residual {residual['model']:.3g} (truth {residual['truth']:.3g})",
              flush=True)
        if row["val_rel_l2_velocity"] < best:
            best = row["val_rel_l2_velocity"]
            torch.save(checkpoint(history), run_dir / "checkpoint_best.pt")
        with (run_dir / "history.csv").open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(row))
            writer.writeheader()
            writer.writerows(history)
        if collapsed and config["model"]["baseline"] == "fourier":
            print(f"Stopping: after epoch {epoch + 1} the model is no better than Fourier upsampling "
                  f"({val['fourier']['rel_l2_velocity']:.4f}). Training has probably collapsed; "
                  "try a lower --learning-rate.", flush=True)
            break

    torch.save(checkpoint(history), run_dir / "checkpoint_final.pt")
    print(f"Best validation rel L2 velocity: {best:.4f}")
    print(f"Saved {run_dir / 'checkpoint_best.pt'}, checkpoint_final.pt and history.csv")
    return history


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--experiment", choices=sorted(EXPERIMENTS), help="Override CONFIG['experiment'].")
    parser.add_argument("--epochs", type=int, help="Override CONFIG['epochs'].")
    parser.add_argument("--dataset", choices=sorted(DATASETS), help="Override CONFIG['dataset'].")
    parser.add_argument("--scale", type=int, choices=(2, 4, 8, 16),
                        help="Super-resolution factor (default: the dataset preset's, 4).")
    parser.add_argument("--lambda-momentum", type=float, help="Override F's final physics weight.")
    parser.add_argument("--learning-rate", type=float, help="Override CONFIG['learning_rate'].")
    parser.add_argument("--seed", type=int, help="Override CONFIG['seed'] (repeat runs).")
    parser.add_argument("--file", type=Path, help="Override CONFIG['file_path'].")
    parser.add_argument("--inspect", action="store_true", help="List HDF5 datasets and exit.")
    args = parser.parse_args()
    settings = copy.deepcopy(CONFIG)
    if args.experiment:
        settings["experiment"] = args.experiment
    if args.epochs:
        settings["epochs"] = args.epochs
    if args.dataset:
        settings["dataset"] = args.dataset
    if args.scale:
        settings["input_downsample_factor"] = args.scale
    if args.lambda_momentum is not None:
        settings["lambda_momentum"] = args.lambda_momentum
    if args.learning_rate is not None:
        settings["learning_rate"] = args.learning_rate
    if args.seed is not None:
        settings["seed"] = args.seed
    if args.file is not None:
        settings["file_path"] = str(args.file)
    main(settings, inspect_only=args.inspect)
