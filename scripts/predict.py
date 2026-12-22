"""Run a trained checkpoint over an HDF5 file and save predicted psi and velocity.

Run from the StreamfuncCNN folder:
    python -m scripts.predict                       # newest outputs/run_*/checkpoint_best.pt
    python -m scripts.predict --checkpoint outputs/run_.../checkpoint_best.pt

The pooling factors and velocity channel order are read from the checkpoint's
training_config, so predictions use the same setup as training. For the
super-resolution runs on the decaying-turbulence data: 128x128 file, input
pooled 4x to 32x32, output on the 128x128 grid. The input file defaults to the
checkpoint's test_file. Older checkpoints (grid_downsample_factor) still work.
Models that output u, v directly (experiments B, C) write no psi_pred.
"""

import argparse
from pathlib import Path

import torch

from models.SuperResCNN import build_model
from scripts.predict_hdf5 import predict_hdf5

BASE_DIR = Path(__file__).resolve().parent.parent


def newest_checkpoint() -> Path:
    runs = sorted((BASE_DIR / "outputs").glob("run_*/checkpoint_best.pt"))
    runs = runs or sorted((BASE_DIR / "outputs").glob("run_*/checkpoint_final.pt"))
    if not runs:
        raise FileNotFoundError("No outputs/run_*/checkpoint_*.pt found; pass --checkpoint.")
    return max(runs, key=lambda path: path.stat().st_mtime)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--input", type=Path, default=None,
                        help="Default: the checkpoint's test_file (data training never saw).")
    parser.add_argument("--output", type=Path, default=None,
                        help="Default: predicted_flowdata.h5 inside the checkpoint's run folder.")
    parser.add_argument("--series", type=int, nargs="*", default=None, help="Series indices (default all).")
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()

    checkpoint_path = args.checkpoint or newest_checkpoint()
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model_config = checkpoint["model_config"]
    training = checkpoint.get("training_config", {})
    if "target_downsample_factor" in training:  # super-resolution runs
        output_factor = int(training["target_downsample_factor"])
        input_factor = output_factor * int(training["input_downsample_factor"])
    else:  # older same-resolution runs
        output_factor = input_factor = int(training.get("grid_downsample_factor", 1))
    swap = bool(training.get("swap_velocity_channels", False))
    if args.input is None:
        test_file = training.get("test_file")
        if not test_file:
            raise ValueError("This checkpoint names no test_file; pass --input path/to/data.h5.")
        args.input = Path(test_file)
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Model configuration: {model_config}")
    print(f"Input pooled {input_factor}x, output grid pooled {output_factor}x; swap channels: {swap}")

    model = build_model(model_config)
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()

    output_path = args.output or checkpoint_path.parent / "predicted_flowdata.h5"
    predict_hdf5(
        model=model,
        input_path=args.input,
        output_path=output_path,
        velocity_key=training.get("velocity_key", "velocity"),
        time_key="t",
        downsample_factor=input_factor,   # model input = data pooled like in training
        output_factor=output_factor,      # grid of the model output
        swap_velocity_channels=swap,
        dx=training.get("dx", 1.0 / 512),  # NATIVE spacings; scaled by factor inside
        dy=training.get("dy", 1.0 / 512),
        batch_size=args.batch_size,
        series_indices=args.series,
        save_psi=model_config.get("out_channels", 1) == 1,  # u,v models have no psi
    )
    print(f"Predictions saved to {output_path}")


if __name__ == "__main__":
    main()
