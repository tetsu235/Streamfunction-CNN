"""Run a trained checkpoint over an HDF5 file and save predicted psi and velocity.

Run from the StreamfuncCNN folder:
    python -m scripts.predict                       # newest outputs/run_*/checkpoint_final.pt
    python -m scripts.predict --checkpoint outputs/run_.../checkpoint_final.pt

The grid pooling factor and velocity channel order are read from the
checkpoint's training_config, so predictions use the same setup as training
(e.g. 512x512 data pooled 4x to 128x128, channel 0 read as v).
"""

import argparse
from functools import partial
from pathlib import Path

import torch
from torch import nn

from models.CNN2D import ConvBlockConfig, StreamfunctionCNN
from scripts.predict_hdf5 import predict_hdf5

BASE_DIR = Path(__file__).resolve().parent.parent


def newest_checkpoint() -> Path:
    runs = sorted((BASE_DIR / "outputs").glob("run_*/checkpoint_final.pt"))
    if not runs:
        raise FileNotFoundError("No outputs/run_*/checkpoint_final.pt found; pass --checkpoint.")
    return runs[-1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--input", type=Path, default=BASE_DIR / "datasets" / "ns_incom_inhom_2d_512-0.h5")
    parser.add_argument("--output", type=Path, default=None,
                        help="Default: predicted_flowdata.h5 inside the checkpoint's run folder.")
    parser.add_argument("--series", type=int, nargs="*", default=None, help="Series indices (default all).")
    parser.add_argument("--batch-size", type=int, default=4)
    args = parser.parse_args()

    checkpoint_path = args.checkpoint or newest_checkpoint()
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    model_config = checkpoint["model_config"]
    training = checkpoint.get("training_config", {})
    factor = int(training.get("grid_downsample_factor", 1))
    swap = bool(training.get("swap_velocity_channels", False))
    print(f"Checkpoint: {checkpoint_path}")
    print(f"Model configuration: {model_config}")
    print(f"Grid pooling: {factor}x; swap velocity channels: {swap}")

    output_size = model_config.get("upsample_size")
    upsample = None if output_size is None else partial(
        nn.Upsample, size=tuple(output_size), mode="bilinear", align_corners=False,
    )
    model = StreamfunctionCNN(
        in_channels=model_config["in_channels"],
        blocks=[ConvBlockConfig(out_channels=c, kernel_size=k) for c, k in model_config["blocks"]],
        upsample=upsample,
        output_conv_kwargs={"kernel_size": 1, "padding": 0, "bias": True},
    )
    model.load_state_dict(checkpoint["model_state_dict"], strict=True)
    model.eval()

    output_path = args.output or checkpoint_path.parent / "predicted_flowdata.h5"
    predict_hdf5(
        model=model,
        input_path=args.input,
        output_path=output_path,
        velocity_key=training.get("velocity_key", "velocity"),
        time_key="t",
        downsample_factor=factor,   # model input = data pooled like in training
        output_factor=factor,       # model output stays on that pooled grid
        swap_velocity_channels=swap,
        dx=training.get("dx", 1.0 / 512),  # NATIVE spacings; scaled by factor inside
        dy=training.get("dy", 1.0 / 512),
        batch_size=args.batch_size,
        series_indices=args.series,
        save_psi=True,
    )
    print(f"Predictions saved to {output_path}")


if __name__ == "__main__":
    main()
