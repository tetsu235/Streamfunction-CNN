"""Batchwise flow reconstruction for the saved StreamfunctionCNN interface.

Input HDF5 velocity: [series, time, height, width, 2], channels [u, v].
Model input: [batch, 2, coarse_height, coarse_width].
Model output: psi [batch, 1, original_height, original_width].
Output HDF5: velocity_pred [selected_series, time, height, width, 2].

Use exactly the architecture, pooling factor and preprocessing used in training.
By default raw physical velocities are fed into the model. If training used
normalization, supply preprocess and restore_psi callbacks with the SAME saved
training constants; do not fit normalization on the prediction dataset.

dx/dy describe the ORIGINAL grid, with W=x, H=y and increasing coordinates.
Interior derivatives match the saved loss's second-order centered differences.
Boundary derivatives use second-order one-sided differences, not inferred BCs.
For evaluation consistent with that loss, compare rows/columns 2:-2.
"""

from collections.abc import Callable, Sequence
from math import isfinite
from numbers import Integral
from pathlib import Path

import h5py
import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F


def load_trained_weights(model: nn.Module, checkpoint_path: str | Path) -> nn.Module:
    """Load weights into the EXACT model configuration used during training.

    Supports a plain state_dict or a checkpoint containing model_state_dict
    or state_dict. Architecture/upsampling configuration is not inferred.
    """
    checkpoint = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    if not isinstance(checkpoint, dict):
        raise TypeError("Expected a state_dict or checkpoint dictionary.")
    state = checkpoint
    for key in ("model_state_dict", "state_dict"):
        if key in checkpoint:
            state = checkpoint[key]
            break
    model.load_state_dict(state, strict=True)
    return model


def average_downsample(velocity: Tensor, factor: int) -> Tensor:
    """Average nonoverlapping factor x factor blocks; preserve batch/channels."""
    if isinstance(factor, bool) or not isinstance(factor, Integral) or factor < 1:
        raise ValueError("factor must be a positive integer.")
    if velocity.ndim != 4:
        raise ValueError("Expected [batch, channels, height, width].")
    h, w = velocity.shape[-2:]
    if h % factor or w % factor:
        raise ValueError("Grid dimensions must divide evenly by factor.")
    return F.avg_pool2d(velocity, kernel_size=int(factor), stride=int(factor))


def streamfunction_to_velocity(psi: Tensor, *, dx: float, dy: float) -> Tensor:
    """Return [B,2,H,W]: u=psi_y and v=-psi_x, including one-sided edges."""
    if psi.ndim != 4 or psi.shape[1] != 1 or min(psi.shape[-2:]) < 3:
        raise ValueError("psi must have shape [B,1,H,W], with H/W >= 3.")
    if not all(isfinite(v) and v > 0 for v in (dx, dy)):
        raise ValueError("dx and dy must be finite and positive.")
    psi_y, psi_x = torch.gradient(
        psi, spacing=(float(dy), float(dx)), dim=(-2, -1), edge_order=2,
    )
    return torch.cat((psi_y, -psi_x), dim=1)


def predict_hdf5(
    model: nn.Module,
    input_path: str | Path,
    output_path: str | Path,
    *,
    downsample_factor: int,
    dx: float,
    dy: float,
    velocity_key: str = "velocity",
    time_key: str | None = "t",
    series_indices: Sequence[int] | None = None,
    batch_size: int = 4,
    device: str | torch.device | None = None,
    save_psi: bool = False,
    output_factor: int = 1,
    swap_velocity_channels: bool = False,
    preprocess: Callable[[Tensor], Tensor] | None = None,
    restore_psi: Callable[[Tensor], Tensor] | None = None,
) -> Path:
    """Read -> average-pool -> predict psi -> differentiate -> write each batch.

    Pass an already trained model, or call load_trained_weights first.
    All timestamps are predicted once, including endpoints. No training occurs.
    preprocess runs AFTER pooling; restore_psi runs BEFORE differentiation.
    Model is moved to device/float32 and put in eval mode (these changes persist).
    output_factor: the model's output grid is the input grid pooled by this
    factor (4 for a model trained entirely at 128x128 on 512x512 data). The
    written velocity_pred/psi_pred then use that grid, spacing dx*output_factor.
    swap_velocity_channels: feed channel 0 as v (as in training); predicted
    velocities are written back in the SOURCE file's channel order.
    Existing output files are never overwritten. If interrupted, complete=False
    and frames_written identify the partial output. Source series IDs are saved.
    """
    input_path, output_path = Path(input_path).resolve(), Path(output_path).resolve()
    if input_path == output_path:
        raise ValueError("Input and output paths must differ.")
    if isinstance(batch_size, bool) or not isinstance(batch_size, Integral) or batch_size < 1:
        raise ValueError("batch_size must be a positive integer.")
    if not all(isfinite(v) and v > 0 for v in (dx, dy)):
        raise ValueError("Use positive finite ORIGINAL-grid dx and dy.")
    device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
    model.to(device=device, dtype=torch.float32).eval()

    with h5py.File(input_path, "r") as source:
        data = source[velocity_key]
        if not isinstance(data, h5py.Dataset) or data.ndim != 5 or data.shape[-1] != 2:
            raise ValueError("velocity must be an HDF5 dataset shaped [S,T,H,W,2].")
        ns, nt, h, w, _ = data.shape
        if min(ns, nt) < 1 or min(h, w) < 3 or data.dtype.kind not in "iuf":
            raise ValueError("Expected nonempty real velocities and a grid >= 3x3.")
        average_downsample(torch.zeros(1, 2, h, w), downsample_factor)
        out_h, out_w = average_downsample(torch.zeros(1, 2, h, w), output_factor).shape[-2:]
        out_dx, out_dy = dx * output_factor, dy * output_factor
        indices = list(range(ns)) if series_indices is None else list(series_indices)
        if not indices or any(isinstance(i, bool) or not isinstance(i, Integral)
                              or not 0 <= i < ns for i in indices):
            raise ValueError(f"series_indices must contain integers from 0 to {ns - 1}.")
        if len(set(indices)) != len(indices):
            raise ValueError("series_indices must not contain duplicates.")
        times = source[time_key] if time_key is not None and time_key in source else None
        if times is not None and (not isinstance(times, h5py.Dataset)
                                  or times.shape not in ((nt,), (ns, nt))):
            raise ValueError("time_key must refer to timestamps shaped [T] or [S,T].")

        output_path.parent.mkdir(parents=True, exist_ok=True)
        with h5py.File(output_path, "x") as destination, torch.inference_mode():
            destination.attrs.update(
                complete=False, source_file=str(input_path), velocity_key=velocity_key,
                dx=out_dx, dy=out_dy, downsample_factor=int(downsample_factor),
                output_factor=int(output_factor),
                swap_velocity_channels=bool(swap_velocity_channels),
                layout="same axes and channel order as the source velocity",
                derivatives="centered interior; second-order one-sided boundary",
            )
            destination.create_dataset("series_indices", data=indices)
            written = destination.create_dataset("frames_written", data=np.zeros(len(indices), dtype="int64"))
            prediction = destination.create_dataset(
                "velocity_pred", shape=(len(indices), nt, out_h, out_w, 2), dtype="float32",
                chunks=(1, 1, out_h, out_w, 2), fillvalue=np.nan,
            )
            psi_data = destination.create_dataset(
                "psi_pred", shape=(len(indices), nt, out_h, out_w), dtype="float32",
                chunks=(1, 1, out_h, out_w), fillvalue=np.nan,
            ) if save_psi else None
            if times is not None:
                time_values = times[:] if times.ndim == 1 else np.stack([times[i] for i in indices])
                destination.create_dataset("t", data=time_values)

            for output_index, series_index in enumerate(indices):
                for start in range(0, nt, batch_size):
                    stop = min(start + batch_size, nt)
                    # Only this batch is read from disk: [B,H,W,2] -> [B,2,H,W].
                    array = data.astype("float32")[series_index, start:stop]
                    full = torch.from_numpy(array).permute(0, 3, 1, 2).to(device)
                    if swap_velocity_channels:
                        full = full.flip(1)
                    if not torch.isfinite(full).all():
                        raise ValueError(f"Nonfinite input in series {series_index}, frames {start}:{stop}.")
                    coarse = average_downsample(full, downsample_factor)
                    if preprocess is not None:
                        coarse = preprocess(coarse)
                    output = model(coarse)
                    if (not isinstance(output, Tensor) or output.shape[1] not in (1, 2)
                            or tuple(output.shape[2:]) != (out_h, out_w) or output.shape[0] != stop - start):
                        raise ValueError(f"Model must return psi [B,1,{out_h},{out_w}] or velocity "
                                         f"[B,2,{out_h},{out_w}]. Check the factors used in training.")
                    if output.shape[1] == 2:  # the model predicts u, v directly; no psi
                        psi, velocity = None, output
                    else:
                        psi = restore_psi(output) if restore_psi is not None else output
                        velocity = streamfunction_to_velocity(psi, dx=out_dx, dy=out_dy)
                    if not torch.isfinite(velocity).all():
                        raise ValueError("Nonfinite predicted velocity; check model and scaling.")
                    if swap_velocity_channels:
                        velocity = velocity.flip(1)  # back to the source file's channel order
                    prediction[output_index, start:stop] = velocity.permute(0, 2, 3, 1).cpu().numpy()
                    if psi_data is not None and psi is not None:
                        psi_data[output_index, start:stop] = psi[:, 0].cpu().numpy()
                    written[output_index] = stop
                    del array, full, coarse, output, psi, velocity
                destination.flush()
                print(f"Sample {series_index} finished ({output_index + 1}/{len(indices)}): {nt} frames.", flush=True)
            destination.attrs["complete"] = True
    return output_path
