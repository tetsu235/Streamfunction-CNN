"""Train on one HDF5 flow series at a time using your existing training loop.

Keep this file beside streamfunction_cnn.py, streamfunction_loss.py, and
train_streamfunction.py. Requires Python 3.10+, h5py, and PyTorch.
Install h5py into the same environment as PyTorch: python -m pip install h5py

Expected velocity layout: [series, time, height, width, 2], channels [u, v].
One complete series is loaded into CPU RAM. Only a triplet batch is moved to
the model's device by train_model. This is NOT frame-by-frame disk streaming.
For [4, 1000, 512, 512, 2], one float32 velocity series needs about 1.95 GiB,
in addition to input data (if separate), batches, activations, and parameters.

Loop order: epochs -> series -> batches of consecutive temporal triplets.
Each epoch visits all selected series; each series gets one pass per epoch.
The existing model and optimizer are reused throughout. Triplets never cross
series boundaries, and their three frames always remain in temporal order.

Data assumptions: H is y, W is x; coordinates increase with array indices;
frames are uniformly spaced by dt; velocity channels contain physical u/v.
dx/dy are OUTPUT-grid spacings. dt is the interval between SAVED frames.
This wrapper uses the same dx, dy, dt, and nu for all selected series.
It performs no normalization, spatial resampling, or velocity sign changes.
Optional input data must match the velocity series and timestamps exactly.

Example, after constructing model and optimizer as in your existing code:

    from hdf5_series_loader import inspect_hdf5, train_hdf5_series

    inspect_hdf5("flow_data.h5")  # Find the real velocity dataset key first.
    history = train_hdf5_series(
        model=model, optimizer=optimizer, file_path="flow_data.h5",
        velocity_key="velocity",  # Replace with the key printed above.
        dx=dx, dy=dy, dt=dt, nu=nu,  # Use your dataset's physical values.
        epochs=20, device=device, batch_size=1,
        shuffle_series=False, shuffle_triplets=True,
        cost_params={"lambda_u": 1.0, "lambda_v": 1.0,
                     "lambda_momentum": 1.0},
    )

input_key=None uses the same velocity tensor for inputs and targets without
duplicating the full series. This is same-resolution training. For coarse-to-
fine reconstruction, supply input_key="your_coarse_velocity_key" and configure
the CNN to produce the velocity target's grid size. This loader does not make
coarse inputs automatically. Loss weights above are starting choices only.

References:
https://docs.h5py.org/en/stable/high/dataset.html#reading-writing-data
https://docs.h5py.org/en/stable/high/dataset.html#h5py.Dataset.astype
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from math import isfinite
from numbers import Integral, Real
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import torch
from torch import nn

from training.multi_series_training import FlowSeries, train_multiple_series

from torch.nn import functional as F


def inspect_hdf5(file_path: str | Path) -> None:
    """Print dataset keys, shapes, and dtypes without loading their arrays."""
    with h5py.File(file_path, "r") as hdf:
        def show_dataset(name: str, obj: Any) -> None:
            if isinstance(obj, h5py.Dataset):
                print(f"{name}: shape={obj.shape}, dtype={obj.dtype}")

        hdf.visititems(show_dataset)


def _frame_dataset(hdf: h5py.File, key: str) -> h5py.Dataset:
    """Validate metadata only; indexing hdf by a key returns a disk handle."""
    if key not in hdf:
        raise KeyError(f"Dataset {key!r} not found. Run inspect_hdf5(file_path).")
    dataset = hdf[key]
    if not isinstance(dataset, h5py.Dataset) or dataset.ndim != 5:
        raise ValueError(f"{key!r} must have shape [series, time, H, W, channels].")
    if min(dataset.shape) < 1 or dataset.shape[1] < 3:
        raise ValueError(f"{key!r} needs nonempty axes and at least three times.")
    if dataset.dtype.kind not in "iuf":
        raise TypeError(f"{key!r} must contain real numeric data.")
    return dataset

def pooled_spatial_shape(
    height: int,
    width: int,
    factor: int | tuple[int, int],
) -> tuple[int, int]:
    """Validate pooling and return (H_out, W_out) without loading any data.

    factor is an integer or (factor_y, factor_x). Require exact divisibility
    so pooling never silently discards cells along the domain boundary.
    """
    if isinstance(factor, Integral):
        factors = (factor, factor)
    elif isinstance(factor, tuple) and len(factor) == 2:
        factors = factor
    else:
        raise ValueError("factor must be a positive integer or a pair (factor_y, factor_x).")
    if any(isinstance(k, bool) or not isinstance(k, Integral) or k < 1 for k in factors):
        raise ValueError("Pooling factors must be positive integers.")
    factor_y, factor_x = (int(k) for k in factors)
    if height < 1 or width < 1:
        raise ValueError("Spatial dimensions must be positive.")
    if height % factor_y or width % factor_x:
        raise ValueError(
            f"Grid {height}x{width} must be divisible by pooling factors "
            f"{factor_y}x{factor_x}; choose factors that preserve the whole domain."
        )
    return height // factor_y, width // factor_x


def average_pool_series(
    series: torch.Tensor,
    factor: int | tuple[int, int] = 4,
) -> torch.Tensor:
    """Downsample one series [T,C,H,W] by averaging spatial blocks.

    Example: factor=4 maps [1000,2,512,512] to [1000,2,128,128].
    Time occupies PyTorch's batch axis, so snapshots and channels are never
    averaged together. The input tensor is not modified. Its dtype/device are
    preserved, and factor=1 returns the same tensor without allocating a copy.
    """
    if not isinstance(series, torch.Tensor) or series.ndim != 4:
        raise ValueError("series must be a tensor with shape [T,C,H,W].")
    if min(series.shape) < 1 or not series.is_floating_point():
        raise ValueError("series must have nonempty axes and a real floating dtype.")
    height, width = series.shape[-2:]
    pooled_height, pooled_width = pooled_spatial_shape(height, width, factor)
    kernel = (height // pooled_height, width // pooled_width)
    if kernel == (1, 1):
        return series
    return F.avg_pool2d(series, kernel_size=kernel, stride=kernel, padding=0)

def estimate_loss_scales(
    targets: torch.Tensor, *, dx: float, dy: float, dt: float, stride: int = 10,
) -> dict[str, float]:
    """RMS scales of the TRUE fields, used to make every loss term O(1).

    targets: one series [T, 2, H, W] with channels [u, v] on the loss grid.
    Every stride-th interior time is used. Returns
        scale_u, scale_v: RMS of u and v,
        scale_div: RMS of the velocity gradients u_x, v_y,
        scale_momentum: RMS of omega_t, omega = v_x - u_y (centred differences).
    """
    n_times = targets.shape[0]
    centers = torch.arange(1, n_times - 1, max(int(stride), 1))
    if len(centers) == 0:
        raise ValueError("Need at least 3 frames to estimate loss scales.")

    def rms(values: torch.Tensor) -> float:
        return max(float(values.double().square().mean().sqrt()), 1e-30)

    def ddx(field: torch.Tensor) -> torch.Tensor:
        return (field[..., 1:-1, 2:] - field[..., 1:-1, :-2]) / (2 * dx)

    def ddy(field: torch.Tensor) -> torch.Tensor:
        return (field[..., 2:, 1:-1] - field[..., :-2, 1:-1]) / (2 * dy)

    def vorticity(index: torch.Tensor) -> torch.Tensor:
        frames = targets[index].double()
        return ddx(frames[:, 1]) - ddy(frames[:, 0])

    current = targets[centers].double()
    omega_t = (vorticity(centers + 1) - vorticity(centers - 1)) / (2 * dt)
    gradients = torch.cat((ddx(current[:, 0]), ddy(current[:, 1])))
    return {
        "scale_u": rms(current[:, 0]),
        "scale_v": rms(current[:, 1]),
        "scale_div": rms(gradients),
        "scale_momentum": rms(omega_t),
    }


def forcing_curl_on_loss_grid(
    force: torch.Tensor, *, dx: float, dy: float,
) -> torch.Tensor:
    """curl f = d(f_v)/dx - d(f_u)/dy for a steady force [2, H, W] (channels
    [f_u, f_v], already pooled and channel-swapped like the velocity). Returns
    the loss region [H-4, W-4], matching physics_fields."""
    from losses.StreamfunctionLoss import centered_derivative

    f_u, f_v = force[0].double(), force[1].double()
    return (centered_derivative(f_v, order_x=1, order_y=0, dx=dx, dy=dy)
            - centered_derivative(f_u, order_x=0, order_y=1, dx=dx, dy=dy)).float()


def train_hdf5_series(
    model: nn.Module,
    optimizer: torch.optim.Optimizer,
    file_path: str | Path,
    *,
    velocity_key: str,
    dx: float,
    dy: float,
    dt: float,
    nu: float,
    epochs: int,
    device: torch.device | str,
    input_key: str | None = None,
    downsample_factor: int | tuple[int, int] = 1,
    target_downsample_factor: int | tuple[int, int] = 1,
    swap_velocity_channels: bool = False,
    time_start: int = 0,
    time_key: str | None = None,
    series_indices: Sequence[int] | None = None,
    batch_size: int = 1,
    shuffle_series: bool = False,
    shuffle_triplets: bool = True,
    seed: int | None = None,
    cost_params: Mapping[str, Any] | None = None,
    log_every: int = 1,
    compute_loss_scales: bool = False,
    force_key: str | None = None,
    max_grad_norm: float | None = None,
) -> list[float]:
    """Load, train on, and release each series before loading the next one.

    compute_loss_scales=True measures scale_u/scale_v/scale_div/scale_momentum
    on each series' targets (estimate_loss_scales) and passes them to the loss,
    so each term is divided by its natural size. force_key names a steady body
    force [S,H,W,2] or [H,W,2]; its curl is added to the vorticity residual.
    max_grad_norm clips the gradient norm before every update.

    Pass your already-created model and optimizer; neither is reinitialized.
    batch_size counts triplets: batch_size=1 sends 3 frames to the CNN.
    series_indices=None selects all series. Pass train-only indices to hold
    other series out for validation. shuffle_series=False preserves this order.

    Optional input_key names [S,T,H_in,W_in,C_in] in the same HDF5 file.
    Optional time_key names shared times [T] or per-series times [S,T]. The
    existing loop checks their spacing against dt. Without it, you must ensure
    uniform timing yourself. Supplying times does not sort or resample data.

    cost_params contains loss weights/options; dx/dy/dt/nu are separate above.
    target_downsample_factor average-pools the velocity TARGETS (and, with
    input_key=None, the inputs that share them) before training, e.g. 4 maps
    512x512 to 128x128. dx/dy must then be the POOLED grid spacings. A separate
    input_key dataset is not pooled by it; use downsample_factor for inputs.
    downsample_factor is applied to the inputs afterwards, on top of it.

    swap_velocity_channels=True treats stored channel 0 as v and channel 1 as
    u. For data stored as [x, y] arrays with (u, v) channels (e.g. PhiFlow /
    PDEBench), this is the mirror image of the true flow about the diagonal;
    the incompressible equations are invariant under that mirror, so training
    is consistent while arrays keep their stored orientation.
    time_start drops the first saved frames of every series (start-up transient).

    Uses streamfunction_loss.cost_function via train_multiple_series.
    Returns one mean training cost per global epoch.
    """
    for name, value in (("dx", dx), ("dy", dy), ("dt", dt), ("nu", nu)):
        if (isinstance(value, bool) or not isinstance(value, Real)
                or not isfinite(value) or value < 0
                or (name != "nu" and value == 0)):
            raise ValueError("dx/dy/dt must be positive and nu nonnegative; all must be finite.")

    # 1. Open the file. Dataset handles and shape metadata do not load all data.
    #    The context manager also closes the file if training raises an error.
    with h5py.File(file_path, "r") as hdf:
        velocities = _frame_dataset(hdf, velocity_key)
        n_series, n_times, height, width, channels = velocities.shape
        if channels != 2 or min(height, width) < 5:
            raise ValueError("Velocity targets need channels [u, v] and a grid >= 5x5.")
        # Validate pooling before any data is read.
        target_height, target_width = pooled_spatial_shape(
            height, width, target_downsample_factor,
        )
        if min(target_height, target_width) < 5:
            raise ValueError("Pooled velocity targets still need a grid >= 5x5.")

        input_data = velocities if input_key is None else _frame_dataset(hdf, input_key)
        if input_data.shape[:2] != (n_series, n_times):
            raise ValueError("Inputs and velocities must have matching series/time axes.")

        timestamps = None
        if time_key is not None:
            timestamps = hdf[time_key]
            if (not isinstance(timestamps, h5py.Dataset)
                    or timestamps.shape not in ((n_times,), (n_series, n_times))
                    or timestamps.dtype.kind not in "iuf"):
                raise ValueError("time_key must name real timestamps [T] or [S,T].")

        forces = None
        if force_key is not None:
            if force_key not in hdf:
                raise KeyError(f"Force dataset {force_key!r} not found. Run inspect_hdf5(file_path).")
            forces = hdf[force_key]
            if forces.ndim not in (3, 4) or forces.shape[-1] != 2 or tuple(forces.shape[-3:-1]) != (height, width):
                raise ValueError(f"{force_key!r} must be [S,H,W,2] or [H,W,2] on the velocity grid.")

        indices = list(range(n_series)) if series_indices is None else list(series_indices)
        if isinstance(time_start, bool) or not isinstance(time_start, Integral) \
                or not 0 <= time_start <= n_times - 3:
            raise ValueError(f"time_start must leave at least 3 of {n_times} frames.")
        if not indices or any(
            isinstance(i, bool) or not isinstance(i, Integral) or not 0 <= i < n_series
            for i in indices
        ):
            raise ValueError(f"series_indices must contain indices from 0 to {n_series - 1}.")
        indices = [int(i) for i in indices]
        if len(set(indices)) != len(indices):
            raise ValueError("series_indices must not contain duplicates.")

        # 2. Define the callback that the existing outer loop calls as needed.
        #    It captures only file handles and settings, not previously loaded data.
        def load_series(series_index: int) -> FlowSeries:
            # Read ONLY this series, converting to float32 during the disk read.
            # Avoid velocities[:] or velocities[()], which read every series.
            array = velocities.astype("float32")[series_index][time_start:]
            if swap_velocity_channels:
                # Copy: torch.from_numpy cannot share a negatively strided view.
                array = np.ascontiguousarray(array[..., ::-1])

            # [T,H,W,2] -> [T,2,H,W]. These operations share the array storage;
            # no extra full-series copy is needed for the axis change.
            targets = torch.from_numpy(array).permute(0, 3, 1, 2)
            # Optional reduced-resolution training: pool the targets themselves.
            # The full-resolution array is released when this function returns.
            targets = average_pool_series(targets, factor=target_downsample_factor)

            if input_data.id == velocities.id:
                inputs = targets
            else:
                input_array = input_data.astype("float32")[series_index][time_start:]
                inputs = torch.from_numpy(input_array).permute(0, 3, 1, 2)

            inputs = average_pool_series(inputs, factor=downsample_factor)

            times = None
            if timestamps is not None:
                time_values = (
                    timestamps.astype("float64")[:]
                    if timestamps.ndim == 1
                    else timestamps.astype("float64")[series_index]
                )[time_start:]
                times = torch.from_numpy(time_values)

            loss_params: dict[str, Any] = {}
            if compute_loss_scales:
                loss_params.update(estimate_loss_scales(targets, dx=dx, dy=dy, dt=dt))
                print("Series", series_index, "loss scales:",
                      {k: f"{v:.4g}" for k, v in loss_params.items()}, flush=True)
            if forces is not None:
                force = np.asarray(forces[series_index] if forces.ndim == 4 else forces[:], np.float32)
                if swap_velocity_channels:
                    force = np.ascontiguousarray(force[..., ::-1])
                force_t = average_pool_series(
                    torch.from_numpy(force).permute(2, 0, 1)[None], factor=target_downsample_factor,
                )[0]
                loss_params["forcing_curl"] = forcing_curl_on_loss_grid(force_t, dx=dx, dy=dy)

            return FlowSeries(
                inputs=inputs, targets=targets, times=times,
                dx=dx, dy=dy, dt=dt, nu=nu, loss_params=loss_params or None,
            )

        # 3. Reuse your epoch -> series -> triplet-batch loop. It deletes its
        #    loader, dataset, and FlowSeries references before the next callback.
        #    Use one process to avoid worker copies/prefetch of full series.
        return train_multiple_series(
            model=model,
            series_sources=indices,
            optimizer=optimizer,
            epochs=epochs,
            device=device,
            load_series=load_series,
            batch_size=batch_size,
            cost_params=cost_params,
            shuffle_series=shuffle_series,
            shuffle_triplets=shuffle_triplets,
            num_workers=0,
            seed=seed,
            log_every=log_every,
            max_grad_norm=max_grad_norm,
        )
