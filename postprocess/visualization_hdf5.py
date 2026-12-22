"""Visualize a single 2D velocity field from an HDF5 file.

Install: python -m pip install numpy h5py matplotlib

Examples:
    python visualize_hdf5_flow.py flow.hdf5 --sample 0 --time-index 100
    python visualize_hdf5_flow.py flow.hdf5 --sample 2 --time 0.5
    python visualize_hdf5_flow.py flow.hdf5 --sample 0 --time-index 100 \
        --overlay streamlines --save flow.png --no-show

Default velocity layout: (samples, times, height, width, 2).
Use layout='channels_first' for (samples, times, 2, height, width).
The spatial axes are (y, x); velocity components are (u, v).
All indices are zero-based. Resolution is inferred from the selected field.
The grid must be uniform, with increasing x and y coordinates.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import h5py
import numpy as np


def _check_index(index: int, size: int, name: str) -> None:
    if not isinstance(index, (int, np.integer)):
        raise TypeError(f"{name} must be an integer.")
    if not 0 <= index < size:
        raise IndexError(f"{name}={index} is outside the valid range 0..{size - 1}.")


def _read_times(h5, key, sample, n_samples, n_times, required=False):
    """Read only the time vector belonging to the selected sample."""
    if key not in h5 or not isinstance(h5[key], h5py.Dataset):
        if required:
            raise KeyError(f"Time dataset {key!r} is missing; use time_index instead.")
        return None

    dataset = h5[key]
    shape = dataset.shape
    if shape == (n_times,):
        values = dataset[:]
    elif shape == (n_samples, n_times):
        values = dataset[sample, :]
    elif shape == (1, n_times):
        values = dataset[0, :]
    elif shape == (n_times, 1):
        values = dataset[:, 0]
    elif shape == (n_samples, n_times, 1):
        values = dataset[sample, :, 0]
    elif shape == (1, n_times, 1):
        values = dataset[0, :, 0]
    else:
        if required:
            raise ValueError(
                f"Unsupported time shape {shape}. Expected (T,) or (S, T), "
                "optionally with a singleton dimension. Use time_index instead."
            )
        return None
    return np.asarray(values, dtype=float)


def load_flow_snapshot(
    file_path: str | Path,
    sample: int,
    time_index: int | None = None,
    *,
    time: float | None = None,
    velocity_key: str = "velocity",
    time_key: str = "t",
    layout: str = "channels_last",
):
    """Return (u, v, selected_time_index, physical_time_or_None).

    Specify exactly one of time_index or time. Physical time must match one
    stored value within floating-point tolerance (rtol=1e-6, atol=1e-8).
    No interpolation in time is performed. If multiple values match, specify
    time_index to select a unique snapshot.

    u and v have shape (height, width). Only one velocity snapshot is read.
    """
    if (time_index is None) == (time is None):
        raise ValueError("Specify exactly one of time_index or time.")
    if layout not in {"channels_last", "channels_first"}:
        raise ValueError("layout must be 'channels_last' or 'channels_first'.")

    with h5py.File(file_path, "r") as h5:
        if velocity_key not in h5:
            raise KeyError(f"Velocity dataset {velocity_key!r} is missing.")
        dataset = h5[velocity_key]
        if not isinstance(dataset, h5py.Dataset) or dataset.ndim != 5:
            raise ValueError("Velocity must be a five-dimensional HDF5 dataset.")
        channel_axis = 4 if layout == "channels_last" else 2
        if dataset.shape[channel_axis] != 2:
            raise ValueError(
                f"Expected two velocity components for layout={layout!r}; "
                f"found shape {dataset.shape}."
            )
        if dataset.dtype.kind not in "fiu":
            raise ValueError("Velocity must contain real numeric values.")

        n_samples, n_times = dataset.shape[:2]
        _check_index(sample, n_samples, "sample")
        times = _read_times(
            h5, time_key, sample, n_samples, n_times, required=time is not None
        )

        if time is not None:
            if not np.isfinite(time) or not np.all(np.isfinite(times)):
                raise ValueError("Requested and stored times must be finite.")
            matches = np.flatnonzero(np.isclose(times, time, rtol=1e-6, atol=1e-8))
            if matches.size == 0:
                if times.size == 0:
                    raise ValueError("The time dataset is empty.")
                nearest = int(np.argmin(np.abs(times - time)))
                raise ValueError(
                    f"No stored time matches {time:g}. Closest is "
                    f"{times[nearest]:g} at time_index={nearest}."
                )
            if matches.size != 1:
                raise ValueError("Multiple stored times match; specify time_index.")
            time_index = int(matches[0])

        _check_index(time_index, n_times, "time_index")
        # HDF5 slicing reads this snapshot, rather than the entire dataset.
        velocity = np.asarray(dataset[sample, time_index], dtype=float)
        if layout == "channels_first":
            velocity = np.moveaxis(velocity, 0, -1)

        physical_time = None
        if times is not None and np.isfinite(times[time_index]):
            physical_time = float(times[time_index])

    return velocity[..., 0], velocity[..., 1], time_index, physical_time


def visualize_hdf5_flow(
    file_path: str | Path,
    sample: int,
    time_index: int | None = None,
    *,
    time: float | None = None,
    velocity_key: str = "velocity",
    time_key: str = "t",
    layout: str = "channels_last",
    dx: float | None = None,
    dy: float | None = None,
    overlay: str = "quiver",
    arrow_stride: int | None = None,
    cmap: str = "jet",
    vmax: float | None = None,
    velocity_unit: str = "data units",
    save_path: str | Path | None = None,
    show: bool = True,
    # grid: bool | None = None,
):
    """Plot speed sqrt(u**2 + v**2) with optional direction arrows/streamlines.

    dx, dy: Supply both for physical spacing; otherwise axes are grid indices.
        The first grid point is at (0, 0). Positions are x=j*dx, y=i*dy.
    overlay: 'quiver', 'streamlines', or 'none'.
    arrow_stride: Draw every Nth row/column of arrows. None automatically
        limits arrows to approximately 25 per axis. The speed color map
        always uses every stored grid point, without resampling the field.
    vmax: Optional fixed upper color limit for comparing different fields.
    velocity_unit: Label only; no unit conversion is performed.
    save_path: Optional image path, such as 'flow.png' or 'flow.pdf'.
    show: Open a plotting window. Set False when saving without a window.

    Returns (figure, axes). Close the figure after use when plotting in a loop.
    Assumes array rows correspond to increasing y, columns to increasing x.
    """
    import matplotlib.pyplot as plt

    if overlay not in {"quiver", "streamlines", "none"}:
        raise ValueError("overlay must be 'quiver', 'streamlines', or 'none'.")
    if (dx is None) != (dy is None):
        raise ValueError("Supply both dx and dy, or leave both unspecified.")
    use_coordinates = dx is not None
    if not use_coordinates:
        dx = dy = 1.0
    if not np.isfinite(dx) or not np.isfinite(dy) or dx <= 0 or dy <= 0:
        raise ValueError("dx and dy must be finite and positive.")
    if arrow_stride is not None and (
        not isinstance(arrow_stride, (int, np.integer)) or arrow_stride < 1
    ):
        raise ValueError("arrow_stride must be a positive integer.")
    if vmax is not None and (not np.isfinite(vmax) or vmax <= 0):
        raise ValueError("vmax must be finite and positive.")
    # if grid is not None and not isinstance(grid, bool):
    #    raise ValueError("grid must be True, False, or None.")

    u, v, selected_index, physical_time = load_flow_snapshot(
        file_path, sample, time_index, time=time, velocity_key=velocity_key,
        time_key=time_key, layout=layout,
    )
    height, width = u.shape
    if height == 0 or width == 0:
        raise ValueError("The selected flow field has an empty spatial dimension.")
    if overlay == "streamlines" and min(height, width) < 2:
        raise ValueError("Streamlines require at least two grid points per axis.")

    invalid = ~np.isfinite(u) | ~np.isfinite(v)
    if invalid.all():
        raise ValueError("The selected field has no finite velocity vectors.")
    u = np.ma.array(u, mask=invalid)
    v = np.ma.array(v, mask=invalid)
    speed = np.ma.hypot(u, v)
    max_speed = float(speed.max())
    color_max = vmax if vmax is not None else (max_speed or 1.0)

    # Array columns are x; rows are y. Pixel edges surround the grid points.
    x = np.arange(width) * dx
    y = np.arange(height) * dy
    x_edges = (np.arange(width + 1) - 0.5) * dx
    y_edges = (np.arange(height + 1) - 0.5) * dy

    fig, ax = plt.subplots(figsize=(9, 7), constrained_layout=True)
    mesh = ax.pcolormesh(
        x_edges, y_edges, speed, shading="flat", cmap=cmap,
        vmin=0.0, vmax=color_max, rasterized=True,
    )
    fig.colorbar(mesh, ax=ax, label=f"Velocity magnitude ({velocity_unit})")

    if overlay == "quiver" and max_speed > 0:
        step_y = arrow_stride or max(1, int(np.ceil(height / 25)))
        step_x = arrow_stride or max(1, int(np.ceil(width / 25)))
        sampled_speed = speed[::step_y, ::step_x].filled(0)
        if sampled_speed.max() > 0:
            ax.quiver(
                x[::step_x], y[::step_y],
                u[::step_y, ::step_x], v[::step_y, ::step_x],
                color="white", angles="xy", scale_units="xy", pivot="mid",
            )
    elif overlay == "streamlines" and max_speed > 0:
        ax.streamplot(x, y, u, v, color="white", density=1.3, linewidth=0.7)

    coordinate_label = "coordinate units" if use_coordinates else "grid index"
    ax.set_xlabel(f"x ({coordinate_label})")
    ax.set_ylabel(f"y ({coordinate_label})")
    ax.set_aspect("equal")
    ax.set_xlim(x_edges[0], x_edges[-1])
    ax.set_ylim(y_edges[0], y_edges[-1])
    time_label = f"time index {selected_index}"
    if physical_time is not None:
        time_label += f", t={physical_time:g}"
    ax.set_title(
        f"Velocity magnitude |V|\nSample {sample}, {time_label}, "
        f"grid {height} x {width} (H x W)"
    )
    # ax.grid(grid if grid is not None else False, color="white", alpha=0.3, linewidth=0.5)

    if save_path is not None:
        output = Path(save_path)
        output.parent.mkdir(parents=True, exist_ok=True)
        fig.savefig(output, dpi=200)
    if show:
        plt.show()
    return fig, ax


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("file", type=Path, help="Input HDF5 file.")
    parser.add_argument("--sample", type=int, required=True, help="Zero-based sample index.")
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--time-index", type=int, help="Zero-based time index.")
    selection.add_argument("--time", type=float, help="Physical time in the t dataset.")
    parser.add_argument("--velocity-key", default="velocity")
    parser.add_argument("--time-key", default="t")
    parser.add_argument("--layout", choices=["channels_last", "channels_first"],
                        default="channels_last")
    parser.add_argument("--dx", type=float, help="Uniform x grid spacing.")
    parser.add_argument("--dy", type=float, help="Uniform y grid spacing.")
    parser.add_argument("--overlay", choices=["quiver", "streamlines", "none"],
                        default="quiver")
    parser.add_argument("--arrow-stride", type=int, default=None)
    parser.add_argument("--cmap", default="jet")
    parser.add_argument("--vmax", type=float, default=None)
    parser.add_argument("--velocity-unit", default="data units")
    parser.add_argument("--grid", choices=[True, False, None], default=None, help="Display grid.")
    parser.add_argument("--save", type=Path, help="Save the figure to this path.")
    parser.add_argument("--no-show", action="store_true", help="Do not open a window.")
    args = parser.parse_args()
    if args.no_show and args.save is None:
        parser.error("--no-show requires --save to produce an image.")
    if args.no_show:
        import matplotlib
        matplotlib.use("Agg")

    try:
        fig, ax = visualize_hdf5_flow(
            args.file, args.sample, args.time_index, time=args.time,
            velocity_key=args.velocity_key, time_key=args.time_key,
            layout=args.layout, dx=args.dx, dy=args.dy, overlay=args.overlay,
            arrow_stride=args.arrow_stride, cmap=args.cmap, vmax=args.vmax,
            velocity_unit=args.velocity_unit, save_path=args.save,
            show=not args.no_show,
        )
    except (OSError, KeyError, IndexError, ValueError, TypeError) as error:
        parser.error(str(error))
    print(ax.get_title().replace("\n", " | "))
    if args.save is not None:
        print(f"Saved: {args.save.resolve()}")
    import matplotlib.pyplot as plt
    plt.close(fig)


if __name__ == "__main__":
    main()
