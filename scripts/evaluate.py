"""Score super-resolution against the true fine field and two classical baselines.

Run from the StreamfuncCNN folder:
    python -m scripts.evaluate --checkpoint outputs/run_.../checkpoint_best.pt
    python -m scripts.evaluate --baseline-only          # baselines only (run A)

With a checkpoint, the file, pooling factors, channel swap and first frame are
taken from the checkpoint's training_config. The default file is its TEST file
(test_file), which training never saw: checkpoint_best was chosen on the
separate validation file. With --baseline-only the default file is
datasets/decaying_test.h5; files written by generate_decaying_turbulence.py are
recognised from their attributes (no swap, no target pooling, dx from the
file), others are treated like PDEBench (channels swapped, 512 pooled 4x to
128, from frame 50). Every 10th frame of every series is scored.

Baselines: bicubic interpolation (wrapped at the edges for periodic data) and
Fourier (band-limited) interpolation, the upsampling the "fourier" model skip
starts from. A CNN is only useful if it beats both.

Metrics (fine grid, 2 cells trimmed at every edge, all selected frames pooled):
    rel_l2_velocity   ||uv_pred - uv_true|| / ||uv_true||
    rel_l2_vorticity  same for omega = v_x - u_y   (sensitive to small scales)
    divergence_ratio  rms(u_x + v_y) / rms(true velocity gradients); ~0 means
                      mass is conserved on the grid (psi models: ~0 by construction)
An energy spectrum E(k) (radially binned |FFT(u)|^2 + |FFT(v)|^2, modes beyond
k = N/2 dropped) is written to CSV for the truth, both baselines and the model.
It is exact for periodic data and indicative only for walled domains.
"""

from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import Any

import h5py
import numpy as np
import torch
from torch import Tensor, nn
from torch.nn import functional as F

BASE_DIR = Path(__file__).resolve().parent.parent


def _ddx(field: Tensor, dx: float) -> Tensor:
    return torch.gradient(field, spacing=float(dx), dim=-1)[0]


def _ddy(field: Tensor, dy: float) -> Tensor:
    return torch.gradient(field, spacing=float(dy), dim=-2)[0]


def psi_to_velocity(psi: Tensor, dx: float, dy: float) -> Tensor:
    """[B,1,H,W] -> [B,2,H,W] with u = psi_y, v = -psi_x (centred differences)."""
    return torch.cat((_ddy(psi, dy), -_ddx(psi, dx)), dim=1)


def model_velocity(model: nn.Module, coarse: Tensor, dx: float, dy: float) -> Tensor:
    """Run the model; a 1-channel output is psi and is differentiated to u, v."""
    out = model(coarse)
    return psi_to_velocity(out, dx, dy) if out.shape[1] == 1 else out


def bicubic_velocity(coarse: Tensor, size: tuple[int, int], periodic: bool = False) -> Tensor:
    """Bicubic upsampling; for periodic data the input is wrapped by 2 cells first,
    so the edges use their true neighbours instead of clamped values."""
    if not periodic:
        return F.interpolate(coarse, size=size, mode="bicubic", align_corners=False)
    scale = size[0] // coarse.shape[-2]
    pad = 2
    wrapped = F.pad(coarse, (pad, pad, pad, pad), mode="circular")
    up = F.interpolate(wrapped, scale_factor=scale, mode="bicubic", align_corners=False)
    return up[..., pad * scale:pad * scale + size[0], pad * scale:pad * scale + size[1]]


class MetricAccumulator:
    """Sums squared quantities over batches, then forms the ratios."""

    def __init__(self, dx: float, dy: float, trim: int = 2) -> None:
        self.dx, self.dy, self.trim = dx, dy, trim
        self.sums: dict[str, float] = {}
        self.spectrum: Tensor | None = None
        self.frames = 0

    def _add(self, name: str, value: Tensor) -> None:
        self.sums[name] = self.sums.get(name, 0.0) + float(value.double().square().sum())

    def _crop(self, field: Tensor) -> Tensor:
        t = self.trim
        return field[..., t:field.shape[-2] - t, t:field.shape[-1] - t] if t else field

    def update(self, pred: Tensor, true: Tensor) -> None:
        pred, true = pred.double(), true.double()
        omega_p = _ddx(pred[:, 1], self.dx) - _ddy(pred[:, 0], self.dy)
        omega_t = _ddx(true[:, 1], self.dx) - _ddy(true[:, 0], self.dy)
        div_p = _ddx(pred[:, 0], self.dx) + _ddy(pred[:, 1], self.dy)
        grad_t = torch.stack((_ddx(true[:, 0], self.dx), _ddy(true[:, 1], self.dy)))
        c = self._crop
        self._add("velocity_error", c(pred - true))
        self._add("velocity_true", c(true))
        self._add("vorticity_error", c(omega_p - omega_t))
        self._add("vorticity_true", c(omega_t))
        self._add("divergence", c(div_p))
        self._add("gradient_true", c(grad_t))
        self.sums["divergence_count"] = self.sums.get("divergence_count", 0) + c(div_p).numel()
        self.sums["gradient_count"] = self.sums.get("gradient_count", 0) + c(grad_t).numel()
        spectrum = energy_spectrum(pred).sum(0)
        self.spectrum = spectrum if self.spectrum is None else self.spectrum + spectrum
        self.frames += pred.shape[0]

    def result(self) -> dict[str, float]:
        s = self.sums
        return {
            "rel_l2_velocity": (s["velocity_error"] / s["velocity_true"]) ** 0.5,
            "rel_l2_vorticity": (s["vorticity_error"] / s["vorticity_true"]) ** 0.5,
            "divergence_ratio": ((s["divergence"] / s["divergence_count"])
                                 / (s["gradient_true"] / s["gradient_count"])) ** 0.5,
        }

    def mean_spectrum(self) -> np.ndarray:
        return (self.spectrum / max(self.frames, 1)).numpy()


def energy_spectrum(velocity: Tensor) -> Tensor:
    """Radially binned kinetic-energy spectrum per frame: [B,2,H,W] -> [B, K]."""
    height, width = velocity.shape[-2:]
    modes = torch.fft.fft2(velocity.double(), norm="ortho")
    energy = 0.5 * modes.abs().square().sum(1)  # [B,H,W]
    ky = torch.fft.fftfreq(height, d=1.0 / height)
    kx = torch.fft.fftfreq(width, d=1.0 / width)
    k = torch.sqrt(ky[:, None] ** 2 + kx[None, :] ** 2).round().long()
    n_bins = min(height, width) // 2 + 1
    keep = (k < n_bins).flatten()  # corner modes beyond N/2 have no full shell: dropped
    out = torch.zeros(energy.shape[0], n_bins, dtype=energy.dtype)
    out.index_add_(1, k.flatten()[keep], energy.flatten(1)[:, keep])
    return out


@torch.no_grad()
def physics_residual(
    model: nn.Module,
    file_path: str | Path,
    *,
    series: list[int] | None,
    center_frames: list[int],
    input_factor: int,
    target_factor: int,
    swap_velocity_channels: bool,
    dx: float,
    dy: float,
    dt: float,
    nu: float,
    device: torch.device | str = "cpu",
    velocity_key: str = "velocity",
) -> dict[str, float]:
    """Unweighted vorticity-equation residual of the model's prediction.

    For each center frame t, the model predicts frames t-1, t, t+1 and the
    residual R = omega_t + u omega_x + v omega_y - nu lap(omega) is computed with
    the same finite differences as the training loss, on the target grid.
    Velocity-output models are scored through the streamfunction of their
    prediction (an FFT Poisson solve, exact on periodic grids).
    Returns rms(R) / rms(omega_t of the truth) for the model ("model") and for
    the true fields ("truth", the finite-difference floor).
    """
    from losses.StreamfunctionLoss import physics_fields
    from models.SuperResCNN import streamfunction_from_velocity

    device = torch.device(device)
    model.eval()
    dtype = next(model.parameters()).dtype
    fine_dx, fine_dy = dx * target_factor, dy * target_factor
    sums = {"model": 0.0, "truth": 0.0, "time": 0.0}
    with h5py.File(file_path, "r") as hdf:
        data = hdf[velocity_key]
        indices = list(range(data.shape[0])) if series is None else list(series)
        for s in indices:
            for t in center_frames:
                if t < 1 or t + 1 >= data.shape[1]:
                    continue
                array = data.astype("float32")[s, t - 1:t + 2]
                if swap_velocity_channels:
                    array = array[..., ::-1]
                full = torch.from_numpy(np.ascontiguousarray(array)).permute(0, 3, 1, 2)
                true = F.avg_pool2d(full, target_factor) if target_factor > 1 else full
                coarse = F.avg_pool2d(true, input_factor) if input_factor > 1 else true
                out = model(coarse.to(device=device, dtype=dtype)).float().cpu()
                psi_pred = out if out.shape[1] == 1 else streamfunction_from_velocity(out, fine_dx)
                psi_true = streamfunction_from_velocity(true, fine_dx)
                kw = dict(dx=fine_dx, dy=fine_dy, dt=dt, nu=nu)
                pred_fields = physics_fields(psi_pred.unsqueeze(0), **kw)
                true_fields = physics_fields(psi_true.unsqueeze(0), **kw)
                sums["model"] += float(pred_fields["momentum_residual"].pow(2).mean())
                sums["truth"] += float(true_fields["momentum_residual"].pow(2).mean())
                sums["time"] += float(true_fields["time"].pow(2).mean())
    if sums["time"] == 0.0:
        return {"model": math.nan, "truth": math.nan}
    return {"model": math.sqrt(sums["model"] / sums["time"]),
            "truth": math.sqrt(sums["truth"] / sums["time"])}


@torch.inference_mode()
def evaluate(
    model: nn.Module | None,
    file_path: str | Path,
    *,
    series: list[int] | None,
    frame_indices: list[int],
    input_factor: int,
    target_factor: int,
    swap_velocity_channels: bool,
    dx: float,
    dy: float,
    device: torch.device | str = "cpu",
    batch_size: int = 4,
    velocity_key: str = "velocity",
    periodic: bool = False,
) -> dict[str, Any]:
    """Return metrics (and spectra) for the model and for bicubic interpolation.

    dx, dy: NATIVE spacings of the file. Targets are pooled by target_factor,
    and model inputs by target_factor * input_factor, as in training.
    model=None scores only the baselines. The model is used in eval mode and left so.
    Baselines: bicubic (wrapped at the edges when periodic=True) and Fourier
    (band-limited) interpolation, the same one the "fourier" model skip uses.
    """
    from models.SuperResCNN import fourier_upsample

    device = torch.device(device)
    fine_dx, fine_dy = dx * target_factor, dy * target_factor
    acc_model = MetricAccumulator(fine_dx, fine_dy) if model is not None else None
    acc_bicubic = MetricAccumulator(fine_dx, fine_dy)
    acc_fourier = MetricAccumulator(fine_dx, fine_dy)
    acc_truth = MetricAccumulator(fine_dx, fine_dy)
    if model is not None:
        model.eval()
        dtype = next(model.parameters()).dtype
    else:
        dtype = torch.float32
    with h5py.File(file_path, "r") as hdf:
        data = hdf[velocity_key]
        indices = list(range(data.shape[0])) if series is None else list(series)
        for s in indices:
            for start in range(0, len(frame_indices), batch_size):
                chunk = frame_indices[start:start + batch_size]
                array = data.astype("float32")[s, chunk]
                if swap_velocity_channels:
                    array = array[..., ::-1]
                full = torch.from_numpy(np.ascontiguousarray(array)).permute(0, 3, 1, 2)
                true = F.avg_pool2d(full, target_factor) if target_factor > 1 else full
                coarse = F.avg_pool2d(true, input_factor) if input_factor > 1 else true
                size = tuple(true.shape[-2:])
                acc_bicubic.update(bicubic_velocity(coarse, size, periodic), true)
                acc_fourier.update(fourier_upsample(coarse, size[0] // coarse.shape[-2]), true)
                acc_truth.update(true, true)
                if acc_model is not None:
                    pred = model_velocity(model, coarse.to(device=device, dtype=dtype), fine_dx, fine_dy)
                    acc_model.update(pred.float().cpu(), true)
    result: dict[str, Any] = {"bicubic": acc_bicubic.result(),
                              "fourier": acc_fourier.result(),
                              "spectrum_bicubic": acc_bicubic.mean_spectrum(),
                              "spectrum_fourier": acc_fourier.mean_spectrum(),
                              "spectrum_truth": acc_truth.mean_spectrum()}
    if acc_model is not None:
        result["model"] = acc_model.result()
        result["spectrum_model"] = acc_model.mean_spectrum()
    return result


def main() -> None:
    from models.SuperResCNN import build_model

    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument("--baseline-only", action="store_true",
                        help="Score bicubic interpolation only (no checkpoint).")
    parser.add_argument("--file", type=Path, default=None,
                        help="Default: the checkpoint's test_file, else datasets/decaying_test.h5.")
    parser.add_argument("--series", type=int, nargs="*", default=None)
    parser.add_argument("--time-start", type=int, default=None, help="First frame (default: as in training).")
    parser.add_argument("--stride", type=int, default=10, help="Use every Nth frame.")
    parser.add_argument("--input-factor", type=int, default=4, help="Only with --baseline-only.")
    parser.add_argument("--target-factor", type=int, default=None,
                        help="Only with --baseline-only: pool the file's grid by this for the target "
                             "(default 1 for generated files, 4 for PDEBench 512 -> 128).")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--out", type=Path, default=None, help="Folder for the CSV files.")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model, training = None, {}
    if not args.baseline_only:
        if args.checkpoint is None:
            runs = sorted((BASE_DIR / "outputs").glob("run_*/checkpoint_best.pt"))
            if not runs:
                raise FileNotFoundError("No outputs/run_*/checkpoint_best.pt; pass --checkpoint.")
            args.checkpoint = runs[-1]
        checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
        model = build_model(checkpoint["model_config"])
        model.load_state_dict(checkpoint["model_state_dict"], strict=True)
        model.to(device=device, dtype=torch.float32)
        training = checkpoint.get("training_config", {})
        print(f"Checkpoint: {args.checkpoint} (experiment {training.get('experiment', '?')})")

    if args.file is None:
        if training and not training.get("test_file"):
            raise ValueError("This checkpoint names no test_file; pass --file path/to/data.h5.")
        args.file = Path(training.get("test_file") or BASE_DIR / "datasets" / "decaying_test.h5")
    with h5py.File(args.file, "r") as hdf:
        n_times = hdf[training.get("velocity_key", "velocity")].shape[1]
        generated = "layout" in hdf.attrs  # written by generate_decaying_turbulence.py
        periodic = str(hdf.attrs.get("boundary", "")) == "periodic"
        file_dx = float(hdf.attrs["dx"]) if "dx" in hdf.attrs else 1 / 512
        file_dy = float(hdf.attrs["dy"]) if "dy" in hdf.attrs else 1 / 512
    if training:
        # Older same-resolution checkpoints only have grid_downsample_factor.
        target_factor = int(training.get("target_downsample_factor", training.get("grid_downsample_factor", 1)))
        input_factor = int(training.get("input_downsample_factor", 1))
        swap = bool(training.get("swap_velocity_channels", False))
        dx, dy = float(training.get("dx", file_dx)), float(training.get("dy", file_dy))
        time_start = int(training.get("time_start", 0))
    else:
        input_factor = args.input_factor
        target_factor = args.target_factor if args.target_factor is not None else (1 if generated else 4)
        swap = not generated
        dx, dy = file_dx, file_dy
        time_start = 0 if generated else 50
    if args.time_start is not None:
        time_start = args.time_start
    frames = list(range(time_start, n_times, args.stride))
    if not frames:
        raise ValueError(f"{args.file} has {n_times} frames; none at or after frame {time_start}.")
    print(f"File: {args.file}; frames {frames[0]}..{frames[-1]} every {args.stride}; "
          f"input pooled {target_factor * input_factor}x, target pooled {target_factor}x")

    result = evaluate(model, args.file, series=args.series, frame_indices=frames,
                      input_factor=input_factor, target_factor=target_factor,
                      swap_velocity_channels=swap, dx=dx, dy=dy, device=device,
                      batch_size=args.batch_size, periodic=periodic)

    rows = [("bicubic", result["bicubic"]), ("fourier", result["fourier"])]
    rows += [("model", result["model"])] if "model" in result else []
    print(f"\n{'method':>10} {'rel_l2_velocity':>16} {'rel_l2_vorticity':>17} {'divergence_ratio':>17}")
    for name, m in rows:
        print(f"{name:>10} {m['rel_l2_velocity']:>16.4f} {m['rel_l2_vorticity']:>17.4f} {m['divergence_ratio']:>17.3g}")

    out_dir = args.out or (args.checkpoint.parent if args.checkpoint else BASE_DIR / "outputs")
    out_dir.mkdir(parents=True, exist_ok=True)
    # Scores on a file other than the run's own test file, or baselines at
    # another factor, get their own names so they never replace the standard ones.
    suffix = ""
    if training and args.file.resolve() != Path(training.get("test_file") or args.file).resolve():
        suffix = f"_{args.file.stem}"
    elif not training and (args.file.stem != "decaying_test" or input_factor != 4):
        suffix = f"_{args.file.stem}_x{input_factor}"
    metrics_csv = out_dir / f"evaluation{suffix}.csv"
    spectrum_csv = out_dir / f"energy_spectrum{suffix}.csv"
    with metrics_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["method", "rel_l2_velocity", "rel_l2_vorticity", "divergence_ratio"])
        for name, m in rows:
            writer.writerow([name, m["rel_l2_velocity"], m["rel_l2_vorticity"], m["divergence_ratio"]])
    with spectrum_csv.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        names = ["truth", "bicubic", "fourier"] + (["model"] if "model" in result else [])
        writer.writerow(["k"] + names)
        for k in range(len(result["spectrum_truth"])):
            writer.writerow([k] + [result[f"spectrum_{n}"][k] for n in names])
    print(f"\nSaved {metrics_csv} and {spectrum_csv}")


if __name__ == "__main__":
    main()
