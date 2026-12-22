"""Generate unforced, incompressible 2D decaying turbulence for training.

Solves the vorticity equation on a periodic square [0, L)^2 with no forcing,

    omega_t + u * omega_x + v * omega_y = nu * laplacian(omega),
    u = psi_y,  v = -psi_x,  omega = -laplacian(psi),

with a pseudo-spectral method: FFTs in space, 2/3-rule dealiasing, and a
4th-order Runge-Kutta step with an exact integrating factor for the viscous
term. Each series starts from random vortices with energy spectrum
E(k) ~ k^4 exp(-2 (k/k0)^2), scaled to RMS velocity 1, and is run for
--spinup time units (not saved) so the flow develops before recording.

Output HDF5 (the layout scripts/train.py reads, with H = y and W = x, so the
velocity channels do NOT need swapping):
    velocity  [series, time, H, W, 2]  float32, channels (u, v)
    t         [time]                   float64 (recording starts at t = 0)
    attrs     dx, dy, dt (time between saved frames), nu, L, k0, seed, ...

Run from the StreamfuncCNN folder (GPU used when available):
    python -m scripts.generate_decaying_turbulence --out datasets/decaying_train.h5 --series 16 --seed 0
    python -m scripts.generate_decaying_turbulence --out datasets/decaying_val.h5   --series 4  --seed 1
    python -m scripts.generate_decaying_turbulence --out datasets/decaying_test.h5  --series 4  --seed 2
Training, validation (checkpoint selection) and test (evaluate.py, predict.py)
files use different seeds so they never share an initial condition.

Defaults: solved on a 256x256 grid and saved block-averaged to 128x128 (the
training target, so train.py needs no further pooling), L = 1, nu = 3e-4,
initial peak k0 = 6, 500 frames every 0.005 after a 0.5 spin-up. One series is
500 x 128 x 128 x 2 float32 = 66 MB. These settings give enough small-scale
structure that 4x Fourier upsampling of the 32x32 input misses ~6% of the
velocity at first (decaying to ~1% by t = 2). The saved 128x128 fields satisfy
the vorticity equation with second-order finite differences to
rms(R)/rms(omega_t) ~ 0.07-0.15 (the PDEBench file gives ~0.9). For smoother
data and a tighter fit use --nu 1e-3 --k0 4 --solve-n 128.
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

import h5py
import numpy as np
import torch


class SpectralSolver:
    """Batched 2D vorticity solver; every operation acts on [S, N, N] fields."""

    def __init__(self, n: int, length: float, nu: float, device: torch.device, dtype: torch.dtype) -> None:
        self.n, self.length, self.nu = n, length, nu
        self.device, self.dtype = device, dtype
        k = 2 * math.pi / length
        ky = torch.fft.fftfreq(n, d=1.0 / n, device=device, dtype=dtype) * k   # rows: y
        kx = torch.fft.rfftfreq(n, d=1.0 / n, device=device, dtype=dtype) * k  # cols: x
        self.ky, self.kx = ky[:, None], kx[None, :]
        self.k2 = self.kx ** 2 + self.ky ** 2
        self.inv_k2 = torch.where(self.k2 > 0, 1.0 / self.k2, torch.zeros_like(self.k2))
        cutoff = (2.0 / 3.0) * (n // 2) * k
        self.dealias = ((self.kx.abs() < cutoff) & (self.ky.abs() < cutoff)).to(dtype)

    def velocity(self, w_hat: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        psi_hat = w_hat * self.inv_k2
        u = torch.fft.irfft2(1j * self.ky * psi_hat, s=(self.n, self.n))
        v = torch.fft.irfft2(-1j * self.kx * psi_hat, s=(self.n, self.n))
        return u, v

    def nonlinear(self, w_hat: torch.Tensor) -> torch.Tensor:
        """-(u omega_x + v omega_y) in spectral space, dealiased."""
        u, v = self.velocity(w_hat)
        w_x = torch.fft.irfft2(1j * self.kx * w_hat, s=(self.n, self.n))
        w_y = torch.fft.irfft2(1j * self.ky * w_hat, s=(self.n, self.n))
        return -torch.fft.rfft2(u * w_x + v * w_y) * self.dealias

    def step(self, w_hat: torch.Tensor, h: float) -> torch.Tensor:
        """One integrating-factor RK4 step of size h (viscosity treated exactly)."""
        e = torch.exp(-self.nu * self.k2 * h)
        e2 = torch.exp(-self.nu * self.k2 * h / 2)
        a = h * self.nonlinear(w_hat)
        b = h * self.nonlinear(e2 * (w_hat + a / 2))
        c = h * self.nonlinear(e2 * w_hat + b / 2)
        d = h * self.nonlinear(e * w_hat + e2 * c)
        return e * w_hat + (e * a + 2 * e2 * (b + c) + d) / 6

    def random_vorticity(self, series: int, k0: float, generator: torch.Generator) -> torch.Tensor:
        """Random-phase vorticity with E(k) ~ k^4 exp(-2 (k/k0)^2), RMS velocity 1."""
        noise = torch.randn(series, self.n, self.n, generator=generator, dtype=self.dtype).to(self.device)
        k = torch.sqrt(self.k2) / (2 * math.pi / self.length)  # integer-like wavenumber
        # Shell energy E(k) ~ k |u_hat|^2 = |omega_hat|^2 / k, so |omega_hat| ~ sqrt(k E(k)).
        amplitude = torch.sqrt(k * k ** 4 * torch.exp(-2 * (k / k0) ** 2))
        w_hat = torch.fft.rfft2(noise) * amplitude * self.dealias
        w_hat[..., 0, 0] = 0
        u, v = self.velocity(w_hat)
        rms = torch.sqrt((u ** 2 + v ** 2).mean(dim=(-2, -1), keepdim=True) / 2)
        return w_hat / rms

    def stable_step(self, w_hat: torch.Tensor, cfl: float) -> float:
        u, v = self.velocity(w_hat)
        umax = float(torch.maximum(u.abs().max(), v.abs().max()))
        return cfl * (self.length / self.n) / max(umax, 1e-12)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--out", type=Path, required=True, help="Output HDF5 path (must not exist).")
    parser.add_argument("--series", type=int, default=16, help="Independent runs (different initial vortices).")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--n", type=int, default=128, help="Saved grid points per side.")
    parser.add_argument("--solve-n", type=int, default=256,
                        help="Solver grid; a multiple of --n. Saved fields are block averages onto --n.")
    parser.add_argument("--length", type=float, default=1.0, help="Domain side L; dx = L / n.")
    parser.add_argument("--nu", type=float, default=3e-4, help="Kinematic viscosity.")
    parser.add_argument("--k0", type=float, default=6.0, help="Peak wavenumber of the initial spectrum.")
    parser.add_argument("--frames", type=int, default=500, help="Saved frames per series.")
    parser.add_argument("--save-dt", type=float, default=0.005, help="Time between saved frames.")
    parser.add_argument("--spinup", type=float, default=0.5, help="Time simulated before recording.")
    parser.add_argument("--cfl", type=float, default=0.5)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--float32", action="store_true", help="Faster on consumer GPUs; default float64.")
    args = parser.parse_args()

    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu") if args.device == "auto" else args.device)
    dtype = torch.float32 if args.float32 else torch.float64
    if args.solve_n % args.n:
        raise ValueError("--solve-n must be a multiple of --n.")
    pool = args.solve_n // args.n
    solver = SpectralSolver(args.solve_n, args.length, args.nu, device, dtype)
    generator = torch.Generator().manual_seed(args.seed)
    w_hat = solver.random_vorticity(args.series, args.k0, generator)

    def advance(w_hat: torch.Tensor, duration: float) -> torch.Tensor:
        """Advance exactly `duration` with equal substeps below the CFL limit."""
        if duration <= 0:
            return w_hat
        steps = max(1, math.ceil(duration / solver.stable_step(w_hat, args.cfl)))
        h = duration / steps
        for _ in range(steps):
            w_hat = solver.step(w_hat, h)
        return w_hat

    dx = args.length / args.n
    print(f"Device {device}, {dtype}; solved on {args.solve_n}^2, saved on {args.n}^2 (dx={dx:g}), nu={args.nu:g}, "
          f"{args.series} series x {args.frames} frames every {args.save_dt:g}", flush=True)
    start = time.time()
    w_hat = advance(w_hat, args.spinup)
    print(f"Spin-up to t={args.spinup:g} done in {time.time() - start:.0f} s", flush=True)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with h5py.File(args.out, "x") as hdf:
        hdf.attrs.update(
            dx=dx, dy=dx, dt=args.save_dt, nu=args.nu, L=args.length, k0=args.k0, seed=args.seed,
            spinup=args.spinup, forcing="none", boundary="periodic", solve_n=args.solve_n,
            saved_as=f"block averages of the {args.solve_n}^2 solution onto {args.n}^2",
            layout="velocity[series, time, y, x, (u, v)]; H = y, W = x; no channel swap needed",
            equation="omega_t + u omega_x + v omega_y = nu lap(omega); u = psi_y, v = -psi_x",
            solver="pseudo-spectral, 2/3 dealiasing, integrating-factor RK4",
        )
        hdf.create_dataset("t", data=np.arange(args.frames) * args.save_dt)
        velocity = hdf.create_dataset(
            "velocity", shape=(args.series, args.frames, args.n, args.n, 2), dtype="float32",
            chunks=(1, 1, args.n, args.n, 2),
        )
        for frame in range(args.frames):
            if frame:
                w_hat = advance(w_hat, args.save_dt)
            u, v = solver.velocity(w_hat)
            saved = torch.stack((u, v), dim=1)
            if pool > 1:
                saved = torch.nn.functional.avg_pool2d(saved, pool)
            velocity[:, frame] = saved.permute(0, 2, 3, 1).float().cpu().numpy()
            if frame % 50 == 0 or frame == args.frames - 1:
                rms = float(torch.sqrt((u ** 2 + v ** 2).mean() / 2))
                print(f"frame {frame:4d}/{args.frames}  t={frame * args.save_dt:.3f}  "
                      f"RMS velocity {rms:.4f}  ({time.time() - start:.0f} s)", flush=True)
            if not torch.isfinite(u).all():
                raise FloatingPointError("Solution blew up; lower --cfl or raise --nu.")
    print(f"Saved {args.out}")


if __name__ == "__main__":
    main()
