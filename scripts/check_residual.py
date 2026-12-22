"""Measure how well the GROUND-TRUTH data satisfies the loss's vorticity equation.

The physics loss assumes unforced 2D incompressible flow:
    R = omega_t + u*omega_x + v*omega_y - nu*laplacian(omega) = 0.
If the data itself leaves a large R, no network can drive that loss term to
zero, and the loss needs a forcing term (or a different weight) first.

Uses the observed velocities directly (omega = v_x - u_y), with the same
second-order centered differences as losses/StreamfunctionLoss.py, after the
same average pooling that train.py uses. Needs only numpy and h5py.

Run from the StreamfuncCNN folder:
    python scripts/check_residual.py --file datasets/ns_incom_inhom_2d_512-0.h5
Options: --factor 4 --series 0 --stride 10 --dx 0.001953125 --dt 0.005 --nu 0.01
"""

from __future__ import annotations

import argparse

import h5py
import numpy as np


def pool(frames: np.ndarray, factor: int) -> np.ndarray:
    """Average-pool [T,H,W,C] spatial blocks, as train.py does."""
    if factor == 1:
        return frames
    t, h, w, c = frames.shape
    if h % factor or w % factor:
        raise ValueError(f"Grid {h}x{w} is not divisible by {factor}.")
    return frames.reshape(t, h // factor, factor, w // factor, factor, c).mean(axis=(2, 4))


def d_dx(f: np.ndarray, dx: float) -> np.ndarray:
    return (f[..., 1:-1, 2:] - f[..., 1:-1, :-2]) / (2 * dx)


def d_dy(f: np.ndarray, dy: float) -> np.ndarray:
    return (f[..., 2:, 1:-1] - f[..., :-2, 1:-1]) / (2 * dy)


def laplacian(f: np.ndarray, dx: float, dy: float) -> np.ndarray:
    c = f[..., 1:-1, 1:-1]
    return ((f[..., 1:-1, 2:] - 2 * c + f[..., 1:-1, :-2]) / dx**2
            + (f[..., 2:, 1:-1] - 2 * c + f[..., :-2, 1:-1]) / dy**2)


def crop(f: np.ndarray, n: int) -> np.ndarray:
    return f[..., n:-n, n:-n] if n else f


def rms(a: np.ndarray) -> float:
    return float(np.sqrt(np.mean(np.square(a, dtype=np.float64))))


def convention_check(frames, force, centers, index, args, dx, dy) -> None:
    """Try the four ways the stored arrays could map onto (x, y) and (u, v).

    The right convention makes the field divergence-free (u_x + v_y ~ 0) and
    lets omega_t be explained by advection, viscosity and forcing (R^2 ~ 1).
    The loss currently assumes "as stored": H=y, W=x, channel 0=u, channel 1=v.
    """
    cur = np.array([index[k] for k in centers])
    nxt = np.array([index[k + 1] for k in centers])
    prv = np.array([index[k - 1] for k in centers])
    b = args.border

    def inner(a):
        return a[..., b:a.shape[-2] - b, b:a.shape[-1] - b] if b else a

    options = {
        "as stored (H=y, ch0=u)": (False, False),
        "axes swapped (H=x)": (True, False),
        "channels swapped (ch0=v)": (False, True),
        "both swapped": (True, True),
    }
    print("\nConvention check (right one: small divergence ratio, R^2 near 1):")
    print(f"  {'convention':>26} {'rms(div)/rms(grad)':>19} {'fit R^2':>8} {'fitted nu':>10} {'a':>7} {'e':>7}")
    for label, (swap_axes, swap_channels) in options.items():
        f = np.swapaxes(frames, 1, 2) if swap_axes else frames
        u_f, v_f = (f[..., 1], f[..., 0]) if swap_channels else (f[..., 0], f[..., 1])
        div = d_dx(u_f, dx) + d_dy(v_f, dy)
        grad = np.sqrt(d_dx(u_f, dx) ** 2 + d_dy(v_f, dy) ** 2 + d_dy(u_f, dy) ** 2 + d_dx(v_f, dx) ** 2)
        div_ratio = rms(inner(div)) / max(rms(inner(grad)), 1e-30)
        omega = d_dx(v_f, dx) - d_dy(u_f, dy)
        omega_t = inner(crop((omega[nxt] - omega[prv]) / (2 * args.dt), 1)).ravel()
        adv = crop(u_f[cur], 2) * d_dx(omega[cur], dx) + crop(v_f[cur], 2) * d_dy(omega[cur], dy)
        cols = [inner(-adv).ravel(), inner(laplacian(omega[cur], dx, dy)).ravel()]
        if force is not None:
            fo = np.swapaxes(force, 0, 1) if swap_axes else force
            fu, fv = (fo[..., 1], fo[..., 0]) if swap_channels else (fo[..., 0], fo[..., 1])
            curl = crop(d_dx(fv, dx) - d_dy(fu, dy), 1)
            cols.append(inner(np.broadcast_to(curl[None], adv.shape)).ravel())
        design = np.stack(cols, axis=1)
        coef, *_ = np.linalg.lstsq(design, omega_t, rcond=None)
        r2 = 1 - np.sum((omega_t - design @ coef) ** 2) / np.sum((omega_t - omega_t.mean()) ** 2)
        e = coef[2] if len(coef) > 2 else float("nan")
        print(f"  {label:>26} {div_ratio:>19.3g} {r2:>8.3f} {coef[1]:>10.3g} {coef[0]:>7.3g} {e:>7.3g}")


def gap_sweep(args: argparse.Namespace) -> None:
    """Recompute the residual with omega_t = (omega[k+g] - omega[k-g]) / (2*g*dt).

    If the saved frames carry small frame-to-frame jitter, its share of omega_t
    falls like 1/g, so the ratio drops as g grows until truncation error of the
    wider time stencil takes over. If the ratio stays near 1 for every g, the
    mismatch is not temporal noise.
    """
    dx, dy = args.dx * args.factor, args.dy * args.factor
    gaps = [g for g in (1, 2, 4, 8, 16, 32) if g <= args.max_gap]
    with h5py.File(args.file, "r") as hdf:
        velocity = hdf[args.velocity_key]
        n_times = velocity.shape[1]
        g_max = max(gaps)
        # Start at frame 50 or later to stay clear of the start-up transient.
        centers = list(range(max(g_max, 50), n_times - g_max, 50))
        if not centers:
            raise ValueError(f"Need more than {2 * g_max} time steps for the gap sweep.")
        needed = sorted({k + s * g for k in centers for g in gaps for s in (-1, 1)} | set(centers))
        print(f"Reading {len(needed)} frames of series {args.series} ...", flush=True)
        frames = pool(velocity.astype("float32")[args.series, needed], args.factor).astype(np.float64)
        curl_f = None
        force = None
        if args.force_key in hdf:
            f_data = hdf[args.force_key]
            f = np.asarray(f_data[args.series] if f_data.ndim == 4 else f_data[:], np.float32)
            force = pool(f[None], args.factor)[0].astype(np.float64)
            curl_f = crop(d_dx(force[..., 1], dx) - d_dy(force[..., 0], dy), 1)
    index = {t: i for i, t in enumerate(needed)}
    u_all, v_all = frames[..., 0], frames[..., 1]
    convention_check(frames, force, centers, index, args, dx, dy)
    omega = d_dx(v_all, dx) - d_dy(u_all, dy)
    cur = np.array([index[k] for k in centers])
    b = args.border

    def inner(a: np.ndarray) -> np.ndarray:
        return a[..., b:a.shape[-2] - b, b:a.shape[-1] - b] if b else a

    u = crop(u_all[cur], 2)
    v = crop(v_all[cur], 2)
    advection = u * d_dx(omega[cur], dx) + v * d_dy(omega[cur], dy)
    viscous = -args.nu * laplacian(omega[cur], dx, dy)
    rhs = -(advection + viscous) + (0 if curl_f is None else curl_f[None])
    print(f"{len(centers)} centre times, border excluded: {b} cells, forcing "
          f"{'included' if curl_f is not None else 'not found'}")
    print(f"rms(advection)={rms(inner(advection)):.4g}  rms(-nu*lap)={rms(inner(viscous)):.4g}  "
          f"rms(rhs)={rms(inner(rhs)):.4g}")
    print(f"{'gap g':>6} {'g*dt':>8} {'rms(omega_t)':>13} {'rms(R)/rms(omega_t)':>20} {'corr(omega_t,rhs)':>18}")
    for g in gaps:
        nxt = np.array([index[k + g] for k in centers])
        prv = np.array([index[k - g] for k in centers])
        omega_t = crop((omega[nxt] - omega[prv]) / (2 * g * args.dt), 1)
        resid = omega_t - rhs
        ot, rr, rh = inner(omega_t), inner(resid), inner(rhs)
        corr = float(np.corrcoef(ot.ravel(), rh.ravel())[0, 1])
        print(f"{g:>6} {g * args.dt:>8.3f} {rms(ot):>13.4g} {rms(rr) / max(rms(ot), 1e-30):>20.3g} {corr:>18.3f}")

    # Which coefficients would make the data balance? Fit, at g=1,
    #   omega_t = a*(-advection) + c*laplacian(omega) + e*curl(f)
    # The unforced loss assumes a=1, c=nu, e=0; the forced equation has e=1.
    nxt = np.array([index[k + 1] for k in centers])
    prv = np.array([index[k - 1] for k in centers])
    omega_t = inner(crop((omega[nxt] - omega[prv]) / (2 * args.dt), 1)).ravel()
    columns = [inner(-advection).ravel(), inner(-viscous / args.nu).ravel()]
    names = ["a (advection, expect 1)", "c (viscosity nu, expect %g)" % args.nu]
    if curl_f is not None:
        columns.append(inner(np.broadcast_to(curl_f[None], advection.shape)).ravel())
        names.append("e (forcing, expect 1)")
    design = np.stack(columns, axis=1)
    coef, *_ = np.linalg.lstsq(design, omega_t, rcond=None)
    fitted = design @ coef
    r2 = 1 - np.sum((omega_t - fitted) ** 2) / np.sum((omega_t - omega_t.mean()) ** 2)
    print("\nLeast-squares fit of omega_t on the equation's terms (g=1):")
    for name, value in zip(names, coef):
        print(f"  {name:>30}: {value:.4g}")
    print(f"  {'R^2 of the fit':>30}: {r2:.3f}  (near 1: the equation holds with these coefficients)")


def early_times(args: argparse.Namespace) -> None:
    """rms(omega_t) for the first saved frames, to spot a start-up transient."""
    dx, dy = args.dx * args.factor, args.dy * args.factor
    with h5py.File(args.file, "r") as hdf:
        velocity = hdf[args.velocity_key]
        last = min(velocity.shape[1], 42)
        frames = pool(velocity.astype("float32")[args.series, :last], args.factor).astype(np.float64)
    omega = d_dx(frames[..., 1], dx) - d_dy(frames[..., 0], dy)
    print("\nEarly frames, omega_t = (omega[k+1] - omega[k-1]) / (2*dt):")
    for k in (1, 2, 3, 5, 10, 20, 40):
        if k + 1 < last:
            print(f"  k={k:>3}: rms(omega_t) = {rms((omega[k + 1] - omega[k - 1]) / (2 * args.dt)):.4g}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--file", required=True)
    parser.add_argument("--velocity-key", default="velocity")
    parser.add_argument("--time-key", default="t")
    parser.add_argument("--force-key", default="force")
    parser.add_argument("--gap-sweep", action="store_true",
                        help="Only run the time-gap sweep: omega_t from frames k-g, k+g.")
    parser.add_argument("--max-gap", type=int, default=32,
                        help="Largest time gap in the sweep; use 1 with --factor 1 to save memory.")
    parser.add_argument("--border", type=int, default=0,
                        help="Extra cells to exclude next to the domain edges.")
    parser.add_argument("--series", type=int, default=0)
    parser.add_argument("--factor", type=int, default=None,
                        help="Grid pooling factor (default 1 for generated files, else 4).")
    parser.add_argument("--stride", type=int, default=10, help="Check every Nth center time.")
    parser.add_argument("--dx", type=float, default=None, help="NATIVE x spacing (default: file attribute, else 1/512).")
    parser.add_argument("--dy", type=float, default=None, help="NATIVE y spacing (default: file attribute, else 1/512).")
    parser.add_argument("--dt", type=float, default=None, help="Default: file attribute, else 0.005.")
    parser.add_argument("--nu", type=float, default=None, help="Default: file attribute, else 0.01.")
    args = parser.parse_args()
    # Files from generate_decaying_turbulence.py carry their own dx, dy, dt, nu.
    with h5py.File(args.file, "r") as hdf:
        attrs = dict(hdf.attrs)
    for name, fallback in (("dx", 1 / 512), ("dy", 1 / 512), ("dt", 0.005), ("nu", 0.01)):
        if getattr(args, name) is None:
            setattr(args, name, float(attrs.get(name, fallback)))
    if args.factor is None:
        args.factor = 1 if "layout" in attrs else 4
    print(f"Using dx={args.dx:g}, dy={args.dy:g}, dt={args.dt:g}, nu={args.nu:g}, factor={args.factor}")

    if args.gap_sweep:
        early_times(args)
        gap_sweep(args)
        return
    dx, dy = args.dx * args.factor, args.dy * args.factor
    with h5py.File(args.file, "r") as hdf:
        print("Datasets in file:")
        hdf.visititems(lambda name, obj: print(f"  {name}: {obj.shape} {obj.dtype}")
                       if isinstance(obj, h5py.Dataset) else None)
        velocity = hdf[args.velocity_key]
        n_times = velocity.shape[1]
        centers = list(range(1, n_times - 1, args.stride))
        needed = sorted({k + o for k in centers for o in (-1, 0, 1)})
        frames = pool(velocity.astype("float32")[args.series, needed], args.factor)
        times = None
        if args.time_key in hdf:
            t_data = hdf[args.time_key]
            times = np.asarray(t_data[args.series] if t_data.ndim == 2 else t_data[:], np.float64)
        force = None
        if args.force_key in hdf:
            f_data = hdf[args.force_key]
            f = np.asarray(f_data[args.series] if f_data.ndim == 4 else f_data[:], np.float32)
            force = pool(f[None], args.factor)[0].astype(np.float64)  # [H,W,2]
    index = {t: i for i, t in enumerate(needed)}
    u_all, v_all = frames[..., 0].astype(np.float64), frames[..., 1].astype(np.float64)
    print(f"\nSeries {args.series}, grid {frames.shape[1]}x{frames.shape[2]} "
          f"(pooled {args.factor}x), dx={dx:g}, dy={dy:g}, {len(centers)} center times")

    # 1. Is dt right? Compare the file's own timestamps with --dt.
    if times is not None:
        steps = np.diff(times)
        print(f"\nTimestamps: t[0]={times[0]:g}, t[-1]={times[-1]:g}; saved-frame step "
              f"min={steps.min():.6g}, mean={steps.mean():.6g}, max={steps.max():.6g} (--dt={args.dt:g})")

    # Periodicity hint: is the jump across the domain edge like an interior step?
    edge_jump = rms(u_all[:, :, 0] - u_all[:, :, -1])
    interior_step = rms(np.diff(u_all, axis=2))
    print(f"u jump across x-edges: {edge_jump:.3g}  vs typical neighbour step: {interior_step:.3g}"
          f"  ({'looks periodic' if edge_jump < 1.5 * interior_step else 'probably NOT periodic'})")

    prev = np.array([index[k - 1] for k in centers])
    cur = np.array([index[k] for k in centers])
    nxt = np.array([index[k + 1] for k in centers])

    def terms(u_f: np.ndarray, v_f: np.ndarray) -> dict[str, np.ndarray]:
        """All terms on the same region: rows/cols 2:-2 of the pooled grid."""
        omega = d_dx(v_f, dx) - d_dy(u_f, dy)  # rows/cols 1:-1
        return {
            "omega_all": omega,
            "u": crop(u_f[cur], 2), "v": crop(v_f[cur], 2),
            "omega": crop(omega[cur], 1),
            "omega_t": crop((omega[nxt] - omega[prev]) / (2 * args.dt), 1),
            "advection": crop(u_f[cur], 2) * d_dx(omega[cur], dx)
                         + crop(v_f[cur], 2) * d_dy(omega[cur], dy),
            "-nu*lap(omega)": -args.nu * laplacian(omega[cur], dx, dy),
        }

    base = terms(u_all, v_all)
    residual = base["omega_t"] + base["advection"] + base["-nu*lap(omega)"]
    print("\nRMS of each term (data, not the model):")
    for name in ("u", "v", "omega", "omega_t", "advection", "-nu*lap(omega)"):
        print(f"  {name:>15}: {rms(base[name]):.4g}")
    print(f"  {'residual R':>15}: {rms(residual):.4g}")
    ratio = rms(residual) / max(rms(base["omega_t"]), 1e-30)
    print(f"\nrms(R) / rms(omega_t) = {ratio:.3g}")
    print("Near 0: the data obeys the unforced equation on this grid. "
          "Order 1 or more: forcing or resolution error dominates, so fix the loss first.")

    print("\n--- Diagnostics ---")
    # 2. Forcing: omega_t + adv - nu*lap(omega) = curl(f) = f_y,x - f_x,y.
    rhs = -(base["advection"] + base["-nu*lap(omega)"])
    if force is not None:
        curl_f = crop(d_dx(force[..., 1], dx) - d_dy(force[..., 0], dy), 1)
        forced = residual - curl_f[None]
        print(f"rms(curl f) = {rms(curl_f):.4g}; with forcing, rms(R - curl f) / rms(omega_t) = "
              f"{rms(forced) / rms(base['omega_t']):.3g}")
        rhs = rhs + curl_f[None]
    # 3. Best-fit scale: omega_t ~ s * (rhs). s ~ 1 means balanced; s far from 1
    #    suggests a wrong dt (true dt = dt * s) or wrong units.
    s_fit = float(np.sum(base["omega_t"] * rhs) / max(np.sum(rhs * rhs), 1e-30))
    corr = float(np.corrcoef(base["omega_t"].ravel(), rhs.ravel())[0, 1])
    print(f"omega_t vs right-hand side: correlation = {corr:.3f}, best-fit scale s = {s_fit:.4g}")
    # 4. Is the time series smooth at this dt? Second difference vs first difference.
    om = base["omega_all"]
    second = rms(om[nxt] - 2 * om[cur] + om[prev])
    first = rms(om[nxt] - om[prev]) / 2
    print(f"time smoothness: rms(2nd difference) / rms(1st difference) = {second / max(first, 1e-30):.3g}"
          "  (<< 1 smooth; ~2 means frames look uncorrelated in time)")
    step_corr = float(np.corrcoef(om[cur].ravel(), om[nxt].ravel())[0, 1])
    print(f"correlation of omega between consecutive saved frames = {step_corr:.4f}")
    # 5. Axis convention: what if H is x and W is y?
    swapped = terms(np.swapaxes(v_all, 1, 2), np.swapaxes(u_all, 1, 2))
    r_sw = swapped["omega_t"] + swapped["advection"] + swapped["-nu*lap(omega)"]
    print(f"if the grid axes were swapped (H=x): rms(R) / rms(omega_t) = "
          f"{rms(r_sw) / max(rms(swapped['omega_t']), 1e-30):.3g}")

if __name__ == "__main__":
    main()
