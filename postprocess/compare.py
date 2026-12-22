import sys
import h5py
import numpy as np
import matplotlib.pyplot as plt

run, flow, frame = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])

with h5py.File("datasets/decaying_test.h5") as f:
    true = f["velocity"][flow, frame].astype(float)
with h5py.File(f"{run}/predicted_flowdata.h5") as f:
    pred = f["velocity_pred"][flow, frame].astype(float)
    dx = float(f.attrs["dx"])

n = true.shape[0]
small = true.reshape(n // 4, 4, n // 4, 4, 2).mean((1, 3))

def speed(w):
    return np.hypot(w[..., 0], w[..., 1])

def vorticity(w, h):
    return np.gradient(w[..., 1], h, axis=1) - np.gradient(w[..., 0], h, axis=0)

error = np.linalg.norm(pred - true) / np.linalg.norm(true)
rows = [
    ("Speed", speed(small), speed(true), speed(pred), speed(pred - true), "viridis"),
    ("Vorticity", vorticity(small, 4 * dx), vorticity(true, dx), vorticity(pred, dx),
     vorticity(pred - true, dx), "RdBu_r"),
]
fig, axes = plt.subplots(2, 4, figsize=(17, 8), constrained_layout=True)
for ax_row, (name, a, b, c, d, cmap) in zip(axes, rows):
    top = np.abs(b).max()
    low = 0 if name == "Speed" else -top
    for ax, field, title in zip(ax_row, (a, b, c), ("input 32x32", "original", "prediction")):
        image = ax.imshow(field, origin="lower", cmap=cmap, vmin=low, vmax=top)
        ax.set_title(f"{name}: {title}")
    fig.colorbar(image, ax=ax_row[:3])
    image = ax_row[3].imshow(np.abs(d), origin="lower", cmap="magma")
    ax_row[3].set_title(f"{name}: size of error")
    fig.colorbar(image, ax=ax_row[3])
fig.suptitle(f"Flow {flow}, frame {frame}: velocity error {100 * error:.2f}%")
fig.savefig(f"{run}/compare_flow{flow}_frame{frame}.png", dpi=150)
plt.show()