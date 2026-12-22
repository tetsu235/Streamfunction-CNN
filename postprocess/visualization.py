"""Plot one predicted frame. Run from the StreamfuncCNN folder:
    python postprocess/visualization.py
"""

from pathlib import Path

from visualization_hdf5 import visualize_hdf5_flow

BASE_DIR = Path(__file__).resolve().parent.parent

visualize_hdf5_flow(
    BASE_DIR / "outputs" / "predicted_flowdata.h5",
    sample=0,
    time_index=50,
    velocity_key="velocity_pred",
)
