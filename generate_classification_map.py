import numpy as np
import scipy.io as sio
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

from dataset_config import get_config, ACTIVE_DATASET
from extract_selected_bands import parse_selected_bands

CLASS_COLORS = [
    "#000000", "#3388BB", "#EE6666", "#88CC55", "#FFBB33", "#9977CC",
    "#33BBAA", "#EE99CC", "#AA6633", "#66AAFF", "#CCCC33", "#FF6699",
    "#66CC99", "#CC8844", "#5566DD", "#99DD33", "#DD3355", "#33DDCC",
]

cfg = get_config()
cube = sio.loadmat(cfg["cube_path"])[cfg["cube_key"]]
gt = sio.loadmat(cfg["gt_path"])[cfg["gt_key"]]
total_bands = cube.shape[2]

_, selected_bands = parse_selected_bands("selected_bands_live.txt")

full_band_choices = [
    int(total_bands * 0.25), int(total_bands * 0.5), int(total_bands * 0.75)
]
selected_band_choices = selected_bands[:3]

num_classes = int(gt.max())
cmap = ListedColormap(CLASS_COLORS[: num_classes + 1])
gt_rgb = cmap(gt / num_classes)[:, :, :3]

fig, axes = plt.subplots(3, 3, figsize=(9, 9))

for col, ch_name in enumerate(["R", "G", "B"]):
    axes[0, col].imshow(gt_rgb[:, :, col], cmap="gray")
    axes[0, col].set_title(ch_name)
    axes[0, col].axis("off")

for col, band in enumerate(full_band_choices):
    axes[1, col].imshow(cube[:, :, band - 1], cmap="gray")
    axes[1, col].set_title(f"Band {band}")
    axes[1, col].axis("off")

for col, band in enumerate(selected_band_choices):
    axes[2, col].imshow(cube[:, :, band - 1], cmap="gray")
    axes[2, col].set_title(f"Band {band}")
    axes[2, col].axis("off")

plt.tight_layout()
out_path = f"band_comparison_grid_{ACTIVE_DATASET}.png"
plt.savefig(out_path, dpi=200, bbox_inches="tight")
plt.close()
print(f"Saved to '{out_path}'.")