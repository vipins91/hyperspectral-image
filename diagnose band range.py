"""
diagnose_band_range.py

Answers the honest open question: is the model avoiding bands ~91-220
because they're genuinely low-signal (common for raw, uncorrected Indian
Pines -- water absorption regions), or because the redundancy/utility
mechanism just isn't pushing into that range?

Prints, per band:
  - raw signal variance (a band with near-zero variance carries almost
    no information regardless of any model)
  - the model's own per-band reconstruction error and utility score

Usage:
    python diagnose_band_range.py
"""

import numpy as np
import torch
import scipy.io as sio

import train_dtfu as td
from utils import data
from utils.band_selection import UncertaintyGuidedBandSelector
from dataset_config import get_config, verify_shapes


def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = get_config()

    Original_Img = sio.loadmat(cfg["cube_path"])[cfg["cube_key"]]
    total_bands = Original_Img.shape[2]

    # --- raw signal check, no model involved ---
    raw_variance = Original_Img.reshape(-1, total_bands).var(axis=0)
    print(f"{'Band':<8}{'Raw variance':<18}")
    low_variance_bands = []
    for b in range(total_bands):
        if raw_variance[b] < 0.01 * raw_variance.max():
            low_variance_bands.append(b + 1)
    print(f"Bands with raw variance < 1% of the max variance band "
          f"(near-flat, low-information regardless of any model): {low_variance_bands}")

    # --- model's own utility, using your last trained checkpoint's
    # architecture (retrains briefly if you don't already have a saved
    # model -- adjust to load your actual checkpoint if you saved one) ---
    new_l = []
    for k in range(total_bands):
        l = []
        for i in range(Original_Img.shape[0]):
            for j in range(Original_Img.shape[1]):
                l.append(Original_Img[i][j][k])
        new_l.append(l)
    X = np.array(new_l)
    X = (X - X.min(axis=0)) / (X.max(axis=0) - X.min(axis=0))
    y = sio.loadmat(cfg["gt_path"])[cfg["gt_key"]].reshape(X.shape[1])
    dataset = data.load_data(X, y)

    verify_shapes(X, dataset.x.shape)

    final_out, _, _ = td.train_dtfu(
        dataset, X.shape[1], 64, 1e-4, 10, 40, 1000, 0.8,
        min_bands=30, max_bands=60,
        redundancy_weight=0.8, redundancy_iters=3, redundancy_alpha_init=1.0,
        recon_loss_path="diag_reconstruction_loss.csv",
        selected_bands_path="diag_selected_bands.txt",
        save_every=40, hard_stop_epoch=None, device=device,
    )

    utility = final_out["utility"].detach().cpu().numpy()
    per_band_error = final_out["per_band_error"].detach().cpu().numpy()

    print(f"\n{'Band':<8}{'Utility':<14}{'Recon. error':<16}{'Raw variance':<16}")
    for b in range(total_bands):
        print(f"{b+1:<8}{utility[b]:<14.4f}{per_band_error[b]:<16.6f}{raw_variance[b]:<16.4f}")

    print(f"\nMean utility, bands 1-90:   {utility[:90].mean():.4f}")
    print(f"Mean utility, bands 91-220: {utility[90:].mean():.4f}")
    if utility[90:].mean() < 0.5 * utility[:90].mean():
        print("Bands 91-220 have substantially lower utility -- the model's "
              "avoidance of that range looks like a genuine data-driven signal, "
              "not an artifact.")
    else:
        print("Utility is comparable across both ranges -- the cutoff near band "
              "90 is more likely a selection-mechanism artifact than a real "
              "signal difference. Worth pushing redundancy_weight higher or "
              "extending training.")


if __name__ == "__main__":
    main()