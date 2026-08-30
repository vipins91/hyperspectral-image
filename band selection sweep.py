"""
band_selection_sweep.py

Produces a table in the SAME format as your reference paper's results:

    num_bands:5,[...]
    num_bands:10,[...]
    num_bands:15,[...]
    ...

Reference tables like this are almost always produced by running band
selection SEPARATELY for each target count (e.g. a clustering method that
partitions the spectrum into K clusters and picks one representative per
cluster) -- that's WHY each K's band list in the reference is not a
superset of the previous one (K=5's bands don't even appear in K=10's
list). Our uncertainty-guided selector is a single joint mechanism rather
than a per-K clustering step, so to produce a directly comparable table
we do the same thing structurally: force min_bands == max_bands == K and
retrain for each target K in the list.

This does NOT change the central mechanism (uncertainty calibration,
redundancy operator, etc.) -- it just runs it once per K, the same
model, same losses, same code.

Usage:
    python band_selection_sweep.py
"""

import torch
import scipy.io as sio
import numpy as np

import train_dtfu as td  # reuses train_dtfu(), dataset loading pattern, model
from utils import data


TARGET_K_VALUES = [5, 10, 15, 20, 25, 30, 35, 40, 45, 50]
# NOTE: these specific values were chosen to match the Indian Pines
# (220-band) reference table from your base paper. If ACTIVE_DATASET in
# dataset_config.py is switched to Pavia University (103 bands), K=50
# would be ~49% of all bands rather than the ~23% it represents for
# Indian Pines -- consider scaling this list proportionally to the new
# dataset's band count if you run the sweep on a different dataset.

# Fewer epochs per run than a single full training run, since we're now
# training TARGET_K_VALUES separate models -- keeps total sweep time
# reasonable. Raise this if individual K results look under-trained
# (check each run's reconstruction_loss.csv).
EPOCHS_PER_RUN = 40


def load_dataset():
    from dataset_config import get_config, verify_shapes
    cfg = get_config()
    Original_Img = sio.loadmat(cfg["cube_path"])[cfg["cube_key"]]

    new_l = []
    for k in range(Original_Img.shape[2]):
        l = []
        for i in range(Original_Img.shape[0]):
            for j in range(Original_Img.shape[1]):
                l.append(Original_Img[i][j][k])
        new_l.append(l)
    X = np.array(new_l)

    X_min = X.min(axis=0)
    X_max = X.max(axis=0)
    X = (X - X_min) / (X_max - X_min)

    y = sio.loadmat(cfg["gt_path"])[cfg["gt_key"]]
    y = y.reshape(X.shape[1])

    dataset = data.load_data(X, y)
    verify_shapes(X, dataset.x.shape)
    return dataset, X.shape[1]


def run_sweep():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dataset, n_input = load_dataset()

    k = 10
    lr = 1e-4
    n_z = 64
    mu = 0.8
    lamb_da = 1000

    results = {}

    for target_k in TARGET_K_VALUES:
        print(f"\n{'='*60}\n[sweep] Training for target K = {target_k}\n{'='*60}")

        final_out, losses, recon_losses = td.train_dtfu(
            dataset, n_input, n_z, lr, k, EPOCHS_PER_RUN, lamb_da, mu,
            min_bands=target_k, max_bands=target_k,  # force exact K
            beta_calibration=1.0, beta_selection=1.0,
            sparsity_weight=0.5,
            redundancy_weight=0.8, redundancy_iters=3,
            redundancy_alpha_init=1.0,
            recon_loss_path=f"reconstruction_loss_K{target_k}.csv",
            selected_bands_path=f"selected_bands_K{target_k}.txt",
            save_every=EPOCHS_PER_RUN,  # only need the final snapshot per run
            warmup_epochs=8, grad_clip_norm=5.0,
            use_lr_scheduler=True, min_lr_ratio=0.01,
            hard_stop_epoch=None, check_grad_every=10,
            device=device,
        )

        hard_mask = final_out["hard_mask"].detach().cpu().numpy()
        selected_bands = sorted([i + 1 for i, m in enumerate(hard_mask) if m > 0.5])
        results[target_k] = selected_bands
        print(f"[sweep] K={target_k} actual selection ({len(selected_bands)} bands): {selected_bands}")

    print(f"\n{'='*60}\n[sweep] FINAL TABLE (same format as reference)\n{'='*60}")
    with open("band_selection_table.txt", "w") as f:
        for target_k in TARGET_K_VALUES:
            line = f"num_bands:{len(results[target_k])},{results[target_k]}"
            print(line)
            f.write(line + "\n")

    print("\nSaved to 'band_selection_table.txt'.")
    return results


if __name__ == "__main__":
    run_sweep()