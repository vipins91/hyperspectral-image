import os
# NOTE: previously forced to "1", which serializes every matmul onto a
# single CPU core -- likely the single biggest cause of slow epochs if
# this is running without a GPU. Left unset here so PyTorch/MKL use all
# available cores by default; see the torch.set_num_threads() call below
# for an explicit override if needed.

import numpy as np
import torch
import scipy.io as sio
from models import DEHF
from utils import data
import torch.nn.functional as F
from torch.optim import Adam
from utils.band_selection import uncertainty_calibration_loss, band_selection_loss
import matplotlib
matplotlib.use("Agg")  # 不需要交互式显示

import matplotlib.pyplot as plt


plt.rcParams['font.family'] = 'Times New Roman'

# NEW: if running on CPU, explicitly use all available cores for the
# dense matmuls in GNNLayer/LearnableGraphConstructor (this is the same
# axis the old OMP_NUM_THREADS=1 was restricting, just done through
# torch directly instead of the environment variable).
if not torch.cuda.is_available():
    torch.set_num_threads(os.cpu_count())


def check_gradients(model):
    """
    Checks if any of the gradients are NaN, Inf
    """
    for param in model.parameters():
        if param.grad is not None:
            if torch.isnan(param.grad).any():
                print(f"NaN detected in gradient for parameter {param}")
            if torch.isinf(param.grad).any():
                print(f"Inf detected in gradient for parameter {param}")


def train_dtfu(dataset, n_input, n_z, lr, k, epoches, lamb_da, mu,
               min_bands=5, max_bands=None,
               beta_calibration=1.0, beta_selection=1.0, sparsity_weight=0.3,
               redundancy_weight=0.2, redundancy_iters=3, redundancy_alpha_init=1.0,
               stratified=True, num_bins=10,
               beta_smoothness_ablation=0.0,
               recon_loss_path="reconstruction_loss.csv",
               selected_bands_path="selected_bands_live.txt",
               save_every=5,
               warmup_epochs=14, grad_clip_norm=5.0,
               use_lr_scheduler=True, min_lr_ratio=0.01,
               hard_stop_epoch=55, check_grad_every=10,
               device=None):
    """
    Trains DEHF.DTFU end-to-end. Central paper mechanism:
    uncertainty-calibrated adaptive band selection without a predefined K,
    now with graph-propagated redundancy-aware selection (same shared
    uncertainty signal, no external MI/DPP machinery).

    lamb_da                  : reconstruction loss weight (as before)
    beta_calibration          : weight of uncertainty_calibration_loss
                                (THE central loss -- ties predicted sigma
                                to the model's own observed error)
    beta_selection             : weight of band_selection_loss (fidelity
                                vs. compactness vs. redundancy, driven by
                                graph-native utility -- no external MP score)
    sparsity_weight            : fidelity vs. compactness trade-off inside
                                band_selection_loss (higher -> fewer bands)
    redundancy_weight          : NEW. weight of the pairwise redundancy
                                term inside band_selection_loss (higher ->
                                more strongly discourages selecting bands
                                that are confidently redundant in the
                                learned graph)
    redundancy_iters           : NEW. number of fixed-point refinement
                                steps the selector runs to propagate
                                redundancy pressure through the graph
                                before the final mask is read off (0
                                disables it -- ablation / backward compat)
    beta_smoothness_ablation  : OFF by default (0.0). Only enable for an
                                ablation study ("does a hand-designed
                                graph smoothness term still help, or is
                                the uncertainty mechanism enough on its
                                own?"). See utils/graph_construction.py
                                :func:`graph_smoothness_loss`.
    recon_loss_path            : NEW. per-epoch reconstruction loss is
                                appended and flushed to this CSV file on
                                EVERY epoch (not just at the end), so if
                                the process is killed, crashes, or is
                                interrupted mid-run, every epoch
                                completed so far is already safely on
                                disk.
    selected_bands_path        : NEW. the current band-selection decision
                                (hard_mask / K) is overwritten to this
                                file every `save_every` epochs, so a
                                usable band selection is always available
                                on disk even if training never reaches
                                the final epoch.
    save_every                  : NEW. how often (in epochs) to refresh
                                selected_bands_path. Default 5 -- every
                                epoch is not necessary for crash-safety
                                purposes (losing at most a few epochs'
                                worth of selection on an early exit is a
                                reasonable trade for less per-epoch I/O
                                overhead). Set to 1 to snapshot every
                                epoch, matching the previous behaviour.
    warmup_epochs               : NEW. beta_calibration, beta_selection
                                (and therefore the redundancy term inside
                                it) are linearly ramped from 0 to their
                                full weight over this many epochs.
                                Without this, all three losses fight for
                                the same parameters from epoch 0, which
                                is a common cause of the total loss
                                stalling or wobbling mid-training instead
                                of decreasing smoothly. Set to 0 to
                                disable (old behaviour).
    grad_clip_norm               : NEW. max gradient norm passed to
                                torch.nn.utils.clip_grad_norm_ every step.
                                lamb_da=1000 makes the reconstruction
                                term's gradient large; without clipping,
                                an occasional spike can knock the
                                optimizer into a worse region it then has
                                to climb back out of. Set to None to
                                disable.
    use_lr_scheduler             : NEW. if True, applies cosine-annealed
                                LR decay over `epoches`, so step size
                                shrinks as training approaches
                                convergence instead of overshooting late.
    min_lr_ratio                 : NEW. cosine decay floor, as a fraction
                                of the initial `lr` (e.g. 0.01 = decays
                                down to 1% of the starting LR).
    hard_stop_epoch               : NEW. training terminates cleanly
                                (final eval pass + save, same as normal
                                completion) once this epoch is reached,
                                even if `epoches` is set higher. Use this
                                to cap wall-clock time without editing
                                `epoches` itself. Set to None to disable.
    check_grad_every              : NEW. check_gradients() scans every
                                parameter's gradient for NaN/Inf every
                                call -- useful for catching instability
                                early, wasteful to run on every single
                                epoch once training is stable. Runs on
                                epoch 0 and then every `check_grad_every`
                                epochs. Set to 1 for the old every-epoch
                                behaviour.
    """
    # FIX: was previously reading a bare `device` variable that only
    # existed as a global set in the __main__ block below -- fragile,
    # and broke if this function was ever called from another script.
    # Now resolved as a real local variable, with a sensible default.
    if device is None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    num = dataset.x.shape[0]
    model = DEHF.DTFU(512, 256, 128, 128, 256, 512,
                      n_input=n_input,
                      n_z=n_z,
                      k=k, num_bands=num, mu=mu,
                      min_bands=min_bands, max_bands=max_bands,
                      redundancy_iters=redundancy_iters,
                      redundancy_alpha_init=redundancy_alpha_init,
                      stratified=stratified, num_bins=num_bins).to(device)
    print(model)

    optimizer = Adam(model.parameters(), lr=lr)

    # NEW: cosine LR decay -- smaller steps as training approaches
    # convergence, instead of a fixed LR that can keep the loss
    # oscillating around a minimum late in training.
    scheduler = None
    if use_lr_scheduler:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
            optimizer, T_max=epoches, eta_min=lr * min_lr_ratio
        )

    # No external handcrafted graph, no offline MP-score computation, no
    # external redundancy/MI matrix either -- DEHF.DTFU builds every
    # graph internally and decides band retention/cardinality/mutual
    # non-redundancy as part of the same forward pass.
    data_t = torch.Tensor(dataset.x).to(device)

    print("completed!")

    def write_selected_bands_snapshot(out_dict, epoch_num, status):
        """
        Overwrites selected_bands_path with the CURRENT band-selection
        decision. Called every `save_every` epochs (cheap -- reuses the
        `out` dict already computed this epoch, no extra forward pass)
        so a usable selection is on disk at all times, not only after
        the full run completes.
        """
        hard_mask_now = out_dict["hard_mask"].detach().cpu().numpy()
        bands_now = sorted([i + 1 for i, m in enumerate(hard_mask_now) if m > 0.5])
        with open(selected_bands_path, "w") as bf:
            bf.write(f"status: {status}\n")
            bf.write(f"epoch: {epoch_num}\n")
            bf.write(f"num_bands (learned, uncertainty-calibrated): {out_dict['K']}, {bands_now}\n")
            bf.write(f"redundancy_alpha (learned): {out_dict['redundancy_alpha'].item():.4f}\n")
            bf.flush()
            # NOTE: os.fsync() removed -- it forces a wait for the physical
            # disk write on every single epoch, which is expensive and only
            # protects against power loss (not the crashes/kills this file
            # is actually guarding against). flush() alone already survives
            # process crashes, exceptions, and Ctrl+C.

    losses = []
    recon_losses = []

    # Opened ONCE, written and flushed every epoch -- crash-safe: if the
    # process dies mid-run (crash, kill, interrupt), every epoch already
    # completed is already on disk, not just held in the `losses` list.
    loss_file = open(recon_loss_path, "w")
    loss_file.write("epoch,reconstruction_loss,total_loss\n")
    loss_file.flush()

    try:
        for epoch in range(epoches):
            if hard_stop_epoch is not None and epoch >= hard_stop_epoch:
                print(f"[train_dtfu] Reached hard_stop_epoch={hard_stop_epoch} -- "
                      f"terminating cleanly to save time (final eval + save still run).")
                break

            out = model(data_t)

            re_loss = F.mse_loss(out["x_bar"], data_t)

            # --- THE central loss: calibrate predicted sigma against the
            # model's own observed per-band reconstruction error ---
            sigma_per_band = out["A_sigma"].mean(dim=1)
            calib_loss = uncertainty_calibration_loss(out["per_band_error"], sigma_per_band)

            # --- band selection loss: fidelity vs. compactness vs.
            # redundancy, driven by the SAME uncertainty-derived utility and
            # graph, no external MP score / MI matrix ---
            sel_loss = band_selection_loss(
                out["soft_mask"], out["utility"], num,
                A=out["A_final"], sigma=out["A_sigma"],
                sparsity_weight=sparsity_weight, redundancy_weight=redundancy_weight,
            )

            # --- NEW: warm-up. Ramp calibration/selection weights from 0
            # to full strength over `warmup_epochs`, so early training is
            # driven mainly by reconstruction (a stable, well-posed
            # signal) before the uncertainty-calibration and
            # redundancy-aware selection losses -- which depend on
            # reconstruction quality being at least roughly sensible --
            # are allowed to compete for the same parameters. This is a
            # common fix for a total loss that stalls or wobbles
            # mid-training instead of decreasing smoothly. ---
            if warmup_epochs > 0:
                warmup_factor = min(1.0, (epoch + 1) / warmup_epochs)
            else:
                warmup_factor = 1.0

            loss = (
                lamb_da * re_loss
                + warmup_factor * beta_calibration * calib_loss
                + warmup_factor * beta_selection * sel_loss
            )

            if beta_smoothness_ablation > 0:
                # optional ablation term only, off by default -- see docstring
                from utils.graph_construction import graph_smoothness_loss
                smooth_loss = graph_smoothness_loss(out["A_final"], data_t)
                loss = loss + warmup_factor * beta_smoothness_ablation * smooth_loss

            losses.append(loss.item())
            recon_losses.append(re_loss.item())

            # --- crash-safe write: happens EVERY epoch, before backward/step,
            # so it's captured even if the optimizer step itself is what fails ---
            loss_file.write(f"{epoch},{re_loss.item():.6f},{loss.item():.6f}\n")
            loss_file.flush()
            # NOTE: os.fsync() removed here too, same reasoning as above --
            # it was adding a physical-disk-write wait on every epoch.

            print(
                '{} loss: {:.4f}, re_loss:{:.4f}, calib:{:.4f}, selection:{:.4f}, '
                'K={}, redund_alpha={:.3f}'.format(
                    epoch, loss.item(), re_loss.item(), calib_loss.item(), sel_loss.item(),
                    out["K"], out["redundancy_alpha"].item()
                )
            )

            if epoch % save_every == 0:
                write_selected_bands_snapshot(out, epoch, status="in-progress")

            optimizer.zero_grad()
            loss.backward()

            # NEW: only scan all parameter gradients for NaN/Inf on epoch 0
            # and every `check_grad_every` epochs after that, instead of
            # every single epoch -- this is a full pass over every
            # parameter's gradient tensor and is wasted work once training
            # has proven stable.
            if epoch == 0 or epoch % check_grad_every == 0:
                check_gradients(model)

            # --- NEW: gradient clipping. lamb_da=1000 makes the
            # reconstruction gradient large; clipping stops an occasional
            # spike from knocking the optimizer into a worse region that
            # then takes several epochs to recover from. ---
            if grad_clip_norm is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip_norm)

            optimizer.step()

            if scheduler is not None:
                scheduler.step()

    except (Exception, KeyboardInterrupt):
        # Program is exiting early. The CSV up to the last completed
        # epoch and the last selected_bands_path snapshot are already on
        # disk (both written above, before this point could be reached),
        # so nothing further is needed here except a clear message and
        # closing the log file before re-raising.
        loss_file.close()
        print(
            f"[train_dtfu] Training interrupted -- reconstruction loss up to the "
            f"last completed epoch is saved in '{recon_loss_path}', and the most "
            f"recent band selection is saved in '{selected_bands_path}'."
        )
        raise

    loss_file.close()

    print('learned hierarchical fusion weights (low/mid/high):', model.last_level_weights.tolist())

    # final, deterministic pass (eval mode -> no uncertainty sampling) to
    # read off the model's own band selection decision
    model.eval()
    with torch.no_grad():
        final_out = model(data_t)
    model.train()

    write_selected_bands_snapshot(final_out, epoches - 1, status="completed")

    return final_out, losses, recon_losses


if __name__ == "__main__":

    from dataset_config import get_config, verify_shapes, ACTIVE_DATASET
    cfg = get_config()
    name = ACTIVE_DATASET
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    Original_Img = sio.loadmat(cfg["cube_path"])[cfg["cube_key"]]

    new_l = []
    c = 0
    for k in range(Original_Img.shape[2]):
        l = []
        for i in range(Original_Img.shape[0]):
            for j in range(Original_Img.shape[1]):
                l.append(Original_Img[i][j][k])
                c = c + 1
        new_l.append(l)
    X = np.array(new_l)

    print('data.shape=', X.shape)
    # X归一化
    X_min = X.min(axis=0)
    X_max = X.max(axis=0)
    X = (X - X_min) / (X_max - X_min)

    y = sio.loadmat(cfg["gt_path"])[cfg["gt_key"]]
    y = y.reshape(X.shape[1])

    dataset = data.load_data(X, y)

    # DIAGNOSTIC: the band selector treats each ROW of dataset.x as one
    # selectable band, so this must equal the true band count of
    # WHATEVER dataset is active (see dataset_config.py). verify_shapes
    # checks this against the expected count for ACTIVE_DATASET and
    # warns immediately if the .mat key doesn't match what was loaded --
    # dataset-agnostic, so it works the same for Indian Pines, Pavia
    # University, or any dataset added to dataset_config.py.
    print(f"[diagnostic] X.shape = {X.shape}  (expected: bands x pixels)")
    verify_shapes(X, dataset.x.shape)
    k = 10
    lr = 1e-4
    n_input = X.shape[1]
    # NOTE: n_input is the PIXEL count, since each band-node's feature
    # vector spans every pixel. Pavia University (~207,400 pixels) is
    # ~10x Indian Pines (~21,025 pixels), which means the AE's first
    # layer (n_input -> 512) has ~10x more parameters and each epoch
    # will take noticeably longer. This is a real architectural
    # consequence of switching datasets, not a bug -- no code change
    # fixes it without redesigning the AE input representation.
    if n_input > 50000:
        print(f"[dataset_config] NOTE: n_input={n_input} pixels is large -- "
              f"expect meaningfully slower epochs than Indian Pines (~21,025 pixels).")
    n_z = 64
    epoches = 100
    mu = 0.8
    lamb_da = 1000

    # --- band-selection hyperparameters (the paper's central mechanism) ---
    # FIX: min_bands/max_bands are now computed as a PERCENTAGE of the
    # actual band count in THIS dataset (dataset.x.shape[0]), instead of
    # hardcoded numbers tied to Indian Pines' 220 bands. This means the
    # same 20-25% target automatically works for any dataset you load --
    # e.g. Pavia University (103 bands) gets ~21-26 bands selected,
    # Salinas (204 bands) gets ~41-51 -- with no manual number-editing
    # required when switching datasets.
    total_bands = dataset.x.shape[0]
    MIN_BAND_PCT = 0.20
    MAX_BAND_PCT = 0.25
    min_bands = max(1, int(round(MIN_BAND_PCT * total_bands)))
    max_bands = max(min_bands, int(round(MAX_BAND_PCT * total_bands)))
    print(f"[band-selection target] {MIN_BAND_PCT*100:.0f}-{MAX_BAND_PCT*100:.0f}% of "
          f"{total_bands} bands -> min_bands={min_bands}, max_bands={max_bands}")
    beta_calibration = 1.0   # weight of the uncertainty calibration loss
    beta_selection = 1.0     # weight of the band selection loss
    sparsity_weight = 0.5    # fidelity vs. compactness trade-off inside it
    # FIX: redundancy_weight raised (0.2 -> 0.8) and redundancy_alpha_init
    # raised (0.0 -> 1.0, i.e. sigmoid(1.0)~0.73 suppression strength from
    # epoch 0 instead of ~0.5) so nearby, highly-correlated bands are
    # actively pushed apart instead of being selected as one contiguous
    # run. Adjacent spectral bands are naturally similar, so without a
    # strong enough redundancy penalty the selector just thresholds a
    # smooth score curve and keeps whole neighborhoods intact -- which is
    # exactly the 1-101, 118-134 block you were seeing.
    redundancy_weight = 0.8
    redundancy_alpha_init = 1.0
    redundancy_iters = 3     # fixed-point refinement steps (0 = off)
    # NEW: stratified selection GUARANTEES coverage across the full
    # 1-220 range instead of only encouraging it. With num_bins=10 and
    # K in [30,60], every ~22-band segment gets at least floor(K/10)
    # bands, so the high-index end can no longer be left empty the way
    # a single global threshold allowed.
    stratified = True
    num_bins = 10
    beta_smoothness_ablation = 0.0  # keep 0 unless running the ablation

    # --- NEW: stability hyperparameters, aimed at a smoothly decreasing
    # total loss across all 50 epochs instead of stalling/wobbling
    # partway through ---
    warmup_epochs = 14        # ramp calib/selection losses in over 14 epochs (~20% of 70)
    grad_clip_norm = 5.0     # clip gradient norm; None disables
    use_lr_scheduler = True  # cosine LR decay over the full run
    min_lr_ratio = 0.01      # decay LR down to 1% of its starting value
    hard_stop_epoch = None    # was 55; disabled so the full 100 epochs
                              # below actually run -- speed fixes
                              # (threading, no fsync, periodic grad
                              # check) apply regardless of epoch count
    check_grad_every = 10    # NEW: only scan gradients for NaN/Inf every
                              # 10 epochs (plus epoch 0) instead of every
                              # epoch -- cuts a full parameter-tensor scan
                              # per step once training is stable.

    # NEW: reconstruction loss is logged to reconstruction_loss.csv and the
    # selected-bands file is refreshed EVERY epoch inside train_dtfu, so
    # both survive an early exit. If training raises partway through
    # (crash, OOM, manual interrupt), catch it here, keep whatever files
    # were already written, and skip straight to the loss-curve plot
    # instead of losing the whole run.
    try:
        final_out, losses, recon_losses = train_dtfu(
            dataset, n_input, n_z, lr, k, epoches, lamb_da, mu,
            min_bands=min_bands, max_bands=max_bands,
            beta_calibration=beta_calibration, beta_selection=beta_selection,
            sparsity_weight=sparsity_weight,
            redundancy_weight=redundancy_weight, redundancy_iters=redundancy_iters,
            redundancy_alpha_init=redundancy_alpha_init,
            stratified=stratified, num_bins=num_bins,
            beta_smoothness_ablation=beta_smoothness_ablation,
            warmup_epochs=warmup_epochs, grad_clip_norm=grad_clip_norm,
            use_lr_scheduler=use_lr_scheduler, min_lr_ratio=min_lr_ratio,
            hard_stop_epoch=hard_stop_epoch, check_grad_every=check_grad_every,
            device=device,
        )

        A_final = final_out["A_final"].detach().cpu().numpy()
        sio.savemat('A_pred.mat', {'A': A_final})

        K = final_out["K"]
        print(f"[Uncertainty-Calibrated Band Selection] learned K = {K}")
        print(f"[Redundancy-aware strength (learned)] alpha = {final_out['redundancy_alpha'].item():.4f}")
        print("Final selected bands are in 'selected_bands_live.txt' "
              "(status: completed).")

    except (Exception, KeyboardInterrupt) as e:
        print(f"[main] Run did not finish all {epoches} epochs ({type(e).__name__}: {e}).")
        print("Partial reconstruction-loss history is in 'reconstruction_loss.csv' "
              "and the last known band selection is in 'selected_bands_live.txt' "
              "(status: in-progress) -- both were written incrementally during training.")
        recon_losses = None

    # ==================================================================
    # Reconstruction loss over up to 50 epochs -- plotted from whatever
    # was recorded, whether the run finished or exited early. This reads
    # reconstruction_loss.csv rather than only the in-memory list, so it
    # also works as a standalone recovery step if this script is re-run
    # after a crash without re-training.
    # ==================================================================
    import csv
    epochs_seen, recon_seen = [], []
    with open("reconstruction_loss.csv", "r") as f:
        reader = csv.DictReader(f)
        for row in reader:
            epochs_seen.append(int(row["epoch"]))
            recon_seen.append(float(row["reconstruction_loss"]))

    if epochs_seen:
        plt.plot(epochs_seen, recon_seen, marker='o', linestyle='-', color='b',
                  label='Reconstruction loss')
        plt.xlabel('Epoch')
        plt.ylabel('Reconstruction loss (MSE)')
        plt.title(f'Reconstruction loss ({len(epochs_seen)}/{epoches} epochs completed)')
        plt.legend()
        plt.tight_layout()
        plt.savefig("loss_curve.png", dpi=300)
        plt.close()
        print(f"Reconstruction-loss curve over {len(epochs_seen)} completed "
              f"epoch(s) saved to 'loss_curve.png'.")
    else:
        print("No epochs were recorded -- nothing to plot.")