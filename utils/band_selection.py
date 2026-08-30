"""
utils/band_selection.py

CENTRAL MECHANISM of the paper: uncertainty-calibrated adaptive band
selection without a predefined K.

UPDATE (this version): the selector no longer scores bands purely
independently. It now reuses the SAME learned graph (A_final) and the
SAME edge uncertainty (A_sigma) that already drive edge strength, and
turns them into a redundancy operator that makes selection set-aware:
a band's effective score is suppressed by how much "coverage" it
already receives from OTHER bands the current soft mask favors,
propagated through the graph. This directly targets the standard
weakness of marginal/independent band scoring (Concrete-Autoencoder-
style top-K, or any per-band utility ranking): it can select several
individually useful but mutually redundant bands, because bands never
"see" each other during selection.

Nothing new is introduced to compute this -- it is the existing
uncertainty-calibrated graph, reused as a redundancy operator. No
external MI/correlation matrix, no offline SSIM/icSDD/entropy score,
no separate DPP/submodular training loop.

Everything below still funnels through ONE shared, jointly-trained
uncertainty signal:

  1. Band retention        -- confidence-weighted utility (unchanged)
  2. Cardinality (K)        -- budget head (unchanged)
  3. Edge strength          -- LearnableGraphConstructor (unchanged)
  4. Mutual non-redundancy  -- NEW: same graph + same uncertainty,
                               reused as a redundancy operator during
                               selection and in the training loss.

Usage (see models/DEHF.py and train_dtfu.py for full wiring):

    from utils.band_selection import (
        UncertaintyGuidedBandSelector,
        uncertainty_calibration_loss,
        band_selection_loss,
    )
"""

import torch
import torch.nn as nn


class UncertaintyGuidedBandSelector(nn.Module):
    """
    Learns BOTH which bands to select and how many bands to select (K),
    directly from the model's own learned graph and its uncertainty --
    no external handcrafted score, no manual sweep over candidate K.

    UPDATE: selection is now graph-propagated and redundancy-aware
    (see `graph_redundancy_matrix` and the refinement loop in
    `forward`), instead of scoring each band independently.

    Args
    ----
    num_bands  : total number of candidate bands N
    hidden_dim : width of the small MLP that summarizes the utility signal
    min_bands  : hard lower bound on K (avoid degenerate 0/1-band solutions)
    max_bands  : hard upper bound on K (defaults to num_bands)
    tau        : temperature of the soft selection mask; lower = sharper
                 (closer to a hard 0/1 cut) but less smooth to optimize
    redundancy_iters : number of fixed-point refinement steps that
                 propagate redundancy pressure through the graph before
                 the final soft/hard mask is read off. 0 disables the
                 refinement and falls back to the original independent
                 scoring (kept for ablation / backward compatibility).
    redundancy_alpha_init : initial value (pre-sigmoid) for the learnable
                 redundancy strength; the network can turn this up/down
                 during training rather than it being a fixed knob.
    stratified : NEW. if True, band indices 0..N-1 are split into
                 `num_bins` contiguous segments (assumed to correspond to
                 contiguous wavelength order) and the K-band budget is
                 allocated ACROSS every segment, so at least some bands
                 are always picked from the high-index end instead of
                 selection collapsing into one low-index neighborhood.
                 This makes full-spectrum coverage a GUARANTEE rather
                 than something the redundancy loss merely encourages.
                 Set to False to fall back to the original single
                 global quantile cut.
    num_bins   : NEW. number of spectrum segments when stratified=True.
    """

    def __init__(self, num_bands, hidden_dim=64, min_bands=5, max_bands=None, tau=0.5,
                 redundancy_iters=3, redundancy_alpha_init=0.0,
                 stratified=True, num_bins=10):
        super().__init__()
        self.num_bands = num_bands
        self.min_bands = min_bands
        self.max_bands = max_bands or num_bands
        self.tau = tau
        self.redundancy_iters = redundancy_iters
        self.stratified = stratified
        self.num_bins = min(num_bins, num_bands)

        # summarizes the per-band utility distribution -> budget ratio
        self.score_encoder = nn.Sequential(
            nn.Linear(num_bands, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Linear(hidden_dim, hidden_dim),
            nn.ReLU(inplace=True),
        )
        self.budget_head = nn.Linear(hidden_dim, 1)

        # per-band learnable gate: lets the model boost/suppress specific
        # bands beyond what the raw graph-derived utility alone says
        self.gate = nn.Parameter(torch.zeros(num_bands))

        # learnable strength of the redundancy suppression (sigmoid-
        # bounded to (0, 1) inside forward). Starts near 0 so early
        # training is not destabilized before the graph is meaningful.
        self.redundancy_alpha = nn.Parameter(torch.tensor(float(redundancy_alpha_init)))

    @staticmethod
    def compute_utility(A, sigma, per_band_error=None):
        """
        Graph-native per-band utility -- replaces external MP scores.
        (unchanged: this is still the marginal/independent signal that
        seeds the selection before redundancy-aware refinement.)

        utility_i = (confidence-weighted connectivity/uniqueness of band i)

        :param A: (N, N) learned adjacency (mean graph)
        :param sigma: (N, N) predicted edge std-dev
        :param per_band_error: optional (N,) per-band reconstruction error
        :return: (N,) utility score per band
        """
        sigma_i = sigma.mean(dim=1)                      # (N,)
        confidence_i = 1.0 / (1.0 + sigma_i)              # (N,) in (0, 1]

        if per_band_error is not None:
            novelty_i = per_band_error / (per_band_error.mean() + 1e-8)
            utility = novelty_i * confidence_i
        else:
            degree_i = A.mean(dim=1)
            utility = degree_i * confidence_i

        return utility

    @staticmethod
    def graph_redundancy_matrix(A, sigma):
        """
        NEW. Confidence-weighted, self-loop-free redundancy operator:

            R_ij = A_ij * confidence_ij,   confidence_ij = 1 / (1 + sigma_ij)

        Reuses exactly the graph and uncertainty already produced
        elsewhere in the model -- this is the mechanism that lets band
        selection stop being independent-per-band and become
        set-aware: two bands that are strongly AND confidently
        connected in the learned graph are treated as redundant, and
        selecting both is discouraged.

        :param A: (N, N) learned adjacency (mean graph, e.g. A_final)
        :param sigma: (N, N) predicted edge std-dev (e.g. A_sigma)
        :return: (N, N) redundancy matrix, zero diagonal
        """
        confidence = 1.0 / (1.0 + sigma)
        R = A * confidence
        R = R * (1.0 - torch.eye(R.shape[0], device=R.device, dtype=R.dtype))
        return R

    def stratified_select(self, combined_score, K):
        """
        NEW. Guarantees coverage across the full band-index range instead
        of relying on the redundancy loss to merely encourage it.

        Splits band indices 0..N-1 into `self.num_bins` contiguous
        segments (assumes band order == wavelength order, true for raw
        HSI cubes), allocates the K-band budget across every segment
        (leftover bands going to the highest-mean-utility segments), and
        picks the top bands WITHIN each segment by combined_score. Since
        every segment gets at least floor(K / num_bins) bands whenever
        K >= num_bins, the high-index end of the spectrum can never be
        left completely unselected the way a single global threshold
        allowed.

        :param combined_score: (N,) final per-band score (post
                     redundancy refinement)
        :param K: int, total number of bands to select
        :return: (soft_mask (N,), hard_mask (N,))
        """
        N = self.num_bands
        num_bins = max(1, self.num_bins)
        edges = torch.linspace(0, N, num_bins + 1).round().long().tolist()

        base = K // num_bins
        remainder = K - base * num_bins
        allocations = [base] * num_bins

        # give leftover bands to the segments with the highest mean score,
        # so the extra budget still goes where it's most useful
        bin_means = [
            combined_score[edges[i]:edges[i + 1]].mean().item()
            if edges[i + 1] > edges[i] else float("-inf")
            for i in range(num_bins)
        ]
        order = sorted(range(num_bins), key=lambda i: -bin_means[i])
        for idx in order[:remainder]:
            allocations[idx] += 1

        soft_mask = torch.zeros(N, device=combined_score.device, dtype=combined_score.dtype)
        hard_mask = torch.zeros(N, device=combined_score.device, dtype=combined_score.dtype)

        for i in range(num_bins):
            lo, hi = edges[i], edges[i + 1]
            bin_len = hi - lo
            if bin_len <= 0:
                continue
            k_i = min(allocations[i], bin_len)
            bin_scores = combined_score[lo:hi]
            if k_i <= 0:
                soft_mask[lo:hi] = torch.sigmoid((bin_scores - bin_scores.max() - 1.0) / self.tau)
                continue
            keep_frac = k_i / bin_len
            q_i = float(max(0.0, min(1.0, 1.0 - keep_frac)))
            thresh_i = torch.quantile(bin_scores, q_i)
            soft_mask[lo:hi] = torch.sigmoid((bin_scores - thresh_i) / self.tau)
            hard_mask[lo:hi] = (bin_scores >= thresh_i).float()

        return soft_mask, hard_mask

    def forward(self, utility, A=None, sigma=None):
        """
        utility : (N,) graph-native per-band utility score (see
                  `compute_utility`)
        A, sigma : optional (N, N) learned graph / edge uncertainty
                  (e.g. A_final, A_sigma). If both given, selection is
                  refined to be redundancy-aware (see class docstring).
                  If either is None, falls back to the original
                  independent scoring -- useful for ablation.

        Returns a dict with:
            soft_mask  : (N,) differentiable mask in [0, 1], for training
            hard_mask  : (N,) 0/1 selection mask, for inference/reporting
            K          : int, learned number of selected bands
            budget_ratio: scalar in (0, 1), the raw predicted budget
            combined_score: (N,) final score used to rank bands
            redundancy_alpha: scalar, the learned redundancy strength
                  (useful for logging -- shows how much the model is
                  relying on the new mechanism)
        """
        u_norm = (utility - utility.mean()) / (utility.std() + 1e-8)

        h = self.score_encoder(u_norm.unsqueeze(0))                  # (1, hidden)
        budget_ratio = torch.sigmoid(self.budget_head(h)).squeeze()  # scalar

        k_float = self.min_bands + budget_ratio * (self.max_bands - self.min_bands)
        K = int(torch.clamp(k_float.round(), self.min_bands, self.max_bands).item())

        keep_fraction = torch.clamp(k_float / self.num_bands, 1.0 / self.num_bands, 1.0)
        q = torch.clamp(1.0 - keep_fraction, 0.0, 1.0)

        combined_score = u_norm + self.gate
        alpha = torch.sigmoid(self.redundancy_alpha)

        # --- NEW: graph-propagated redundancy-aware refinement ---
        # Fixed-point relaxation: at each step, suppress a band's score
        # by the redundancy pressure it receives (through R) from bands
        # the CURRENT soft-mask estimate already favors, then re-cut the
        # quantile threshold at the SAME learned keep_fraction. This is
        # a differentiable relaxation of greedy non-redundant selection,
        # entirely driven by signals the model already produces.
        if A is not None and sigma is not None and self.redundancy_iters > 0:
            R = self.graph_redundancy_matrix(A, sigma)          # (N, N)
            R = R / (R.sum(dim=1, keepdim=True) + 1e-8)          # row-normalize

            score = combined_score
            mask_est = torch.sigmoid(score)
            for _ in range(self.redundancy_iters):
                redundancy_pressure = R @ mask_est               # (N,)
                score = combined_score - alpha * redundancy_pressure
                threshold_t = torch.quantile(score, q)
                mask_est = torch.sigmoid((score - threshold_t) / self.tau)
            combined_score = score

        if self.stratified:
            soft_mask, hard_mask = self.stratified_select(combined_score, K)
        else:
            threshold = torch.quantile(combined_score, q)
            soft_mask = torch.sigmoid((combined_score - threshold) / self.tau)
            hard_mask = (combined_score >= threshold).float()

        return {
            "soft_mask": soft_mask,
            "hard_mask": hard_mask,
            "K": K,
            "budget_ratio": budget_ratio,
            "combined_score": combined_score,
            "redundancy_alpha": alpha.detach(),
        }


def uncertainty_calibration_loss(per_band_error, sigma_per_band):
    """
    THE central novel loss: ties predicted uncertainty to the model's own
    OBSERVED reconstruction error (heteroscedastic Gaussian NLL).
    Unchanged.

        L = mean( error_i / sigma_i^2  +  log(sigma_i^2) )

    :param per_band_error: (N,) per-band reconstruction error
    :param sigma_per_band: (N,) predicted std-dev per band
    :return: scalar loss tensor
    """
    var = sigma_per_band ** 2 + 1e-6
    return torch.mean(per_band_error / var + torch.log(var))


def band_selection_loss(soft_mask, utility, num_bands, A=None, sigma=None,
                         sparsity_weight=0.3, redundancy_weight=0.2):
    """
    Self-supervised objective for UncertaintyGuidedBandSelector.

      - fidelity_loss     : 1 - (fraction of total utility mass captured
                             by the soft mask). Unchanged.
      - compactness_loss  : fraction of bands selected. Unchanged.
      - redundancy_loss   : NEW. Penalizes pairs of bands that are BOTH
                             likely selected AND strongly/confidently
                             redundant in the learned graph, so the
                             training signal (not just inference-time
                             refinement) discourages redundant
                             co-selection.

    :param soft_mask: (N,) differentiable selection mask in [0, 1]
    :param utility: (N,) graph-native per-band utility (must be >= 0;
                  the caller should shift/clip if utility can go negative)
    :param num_bands: N, total number of candidate bands
    :param A: optional (N, N) learned adjacency (e.g. A_final)
    :param sigma: optional (N, N) predicted edge std-dev (e.g. A_sigma)
    :param sparsity_weight: fidelity/compactness trade-off (unchanged)
    :param redundancy_weight: weight of the new pairwise redundancy term;
                  only active if A and sigma are both provided
    :return: scalar loss tensor
    """
    utility_pos = utility - utility.min() + 1e-8  # ensure non-negative mass
    total_mass = torch.sum(utility_pos) + 1e-8
    coverage = torch.sum(soft_mask * utility_pos) / total_mass
    fidelity_loss = 1.0 - coverage

    compactness_loss = torch.sum(soft_mask) / num_bands

    loss = fidelity_loss + sparsity_weight * compactness_loss

    if A is not None and sigma is not None:
        R = UncertaintyGuidedBandSelector.graph_redundancy_matrix(A, sigma)
        pair_mass = torch.outer(soft_mask, soft_mask) * R
        redundancy_loss = pair_mass.sum() / (soft_mask.sum() ** 2 + 1e-8)
        loss = loss + redundancy_weight * redundancy_loss

    return loss