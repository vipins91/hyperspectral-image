"""
utils/graph_construction.py

CONSOLIDATED graph pipeline. This file used to expose four separate
"improvement" modules; it has been restructured around ONE central
mechanism instead: uncertainty-calibrated graph learning, where a single
uncertainty signal drives edge strength, band retention, and cardinality
(see utils/band_selection.py for the retention/cardinality side).

What's here:

  - `LearnableGraphConstructor` (+ `BandEmbedding`): builds every graph
    used inside the model from data -- MLP -> embedding -> sigmoid(temperature
    * e_i^T e_j) -- optionally with a per-edge uncertainty head. This is
    the core structure-learning component (replaces the old handcrafted
    `dot_product(z, k)`), and its predicted sigma is the SAME signal used
    downstream for band retention/cardinality -- not a separate add-on.

  - `HierarchicalGraphFusion`: a single, light fusion block over a SMALL
    number of representation levels (low / mid / high -- e.g. raw input,
    AE bottleneck, final layer), replacing what used to be two separate
    modules (`MultiScaleGraphFusion` and an all-9-layer `MultiViewGraphFusion`).
    Fusing every single layer's graph looked too close to existing
    multi-level/multigraph fusion work in the HSI literature; three
    hierarchical levels fused once keeps the same idea without the
    redundant machinery.

  - `graph_smoothness_loss`: kept, but DE-EMPHASIZED. It is now an
    OPTIONAL ablation term (defaults to a small weight) rather than a
    primary loss -- regularized self-representation / sparsity terms are
    already common in HSI band selection, so they should not carry the
    novelty story here. Prefer the uncertainty calibration loss in
    utils/band_selection.py as the central objective.

`distance`, `cal_weights_via_CAN`, and `spatial_similarity` are kept only
as LEGACY / OPTIONAL reference code -- not used by the default pipeline.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


# ----------------------------------------------------------------------
# 0. LEGACY handcrafted functions -- NOT used by the default pipeline
#    anymore. Kept only for reference / optional experimentation.
# ----------------------------------------------------------------------
def distance(X, Y, square=True):
    """
    Compute Euclidean distances between two sets of samples
    :param X: d * n
    :param Y: d * m
    :param square: whether distances are squared
    :return: n * m distance matrix
    """
    n = X.shape[1]
    m = Y.shape[1]

    x = torch.norm(X, dim=0)
    x = x * x
    x = torch.t(x.repeat(m, 1))

    y = torch.norm(Y, dim=0)
    y = y * y
    y = y.repeat(n, 1)

    crossing_term = torch.t(X).matmul(Y)

    result = x + y - 2 * crossing_term
    result = result.relu()

    if not square:
        result = torch.sqrt(result)

    return result


def cal_weights_via_CAN(X, num_neighbors, links=0):
    """
    [LEGACY, unused by default] Solve Clustering-with-Adaptive-Neighbors (CAN)

    :param X: d * n
    :param num_neighbors:
    :return:
    """
    device = X.device
    size = X.shape[1]

    distances = distance(X, X)
    distances = torch.max(distances, torch.t(distances))

    sorted_distances, _ = distances.sort(dim=1)
    top_k = sorted_distances[:, num_neighbors + 1]
    top_k = torch.t(top_k.repeat(size, 1)) + 10 ** -10

    sum_top_k = torch.sum(
        sorted_distances[:, 1:num_neighbors + 1],
        dim=1
    )
    sum_top_k = torch.t(sum_top_k.repeat(size, 1))
    sorted_distances = None

    T = top_k - distances
    distances = None

    weights = torch.div(
        T,
        num_neighbors * top_k - sum_top_k
    )

    T = None
    top_k = None
    sum_top_k = None

    weights = weights.relu().cpu()
    weights -= torch.diag(torch.diag(weights))

    if links != 0:
        links = torch.Tensor(links).to(device)
        weights = weights.to(device)
        weights += torch.eye(size, device=device)
        weights += links
        weights /= weights.sum(dim=1).reshape([size, 1])

    raw_weights = weights
    weights = (weights + weights.t()) / 2

    raw_weights = raw_weights.to(device)
    weights = weights.to(device)

    return weights, raw_weights


def spatial_similarity(X, k):
    """
    [LEGACY, unused by default] Build spatial similarity matrix

    :param X: d x n feature matrix
    :param k: number of neighbours

    :return: n x n matrix
    """
    device = X.device
    n = X.shape[1]

    # Calculate distance matrix
    distance_matrix = distance(X, X, square=True)

    # Sort distances
    _, sorted_indices = torch.sort(
        distance_matrix,
        dim=1
    )

    # k nearest neighbours
    knn_indices = sorted_indices[:, :k + 1]

    # Create matrix on same device
    A = torch.zeros(
        (n, n),
        dtype=torch.float32,
        device=device
    )

    # Row indices
    row_indices = (
        torch.arange(n, device=device)
        .unsqueeze(1)
        .expand(n, k + 1)
    )

    # Difference
    abs_diffs = torch.abs(
        row_indices - knn_indices
    )

    A[row_indices, knn_indices] = abs_diffs.float()

    row_sums = A.sum(dim=1)

    sigma = row_sums / (k + 1)

    sigma = sigma + 1e-10

    spa_matrix = torch.exp(
        -A / (2 * sigma ** 2).unsqueeze(1)
    )

    return spa_matrix


# ----------------------------------------------------------------------
# 1. NEW: Band / node embedding MLP:  z_i -> e_i
#    (this + LearnableGraphConstructor below replace the old
#    handcrafted `dot_product(z, k)` that used to build adj1..adj7 /
#    A_pred *inside* the model)
# ----------------------------------------------------------------------
class BandEmbedding(nn.Module):
    """
    Linear -> ReLU -> Linear

    Input : Z (N, F)   N = number of nodes/bands, F = feature dim
    Output: E (N, embed_dim)
    """

    def __init__(self, in_dim, hidden_dim, embed_dim, dropout=0.0):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout) if dropout > 0 else nn.Identity(),
            nn.Linear(hidden_dim, embed_dim),
        )
        self._init_weights()

    def _init_weights(self):
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.xavier_uniform_(m.weight)
                nn.init.zeros_(m.bias)

    def forward(self, z):
        return self.net(z)


# ----------------------------------------------------------------------
# 2. NEW: Learnable Graph Constructor:  E -> A
#   A_ij = sigmoid( temperature * e_i^T e_j )
# ----------------------------------------------------------------------
class LearnableGraphConstructor(nn.Module):
    """
    Fully learnable, drop-in replacement for the old `dot_product(z, k)`.

    Args
    ----
    in_dim      : feature dimension F of the node features fed in
    hidden_dim  : hidden width of the MLP (default: capped auto-size,
                  see note below)
    embed_dim   : embedding dimension (default: capped auto-size,
                  see note below)
    k           : if not None, keep only the top-k edges per row
                  (learnable analogue of the old fixed-KNN sparsification).
                  Pass k=None to keep a fully dense, soft adjacency.
    symmetric   : symmetrize A -> (A + A^T) / 2
    self_loops  : keep A_ii (diagonal). Set False to zero the diagonal.
    normalize_embed : L2-normalize e_i before the dot product (keeps the
                  sigmoid input well scaled; recommended)
    learnable_temperature : learns a scalar temperature applied to the
                  logits before sigmoid, i.e. A = sigmoid(temperature * e_i^T e_j)
    uncertainty : Improvement 2 -- if True, also predicts a per-node
                  log-sigma head. Edge uncertainty is combined as
                  sigma_ij = sqrt(sigma_i^2 + sigma_j^2) (independent
                  noise combination), and during training the edge
                  LOGIT is reparameterization-sampled:
                      logit_ij = mu_ij + sigma_ij * eps,  eps ~ N(0, 1)
                  before the sigmoid, making the learned graph robust to
                  noisy input features instead of committing to one
                  deterministic value. At eval time (or when `sample`
                  is explicitly False) no noise is added -- A is just
                  sigmoid(mu_ij), same as the deterministic case.

    Forward
    -------
    Z : (N, F) node/band feature matrix
    return_uncertainty : if True (and uncertainty=True at init), also
                  returns the (N, N) sigma matrix alongside A.
    sample      : override whether to sample (defaults to self.training)

    returns:
        A : (N, N) learnable adjacency matrix, entries in (0, 1)
        [sigma : (N, N) predicted edge std-dev, only if
                 return_uncertainty=True]
    """

    def __init__(
        self,
        in_dim,
        hidden_dim=None,
        embed_dim=None,
        k=None,
        symmetric=True,
        self_loops=True,
        normalize_embed=True,
        learnable_temperature=True,
        uncertainty=False,
        dropout=0.0,
    ):
        super().__init__()
        # FIX: in_dim is sometimes the PIXEL count (gc0/gc8 in DEHF.py
        # are constructed with in_dim=n_input), which for datasets like
        # Pavia University (~207,400 pixels) made `in_dim // 2` blow up
        # to ~103,700 -- producing a Linear(207400, 103700) weight
        # matrix inside BandEmbedding (~21.5B params, ~86GB fp32) and
        # causing an OOM crash. The graph built here always has shape
        # (num_bands, num_bands) regardless of embedding width, so the
        # embedding dimension never needs to scale with in_dim -- cap
        # the auto-sized default instead of letting it grow linearly.
        # Explicit hidden_dim/embed_dim args (if ever passed) still
        # override this unchanged.
        hidden_dim = hidden_dim or min(max(in_dim // 2, 8), 256)
        embed_dim = embed_dim or min(max(in_dim // 2, 8), 128)

        self.embedding = BandEmbedding(in_dim, hidden_dim, embed_dim, dropout)
        self.k = k
        self.symmetric = symmetric
        self.self_loops = self_loops
        self.normalize_embed = normalize_embed
        self.uncertainty = uncertainty

        if learnable_temperature:
            self.log_temperature = nn.Parameter(torch.zeros(1))
        else:
            self.register_buffer("log_temperature", torch.zeros(1))

        if uncertainty:
            # small head producing one log-sigma scalar per node
            self.uncertainty_head = nn.Linear(embed_dim, 1)
            nn.init.zeros_(self.uncertainty_head.weight)
            nn.init.constant_(self.uncertainty_head.bias, -3.0)  # start near-deterministic

    def forward(self, Z, return_uncertainty=False, sample=None):
        E = self.embedding(Z)  # (N, embed_dim)

        E_n = F.normalize(E, dim=1, eps=1e-8) if self.normalize_embed else E

        temperature = self.log_temperature.exp()
        logits = temperature * (E_n @ E_n.t())  # (N, N) mean logits

        sigma_edge = None
        if self.uncertainty:
            log_sigma_node = self.uncertainty_head(E_n).squeeze(-1)  # (N,)
            sigma_node = F.softplus(log_sigma_node) + 1e-6           # (N,) > 0
            sigma_edge = torch.sqrt(
                sigma_node.unsqueeze(1) ** 2 + sigma_node.unsqueeze(0) ** 2
            )  # (N, N)

            do_sample = self.training if sample is None else sample
            if do_sample:
                eps = torch.randn_like(logits)
                logits = logits + sigma_edge * eps

        A = torch.sigmoid(logits)

        if not self.self_loops:
            A = A * (1.0 - torch.eye(A.shape[0], device=A.device, dtype=A.dtype))

        if self.symmetric:
            A = 0.5 * (A + A.t())
            if sigma_edge is not None:
                sigma_edge = 0.5 * (sigma_edge + sigma_edge.t())

        if self.k is not None:
            A = self._topk_sparsify(A, self.k)

        if return_uncertainty and self.uncertainty:
            return A, sigma_edge
        return A

    @staticmethod
    def _topk_sparsify(A, k):
        n = A.shape[0]
        k = min(k, n - 1)
        _, topk_idx = torch.topk(A, k, dim=1)
        mask = torch.zeros_like(A)
        mask.scatter_(1, topk_idx, 1.0)
        mask = ((mask + mask.t()) > 0).float()
        return A * mask


# ----------------------------------------------------------------------
# 3. Hierarchical graph fusion -- MERGED replacement for what used to be
#    two separate modules (multi-scale fusion + all-layer multi-view
#    fusion). Fuses a SMALL, fixed set of representation levels
#    (e.g. low = raw input, mid = AE bottleneck, high = final layer)
#    with learnable softmax weights. One mechanism, not two.
# ----------------------------------------------------------------------
class HierarchicalGraphFusion(nn.Module):
    """
    Fuses graphs from a small number of hierarchical representation
    levels (e.g. low-level/raw, mid-level/semantic, high-level/final)
    into a single graph using learnable, softmax-normalized weights:

        A_final = sum_i  softmax(w)_i * A_i

    This replaces both the old two-graph alpha-blend (`MultiScaleGraphFusion`)
    and the old all-9-layer fusion (`MultiViewGraphFusion`) with ONE
    light block over a handful of levels (default: 3 -- low/mid/high).
    Keeping the number of levels small and fixed (rather than fusing
    every single layer in the network) is a deliberate choice: it keeps
    the fusion mechanism secondary to the paper's actual novelty
    (uncertainty-calibrated edge/band/cardinality learning) instead of
    letting it become a second competing "contribution".

    Args
    ----
    num_levels : number of graphs being fused (must match len(graphs)
                 passed into forward every call). Default 3 (low/mid/high).
    """

    def __init__(self, num_levels=3):
        super().__init__()
        self.num_levels = num_levels
        self.raw_weights = nn.Parameter(torch.ones(num_levels))

    def forward(self, graphs):
        """
        graphs : list/tuple of `num_levels` tensors, each (N, N)
        returns: (A_final (N, N), weights (num_levels,))
        """
        assert len(graphs) == self.num_levels, (
            f"HierarchicalGraphFusion configured for {self.num_levels} levels, "
            f"got {len(graphs)}"
        )
        w = torch.softmax(self.raw_weights, dim=0)
        stacked = torch.stack(graphs, dim=0)  # (num_levels, N, N)
        fused = torch.einsum('v,vij->ij', w, stacked)
        return fused, w


# ----------------------------------------------------------------------
# 4. OPTIONAL / ABLATION loss -- de-emphasized on purpose.
#    Regularized self-representation and sparsity (Frobenius/L1) are
#    already common in HSI band selection, so this is kept available for
#    ablation studies ("does the paper's result still hold without a
#    hand-designed smoothness term?") rather than used as a primary loss.
#    The central objective is the uncertainty calibration loss in
#    utils/band_selection.py.
# ----------------------------------------------------------------------
def graph_smoothness_loss(A, X, gamma1=0.1, gamma2=0.0, gamma=None):
    """
    OPTIONAL self-supervised graph regularizer -- NOT the paper's central
    loss. Enable it only for ablation ("with vs. without a hand-designed
    smoothness/sparsity term") since this style of regularized
    self-representation is already well covered in HSI band selection.

      - smoothness term: sum_ij A_ij * ||x_i - x_j||^2
      - Frobenius term:  gamma1 * sum_ij A_ij^2      (default small)
      - L1 term:         gamma2 * sum_ij |A_ij|      (default OFF)

    :param A: (N, N) learned adjacency matrix, entries in [0, 1]
    :param X: (N, F) raw/band feature matrix, same node ordering as A
    :param gamma1: weight of the Frobenius regularization term (small by default)
    :param gamma2: weight of the L1 sparsity term (off by default)
    :param gamma: DEPRECATED alias for gamma1, kept for backward compatibility
    :return: scalar loss tensor
    """
    if gamma is not None:
        gamma1 = gamma

    n = A.shape[0]

    dist = distance(X.t(), X.t(), square=True)  # (N, N) squared distances

    smooth_term = torch.sum(A * dist) / (n * n)
    reg_term = gamma1 * torch.sum(A ** 2) / (n * n)
    sparsity_term = gamma2 * torch.sum(torch.abs(A)) / (n * n)

    return smooth_term + reg_term + sparsity_term


def graph_uncertainty_regularizer(sigma):
    """
    OPTIONAL / SUPERSEDED. This is a plain magnitude regularizer
    (keeps sigma from exploding or collapsing) with no notion of
    calibration -- it doesn't check whether sigma is actually right,
    just that it's small. The paper's central uncertainty mechanism is
    `uncertainty_calibration_loss` in utils/band_selection.py, which ties
    predicted sigma to the model's own observed reconstruction error
    instead of penalizing its magnitude blindly. Kept here only for
    quick sanity checks / ablations.

    :param sigma: (N, N) predicted edge std-dev (from
                  LearnableGraphConstructor(..., uncertainty=True))
    :return: scalar loss tensor
    """
    return torch.mean(sigma ** 2)