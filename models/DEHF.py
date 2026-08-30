from models.AE import AE
import torch.nn as nn
import torch
from models.GNN import GNNLayer
from models.HFF import FusionLayer

# --- learnable graph construction (replaces handcrafted dot_product) ---
from utils.graph_construction import LearnableGraphConstructor, HierarchicalGraphFusion

# --- central mechanism: uncertainty-guided, redundancy-aware band selection ---
from utils.band_selection import UncertaintyGuidedBandSelector


def get_Laplacian_from_weights(weights):
    degree = torch.sum(weights, dim=1).pow(-0.5)
    return (weights * degree).t() * degree


class DTFU(nn.Module):

    def __init__(self, n_enc_1, n_enc_2, n_enc_3, n_dec_1, n_dec_2, n_dec_3,
                 n_input, n_z, k, num_bands, mu, min_bands=5, max_bands=None,
                 redundancy_iters=3, redundancy_alpha_init=1.0,
                 stratified=True, num_bins=10):
        super(DTFU, self).__init__()

        # autoencoder for intra information
        self.ael = AE(
            n_enc_1=n_enc_1,
            n_enc_2=n_enc_2,
            n_enc_3=n_enc_3,
            n_dec_1=n_dec_1,
            n_dec_2=n_dec_2,
            n_dec_3=n_dec_3,
            n_input=n_input,
            n_z=n_z)

        # GCN for inter information
        self.gnn_1 = GNNLayer(n_input, n_enc_1)
        self.gnn_2 = GNNLayer(n_enc_1, n_enc_2)
        self.gnn_3 = GNNLayer(n_enc_2, n_enc_3)
        self.gnn_4 = GNNLayer(n_enc_3, n_z)
        self.gnn_5 = GNNLayer(n_z, n_dec_1)

        self.gnn_7 = GNNLayer(n_dec_1, n_dec_2)
        self.gnn_8 = GNNLayer(n_dec_2, n_dec_3)
        self.gnn_9 = GNNLayer(n_dec_3, n_input)

        self.fuse1 = FusionLayer(n_enc_1)
        self.fuse2 = FusionLayer(n_enc_2)
        self.fuse3 = FusionLayer(n_enc_3)
        self.fuse4 = FusionLayer(n_z)

        self.fuse5 = FusionLayer(n_dec_1)
        self.fuse6 = FusionLayer(n_dec_2)
        self.fuse7 = FusionLayer(n_dec_3)
        self.fuse8 = FusionLayer(n_input)

        # --- learnable graph constructors, one per feature dimension ---
        # gc0 (low-level, raw x), gc4 (mid-level, AE bottleneck z), and
        # gc8 (high-level, final -- carries uncertainty) are the three
        # surfaced/fused levels for the paper's contribution.
        self.gc0 = LearnableGraphConstructor(in_dim=n_input, k=k)
        self.gc1 = LearnableGraphConstructor(in_dim=n_enc_1, k=k)
        self.gc2 = LearnableGraphConstructor(in_dim=n_enc_2, k=k)
        self.gc3 = LearnableGraphConstructor(in_dim=n_enc_3, k=k)
        self.gc4 = LearnableGraphConstructor(in_dim=n_z, k=k)
        self.gc5 = LearnableGraphConstructor(in_dim=n_dec_1, k=k)
        self.gc6 = LearnableGraphConstructor(in_dim=n_dec_2, k=k)
        self.gc7 = LearnableGraphConstructor(in_dim=n_dec_3, k=k)
        # gc8 is the ONLY constructor with uncertainty enabled -- its sigma
        # is the single signal that drives edge strength (here), band
        # retention + cardinality (below), AND now also the redundancy
        # operator used to make selection set-aware (below).
        self.gc8 = LearnableGraphConstructor(in_dim=n_input, k=k, uncertainty=True)

        # Merged hierarchical fusion: low (gc0) / mid (gc4) / high (gc8).
        self.hier_fusion = HierarchicalGraphFusion(num_levels=3)

        # Central mechanism: uncertainty-guided, jointly-trained,
        # redundancy-aware band selector. Lives INSIDE the model and
        # runs every forward pass -- not a separate offline script.
        max_bands = max_bands or num_bands
        self.band_selector = UncertaintyGuidedBandSelector(
            num_bands=num_bands, min_bands=min_bands, max_bands=max_bands,
            redundancy_iters=redundancy_iters, redundancy_alpha_init=redundancy_alpha_init,
            stratified=stratified, num_bins=num_bins,
        )

        # degree
        self.k = k
        self.num_bands = num_bands
        self.mu = mu

        # populated on every forward() call, handy for logging/inspection
        self.last_level_weights = None

    def forward(self, x):
        # DNN Module
        x_bar, tra1, tra2, tra3, z, dec_1, dec_2, dec_3 = self.ael(x)

        sigma = self.mu

        # --- low-level graph, built directly from raw x ---
        adj0_raw = self.gc0(x)
        adj = get_Laplacian_from_weights(adj0_raw)

        # GCN Module
        h = self.gnn_1(x, adj)
        h = self.fuse1(h, tra1)
        adj1_raw = self.gc1(h)
        adj1 = (1 - sigma) * adj + sigma * adj1_raw
        adj1 = get_Laplacian_from_weights(adj1)

        h = self.gnn_2(h, adj1)
        h = self.fuse2(h, tra2)
        adj2_raw = self.gc2(h)
        adj2 = (1 - sigma) * adj + sigma * adj2_raw
        adj2 = get_Laplacian_from_weights(adj2)

        h = self.gnn_3(h, adj2)
        h = self.fuse3(h, tra3)
        adj3_raw = self.gc3(h)
        adj3 = (1 - sigma) * adj + sigma * adj3_raw
        adj3 = get_Laplacian_from_weights(adj3)

        h = self.gnn_4(h, adj3)
        h = self.fuse4(h, z)
        adj4_raw = self.gc4(h)  # mid-level graph (AE bottleneck z)
        adj4 = (1 - sigma) * adj + sigma * adj4_raw
        adj4 = get_Laplacian_from_weights(adj4)

        h1 = h
        h = self.gnn_5(h, adj4)
        h = self.fuse5(h, dec_1)
        adj5_raw = self.gc5(h)
        adj5 = (1 - sigma) * adj + sigma * adj5_raw
        adj5 = get_Laplacian_from_weights(adj5)

        h = self.gnn_7(h, adj5)
        h = self.fuse6(h, dec_2)
        adj6_raw = self.gc6(h)
        adj6 = (1 - sigma) * adj + sigma * adj6_raw
        adj6 = get_Laplacian_from_weights(adj6)

        h = self.gnn_8(h, adj6)
        h = self.fuse7(h, dec_3)
        adj7_raw = self.gc7(h)
        adj7 = (1 - sigma) * adj + sigma * adj7_raw
        adj7 = get_Laplacian_from_weights(adj7)

        h = self.gnn_9(h, adj7)
        h = self.fuse8(h, x_bar)
        adj8_raw, A_sigma = self.gc8(h, return_uncertainty=True)  # high-level, WITH uncertainty

        # --- merged hierarchical fusion: low / mid / high, ONE mechanism ---
        A_final, level_weights = self.hier_fusion([adj0_raw, adj4_raw, adj8_raw])
        self.last_level_weights = level_weights.detach()

        # --- central uncertainty-guided band selection (jointly trained) ---
        per_band_error = ((x_bar - x) ** 2).mean(dim=1)  # (N,)
        utility = UncertaintyGuidedBandSelector.compute_utility(A_final, A_sigma, per_band_error)

        # NEW: A_final and A_sigma are now also passed into the selector
        # itself, so retention/cardinality are refined to be
        # redundancy-aware (see utils/band_selection.py) instead of
        # scoring each band independently.
        band_out = self.band_selector(utility, A=A_final, sigma=A_sigma)

        return {
            "x_bar": x_bar,
            "z": z,
            "A_final": A_final,
            "A_sigma": A_sigma,
            "h": h,
            "h1": h1,
            "per_band_error": per_band_error,
            "utility": utility,
            "soft_mask": band_out["soft_mask"],
            "hard_mask": band_out["hard_mask"],
            "K": band_out["K"],
            "budget_ratio": band_out["budget_ratio"],
            "redundancy_alpha": band_out["redundancy_alpha"],
            "level_weights": level_weights,
        }