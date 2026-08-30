"""
evaluate_graph_classifiers.py

Graph-based classifiers for the FULL vs. SELECTED band comparison,
matching this project's own philosophy (band selection is already
graph-driven; classification should be too) instead of falling back to
SVM/KNN/CNN, which treat pixels as unrelated feature vectors.

WHY NOT REUSE models/GNN.py's GNNLayer OR
utils/graph_construction.py's LearnableGraphConstructor DIRECTLY:
those are sized for the BAND graph (~220 nodes, dense N x N is fine).
A pixel-classification graph has thousands of nodes (~10,249 labeled
pixels for Indian Pines) -- a dense adjacency there is ~10,249^2 * 4
bytes ~ 420 MB PER MATRIX, and LearnableGraphConstructor builds several.
That doesn't scale. The two classifiers below keep the same conceptual
idea (graph convolution / graph attention over a learned or k-NN
neighborhood) but implemented SPARSELY, which is what real HSI-GCN
classification papers do for exactly this reason.

Two classifiers, both TRANSDUCTIVE (standard for graph classification,
following Kipf & Welling 2017): one graph is built over ALL labeled
pixels (train + test), the model sees the whole graph every forward
pass, but the loss and gradient only use the TRAIN mask -- test-node
labels are never used for training, only for evaluation.

    1. Sparse GCN  -- k-NN graph (fixed, built once from spectral
                      distance), 2-layer graph convolution.
    2. Sparse GAT  -- same k-NN graph, but edge weights are LEARNED via
                      attention instead of fixed -- closer in spirit to
                      this project's own learned-graph philosophy.

A third, more direct extension is described at the bottom of this file
(learned graph in the style of LearnableGraphConstructor, applied
sparsely to pixels) -- not implemented here to keep this deliverable
scoped, but straightforward to add if the first two prove useful.

Usage:
    python evaluate_graph_classifiers.py
"""

import numpy as np
import scipy.io as sio
import scipy.sparse as sp
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam

from sklearn.neighbors import kneighbors_graph
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder

from extract_selected_bands import parse_selected_bands
from evaluate_classifiers import compute_metrics, N_RUNS, TEST_SIZE


GCN_EPOCHS = 200
GAT_EPOCHS = 200
LR = 5e-3
HIDDEN_DIM = 64
K_NEIGHBORS = 10  # neighbors per node in the k-NN graph


# ---------------------------------------------------------------------
# Data loading (same pattern as evaluate_classifiers.py)
# ---------------------------------------------------------------------
from dataset_config import get_config


def load_full_and_reduced(
    raw_mat_path=None,
    raw_mat_key=None,
    gt_mat_path=None,
    gt_mat_key=None,
    selected_bands_path="selected_bands_live.txt",
):
    cfg = get_config()
    raw_mat_path = raw_mat_path or cfg["cube_path"]
    raw_mat_key = raw_mat_key or cfg["cube_key"]
    gt_mat_path = gt_mat_path or cfg["gt_path"]
    gt_mat_key = gt_mat_key or cfg["gt_key"]

    Original_Img = sio.loadmat(raw_mat_path)[raw_mat_key]
    gt = sio.loadmat(gt_mat_path)[gt_mat_key]

    _, bands = parse_selected_bands(selected_bands_path)
    K = len(bands)
    band_idx0 = [b - 1 for b in bands]

    H, W, total_bands = Original_Img.shape
    X_full = Original_Img.reshape(-1, total_bands)
    X_reduced = Original_Img[:, :, band_idx0].reshape(-1, K)
    y = gt.reshape(-1)

    labeled_mask = y > 0
    X_full = X_full[labeled_mask]
    X_reduced = X_reduced[labeled_mask]
    y = y[labeled_mask]

    le = LabelEncoder()
    y = le.fit_transform(y)

    return X_full, X_reduced, y, bands, K, len(le.classes_)


# ---------------------------------------------------------------------
# Sparse k-NN graph -> normalized sparse adjacency (as a torch sparse
# tensor) AND edge_index (for the attention-based classifier)
# ---------------------------------------------------------------------
def build_knn_graph(X, k=K_NEIGHBORS):
    """
    X: (N, F) node features (the spectral vectors themselves -- the
    same "spectrally similar pixels should be connected" idea used
    throughout this project's band graph, just at pixel scale).

    Returns:
        adj_norm  : torch.sparse_coo_tensor, symmetrically normalized
                    (D^-1/2 (A+I) D^-1/2), for the GCN classifier
        edge_index: (2, E) LongTensor of (src, dst) pairs, for the GAT
                    classifier
    """
    A = kneighbors_graph(X, n_neighbors=k, mode="connectivity", include_self=False)
    A = A.maximum(A.T)  # symmetrize
    A = A + sp.eye(A.shape[0])  # self-loops

    deg = np.array(A.sum(axis=1)).flatten()
    deg_inv_sqrt = np.zeros_like(deg)
    nonzero = deg > 0
    deg_inv_sqrt[nonzero] = np.power(deg[nonzero], -0.5)
    D_inv_sqrt = sp.diags(deg_inv_sqrt)
    A_norm = D_inv_sqrt @ A @ D_inv_sqrt
    A_norm = A_norm.tocoo()

    indices = torch.tensor(np.vstack([A_norm.row, A_norm.col]), dtype=torch.long)
    values = torch.tensor(A_norm.data, dtype=torch.float32)
    adj_norm = torch.sparse_coo_tensor(indices, values, A_norm.shape).coalesce()

    A_edges = A.tocoo()
    edge_index = torch.tensor(np.vstack([A_edges.row, A_edges.col]), dtype=torch.long)

    return adj_norm, edge_index


# ---------------------------------------------------------------------
# 1. Sparse GCN classifier
# ---------------------------------------------------------------------
class SparseGCNLayer(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim)

    def forward(self, x, adj_norm):
        return torch.sparse.mm(adj_norm, self.linear(x))


class SparseGCNClassifier(nn.Module):
    def __init__(self, in_dim, hidden_dim, num_classes):
        super().__init__()
        self.gc1 = SparseGCNLayer(in_dim, hidden_dim)
        self.gc2 = SparseGCNLayer(hidden_dim, num_classes)
        self.dropout = nn.Dropout(0.5)

    def forward(self, x, adj_norm):
        h = F.relu(self.gc1(x, adj_norm))
        h = self.dropout(h)
        return self.gc2(h, adj_norm)


# ---------------------------------------------------------------------
# 2. Sparse GAT classifier (edge weights LEARNED via attention, closer
#    to this project's own philosophy than a fixed k-NN weight)
# ---------------------------------------------------------------------
def scatter_softmax(scores, index, num_nodes):
    """
    Softmax of `scores` grouped by `index` (the destination node of each
    edge) -- i.e. normalizes each node's incoming edge attention weights
    to sum to 1, without needing torch_geometric/torch_scatter.
    """
    max_per_node = torch.full((num_nodes,), float("-inf"), device=scores.device)
    max_per_node = max_per_node.scatter_reduce(0, index, scores, reduce="amax", include_self=True)
    scores = scores - max_per_node[index]
    exp_scores = scores.exp()
    denom = torch.zeros(num_nodes, device=scores.device).scatter_add_(0, index, exp_scores)
    return exp_scores / (denom[index] + 1e-16)


class SparseGATLayer(nn.Module):
    def __init__(self, in_dim, out_dim, num_heads=4):
        super().__init__()
        self.num_heads = num_heads
        self.out_dim = out_dim
        self.linear = nn.Linear(in_dim, out_dim * num_heads)
        self.attn_src = nn.Parameter(torch.zeros(num_heads, out_dim))
        self.attn_dst = nn.Parameter(torch.zeros(num_heads, out_dim))
        nn.init.xavier_uniform_(self.attn_src)
        nn.init.xavier_uniform_(self.attn_dst)
        self.leaky_relu = nn.LeakyReLU(0.2)

    def forward(self, x, edge_index):
        N = x.shape[0]
        src, dst = edge_index[0], edge_index[1]

        h = self.linear(x).view(N, self.num_heads, self.out_dim)  # (N, heads, out_dim)

        alpha_src = (h * self.attn_src).sum(dim=-1)  # (N, heads)
        alpha_dst = (h * self.attn_dst).sum(dim=-1)  # (N, heads)
        e = self.leaky_relu(alpha_src[src] + alpha_dst[dst])  # (E, heads)

        out = torch.zeros(N, self.num_heads, self.out_dim, device=x.device)
        for head in range(self.num_heads):
            attn = scatter_softmax(e[:, head], dst, N)  # (E,)
            weighted = h[src, head] * attn.unsqueeze(-1)  # (E, out_dim)
            out[:, head, :].index_add_(0, dst, weighted)

        return out.mean(dim=1)  # average heads -> (N, out_dim)


class SparseGATClassifier(nn.Module):
    def __init__(self, in_dim, hidden_dim, num_classes, num_heads=4):
        super().__init__()
        self.gat1 = SparseGATLayer(in_dim, hidden_dim, num_heads=num_heads)
        self.gat2 = SparseGATLayer(hidden_dim, num_classes, num_heads=1)
        self.dropout = nn.Dropout(0.5)

    def forward(self, x, edge_index):
        h = F.elu(self.gat1(x, edge_index))
        h = self.dropout(h)
        return self.gat2(h, edge_index)


# ---------------------------------------------------------------------
# Training / evaluation, transductive (Kipf & Welling style)
# ---------------------------------------------------------------------
def train_and_eval_graph_model(model_class, X, y, num_classes, device, epochs, label):
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    if model_class is SparseGCNClassifier:
        adj_norm, edge_index = build_knn_graph(X_scaled)
        adj_norm = adj_norm.to(device)
    else:
        _, edge_index = build_knn_graph(X_scaled)
    edge_index = edge_index.to(device)

    X_t = torch.tensor(X_scaled, dtype=torch.float32).to(device)
    y_t = torch.tensor(y, dtype=torch.long).to(device)

    results = []
    for run in range(N_RUNS):
        train_idx, test_idx = train_test_split(
            np.arange(len(y)), test_size=TEST_SIZE, stratify=y, random_state=run
        )
        train_mask = torch.zeros(len(y), dtype=torch.bool)
        train_mask[train_idx] = True
        train_mask = train_mask.to(device)

        model = model_class(X_t.shape[1], HIDDEN_DIM, num_classes).to(device)
        optimizer = Adam(model.parameters(), lr=LR, weight_decay=5e-4)

        model.train()
        for epoch in range(epochs):
            optimizer.zero_grad()
            if model_class is SparseGCNClassifier:
                out = model(X_t, adj_norm)
            else:
                out = model(X_t, edge_index)
            loss = F.cross_entropy(out[train_mask], y_t[train_mask])
            loss.backward()
            optimizer.step()

        model.eval()
        with torch.no_grad():
            if model_class is SparseGCNClassifier:
                out = model(X_t, adj_norm)
            else:
                out = model(X_t, edge_index)
            pred = out.argmax(dim=1).cpu().numpy()

        oa, aa, kappa = compute_metrics(y[test_idx], pred[test_idx])
        results.append((oa, aa, kappa))
        print(f"  [{label}] run {run + 1}/{N_RUNS}: OA={oa:.4f} AA={aa:.4f} Kappa={kappa:.4f}")

    arr = np.array(results)
    return {
        "OA": (arr[:, 0].mean(), arr[:, 0].std()),
        "AA": (arr[:, 1].mean(), arr[:, 1].std()),
        "Kappa": (arr[:, 2].mean(), arr[:, 2].std()),
    }


def print_and_save(all_results, n_full, n_reduced):
    lines = [f"Graph-based classifier results, averaged over {N_RUNS} runs (test_size={TEST_SIZE})\n"]
    header = f"{'Classifier':<10}{'Bands':<14}{'OA':<20}{'AA':<20}{'Kappa':<20}"
    lines.append(header)
    lines.append("-" * len(header))
    for clf_name in ["GCN", "GAT"]:
        for label, n_bands in [("Full", n_full), ("Selected", n_reduced)]:
            s = all_results[(clf_name, label)]
            oa = f"{s['OA'][0]*100:.2f} +/- {s['OA'][1]*100:.2f}"
            aa = f"{s['AA'][0]*100:.2f} +/- {s['AA'][1]*100:.2f}"
            kappa = f"{s['Kappa'][0]:.4f} +/- {s['Kappa'][1]:.4f}"
            lines.append(f"{clf_name:<10}{f'{label} ({n_bands})':<14}{oa:<20}{aa:<20}{kappa:<20}")

    text = "\n".join(lines)
    print("\n" + text)
    with open("graph_classifier_comparison.txt", "w") as f:
        f.write(text + "\n")
    print("\nSaved to 'graph_classifier_comparison.txt'.")


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    X_full, X_reduced, y, bands, K, num_classes = load_full_and_reduced()
    print(f"Labeled pixels: {X_full.shape[0]}, classes: {num_classes}")
    print(f"Full bands: {X_full.shape[1]}, Selected bands: {K}")

    all_results = {}
    for model_class, clf_name, epochs in [
        (SparseGCNClassifier, "GCN", GCN_EPOCHS),
        (SparseGATClassifier, "GAT", GAT_EPOCHS),
    ]:
        print(f"\n=== {clf_name}: FULL bands ({X_full.shape[1]}) ===")
        all_results[(clf_name, "Full")] = train_and_eval_graph_model(
            model_class, X_full, y, num_classes, device, epochs, f"{clf_name}-Full"
        )
        print(f"\n=== {clf_name}: SELECTED bands ({K}) ===")
        all_results[(clf_name, "Selected")] = train_and_eval_graph_model(
            model_class, X_reduced, y, num_classes, device, epochs, f"{clf_name}-Selected"
        )

    print_and_save(all_results, X_full.shape[1], K)


# ---------------------------------------------------------------------
# Third option (not implemented here, described for reference):
#
# "Learned-graph GCN" -- reuse the EXACT idea behind
# utils.graph_construction.LearnableGraphConstructor, but applied
# sparsely: embed each pixel via a small MLP, only compute similarity
# scores for the k candidate neighbors from a cheap initial k-NN (rather
# than the full dense N x N), and let those K edge weights be LEARNED
# and updated jointly with the classifier -- i.e. the same "uncertainty-
# calibrated learnable graph" philosophy as your band selector, now
# applied to pixels. This is the most thematically consistent option
# with your project's central contribution, but requires implementing
# a sparse, top-k-restricted version of LearnableGraphConstructor's
# embedding + dot-product logic, which is a real (if moderate) chunk of
# extra work beyond the fixed-graph GCN/GAT above. Worth building if the
# first two show graph-based classification is worth the investment for
# your results section.
# ---------------------------------------------------------------------