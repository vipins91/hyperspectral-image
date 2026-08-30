"""
evaluate_classifiers.py

Runs the three classifiers standard in HSI band-selection papers -- SVM,
KNN, and a 1D spectral CNN -- on BOTH the full 220-band cube and your
selected-band cube, each averaged over multiple random train/test splits,
and reports Overall Accuracy (OA), Average Accuracy (AA), and Cohen's
Kappa as mean +/- std, exactly the table format used in HSI papers.

    OA    = accuracy over all test pixels
    AA    = mean of PER-CLASS accuracy (macro-averaged recall) -- unlike
            OA, this isn't dominated by large classes, so it's the number
            that actually tells you if small/rare classes are handled well
    Kappa = Cohen's kappa, agreement corrected for chance

Usage:
    python evaluate_classifiers.py
"""

import numpy as np
import scipy.io as sio
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import Adam
from torch.utils.data import DataLoader, TensorDataset

from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, recall_score, cohen_kappa_score
from sklearn.preprocessing import StandardScaler, LabelEncoder

from extract_selected_bands import parse_selected_bands


# ---------------------------------------------------------------------
# Config -- lower N_RUNS for a quick check, raise to 10 for final numbers
# ---------------------------------------------------------------------
N_RUNS = 5
TEST_SIZE = 0.3
CNN_EPOCHS = 30
CNN_BATCH_SIZE = 64
CNN_LR = 1e-3


# ---------------------------------------------------------------------
# Data loading (same pattern as evaluate_band_selection.py)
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

    K, bands = parse_selected_bands(selected_bands_path)
    K = len(bands)  # always trust the real parsed count (see earlier fix)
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
    y = le.fit_transform(y)  # contiguous 0..num_classes-1

    return X_full, X_reduced, y, bands, K, len(le.classes_)


# ---------------------------------------------------------------------
# Metrics: OA, AA, Kappa
# ---------------------------------------------------------------------
def compute_metrics(y_true, y_pred):
    oa = accuracy_score(y_true, y_pred)
    aa = recall_score(y_true, y_pred, average="macro", zero_division=0)
    kappa = cohen_kappa_score(y_true, y_pred)
    return oa, aa, kappa


# ---------------------------------------------------------------------
# 1D spectral CNN
# ---------------------------------------------------------------------
class SpectralCNN(nn.Module):
    """
    Small 1D CNN over the spectral dimension. AdaptiveAvgPool1d makes it
    work unchanged whether the input has 220 bands or 49 -- no
    architecture change needed between full and selected band runs.
    """

    def __init__(self, num_bands, num_classes):
        super().__init__()
        k1 = min(7, num_bands)
        k2 = min(5, num_bands)
        self.conv1 = nn.Conv1d(1, 32, kernel_size=k1, padding=k1 // 2)
        self.bn1 = nn.BatchNorm1d(32)
        self.conv2 = nn.Conv1d(32, 64, kernel_size=k2, padding=k2 // 2)
        self.bn2 = nn.BatchNorm1d(64)
        self.pool = nn.AdaptiveAvgPool1d(1)
        self.fc1 = nn.Linear(64, 128)
        self.dropout = nn.Dropout(0.4)
        self.fc2 = nn.Linear(128, num_classes)

    def forward(self, x):
        x = x.unsqueeze(1)  # (batch, 1, bands)
        x = F.relu(self.bn1(self.conv1(x)))
        x = F.relu(self.bn2(self.conv2(x)))
        x = self.pool(x).squeeze(-1)
        x = F.relu(self.fc1(x))
        x = self.dropout(x)
        return self.fc2(x)


def run_cnn(X_train, X_test, y_train, y_test, num_classes, device):
    model = SpectralCNN(X_train.shape[1], num_classes).to(device)
    optimizer = Adam(model.parameters(), lr=CNN_LR)

    train_ds = TensorDataset(torch.tensor(X_train, dtype=torch.float32),
                              torch.tensor(y_train, dtype=torch.long))
    train_loader = DataLoader(train_ds, batch_size=CNN_BATCH_SIZE, shuffle=True)

    model.train()
    for epoch in range(CNN_EPOCHS):
        for xb, yb in train_loader:
            xb, yb = xb.to(device), yb.to(device)
            optimizer.zero_grad()
            loss = F.cross_entropy(model(xb), yb)
            loss.backward()
            optimizer.step()

    model.eval()
    with torch.no_grad():
        X_test_t = torch.tensor(X_test, dtype=torch.float32).to(device)
        y_pred = model(X_test_t).argmax(dim=1).cpu().numpy()

    return compute_metrics(y_test, y_pred)


# ---------------------------------------------------------------------
# SVM / KNN
# ---------------------------------------------------------------------
def run_svm(X_train, X_test, y_train, y_test):
    clf = SVC(kernel="rbf", C=100, gamma="scale")
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    return compute_metrics(y_test, y_pred)


def run_knn(X_train, X_test, y_train, y_test, n_neighbors=5):
    clf = KNeighborsClassifier(n_neighbors=n_neighbors, n_jobs=-1)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)
    return compute_metrics(y_test, y_pred)


# ---------------------------------------------------------------------
# Multi-run averaging
# ---------------------------------------------------------------------
def run_multi(X, y, num_classes, label, device, n_runs=N_RUNS):
    results = {"SVM": [], "KNN": [], "CNN": []}

    for run in range(n_runs):
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=TEST_SIZE, stratify=y, random_state=run
        )
        scaler = StandardScaler()
        X_train_s = scaler.fit_transform(X_train)
        X_test_s = scaler.transform(X_test)

        oa, aa, kappa = run_svm(X_train_s, X_test_s, y_train, y_test)
        results["SVM"].append((oa, aa, kappa))

        oa, aa, kappa = run_knn(X_train_s, X_test_s, y_train, y_test)
        results["KNN"].append((oa, aa, kappa))

        oa, aa, kappa = run_cnn(X_train_s, X_test_s, y_train, y_test, num_classes, device)
        results["CNN"].append((oa, aa, kappa))

        print(f"  [{label}] run {run + 1}/{n_runs} done "
              f"(SVM OA={results['SVM'][-1][0]:.4f}, "
              f"KNN OA={results['KNN'][-1][0]:.4f}, "
              f"CNN OA={results['CNN'][-1][0]:.4f})")

    summary = {}
    for clf_name, runs in results.items():
        arr = np.array(runs)  # (n_runs, 3) -> OA, AA, Kappa
        summary[clf_name] = {
            "OA_mean": arr[:, 0].mean(), "OA_std": arr[:, 0].std(),
            "AA_mean": arr[:, 1].mean(), "AA_std": arr[:, 1].std(),
            "Kappa_mean": arr[:, 2].mean(), "Kappa_std": arr[:, 2].std(),
        }
    return summary


def print_and_save_summary(summary_full, summary_reduced, n_bands_full, n_bands_reduced, n_runs):
    lines = []
    lines.append(f"Results averaged over {n_runs} runs (test_size={TEST_SIZE})\n")
    header = f"{'Classifier':<12}{'Bands':<10}{'OA':<20}{'AA':<20}{'Kappa':<20}"
    lines.append(header)
    lines.append("-" * len(header))

    for clf_name in ["SVM", "KNN", "CNN"]:
        for label, summary, n_bands in [
            ("Full", summary_full, n_bands_full),
            ("Selected", summary_reduced, n_bands_reduced),
        ]:
            s = summary[clf_name]
            oa_str = f"{s['OA_mean']*100:.2f} +/- {s['OA_std']*100:.2f}"
            aa_str = f"{s['AA_mean']*100:.2f} +/- {s['AA_std']*100:.2f}"
            kappa_str = f"{s['Kappa_mean']:.4f} +/- {s['Kappa_std']:.4f}"
            lines.append(f"{clf_name:<12}{f'{label} ({n_bands})':<10}{oa_str:<20}{aa_str:<20}{kappa_str:<20}")

    text = "\n".join(lines)
    print("\n" + text)

    with open("classifier_comparison_OA_AA_Kappa.txt", "w") as f:
        f.write(text + "\n")
    print("\nSaved to 'classifier_comparison_OA_AA_Kappa.txt'.")


if __name__ == "__main__":
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    X_full, X_reduced, y, bands, K, num_classes = load_full_and_reduced()
    print(f"Labeled pixels: {X_full.shape[0]}, classes: {num_classes}")
    print(f"Full bands: {X_full.shape[1]}, Selected bands: {K} -> {bands}")

    print(f"\n=== Running FULL bands ({X_full.shape[1]}) ===")
    summary_full = run_multi(X_full, y, num_classes, "Full", device)

    print(f"\n=== Running SELECTED bands ({K}) ===")
    summary_reduced = run_multi(X_reduced, y, num_classes, "Selected", device)

    print_and_save_summary(summary_full, summary_reduced, X_full.shape[1], K, N_RUNS)