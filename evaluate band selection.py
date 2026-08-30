"""
evaluate_band_selection.py

Trains the SAME classifier (Random Forest -- standard, fast baseline in
HSI band-selection papers) on two versions of the data:
    1. ALL bands (full 220-band cube)
    2. SELECTED bands only (from selected_bands_live.txt / selected_bands_data.mat)

...using the SAME train/test split, and reports accuracy, per-class
accuracy, and Cohen's kappa for both. This is the number that actually
justifies the band selection: if accuracy on the reduced set is close to
(or better than) the full set, the selection is doing its job.

Usage:
    python evaluate_band_selection.py
"""

import numpy as np
import scipy.io as sio
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, cohen_kappa_score, classification_report
from sklearn.preprocessing import StandardScaler

from extract_selected_bands import parse_selected_bands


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

    Original_Img = sio.loadmat(raw_mat_path)[raw_mat_key]  # (H, W, total_bands)
    gt = sio.loadmat(gt_mat_path)[gt_mat_key]              # (H, W)

    K, bands = parse_selected_bands(selected_bands_path)
    # FIX: K (the learned budget-head scalar) and len(bands) (the actual
    # count that crossed the quantile threshold) can differ by a band or
    # two -- that's expected (see UncertaintyGuidedBandSelector: K comes
    # from a continuous budget_ratio rounded to an int, while hard_mask
    # comes from a separate quantile cut). Always use the REAL parsed
    # list length for array shapes; K is only a target, not a guarantee.
    K = len(bands)
    band_idx0 = [b - 1 for b in bands]

    H, W, total_bands = Original_Img.shape
    X_full = Original_Img.reshape(-1, total_bands)          # (H*W, total_bands)
    X_reduced = Original_Img[:, :, band_idx0].reshape(-1, K)  # (H*W, K)
    y = gt.reshape(-1)

    # drop unlabeled background pixels (class 0), standard for Indian Pines
    labeled_mask = y > 0
    X_full = X_full[labeled_mask]
    X_reduced = X_reduced[labeled_mask]
    y = y[labeled_mask]

    return X_full, X_reduced, y, bands, K


def run_classifier(X, y, label, test_size=0.3, seed=42):
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=seed
    )

    scaler = StandardScaler()
    X_train = scaler.fit_transform(X_train)
    X_test = scaler.transform(X_test)

    clf = RandomForestClassifier(n_estimators=200, random_state=seed, n_jobs=-1)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    kappa = cohen_kappa_score(y_test, y_pred)
    report = classification_report(y_test, y_pred, zero_division=0)

    print(f"\n===== {label} =====")
    print(f"Input dimensionality: {X.shape[1]} bands")
    print(f"Overall accuracy (OA): {acc:.4f}")
    print(f"Cohen's kappa:         {kappa:.4f}")
    print(report)

    return {"label": label, "n_bands": X.shape[1], "OA": acc, "kappa": kappa, "report": report}


if __name__ == "__main__":
    X_full, X_reduced, y, bands, K = load_full_and_reduced()

    print(f"Labeled pixels: {X_full.shape[0]}")
    print(f"Full band count: {X_full.shape[1]}")
    print(f"Selected band count: {K}  -> {bands}")

    results_full = run_classifier(X_full, y, label="FULL (all bands)")
    results_reduced = run_classifier(X_reduced, y, label=f"SELECTED ({K} bands)")

    print("\n===== Summary =====")
    print(f"{'Setting':<25}{'#Bands':<10}{'OA':<10}{'Kappa':<10}")
    print(f"{'Full':<25}{results_full['n_bands']:<10}{results_full['OA']:<10.4f}{results_full['kappa']:<10.4f}")
    print(f"{'Selected':<25}{results_reduced['n_bands']:<10}{results_reduced['OA']:<10.4f}{results_reduced['kappa']:<10.4f}")

    oa_drop = results_full["OA"] - results_reduced["OA"]
    print(f"\nOA change using {K}/{X_full.shape[1]} bands "
          f"({100 * K / X_full.shape[1]:.1f}% of bands): "
          f"{'+' if oa_drop < 0 else '-'}{abs(oa_drop):.4f}")
    if oa_drop <= 0:
        print("Selected bands matched or beat full-band accuracy while using far fewer bands.")
    elif oa_drop < 0.02:
        print("Selected bands are within 2 points of full-band accuracy -- a reasonable trade-off "
              "for a >70% reduction in dimensionality.")
    else:
        print("Selected bands lost more than 2 points of accuracy -- worth investigating "
              "(see the index-90 cutoff diagnostic next).")

    with open("classification_comparison.txt", "w") as f:
        f.write(f"Full bands: {results_full['n_bands']}, OA={results_full['OA']:.4f}, kappa={results_full['kappa']:.4f}\n")
        f.write(f"Selected bands: {results_reduced['n_bands']}, OA={results_reduced['OA']:.4f}, kappa={results_reduced['kappa']:.4f}\n")
        f.write(f"Selected band indices: {bands}\n\n")
        f.write("FULL band classification report:\n")
        f.write(results_full["report"] + "\n\n")
        f.write("SELECTED band classification report:\n")
        f.write(results_reduced["report"] + "\n")
    print("\nSaved full results to 'classification_comparison.txt'.")