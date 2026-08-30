"""
extract_selected_bands.py

Reads the band indices your model selected (from selected_bands_live.txt,
written by train_dtfu.py) and extracts exactly those bands from the
original hyperspectral cube, saving a reduced-band .mat file you can feed
into downstream classification or further analysis.

Usage:
    python extract_selected_bands.py
"""

import re
import numpy as np
import scipy.io as sio


def parse_selected_bands(path="selected_bands_live.txt"):
    """
    Parses the band index list out of a selected_bands_live.txt file, e.g.:
        num_bands (learned, uncertainty-calibrated): 49, [1, 2, 3, ...]
    Returns (K, [band indices, 1-indexed]).
    """
    with open(path, "r") as f:
        content = f.read()

    match = re.search(r"num_bands.*?:\s*(\d+),\s*(\[.*?\])", content, re.S)
    if not match:
        raise ValueError(f"Could not find a band list in {path}")

    K = int(match.group(1))
    bands = eval(match.group(2))  # list of 1-indexed band numbers

    if len(bands) != K:
        print(f"[warning] K says {K} bands but {len(bands)} indices were parsed -- "
              f"using len(bands) as the real count (K is a learned target, not a "
              f"guarantee -- the quantile-thresholded hard_mask can differ from it "
              f"by a band or two).")
        K = len(bands)

    return K, bands


from dataset_config import get_config


def extract_and_save(
    raw_mat_path=None,
    raw_mat_key=None,
    gt_mat_path=None,
    gt_mat_key=None,
    selected_bands_path="selected_bands_live.txt",
    out_path="selected_bands_data.mat",
):
    cfg = get_config()
    raw_mat_path = raw_mat_path or cfg["cube_path"]
    raw_mat_key = raw_mat_key or cfg["cube_key"]
    gt_mat_path = gt_mat_path or cfg["gt_path"]
    gt_mat_key = gt_mat_key or cfg["gt_key"]

    K, bands = parse_selected_bands(selected_bands_path)
    print(f"Loaded {K} selected bands (1-indexed): {bands}")

    Original_Img = sio.loadmat(raw_mat_path)[raw_mat_key]
    print(f"Original cube shape: {Original_Img.shape}  (H, W, total_bands)")

    total_bands = Original_Img.shape[2]
    out_of_range = [b for b in bands if b < 1 or b > total_bands]
    if out_of_range:
        raise ValueError(
            f"Selected band indices {out_of_range} are outside the valid "
            f"1-{total_bands} range of the raw cube -- check that "
            f"selected_bands_live.txt matches this data file."
        )

    # bands are 1-indexed in the file; numpy indexing is 0-indexed
    band_idx0 = [b - 1 for b in bands]
    reduced_cube = Original_Img[:, :, band_idx0]  # (H, W, K)
    print(f"Reduced cube shape: {reduced_cube.shape}")

    save_dict = {
        "selected_bands_cube": reduced_cube,
        "selected_band_indices": np.array(bands, dtype=np.int32),
        "num_selected_bands": K,
    }

    # ground truth is optional -- include it if available, so the reduced
    # cube and labels can be used together directly for classification
    try:
        gt = sio.loadmat(gt_mat_path)[gt_mat_key]
        save_dict["gt"] = gt
        print(f"Included ground truth, shape: {gt.shape}")
    except FileNotFoundError:
        print(f"[note] {gt_mat_path} not found -- saving without ground truth.")

    sio.savemat(out_path, save_dict)
    print(f"Saved reduced-band dataset to '{out_path}' "
          f"(keys: selected_bands_cube, selected_band_indices, num_selected_bands"
          f"{', gt' if 'gt' in save_dict else ''})")

    return reduced_cube, bands


if __name__ == "__main__":
    extract_and_save()