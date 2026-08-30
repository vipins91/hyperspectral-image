"""
dataset_config.py

ONE place to switch datasets across the entire project. Every script
(train_dtfu.py, extract_selected_bands.py, evaluate_*.py,
band_selection_sweep.py, diagnose_band_range.py) imports its file paths
and .mat keys from here instead of hardcoding them -- so switching
datasets is a single-line change, not an eight-file find-and-replace.

To switch datasets: change ACTIVE_DATASET below. That's it.

Expected file layout:
    data/Indian_pines.mat, data/Indian_pines_gt.mat   (Indian Pines)
    data/PaviaU.mat, data/PaviaU_gt.mat                (Pavia University)

Download Pavia University from the standard source (e.g. the GIC
hyperspectral remote sensing scenes page) if you don't already have it,
and place it under data/ with these exact filenames, or update the
paths below to match wherever you put it.
"""

ACTIVE_DATASET = "PaviaU"  # change to "IndianPines" to switch back

DATASET_CONFIGS = {
    "IndianPines": {
        "cube_path": "data/Indian_pines.mat",
        "cube_key": "indian_pines",
        "gt_path": "data/Indian_pines_gt.mat",
        "gt_key": "indian_pines_gt",
        "expected_bands": 220,
        "expected_classes": 16,
        "expected_shape": (145, 145),
    },
    "PaviaU": {
        "cube_path": "data/PaviaU.mat",
        "cube_key": "paviaU",
        "gt_path": "data/PaviaU_gt.mat",
        "gt_key": "paviaU_gt",
        "expected_bands": 103,
        "expected_classes": 9,
        "expected_shape": (610, 340),
    },
}


def get_config(name=None):
    """
    Returns the config dict for `name` (defaults to ACTIVE_DATASET).
    Every script calls this instead of hardcoding paths.
    """
    name = name or ACTIVE_DATASET
    if name not in DATASET_CONFIGS:
        raise ValueError(
            f"Unknown dataset '{name}'. Known datasets: {list(DATASET_CONFIGS.keys())}. "
            f"Add a new entry to DATASET_CONFIGS in dataset_config.py if you're using "
            f"a different dataset."
        )
    return DATASET_CONFIGS[name]


def verify_shapes(X, dataset_x_shape, name=None):
    """
    Call this right after loading data in any script to catch a
    mismatched/misconfigured dataset immediately, with a clear message,
    instead of a confusing shape error three functions later.
    """
    cfg = get_config(name)
    actual_bands = dataset_x_shape[0]
    if actual_bands != cfg["expected_bands"]:
        print(f"[dataset_config WARNING] {ACTIVE_DATASET}: expected "
              f"{cfg['expected_bands']} bands but got {actual_bands}. "
              f"Check that cube_key='{cfg['cube_key']}' actually matches "
              f"the .mat file at '{cfg['cube_path']}'.")
    else:
        print(f"[dataset_config] {ACTIVE_DATASET}: confirmed {actual_bands} bands, as expected.")