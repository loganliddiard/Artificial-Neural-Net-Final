import numpy as np
import pandas as pd
import math

# -------------------------
# Config
# -------------------------

# Paths to CIFAR-10H .npy files (adjust if needed)
PROBS_PATH  = "../cifar-10h/data/cifar10h-probs.npy"
COUNTS_PATH = "../cifar-10h/data/cifar10h-counts.npy"   # used to get n_raters
#RAW_PATH = "../cifar-10h/data/cifar10h-raw.csv"   # used to get n_raters
OUT_CSV     = "cifar10h_soft_labels.csv"

# CIFAR-10 class names in the standard order
CLASS_NAMES = [
    "airplane",
    "automobile",
    "bird",
    "cat",
    "deer",
    "dog",
    "frog",
    "horse",
    "ship",
    "truck",
]

# -------------------------
# Helpers
# -------------------------

def compute_entropy(p: np.ndarray) -> np.ndarray:
    """
    p: (N, C) array of probabilities that sum to 1 along axis=1
    Returns: (N,) array of entropies
    """
    p_safe = np.clip(p, 1e-12, 1.0)
    return -(p_safe * np.log(p_safe)).sum(axis=1)


def main():
    # Load CIFAR-10H arrays
    probs = np.load(PROBS_PATH)   # shape: (50000, 10)
    counts = np.load(COUNTS_PATH) # shape: (50000, 10)

    if probs.shape != counts.shape:
        raise ValueError(f"Shape mismatch: probs {probs.shape}, counts {counts.shape}")

    n_images, n_classes = probs.shape
    print(f"Loaded probs with shape {probs.shape}")
    print(f"Loaded counts with shape {counts.shape}")

    if n_classes != len(CLASS_NAMES):
        raise ValueError(
            f"Expected {len(CLASS_NAMES)} classes but got {n_classes}. "
            "Check CLASS_NAMES ordering."
        )

    # Total number of human votes per image
    n_raters = counts.sum(axis=1)

    # Max probability per image
    max_p = probs.max(axis=1)

    # Entropy per image
    ent = compute_entropy(probs)

    # Build DataFrame
    data = {
        "image_id": np.arange(n_images),
        # We'll just store the index as a "filename"-style string.
        # If you later dump images to disk, you can name them `{idx}.png` to match.
        "filename": [f"{i}.png" for i in range(n_images)],
        "max_p": max_p,
        "entropy": ent,
        "n_raters": n_raters,
    }

    # Add p_<class> columns
    for class_idx, cname in enumerate(CLASS_NAMES):
        data[f"p_{cname}"] = probs[:, class_idx]

    df = pd.DataFrame(data)
    df.to_csv(OUT_CSV, index=False)

    print(f"✅ Saved soft-label CSV with {len(df)} rows to: {OUT_CSV}")


if __name__ == "__main__":
    main()
