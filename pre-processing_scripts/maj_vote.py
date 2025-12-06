import pandas as pd
import numpy as np
import math

# Columns we care about
CLASS_COLS = [
        "p_airplane",
        "p_automobile",
        "p_bird",
        "p_cat",
        "p_deer",
        "p_dog",
        "p_frog",
        "p_horse",
        "p_ship",
        "p_truck",
    ]

def make_majority_vote_csv(
    soft_csv: str = "../cifar10h_soft_labels.csv",
    out_csv: str = "../cifar10h_majority_labels.csv"
):
    # Load your existing soft-label CSV
    print(soft_csv)
    df = pd.read_csv(soft_csv)
    print(df.head(10))
    # Sanity check that needed columns exist
    for col in CLASS_COLS:
        if col not in df.columns:
            raise ValueError(f"Missing column {col} in {soft_csv}")

    # Get argmax indices over the probability columns
    probs = df[CLASS_COLS].to_numpy(dtype=float)   # shape: (N, 4)
    majority_idx = probs.argmax(axis=1)            # shape: (N,)

    # Build one-hot matrix
    one_hot = np.zeros_like(probs)
    one_hot[np.arange(len(df)), majority_idx] = 1.0

    # Replace the p_* columns with one-hot majority vote
    df_majority = df.copy()
    df_majority[CLASS_COLS] = one_hot

    # Recompute max_p and entropy for the majority labels
    # (optional, but keeps things consistent)
    max_p = one_hot.max(axis=1)
    # Entropy = -sum p * log(p); with one-hot this'll be 0, but we compute anyway
    eps = 1e-12
    entropy = (-one_hot * np.log(one_hot + eps)).sum(axis=1)

    if "max_p" in df_majority.columns:
        df_majority["max_p"] = max_p
    else:
        df_majority.insert(len(df_majority.columns), "max_p", max_p)

    if "entropy" in df_majority.columns:
        df_majority["entropy"] = entropy
    else:
        df_majority.insert(len(df_majority.columns), "entropy", entropy)

    # Save to new CSV
    df_majority.to_csv(out_csv, index=False)
    print(f"✅ Wrote majority-vote labels to {out_csv}")
    print(f"   Rows: {len(df_majority)}")


if __name__ == "__main__":
    make_majority_vote_csv(
        soft_csv="cifar10h_soft_labels.csv",
        out_csv="cifar10h_majority_labels.csv",
    )
