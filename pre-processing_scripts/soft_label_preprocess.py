import pandas as pd
import numpy as np
import math

CSV_PATH = "Road Winter Condition Data Collection_August 20, 2025_13.52 1.csv"
OUT_CSV = "soft_labels.csv"

CLASS_NAMES = ["dry", "wet", "slush", "snow", "ice"]

def entropy(p):
    p = np.clip(p, 1e-12, 1.0)
    return float(-(p * np.log(p)).sum())

def main():
    df = pd.read_csv(CSV_PATH)

    # Qualtrics: row 0 = question text, row 1 = ImportIds, real responses start at row 2
    responses = df.iloc[2:].reset_index(drop=True)

    rows = []
    # Assuming image IDs 1..500 (you can adjust this range if needed)
    for img_id in range(1, 501):
        # columns for this image: _1.._5 = dry,wet,slush,snow,ice
        col_names = [f"{img_id}_Random Image Set_{i}" for i in range(1, 6)]
        if not all(c in responses.columns for c in col_names):
            # if this image id doesn't exist in the survey, skip
            continue

        # Grab all raters' rows for this image
        sub = responses[col_names]

        # Convert to float, treat blanks as NaN
        sub = sub.apply(pd.to_numeric, errors="coerce")

        # Drop rows where all 5 entries are NaN (no rating for this image)
        sub = sub.dropna(how="all")
        if sub.empty:
            continue  # no one rated this image

        probs_per_rater = []
        for _, row in sub.iterrows():
            vals = row.to_numpy(dtype=float)
            vals = np.nan_to_num(vals, nan=0.0)   # NaN -> 0
            total = vals.sum()
            if total <= 0:
                continue
            probs_per_rater.append(vals / total)

        if not probs_per_rater:
            continue

        p = np.mean(np.stack(probs_per_rater, axis=0), axis=0)  # average over raters
        p = p / p.sum()  # ensure normalized

        max_p = float(p.max())
        H = entropy(p)

        rows.append({
            "image_id": img_id,
            "filename": f"{img_id}.jpg",  # adjust this to your actual naming
            "p_dry":  float(p[0]),
            "p_wet":  float(p[1]),
            "p_slush":float(p[2]),
            "p_snow": float(p[3]),
            "p_ice":  float(p[4]),
            "max_p":  max_p,
            "entropy": H,
            "n_raters": len(probs_per_rater),
        })

    out_df = pd.DataFrame(rows)
    out_df.to_csv(OUT_CSV, index=False)
    print(f"Saved {len(out_df)} labeled images to {OUT_CSV}")

if __name__ == "__main__":
    main()
